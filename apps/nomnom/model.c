#include "model.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <spawn.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "util/json_dom.h"

extern char **environ;

typedef struct {
    const char *alias;
    const char *repo;
    const char *nnq_repo;
} alias_t;

/* nnq_repo is checked first: publishing a converted q4.nnq there skips the checkpoint download. */
static const alias_t ALIASES[] = {
    {"inkling-2-mini", "thinkingmachines/Inkling-2-Mini", "pinklabshq/inkling-2-mini-nnq"},
};

static char g_dir[NN_MODEL_PATH_MAX];
static int g_dir_set;

static int fail(char *err, size_t errsz, const char *fmt, ...) {
    if (err && errsz) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(err, errsz, fmt, ap);
        va_end(ap);
    }
    return -1;
}

static int path_join(char *out, size_t outsz, const char *a, const char *b) {
    const int n = snprintf(out, outsz, "%s/%s", a, b);
    return n < 0 || (size_t)n >= outsz ? -1 : 0;
}

static void dir_of(const char *path, char *out, size_t outsz) {
    const char *slash = strrchr(path, '/');
    if (!slash) {
        snprintf(out, outsz, ".");
        return;
    }
    size_t len = (size_t)(slash - path);
    if (len >= outsz) len = outsz - 1;
    memcpy(out, path, len);
    out[len] = 0;
    if (!len) snprintf(out, outsz, "/");
}

static int mkdir_p(const char *path) {
    char tmp[NN_MODEL_PATH_MAX];
    if (strlen(path) >= sizeof tmp) return -1;
    strcpy(tmp, path);
    for (char *p = tmp + 1; *p; p++) {
        if (*p != '/') continue;
        *p = 0;
        if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
        *p = '/';
    }
    return mkdir(tmp, 0755) == 0 || errno == EEXIST ? 0 : -1;
}

static long long file_size(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 && S_ISREG(st.st_mode) ? (long long)st.st_size : -1;
}

static int copy_path(const char *path, char *out, size_t outsz, char *err, size_t errsz) {
    if (strlen(path) >= outsz) return fail(err, errsz, "path is too long: %s", path);
    strcpy(out, path);
    return 0;
}

static void human_size(long long bytes, char *out, size_t outsz) {
    if (bytes >= 1000000000LL) snprintf(out, outsz, "%.2f GB", (double)bytes / 1e9);
    else if (bytes >= 1000000LL) snprintf(out, outsz, "%.1f MB", (double)bytes / 1e6);
    else snprintf(out, outsz, "%lld B", bytes);
}

static char *read_file(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    const long n = ftell(f);
    if (n < 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return NULL;
    }
    char *buf = malloc((size_t)n + 1);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    const size_t got = fread(buf, 1, (size_t)n, f);
    fclose(f);
    if (got != (size_t)n) {
        free(buf);
        return NULL;
    }
    buf[got] = 0;
    if (len) *len = got;
    return buf;
}

static const char *hf_token(void) {
    const char *t = getenv("HF_TOKEN");
    if (!t || !*t) t = getenv("HUGGING_FACE_HUB_TOKEN");
    return t && *t ? t : NULL;
}

void nn_model_set_dir(const char *dir) {
    if (!dir || !*dir) return;
    snprintf(g_dir, sizeof g_dir, "%s", dir);
    size_t n = strlen(g_dir);
    while (n > 1 && g_dir[n - 1] == '/') g_dir[--n] = 0;
    g_dir_set = 1;
}

const char *nn_model_dir(void) {
    if (g_dir_set) return g_dir;
    const char *home = getenv("NOMNOM_HOME");
    if (home && *home) snprintf(g_dir, sizeof g_dir, "%s/models", home);
    else {
        home = getenv("HOME");
        if (!home || !*home) home = ".";
        snprintf(g_dir, sizeof g_dir, "%s/.cache/nomnom/models", home);
    }
    g_dir_set = 1;
    return g_dir;
}

const char *nn_model_alias_repo(const char *spec) {
    if (!spec) return NULL;
    for (size_t i = 0; i < sizeof ALIASES / sizeof ALIASES[0]; i++)
        if (!strcmp(spec, ALIASES[i].alias)) return ALIASES[i].repo;
    return NULL;
}

const char *nn_model_repo_alias(const char *repo) {
    if (!repo) return NULL;
    for (size_t i = 0; i < sizeof ALIASES / sizeof ALIASES[0]; i++)
        if (!strcmp(repo, ALIASES[i].repo)) return ALIASES[i].alias;
    return NULL;
}

static const char *alias_nnq_repo(const char *spec) {
    for (size_t i = 0; i < sizeof ALIASES / sizeof ALIASES[0]; i++)
        if (!strcmp(spec, ALIASES[i].alias)) return ALIASES[i].nnq_repo;
    return NULL;
}

int nn_model_safe_path(const char *name) {
    if (!name || !*name || name[0] == '/') return 0;
    const char *p = name;
    while (*p) {
        const char *slash = strchr(p, '/');
        const size_t n = slash ? (size_t)(slash - p) : strlen(p);
        if (!n || (n == 1 && p[0] == '.') || (n == 2 && p[0] == '.' && p[1] == '.')) return 0;
        if (!slash) break;
        p = slash + 1;
    }
    return 1;
}

int nn_model_repo_ok(const char *repo) {
    if (!repo || !*repo) return 0;
    int segments = 0;
    const char *p = repo;
    while (*p) {
        const char *slash = strchr(p, '/');
        const size_t n = slash ? (size_t)(slash - p) : strlen(p);
        if (!n || n > 128) return 0;
        if ((n == 1 && p[0] == '.') || (n == 2 && p[0] == '.' && p[1] == '.')) return 0;
        for (size_t i = 0; i < n; i++) {
            const unsigned char c = (unsigned char)p[i];
            if (!isalnum(c) && c != '.' && c != '_' && c != '-') return 0;
        }
        segments++;
        if (!slash) break;
        p = slash + 1;
    }
    return segments == 2;
}

nn_model_kind_t nn_model_kind(const char *spec) {
    if (!spec || !*spec) return NN_MODEL_KIND_UNKNOWN;
    struct stat st;
    if (stat(spec, &st) == 0) return NN_MODEL_KIND_PATH;
    if (nn_model_alias_repo(spec)) return NN_MODEL_KIND_ALIAS;
    if (strchr(spec, '/') && nn_model_repo_ok(spec)) return NN_MODEL_KIND_REPO;
    return NN_MODEL_KIND_UNKNOWN;
}

void nn_model_files_free(nn_model_files_t *f) {
    if (!f) return;
    for (size_t i = 0; i < f->n; i++) free(f->files[i].name);
    free(f->files);
    memset(f, 0, sizeof *f);
}

int nn_model_parse_hf(const char *json, nn_model_files_t *out, char *err, size_t errsz) {
    memset(out, 0, sizeof *out);
    nn_jdom_t *root = NULL;
    char jerr[256];
    if (!json || nn_jdom_parse(json, strlen(json), &root, jerr, sizeof jerr) != 0)
        return fail(err, errsz, "invalid Hugging Face response: %s", jerr);
    const nn_jdom_t *siblings = nn_jdom_get(root, "siblings");
    const nn_jdom_t *gated = nn_jdom_get(root, "gated");
    out->gated = gated && nn_jdom_truthy(gated);
    if (!siblings || siblings->type != NN_JDOM_ARR) {
        nn_jdom_free(root);
        return fail(err, errsz, "Hugging Face response has no file list");
    }
    out->files = calloc(siblings->n ? siblings->n : 1, sizeof *out->files);
    if (!out->files) {
        nn_jdom_free(root);
        return fail(err, errsz, "out of memory");
    }
    for (size_t i = 0; i < siblings->n; i++) {
        const nn_jdom_t *item = siblings->items[i];
        const nn_jdom_t *name = item && item->type == NN_JDOM_OBJ ? nn_jdom_get(item, "rfilename") : NULL;
        if (!name || name->type != NN_JDOM_STR) continue;
        char *copy = malloc(name->text_len + 1);
        if (!copy) {
            nn_jdom_free(root);
            nn_model_files_free(out);
            return fail(err, errsz, "out of memory");
        }
        memcpy(copy, name->text, name->text_len);
        copy[name->text_len] = 0;
        const nn_jdom_t *size = nn_jdom_get(item, "size");
        out->files[out->n].name = copy;
        out->files[out->n].size = size && size->type == NN_JDOM_NUM ? strtoll(size->text, NULL, 10) : 0;
        out->n++;
    }
    nn_jdom_free(root);
    return 0;
}

static char *url_encode(const char *s) {
    static const char hex[] = "0123456789ABCDEF";
    const size_t n = strlen(s);
    char *out = malloc(3 * n + 1);
    if (!out) return NULL;
    char *p = out;
    for (const unsigned char *q = (const unsigned char *)s; *q; q++) {
        if (isalnum(*q) || *q == '/' || *q == '.' || *q == '-' || *q == '_' || *q == '~') *p++ = (char)*q;
        else {
            *p++ = '%';
            *p++ = hex[*q >> 4];
            *p++ = hex[*q & 15];
        }
    }
    *p = 0;
    return out;
}

static int curl_run(const char *url, const char *out, int resume, int progress) {
    char auth[NN_MODEL_PATH_MAX + 64];
    char *argv[24];
    int n = 0;
    argv[n++] = "/usr/bin/curl";
    argv[n++] = "-fL";
    argv[n++] = "--retry";
    argv[n++] = "3";
    argv[n++] = "--retry-delay";
    argv[n++] = "2";
    argv[n++] = "--connect-timeout";
    argv[n++] = "30";
    const int show_progress = progress && isatty(STDERR_FILENO);
    argv[n++] = show_progress ? "--progress-bar" : "-s";
    const char *token = hf_token();
    if (token) {
        snprintf(auth, sizeof auth, "Authorization: Bearer %s", token);
        argv[n++] = "-H";
        argv[n++] = auth;
    }
    if (resume) {
        argv[n++] = "-C";
        argv[n++] = "-";
    }
    argv[n++] = "-o";
    argv[n++] = (char *)out;
    argv[n++] = (char *)url;
    argv[n] = NULL;
    pid_t pid;
    int status;
    if (posix_spawn(&pid, "/usr/bin/curl", NULL, NULL, argv, environ) != 0) return -1;
    if (waitpid(pid, &status, 0) < 0) return -1;
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

static int api_get(const char *repo, nn_model_files_t *out, char *err, size_t errsz) {
    char url[NN_MODEL_PATH_MAX + 128];
    snprintf(url, sizeof url, "https://huggingface.co/api/models/%s?blobs=true", repo);
    const char *tmpdir = getenv("TMPDIR");
    if (!tmpdir || !*tmpdir) tmpdir = "/tmp";
    char tmp[NN_MODEL_PATH_MAX];
    if (snprintf(tmp, sizeof tmp, "%s/nomnom-hf-XXXXXX", tmpdir) >= (int)sizeof tmp)
        return fail(err, errsz, "temporary path is too long");
    const int fd = mkstemp(tmp);
    if (fd < 0) return fail(err, errsz, "cannot create a temporary file: %s", strerror(errno));
    close(fd);
    const int rc = curl_run(url, tmp, 0, 0);
    if (rc != 0) {
        unlink(tmp);
        return fail(err, errsz,
                    "cannot read https://huggingface.co/%s (curl exit %d): not found, private or gated; set HF_TOKEN "
                    "if the repo needs one",
                    repo, rc);
    }
    size_t len = 0;
    char *body = read_file(tmp, &len);
    unlink(tmp);
    if (!body) return fail(err, errsz, "cannot read the Hugging Face response");
    const int parsed = nn_model_parse_hf(body, out, err, errsz);
    free(body);
    return parsed;
}

static int ends_with(const char *s, const char *suffix) {
    const size_t a = strlen(s), b = strlen(suffix);
    return a >= b && !strcmp(s + a - b, suffix);
}

static const nn_model_file_t *pick_nnq(const nn_model_files_t *files) {
    const nn_model_file_t *best = NULL;
    for (size_t i = 0; i < files->n; i++)
        if (ends_with(files->files[i].name, ".nnq") && files->files[i].size > 0 &&
            (!best || files->files[i].size > best->size))
            best = &files->files[i];
    return best;
}

static int skip_file(const char *name) {
    return !strcmp(name, "mtp.safetensors") || !strncmp(name, ".eval_results/", 14);
}

static int disk_check(const char *dir, long long need, char *err, size_t errsz) {
    struct statfs st;
    if (statfs(dir, &st) != 0) return 0;
    const long long freeb = (long long)st.f_bavail * (long long)st.f_bsize;
    if (freeb >= need + (1LL << 30)) return 0;
    char need_s[32], free_s[32];
    human_size(need, need_s, sizeof need_s);
    human_size(freeb, free_s, sizeof free_s);
    return fail(err, errsz, "not enough disk space in %s: need about %s, %s free", dir, need_s, free_s);
}

static int download_one(const char *repo, const nn_model_file_t *file, const char *dest, char *err, size_t errsz) {
    const long long have = file_size(dest);
    if (have >= 0 && (file->size <= 0 || have == file->size)) return 0;
    char parent[NN_MODEL_PATH_MAX];
    dir_of(dest, parent, sizeof parent);
    if (mkdir_p(parent) != 0) return fail(err, errsz, "cannot create %s: %s", parent, strerror(errno));
    char part[NN_MODEL_PATH_MAX + 8];
    if (snprintf(part, sizeof part, "%s.part", dest) >= (int)sizeof part)
        return fail(err, errsz, "path is too long: %s", dest);
    const long long part_size = file_size(part);
    if (file->size > 0 && part_size == file->size) {
        if (rename(part, dest) != 0) return fail(err, errsz, "cannot finish %s: %s", dest, strerror(errno));
        return 0;
    }
    char *encoded = url_encode(file->name);
    if (!encoded) return fail(err, errsz, "out of memory");
    char url[NN_MODEL_PATH_MAX * 3 + 256];
    const int url_len =
        snprintf(url, sizeof url, "https://huggingface.co/%s/resolve/main/%s?download=true", repo, encoded);
    free(encoded);
    if (url_len >= (int)sizeof url) return fail(err, errsz, "url is too long for %s", file->name);
    char size_s[32];
    human_size(file->size, size_s, sizeof size_s);
    fprintf(stderr, "  %s (%s)\n", file->name, size_s);
    const int rc = curl_run(url, part, part_size > 0, 1);
    if (rc != 0) return fail(err, errsz, "download failed for %s (curl exit %d); rerun to resume", file->name, rc);
    const long long got = file_size(part);
    if (file->size > 0 && got != file->size)
        return fail(err, errsz, "size mismatch for %s: got %lld bytes, expected %lld", file->name, got, file->size);
    if (rename(part, dest) != 0) return fail(err, errsz, "cannot finish %s: %s", dest, strerror(errno));
    return 0;
}

static int rm_rf(const char *path) {
    struct stat st;
    if (lstat(path, &st) != 0) return -1;
    if (!S_ISDIR(st.st_mode)) return unlink(path);
    DIR *d = opendir(path);
    if (!d) return -1;
    int rc = 0;
    struct dirent *entry;
    while ((entry = readdir(d))) {
        if (!strcmp(entry->d_name, ".") || !strcmp(entry->d_name, "..")) continue;
        char child[NN_MODEL_PATH_MAX];
        if (path_join(child, sizeof child, path, entry->d_name) != 0) {
            rc = -1;
            continue;
        }
        if (rm_rf(child) != 0) rc = -1;
    }
    closedir(d);
    if (rmdir(path) != 0) rc = -1;
    return rc;
}

static int run_convert(const char *snapshot, const char *artifact, char *err, size_t errsz) {
    char exe[NN_MODEL_PATH_MAX];
    uint32_t size = (uint32_t)sizeof exe;
    if (_NSGetExecutablePath(exe, &size) != 0) return fail(err, errsz, "cannot locate the nomnom executable");
    char *argv[] = {exe, "convert", (char *)snapshot, "-o", (char *)artifact, "--quant", "q4", NULL};
    pid_t pid;
    int status;
    if (posix_spawn(&pid, exe, NULL, NULL, argv, environ) != 0)
        return fail(err, errsz, "cannot start the converter: %s", strerror(errno));
    if (waitpid(pid, &status, 0) < 0) return fail(err, errsz, "cannot wait for the converter");
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0)
        return fail(err, errsz, "conversion failed with exit %d", WIFEXITED(status) ? WEXITSTATUS(status) : -1);
    return 0;
}

static int lock_model(const char *dir, char *err, size_t errsz) {
    char path[NN_MODEL_PATH_MAX];
    if (path_join(path, sizeof path, dir, ".lock") != 0) return fail(err, errsz, "path is too long");
    const int fd = open(path, O_CREAT | O_RDWR, 0644);
    if (fd < 0) return fail(err, errsz, "cannot open %s: %s", path, strerror(errno));
    if (flock(fd, LOCK_EX | LOCK_NB) != 0) {
        fprintf(stderr, "waiting for another nomnom process to finish preparing this model...\n");
        if (flock(fd, LOCK_EX) != 0) {
            close(fd);
            return fail(err, errsz, "cannot lock %s: %s", path, strerror(errno));
        }
    }
    return fd;
}

static int ensure_model(const char *repo, const char *nnq_repo, const char *dir, char *out, size_t outsz, char *err,
                        size_t errsz) {
    char artifact[NN_MODEL_PATH_MAX];
    if (path_join(artifact, sizeof artifact, dir, "q4.nnq") != 0) return fail(err, errsz, "path is too long");
    if (file_size(artifact) > 0) return copy_path(artifact, out, outsz, err, errsz);
    if (mkdir_p(dir) != 0) return fail(err, errsz, "cannot create %s: %s", dir, strerror(errno));
    const int lock_fd = lock_model(dir, err, errsz);
    if (lock_fd < 0) return -1;

    int rc = -1;
    nn_model_files_t artifacts = {0}, checkpoint = {0};
    const nn_model_file_t *prebuilt = NULL;
    const char *prebuilt_repo = NULL;
    char probe[NN_MODEL_ERR_MAX];

    if (file_size(artifact) > 0) {
        rc = copy_path(artifact, out, outsz, err, errsz);
        goto done;
    }

    if (nnq_repo && strcmp(nnq_repo, repo) != 0 && api_get(nnq_repo, &artifacts, probe, sizeof probe) == 0) {
        prebuilt = pick_nnq(&artifacts);
        if (prebuilt) prebuilt_repo = nnq_repo;
    }
    if (!prebuilt) {
        nn_model_files_free(&artifacts);
        if (api_get(repo, &artifacts, probe, sizeof probe) == 0) {
            prebuilt = pick_nnq(&artifacts);
            if (prebuilt) prebuilt_repo = repo;
        }
    }
    if (prebuilt) {
        if (disk_check(dir, prebuilt->size, err, errsz) != 0) goto done;
        char size_s[32];
        human_size(prebuilt->size, size_s, sizeof size_s);
        fprintf(stderr, "model: downloading the prebuilt %s/%s (%s)\n", prebuilt_repo, prebuilt->name, size_s);
        const nn_model_file_t one = {prebuilt->name, prebuilt->size};
        if (download_one(prebuilt_repo, &one, artifact, err, errsz) != 0) goto done;
        rc = copy_path(artifact, out, outsz, err, errsz);
        goto done;
    }
    nn_model_files_free(&artifacts);

    if (api_get(repo, &checkpoint, err, errsz) != 0) goto done;
    if (checkpoint.gated && !hf_token()) {
        fail(err, errsz, "model %s is gated; accept the license at https://huggingface.co/%s and set HF_TOKEN", repo,
             repo);
        goto done;
    }
    char snapshot[NN_MODEL_PATH_MAX];
    if (path_join(snapshot, sizeof snapshot, dir, "hf") != 0) {
        fail(err, errsz, "path is too long");
        goto done;
    }
    long long total = 0, remaining = 0;
    size_t count = 0;
    for (size_t i = 0; i < checkpoint.n; i++) {
        const nn_model_file_t *f = &checkpoint.files[i];
        if (skip_file(f->name)) continue;
        if (!nn_model_safe_path(f->name)) {
            fail(err, errsz, "unsafe file name in %s: %s", repo, f->name);
            goto done;
        }
        total += f->size;
        count++;
        char dest[NN_MODEL_PATH_MAX];
        if (path_join(dest, sizeof dest, snapshot, f->name) != 0) {
            fail(err, errsz, "path is too long for %s", f->name);
            goto done;
        }
        const long long have = file_size(dest);
        if (have < f->size) remaining += f->size - (have > 0 ? have : 0);
    }
    if (!count) {
        fail(err, errsz, "model %s has no downloadable files", repo);
        goto done;
    }
    if (disk_check(dir, remaining + 16000000000LL, err, errsz) != 0) goto done;
    char total_s[32];
    human_size(total, total_s, sizeof total_s);
    if (remaining > 0) fprintf(stderr, "model: downloading %s (%s, %zu files)\n", repo, total_s, count);
    else fprintf(stderr, "model: checkpoint is already downloaded\n");
    for (size_t i = 0; i < checkpoint.n; i++) {
        const nn_model_file_t *f = &checkpoint.files[i];
        if (skip_file(f->name)) continue;
        if (!nn_model_safe_path(f->name)) {
            fail(err, errsz, "unsafe file name in %s: %s", repo, f->name);
            goto done;
        }
        char dest[NN_MODEL_PATH_MAX];
        if (path_join(dest, sizeof dest, snapshot, f->name) != 0) {
            fail(err, errsz, "path is too long for %s", f->name);
            goto done;
        }
        if (download_one(repo, f, dest, err, errsz) != 0) goto done;
    }
    fprintf(stderr, "model: converting to %s (one-time; this takes a few minutes)\n", artifact);
    if (run_convert(snapshot, artifact, err, errsz) != 0) goto done;
    if (!getenv("NOMNOM_KEEP_CHECKPOINT")) {
        fprintf(stderr, "model: removing the checkpoint (set NOMNOM_KEEP_CHECKPOINT=1 to keep it)\n");
        rm_rf(snapshot);
    }
    rc = copy_path(artifact, out, outsz, err, errsz);

done:
    nn_model_files_free(&artifacts);
    nn_model_files_free(&checkpoint);
    flock(lock_fd, LOCK_UN);
    close(lock_fd);
    return rc;
}

int nn_model_resolve(const char *spec, char *out, size_t outsz, char *err, size_t errsz) {
    if (!spec || !*spec) return fail(err, errsz, "missing model");
    const nn_model_kind_t kind = nn_model_kind(spec);
    if (kind == NN_MODEL_KIND_PATH) {
        struct stat st;
        if (stat(spec, &st) == 0 && S_ISDIR(st.st_mode))
            return fail(err, errsz, "%s is a directory; pass the .nnq file", spec);
        return copy_path(spec, out, outsz, err, errsz);
    }
    if (kind == NN_MODEL_KIND_UNKNOWN) {
        if (strchr(spec, '/'))
            return fail(err, errsz, "'%s' is not a local file or a valid org/repo model id", spec);
        return fail(err, errsz,
                    "unknown model '%s'; use an alias (inkling-2-mini), an org/repo id, or an existing .nnq path",
                    spec);
    }
    const char *repo = kind == NN_MODEL_KIND_ALIAS ? nn_model_alias_repo(spec) : spec;
    const char *nnq_repo = kind == NN_MODEL_KIND_ALIAS ? alias_nnq_repo(spec) : spec;
    char dir[NN_MODEL_PATH_MAX];
    if (path_join(dir, sizeof dir, nn_model_dir(), repo) != 0) return fail(err, errsz, "model path is too long");
    return ensure_model(repo, nnq_repo, dir, out, outsz, err, errsz);
}

#include "model.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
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

#include "format/sha256.h"
#include "util/json_dom.h"

extern char **environ;

typedef struct {
    const char *alias;
    const char *repo;
} alias_t;

static const alias_t ALIASES[] = {
    {"inkling-2-mini", "thinkingmachines/Inkling-2-Mini"},
};

/* The files the engine reads from a checkpoint; a snapshot is complete only when
 * it holds all of them. The weights are model.safetensors or the index and every
 * shard it lists. */
static const char *const NEEDED[] = {
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "model.safetensors.index.json",
    "tiktoken/tokenizer.model",
    "tokenizer_config.json",
};

typedef struct {
    char **names;
    size_t n;
} name_list_t;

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

static int join3(char *out, size_t outsz, const char *a, const char *b, const char *c) {
    const int n = snprintf(out, outsz, "%s/%s/%s", a, b, c);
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

static int under(const char *path, const char *dir) {
    const size_t n = strlen(dir);
    if (!n) return 1;
    if (strncmp(path, dir, n) != 0) return 0;
    if (path[n] == '/' || path[n] == 0) return 1;
    return n == 1 && dir[0] == '/';
}

/* Creates path and its missing parents with 0755. A component below the hub
 * cache root must be a real directory: writing through a symlink there would put
 * a download outside the cache. */
static int mkdir_p(const char *path) {
    char tmp[NN_MODEL_PATH_MAX];
    if (strlen(path) >= sizeof tmp) return -1;
    strcpy(tmp, path);
    const char *root = nn_model_cache_root();
    for (char *p = tmp + 1; *p; p++) {
        if (*p != '/') continue;
        *p = 0;
        if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
        if (under(tmp, root)) {
            struct stat st;
            if (lstat(tmp, &st) != 0 || !S_ISDIR(st.st_mode)) {
                errno = ENOTDIR;
                return -1;
            }
        }
        *p = '/';
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
    if (under(tmp, root)) {
        struct stat st;
        if (lstat(tmp, &st) != 0 || !S_ISDIR(st.st_mode)) {
            errno = ENOTDIR;
            return -1;
        }
    }
    return 0;
}

/* The size of path when it is a regular file; -1 otherwise, including a symlink,
 * which is never followed. */
static long long regular_size(const char *path) {
    struct stat st;
    return lstat(path, &st) == 0 && S_ISREG(st.st_mode) ? (long long)st.st_size : -1;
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

static char *copy_text(const nn_jdom_t *v) {
    if (!v || v->type != NN_JDOM_STR) return NULL;
    char *s = malloc(v->text_len + 1);
    if (!s) return NULL;
    memcpy(s, v->text, v->text_len + 1);
    return s;
}

/* A commit sha is exactly 40 lowercase hex digits, the way huggingface_hub
 * writes refs/main. */
static int sha_ok(const char *s) {
    if (!s || strlen(s) != 40) return 0;
    for (size_t i = 0; i < 40; i++) {
        const unsigned char c = (unsigned char)s[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return 0;
    }
    return 1;
}

static int blob_ok(const char *s) {
    const size_t n = strlen(s);
    if (n != 40 && n != 64) return 0;
    for (size_t i = 0; i < n; i++)
        if (!isxdigit((unsigned char)s[i])) return 0;
    return 1;
}

static int hex_str(const nn_jdom_t *v, size_t n) {
    if (!v || v->type != NN_JDOM_STR || v->text_len != n || strlen(v->text) != n) return 0;
    for (size_t i = 0; i < n; i++)
        if (!isxdigit((unsigned char)v->text[i])) return 0;
    return 1;
}

/* A reported size is a non-negative integer that fits in a long long; a missing
 * size stays 0 and is rejected later for a file that is needed. */
static int parse_size(const nn_jdom_t *v, long long *out) {
    if (!v) {
        *out = 0;
        return 0;
    }
    if (v->type != NN_JDOM_NUM || strlen(v->text) != v->text_len) return -1;
    errno = 0;
    char *end = NULL;
    const long long n = strtoll(v->text, &end, 10);
    if (errno != 0 || !end || *end || n < 0) return -1;
    *out = n;
    return 0;
}

static const char *hf_token(void) {
    const char *t = getenv("HF_TOKEN");
    if (!t || !*t) t = getenv("HUGGING_FACE_HUB_TOKEN");
    return t && *t ? t : NULL;
}

const char *nn_model_cache_root(void) {
    static char root[NN_MODEL_PATH_MAX];
    const char *v = getenv("HF_HUB_CACHE");
    if (v && *v) snprintf(root, sizeof root, "%s", v);
    else if ((v = getenv("HF_HOME")) && *v) snprintf(root, sizeof root, "%s/hub", v);
    else {
        v = getenv("HOME");
        if (!v || !*v) v = ".";
        snprintf(root, sizeof root, "%s/.cache/huggingface/hub", v);
    }
    size_t n = strlen(root);
    while (n > 1 && root[n - 1] == '/') root[--n] = 0;
    return root;
}

static int repo_dir_name(char *out, size_t outsz, const char *repo) {
    static const char prefix[] = "models--";
    size_t used = sizeof prefix - 1;
    if (used + 2 * strlen(repo) >= outsz) return -1;
    memcpy(out, prefix, used);
    for (const char *p = repo; *p; p++) {
        if (*p == '/') {
            out[used++] = '-';
            out[used++] = '-';
        } else {
            out[used++] = *p;
        }
    }
    out[used] = 0;
    return 0;
}

static int repo_path(char *out, size_t outsz, const char *repo) {
    if (!nn_model_repo_ok(repo)) return -1;
    char name[NN_MODEL_PATH_MAX];
    if (repo_dir_name(name, sizeof name, repo) != 0) return -1;
    return path_join(out, outsz, nn_model_cache_root(), name);
}

static int read_ref(const char *dir, char *sha, size_t shasz) {
    char path[NN_MODEL_PATH_MAX];
    if (path_join(path, sizeof path, dir, "refs/main") != 0) return -1;
    size_t len = 0;
    char *body = read_file(path, &len);
    if (!body) return -1;
    const int ok = len == 40 && shasz > 40 && sha_ok(body);
    if (ok) memcpy(sha, body, 41);
    free(body);
    return ok ? 0 : -1;
}

static void names_free(name_list_t *l) {
    for (size_t i = 0; i < l->n; i++) free(l->names[i]);
    free(l->names);
    memset(l, 0, sizeof *l);
}

/* The shard file names an index's weight_map lists, deduplicated. 0, or -1 with
 * err set for a weight map that is missing or names a shard that is not a plain
 * relative path. */
static int index_shards(const char *index_path, name_list_t *out, char *err, size_t errsz) {
    memset(out, 0, sizeof *out);
    size_t len = 0;
    char *body = read_file(index_path, &len);
    if (!body) return fail(err, errsz, "cannot read %s", index_path);
    nn_jdom_t *root = NULL;
    char jerr[256];
    if (nn_jdom_parse(body, len, &root, jerr, sizeof jerr) != 0) {
        free(body);
        return fail(err, errsz, "invalid JSON in %s: %s", index_path, jerr);
    }
    free(body);
    const nn_jdom_t *map = nn_jdom_get(root, "weight_map");
    int rc = -1;
    if (!map || map->type != NN_JDOM_OBJ || !map->n) {
        fail(err, errsz, "%s has no weight_map", index_path);
        goto done;
    }
    out->names = calloc(map->n, sizeof *out->names);
    if (!out->names) {
        fail(err, errsz, "out of memory");
        goto done;
    }
    for (size_t i = 0; i < map->n; i++) {
        const nn_jdom_t *v = map->items[i];
        if (!v || v->type != NN_JDOM_STR) {
            fail(err, errsz, "the weight_map in %s does not name every tensor's shard", index_path);
            goto done;
        }
        if (!v->text_len || strlen(v->text) != v->text_len) {
            fail(err, errsz, "the weight_map in %s has an empty or truncated shard name", index_path);
            goto done;
        }
        if (!nn_model_safe_path(v->text)) {
            fail(err, errsz, "unsafe shard name in %s: %s", index_path, v->text);
            goto done;
        }
        int seen = 0;
        for (size_t j = 0; j < out->n && !seen; j++) seen = !strcmp(out->names[j], v->text);
        if (seen) continue;
        char *name = copy_text(v);
        if (!name) {
            fail(err, errsz, "out of memory");
            goto done;
        }
        out->names[out->n++] = name;
    }
    rc = 0;
done:
    nn_jdom_free(root);
    if (rc != 0) names_free(out);
    return rc;
}

static int weight_name(const char *name) {
    return !strcmp(name, "model.safetensors") || !strcmp(name, "model.safetensors.index.json");
}

static int snapshot_path(char *out, size_t outsz, const char *dir, const char *sha) {
    return join3(out, outsz, dir, "snapshots", sha);
}

/* Lexically resolves rel against base, both relative paths, dropping "." and
 * ".." segments. -1 when ".." would climb above base. */
static int resolve_rel(char *out, size_t outsz, const char *base, const char *rel) {
    char buf[NN_MODEL_PATH_MAX];
    if (snprintf(buf, sizeof buf, "%s/%s", base, rel) >= (int)sizeof buf) return -1;
    size_t len = 0, depth = 0;
    size_t start[64];
    for (const char *p = buf; *p;) {
        while (*p == '/') p++;
        if (!*p) break;
        const char *s = p;
        while (*p && *p != '/') p++;
        const size_t clen = (size_t)(p - s);
        if (clen == 1 && s[0] == '.') continue;
        if (clen == 2 && s[0] == '.' && s[1] == '.') {
            if (!depth) return -1;
            len = start[--depth];
            continue;
        }
        if (depth == sizeof start / sizeof start[0]) return -1;
        start[depth++] = len;
        if (len) {
            if (len + 1 >= outsz) return -1;
            out[len++] = '/';
        }
        if (len + clen >= outsz) return -1;
        memcpy(out + len, s, clen);
        len += clen;
    }
    out[len] = 0;
    return 0;
}

/* 1 when every component of path below the hub cache root, path included, is a
 * real directory: a symlinked models--…, blobs, snapshots or nested directory
 * would let a lookup leave the cache or read one repo's files through another. */
static int real_dirs(const char *path) {
    const char *root = nn_model_cache_root();
    const size_t root_len = strlen(root);
    if (strncmp(path, root, root_len) != 0 || path[root_len] != '/') return 0;
    if (strlen(path) >= NN_MODEL_PATH_MAX) return 0;
    char tmp[NN_MODEL_PATH_MAX];
    strcpy(tmp, path);
    struct stat st;
    for (char *p = tmp + root_len + 1; *p; p++) {
        if (*p != '/') continue;
        *p = 0;
        const int ok = lstat(tmp, &st) == 0 && S_ISDIR(st.st_mode);
        *p = '/';
        if (!ok) return 0;
    }
    return lstat(tmp, &st) == 0 && S_ISDIR(st.st_mode);
}

/* 1 when the directory holding snapshot/name is real all the way from the cache
 * root down. */
static int parents_real(const char *snapshot, const char *name) {
    const char *slash = strrchr(name, '/');
    if (!slash) return 1;
    char parents[NN_MODEL_PATH_MAX];
    const int n = snprintf(parents, sizeof parents, "%s/%.*s", snapshot, (int)(slash - name), name);
    return n > 0 && (size_t)n < sizeof parents && real_dirs(parents);
}

/* 1 when snapshot/name is a regular file, or a relative symlink that resolves
 * inside this repo's blobs/ to a regular file. A link that escapes blobs/, or
 * dangles, leaves the snapshot incomplete. */
static int entry_ok(const char *dir, const char *sha, const char *name) {
    if (!nn_model_safe_path(name)) return 0;
    char snapshot[NN_MODEL_PATH_MAX], path[NN_MODEL_PATH_MAX];
    if (snapshot_path(snapshot, sizeof snapshot, dir, sha) != 0) return 0;
    if (!real_dirs(dir) || !real_dirs(snapshot) || !parents_real(snapshot, name)) return 0;
    if (path_join(path, sizeof path, snapshot, name) != 0) return 0;
    struct stat st;
    if (lstat(path, &st) != 0) return 0;
    if (S_ISREG(st.st_mode)) return 1;
    if (!S_ISLNK(st.st_mode)) return 0;
    char target[NN_MODEL_PATH_MAX];
    const ssize_t n = readlink(path, target, sizeof target - 1);
    if (n <= 0 || (size_t)n >= sizeof target - 1) return 0;
    target[n] = 0;
    if (target[0] == '/') return 0;
    char base[NN_MODEL_PATH_MAX];
    const int base_len = snprintf(base, sizeof base, "snapshots/%s", sha);
    if (base_len < 0 || (size_t)base_len >= sizeof base) return 0;
    const char *slash = strrchr(name, '/');
    if (slash && snprintf(base + base_len, sizeof base - (size_t)base_len, "/%.*s", (int)(slash - name), name) >=
                     (int)(sizeof base - (size_t)base_len))
        return 0;
    char resolved[NN_MODEL_PATH_MAX];
    if (resolve_rel(resolved, sizeof resolved, base, target) != 0) return 0;
    static const char blobs[] = "blobs/";
    if (strncmp(resolved, blobs, sizeof blobs - 1) != 0) return 0;
    const char *blob = resolved + sizeof blobs - 1;
    if (!blob_ok(blob)) return 0;
    char blob_dir[NN_MODEL_PATH_MAX], blob_file[NN_MODEL_PATH_MAX];
    if (path_join(blob_dir, sizeof blob_dir, dir, "blobs") != 0 || !real_dirs(blob_dir)) return 0;
    if (join3(blob_file, sizeof blob_file, dir, "blobs", blob) != 0) return 0;
    return lstat(blob_file, &st) == 0 && S_ISREG(st.st_mode);
}

/* Complete only when every needed file is there: the weights are the index and
 * every shard it names when the repo has an index, model.safetensors otherwise. */
static int snapshot_ok(const char *dir, const char *sha) {
    char snapshot[NN_MODEL_PATH_MAX], index[NN_MODEL_PATH_MAX];
    if (snapshot_path(snapshot, sizeof snapshot, dir, sha) != 0) return 0;
    if (!real_dirs(dir) || !real_dirs(snapshot)) return 0;
    for (size_t i = 0; i < sizeof NEEDED / sizeof NEEDED[0]; i++)
        if (!weight_name(NEEDED[i]) && !entry_ok(dir, sha, NEEDED[i])) return 0;
    if (path_join(index, sizeof index, snapshot, "model.safetensors.index.json") != 0) return 0;
    struct stat st;
    if (lstat(index, &st) == 0) {
        if (!entry_ok(dir, sha, "model.safetensors.index.json")) return 0;
        name_list_t shards;
        if (index_shards(index, &shards, NULL, 0) != 0) return 0;
        int ok = shards.n > 0;
        for (size_t i = 0; i < shards.n && ok; i++) ok = entry_ok(dir, sha, shards.names[i]);
        names_free(&shards);
        return ok;
    }
    return entry_ok(dir, sha, "model.safetensors");
}

/* Counts regular files, and links only when they resolve into blobs, so an extra link in a snapshot
 * cannot make list report bytes from outside the cache. */
static long long dir_size(const char *path, const char *blobs, int depth) {
    struct stat st;
    if (depth > 8 || lstat(path, &st) != 0) return 0;
    if (S_ISREG(st.st_mode)) return (long long)st.st_size;
    if (S_ISLNK(st.st_mode)) {
        char real[PATH_MAX];
        if (!realpath(path, real) || !under(real, blobs)) return 0;
        return regular_size(real) > 0 ? regular_size(real) : 0;
    }
    if (!S_ISDIR(st.st_mode)) return 0;
    DIR *d = opendir(path);
    if (!d) return 0;
    long long total = 0;
    struct dirent *entry;
    while ((entry = readdir(d))) {
        if (!strcmp(entry->d_name, ".") || !strcmp(entry->d_name, "..")) continue;
        char child[NN_MODEL_PATH_MAX];
        if (path_join(child, sizeof child, path, entry->d_name) != 0) continue;
        total += dir_size(child, blobs, depth + 1);
    }
    closedir(d);
    return total;
}

int nn_model_cached(const char *repo, char *out, size_t outsz, long long *bytes) {
    char dir[NN_MODEL_PATH_MAX];
    if (repo_path(dir, sizeof dir, repo) != 0) return -1;
    char sha[41];
    if (read_ref(dir, sha, sizeof sha) != 0) return -1;
    if (!snapshot_ok(dir, sha)) return -1;
    char snapshot[NN_MODEL_PATH_MAX];
    if (snapshot_path(snapshot, sizeof snapshot, dir, sha) != 0) return -1;
    if (out && copy_path(snapshot, out, outsz, NULL, 0) != 0) return -1;
    char blobs[NN_MODEL_PATH_MAX], real_blobs[PATH_MAX];
    if (bytes)
        *bytes = path_join(blobs, sizeof blobs, dir, "blobs") == 0 && realpath(blobs, real_blobs)
                     ? dir_size(snapshot, real_blobs, 0)
                     : 0;
    return 0;
}

const char *nn_model_alias_repo(const char *spec) {
    if (!spec) return NULL;
    for (size_t i = 0; i < sizeof ALIASES / sizeof ALIASES[0]; i++)
        if (!strcmp(spec, ALIASES[i].alias)) return ALIASES[i].repo;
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

int nn_model_needed(const char *name) {
    if (!name) return 0;
    for (size_t i = 0; i < sizeof NEEDED / sizeof NEEDED[0]; i++)
        if (!strcmp(name, NEEDED[i])) return 1;
    return 0;
}

int nn_model_prepare_write(const char *path, char *err, size_t errsz) {
    char parent[NN_MODEL_PATH_MAX];
    dir_of(path, parent, sizeof parent);
    if (mkdir_p(parent) != 0) return fail(err, errsz, "cannot create %s: %s", parent, strerror(errno));
    struct stat st;
    if (lstat(path, &st) == 0) {
        if (!S_ISREG(st.st_mode) && unlink(path) != 0)
            return fail(err, errsz, "cannot remove %s: %s", path, strerror(errno));
    } else if (errno != ENOENT) {
        return fail(err, errsz, "cannot inspect %s: %s", path, strerror(errno));
    }
    return 0;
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
    for (size_t i = 0; i < f->n; i++) {
        free(f->files[i].name);
        free(f->files[i].blob);
        free(f->files[i].sha256);
    }
    free(f->files);
    memset(f, 0, sizeof *f);
}

int nn_model_parse_hf(const char *json, nn_model_files_t *out, char *err, size_t errsz) {
    memset(out, 0, sizeof *out);
    if (!json) return fail(err, errsz, "invalid Hugging Face response");
    nn_jdom_t *root = NULL;
    char jerr[256];
    if (nn_jdom_parse(json, strlen(json), &root, jerr, sizeof jerr) != 0)
        return fail(err, errsz, "invalid Hugging Face response: %s", jerr);
    const nn_jdom_t *error = nn_jdom_get(root, "error");
    if (error && error->type == NN_JDOM_STR) {
        char msg[512];
        snprintf(msg, sizeof msg, "%.*s", (int)error->text_len, error->text);
        nn_jdom_free(root);
        return fail(err, errsz, "Hugging Face: %s", msg);
    }
    const nn_jdom_t *sha = nn_jdom_get(root, "sha");
    if (sha && sha->type == NN_JDOM_STR && sha->text_len < sizeof out->sha) {
        memcpy(out->sha, sha->text, sha->text_len);
        out->sha[sha->text_len] = 0;
        if (!sha_ok(out->sha)) out->sha[0] = 0;
    }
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
        if (!item || item->type != NN_JDOM_OBJ) continue;
        const nn_jdom_t *name = nn_jdom_get(item, "rfilename");
        if (!name || name->type != NN_JDOM_STR) continue;
        const nn_jdom_t *lfs = nn_jdom_get(item, "lfs");
        const int has_lfs = lfs && lfs->type == NN_JDOM_OBJ;
        nn_model_file_t *f = &out->files[out->n];
        f->name = copy_text(name);
        if (!f->name) goto oom;
        if (has_lfs) {
            /* An LFS file is named in blobs/ by its sha256; a blobId would name a
             * different object, so a reply without the sha256 is never usable. */
            const nn_jdom_t *sum = nn_jdom_get(lfs, "sha256");
            if (!hex_str(sum, 64)) {
                fail(err, errsz, "Hugging Face did not report the lfs sha256 of %s", f->name);
                goto bad;
            }
            f->sha256 = copy_text(sum);
            f->blob = copy_text(sum);
            if (!f->sha256 || !f->blob) goto oom;
        } else {
            const nn_jdom_t *oid = nn_jdom_get(item, "blobId");
            if (oid && oid->type == NN_JDOM_STR) {
                f->blob = copy_text(oid);
                if (!f->blob) goto oom;
            }
        }
        const nn_jdom_t *size = nn_jdom_get(item, "size");
        if (!size && has_lfs) size = nn_jdom_get(lfs, "size");
        if (parse_size(size, &f->size) != 0) {
            fail(err, errsz, "Hugging Face reported an invalid size for %s", f->name);
            goto bad;
        }
        out->n++;
    }
    nn_jdom_free(root);
    return 0;

oom:
    fail(err, errsz, "out of memory");

bad:
    free(out->files[out->n].name);
    free(out->files[out->n].blob);
    free(out->files[out->n].sha256);
    memset(&out->files[out->n], 0, sizeof out->files[out->n]);
    nn_jdom_free(root);
    nn_model_files_free(out);
    return -1;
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

/* curl reads its config from stdin, so a token never appears in the curl
 * process's argv, which other users on the machine can read. */
static char *bearer_config(const char *token) {
    static const char head[] = "header = \"Authorization: Bearer ";
    char *cfg = malloc(sizeof head + 3 + 2 * strlen(token));
    if (!cfg) return NULL;
    memcpy(cfg, head, sizeof head - 1);
    char *p = cfg + sizeof head - 1;
    for (const unsigned char *q = (const unsigned char *)token; *q; q++) {
        if (*q < 0x20 || *q == 0x7f) {
            free(cfg);
            return NULL;
        }
        if (*q == '"' || *q == '\\') *p++ = '\\';
        *p++ = (char)*q;
    }
    *p++ = '"';
    *p++ = '\n';
    *p = 0;
    return cfg;
}

#define CURL_BAD_TOKEN (-2)

static int curl_spawn(char **argv, const char *cfg) {
    posix_spawn_file_actions_t actions;
    if (posix_spawn_file_actions_init(&actions) != 0) return -1;
    int fds[2] = {-1, -1};
    if (cfg) {
        if (pipe(fds) != 0) {
            posix_spawn_file_actions_destroy(&actions);
            return -1;
        }
        posix_spawn_file_actions_adddup2(&actions, fds[0], STDIN_FILENO);
        if (fds[0] != STDIN_FILENO) posix_spawn_file_actions_addclose(&actions, fds[0]);
        /* The write end stays open until the spawn returns: a file action may
         * only name a descriptor that is still open. */
        posix_spawn_file_actions_addclose(&actions, fds[1]);
        const size_t len = strlen(cfg);
        if (write(fds[1], cfg, len) != (ssize_t)len) {
            close(fds[0]);
            close(fds[1]);
            posix_spawn_file_actions_destroy(&actions);
            return -1;
        }
    }
    pid_t pid;
    int status;
    const int spawned = posix_spawn(&pid, "/usr/bin/curl", &actions, NULL, argv, environ);
    if (cfg) {
        close(fds[0]);
        close(fds[1]);
    }
    posix_spawn_file_actions_destroy(&actions);
    if (spawned != 0) return -1;
    if (waitpid(pid, &status, 0) < 0) return -1;
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

static int curl_run(const char *url, const char *out, int resume, int progress) {
    char *cfg = NULL;
    const char *token = hf_token();
    if (token) {
        cfg = bearer_config(token);
        if (!cfg) return CURL_BAD_TOKEN;
    }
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
    if (cfg) {
        argv[n++] = "-K";
        argv[n++] = "-";
    }
    if (resume) {
        argv[n++] = "-C";
        argv[n++] = "-";
    }
    argv[n++] = "-o";
    argv[n++] = (char *)out;
    argv[n++] = (char *)url;
    argv[n] = NULL;
    const int rc = curl_spawn(argv, cfg);
    free(cfg);
    return rc;
}

static int api_get(const char *repo, nn_model_files_t *out, char *err, size_t errsz) {
    char url[NN_MODEL_PATH_MAX + 128];
    snprintf(url, sizeof url, "https://huggingface.co/api/models/%s/revision/main?blobs=true", repo);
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
        if (rc == CURL_BAD_TOKEN) return fail(err, errsz, "HF_TOKEN cannot be sent as an HTTP header");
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

static int disk_check(const char *dir, long long need, char *err, size_t errsz) {
    struct statfs st;
    if (statfs(dir, &st) != 0) return 0;
    const long long freeb = (long long)st.f_bavail * (long long)st.f_bsize;
    if (need <= freeb && freeb - need >= 1LL << 30) return 0;
    char need_s[32], free_s[32];
    human_size(need, need_s, sizeof need_s);
    human_size(freeb, free_s, sizeof free_s);
    return fail(err, errsz, "not enough disk space in %s: need about %s, %s free", dir, need_s, free_s);
}

static int sha256_file(const char *path, char hex[65]) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    nn_sha256_t c;
    nn_sha256_init(&c);
    uint8_t buf[1 << 20];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) nn_sha256_update(&c, buf, n);
    const int bad = ferror(f);
    fclose(f);
    if (bad) return -1;
    uint8_t digest[32];
    nn_sha256_final(&c, digest);
    for (size_t i = 0; i < sizeof digest; i++) snprintf(hex + 2 * i, 3, "%02x", digest[i]);
    hex[64] = 0;
    return 0;
}

static int check_file(const char *path, const nn_model_file_t *file, char *err, size_t errsz) {
    const long long got = regular_size(path);
    if (got != file->size)
        return fail(err, errsz, "size mismatch for %s: got %lld bytes, expected %lld", file->name, got, file->size);
    if (!file->sha256) return 0;
    char hex[65];
    if (sha256_file(path, hex) != 0) return fail(err, errsz, "cannot hash %s", path);
    if (strcmp(hex, file->sha256) != 0)
        return fail(err, errsz, "sha256 mismatch for %s: got %s, expected %s", file->name, hex, file->sha256);
    return 0;
}

static int blob_path(char *out, size_t outsz, const char *dir, const char *blob) {
    return join3(out, outsz, dir, "blobs", blob);
}

static int file_ready(const nn_model_file_t *file, char *err, size_t errsz) {
    if (file->size <= 0) return fail(err, errsz, "Hugging Face did not report the size of %s", file->name);
    if (!file->blob || !blob_ok(file->blob))
        return fail(err, errsz, "Hugging Face did not report a blob id for %s", file->name);
    return 0;
}

static int
ensure_blob(const char *repo, const nn_model_file_t *file, const char *sha, const char *dir, char *err, size_t errsz) {
    char dest[NN_MODEL_PATH_MAX];
    if (blob_path(dest, sizeof dest, dir, file->blob) != 0)
        return fail(err, errsz, "path is too long for %s", file->name);
    if (nn_model_prepare_write(dest, err, errsz) != 0) return -1;
    const long long have = regular_size(dest);
    if (have == file->size) return 0;
    if (have >= 0 && unlink(dest) != 0) return fail(err, errsz, "cannot replace %s: %s", dest, strerror(errno));
    char part[NN_MODEL_PATH_MAX + 8];
    if (snprintf(part, sizeof part, "%s.incomplete", dest) >= (int)sizeof part)
        return fail(err, errsz, "path is too long for %s", file->name);
    /* A stale download may be a symlink; it is removed, never written through. */
    if (nn_model_prepare_write(part, err, errsz) != 0) return -1;
    long long part_size = regular_size(part);
    if (part_size > file->size) {
        unlink(part);
        part_size = -1;
    }
    if (part_size == file->size) {
        if (check_file(part, file, err, errsz) != 0) {
            unlink(part);
            return -1;
        }
        if (rename(part, dest) != 0) return fail(err, errsz, "cannot finish %s: %s", dest, strerror(errno));
        return 0;
    }
    char *encoded = url_encode(file->name);
    if (!encoded) return fail(err, errsz, "out of memory");
    char url[NN_MODEL_PATH_MAX * 3 + 256];
    const int url_len = snprintf(url, sizeof url, "https://huggingface.co/%s/resolve/%s/%s", repo, sha, encoded);
    free(encoded);
    if (url_len >= (int)sizeof url) return fail(err, errsz, "url is too long for %s", file->name);
    char size_s[32];
    human_size(file->size, size_s, sizeof size_s);
    fprintf(stderr, "  %s (%s)\n", file->name, size_s);
    const int rc = curl_run(url, part, part_size > 0, 1);
    if (rc == CURL_BAD_TOKEN) return fail(err, errsz, "HF_TOKEN cannot be sent as an HTTP header");
    if (rc != 0) return fail(err, errsz, "download failed for %s (curl exit %d); rerun to resume", file->name, rc);
    if (check_file(part, file, err, errsz) != 0) {
        unlink(part);
        return -1;
    }
    if (rename(part, dest) != 0) return fail(err, errsz, "cannot finish %s: %s", dest, strerror(errno));
    return 0;
}

static int snapshot_link(const char *snapshot, const nn_model_file_t *file, char *err, size_t errsz) {
    char path[NN_MODEL_PATH_MAX];
    if (path_join(path, sizeof path, snapshot, file->name) != 0)
        return fail(err, errsz, "path is too long for %s", file->name);
    if (nn_model_prepare_write(path, err, errsz) != 0) return -1;
    int up = 2;
    for (const char *p = file->name; *p; p++)
        if (*p == '/') up++;
    char target[NN_MODEL_PATH_MAX];
    size_t used = 0;
    for (int i = 0; i < up; i++) {
        if (used + 3 >= sizeof target) return fail(err, errsz, "path is too long for %s", file->name);
        memcpy(target + used, "../", 3);
        used += 3;
    }
    const int n = snprintf(target + used, sizeof target - used, "blobs/%s", file->blob);
    if (n < 0 || (size_t)n >= sizeof target - used) return fail(err, errsz, "path is too long for %s", file->name);
    if (unlink(path) != 0 && errno != ENOENT) return fail(err, errsz, "cannot replace %s: %s", path, strerror(errno));
    if (symlink(target, path) != 0) return fail(err, errsz, "cannot link %s: %s", path, strerror(errno));
    return 0;
}

/* refs/main holds the bare 40-character sha with no newline, the way
 * huggingface_hub writes and reads it. */
static int write_ref(const char *dir, const char *sha, char *err, size_t errsz) {
    char refs[NN_MODEL_PATH_MAX], path[NN_MODEL_PATH_MAX], tmp[NN_MODEL_PATH_MAX];
    if (path_join(refs, sizeof refs, dir, "refs") != 0) return fail(err, errsz, "path is too long");
    if (mkdir_p(refs) != 0) return fail(err, errsz, "cannot create %s: %s", refs, strerror(errno));
    if (path_join(path, sizeof path, refs, "main") != 0) return fail(err, errsz, "path is too long");
    if (snprintf(tmp, sizeof tmp, "%s/main-XXXXXX", refs) >= (int)sizeof tmp)
        return fail(err, errsz, "path is too long");
    const int fd = mkstemp(tmp);
    if (fd < 0) return fail(err, errsz, "cannot write %s: %s", tmp, strerror(errno));
    const size_t len = strlen(sha);
    size_t wrote = 0;
    while (wrote < len) {
        const ssize_t n = write(fd, sha + wrote, len - wrote);
        if (n <= 0) break;
        wrote += (size_t)n;
    }
    const int bad = wrote != len || fsync(fd) != 0;
    if (close(fd) != 0 || bad) {
        unlink(tmp);
        return fail(err, errsz, "cannot write %s", tmp);
    }
    if (rename(tmp, path) != 0) {
        unlink(tmp);
        return fail(err, errsz, "cannot write %s: %s", path, strerror(errno));
    }
    return 0;
}

static int lock_model(const char *dir, char *err, size_t errsz) {
    char path[NN_MODEL_PATH_MAX];
    if (path_join(path, sizeof path, dir, ".lock") != 0) return fail(err, errsz, "path is too long");
    const int fd = open(path, O_CREAT | O_RDWR | O_NOFOLLOW, 0644);
    if (fd < 0) return fail(err, errsz, "cannot open %s: %s", path, strerror(errno));
    if (flock(fd, LOCK_EX | LOCK_NB) != 0) {
        fprintf(stderr, "waiting for another nomnom process to finish downloading this model...\n");
        if (flock(fd, LOCK_EX) != 0) {
            close(fd);
            return fail(err, errsz, "cannot lock %s: %s", path, strerror(errno));
        }
    }
    return fd;
}

static size_t find_file(const nn_model_files_t *files, const char *name) {
    for (size_t i = 0; i < files->n; i++)
        if (!strcmp(files->files[i].name, name)) return i;
    return files->n;
}

static int ensure_repo(const char *repo, char *out, size_t outsz, char *err, size_t errsz) {
    char dir[NN_MODEL_PATH_MAX];
    if (repo_path(dir, sizeof dir, repo) != 0) return fail(err, errsz, "model cache path is too long");
    if (nn_model_cached(repo, out, outsz, NULL) == 0) return 0;

    nn_model_files_t files;
    if (api_get(repo, &files, err, errsz) != 0) return -1;
    int rc = -1;
    int lock_fd = -1;
    nn_model_file_t const **needed = NULL;
    char *taken = NULL;
    name_list_t shards;
    memset(&shards, 0, sizeof shards);

    if (files.gated && !hf_token()) {
        fail(err, errsz, "model %s is gated; accept the license at https://huggingface.co/%s and set HF_TOKEN", repo,
             repo);
        goto done;
    }
    if (!files.sha[0]) {
        fail(err, errsz, "the Hugging Face response for %s has no commit sha", repo);
        goto done;
    }
    if (mkdir_p(dir) != 0) {
        fail(err, errsz, "cannot create %s: %s", dir, strerror(errno));
        goto done;
    }
    lock_fd = lock_model(dir, err, errsz);
    if (lock_fd < 0) goto done;
    if (nn_model_cached(repo, out, outsz, NULL) == 0) {
        rc = 0;
        goto done;
    }

    needed = calloc(files.n ? files.n : 1, sizeof *needed);
    taken = calloc(files.n ? files.n : 1, 1);
    if (!needed || !taken) {
        fail(err, errsz, "out of memory");
        goto done;
    }
    const size_t idx = find_file(&files, "model.safetensors.index.json");
    const int use_index = idx < files.n;
    size_t n_needed = 0;
    for (size_t i = 0; i < files.n; i++) {
        if (!nn_model_safe_path(files.files[i].name)) {
            fail(err, errsz, "unsafe file name in %s: %s", repo, files.files[i].name);
            goto done;
        }
        if (!nn_model_needed(files.files[i].name)) continue;
        /* An index describes every shard; model.safetensors is only the layout
         * when the repo has no index. */
        if (!strcmp(files.files[i].name, "model.safetensors") && use_index) continue;
        taken[i] = 1;
        needed[n_needed++] = &files.files[i];
    }
    for (size_t i = 0; i < sizeof NEEDED / sizeof NEEDED[0]; i++) {
        if (weight_name(NEEDED[i])) continue;
        if (find_file(&files, NEEDED[i]) >= files.n) {
            fail(err, errsz, "%s is missing %s, which nomnom needs to open the checkpoint", repo, NEEDED[i]);
            goto done;
        }
    }

    if (use_index) {
        if (file_ready(&files.files[idx], err, errsz) != 0) goto done;
        if (ensure_blob(repo, &files.files[idx], files.sha, dir, err, errsz) != 0) goto done;
        char blob[NN_MODEL_PATH_MAX];
        if (blob_path(blob, sizeof blob, dir, files.files[idx].blob) != 0) {
            fail(err, errsz, "path is too long for %s", files.files[idx].name);
            goto done;
        }
        if (index_shards(blob, &shards, err, errsz) != 0) goto done;
        for (size_t i = 0; i < shards.n; i++) {
            const size_t j = find_file(&files, shards.names[i]);
            if (j >= files.n) {
                fail(err, errsz, "model.safetensors.index.json in %s lists %s, which the repository does not have",
                     repo, shards.names[i]);
                goto done;
            }
            if (taken[j]) continue;
            taken[j] = 1;
            needed[n_needed++] = &files.files[j];
        }
    } else if (find_file(&files, "model.safetensors") >= files.n) {
        fail(err, errsz, "model %s has no model.safetensors or model.safetensors.index.json", repo);
        goto done;
    }

    long long total = 0, missing = 0;
    for (size_t i = 0; i < n_needed; i++) {
        const nn_model_file_t *f = needed[i];
        if (file_ready(f, err, errsz) != 0) goto done;
        if (total > LLONG_MAX - f->size) {
            fail(err, errsz, "the size of the files in %s is out of range", repo);
            goto done;
        }
        total += f->size;
        char blob[NN_MODEL_PATH_MAX];
        if (blob_path(blob, sizeof blob, dir, f->blob) != 0) {
            fail(err, errsz, "path is too long for %s", f->name);
            goto done;
        }
        if (regular_size(blob) == f->size) continue;
        char part[NN_MODEL_PATH_MAX + 16];
        snprintf(part, sizeof part, "%s.incomplete", blob);
        const long long got = regular_size(part);
        const long long lack = got > 0 && got <= f->size ? f->size - got : f->size;
        if (missing > LLONG_MAX - lack) {
            fail(err, errsz, "the size of the files in %s is out of range", repo);
            goto done;
        }
        missing += lack;
    }
    if (missing > 0 && disk_check(dir, missing, err, errsz) != 0) goto done;
    char total_s[32];
    human_size(total, total_s, sizeof total_s);
    if (missing > 0) fprintf(stderr, "model: downloading %s (%s, %zu files) into %s\n", repo, total_s, n_needed, dir);
    for (size_t i = 0; i < n_needed; i++)
        if (ensure_blob(repo, needed[i], files.sha, dir, err, errsz) != 0) goto done;

    char snapshot[NN_MODEL_PATH_MAX];
    if (snapshot_path(snapshot, sizeof snapshot, dir, files.sha) != 0) {
        fail(err, errsz, "path is too long");
        goto done;
    }
    if (mkdir_p(snapshot) != 0) {
        fail(err, errsz, "cannot create %s: %s", snapshot, strerror(errno));
        goto done;
    }
    for (size_t i = 0; i < n_needed; i++)
        if (snapshot_link(snapshot, needed[i], err, errsz) != 0) goto done;
    if (write_ref(dir, files.sha, err, errsz) != 0) goto done;
    if (!snapshot_ok(dir, files.sha)) {
        fail(err, errsz, "the snapshot of %s is incomplete after downloading", repo);
        goto done;
    }
    rc = copy_path(snapshot, out, outsz, err, errsz);

done:
    names_free(&shards);
    free(needed);
    free(taken);
    if (lock_fd >= 0) {
        flock(lock_fd, LOCK_UN);
        close(lock_fd);
    }
    nn_model_files_free(&files);
    return rc;
}

int nn_model_resolve(const char *spec, char *out, size_t outsz, char *err, size_t errsz) {
    if (!spec || !*spec) return fail(err, errsz, "missing model");
    const nn_model_kind_t kind = nn_model_kind(spec);
    if (kind == NN_MODEL_KIND_PATH) return copy_path(spec, out, outsz, err, errsz);
    if (kind == NN_MODEL_KIND_UNKNOWN) {
        if (strchr(spec, '/'))
            return fail(err, errsz, "'%s' is not a local directory or a valid org/repo model id", spec);
        return fail(err, errsz,
                    "unknown model '%s'; use an alias (inkling-2-mini), an org/repo id, or a checkpoint directory",
                    spec);
    }
    const char *repo = kind == NN_MODEL_KIND_ALIAS ? nn_model_alias_repo(spec) : spec;
    return ensure_repo(repo, out, outsz, err, errsz);
}

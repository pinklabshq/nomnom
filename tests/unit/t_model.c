/* t_model - model specs classify and resolve against the Hugging Face hub cache. */
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../apps/nomnom/model.h"

#include "check.h"

static const char *API =
    "{\"sha\":\"0123456789abcdef0123456789abcdef01234567\",\"gated\":false,\"siblings\":["
    "{\"rfilename\":\"config.json\",\"blobId\":\"1111111111111111111111111111111111111111\",\"size\":12},"
    "{\"rfilename\":\"model.safetensors\",\"blobId\":\"2222222222222222222222222222222222222222\",\"size\":19530000000,"
    "\"lfs\":{\"sha256\":\"3333333333333333333333333333333333333333333333333333333333333333\",\"size\":19530000000}},"
    "{\"rfilename\":\"mtp.safetensors\",\"blobId\":\"4444444444444444444444444444444444444444\",\"size\":640000000}]}";

static char g_tmp[NN_MODEL_PATH_MAX];
static char g_cache[NN_MODEL_PATH_MAX];

#define CONFIG "{}\n"
#define GENCFG "{\"g\":1}\n"
#define TOKCFG "{\"t\":1}\n"
#define TIKTOK "tokenizer bytes\n"
#define INDEX                                                                                                          \
    "{\"weight_map\":{\"a\":\"model-00001-of-00002.safetensors\",\"b\":\"model-00002-of-00002.safetensors\","          \
    "\"c\":\"model-00001-of-00002.safetensors\"}}"
#define SHARD1 "shard one\n"
#define SHARD2 "shard two\n"
#define WEIGHTS "single file weights\n"

#define REPO "models--org--repo"
#define SHA "0123456789abcdef0123456789abcdef01234567"
#define PLAIN "models--org--plain"
#define SHA_PLAIN "fedcba9876543210fedcba9876543210fedcba98"
#define SYMBLOBS "models--org--symblobs"
#define SHA_SYMBLOBS "1111222233334444555566667777888899990000"
#define SYMTOK "models--org--symtok"
#define SHA_SYMTOK "0000111122223333444455556666777788889999"

/* Blob names are etags: the 40-digit git blob id, or the 64-digit LFS sha256. */
#define B1 "0000000000000000000000000000000000000001"
#define B2 "0000000000000000000000000000000000000002"
#define B3 "0000000000000000000000000000000000000003"
#define B4 "0000000000000000000000000000000000000004"
#define B5 "0000000000000000000000000000000000000005"
#define B6 "0000000000000000000000000000000000000006"
#define B7 "0000000000000000000000000000000000000007"
#define B8 "0000000000000000000000000000000000000008"
#define B9 "0000000000000000000000000000000000000009"
#define C1 "0000000000000000000000000000000000000011"
#define C2 "0000000000000000000000000000000000000012"
#define C3 "0000000000000000000000000000000000000013"
#define C4 "0000000000000000000000000000000000000014"
#define C5 "0000000000000000000000000000000000000015"

static void join(char *out, size_t outsz, const char *a, const char *b) { snprintf(out, outsz, "%s/%s", a, b); }

static void make_dirs(const char *path) {
    char tmp[NN_MODEL_PATH_MAX];
    snprintf(tmp, sizeof tmp, "%s", path);
    for (char *p = tmp + 1; *p; p++) {
        if (*p != '/') continue;
        *p = 0;
        mkdir(tmp, 0755);
        *p = '/';
    }
    mkdir(tmp, 0755);
}

static int write_file(const char *path, const char *text) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    const size_t n = strlen(text);
    const int wrote = fwrite(text, 1, n, f) == n;
    return fclose(f) == 0 && wrote ? 0 : -1;
}

static int file_is(const char *path, const char *text) {
    char buf[256];
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    const size_t n = fread(buf, 1, sizeof buf - 1, f);
    fclose(f);
    buf[n] = 0;
    return !strcmp(buf, text);
}

static int exists(const char *path) {
    struct stat st;
    return lstat(path, &st) == 0;
}

static int add_blob(const char *repo_dir, const char *name, const char *text) {
    char dir[NN_MODEL_PATH_MAX], path[NN_MODEL_PATH_MAX];
    snprintf(dir, sizeof dir, "%s/blobs", repo_dir);
    make_dirs(dir);
    snprintf(path, sizeof path, "%s/%s", dir, name);
    return write_file(path, text);
}

static char *snapshot_file(const char *repo_dir, const char *sha, const char *name) {
    static char path[NN_MODEL_PATH_MAX];
    snprintf(path, sizeof path, "%s/snapshots/%s/%s", repo_dir, sha, name);
    return path;
}

static int add_snapshot_link(const char *repo_dir, const char *sha, const char *name, const char *blob) {
    char parent[NN_MODEL_PATH_MAX], target[NN_MODEL_PATH_MAX];
    snprintf(parent, sizeof parent, "%s", snapshot_file(repo_dir, sha, name));
    char *slash = strrchr(parent, '/');
    *slash = 0;
    make_dirs(parent);
    int up = 2;
    for (const char *p = name; *p; p++)
        if (*p == '/') up++;
    size_t used = 0;
    for (int i = 0; i < up; i++) used += (size_t)snprintf(target + used, sizeof target - used, "../");
    snprintf(target + used, sizeof target - used, "blobs/%s", blob);
    unlink(snapshot_file(repo_dir, sha, name));
    return symlink(target, snapshot_file(repo_dir, sha, name));
}

/* refs/main holds the bare sha, as huggingface_hub writes it. */
static int add_ref(const char *repo_dir, const char *text) {
    char dir[NN_MODEL_PATH_MAX], path[NN_MODEL_PATH_MAX];
    snprintf(dir, sizeof dir, "%s/refs", repo_dir);
    make_dirs(dir);
    join(path, sizeof path, dir, "main");
    unlink(path);
    return write_file(path, text);
}

static char *temp_root(void) {
    const char *tmp = getenv("TMPDIR");
    if (!tmp || !*tmp) tmp = "/tmp";
    char *path = malloc(NN_MODEL_PATH_MAX);
    if (!path) return NULL;
    snprintf(path, NN_MODEL_PATH_MAX, "%s/nomnom-t_model-XXXXXX", tmp);
    if (!mkdtemp(path)) {
        free(path);
        return NULL;
    }
    return path;
}

/* A repo laid out like huggingface_hub's: refs/main, snapshots/{sha}/{file}
 * symlinks to blobs/{etag}. The two-shard repo also has mtp.safetensors, which
 * the resolver never needs. */
static int build_index_repo(void) {
    char dir[NN_MODEL_PATH_MAX];
    join(dir, sizeof dir, g_cache, REPO);
    make_dirs(dir);
    if (add_blob(dir, B1, CONFIG) != 0 || add_blob(dir, B2, TOKCFG) != 0 || add_blob(dir, B3, TIKTOK) != 0 ||
        add_blob(dir, B4, INDEX) != 0 || add_blob(dir, B5, SHARD1) != 0 || add_blob(dir, B6, SHARD2) != 0 ||
        add_blob(dir, B7, GENCFG) != 0 || add_blob(dir, B8, "mtp\n") != 0)
        return -1;
    if (add_ref(dir, SHA) != 0) return -1;
    if (add_snapshot_link(dir, SHA, "config.json", B1) != 0 ||
        add_snapshot_link(dir, SHA, "tokenizer_config.json", B2) != 0 ||
        add_snapshot_link(dir, SHA, "tiktoken/tokenizer.model", B3) != 0 ||
        add_snapshot_link(dir, SHA, "model.safetensors.index.json", B4) != 0 ||
        add_snapshot_link(dir, SHA, "model-00001-of-00002.safetensors", B5) != 0 ||
        add_snapshot_link(dir, SHA, "model-00002-of-00002.safetensors", B6) != 0 ||
        add_snapshot_link(dir, SHA, "generation_config.json", B7) != 0 ||
        add_snapshot_link(dir, SHA, "mtp.safetensors", B8) != 0)
        return -1;
    return 0;
}

static int build_plain(const char *name, const char *sha) {
    char dir[NN_MODEL_PATH_MAX];
    join(dir, sizeof dir, g_cache, name);
    make_dirs(dir);
    if (add_blob(dir, C1, CONFIG) != 0 || add_blob(dir, C2, GENCFG) != 0 || add_blob(dir, C3, TOKCFG) != 0 ||
        add_blob(dir, C4, TIKTOK) != 0 || add_blob(dir, C5, WEIGHTS) != 0)
        return -1;
    if (add_ref(dir, sha) != 0) return -1;
    if (add_snapshot_link(dir, sha, "config.json", C1) != 0 ||
        add_snapshot_link(dir, sha, "generation_config.json", C2) != 0 ||
        add_snapshot_link(dir, sha, "tokenizer_config.json", C3) != 0 ||
        add_snapshot_link(dir, sha, "tiktoken/tokenizer.model", C4) != 0 ||
        add_snapshot_link(dir, sha, "model.safetensors", C5) != 0)
        return -1;
    return 0;
}

static int build_plain_repo(void) { return build_plain(PLAIN, SHA_PLAIN); }

int main(void) {
    CHECK(!strcmp(nn_model_alias_repo("inkling-2-mini"), "thinkingmachines/Inkling-2-Mini"),
          "the alias maps to the checkpoint repo");
    CHECK(nn_model_alias_repo("thinkingmachines/Inkling-2-Mini") == NULL, "a repo is not an alias");

    CHECK(nn_model_repo_ok("thinkingmachines/Inkling-2-Mini"), "a normal org/repo is valid");
    CHECK(nn_model_repo_ok("org/repo.name_1-2"), "repo names allow dots, underscores and dashes");
    CHECK(!nn_model_repo_ok("org"), "a bare name is not a repo");
    CHECK(!nn_model_repo_ok("org/repo/extra"), "three segments are not a repo");
    CHECK(!nn_model_repo_ok("org/../repo"), "dot-dot is rejected");
    CHECK(!nn_model_repo_ok("../repo/name"), "dot-dot segments are rejected");
    CHECK(!nn_model_repo_ok("org//repo"), "an empty segment is rejected");
    CHECK(!nn_model_repo_ok("org/repo name"), "spaces are rejected");

    CHECK(nn_model_safe_path("config.json"), "a plain file name is safe");
    CHECK(nn_model_safe_path("tiktoken/tokenizer.model"), "a nested file name is safe");
    CHECK(!nn_model_safe_path("../escape"), "a leading dot-dot is rejected");
    CHECK(!nn_model_safe_path("a/../../escape"), "an inner dot-dot is rejected");
    CHECK(!nn_model_safe_path("/etc/passwd"), "an absolute path is rejected");
    CHECK(!nn_model_safe_path("a//b"), "an empty segment is rejected");
    CHECK(!nn_model_safe_path(""), "an empty name is rejected");

    CHECK(nn_model_kind("inkling-2-mini") == NN_MODEL_KIND_ALIAS, "an alias classifies as an alias");
    CHECK(nn_model_kind("thinkingmachines/Inkling-2-Mini") == NN_MODEL_KIND_REPO, "org/repo classifies as a repo");
    CHECK(nn_model_kind("./not-a-file") == NN_MODEL_KIND_UNKNOWN, "a missing relative path is unknown");

    char *tmp = temp_root();
    CHECK(tmp != NULL, "create a temporary directory");
    if (!tmp) return 1;
    snprintf(g_tmp, sizeof g_tmp, "%s", tmp);
    snprintf(g_cache, sizeof g_cache, "%s/cache", tmp);
    make_dirs(g_cache);

    char dir[NN_MODEL_PATH_MAX], file[NN_MODEL_PATH_MAX], out[NN_MODEL_PATH_MAX], err[NN_MODEL_ERR_MAX];
    join(dir, sizeof dir, g_tmp, "checkpoint");
    make_dirs(dir);
    CHECK(nn_model_kind(dir) == NN_MODEL_KIND_PATH, "an existing directory classifies as a path");
    CHECK(nn_model_resolve(dir, out, sizeof out, err, sizeof err) == 0 && !strcmp(out, dir),
          "an existing directory resolves to itself");

    join(file, sizeof file, g_tmp, "model.nnq");
    CHECK(write_file(file, "not a checkpoint") == 0, "write a temporary file");
    CHECK(nn_model_kind(file) == NN_MODEL_KIND_PATH, "an existing file classifies as a path");
    CHECK(nn_model_resolve(file, out, sizeof out, err, sizeof err) == 0 && !strcmp(out, file),
          "an existing file resolves to itself");
    unlink(file);

    char home[NN_MODEL_PATH_MAX], hub[NN_MODEL_PATH_MAX], hf[NN_MODEL_PATH_MAX], want[NN_MODEL_PATH_MAX];
    join(home, sizeof home, g_tmp, "home");
    make_dirs(home);
    unsetenv("HF_HUB_CACHE");
    unsetenv("HF_HOME");
    setenv("HOME", home, 1);
    snprintf(want, sizeof want, "%s/.cache/huggingface/hub", home);
    CHECK(!strcmp(nn_model_cache_root(), want), "the default cache root is $HOME/.cache/huggingface/hub");
    join(hf, sizeof hf, g_tmp, "hf");
    make_dirs(hf);
    setenv("HF_HOME", hf, 1);
    snprintf(want, sizeof want, "%s/hub", hf);
    CHECK(!strcmp(nn_model_cache_root(), want), "HF_HOME selects its hub directory");
    join(hub, sizeof hub, g_tmp, "hub");
    make_dirs(hub);
    setenv("HF_HUB_CACHE", hub, 1);
    CHECK(!strcmp(nn_model_cache_root(), hub), "HF_HUB_CACHE wins over HF_HOME");
    setenv("HF_HUB_CACHE", g_cache, 1);

    nn_model_files_t files;
    CHECK(nn_model_parse_hf(API, &files, err, sizeof err) == 0, "a revision file list parses");
    CHECK(!strcmp(files.sha, "0123456789abcdef0123456789abcdef01234567"), "the commit sha is read");
    CHECK(files.n == 3, "all three files are kept");
    CHECK(files.gated == 0, "gated false is not gated");
    if (files.n == 3) {
        CHECK(!strcmp(files.files[0].name, "config.json") && files.files[0].size == 12, "name and size are read");
        CHECK(!strcmp(files.files[0].blob, "1111111111111111111111111111111111111111"),
              "a plain file's blob is its git blob id");
        CHECK(files.files[0].sha256 == NULL, "a plain file has no lfs sha256");
        CHECK(files.files[1].size == 19530000000LL, "large sizes are read");
        CHECK(!strcmp(files.files[1].blob, "3333333333333333333333333333333333333333333333333333333333333333"),
              "an lfs file's blob is its sha256");
        CHECK(!strcmp(files.files[1].sha256, files.files[1].blob), "an lfs file keeps its sha256");
        CHECK(!strcmp(files.files[2].name, "mtp.safetensors"), "the last file is kept");
    }
    nn_model_files_free(&files);

    CHECK(nn_model_parse_hf("{\"error\":\"Invalid username or password.\"}", &files, err, sizeof err) != 0,
          "an API error body is rejected");
    CHECK(strstr(err, "Invalid username") != NULL, "the API error message is kept");
    CHECK(nn_model_parse_hf("{\"gated\":\"auto\",\"sha\":\"abc\",\"siblings\":[{\"rfilename\":\"a\",\"size\":5}]}",
                            &files, err, sizeof err) == 0,
          "a gated file list parses");
    CHECK(files.gated == 1, "a gated string sets the flag");
    CHECK(files.sha[0] == 0, "a sha that is not 40 lowercase hex digits is dropped");
    CHECK(files.n == 1 && files.files[0].size == 5, "the gated list keeps its file");
    nn_model_files_free(&files);

    CHECK(nn_model_parse_hf("{\"gated\":false,\"siblings\":[]}", &files, err, sizeof err) == 0, "an empty list parses");
    CHECK(files.n == 0, "an empty list has no files");
    nn_model_files_free(&files);

    CHECK(nn_model_parse_hf("{", &files, err, sizeof err) != 0, "malformed JSON is rejected");
    CHECK(err[0] != 0, "malformed JSON sets an error");
    CHECK(nn_model_parse_hf("{\"gated\":false}", &files, err, sizeof err) != 0, "a missing file list is rejected");
    nn_model_files_free(&files);

    /* An lfs sibling is named by its sha256 in blobs/; blobId names another
     * object, so it is never a fallback. */
    CHECK(nn_model_parse_hf("{\"gated\":false,\"siblings\":[{\"rfilename\":\"w\","
                            "\"blobId\":\"1111111111111111111111111111111111111111\",\"size\":5,"
                            "\"lfs\":{\"size\":5}}]}",
                            &files, err, sizeof err) != 0,
          "an lfs file without a sha256 is rejected");
    CHECK(nn_model_parse_hf("{\"gated\":false,\"siblings\":[{\"rfilename\":\"w\","
                            "\"blobId\":\"1111111111111111111111111111111111111111\",\"size\":5,"
                            "\"lfs\":{\"sha256\":\"abc\",\"size\":5}}]}",
                            &files, err, sizeof err) != 0,
          "an lfs file with a short sha256 is rejected");

    static const char *const BAD_SIZE[] = {
        "{\"gated\":false,\"siblings\":[{\"rfilename\":\"a\",\"size\":-1}]}",
        "{\"gated\":false,\"siblings\":[{\"rfilename\":\"a\",\"size\":1.5}]}",
        "{\"gated\":false,\"siblings\":[{\"rfilename\":\"a\",\"size\":\"5\"}]}",
        "{\"gated\":false,\"siblings\":[{\"rfilename\":\"a\",\"size\":true}]}",
        "{\"gated\":false,\"siblings\":[{\"rfilename\":\"a\",\"size\":99999999999999999999}]}",
    };
    for (size_t i = 0; i < sizeof BAD_SIZE / sizeof BAD_SIZE[0]; i++)
        CHECK(nn_model_parse_hf(BAD_SIZE[i], &files, err, sizeof err) != 0, "an invalid size is rejected");

    CHECK(nn_model_needed("config.json"), "config.json is needed");
    CHECK(nn_model_needed("generation_config.json"), "generation_config.json is needed");
    CHECK(nn_model_needed("tokenizer_config.json"), "tokenizer_config.json is needed");
    CHECK(nn_model_needed("tiktoken/tokenizer.model"), "the tiktoken model is needed");
    CHECK(nn_model_needed("model.safetensors"), "model.safetensors is needed");
    CHECK(nn_model_needed("model.safetensors.index.json"), "the weight index is needed");
    CHECK(!nn_model_needed("special_tokens_map.json"), "special_tokens_map.json is not fetched");
    CHECK(!nn_model_needed("chat_template.jinja"), "chat_template.jinja is compiled in, not fetched");
    CHECK(!nn_model_needed("tiktoken/vocab.bpe"), "only the tokenizer model under tiktoken/ is needed");
    CHECK(!nn_model_needed("mtp.safetensors"), "mtp.safetensors is never needed");
    CHECK(!nn_model_needed("README.md"), "README.md is not needed");
    CHECK(!nn_model_needed("hf_quant_config.json"), "hf_quant_config.json is not needed");
    CHECK(!nn_model_needed("model-00001-of-00002.safetensors"), "shards come from the index, not the name");
    CHECK(!nn_model_needed("tiktoken/"), "an empty tiktoken path is not needed");
    CHECK(!nn_model_needed(NULL), "a NULL name is not needed");

    CHECK(build_index_repo() == 0, "build a fake two-shard cache");
    CHECK(build_plain_repo() == 0, "build a fake single-file cache");

    long long bytes = 0;
    char snapshot[NN_MODEL_PATH_MAX];
    CHECK(nn_model_cached("org/repo", snapshot, sizeof snapshot, &bytes) == 0, "a complete snapshot is cached");
    snprintf(want, sizeof want, "%s/%s/snapshots/%s", g_cache, REPO, SHA);
    CHECK(!strcmp(snapshot, want), "the snapshot path follows refs/main");
    const long long expected = (long long)(strlen(CONFIG) + strlen(TOKCFG) + strlen(TIKTOK) + strlen(INDEX) +
                                           strlen(SHARD1) + strlen(SHARD2) + strlen(GENCFG) + strlen("mtp\n"));
    CHECK(bytes == expected, "the size sums every file under the snapshot");

    CHECK(nn_model_cached("org/plain", out, sizeof out, NULL) == 0, "a single-file snapshot is cached");

    join(dir, sizeof dir, g_cache, REPO);
    char shard[NN_MODEL_PATH_MAX], index_file[NN_MODEL_PATH_MAX];
    snprintf(shard, sizeof shard, "%s/snapshots/%s/model-00002-of-00002.safetensors", dir, SHA);
    snprintf(index_file, sizeof index_file, "%s/snapshots/%s/model.safetensors.index.json", dir, SHA);

    /* The index names the weights when the repo has one; model.safetensors is
     * the layout only without an index. */
    CHECK(add_blob(dir, B9, WEIGHTS) == 0, "add a single-file weight blob");
    CHECK(add_snapshot_link(dir, SHA, "model.safetensors", B9) == 0, "add model.safetensors beside the index");
    unlink(shard);
    CHECK(nn_model_cached("org/repo", out, sizeof out, NULL) != 0,
          "a missing shard leaves the snapshot incomplete even with model.safetensors");
    CHECK(add_snapshot_link(dir, SHA, "model-00002-of-00002.safetensors", B6) == 0, "restore the second shard");
    CHECK(nn_model_cached("org/repo", out, sizeof out, NULL) == 0, "the restored shard completes the snapshot");
    unlink(index_file);
    CHECK(nn_model_cached("org/repo", out, sizeof out, NULL) == 0, "model.safetensors is used when there is no index");
    CHECK(add_snapshot_link(dir, SHA, "model.safetensors.index.json", B4) == 0, "restore the weight index");

    static const struct {
        const char *name;
        const char *blob;
    } REQUIRED[] = {
        {"config.json", B1},
        {"generation_config.json", B7},
        {"tokenizer_config.json", B2},
        {"tiktoken/tokenizer.model", B3},
    };
    for (size_t i = 0; i < sizeof REQUIRED / sizeof REQUIRED[0]; i++) {
        unlink(snapshot_file(dir, SHA, REQUIRED[i].name));
        CHECK(nn_model_cached("org/repo", out, sizeof out, NULL) != 0, "every needed file is required");
        CHECK(add_snapshot_link(dir, SHA, REQUIRED[i].name, REQUIRED[i].blob) == 0, "restore the needed file");
        CHECK(nn_model_cached("org/repo", out, sizeof out, NULL) == 0, "the restored file completes the snapshot");
    }

    char mtp[NN_MODEL_PATH_MAX];
    snprintf(mtp, sizeof mtp, "%s/snapshots/%s/mtp.safetensors", dir, SHA);
    unlink(mtp);
    CHECK(nn_model_cached("org/repo", out, sizeof out, NULL) == 0, "mtp.safetensors is not needed");

    /* refs/main is the bare 40-digit sha; a newline or any other length is not. */
    char ref[NN_MODEL_PATH_MAX];
    snprintf(ref, sizeof ref, "%s/refs/main", dir);
    struct stat st;
    CHECK(lstat(ref, &st) == 0 && st.st_size == 40, "refs/main holds the bare sha with no newline");
    CHECK(add_ref(dir, SHA "\n") == 0, "write a ref with a trailing newline");
    CHECK(nn_model_cached("org/repo", out, sizeof out, NULL) != 0, "a ref with a trailing newline is not a sha");
    CHECK(add_ref(dir, "0123456789ABCDEF0123456789ABCDEF01234567") == 0, "write an uppercase ref");
    CHECK(nn_model_cached("org/repo", out, sizeof out, NULL) != 0, "an uppercase ref is not a sha");
    CHECK(add_ref(dir, SHA "0") == 0, "write a 41-digit ref");
    CHECK(nn_model_cached("org/repo", out, sizeof out, NULL) != 0, "a 41-digit ref is not a sha");
    CHECK(add_ref(dir, "0123456789abcdef0123456789abcdef0123456") == 0, "write a 39-digit ref");
    CHECK(nn_model_cached("org/repo", out, sizeof out, NULL) != 0, "a 39-digit ref is not a sha");
    CHECK(add_ref(dir, SHA) == 0, "restore the ref");
    CHECK(nn_model_cached("org/repo", out, sizeof out, NULL) == 0, "the restored ref resolves the snapshot");

    /* Snapshot entries: regular files and links into blobs/ only. */
    char link[NN_MODEL_PATH_MAX], target[NN_MODEL_PATH_MAX];
    snprintf(link, sizeof link, "%s/snapshots/%s/config.json", dir, SHA);
    unlink(link);
    CHECK(symlink("../../../etc/passwd", link) == 0, "point config.json outside the repo");
    CHECK(nn_model_cached("org/repo", out, sizeof out, NULL) != 0, "a link escaping blobs/ leaves it incomplete");
    unlink(link);
    CHECK(symlink("../../refs/main", link) == 0, "point config.json at another file in the repo");
    CHECK(nn_model_cached("org/repo", out, sizeof out, NULL) != 0, "a link that is not into blobs/ is rejected");
    unlink(link);
    CHECK(symlink("../../blobs/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", link) == 0, "point config.json at no blob");
    CHECK(nn_model_cached("org/repo", out, sizeof out, NULL) != 0, "a dangling link leaves the snapshot incomplete");
    unlink(link);
    join(target, sizeof target, g_tmp, "config.json");
    CHECK(write_file(target, CONFIG) == 0, "write a file outside the cache");
    CHECK(symlink(target, link) == 0, "point config.json at an absolute path");
    CHECK(nn_model_cached("org/repo", out, sizeof out, NULL) != 0, "an absolute link is rejected");
    unlink(link);
    CHECK(write_file(link, CONFIG) == 0, "write config.json as a regular file");
    CHECK(nn_model_cached("org/repo", out, sizeof out, NULL) == 0, "a regular-file entry is accepted");
    CHECK(add_snapshot_link(dir, SHA, "config.json", B1) == 0, "restore the config link");

    /* Every directory from the cache root to a file must be real: a symlinked
     * blobs/ or a nested snapshot directory is never followed. */
    CHECK(build_plain(SYMBLOBS, SHA_SYMBLOBS) == 0, "build a repo for the symlinked blobs test");
    char moved[NN_MODEL_PATH_MAX], blobs_dir[NN_MODEL_PATH_MAX];
    join(dir, sizeof dir, g_cache, SYMBLOBS);
    join(moved, sizeof moved, dir, "real-blobs");
    join(blobs_dir, sizeof blobs_dir, dir, "blobs");
    CHECK(rename(blobs_dir, moved) == 0, "move blobs aside");
    CHECK(symlink("real-blobs", blobs_dir) == 0, "point blobs at a real directory through a symlink");
    CHECK(nn_model_cached("org/symblobs", out, sizeof out, NULL) != 0, "a symlinked blobs directory is refused");

    CHECK(build_plain(SYMTOK, SHA_SYMTOK) == 0, "build a repo for the symlinked tiktoken test");
    char tiktoken[NN_MODEL_PATH_MAX], tiktoken_real[NN_MODEL_PATH_MAX];
    join(dir, sizeof dir, g_cache, SYMTOK);
    snprintf(tiktoken, sizeof tiktoken, "%s/snapshots/%s/tiktoken", dir, SHA_SYMTOK);
    join(tiktoken_real, sizeof tiktoken_real, dir, "real-tiktoken");
    CHECK(rename(tiktoken, tiktoken_real) == 0, "move tiktoken aside");
    CHECK(symlink("../../real-tiktoken", tiktoken) == 0, "point tiktoken at a real directory through a symlink");
    CHECK(nn_model_cached("org/symtok", out, sizeof out, NULL) != 0,
          "a symlinked nested snapshot directory is refused");

    join(dir, sizeof dir, g_cache, REPO);

    /* A weight map that cannot name a shard is an error, not an empty shard list. */
    static const char *const BAD_INDEX[] = {
        "{\"weight_map\":{\"a\":\"model-00001-of-00002.safetensors\",\"b\":5}}",
        "{\"weight_map\":{\"a\":\"model-00001-of-00002.safetensors\",\"b\":\"\"}}",
        "{\"weight_map\":{\"a\":\"model-00001-of-00002.safetensors\",\"b\":\"model\\u0000-00002.safetensors\"}}",
        "{\"weight_map\":{\"a\":\"model-00001-of-00002.safetensors\",\"b\":\"../escape.safetensors\"}}",
    };
    for (size_t i = 0; i < sizeof BAD_INDEX / sizeof BAD_INDEX[0]; i++) {
        CHECK(add_blob(dir, B4, BAD_INDEX[i]) == 0, "write a malformed weight map");
        CHECK(nn_model_cached("org/repo", out, sizeof out, NULL) != 0, "a malformed weight map is rejected");
    }
    CHECK(add_blob(dir, B4, INDEX) == 0, "restore the weight map");
    CHECK(nn_model_cached("org/repo", out, sizeof out, NULL) == 0, "the restored weight map is accepted");

    join(dir, sizeof dir, g_cache, PLAIN);
    snprintf(link, sizeof link, "%s/snapshots/%s/model.safetensors", dir, SHA_PLAIN);
    unlink(link);
    CHECK(nn_model_cached("org/plain", out, sizeof out, NULL) != 0, "weights are required");
    CHECK(add_snapshot_link(dir, SHA_PLAIN, "model.safetensors", C5) == 0, "restore the weights");
    CHECK(nn_model_cached("org/plain", out, sizeof out, NULL) == 0, "the restored weights complete the snapshot");

    snprintf(ref, sizeof ref, "%s/refs/main", dir);
    unlink(ref);
    CHECK(nn_model_cached("org/plain", out, sizeof out, NULL) != 0, "a repo without refs/main is not cached");
    CHECK(add_ref(dir, SHA_PLAIN) == 0, "restore refs/main");
    CHECK(nn_model_cached("org/plain", out, sizeof out, NULL) == 0, "the restored snapshot is cached again");

    /* Writes never follow a symlink out of the cache. */
    char evil[NN_MODEL_PATH_MAX], outside[NN_MODEL_PATH_MAX], outside_blobs[NN_MODEL_PATH_MAX];
    join(evil, sizeof evil, g_cache, "models--org--evil");
    join(outside, sizeof outside, g_tmp, "outside");
    make_dirs(outside);
    CHECK(symlink(outside, evil) == 0, "point a repo directory at another directory");
    join(link, sizeof link, evil, "blobs/x.incomplete");
    CHECK(nn_model_prepare_write(link, err, sizeof err) != 0, "a symlinked cache directory is refused");
    join(outside_blobs, sizeof outside_blobs, outside, "blobs");
    CHECK(!exists(outside_blobs), "nothing is created outside the cache");
    unlink(evil);

    char safe[NN_MODEL_PATH_MAX], blobs[NN_MODEL_PATH_MAX], victim[NN_MODEL_PATH_MAX];
    join(safe, sizeof safe, g_cache, "models--org--safe");
    join(blobs, sizeof blobs, safe, "blobs");
    make_dirs(blobs);
    join(victim, sizeof victim, g_tmp, "victim");
    CHECK(write_file(victim, "keep me\n") == 0, "write a file outside the cache");
    join(link, sizeof link, blobs, "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.incomplete");
    CHECK(symlink(victim, link) == 0, "point a partial download at an outside file");
    CHECK(nn_model_prepare_write(link, err, sizeof err) == 0, "a symlinked partial download is replaceable");
    CHECK(!exists(link), "the partial download's symlink is removed, not followed");
    CHECK(file_is(victim, "keep me\n"), "the link target is left alone");

    join(link, sizeof link, blobs, "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.incomplete");
    CHECK(write_file(link, "partial") == 0, "write a partial download");
    CHECK(nn_model_prepare_write(link, err, sizeof err) == 0, "a regular partial download is kept");
    CHECK(file_is(link, "partial"), "a partial download is left for the resume");

    CHECK(nn_model_cached("org/other", out, sizeof out, NULL) != 0, "an uncached repo is not found");
    CHECK(nn_model_cached("../repo", out, sizeof out, NULL) != 0, "an unsafe repo id is not looked up");

    return g_fail ? 1 : 0;
}

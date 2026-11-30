#ifndef NN_MODEL_H
#define NN_MODEL_H

#include <stddef.h>

#define NN_MODEL_PATH_MAX 4096
#define NN_MODEL_ERR_MAX 1024

typedef enum {
    NN_MODEL_KIND_PATH,
    NN_MODEL_KIND_ALIAS,
    NN_MODEL_KIND_REPO,
    NN_MODEL_KIND_UNKNOWN,
} nn_model_kind_t;

/* One file of a Hugging Face repo. blob names the file in the hub cache's
 * blobs/: the LFS sha256, else the git blob sha1. sha256 is set for LFS files. */
typedef struct {
    char *name;
    char *blob;
    char *sha256;
    long long size;
} nn_model_file_t;

typedef struct {
    nn_model_file_t *files;
    size_t n;
    char sha[65];
    int gated;
} nn_model_files_t;

/* Hub cache root: $HF_HUB_CACHE, else $HF_HOME/hub, else
 * $HOME/.cache/huggingface/hub. */
const char *nn_model_cache_root(void);

/* The Hugging Face repo an alias maps to, or NULL. */
const char *nn_model_alias_repo(const char *spec);

/* 1 when repo is exactly org/name with safe path components. */
int nn_model_repo_ok(const char *repo);

/* 1 when name is a relative path with no empty, "." or ".." segments. */
int nn_model_safe_path(const char *name);

/* 1 for a checkpoint file the resolver fetches by name: the metadata files and
 * either weight layout. The shards come from the index. */
int nn_model_needed(const char *name);

/* 0 after making path ready to be written as a cache file: its directories
 * exist and are real, and anything at path that is not a regular file is
 * removed rather than written through. -1 with err set. */
int nn_model_prepare_write(const char *path, char *err, size_t errsz);

/* Classifies a spec; PATH means it names an existing file or directory. */
nn_model_kind_t nn_model_kind(const char *spec);

/* Parses a /api/models/{repo}/revision/{rev} reply into out. gated is set for
 * true or a string. 0, or -1 with err set. */
int nn_model_parse_hf(const char *json, nn_model_files_t *out, char *err, size_t errsz);
void nn_model_files_free(nn_model_files_t *f);

/* 0 and the path of a cached snapshot of repo that holds every needed file,
 * with *bytes set to its size when non-NULL; -1 otherwise. No network. */
int nn_model_cached(const char *repo, char *out, size_t outsz, long long *bytes);

/* Resolves spec to a checkpoint directory, downloading the needed files into
 * the hub cache when needed. 0, or -1 with err set. */
int nn_model_resolve(const char *spec, char *out, size_t outsz, char *err, size_t errsz);

#endif

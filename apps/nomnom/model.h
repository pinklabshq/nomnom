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

typedef struct {
    char *name;
    long long size;
} nn_model_file_t;

typedef struct {
    nn_model_file_t *files;
    size_t n;
    int gated;
} nn_model_files_t;

/* Cache root: the last --models-dir, else $NOMNOM_HOME/models, else $HOME/.cache/nomnom/models. */
void nn_model_set_dir(const char *dir);
const char *nn_model_dir(void);

/* The Hugging Face repo an alias maps to, or NULL. */
const char *nn_model_alias_repo(const char *spec);

/* The alias for a repo, or NULL. */
const char *nn_model_repo_alias(const char *repo);

/* 1 when repo is exactly org/name with safe path components. */
int nn_model_repo_ok(const char *repo);

/* 1 when name is a relative path with no empty, "." or ".." segments. */
int nn_model_safe_path(const char *name);

/* Classifies a spec; PATH means it names an existing file or directory. */
nn_model_kind_t nn_model_kind(const char *spec);

/* Parses a /api/models reply into out. gated is set for true or a string.
 * 0, or -1 with err set. */
int nn_model_parse_hf(const char *json, nn_model_files_t *out, char *err, size_t errsz);
void nn_model_files_free(nn_model_files_t *f);

/* Resolves spec to a .nnq path, downloading and converting when needed.
 * 0, or -1 with err set. */
int nn_model_resolve(const char *spec, char *out, size_t outsz, char *err, size_t errsz);

#endif

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "cli.h"
#include "model.h"

typedef struct {
    char name[512];
    char path[NN_MODEL_PATH_MAX];
    long long size;
} row_t;

static int is_dir(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 && S_ISDIR(st.st_mode);
}

static long long size_of(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 && S_ISREG(st.st_mode) ? (long long)st.st_size : -1;
}

static void fmt_size(long long bytes, char *out, size_t outsz) {
    if (bytes >= 1000000000LL) snprintf(out, outsz, "%.2f GB", (double)bytes / 1e9);
    else if (bytes >= 1000000LL) snprintf(out, outsz, "%.1f MB", (double)bytes / 1e6);
    else snprintf(out, outsz, "%lld B", bytes);
}

static int row_cmp(const void *a, const void *b) {
    return strcmp(((const row_t *)a)->name, ((const row_t *)b)->name);
}

int cmd_pull(int argc, char **argv) {
    if (argc != 1 || argv[0][0] == '-') {
        fprintf(stderr, "usage: nomnom pull <model>\n"
                        "  model: inkling-2-mini, an org/repo id, or a .nnq path\n");
        return 2;
    }
    char path[NN_MODEL_PATH_MAX], err[NN_MODEL_ERR_MAX];
    if (nn_model_resolve(argv[0], path, sizeof path, err, sizeof err) != 0) {
        fprintf(stderr, "pull: %s\n", err);
        return 1;
    }
    printf("%s\n", path);
    return 0;
}

int cmd_list(int argc, char **argv) {
    (void)argv;
    if (argc) {
        fprintf(stderr, "usage: nomnom list\n");
        return 2;
    }
    const char *root = nn_model_dir();
    DIR *top = opendir(root);
    if (!top) {
        printf("no models cached in %s\nrun: nomnom pull inkling-2-mini\n", root);
        return 0;
    }
    row_t *rows = NULL;
    size_t n = 0, cap = 0;
    struct dirent *org;
    while ((org = readdir(top))) {
        if (org->d_name[0] == '.') continue;
        char org_dir[NN_MODEL_PATH_MAX];
        if (snprintf(org_dir, sizeof org_dir, "%s/%s", root, org->d_name) >= (int)sizeof org_dir) continue;
        if (!is_dir(org_dir)) continue;
        DIR *next = opendir(org_dir);
        if (!next) continue;
        struct dirent *repo;
        while ((repo = readdir(next))) {
            if (repo->d_name[0] == '.') continue;
            char repo_dir[NN_MODEL_PATH_MAX], nnq[NN_MODEL_PATH_MAX];
            if (snprintf(repo_dir, sizeof repo_dir, "%s/%s", org_dir, repo->d_name) >= (int)sizeof repo_dir) continue;
            if (snprintf(nnq, sizeof nnq, "%s/q4.nnq", repo_dir) >= (int)sizeof nnq) continue;
            const long long size = size_of(nnq);
            if (size <= 0) continue;
            if (n == cap) {
                const size_t next_cap = cap ? cap * 2 : 8;
                row_t *grown = realloc(rows, next_cap * sizeof *rows);
                if (!grown) {
                    free(rows);
                    closedir(next);
                    closedir(top);
                    fprintf(stderr, "list: out of memory\n");
                    return 1;
                }
                rows = grown;
                cap = next_cap;
            }
            snprintf(rows[n].name, sizeof rows[n].name, "%s/%s", org->d_name, repo->d_name);
            snprintf(rows[n].path, sizeof rows[n].path, "%s", nnq);
            rows[n].size = size;
            n++;
        }
        closedir(next);
    }
    closedir(top);
    if (!n) {
        free(rows);
        printf("no models cached in %s\nrun: nomnom pull inkling-2-mini\n", root);
        return 0;
    }
    qsort(rows, n, sizeof *rows, row_cmp);
    printf("%-40s %10s  %s\n", "MODEL", "SIZE", "PATH");
    for (size_t i = 0; i < n; i++) {
        char size_s[32];
        fmt_size(rows[i].size, size_s, sizeof size_s);
        const char *alias = nn_model_repo_alias(rows[i].name);
        printf("%-40s %10s  %s\n", alias ? alias : rows[i].name, size_s, rows[i].path);
    }
    printf("\ncache: %s\n", root);
    free(rows);
    return 0;
}

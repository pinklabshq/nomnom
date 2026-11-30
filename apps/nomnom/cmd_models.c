#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cli.h"
#include "model.h"

typedef struct {
    char name[512];
    char path[NN_MODEL_PATH_MAX];
    long long size;
} row_t;

static void fmt_size(long long bytes, char *out, size_t outsz) {
    if (bytes >= 1000000000LL) snprintf(out, outsz, "%.2f GB", (double)bytes / 1e9);
    else if (bytes >= 1000000LL) snprintf(out, outsz, "%.1f MB", (double)bytes / 1e6);
    else snprintf(out, outsz, "%lld B", bytes);
}

static int row_cmp(const void *a, const void *b) { return strcmp(((const row_t *)a)->name, ((const row_t *)b)->name); }

/* models--{org}--{repo} back to {org}/{repo}; -1 for any other entry. */
static int repo_from_dir(const char *name, char *repo, size_t outsz) {
    static const char prefix[] = "models--";
    const size_t n = sizeof prefix - 1;
    if (strncmp(name, prefix, n) != 0) return -1;
    const char *rest = name + n;
    const char *sep = strstr(rest, "--");
    if (!sep || !sep[2]) return -1;
    const int written = snprintf(repo, outsz, "%.*s/%s", (int)(sep - rest), rest, sep + 2);
    return written < 0 || (size_t)written >= outsz ? -1 : 0;
}

int cmd_pull(int argc, char **argv) {
    if (argc != 1 || argv[0][0] == '-') {
        fprintf(stderr, "usage: nomnom pull <model>\n"
                        "  model: inkling-2-mini or an org/repo id\n");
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
    const char *root = nn_model_cache_root();
    DIR *dir = opendir(root);
    if (!dir) {
        printf("no models cached in %s\nrun: nomnom pull inkling-2-mini\n", root);
        return 0;
    }
    row_t *rows = NULL;
    size_t n = 0, cap = 0;
    struct dirent *entry;
    while ((entry = readdir(dir))) {
        char repo[512];
        if (repo_from_dir(entry->d_name, repo, sizeof repo) != 0) continue;
        char snapshot[NN_MODEL_PATH_MAX];
        long long size = 0;
        if (nn_model_cached(repo, snapshot, sizeof snapshot, &size) != 0) continue;
        if (n == cap) {
            const size_t next_cap = cap ? cap * 2 : 8;
            row_t *grown = realloc(rows, next_cap * sizeof *rows);
            if (!grown) {
                free(rows);
                closedir(dir);
                fprintf(stderr, "list: out of memory\n");
                return 1;
            }
            rows = grown;
            cap = next_cap;
        }
        snprintf(rows[n].name, sizeof rows[n].name, "%s", repo);
        snprintf(rows[n].path, sizeof rows[n].path, "%s", snapshot);
        rows[n].size = size;
        n++;
    }
    closedir(dir);
    if (!n) {
        free(rows);
        printf("no models cached in %s\nrun: nomnom pull inkling-2-mini\n", root);
        return 0;
    }
    qsort(rows, n, sizeof *rows, row_cmp);
    printf("%-40s %10s  %s\n", "MODEL", "SIZE", "SNAPSHOT");
    for (size_t i = 0; i < n; i++) {
        char size_s[32];
        fmt_size(rows[i].size, size_s, sizeof size_s);
        printf("%-40s %10s  %s\n", rows[i].name, size_s, rows[i].path);
    }
    printf("\ncache: %s\n", root);
    free(rows);
    return 0;
}

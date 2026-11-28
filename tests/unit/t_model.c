/* t_model - model specs classify and the Hugging Face file list parses. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "../apps/nomnom/model.h"

#include "check.h"

static const char *GOOD =
    "{\"gated\":false,\"siblings\":["
    "{\"rfilename\":\"config.json\",\"size\":12},"
    "{\"rfilename\":\"model-00001-of-00001.safetensors\",\"size\":19530000000},"
    "{\"rfilename\":\"mtp.safetensors\",\"size\":640000000}]}";

int main(void) {
    CHECK(!strcmp(nn_model_alias_repo("inkling-2-mini"), "thinkingmachines/Inkling-2-Mini"),
          "the alias maps to the checkpoint repo");
    CHECK(nn_model_alias_repo("thinkingmachines/Inkling-2-Mini") == NULL, "a repo is not an alias");
    CHECK(!strcmp(nn_model_repo_alias("thinkingmachines/Inkling-2-Mini"), "inkling-2-mini"),
          "the repo maps back to the alias");
    CHECK(nn_model_repo_alias("org/other") == NULL, "an unknown repo has no alias");

    CHECK(nn_model_repo_ok("thinkingmachines/Inkling-2-Mini"), "a normal org/repo is valid");
    CHECK(nn_model_repo_ok("org/repo.name_1-2"), "repo names allow dots, underscores and dashes");
    CHECK(!nn_model_repo_ok("org"), "a bare name is not a repo");
    CHECK(!nn_model_repo_ok("org/repo/extra"), "three segments are not a repo");
    CHECK(!nn_model_repo_ok("org/../repo"), "dot-dot is rejected");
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
    CHECK(nn_model_kind("./not-a-file.nnq") == NN_MODEL_KIND_UNKNOWN, "a missing relative path is unknown");

    char tmpl[] = "/tmp/nomnom-model-XXXXXX";
    const int fd = mkstemp(tmpl);
    CHECK(fd >= 0, "create a temporary model file");
    if (fd >= 0) {
        close(fd);
        CHECK(nn_model_kind(tmpl) == NN_MODEL_KIND_PATH, "an existing file classifies as a path");
        unlink(tmpl);
    }

    nn_model_set_dir("/tmp/nomnom-models-test");
    CHECK(!strcmp(nn_model_dir(), "/tmp/nomnom-models-test"), "the cache dir override is used verbatim");

    nn_model_files_t files;
    CHECK(nn_model_parse_hf(GOOD, &files, NULL, 0) == 0, "a normal file list parses");
    CHECK(files.n == 3, "all three files are kept");
    CHECK(files.gated == 0, "gated false is not gated");
    if (files.n == 3) {
        CHECK(!strcmp(files.files[0].name, "config.json") && files.files[0].size == 12, "name and size are read");
        CHECK(files.files[1].size == 19530000000LL, "large sizes are read");
        CHECK(!strcmp(files.files[2].name, "mtp.safetensors"), "the last file is kept");
    }
    nn_model_files_free(&files);

    CHECK(nn_model_parse_hf("{\"gated\":\"auto\",\"siblings\":[{\"rfilename\":\"a.nnq\",\"size\":5}]}", &files, NULL,
                            0) == 0,
          "a gated file list parses");
    CHECK(files.gated == 1, "a gated string sets the flag");
    CHECK(files.n == 1 && files.files[0].size == 5, "the gated list keeps its file");
    nn_model_files_free(&files);

    CHECK(nn_model_parse_hf("{\"gated\":false,\"siblings\":[]}", &files, NULL, 0) == 0, "an empty list parses");
    CHECK(files.n == 0, "an empty list has no files");
    nn_model_files_free(&files);

    char err[128];
    CHECK(nn_model_parse_hf("{", &files, err, sizeof err) != 0, "malformed JSON is rejected");
    CHECK(err[0] != 0, "malformed JSON sets an error");
    CHECK(nn_model_parse_hf("{\"gated\":false}", &files, err, sizeof err) != 0, "a missing file list is rejected");
    nn_model_files_free(&files);

    return g_fail ? 1 : 0;
}

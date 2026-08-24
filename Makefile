CC      ?= cc
# _POSIX_C_SOURCE must be visible before any system header on strict
# glibc+C99: pread/off_t/sysconf/strdup all hide without it.
CFLAGS  ?= -O2 -std=c99 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Wshadow -Wvla -ffp-contract=off
LDLIBS  ?= -lm
BUILD   := build
FIX     := $(BUILD)/fixtures
CORE    := src/core/scalar.c src/core/backend.c src/core/neon.c src/core/gates.c \
           src/core/jsonlite.c src/core/st.c src/core/iofile.c src/core/config.c \
           src/core/bpe.c

all: $(BUILD)/nomnom $(BUILD)/gates $(BUILD)/test_m1 $(BUILD)/test_tok

$(BUILD):
	@mkdir -p $(BUILD)

$(BUILD)/nomnom: $(CORE) src/cli/main.c | $(BUILD)
	$(CC) $(CFLAGS) -Iinclude -Isrc/core -o $@ $^ $(LDLIBS)

$(BUILD)/gates: tests/test_gates.c $(CORE) | $(BUILD)
	$(CC) $(CFLAGS) -Iinclude -Isrc/core -o $@ $^ $(LDLIBS)

$(BUILD)/test_m1: tests/test_m1.c $(CORE) | $(BUILD)
	$(CC) $(CFLAGS) -Iinclude -Isrc/core -o $@ $^ $(LDLIBS)

$(BUILD)/test_tok: tests/test_tok.c $(CORE) | $(BUILD)
	$(CC) $(CFLAGS) -Iinclude -Isrc/core -o $@ $^ $(LDLIBS)

# Fixtures are generated, deterministic, and stdlib-only for CI. The real
# tiktoken set is added when the package is available (acceptance evidence).
fixtures: $(FIX)/m1 $(FIX)/cfg $(FIX)/tok

$(FIX)/m1: tools/gen_st_fixture.py
	python3 $< $@
$(FIX)/cfg: tools/gen_cfg_fixture.py
	python3 $< $@
$(FIX)/tok:
	python3 tools/gen_tok_fixtures.py --synthetic $@/synthetic
	-python3 tools/gen_tok_fixtures.py --real $@

test: all fixtures
	./$(BUILD)/gates
	./$(BUILD)/nomnom selftest
	./$(BUILD)/test_m1 $(FIX)/m1 $(FIX)/cfg
	./$(BUILD)/test_tok $(FIX)/tok README.md

check-python:
	python3 -m py_compile tools/gen_st_fixture.py tools/gen_cfg_fixture.py tools/gen_tok_fixtures.py

bench: $(BUILD)/nomnom
	./$(BUILD)/nomnom bench

clean:
	rm -rf $(BUILD)

.PHONY: all test check-python bench clean fixtures

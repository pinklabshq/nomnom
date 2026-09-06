# nomnom - GPU-primary Metal engine. Mac-only.
#
# Targets:
#   make          build/nomnom + build/libnomnom.a (+ embedded metallib)
#   make test     build and run every fixture test (tests/t_*.c)
#   make ubench   build and run micro-benchmarks with thresholds (tests/ub_*.c)
#   make probes   build hardware probes (CPU membw, GPU gpuprobe)

CC        := clang
BASE_FLAGS := -O3 -std=c11 -Wall -Wextra -Werror -Iinclude -Isrc
OBJC_FLAGS := -fobjc-arc
# fast-math is allowed ONLY where outputs are never compared to references
# (sampler, tokenizer). Numerics that meet a scalar reference compile without.
FAST_SRCS :=

BUILD    := build
OBJ_DIR  := $(BUILD)/obj

SRCS_C := $(shell find src -name '*.c')
SRCS_M := $(shell find src -name '*.m')
# the CLI's main.o is linked into build/nomnom only, never archived
LIB_C  := $(filter-out src/cli/%,$(SRCS_C))
LIB_M  := $(filter-out src/cli/%,$(SRCS_M))
OBJS   := $(patsubst src/%.c,$(OBJ_DIR)/%.o,$(LIB_C)) \
          $(patsubst src/%.m,$(OBJ_DIR)/%.o,$(LIB_M))

TEST_SRCS   := $(wildcard tests/t_*.c)
TEST_SRCS_M := $(wildcard tests/t_*.m)
TEST_BINS   := $(patsubst tests/%.c,$(BUILD)/tests/%,$(TEST_SRCS)) \
               $(patsubst tests/%.m,$(BUILD)/tests/%,$(TEST_SRCS_M))
UBENCH_SRCS := $(wildcard tests/ub_*.c)
UBENCH_BINS := $(patsubst tests/%.c,$(BUILD)/tests/%,$(UBENCH_SRCS))



.PHONY: all test ubench probes clean

build/gen/kernels_src.c: $(wildcard src/gpu/kernels/*.metal) tools/gen_kernels_src.py
	@mkdir -p $(dir $@)
	@python3 tools/gen_kernels_src.py

build/obj/gen/kernels_src.o: build/gen/kernels_src.c
	@mkdir -p $(dir $@)
	$(CC) $(BASE_FLAGS) -c $< -o $@

all: build/gen/kernels_src.c $(BUILD)/nomnom $(BUILD)/libnomnom.a

# ---- library ----------------------------------------------------------

$(BUILD)/libnomnom.a: $(OBJS) build/obj/gen/kernels_src.o
	@mkdir -p $(dir $@)
	ar rcs $@ build/obj/gen/kernels_src.o $^

$(OBJ_DIR)/%.o: src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(BASE_FLAGS) -c $< -o $@

$(OBJ_DIR)/%.o: src/%.m
	@mkdir -p $(dir $@)
	$(CC) $(BASE_FLAGS) $(OBJC_FLAGS) -c $< -o $@

# ---- embedded Metal library -------------------------------------------

ifneq ($(strip $(MTL_SRC)),)

	@mkdir -p $(dir $@)
	@rm -f $(BUILD)/kernels.air

	@mkdir -p $(dir $@)

	@mkdir -p $(dir $@)
	$(CC) $(BASE_FLAGS) -c $< -o $@

endif

# ---- CLI --------------------------------------------------------------

CLI_SRCS := $(wildcard src/cli/*.c)

$(BUILD)/nomnom: $(CLI_SRCS) $(BUILD)/libnomnom.a
	@mkdir -p $(dir $@)
	$(CC) $(BASE_FLAGS) $(CLI_SRCS) $(BUILD)/libnomnom.a \
	  -framework Metal -framework Foundation -o $@

# ---- tests ------------------------------------------------------------

$(BUILD)/tests/%: tests/%.c $(BUILD)/libnomnom.a
	@mkdir -p $(dir $@)
	$(CC) $(BASE_FLAGS) $< $(BUILD)/libnomnom.a \
	  -framework Metal -framework Foundation -o $@

$(BUILD)/tests/%: tests/%.m $(BUILD)/libnomnom.a
	@mkdir -p $(dir $@)
	$(CC) $(BASE_FLAGS) $(OBJC_FLAGS) $< $(BUILD)/libnomnom.a \
	  -framework Metal -framework Foundation -o $@

test: $(TEST_BINS) run-test

run-test:
	@if [ -z "$(TEST_BINS)" ]; then echo "0 ran, 0 FAILED"; exit 0; fi
	@pass=0; fail=0; \
	for b in $(TEST_BINS); do \
	  if $$b >/dev/null 2>&1; then pass=$$((pass+1)); echo "PASS $$(basename $$b)"; \
	  else fail=$$((fail+1)); echo "FAIL $$(basename $$b)"; fi; \
	done; \
	echo "$$pass ran, $$fail FAILED"; test $$fail -eq 0

ubench: $(UBENCH_BINS) run-ubench

run-ubench:
	@for b in $(UBENCH_BINS); do echo "== $$b =="; $$b; done

# ---- probes -----------------------------------------------------------

probes: $(BUILD)/membw $(BUILD)/gpuprobe

$(BUILD)/membw: tools/membw.c
	@mkdir -p $(dir $@)
	$(CC) -O3 -std=c11 $< -o $@

$(BUILD)/gpuprobe: tools/gpuprobe.m
	@mkdir -p $(dir $@)
	$(CC) -O2 -fobjc-arc -framework Metal -framework Foundation $< -o $@

clean:
	rm -rf $(BUILD)

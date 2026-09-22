# nomnom - GPU-primary Metal engine. Mac-only.
#
#   make          build/nomnom + build/libnomnom.a (+ embedded metallib when xcrun metal exists)
#   make test     kernel coverage gate + every fixture test (tests/t_*.c, tests/t_*.m)
#   make ubench   build/ubench over tests/ubench_thresholds.txt
#   make probes   hardware probes (CPU membw, GPU gpuprobe)

CC         := clang
BASE_FLAGS := -O3 -std=c11 -Wall -Wextra -Werror -Iinclude -Isrc -MMD -MP
OBJC_FLAGS := -fobjc-arc
FRAMEWORKS := -framework Metal -framework Foundation

BUILD   := build
OBJ_DIR := $(BUILD)/obj
GEN_DIR := $(BUILD)/gen

SRCS_C := $(shell find src -name '*.c')
SRCS_M := $(shell find src -name '*.m')
LIB_C  := $(filter-out src/cli/%,$(SRCS_C))
LIB_M  := $(filter-out src/cli/%,$(SRCS_M))
OBJS   := $(patsubst src/%.c,$(OBJ_DIR)/%.o,$(LIB_C)) \
          $(patsubst src/%.m,$(OBJ_DIR)/%.o,$(LIB_M))

KERNEL_SRCS := $(wildcard src/gpu/kernels/*.metal) $(wildcard src/gpu/kernels/*.h) src/gpu/kernel_args.h
GEN_OBJS    := $(OBJ_DIR)/gen/kernels_src.o

TEST_SRCS   := $(wildcard tests/t_*.c) $(wildcard tests/t_*.m)
TEST_BINS   := $(patsubst tests/%.c,$(BUILD)/tests/%,$(filter %.c,$(TEST_SRCS))) \
               $(patsubst tests/%.m,$(BUILD)/tests/%,$(filter %.m,$(TEST_SRCS)))
UBENCH_SRCS := tools/ubench.m $(wildcard tests/ubench/ub_*.m)

CLI_SRCS := $(wildcard src/cli/*.c)

.PHONY: all test ubench probes clean run-test tps tpsbench gate
.DEFAULT_GOAL := all

all: $(BUILD)/nomnom $(BUILD)/libnomnom.a

# ---- kernels: one translation unit, embedded as source (+ metallib when possible)

$(GEN_DIR)/kernels_src.c $(GEN_DIR)/kernels_all.metal: $(KERNEL_SRCS) tools/gen_kernels_src.py
	@mkdir -p $(GEN_DIR)
	@python3 tools/gen_kernels_src.py

$(OBJ_DIR)/gen/%.o: $(GEN_DIR)/%.c
	@mkdir -p $(dir $@)
	$(CC) $(BASE_FLAGS) -c $< -o $@

METAL_CC := $(shell xcrun --find metal 2>/dev/null)
ifneq ($(strip $(METAL_CC)),)
GEN_OBJS   += $(OBJ_DIR)/gen/metallib.o
BASE_FLAGS += -DNN_HAVE_METALLIB
$(GEN_DIR)/kernels.metallib: $(GEN_DIR)/kernels_all.metal
	xcrun -sdk macosx metal -O2 -std=metal3.2 -c $< -o $(GEN_DIR)/kernels.air
	xcrun -sdk macosx metallib $(GEN_DIR)/kernels.air -o $@
$(GEN_DIR)/metallib.c: $(GEN_DIR)/kernels.metallib tools/embed_metallib.py
	@python3 tools/embed_metallib.py $< $@
endif

# ---- library

$(BUILD)/libnomnom.a: $(OBJS) $(GEN_OBJS)
	@mkdir -p $(dir $@)
	@rm -f $@
	ar rcs $@ $^

$(OBJ_DIR)/%.o: src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(BASE_FLAGS) -c $< -o $@

$(OBJ_DIR)/%.o: src/%.m
	@mkdir -p $(dir $@)
	$(CC) $(BASE_FLAGS) $(OBJC_FLAGS) -c $< -o $@

# ---- CLI

$(BUILD)/nomnom: $(CLI_SRCS) $(BUILD)/libnomnom.a
	@mkdir -p $(dir $@)
	$(CC) $(BASE_FLAGS) $(CLI_SRCS) $(BUILD)/libnomnom.a $(FRAMEWORKS) -o $@

# ---- tests

$(BUILD)/tests/%: tests/%.c $(BUILD)/libnomnom.a
	@mkdir -p $(dir $@)
	$(CC) $(BASE_FLAGS) -Itests $< $(BUILD)/libnomnom.a $(FRAMEWORKS) -o $@

$(BUILD)/tests/%: tests/%.m $(BUILD)/libnomnom.a
	@mkdir -p $(dir $@)
	$(CC) $(BASE_FLAGS) $(OBJC_FLAGS) -Itests $< $(BUILD)/libnomnom.a $(FRAMEWORKS) -o $@

test: $(BUILD)/nomnom $(TEST_BINS) run-test

run-test:
	@sh tests/check_kernels.sh
	@pass=0; fail=0; \
	for b in $(TEST_BINS); do \
	  if $$b >$$b.log 2>&1; then pass=$$((pass+1)); echo "PASS $$(basename $$b)"; \
	  else fail=$$((fail+1)); echo "FAIL $$(basename $$b) (log below)"; cat $$b.log; fi; \
	done; \
	echo "$$pass ran, $$fail FAILED"; test $$fail -eq 0

# ---- micro-benchmarks

$(BUILD)/ubench: $(UBENCH_SRCS) $(BUILD)/libnomnom.a
	@mkdir -p $(dir $@)
	$(CC) $(BASE_FLAGS) $(OBJC_FLAGS) -Itests $(UBENCH_SRCS) $(BUILD)/libnomnom.a $(FRAMEWORKS) -o $@

ubench: $(BUILD)/ubench
	$(BUILD)/ubench --table tests/ubench_thresholds.txt

# ---- probes

probes: $(BUILD)/membw $(BUILD)/gpuprobe
	$(BUILD)/membw
	$(BUILD)/gpuprobe

$(BUILD)/membw: tools/membw.c
	@mkdir -p $(dir $@)
	$(CC) -O3 -std=c11 $< -o $@

$(BUILD)/gpuprobe: tools/gpuprobe.m
	@mkdir -p $(dir $@)
	$(CC) -O2 -fobjc-arc $(FRAMEWORKS) $< -o $@

# ---- benchmark harness + dashboard

tps:
	@echo "dashboard: http://127.0.0.1:8787"
	python3 tools/tps/server.py

CHANGE ?= untitled
tpsbench: $(BUILD)/nomnom
	python3 tools/tps/run.py --change "$(CHANGE)" --gate --strict $(TPSARGS)

gate: $(BUILD)/nomnom
	sh tests/perf/correctness.sh check

clean:
	rm -rf $(BUILD)

-include $(OBJS:.o=.d) $(GEN_OBJS:.o=.d)

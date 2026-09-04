CC      ?= cc
# _POSIX_C_SOURCE must be visible before any system header on strict
# glibc+C99: pread/off_t/sysconf/strdup all hide without it.
CFLAGS  ?= -O2 -std=c99 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Wshadow -Wvla -ffp-contract=off
LDLIBS  ?= -lm
# Accelerate (vDSP) is linked only where it exists; Metal backend too (PR41).
ifeq ($(shell uname -s),Darwin)
ACCEL_LIBS := -framework Accelerate
METAL_SRC  := src/core/metal_backend.m
METAL_LIBS := -framework Metal -framework MetalPerformanceShaders -framework Foundation
CFLAGS     += -fobjc-arc
else
METAL_SRC  := src/core/metal_backend.c
METAL_LIBS :=
endif
LIBS    := $(LDLIBS) $(ACCEL_LIBS) $(METAL_LIBS)
BUILD   := build
FIX     := $(BUILD)/fixtures
CORE    := src/core/scalar.c src/core/backend.c src/core/neon.c src/core/gates.c \
           src/core/jsonlite.c src/core/st.c src/core/iofile.c src/core/config.c \
           src/core/bpe.c src/core/io.c src/core/trunk.c src/core/ring.c \
           src/core/ecache.c src/core/quant.c src/core/repack.c src/core/model.c \
           src/core/backend_het.c src/core/mac_accel.c $(METAL_SRC) \
           src/core/threadpool.c src/core/pipeline.c src/core/flashattn.c \
           src/core/pagedattn.c src/core/batch.c src/core/gguf.c
IOSRC   := src/core/io_mac.c src/core/io_linux.c src/core/io_mmap.c
INC     := -Iinclude -Isrc/core

all: $(BUILD)/nomnom $(BUILD)/gates $(BUILD)/test_m1 $(BUILD)/test_tok $(BUILD)/test_m2 $(BUILD)/test_m3 $(BUILD)/test_m4 $(BUILD)/test_m5 $(BUILD)/test_m6 $(BUILD)/test_m7 $(BUILD)/test_m8 $(BUILD)/test_m9 $(BUILD)/test_m10 $(BUILD)/test_m12 $(BUILD)/test_m13 $(BUILD)/test_metal $(BUILD)/test_gguf $(BUILD)/test_flashattn $(BUILD)/test_paged $(BUILD)/test_batch $(BUILD)/test_engine $(BUILD)/test_nnq

# F3: incremental object rules - each .o compiles ONCE, every binary links
# the same objects (old Makefile recompiled all ~22 sources per target and
# duplicated $(ACCEL_LIBS)). Tolerance-class kernels can later get per-file
# -O3/ffp-contract flags via CFLAGS_x.o (C12 enabler).
# $(METAL_SRC) (.m on macOS) is exempt from the %.c pattern (patsubst leaves
# it verbatim); append its dedicated object instead.
OBJS := $(filter-out $(METAL_SRC),$(patsubst src/core/%.c,$(BUILD)/%.o,$(CORE))) $(patsubst src/core/%.c,$(BUILD)/%.o,$(IOSRC))
# Portable (Linux) builds pattern-compile metal_backend.c via $(CORE); only
# the Darwin .m needs the explicit append (it never matches the %.c rule,
# and appending it on Linux linked the object twice -> duplicate symbols).
ifeq ($(shell uname -s),Darwin)
OBJS += $(BUILD)/metal_backend.o
endif

$(BUILD):
	@mkdir -p $(BUILD)

$(BUILD)/%.o: src/core/%.c | $(BUILD)
	$(CC) $(CFLAGS) $(INC) $(CFLAGS_$*) -c -o $@ $<

# Metal backend object: src/core/metal_backend.m on macOS (ARC; -fobjc-arc is
# in $(CFLAGS) on Darwin), the portable src/core/metal_backend.c stub
# elsewhere (generic %.o rule above). $(METAL_SRC) in $(CORE) cannot feed the
# %.o pattern, so it is appended to OBJS and built from the .m here.
ifeq ($(shell uname -s),Darwin)
$(BUILD)/metal_backend.o: src/core/metal_backend.m | $(BUILD)
	$(CC) $(CFLAGS) $(INC) -c -o $@ $<

# W4: i8mm (vmmlaq_s32) micro-kernels need MATMUL_INT8; the file's other
# kernels need dotprod+fullfp16, so enable the full M4 feature set.
# (M4 has all three; x86 fallback keeps the stub.) Linux-aarch64 can add
# its own CFLAGS_mac_accel override.
CFLAGS_mac_accel := -march=armv8.2-a+dotprod+i8mm+fp16
# C0: ubench's gq4 prototype uses vdotq_s32 directly (same feature set).
CFLAGS_ubench := -march=armv8.2-a+dotprod+fp16
endif

$(BUILD)/nomnom: $(OBJS) $(ENG_OBJS) src/cli/main.c | $(BUILD)
	$(CC) $(CFLAGS) $(INC) $(ENG_INC) -o $@ $(OBJS) $(ENG_OBJS) src/cli/main.c $(LIBS)

$(BUILD)/gates: $(OBJS) tests/test_gates.c | $(BUILD)
	$(CC) $(CFLAGS) $(INC) -o $@ $(OBJS) tests/test_gates.c $(LIBS)

$(BUILD)/test_m1: $(OBJS) tests/test_m1.c | $(BUILD)
	$(CC) $(CFLAGS) $(INC) -o $@ $(OBJS) tests/test_m1.c $(LIBS)

$(BUILD)/test_tok: $(OBJS) tests/test_tok.c | $(BUILD)
	$(CC) $(CFLAGS) $(INC) -o $@ $(OBJS) tests/test_tok.c $(LIBS)

$(BUILD)/test_m2: $(OBJS) tests/test_m2.c | $(BUILD)
	$(CC) $(CFLAGS) $(INC) -o $@ $(OBJS) tests/test_m2.c $(LIBS)

$(BUILD)/test_m3: $(OBJS) tests/test_m3.c | $(BUILD)
	$(CC) $(CFLAGS) $(INC) -o $@ $(OBJS) tests/test_m3.c $(LIBS)

$(BUILD)/test_m4: $(OBJS) tests/test_m4.c | $(BUILD)
	$(CC) $(CFLAGS) $(INC) -o $@ $(OBJS) tests/test_m4.c $(LIBS)

$(BUILD)/test_m5: $(OBJS) tests/test_m5.c | $(BUILD)
	$(CC) $(CFLAGS) $(INC) -o $@ $(OBJS) tests/test_m5.c $(LIBS)

$(BUILD)/test_m7: $(OBJS) tests/test_m7.c | $(BUILD)
	$(CC) $(CFLAGS) $(INC) -o $@ $(OBJS) tests/test_m7.c $(LIBS)

$(BUILD)/test_m6: $(OBJS) tests/test_m6.c | $(BUILD)
	$(CC) $(CFLAGS) $(INC) -o $@ $(OBJS) tests/test_m6.c $(LIBS)

$(BUILD)/test_m8: $(OBJS) tests/test_m8.c | $(BUILD)
	$(CC) $(CFLAGS) $(INC) -o $@ $(OBJS) tests/test_m8.c $(LIBS)

$(BUILD)/test_m9: $(OBJS) tests/test_m9.c | $(BUILD)
	$(CC) $(CFLAGS) $(INC) -o $@ $(OBJS) tests/test_m9.c $(LIBS)

$(BUILD)/test_m10: $(OBJS) tests/test_m10.c | $(BUILD)
	$(CC) $(CFLAGS) $(INC) -o $@ $(OBJS) tests/test_m10.c $(LIBS)

$(BUILD)/test_m12: $(OBJS) tests/test_m12.c | $(BUILD)
	$(CC) $(CFLAGS) $(INC) -o $@ $(OBJS) tests/test_m12.c $(LIBS)

$(BUILD)/test_m13: $(OBJS) tests/test_m13.c | $(BUILD)
	$(CC) $(CFLAGS) $(INC) -o $@ $(OBJS) tests/test_m13.c $(LIBS)

# PR41 scaffold gates: backend-registry Metal correctness, GGUF parser +
# dequantizer, flash-attention skeleton vs naive reference, paged-KV block
# tables, continuous-batching scheduler. Metal SKIPs cleanly on non-Apple.
$(BUILD)/test_metal: $(OBJS) tests/test_metal.c | $(BUILD)
	$(CC) $(CFLAGS) $(INC) -o $@ $(OBJS) tests/test_metal.c $(LIBS)

$(BUILD)/test_gguf: $(OBJS) tests/test_gguf.c | $(BUILD)
	$(CC) $(CFLAGS) $(INC) -o $@ $(OBJS) tests/test_gguf.c $(LIBS)

$(BUILD)/test_flashattn: $(OBJS) tests/test_flashattn.c | $(BUILD)
	$(CC) $(CFLAGS) $(INC) -o $@ $(OBJS) tests/test_flashattn.c $(LIBS)

$(BUILD)/test_paged: $(OBJS) tests/test_paged.c | $(BUILD)
	$(CC) $(CFLAGS) $(INC) -o $@ $(OBJS) tests/test_paged.c $(LIBS)

$(BUILD)/test_batch: $(OBJS) tests/test_batch.c | $(BUILD)
	$(CC) $(CFLAGS) $(INC) -o $@ $(OBJS) tests/test_batch.c $(LIBS)

# Phase F rebuild (strangler): src/engine/ compiles as its own object
# set. F1: nnq.o/pack.o link into nomnom (pack/verify CLI) and test_nnq;
# the executor objects stay test-only until F2 wires the new engine in
# (phase_c_plan.md §2 — old and new engines coexist until the pinned
# gate cases reproduce).
ENG_INC   := -Iinclude -Isrc/engine -Isrc/core
ENG_HDRS  := src/engine/tensor.h src/engine/nnq.h src/engine/ops.h \
            src/engine/kernels.h src/engine/arena.h src/engine/kv.h \
            src/engine/exec_cpu.h src/engine/exec_gpu.h src/engine/engine.h \
            src/engine/pack.h
ENG_OBJS  := $(BUILD)/engine_stub.o $(BUILD)/nnq.o $(BUILD)/pack.o \
            $(BUILD)/ops.o $(BUILD)/kernels.o $(BUILD)/exec_cpu.o \
            $(BUILD)/engine.o $(BUILD)/arena.o $(BUILD)/kv.o

$(BUILD)/engine_stub.o: src/engine/engine_stub.c $(ENG_HDRS) | $(BUILD)
	$(CC) $(CFLAGS) $(ENG_INC) -c -o $@ $<
$(BUILD)/nnq.o: src/engine/nnq.c $(ENG_HDRS) | $(BUILD)
	$(CC) $(CFLAGS) $(ENG_INC) -c -o $@ $<
$(BUILD)/pack.o: src/engine/pack.c $(ENG_HDRS) | $(BUILD)
	$(CC) $(CFLAGS) $(ENG_INC) -c -o $@ $<

$(BUILD)/ops.o: src/engine/ops.c $(ENG_HDRS) | $(BUILD)
	$(CC) $(CFLAGS) $(ENG_INC) -c -o $@ $<

$(BUILD)/kernels.o: src/engine/kernels.c $(ENG_HDRS) | $(BUILD)
	$(CC) $(CFLAGS) $(ENG_INC) -c -o $@ $<

$(BUILD)/exec_cpu.o: src/engine/exec_cpu.c $(ENG_HDRS) | $(BUILD)
	$(CC) $(CFLAGS) $(ENG_INC) -c -o $@ $<

$(BUILD)/engine.o: src/engine/engine.c $(ENG_HDRS) | $(BUILD)
	$(CC) $(CFLAGS) $(ENG_INC) -c -o $@ $<

$(BUILD)/arena.o: src/engine/arena.c $(ENG_HDRS) | $(BUILD)
	$(CC) $(CFLAGS) $(ENG_INC) -c -o $@ $<

$(BUILD)/kv.o: src/engine/kv.c $(ENG_HDRS) | $(BUILD)
	$(CC) $(CFLAGS) $(ENG_INC) -c -o $@ $<
	$(CC) $(CFLAGS) $(ENG_INC) -c -o $@ $<

$(BUILD)/test_engine: tests/test_engine.c $(OBJS) $(ENG_OBJS) | $(BUILD)
	$(CC) $(CFLAGS) $(ENG_INC) -o $@ tests/test_engine.c $(OBJS) $(ENG_OBJS) $(LIBS)

$(BUILD)/test_nnq: tests/test_nnq.c $(OBJS) $(ENG_OBJS) | $(BUILD)
	$(CC) $(CFLAGS) $(ENG_INC) -o $@ tests/test_nnq.c $(OBJS) $(ENG_OBJS) $(LIBS)

# Phase 0 perf-correctness gate (tests/perf/correctness.*): pins greedy
# token ids EXACTLY + logits within measured thresholds per engine path.
$(BUILD)/test_perf_correctness: $(OBJS) tests/perf/correctness.c | $(BUILD)
	$(CC) $(CFLAGS) $(INC) -o $@ $(OBJS) tests/perf/correctness.c $(LIBS)

perfgate: $(BUILD)/test_perf_correctness
	sh tests/perf/correctness.sh check

$(BUILD)/membw: tools/membw.c | $(BUILD)
	$(CC) $(CFLAGS) -O3 -o $@ $< $(LDLIBS)

UBENCH_OBJS := $(BUILD)/mac_accel.o $(BUILD)/pipeline.o $(BUILD)/threadpool.o
$(BUILD)/ubench: tools/ubench.c $(UBENCH_OBJS) | $(BUILD)
	$(CC) $(CFLAGS) -O3 $(INC) -o $@ tools/ubench.c $(UBENCH_OBJS) $(LIBS)

membw: $(BUILD)/membw
	./$(BUILD)/membw

# iteration 47: GEMM engine rates (GPU bf16 tiled split / single-pass, cblas)
# on the real model shapes; the numbers that size a GPU/CPU split.
$(BUILD)/gemm_bench: tools/gemm_bench.c $(OBJS) | $(BUILD)
	$(CC) $(CFLAGS) $(INC) -o $@ $(OBJS) tools/gemm_bench.c $(LIBS)

gemmbench: $(BUILD)/gemm_bench
	./$(BUILD)/gemm_bench 512 5

# Live TPS dashboard (tools/tps): `make tps` serves http://127.0.0.1:8787;
# `make tpsbench CHANGE="..."` measures and appends to tools/tps/runs.jsonl
# (+ tools/tps/TPS.md) while the page shows the run live.
tps:
	python3 tools/tps/server.py

tpsbench-all: $(BUILD)/nomnom
	@[ -n "$(CHANGE)" ] || { echo 'usage: make tpsbench-all CHANGE="what changed"   (full matrix + llama.cpp/MLX anchors + gate)'; exit 2; }
	python3 tools/tps/run.py --all --gate --change "$(CHANGE)"

tpsbench: $(BUILD)/nomnom
	@[ -n "$(CHANGE)" ] || { echo 'usage: make tpsbench CHANGE="what changed" [MODELS=q15,smol,q05] [CONFIGS=cpu_tiled_q8,metal_tiled_q8] [METRICS=decode,prefill,prefill1800,d1800,e2e] [REPS=3] [LLAMA=1]'; exit 2; }
	python3 tools/tps/run.py --change "$(CHANGE)" --models "$(or $(MODELS),q15)" --configs "$(or $(CONFIGS),cpu_tiled_q8,metal_tiled_q8)" --metrics "$(or $(METRICS),decode,prefill)" --reps $(or $(REPS),3) $(if $(LLAMA),--llama,)

# Fixtures are generated, deterministic, and stdlib-only for CI. The real
# tiktoken set is added when the package is available (acceptance evidence).
fixtures: $(FIX)/m1 $(FIX)/cfg $(FIX)/tok $(FIX)/m2 $(FIX)/m3 $(FIX)/m4 $(FIX)/m5 $(FIX)/m7/draft/oracle_cfg.json $(FIX)/m8 $(FIX)/real $(FIX)/m9 $(FIX)/m11
$(FIX)/m9: tools/gen_m9_fixture.py
	python3 tools/gen_m9_fixture.py $(FIX)/m9
$(FIX)/m11: tools/gen_m11_fixture.py tools/gen_real_fixture.py
	python3 tools/gen_m11_fixture.py $(FIX)/m11

$(FIX)/real: tools/gen_real_fixture.py
	python3 tools/gen_real_fixture.py $(FIX)/real

$(FIX)/m1: tools/gen_st_fixture.py
	python3 $< $@
$(FIX)/cfg: tools/gen_cfg_fixture.py
	python3 $< $@
$(FIX)/tok:
	python3 tools/gen_tok_fixtures.py --synthetic $@/synthetic
	-python3 tools/gen_tok_fixtures.py --real $@
$(FIX)/m2: tools/gen_m2_fixture.py tools/pack_trunk.py
	python3 tools/gen_m2_fixture.py $@
	python3 tools/pack_trunk.py --out-prefix $@/trunk $@/shard_a.safetensors $@/shard_b.safetensors >/dev/null
	@python3 tools/pack_trunk.py --out-prefix $@/negc.trunk $@/neg_cross_a.safetensors $@/neg_cross_b.safetensors >/dev/null 2>&1 && { echo "FATAL: neg_cross was NOT refused"; exit 1; } || true
	@python3 tools/pack_trunk.py --out-prefix $@/negg.trunk $@/neg_gap.safetensors >/dev/null 2>&1 && { echo "FATAL: neg_gap was NOT refused"; exit 1; } || true
$(FIX)/m3: tools/gen_m3_fixture.py
	python3 tools/gen_m3_fixture.py $@
$(FIX)/m5: tools/gen_oracle.py
	python3 tools/gen_oracle.py $(FIX)/m5
$(FIX)/m7/draft/oracle_cfg.json: tools/gen_oracle.py
	python3 tools/gen_oracle.py --layers 3 $(FIX)/m7/draft
$(FIX)/m8: tools/gen_oracle.py
	python3 tools/gen_oracle.py --hidden 64 --ff 96 --experts 80 --topk 2 --vocab 4096 --layers 2 $(FIX)/m8
	python3 tools/gen_oracle.py --hidden 68 --ff 96 --experts 1 --topk 1 --vocab 256 --layers 1 $(FIX)/m8/negq8
$(FIX)/m4: tools/gen_m4_fixture.py tools/pack_model.py tools/gen_oracle.py
	python3 tools/gen_m4_fixture.py $(FIX)/m4
	python3 tools/pack_model.py --checkpoint $(FIX)/m4/oracle_src.safetensors --policy $(FIX)/m4/policy.json --out-prefix $(FIX)/m4/oracle >/dev/null
	@python3 tools/pack_model.py --verify $(FIX)/m4/oracle.pack $(FIX)/m4/oracle.manifest.json $(FIX)/m4/oracle_src.safetensors | grep -q REPRODUCE || { echo "FATAL: receipts do not reproduce"; exit 1; }
	@cp $(FIX)/m4/oracle.pack $(FIX)/m4/tampered.pack && python3 -c "import json;m=json.load(open('$(FIX)/m4/oracle.manifest.json'));f=open('$(FIX)/m4/tampered.pack','r+b');off=m['payload_base']+m['tensors'][0]['data_off']+7;f.seek(off);b=f.read(1)[0]^0xFF;f.seek(off);f.write(bytes([b]));f.close()" && python3 tools/pack_model.py --verify $(FIX)/m4/tampered.pack $(FIX)/m4/oracle.manifest.json $(FIX)/m4/oracle_src.safetensors >/dev/null 2>&1 && { echo "FATAL: tamper NOT detected"; exit 1; } || true

# Local-only: big trunk for the overlap A/B gate (CI skips it gracefully).
bigfix:
	python3 tools/gen_m2_fixture.py --big $(FIX)/m2/big
	python3 tools/pack_trunk.py --out-prefix $(FIX)/m2/bigtrunk $(FIX)/m2/big/shard_a.safetensors $(FIX)/m2/big/shard_b.safetensors

test: all fixtures
	./$(BUILD)/gates
	./$(BUILD)/nomnom selftest
	./$(BUILD)/test_m1 $(FIX)/m1 $(FIX)/cfg
	./$(BUILD)/test_tok $(FIX)/tok README.md
	./$(BUILD)/test_m2 $(FIX)/m2
	./$(BUILD)/test_m3 $(FIX)/m3
	python3 tools/trace_replay.py --dir $(FIX)/m3 --capacity 8 --pin 4 --check
	./$(BUILD)/test_m4 $(FIX)/m4
	./$(BUILD)/test_m5 $(FIX)/m5
	./$(BUILD)/test_m6
	./$(BUILD)/test_m7 $(FIX)/m5 $(FIX)/m7/draft
	./$(BUILD)/test_m8 $(FIX)/m8
	./$(BUILD)/test_m9 $(FIX)/m9
	python3 tools/test_real_to_oracle.py $(FIX)/real $(FIX)/m11
	./$(BUILD)/test_m10 $(FIX)/real/out_mix_f32 tests/fixtures/llama_src_mix_f32.bin
	./$(BUILD)/test_m12 $(FIX)/real/out_mix_gqa tests/fixtures/llama_src_mix_gqa.bin
	./$(BUILD)/test_m13 $(FIX)/m11/out_llama_bpe $(FIX)/m5
	./$(BUILD)/test_metal
	./$(BUILD)/test_gguf
	./$(BUILD)/test_flashattn
	./$(BUILD)/test_paged
	./$(BUILD)/test_batch
	./$(BUILD)/test_engine
	./$(BUILD)/test_nnq $(BUILD)/fixtures/nnq

check-python:
	python3 -m py_compile tools/gen_st_fixture.py tools/gen_cfg_fixture.py tools/gen_tok_fixtures.py tools/gen_m2_fixture.py tools/pack_trunk.py tools/gen_m3_fixture.py tools/trace_replay.py tools/gen_m4_fixture.py tools/pack_model.py tools/gen_oracle.py tools/real_to_oracle.py tools/gen_real_fixture.py tools/test_real_to_oracle.py tools/gen_m9_fixture.py

bench: $(BUILD)/nomnom
	./$(BUILD)/nomnom bench

sizebench: $(CORE) $(IOSRC)
	$(CC) $(CFLAGS) -Iinclude -Isrc/core -o $(BUILD)/size_bench tools/size_bench.c src/core/scalar.c src/core/backend.c src/core/neon.c src/core/mac_accel.c $(METAL_SRC) $(LIBS)
	./$(BUILD)/size_bench

clean:
	rm -rf $(BUILD)

.PHONY: all test check-python bench sizebench clean fixtures bigfix perfgate membw gemmbench tps tpsbench tpsbench-all

# nomnom - Metal LLM inference engine for Apple Silicon. Mac-only, GNU Make 3.81+.
#
#   make           build/nomnom + build/libnomnom.a (metallib embedded when xcrun metal exists)
#   make test      kernel coverage gate, then every test binary via tests/run.sh
#   make debug     -O0 -g build in build/debug
#   make asan      ASan + UBSan build in build/asan, then its test suite
#   make mutate    each binary listed in tests/mutate.txt must fail when run with --mutate
#   make check     test + mutate + asan
#   make fmt       clang-format -i over src apps tests include bench and the Metal kernels
#   make probes    build and run the hardware probes in bench/probes
#   make profile   build $(BUILD)/profile, the per-kernel-group GPU profiler (bench/profile)
#   make mtp-dump  build $(BUILD)/mtp_dump, the MTP drafter feature capture (bench/mtp)
#   make routes-dump build $(BUILD)/routes_dump, the router's choices on a text (bench/routes)
#   make clean     remove $(BUILD)
#
# BUILD selects the output directory, so configurations never share objects.

CC         := clang
BUILD      := build
OPT        := -O3
SAN        :=
WARN       := -Wall -Wextra -Werror -Wshadow -Wstrict-prototypes -Wmissing-prototypes
CFLAGS     := $(OPT) $(SAN) -std=c11 $(WARN) -Iinclude -Isrc -MMD -MP
OBJCFLAGS  := -fobjc-arc
LDFLAGS    := $(SAN)
FRAMEWORKS := -framework Metal -framework Foundation -framework IOKit
PREFIX     ?= /usr/local
VERSION    := $(shell awk -F'"' '/NOMNOM_VERSION /{print $$2}' include/nomnom/nomnom.h)
DIST_DIR   := $(BUILD)/dist
DIST_PKG   := nomnom-$(VERSION)
DIST_ASSET := nomnom-darwin-arm64.tar.gz

OBJ := $(BUILD)/obj
GEN := $(BUILD)/gen
LIB := $(BUILD)/libnomnom.a
REF := $(BUILD)/libnomnom_ref.a

LIB_SRCS := $(shell find src -name '*.c' -o -name '*.m')
LIB_OBJS := $(addprefix $(OBJ)/,$(addsuffix .o,$(basename $(LIB_SRCS))))
GEN_OBJS := $(OBJ)/gen/kernels_src.o

KERNEL_SRCS := $(wildcard src/gpu/kernels/*.metal src/gpu/kernels/*.h src/gpu/abi.h)

CLI_SRCS := $(wildcard apps/nomnom/*.c)
CLI_OBJS := $(patsubst %.c,$(OBJ)/%.o,$(CLI_SRCS))

REF_SRCS := $(wildcard tests/ref/*.c)
REF_OBJS := $(patsubst %.c,$(OBJ)/%.o,$(REF_SRCS))

UNIT_SRCS := $(wildcard tests/unit/t_*.c)
GPU_SRCS  := $(wildcard tests/gpu/t_*.m)
MODEL_TEST := $(BUILD)/tests/t_model
UNIT_BINS := $(filter-out $(MODEL_TEST),$(patsubst tests/unit/%.c,$(BUILD)/tests/%,$(UNIT_SRCS)))
GPU_BINS  := $(patsubst tests/gpu/%.m,$(BUILD)/tests/%,$(GPU_SRCS))
TEST_BINS := $(UNIT_BINS) $(GPU_BINS) $(MODEL_TEST)
TEST_OBJS := $(patsubst %.c,$(OBJ)/%.o,$(UNIT_SRCS)) $(patsubst %.m,$(OBJ)/%.o,$(GPU_SRCS))

METAL_CC := $(shell xcrun --find metal 2>/dev/null)
ifneq ($(strip $(METAL_CC)),)
GEN_OBJS += $(OBJ)/gen/metallib.o
CFLAGS   += -DNN_HAVE_METALLIB
endif

.PHONY: all install dist test debug asan mutate check fmt probes profile mtp-dump routes-dump spec-replay clean
.DEFAULT_GOAL := all

all: $(BUILD)/nomnom $(LIB)

install: $(BUILD)/nomnom $(LIB)
	install -d $(DESTDIR)$(PREFIX)/bin $(DESTDIR)$(PREFIX)/include/nomnom $(DESTDIR)$(PREFIX)/lib
	install -m 755 $(BUILD)/nomnom $(DESTDIR)$(PREFIX)/bin/nomnom
	install -m 644 include/nomnom/nomnom.h $(DESTDIR)$(PREFIX)/include/nomnom/nomnom.h
	install -m 644 $(LIB) $(DESTDIR)$(PREFIX)/lib/libnomnom.a

dist: $(BUILD)/nomnom $(LIB)
	@test -n "$(VERSION)" || { echo "NOMNOM_VERSION is missing from include/nomnom/nomnom.h" >&2; exit 1; }
	rm -rf $(DIST_DIR)
	mkdir -p $(DIST_DIR)/$(DIST_PKG)/include/nomnom
	cp $(BUILD)/nomnom $(DIST_DIR)/$(DIST_PKG)/nomnom
	cp $(LIB) $(DIST_DIR)/$(DIST_PKG)/libnomnom.a
	cp include/nomnom/nomnom.h $(DIST_DIR)/$(DIST_PKG)/include/nomnom/nomnom.h
	cp LICENSE README.md $(DIST_DIR)/$(DIST_PKG)/
	COPYFILE_DISABLE=1 tar -C $(DIST_DIR) -czf $(DIST_DIR)/$(DIST_ASSET) $(DIST_PKG)
	@shasum -a 256 $(DIST_DIR)/$(DIST_ASSET)

# A pattern rule with two targets runs its recipe once for both, so a parallel
# build generates them once (make 3.81 has no grouped targets).
$(GEN)/kernels%src.c $(GEN)/kernels%all.metal: $(KERNEL_SRCS) tools/gen_kernels_src.py
	@mkdir -p $(GEN)
	python3 tools/gen_kernels_src.py $(GEN)

$(OBJ)/gen/kernels_src.o: $(GEN)/kernels_src.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(GEN)/kernels.metallib: $(GEN)/kernels_all.metal
	xcrun -sdk macosx metal -O2 -std=metal3.2 -c $(GEN)/kernels_all.metal -o $(GEN)/kernels.air
	xcrun -sdk macosx metallib $(GEN)/kernels.air -o $@

$(GEN)/metallib.c: $(GEN)/kernels.metallib tools/embed_metallib.py
	python3 tools/embed_metallib.py $< $@

$(OBJ)/gen/metallib.o: $(GEN)/metallib.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(LIB): $(LIB_OBJS) $(GEN_OBJS)
	@rm -f $@
	ar rcs $@ $^

$(REF): $(REF_OBJS)
	@rm -f $@
	ar rcs $@ $^

$(REF_OBJS) $(TEST_OBJS): CFLAGS += -Itests

$(OBJ)/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJ)/%.o: %.m
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(OBJCFLAGS) -c $< -o $@

$(BUILD)/nomnom: $(CLI_OBJS) $(LIB)
	$(CC) $(LDFLAGS) $(CLI_OBJS) $(LIB) $(FRAMEWORKS) -o $@

$(UNIT_BINS): $(BUILD)/tests/%: $(OBJ)/tests/unit/%.o $(REF) $(LIB)
	@mkdir -p $(dir $@)
	$(CC) $(LDFLAGS) $^ $(FRAMEWORKS) -o $@

$(BUILD)/tests/t_model: $(OBJ)/tests/unit/t_model.o $(OBJ)/apps/nomnom/model.o $(REF) $(LIB)
	@mkdir -p $(dir $@)
	$(CC) $(LDFLAGS) $^ $(FRAMEWORKS) -o $@

# the eviction helper is in apps/nomnom, not the library
$(BUILD)/tests/t_evict: $(OBJ)/apps/nomnom/evict.o

$(GPU_BINS): $(BUILD)/tests/%: $(OBJ)/tests/gpu/%.o $(REF) $(LIB)
	@mkdir -p $(dir $@)
	$(CC) $(LDFLAGS) $^ $(FRAMEWORKS) -o $@

test: $(BUILD)/nomnom $(TEST_BINS)
	@sh tests/check_kernels.sh $(BUILD)/tests/t_kernel_list
	@sh tests/run.sh $(TEST_BINS)

debug:
	$(MAKE) BUILD=$(BUILD)/debug OPT='-O0 -g' all

asan:
	$(MAKE) BUILD=$(BUILD)/asan OPT='-O1 -g' \
		SAN='-fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer' test

mutate: $(TEST_BINS)
	@n=0; fail=0; for t in $$(cat tests/mutate.txt); do \
		n=$$((n + 1)); b=$(BUILD)/tests/$$t; \
		if [ ! -x $$b ]; then echo "MISSING $$t"; fail=$$((fail + 1)); \
		elif $$b --mutate >$$b.mutate.log 2>&1; then echo "SURVIVED $$t (log: $$b.mutate.log)"; fail=$$((fail + 1)); \
		else echo "KILLED $$t"; fi; \
	done; echo "mutate: $$n listed, $$fail not killed"; test $$fail -eq 0

check:
	$(MAKE) test
	$(MAKE) mutate
	$(MAKE) asan

fmt:
	@command -v clang-format >/dev/null 2>&1 || { echo "fmt: clang-format not found (brew install clang-format)" >&2; exit 1; }
	clang-format -i $$(find src apps tests include bench -name '*.[chm]' ! -name unicode_tables.h)
	clang-format -i --assume-filename=kernel.cpp $$(find src/gpu/kernels -name '*.metal')

probes: $(BUILD)/membw $(BUILD)/gpuprobe $(BUILD)/mmaprobe $(BUILD)/cacheprobe $(BUILD)/gatherprobe $(BUILD)/aluprobe $(BUILD)/slcprobe $(BUILD)/dispatchprobe $(BUILD)/texprobe
	$(BUILD)/membw
	$(BUILD)/gpuprobe
	$(BUILD)/mmaprobe
	$(BUILD)/cacheprobe
	$(BUILD)/gatherprobe
	$(BUILD)/aluprobe --check
	$(BUILD)/aluprobe
	$(BUILD)/slcprobe
	$(BUILD)/dispatchprobe
	$(BUILD)/texprobe

$(BUILD)/membw: bench/probes/membw.c
	@mkdir -p $(dir $@)
	$(CC) -O3 -std=c11 $(WARN) $< -o $@

$(BUILD)/gpuprobe: bench/probes/gpuprobe.m
	@mkdir -p $(dir $@)
	$(CC) -O2 $(WARN) $(OBJCFLAGS) $(FRAMEWORKS) $< -o $@

$(BUILD)/mmaprobe: bench/probes/mmaprobe.m
	@mkdir -p $(dir $@)
	$(CC) -O2 $(WARN) $(OBJCFLAGS) $(FRAMEWORKS) $< -o $@

$(BUILD)/cacheprobe: bench/probes/cacheprobe.m
	@mkdir -p $(dir $@)
	$(CC) -O2 $(WARN) $(OBJCFLAGS) $(FRAMEWORKS) $< -o $@

$(BUILD)/gatherprobe: bench/probes/gatherprobe.m
	@mkdir -p $(dir $@)
	$(CC) -O2 $(WARN) $(OBJCFLAGS) $(FRAMEWORKS) $< -o $@

$(BUILD)/aluprobe: bench/probes/aluprobe.m
	@mkdir -p $(dir $@)
	$(CC) -O2 $(WARN) $(OBJCFLAGS) $(FRAMEWORKS) $< -o $@

$(BUILD)/slcprobe: bench/probes/slcprobe.m
	@mkdir -p $(dir $@)
	$(CC) -O2 $(WARN) $(OBJCFLAGS) $(FRAMEWORKS) $< -o $@

$(BUILD)/dispatchprobe: bench/probes/dispatchprobe.m
	@mkdir -p $(dir $@)
	$(CC) -O2 $(WARN) $(OBJCFLAGS) $(FRAMEWORKS) $< -o $@

$(BUILD)/texprobe: bench/probes/texprobe.m
	@mkdir -p $(dir $@)
	$(CC) -O2 $(WARN) $(OBJCFLAGS) $(FRAMEWORKS) $< -o $@

# The profiler links graph.m and prefill.m compiled with NN_PROFILE (src/model/prof.h) in place of the
# library's objects; the library is built without it.
PROF_SRCS := src/model/graph.m src/model/prefill.m src/model/rows.m
PROF_OBJS := $(patsubst %.m,$(OBJ)/prof/%.o,$(PROF_SRCS))
PROF_LINK := $(OBJ)/bench/profile/profile.o $(PROF_OBJS) \
	$(filter-out $(patsubst %.m,$(OBJ)/%.o,$(PROF_SRCS)),$(LIB_OBJS)) $(GEN_OBJS)

$(PROF_OBJS): $(OBJ)/prof/%.o: %.m
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(OBJCFLAGS) -DNN_PROFILE -c $< -o $@

$(OBJ)/bench/profile/profile.o: CFLAGS += -DNN_PROFILE

$(BUILD)/profile: $(PROF_LINK)
	$(CC) $(LDFLAGS) $^ $(FRAMEWORKS) -o $@

profile: $(BUILD)/profile

$(BUILD)/spec_replay: $(OBJ)/bench/spec_replay/replay.o $(LIB)
	$(CC) $(LDFLAGS) $^ $(FRAMEWORKS) -o $@

spec-replay: $(BUILD)/spec_replay

$(BUILD)/mtp_dump: $(OBJ)/bench/mtp/dump.o $(LIB)
	$(CC) $(LDFLAGS) $^ $(FRAMEWORKS) -o $@

mtp-dump: $(BUILD)/mtp_dump

$(BUILD)/routes_dump: $(OBJ)/bench/routes/routes.o $(LIB)
	$(CC) $(LDFLAGS) $^ $(FRAMEWORKS) -o $@

routes-dump: $(BUILD)/routes_dump

clean:
	rm -rf $(BUILD)

-include $(LIB_OBJS:.o=.d) $(GEN_OBJS:.o=.d) $(CLI_OBJS:.o=.d) $(REF_OBJS:.o=.d) $(TEST_OBJS:.o=.d) \
	$(PROF_OBJS:.o=.d) $(OBJ)/bench/profile/profile.d $(OBJ)/bench/mtp/dump.d $(OBJ)/bench/routes/routes.d

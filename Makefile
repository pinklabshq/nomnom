CC      ?= cc
CFLAGS  ?= -O2 -std=c99 -Wall -Wextra -Wshadow -Wvla -ffp-contract=off
LDLIBS  ?= -lm
BUILD   := build
CORE    := src/core/scalar.c src/core/backend.c src/core/neon.c src/core/gates.c

all: $(BUILD)/nomnom $(BUILD)/gates

$(BUILD):
	@mkdir -p $(BUILD)

$(BUILD)/nomnom: $(CORE) src/cli/main.c | $(BUILD)
	$(CC) $(CFLAGS) -Iinclude -o $@ $^ $(LDLIBS)

$(BUILD)/gates: tests/test_gates.c $(CORE) | $(BUILD)
	$(CC) $(CFLAGS) -Iinclude -o $@ $^ $(LDLIBS)

test: all
	./$(BUILD)/gates
	./$(BUILD)/nomnom selftest

bench: $(BUILD)/nomnom
	./$(BUILD)/nomnom bench

clean:
	rm -rf $(BUILD)

.PHONY: all test bench clean

all := libchaff
SONAME-libchaff := libnoise
LDLIBS-libchaff := -lm
PC_FILES := chaff.pc

WASM_SRCS := npm/wasm/chaff_wasm.c
WASM_GLOBAL_BASE := 1638400
NPM_BUILD_DEPS := wasm

TEST_SRC_DIR := tests
TEST_BIN_DIR := bin
TESTS := test_noise test_chaff test_symbols test_glsl test_chaff_multiview test_cascade
TEST_DEPS :=
TEST_LDLIBS := -lm
TEST_SRCS-test_symbols := src/libchaff.c

include ttypt/include.mk

CFLAGS := -I./include -O2 -Wno-overlength-strings ${CFLAGS} $(EXTRA_CFLAGS)

CHAFF_HDRS := include/ttypt/noise.h include/ttypt/chaff.h include/ttypt/chaff_surf.h include/ttypt/chaff_glsl.h

sync-npm-headers:
	@install -d npm/include/ttypt
	@install -m 644 ${CHAFF_HDRS} npm/include/ttypt/

all: sync-npm-headers

wasm: sync-npm-headers ${wasmtarget}
	@install -m 644 npm/dist/chaff.wasm npm/dist/noise.wasm

${TEST_BINS_AUTO}: ${CHAFF_HDRS}

bin/bench_noise${EXE}: tests/bench_noise.c ${CHAFF_HDRS}
	@mkdir -p bin
	${cc} ${CFLAGS} -o $@ tests/bench_noise.c -lm

test: all test-suite

bench: bin/bench_noise${EXE}
	./bin/bench_noise${EXE}

clean-extra::
	rm -rf bin npm/build npm/dist/*.wasm

.PHONY: all sync-npm-headers test bench wasm

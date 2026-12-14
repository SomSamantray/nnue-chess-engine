CXX ?= clang++
LTO ?= 1
PGO_EVAL ?= $(wildcard ../weights/best_v3.nnue)
PGO_EVAL_SMALL ?=
PGO_DEPTH ?= 11

IS_CLANG := $(findstring clang,$(shell $(CXX) --version 2>&1 | head -n 1))
ifeq ($(IS_CLANG),)
  CC ?= gcc
else
  CC ?= clang
endif

CXXFLAGS_BASE := -std=c++20 -Wall -Wextra -Werror -Wpedantic -pthread -Ithird_party/fathom
CXXFLAGS_RELEASE := $(CXXFLAGS_BASE) -O3 -DNDEBUG
CXXFLAGS_SAN := $(CXXFLAGS_BASE) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer
CXXFLAGS_TSAN := $(CXXFLAGS_BASE) -O1 -g -fsanitize=thread -fno-omit-frame-pointer

# Vendored MIT Fathom compiled as C11 without -flto, -Werror, -Wpedantic, or PGO instrumentation.
CFLAGS_FATHOM_BASE := -std=c11 -pthread -Ithird_party/fathom -Wno-unused-parameter -Wno-sign-compare -Wno-missing-field-initializers
CFLAGS_FATHOM_RELEASE := $(CFLAGS_FATHOM_BASE) -O3 -DNDEBUG
CFLAGS_FATHOM_SAN := $(CFLAGS_FATHOM_BASE) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer
CFLAGS_FATHOM_TSAN := $(CFLAGS_FATHOM_BASE) -O1 -g -fsanitize=thread -fno-omit-frame-pointer

UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)
ifeq ($(UNAME_S),Darwin)
  ifeq ($(UNAME_M),arm64)
    CXXFLAGS_RELEASE += -mcpu=native
    CFLAGS_FATHOM_RELEASE += -mcpu=native
  else ifeq ($(UNAME_M),x86_64)
    CXXFLAGS_RELEASE += -march=native
    CFLAGS_FATHOM_RELEASE += -march=native
  endif
else
  ifeq ($(UNAME_M),x86_64)
    CXXFLAGS_RELEASE += -march=native
    CFLAGS_FATHOM_RELEASE += -march=native
  else ifeq ($(UNAME_M),aarch64)
    CXXFLAGS_RELEASE += -march=native
    CFLAGS_FATHOM_RELEASE += -march=native
  endif
endif

ifeq ($(LTO),1)
  CXXFLAGS_RELEASE += -flto
endif

BUILD_DIR := build
CORE_SRCS := src/bitboard.cpp src/position.cpp src/movegen.cpp
ENGINE_SRCS := $(CORE_SRCS) src/nnue.cpp src/eval.cpp src/syzygy.cpp src/search.cpp src/datagen.cpp src/uci.cpp
FATHOM_SRC := third_party/fathom/tbprobe.c
FATHOM_OBJ := $(BUILD_DIR)/tbprobe.o
FATHOM_OBJ_SAN := $(BUILD_DIR)/tbprobe_san.o
FATHOM_OBJ_TSAN := $(BUILD_DIR)/tbprobe_tsan.o

.PHONY: all release pgo test-perft test-uci test-sanitizers test-tsan test clean

all: release

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(FATHOM_OBJ): $(FATHOM_SRC) | $(BUILD_DIR)
	$(CC) $(CFLAGS_FATHOM_RELEASE) -c $(FATHOM_SRC) -o $@

$(FATHOM_OBJ_SAN): $(FATHOM_SRC) | $(BUILD_DIR)
	$(CC) $(CFLAGS_FATHOM_SAN) -c $(FATHOM_SRC) -o $@

$(FATHOM_OBJ_TSAN): $(FATHOM_SRC) | $(BUILD_DIR)
	$(CC) $(CFLAGS_FATHOM_TSAN) -c $(FATHOM_SRC) -o $@

$(BUILD_DIR)/nnue-chess: $(ENGINE_SRCS) src/main.cpp $(FATHOM_OBJ) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_RELEASE) $(ENGINE_SRCS) src/main.cpp $(FATHOM_OBJ) -o $@

pgo: $(ENGINE_SRCS) src/main.cpp $(FATHOM_OBJ) | $(BUILD_DIR)
	rm -rf $(BUILD_DIR)/pgo $(BUILD_DIR)/nnue-chess-pgo-gen
	mkdir -p $(BUILD_DIR)/pgo
ifneq ($(IS_CLANG),)
	$(CXX) $(CXXFLAGS_RELEASE) -fprofile-instr-generate=$(BUILD_DIR)/pgo/default.profraw $(ENGINE_SRCS) src/main.cpp $(FATHOM_OBJ) -o $(BUILD_DIR)/nnue-chess-pgo-gen
	@{ $(if $(PGO_EVAL),echo "setoption name EvalFile value $(PGO_EVAL)";) $(if $(PGO_EVAL_SMALL),echo "setoption name EvalFileSmall value $(PGO_EVAL_SMALL)";) echo "bench $(PGO_DEPTH)"; echo "quit"; } | ./$(BUILD_DIR)/nnue-chess-pgo-gen
	@PROFDATA="$$(command -v llvm-profdata || xcrun --find llvm-profdata)" && "$$PROFDATA" merge -output=$(BUILD_DIR)/pgo/merged.profdata $(BUILD_DIR)/pgo/default.profraw
	$(CXX) $(CXXFLAGS_RELEASE) -fprofile-instr-use=$(BUILD_DIR)/pgo/merged.profdata $(ENGINE_SRCS) src/main.cpp $(FATHOM_OBJ) -o $(BUILD_DIR)/nnue-chess
else
	$(CXX) $(CXXFLAGS_RELEASE) -fprofile-generate=$(BUILD_DIR)/pgo $(ENGINE_SRCS) src/main.cpp $(FATHOM_OBJ) -o $(BUILD_DIR)/nnue-chess-pgo-gen
	@{ $(if $(PGO_EVAL),echo "setoption name EvalFile value $(PGO_EVAL)";) $(if $(PGO_EVAL_SMALL),echo "setoption name EvalFileSmall value $(PGO_EVAL_SMALL)";) echo "bench $(PGO_DEPTH)"; echo "quit"; } | ./$(BUILD_DIR)/nnue-chess-pgo-gen
	$(CXX) $(CXXFLAGS_RELEASE) -fprofile-use=$(BUILD_DIR)/pgo -fprofile-correction -Wno-missing-profile $(ENGINE_SRCS) src/main.cpp $(FATHOM_OBJ) -o $(BUILD_DIR)/nnue-chess
endif
	rm -rf $(BUILD_DIR)/pgo $(BUILD_DIR)/nnue-chess-pgo-gen

$(BUILD_DIR)/test_perft: $(CORE_SRCS) tests/test_perft.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_RELEASE) $(CORE_SRCS) tests/test_perft.cpp -o $@

$(BUILD_DIR)/test_perft_san: $(CORE_SRCS) tests/test_perft.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_SAN) $(CORE_SRCS) tests/test_perft.cpp -o $@

$(BUILD_DIR)/test_uci_and_nnue: $(ENGINE_SRCS) tests/test_uci_and_nnue.cpp $(FATHOM_OBJ) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_RELEASE) $(ENGINE_SRCS) tests/test_uci_and_nnue.cpp $(FATHOM_OBJ) -o $@

$(BUILD_DIR)/test_uci_and_nnue_san: $(ENGINE_SRCS) tests/test_uci_and_nnue.cpp $(FATHOM_OBJ_SAN) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_SAN) $(ENGINE_SRCS) tests/test_uci_and_nnue.cpp $(FATHOM_OBJ_SAN) -o $@

$(BUILD_DIR)/test_uci_and_nnue_tsan: $(ENGINE_SRCS) tests/test_uci_and_nnue.cpp $(FATHOM_OBJ_TSAN) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_TSAN) $(ENGINE_SRCS) tests/test_uci_and_nnue.cpp $(FATHOM_OBJ_TSAN) -o $@

release: $(BUILD_DIR)/nnue-chess

test-perft: $(BUILD_DIR)/test_perft
	./$(BUILD_DIR)/test_perft

test-uci: $(BUILD_DIR)/test_uci_and_nnue
	./$(BUILD_DIR)/test_uci_and_nnue

test-sanitizers: $(BUILD_DIR)/test_perft_san $(BUILD_DIR)/test_uci_and_nnue_san
	./$(BUILD_DIR)/test_perft_san
	./$(BUILD_DIR)/test_uci_and_nnue_san

test-tsan: $(BUILD_DIR)/test_uci_and_nnue_tsan
	./$(BUILD_DIR)/test_uci_and_nnue_tsan

test: release test-perft test-uci test-sanitizers

clean:
	rm -rf $(BUILD_DIR)

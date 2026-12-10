CXX ?= clang++
CXXFLAGS_BASE := -std=c++20 -Wall -Wextra -Werror -Wpedantic -pthread
CXXFLAGS_RELEASE := $(CXXFLAGS_BASE) -O3 -DNDEBUG
CXXFLAGS_SAN := $(CXXFLAGS_BASE) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer
CXXFLAGS_TSAN := $(CXXFLAGS_BASE) -O1 -g -fsanitize=thread -fno-omit-frame-pointer

UNAME_M := $(shell uname -m)
ifeq ($(UNAME_M),x86_64)
  CXXFLAGS_RELEASE += -march=native
endif

BUILD_DIR := build
CORE_SRCS := src/bitboard.cpp src/position.cpp src/movegen.cpp
ENGINE_SRCS := $(CORE_SRCS) src/nnue.cpp src/eval.cpp src/search.cpp src/uci.cpp

.PHONY: all release test-perft test-uci test-sanitizers test-tsan test clean

all: release

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/nnue-chess: $(ENGINE_SRCS) src/main.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_RELEASE) $(ENGINE_SRCS) src/main.cpp -o $@

$(BUILD_DIR)/test_perft: $(CORE_SRCS) tests/test_perft.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_RELEASE) $(CORE_SRCS) tests/test_perft.cpp -o $@

$(BUILD_DIR)/test_perft_san: $(CORE_SRCS) tests/test_perft.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_SAN) $(CORE_SRCS) tests/test_perft.cpp -o $@

$(BUILD_DIR)/test_uci_and_nnue: $(ENGINE_SRCS) tests/test_uci_and_nnue.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_RELEASE) $(ENGINE_SRCS) tests/test_uci_and_nnue.cpp -o $@

$(BUILD_DIR)/test_uci_and_nnue_san: $(ENGINE_SRCS) tests/test_uci_and_nnue.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_SAN) $(ENGINE_SRCS) tests/test_uci_and_nnue.cpp -o $@

$(BUILD_DIR)/test_uci_and_nnue_tsan: $(ENGINE_SRCS) tests/test_uci_and_nnue.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_TSAN) $(ENGINE_SRCS) tests/test_uci_and_nnue.cpp -o $@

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

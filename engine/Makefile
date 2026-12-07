CXX ?= clang++
CXXFLAGS_BASE := -std=c++20 -Wall -Wextra -Werror -Wpedantic
CXXFLAGS_RELEASE := $(CXXFLAGS_BASE) -O3 -DNDEBUG
CXXFLAGS_SAN := $(CXXFLAGS_BASE) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer

UNAME_M := $(shell uname -m)
ifeq ($(UNAME_M),x86_64)
  CXXFLAGS_RELEASE += -march=native
endif

BUILD_DIR := build
CORE_SRCS := src/bitboard.cpp src/position.cpp src/movegen.cpp

.PHONY: all release test-perft clean

all: release

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/test_perft: $(CORE_SRCS) tests/test_perft.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_RELEASE) $(CORE_SRCS) tests/test_perft.cpp -o $@

$(BUILD_DIR)/test_perft_san: $(CORE_SRCS) tests/test_perft.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_SAN) $(CORE_SRCS) tests/test_perft.cpp -o $@

release: $(BUILD_DIR)/test_perft

test-perft: $(BUILD_DIR)/test_perft $(BUILD_DIR)/test_perft_san
	./$(BUILD_DIR)/test_perft
	./$(BUILD_DIR)/test_perft_san

clean:
	rm -rf $(BUILD_DIR)

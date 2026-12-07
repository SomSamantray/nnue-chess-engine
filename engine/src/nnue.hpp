#pragma once

#include "position.hpp"
#include "types.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace nnue_chess {

struct NNUEHeader {
    char magic[8];
    uint32_t version;
    uint32_t input_size;
    uint32_t hidden_size;
    uint32_t qa;
    uint32_t qb;
    uint32_t scale;
    uint32_t payload_crc32;
};

static_assert(sizeof(NNUEHeader) == 36, "NNUEHeader must be 36 bytes");

constexpr uint32_t NNUE_VERSION = 1;
constexpr int NNUE_INPUT_SIZE = 768;
constexpr int NNUE_HIDDEN_SIZE = 512;
constexpr int NNUE_QA = 255;
constexpr int NNUE_QB = 64;
constexpr int NNUE_SCALE = 400;

inline int nnue_feature_index(Color perspective, Piece piece, Square sq) {
    Color pc = piece_color(piece);
    int pt = static_cast<int>(piece_type(piece));
    int s = (perspective == WHITE) ? static_cast<int>(sq) : static_cast<int>(mirror_square(sq));
    int color_offset = (pc == perspective) ? 0 : 384;
    return color_offset + pt * 64 + s;
}

uint32_t compute_crc32(const uint8_t* data, size_t len);

struct alignas(64) NNUEAccumulator {
    std::array<int16_t, NNUE_HIDDEN_SIZE> white{};
    std::array<int16_t, NNUE_HIDDEN_SIZE> black{};
};

class NNUENetwork {
public:
    NNUENetwork() = default;

    bool load_from_file(const std::string& path, std::string* error_out = nullptr);
    bool load_from_bytes(const uint8_t* data, size_t size, std::string* error_out = nullptr);
    void unload();

    bool is_loaded() const { return loaded_; }
    const std::string& loaded_path() const { return loaded_path_; }

    void refresh_accumulator(const Position& pos, NNUEAccumulator& acc) const;
    void update_accumulator(const NNUEAccumulator& prev, NNUEAccumulator& next,
                            const DirtyList& dirty) const;
    int evaluate_accumulator(const NNUEAccumulator& acc, Color stm) const;
    int evaluate_position(const Position& pos) const;

private:
    void add_feature(int16_t* acc, int feature_idx) const;
    void sub_feature(int16_t* acc, int feature_idx) const;

    bool loaded_ = false;
    std::string loaded_path_;
    std::vector<int16_t> ft_weights_;   // [768 * 512]
    std::array<int16_t, NNUE_HIDDEN_SIZE> ft_bias_{};
    std::array<int16_t, 2 * NNUE_HIDDEN_SIZE> out_weights_{};
    int32_t out_bias_ = 0;
};

class NNUEStack {
public:
    NNUEStack();

    void reset(const NNUENetwork& net, const Position& pos);
    void push_apply(const NNUENetwork& net, const DirtyList& dirty);
    void pop();
    const NNUEAccumulator& top() const { return stack_[top_idx_]; }
    int evaluate(const NNUENetwork& net, Color stm) const {
        return net.evaluate_accumulator(stack_[top_idx_], stm);
    }

private:
    std::vector<NNUEAccumulator> stack_;
    size_t top_idx_ = 0;
};

}  // namespace nnue_chess

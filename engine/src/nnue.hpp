#pragma once

#include "position.hpp"
#include "types.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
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

struct NNUEHeaderV2 {
    char magic[8];
    uint32_t version;
    uint32_t input_size;
    uint32_t king_buckets;
    uint32_t hidden_size;
    uint32_t output_buckets;
    uint32_t qa;
    uint32_t qb;
    uint32_t scale;
    uint32_t payload_crc32;
};

struct NNUEHeaderV4 {
    char magic[8];
    uint32_t version;
    uint32_t input_size;
    uint32_t king_buckets;
    uint32_t hidden_size;
    uint32_t l2_size;
    uint32_t l3_size;
    uint32_t output_buckets;
    uint32_t qa;
    uint32_t q1;
    uint32_t q2;
    uint32_t q3;
    uint32_t scale;
    uint32_t payload_crc32;
};

static_assert(sizeof(NNUEHeader) == 36, "NNUEHeader must be 36 bytes");
static_assert(sizeof(NNUEHeaderV2) == 44, "NNUEHeaderV2 must be 44 bytes");
static_assert(sizeof(NNUEHeaderV4) == 60, "NNUEHeaderV4 must be 60 bytes");

constexpr uint32_t NNUE_VERSION = 1;
constexpr uint32_t NNUE_V2_VERSION = 2;
constexpr uint32_t NNUE_V3_VERSION = 3;
constexpr uint32_t NNUE_V4_VERSION = 4;
constexpr uint32_t NNUE_V5_VERSION = 5;
constexpr int NNUE_INPUT_SIZE = 768;
constexpr int NNUE_HIDDEN_SIZE = 512;
constexpr int NNUE_V2_KING_BUCKETS = 8;
constexpr int NNUE_V3_KING_BUCKETS = 16;
constexpr int NNUE_V4_KING_BUCKETS = 16;
constexpr int NNUE_V5_KING_BUCKETS = 32;
constexpr int NNUE_MAX_KING_BUCKETS = 32;
constexpr int NNUE_V2_HIDDEN_SIZE = 1024;
constexpr int NNUE_V3_HIDDEN_SIZE = 1024;
constexpr int NNUE_V4_HIDDEN_SIZE = 1024;
constexpr int NNUE_V5_HIDDEN_SIZE = 1024;
constexpr int NNUE_V4_L2_SIZE = 16;
constexpr int NNUE_V4_L3_SIZE = 32;
constexpr int NNUE_V4_MAX_L2_SIZE = 64;
constexpr int NNUE_V4_MAX_L3_SIZE = 64;
constexpr int NNUE_V2_OUTPUT_BUCKETS = 8;
constexpr int NNUE_V3_OUTPUT_BUCKETS = 8;
constexpr int NNUE_V4_OUTPUT_BUCKETS = 8;
constexpr int NNUE_V5_OUTPUT_BUCKETS = 8;
constexpr int NNUE_MAX_HIDDEN_SIZE = 1536;
constexpr int NNUE_DEFAULT_DUAL_THRESHOLD = 550;  // Stockfish-style |material_diff| cp gate (~Rook+)

inline int nnue_simple_material_diff(const Position& pos) {
    static constexpr int MAT_VAL[5] = {100, 320, 330, 500, 900};
    int diff = 0;
    for (int pt = 0; pt < 5; ++pt) {
        PieceType p = static_cast<PieceType>(pt);
        diff += (popcount(pos.pieces(WHITE, p)) - popcount(pos.pieces(BLACK, p))) * MAT_VAL[pt];
    }
    return diff >= 0 ? diff : -diff;
}
constexpr int NNUE_QA = 255;
constexpr int NNUE_QB = 64;
constexpr int NNUE_V4_Q1 = 64;
constexpr int NNUE_V4_Q2 = 64;
constexpr int NNUE_V4_Q3 = 64;
constexpr int64_t NNUE_V4_L1_SCALE = 127 * NNUE_V4_Q1;  // 8128
constexpr int64_t NNUE_V4_L2_SCALE = 126 * NNUE_V4_Q2;  // 8064
constexpr int64_t NNUE_V4_L3_SCALE = 124 * NNUE_V4_Q3;  // 7936
constexpr int NNUE_SCALE = 400;

// 8 horizontal-symmetric king buckets (perspective-oriented: a1=0 .. h8=63).
constexpr std::array<int, 64> NNUE_V2_KING_BUCKET_MAP = {
    0, 1, 2, 3, 3, 2, 1, 0,
    4, 4, 5, 5, 5, 5, 4, 4,
    6, 6, 6, 6, 6, 6, 6, 6,
    6, 6, 6, 6, 6, 6, 6, 6,
    7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7,
};

// 16 horizontal-symmetric king buckets (perspective-oriented: a1=0 .. h8=63).
constexpr std::array<int, 64> NNUE_V3_KING_BUCKET_MAP = {
     0,  1,  2,  3,  3,  2,  1,  0,
     4,  5,  6,  7,  7,  6,  5,  4,
     8,  9, 10, 11, 11, 10,  9,  8,
     8,  9, 10, 11, 11, 10,  9,  8,
    12, 12, 13, 13, 13, 13, 12, 12,
    12, 12, 13, 13, 13, 13, 12, 12,
    14, 14, 15, 15, 15, 15, 14, 14,
    14, 14, 15, 15, 15, 15, 14, 14,
};

// 32 horizontal-symmetric king buckets (one unique bucket per mirrored king square, a1=0 .. h8=63).
constexpr std::array<int, 64> NNUE_V5_KING_BUCKET_MAP = {
     0,  1,  2,  3,  3,  2,  1,  0,
     4,  5,  6,  7,  7,  6,  5,  4,
     8,  9, 10, 11, 11, 10,  9,  8,
    12, 13, 14, 15, 15, 14, 13, 12,
    16, 17, 18, 19, 19, 18, 17, 16,
    20, 21, 22, 23, 23, 22, 21, 20,
    24, 25, 26, 27, 27, 26, 25, 24,
    28, 29, 30, 31, 31, 30, 29, 28,
};

inline int nnue_feature_index(Color perspective, Piece piece, Square sq) {
    Color pc = piece_color(piece);
    int pt = static_cast<int>(piece_type(piece));
    int s = (perspective == WHITE) ? static_cast<int>(sq) : static_cast<int>(mirror_square(sq));
    int color_offset = (pc == perspective) ? 0 : 384;
    return color_offset + pt * 64 + s;
}

inline int nnue_v2_king_bucket(Color perspective, Square king_sq) {
    int oriented = (perspective == WHITE) ? static_cast<int>(king_sq)
                                          : static_cast<int>(mirror_square(king_sq));
    return NNUE_V2_KING_BUCKET_MAP[static_cast<size_t>(oriented)];
}

inline int nnue_v3_king_bucket(Color perspective, Square king_sq) {
    int oriented = (perspective == WHITE) ? static_cast<int>(king_sq)
                                          : static_cast<int>(mirror_square(king_sq));
    return NNUE_V3_KING_BUCKET_MAP[static_cast<size_t>(oriented)];
}

inline int nnue_v5_king_bucket(Color perspective, Square king_sq) {
    int oriented = (perspective == WHITE) ? static_cast<int>(king_sq)
                                          : static_cast<int>(mirror_square(king_sq));
    return NNUE_V5_KING_BUCKET_MAP[static_cast<size_t>(oriented)];
}

inline int nnue_king_bucket(uint32_t version, Color perspective, Square king_sq) {
    if (version >= NNUE_V5_VERSION) return nnue_v5_king_bucket(perspective, king_sq);
    if (version >= NNUE_V3_VERSION) return nnue_v3_king_bucket(perspective, king_sq);
    if (version == NNUE_V2_VERSION) return nnue_v2_king_bucket(perspective, king_sq);
    return 0;
}

inline bool nnue_v2_king_mirror(Square king_sq) {
    return (static_cast<int>(king_sq) & 7) >= 4;
}

inline int nnue_v2_feature_index(Color perspective, Piece piece, Square sq,
                                 int king_bucket, bool h_mirror) {
    Color pc = piece_color(piece);
    int pt = static_cast<int>(piece_type(piece));
    int s = (perspective == WHITE) ? static_cast<int>(sq) : static_cast<int>(mirror_square(sq));
    if (h_mirror) s ^= 7;
    int color_offset = (pc == perspective) ? 0 : 384;
    return king_bucket * NNUE_INPUT_SIZE + color_offset + pt * 64 + s;
}

inline int nnue_output_bucket(int piece_count, int num_buckets) {
    if (num_buckets <= 1) return 0;
    return std::clamp((piece_count - 2) / 4, 0, num_buckets - 1);
}

uint32_t compute_crc32(const uint8_t* data, size_t len);

struct alignas(64) NNUEAccumulator {
    std::array<int16_t, NNUE_MAX_HIDDEN_SIZE> white{};
    std::array<int16_t, NNUE_MAX_HIDDEN_SIZE> black{};
    int white_bucket = 0;
    int black_bucket = 0;
    bool white_mirror = false;
    bool black_mirror = false;
    int piece_count = 32;
};

struct alignas(64) FinnyEntry {
    std::array<int16_t, NNUE_MAX_HIDDEN_SIZE> acc{};
    std::array<Bitboard, 6> by_type{};
    std::array<Bitboard, 2> by_color{};
    bool initialized = false;
};

struct alignas(64) NNUEStackEntry {
    NNUEAccumulator acc{};
    DirtyList dirty{};
    Square wk = NO_SQ;
    Square bk = NO_SQ;
    int piece_count = 32;
    bool computed = false;
};

static constexpr int NNUE_SMALL_MAX_HIDDEN = 128;

struct alignas(64) SmallAccEntry {
    std::array<int16_t, NNUE_SMALL_MAX_HIDDEN> white{};
    std::array<int16_t, NNUE_SMALL_MAX_HIDDEN> black{};
    int white_bucket = 0;
    int black_bucket = 0;
    bool white_mirror = false;
    bool black_mirror = false;
    bool computed = false;
};

struct alignas(64) SmallFinnyEntry {
    std::array<int16_t, NNUE_SMALL_MAX_HIDDEN> acc{};
    std::array<Bitboard, 6> by_type{};
    std::array<Bitboard, 2> by_color{};
    bool initialized = false;
};

struct SmallAccCache {
    std::vector<SmallAccEntry> entries;
    std::vector<SmallFinnyEntry> finny;

    SmallAccEntry& at(size_t idx) { return entries[idx]; }
    SmallFinnyEntry& finny_slot(int perspective, int bucket, bool mirror) {
        size_t idx = (static_cast<size_t>(perspective) * static_cast<size_t>(NNUE_MAX_KING_BUCKETS) +
                      static_cast<size_t>(bucket)) *
                         2ULL +
                     static_cast<size_t>(mirror ? 1 : 0);
        return finny[idx];
    }
};

class NNUENetwork {
public:
    NNUENetwork() = default;

    bool load_from_file(const std::string& path, std::string* error_out = nullptr);
    bool load_from_bytes(const uint8_t* data, size_t size, std::string* error_out = nullptr);
    void unload();

    bool load_small_from_file(const std::string& path, std::string* error_out = nullptr);
    bool load_small_from_bytes(const uint8_t* data, size_t size, std::string* error_out = nullptr);
    void unload_small();
    bool has_small() const { return small_net_ && small_net_->is_loaded(); }
    const NNUENetwork& small() const { return *small_net_; }
    int dual_threshold() const { return dual_threshold_; }
    void set_dual_threshold(int cp) { dual_threshold_ = std::clamp(cp, 0, 4000); }

    bool is_loaded() const { return loaded_; }
    uint32_t version() const { return version_; }
    int hidden_size() const { return hidden_size_; }
    int l2_size() const { return l2_size_; }
    int l3_size() const { return l3_size_; }
    int king_buckets() const { return king_buckets_; }
    int output_buckets() const { return output_buckets_; }
    const std::string& loaded_path() const { return loaded_path_; }

    void refresh_accumulator(const Position& pos, NNUEAccumulator& acc) const;
    void refresh_perspective(const Position& pos, Color perspective, int16_t* acc_out,
                             int king_bucket, bool h_mirror) const;
    void refresh_perspective_finny(const Position& pos, Color perspective, int16_t* acc_out,
                                   FinnyEntry& finny, int king_bucket, bool h_mirror) const;
    void refresh_perspective_finny_raw(const Position& pos, Color perspective, int16_t* acc_out,
                                       int16_t* finny_acc, std::array<Bitboard, 6>& finny_by_type,
                                       std::array<Bitboard, 2>& finny_by_color, bool& finny_init,
                                       int king_bucket, bool h_mirror) const;
    void apply_dirty_perspective(const int16_t* prev, int16_t* next, Color perspective,
                                 const DirtyList& dirty, int king_bucket, bool h_mirror) const;
    void update_accumulator(const NNUEAccumulator& prev, NNUEAccumulator& next,
                            const Position& pos, const DirtyList& dirty) const;
    int evaluate_accumulator(const NNUEAccumulator& acc, Color stm) const;
    int evaluate_v3_raw(const int16_t* white, const int16_t* black, int piece_count, Color stm) const;
    int evaluate_v4_scalar_reference(const NNUEAccumulator& acc, Color stm) const;
    void measure_v4_nnz_stats(const Position& pos, int& nnz_chunks, int& total_chunks) const;
    int evaluate_position(const Position& pos) const;

private:
    void add_feature(int16_t* acc, int feature_idx) const;
    void sub_feature(int16_t* acc, int feature_idx) const;
    void sub_add_feature(const int16_t* prev, int16_t* next, int sub_idx, int add_idx) const;
    void sub_sub_add_feature(const int16_t* prev, int16_t* next, int sub1, int sub2, int add1) const;
    int evaluate_v4_accumulator(const NNUEAccumulator& acc, Color stm) const;

    bool loaded_ = false;
    bool fast_i16_out_ = false;
    uint32_t version_ = NNUE_VERSION;
    int hidden_size_ = NNUE_HIDDEN_SIZE;
    int l2_size_ = 0;
    int l3_size_ = 0;
    int king_buckets_ = 1;
    int output_buckets_ = 1;
    std::string loaded_path_;
    std::vector<int16_t> ft_weights_;  // [king_buckets * 768 * hidden_size]
    std::array<int16_t, NNUE_MAX_HIDDEN_SIZE> ft_bias_{};
    std::vector<int16_t> out_weights_;  // V1/V2: [output_buckets * 2 * H], V3 pairwise: [output_buckets * H]
    std::vector<int32_t> out_bias_;     // [output_buckets]
    // NNUEV4 pure-integer deep head weights (packed for 4-byte SDOT chunks)
    std::vector<int8_t> v4_l1_packed_;   // [output_buckets * (H/4) * L2 * 4]
    std::vector<int32_t> v4_l1_bias_;    // [output_buckets * L2]
    std::vector<int8_t> v4_l2_packed_;   // [output_buckets * (L2/4) * L3 * 4]
    std::vector<int32_t> v4_l2_bias_;    // [output_buckets * L3]
    std::vector<int8_t> v4_l3_weights_;  // [output_buckets * L3]
    std::vector<int32_t> v4_l3_bias_;    // [output_buckets]
    std::unique_ptr<NNUENetwork> small_net_;
    int dual_threshold_ = NNUE_DEFAULT_DUAL_THRESHOLD;
};

class NNUEStack {
public:
    NNUEStack();

    void reset(const NNUENetwork& net, const Position& pos);
    void push_apply(const NNUENetwork& net, const Position& pos, const DirtyList& dirty);
    void pop();
    void materialize(const NNUENetwork& net, const Position& pos);
    int evaluate(const NNUENetwork& net, const Position& pos);

private:
    FinnyEntry& finny_slot(int perspective, int bucket, bool mirror) {
        size_t idx = (static_cast<size_t>(perspective) * static_cast<size_t>(NNUE_MAX_KING_BUCKETS) +
                      static_cast<size_t>(bucket)) *
                         2ULL +
                     static_cast<size_t>(mirror ? 1 : 0);
        return finny_[idx];
    }

    void materialize_small(const NNUENetwork& small_net, const Position& pos);

    std::vector<NNUEStackEntry> stack_;
    std::vector<FinnyEntry> finny_;
    std::unique_ptr<SmallAccCache> small_cache_;
    std::unique_ptr<NNUEStack> small_stack_;
    size_t top_idx_ = 0;
};

}  // namespace nnue_chess

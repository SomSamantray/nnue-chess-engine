#include "../src/eval.hpp"
#include "../src/movegen.hpp"
#include "../src/nnue.hpp"
#include "../src/position.hpp"
#include "../src/search.hpp"
#include "../src/uci.hpp"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace nnue_chess;

namespace {

void write_u32_le(std::vector<uint8_t>& buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFU));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFFU));
    buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFFU));
    buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFFU));
}

void write_i16_le(std::vector<uint8_t>& buf, int16_t v) {
    uint16_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    buf.push_back(static_cast<uint8_t>(u & 0xFFU));
    buf.push_back(static_cast<uint8_t>((u >> 8) & 0xFFU));
}

std::vector<uint8_t> make_synthetic_nnue_bytes() {
    std::vector<uint8_t> payload;
    constexpr size_t FT_W = static_cast<size_t>(NNUE_INPUT_SIZE) * NNUE_HIDDEN_SIZE;
    payload.reserve((FT_W + NNUE_HIDDEN_SIZE + 2 * NNUE_HIDDEN_SIZE) * 2 + 4);

    uint32_t rng = 0x12345678U;
    auto next_i16 = [&](int range) -> int16_t {
        rng = rng * 1664525U + 1013904223U;
        return static_cast<int16_t>((static_cast<int>((rng >> 16) % static_cast<uint32_t>(2 * range + 1))) - range);
    };

    for (size_t i = 0; i < FT_W; ++i) write_i16_le(payload, next_i16(40));
    for (int i = 0; i < NNUE_HIDDEN_SIZE; ++i) write_i16_le(payload, next_i16(20));
    for (int i = 0; i < 2 * NNUE_HIDDEN_SIZE; ++i) write_i16_le(payload, next_i16(30));
    write_u32_le(payload, static_cast<uint32_t>(120));

    uint32_t crc = compute_crc32(payload.data(), payload.size());

    std::vector<uint8_t> out;
    out.reserve(sizeof(NNUEHeader) + payload.size());
    const char magic[8] = {'N', 'N', 'U', 'E', 'V', '1', '\0', '\0'};
    out.insert(out.end(), magic, magic + 8);
    write_u32_le(out, NNUE_VERSION);
    write_u32_le(out, NNUE_INPUT_SIZE);
    write_u32_le(out, NNUE_HIDDEN_SIZE);
    write_u32_le(out, NNUE_QA);
    write_u32_le(out, NNUE_QB);
    write_u32_le(out, NNUE_SCALE);
    write_u32_le(out, crc);
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

std::vector<uint8_t> make_synthetic_nnue_v2_bytes() {
    std::vector<uint8_t> payload;
    constexpr size_t FT_W = static_cast<size_t>(NNUE_V2_KING_BUCKETS) * NNUE_INPUT_SIZE * NNUE_V2_HIDDEN_SIZE;
    constexpr size_t OUT_W = static_cast<size_t>(NNUE_V2_OUTPUT_BUCKETS) * 2 * NNUE_V2_HIDDEN_SIZE;
    payload.reserve((FT_W + NNUE_V2_HIDDEN_SIZE + OUT_W) * 2 + NNUE_V2_OUTPUT_BUCKETS * 4);

    uint32_t rng = 0x87654321U;
    auto next_i16 = [&](int range) -> int16_t {
        rng = rng * 1664525U + 1013904223U;
        return static_cast<int16_t>((static_cast<int>((rng >> 16) % static_cast<uint32_t>(2 * range + 1))) - range);
    };

    for (size_t i = 0; i < FT_W; ++i) write_i16_le(payload, next_i16(35));
    for (int i = 0; i < NNUE_V2_HIDDEN_SIZE; ++i) write_i16_le(payload, next_i16(18));
    for (size_t i = 0; i < OUT_W; ++i) write_i16_le(payload, next_i16(25));
    for (int b = 0; b < NNUE_V2_OUTPUT_BUCKETS; ++b) write_u32_le(payload, static_cast<uint32_t>(80 + b * 15));

    uint32_t crc = compute_crc32(payload.data(), payload.size());

    std::vector<uint8_t> out;
    out.reserve(sizeof(NNUEHeaderV2) + payload.size());
    const char magic[8] = {'N', 'N', 'U', 'E', 'V', '2', '\0', '\0'};
    out.insert(out.end(), magic, magic + 8);
    write_u32_le(out, NNUE_V2_VERSION);
    write_u32_le(out, NNUE_INPUT_SIZE);
    write_u32_le(out, NNUE_V2_KING_BUCKETS);
    write_u32_le(out, NNUE_V2_HIDDEN_SIZE);
    write_u32_le(out, NNUE_V2_OUTPUT_BUCKETS);
    write_u32_le(out, NNUE_QA);
    write_u32_le(out, NNUE_QB);
    write_u32_le(out, NNUE_SCALE);
    write_u32_le(out, crc);
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

std::vector<uint8_t> make_synthetic_nnue_v3_bytes(int max_out_weight = 25) {
    std::vector<uint8_t> payload;
    constexpr size_t FT_W = static_cast<size_t>(NNUE_V3_KING_BUCKETS) * NNUE_INPUT_SIZE * NNUE_V3_HIDDEN_SIZE;
    constexpr size_t OUT_W = static_cast<size_t>(NNUE_V3_OUTPUT_BUCKETS) * NNUE_V3_HIDDEN_SIZE;
    payload.reserve((FT_W + NNUE_V3_HIDDEN_SIZE + OUT_W) * 2 + NNUE_V3_OUTPUT_BUCKETS * 4);

    uint32_t rng = 0x31415926U;
    auto next_i16 = [&](int range) -> int16_t {
        rng = rng * 1664525U + 1013904223U;
        return static_cast<int16_t>((static_cast<int>((rng >> 16) % static_cast<uint32_t>(2 * range + 1))) - range);
    };

    for (size_t i = 0; i < FT_W; ++i) write_i16_le(payload, next_i16(35));
    for (int i = 0; i < NNUE_V3_HIDDEN_SIZE; ++i) write_i16_le(payload, next_i16(18));
    for (size_t i = 0; i < OUT_W; ++i) write_i16_le(payload, next_i16(max_out_weight));
    for (int b = 0; b < NNUE_V3_OUTPUT_BUCKETS; ++b) write_u32_le(payload, static_cast<uint32_t>(60 + b * 20));

    uint32_t crc = compute_crc32(payload.data(), payload.size());

    std::vector<uint8_t> out;
    out.reserve(sizeof(NNUEHeaderV2) + payload.size());
    const char magic[8] = {'N', 'N', 'U', 'E', 'V', '3', '\0', '\0'};
    out.insert(out.end(), magic, magic + 8);
    write_u32_le(out, NNUE_V3_VERSION);
    write_u32_le(out, NNUE_INPUT_SIZE);
    write_u32_le(out, NNUE_V3_KING_BUCKETS);
    write_u32_le(out, NNUE_V3_HIDDEN_SIZE);
    write_u32_le(out, NNUE_V3_OUTPUT_BUCKETS);
    write_u32_le(out, NNUE_QA);
    write_u32_le(out, NNUE_QB);
    write_u32_le(out, NNUE_SCALE);
    write_u32_le(out, crc);
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

std::vector<uint8_t> make_synthetic_nnue_v4_bytes(int16_t ft_bias_shift = 0, int max_l1_w = 60) {
    constexpr size_t FT_W = static_cast<size_t>(NNUE_V4_KING_BUCKETS) * NNUE_INPUT_SIZE * NNUE_V4_HIDDEN_SIZE;
    constexpr size_t L1_W = static_cast<size_t>(NNUE_V4_OUTPUT_BUCKETS) * NNUE_V4_HIDDEN_SIZE * NNUE_V4_L2_SIZE;
    constexpr size_t L1_B = static_cast<size_t>(NNUE_V4_OUTPUT_BUCKETS) * NNUE_V4_L2_SIZE;
    constexpr size_t L2_W = static_cast<size_t>(NNUE_V4_OUTPUT_BUCKETS) * NNUE_V4_L2_SIZE * NNUE_V4_L3_SIZE;
    constexpr size_t L2_B = static_cast<size_t>(NNUE_V4_OUTPUT_BUCKETS) * NNUE_V4_L3_SIZE;
    constexpr size_t L3_W = static_cast<size_t>(NNUE_V4_OUTPUT_BUCKETS) * NNUE_V4_L3_SIZE;
    constexpr size_t L3_B = static_cast<size_t>(NNUE_V4_OUTPUT_BUCKETS);

    std::vector<uint8_t> payload;
    payload.reserve((FT_W + NNUE_V4_HIDDEN_SIZE) * 2 + (L1_W + L2_W + L3_W) + (L1_B + L2_B + L3_B) * 4);

    uint32_t rng = 0x27182818U;
    auto next_i16 = [&](int range) -> int16_t {
        rng = rng * 1664525U + 1013904223U;
        return static_cast<int16_t>((static_cast<int>((rng >> 16) % static_cast<uint32_t>(2 * range + 1))) - range);
    };
    auto next_i8 = [&](int range) -> uint8_t {
        rng = rng * 1664525U + 1013904223U;
        int v = static_cast<int>((rng >> 16) % static_cast<uint32_t>(2 * range + 1)) - range;
        return static_cast<uint8_t>(static_cast<int8_t>(v));
    };

    for (size_t i = 0; i < FT_W; ++i) write_i16_le(payload, next_i16(35));
    for (int i = 0; i < NNUE_V4_HIDDEN_SIZE; ++i) {
        write_i16_le(payload, static_cast<int16_t>(next_i16(20) + ft_bias_shift));
    }
    for (size_t i = 0; i < L1_W; ++i) payload.push_back(next_i8(max_l1_w));
    for (size_t i = 0; i < L1_B; ++i) write_u32_le(payload, static_cast<uint32_t>(static_cast<int32_t>(next_i16(2000))));
    for (size_t i = 0; i < L2_W; ++i) payload.push_back(next_i8(55));
    for (size_t i = 0; i < L2_B; ++i) write_u32_le(payload, static_cast<uint32_t>(static_cast<int32_t>(next_i16(1500))));
    for (size_t i = 0; i < L3_W; ++i) payload.push_back(next_i8(55));
    for (size_t i = 0; i < L3_B; ++i) write_u32_le(payload, static_cast<uint32_t>(static_cast<int32_t>(next_i16(1000))));

    uint32_t crc = compute_crc32(payload.data(), payload.size());

    std::vector<uint8_t> out;
    out.reserve(sizeof(NNUEHeaderV4) + payload.size());
    const char magic[8] = {'N', 'N', 'U', 'E', 'V', '4', '\0', '\0'};
    out.insert(out.end(), magic, magic + 8);
    write_u32_le(out, NNUE_V4_VERSION);
    write_u32_le(out, NNUE_INPUT_SIZE);
    write_u32_le(out, NNUE_V4_KING_BUCKETS);
    write_u32_le(out, NNUE_V4_HIDDEN_SIZE);
    write_u32_le(out, NNUE_V4_L2_SIZE);
    write_u32_le(out, NNUE_V4_L3_SIZE);
    write_u32_le(out, NNUE_V4_OUTPUT_BUCKETS);
    write_u32_le(out, NNUE_QA);
    write_u32_le(out, NNUE_V4_Q1);
    write_u32_le(out, NNUE_V4_Q2);
    write_u32_le(out, NNUE_V4_Q3);
    write_u32_le(out, NNUE_SCALE);
    write_u32_le(out, crc);
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

std::vector<uint8_t> make_synthetic_nnue_v3_small_bytes(int hidden = 128) {
    const size_t FT_W = static_cast<size_t>(NNUE_V3_KING_BUCKETS) * NNUE_INPUT_SIZE * static_cast<size_t>(hidden);
    const size_t OUT_W = static_cast<size_t>(NNUE_V3_OUTPUT_BUCKETS) * static_cast<size_t>(hidden);
    std::vector<uint8_t> payload;
    payload.reserve((FT_W + static_cast<size_t>(hidden) + OUT_W) * 2 + NNUE_V3_OUTPUT_BUCKETS * 4);
    uint32_t rng = 0x13579BDFU;
    auto next_i16 = [&](int range) -> int16_t {
        rng = rng * 1664525U + 1013904223U;
        return static_cast<int16_t>((static_cast<int>((rng >> 16) % static_cast<uint32_t>(2 * range + 1))) - range);
    };
    for (size_t i = 0; i < FT_W; ++i) write_i16_le(payload, next_i16(25));
    for (int i = 0; i < hidden; ++i) write_i16_le(payload, next_i16(15));
    for (size_t i = 0; i < OUT_W; ++i) write_i16_le(payload, next_i16(80));
    for (int b = 0; b < NNUE_V3_OUTPUT_BUCKETS; ++b) write_u32_le(payload, static_cast<uint32_t>(40 + b * 15));
    uint32_t crc = compute_crc32(payload.data(), payload.size());
    std::vector<uint8_t> out;
    out.reserve(sizeof(NNUEHeaderV2) + payload.size());
    const char magic[8] = {'N', 'N', 'U', 'E', 'V', '3', '\0', '\0'};
    out.insert(out.end(), magic, magic + 8);
    write_u32_le(out, NNUE_V3_VERSION);
    write_u32_le(out, NNUE_INPUT_SIZE);
    write_u32_le(out, NNUE_V3_KING_BUCKETS);
    write_u32_le(out, static_cast<uint32_t>(hidden));
    write_u32_le(out, NNUE_V3_OUTPUT_BUCKETS);
    write_u32_le(out, NNUE_QA);
    write_u32_le(out, NNUE_QB);
    write_u32_le(out, NNUE_SCALE);
    write_u32_le(out, crc);
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

std::vector<uint8_t> make_synthetic_nnue_v5_bytes(int hidden = 1536, int16_t ft_bias_shift = -40) {
    const size_t FT_W = static_cast<size_t>(NNUE_V5_KING_BUCKETS) * NNUE_INPUT_SIZE * static_cast<size_t>(hidden);
    const size_t L1_W = static_cast<size_t>(NNUE_V5_OUTPUT_BUCKETS) * static_cast<size_t>(hidden) * NNUE_V4_L2_SIZE;
    const size_t L1_B = static_cast<size_t>(NNUE_V5_OUTPUT_BUCKETS) * NNUE_V4_L2_SIZE;
    const size_t L2_W = static_cast<size_t>(NNUE_V5_OUTPUT_BUCKETS) * NNUE_V4_L2_SIZE * NNUE_V4_L3_SIZE;
    const size_t L2_B = static_cast<size_t>(NNUE_V5_OUTPUT_BUCKETS) * NNUE_V4_L3_SIZE;
    const size_t L3_W = static_cast<size_t>(NNUE_V5_OUTPUT_BUCKETS) * NNUE_V4_L3_SIZE;
    const size_t L3_B = static_cast<size_t>(NNUE_V5_OUTPUT_BUCKETS);

    std::vector<uint8_t> payload;
    payload.reserve((FT_W + static_cast<size_t>(hidden)) * 2 + (L1_W + L2_W + L3_W) + (L1_B + L2_B + L3_B) * 4);
    uint32_t rng = 0x31415926U;
    auto next_i16 = [&](int range) -> int16_t {
        rng = rng * 1664525U + 1013904223U;
        return static_cast<int16_t>((static_cast<int>((rng >> 16) % static_cast<uint32_t>(2 * range + 1))) - range);
    };
    auto next_i8 = [&](int range) -> uint8_t {
        rng = rng * 1664525U + 1013904223U;
        int v = static_cast<int>((rng >> 16) % static_cast<uint32_t>(2 * range + 1)) - range;
        return static_cast<uint8_t>(static_cast<int8_t>(v));
    };

    for (size_t i = 0; i < FT_W; ++i) write_i16_le(payload, next_i16(30));
    for (int i = 0; i < hidden; ++i) write_i16_le(payload, static_cast<int16_t>(next_i16(20) + ft_bias_shift));
    for (size_t i = 0; i < L1_W; ++i) payload.push_back(next_i8(55));
    for (size_t i = 0; i < L1_B; ++i) write_u32_le(payload, static_cast<uint32_t>(static_cast<int32_t>(next_i16(1500))));
    for (size_t i = 0; i < L2_W; ++i) payload.push_back(next_i8(55));
    for (size_t i = 0; i < L2_B; ++i) write_u32_le(payload, static_cast<uint32_t>(static_cast<int32_t>(next_i16(1200))));
    for (size_t i = 0; i < L3_W; ++i) payload.push_back(next_i8(55));
    for (size_t i = 0; i < L3_B; ++i) write_u32_le(payload, static_cast<uint32_t>(static_cast<int32_t>(next_i16(800))));

    uint32_t crc = compute_crc32(payload.data(), payload.size());
    std::vector<uint8_t> out;
    out.reserve(sizeof(NNUEHeaderV4) + payload.size());
    const char magic[8] = {'N', 'N', 'U', 'E', 'V', '5', '\0', '\0'};
    out.insert(out.end(), magic, magic + 8);
    write_u32_le(out, NNUE_V5_VERSION);
    write_u32_le(out, NNUE_INPUT_SIZE);
    write_u32_le(out, NNUE_V5_KING_BUCKETS);
    write_u32_le(out, static_cast<uint32_t>(hidden));
    write_u32_le(out, NNUE_V4_L2_SIZE);
    write_u32_le(out, NNUE_V4_L3_SIZE);
    write_u32_le(out, NNUE_V5_OUTPUT_BUCKETS);
    write_u32_le(out, NNUE_QA);
    write_u32_le(out, NNUE_V4_Q1);
    write_u32_le(out, NNUE_V4_Q2);
    write_u32_le(out, NNUE_V4_Q3);
    write_u32_le(out, NNUE_SCALE);
    write_u32_le(out, crc);
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

}  // namespace

int main() {
    bb::init();
    Position::init_zobrist();

    // 1. Validate NNUE loader integrity checks
    auto valid_bytes = make_synthetic_nnue_bytes();
    NNUENetwork net;
    std::string err;
    if (!net.load_from_bytes(valid_bytes.data(), valid_bytes.size(), &err)) {
        std::cerr << "FAIL: valid NNUE rejected: " << err << "\n";
        return 1;
    }

    // Truncated file must be rejected
    if (net.load_from_bytes(valid_bytes.data(), valid_bytes.size() - 10, &err)) {
        std::cerr << "FAIL: truncated NNUE accepted\n";
        return 1;
    }
    // Bad magic must be rejected
    {
        auto bad = valid_bytes;
        bad[0] = 'X';
        if (net.load_from_bytes(bad.data(), bad.size(), &err)) {
            std::cerr << "FAIL: bad magic NNUE accepted\n";
            return 1;
        }
    }
    // Corrupted payload (CRC mismatch) must be rejected
    {
        auto bad = valid_bytes;
        bad.back() ^= 0x01U;
        if (net.load_from_bytes(bad.data(), bad.size(), &err)) {
            std::cerr << "FAIL: CRC-corrupted NNUE accepted\n";
            return 1;
        }
    }
    // Wrong hidden dimension must be rejected
    {
        auto bad = valid_bytes;
        bad[16] = 0;
        bad[17] = 1;  // 256 instead of 512
        if (net.load_from_bytes(bad.data(), bad.size(), &err)) {
            std::cerr << "FAIL: wrong-dim NNUE accepted\n";
            return 1;
        }
    }
    // Previous valid network must remain intact after failed loads
    if (!net.is_loaded()) {
        std::cerr << "FAIL: failed load corrupted existing loaded network\n";
        return 1;
    }
    std::cout << "PASS: NNUE format, dimension, size, and CRC32 validation\n";

    // 2. Incremental accumulator vs. from-scratch refresh exact equality across moves
    {
        Position pos;
        pos.set_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
        NNUEStack stack;
        stack.reset(net, pos);
        uint32_t rng = 0xCAFEBABEU;
        DirtyList dirty;
        for (int step = 0; step < 300; ++step) {
            int inc_eval = stack.evaluate(net, pos);
            int ref_eval = net.evaluate_position(pos);
            if (inc_eval != ref_eval) {
                std::cerr << "FAIL: incremental vs refresh mismatch at step " << step
                          << " inc=" << inc_eval << " ref=" << ref_eval << "\n";
                return 1;
            }
            Move legal[MAX_MOVES];
            int n = generate_legal(pos, legal, false);
            if (n == 0 || pos.is_draw(0)) {
                pos.set_fen("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1");
                stack.reset(net, pos);
                continue;
            }
            rng = rng * 1664525U + 1013904223U;
            Move m = legal[rng % static_cast<uint32_t>(n)];
            pos.make_move(m, &dirty);
            stack.push_apply(net, pos, dirty);
            if (pos.pawn_hash() != pos.compute_pawn_hash_from_scratch() ||
                pos.non_pawn_hash(WHITE) != pos.compute_non_pawn_hash_from_scratch(WHITE) ||
                pos.non_pawn_hash(BLACK) != pos.compute_non_pawn_hash_from_scratch(BLACK) ||
                pos.minor_hash() != pos.compute_minor_hash_from_scratch()) {
                std::cerr << "FAIL: incremental hash (pawn/non_pawn/minor) mismatch at step " << step << "\n";
                return 1;
            }
            if ((step % 5) == 4) {
                stack.pop();
                pos.unmake_move();
            }
        }
        std::cout << "PASS: incremental NNUE accumulator & pawn_hash parity (300 steps)\n";
    }

    // 2b. NNUEV2 (King Buckets + Horizontal Mirroring + 8 Output Buckets + 1024 hidden) validation & 300-step parity
    {
        auto v2_bytes = make_synthetic_nnue_v2_bytes();
        NNUENetwork net_v2;
        if (!net_v2.load_from_bytes(v2_bytes.data(), v2_bytes.size(), &err)) {
            std::cerr << "FAIL: valid NNUEV2 rejected: " << err << "\n";
            return 1;
        }
        if (net_v2.version() != NNUE_V2_VERSION || net_v2.hidden_size() != NNUE_V2_HIDDEN_SIZE ||
            net_v2.king_buckets() != NNUE_V2_KING_BUCKETS || net_v2.output_buckets() != NNUE_V2_OUTPUT_BUCKETS) {
            std::cerr << "FAIL: NNUEV2 metadata mismatch\n";
            return 1;
        }
        // Corrupted CRC must fail
        {
            auto bad = v2_bytes;
            bad.back() ^= 0x80U;
            if (net_v2.load_from_bytes(bad.data(), bad.size(), &err)) {
                std::cerr << "FAIL: corrupted NNUEV2 accepted\n";
                return 1;
            }
        }
        Position pos;
        pos.set_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
        NNUEStack stack;
        stack.reset(net_v2, pos);
        uint32_t rng = 0xDEADBEEFU;
        DirtyList dirty;
        for (int step = 0; step < 300; ++step) {
            int inc_eval = stack.evaluate(net_v2, pos);
            int ref_eval = net_v2.evaluate_position(pos);
            if (inc_eval != ref_eval) {
                std::cerr << "FAIL: NNUEV2 incremental vs refresh mismatch at step " << step
                          << " inc=" << inc_eval << " ref=" << ref_eval << "\n";
                return 1;
            }
            Move legal[MAX_MOVES];
            int n = generate_legal(pos, legal, false);
            if (n == 0 || pos.is_draw(0)) {
                pos.set_fen("4k3/8/8/8/8/8/4P3/R3K2R w KQ - 0 1");
                stack.reset(net_v2, pos);
                continue;
            }
            rng = rng * 1664525U + 1013904223U;
            Move m = legal[rng % static_cast<uint32_t>(n)];
            pos.make_move(m, &dirty);
            stack.push_apply(net_v2, pos, dirty);
            if ((step % 7) == 6) {
                stack.pop();
                pos.unmake_move();
            }
        }
        std::cout << "PASS: NNUEV2 format, CRC32, and 300-step king-bucket incremental parity\n";
    }

    // 2c. NNUEV3 (16 King Buckets + Pairwise CReLU + Finny Tables) validation & 500-step parity (both fast_i16 and i32 paths)
    for (int max_w : {25, 220}) {
        auto v3_bytes = make_synthetic_nnue_v3_bytes(max_w);
        NNUENetwork net_v3;
        if (!net_v3.load_from_bytes(v3_bytes.data(), v3_bytes.size(), &err)) {
            std::cerr << "FAIL: valid NNUEV3 rejected: " << err << "\n";
            return 1;
        }
        if (net_v3.version() != NNUE_V3_VERSION || net_v3.hidden_size() != NNUE_V3_HIDDEN_SIZE ||
            net_v3.king_buckets() != NNUE_V3_KING_BUCKETS || net_v3.output_buckets() != NNUE_V3_OUTPUT_BUCKETS) {
            std::cerr << "FAIL: NNUEV3 metadata mismatch\n";
            return 1;
        }
        {
            auto bad = v3_bytes;
            bad.back() ^= 0x40U;
            if (net_v3.load_from_bytes(bad.data(), bad.size(), &err)) {
                std::cerr << "FAIL: corrupted NNUEV3 accepted\n";
                return 1;
            }
        }
        Position pos;
        pos.set_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
        NNUEStack stack;
        stack.reset(net_v3, pos);
        uint32_t rng = 0xFACEB00CU ^ static_cast<uint32_t>(max_w);
        DirtyList dirty;
        for (int step = 0; step < 500; ++step) {
            int inc_eval = stack.evaluate(net_v3, pos);
            int ref_eval = net_v3.evaluate_position(pos);
            if (inc_eval != ref_eval) {
                std::cerr << "FAIL: NNUEV3 Finny/incremental vs refresh mismatch at step " << step
                          << " max_w=" << max_w << " inc=" << inc_eval << " ref=" << ref_eval << "\n";
                return 1;
            }
            Move legal[MAX_MOVES];
            int n = generate_legal(pos, legal, false);
            if (n == 0 || pos.is_draw(0)) {
                pos.set_fen("4k3/8/8/8/8/8/4P3/R3K2R w KQ - 0 1");
                stack.reset(net_v3, pos);
                continue;
            }
            rng = rng * 1664525U + 1013904223U;
            Move m = legal[rng % static_cast<uint32_t>(n)];
            pos.make_move(m, &dirty);
            stack.push_apply(net_v3, pos, dirty);
            if ((step % 6) == 5) {
                stack.pop();
                pos.unmake_move();
            }
        }
    }
    std::cout << "PASS: NNUEV3 format, CRC32, Pairwise CReLU (i16+i32), and 500-step Finny table parity\n";

    // 2d. NNUEV4 (Deep L1->L2->L3 + Skip + ARM64 SDOT sparse SIMD) validation, 0-cp SDOT-vs-scalar parity, & 35%-density stress
    {
        auto v4_bytes = make_synthetic_nnue_v4_bytes(-65, 127);  // ~30-45% 4-byte chunk non-zero density + full int8 range
        NNUENetwork net_v4;
        if (!net_v4.load_from_bytes(v4_bytes.data(), v4_bytes.size(), &err)) {
            std::cerr << "FAIL: valid NNUEV4 rejected: " << err << "\n";
            return 1;
        }
        if (net_v4.version() != NNUE_V4_VERSION || net_v4.hidden_size() != NNUE_V4_HIDDEN_SIZE ||
            net_v4.l2_size() != NNUE_V4_L2_SIZE || net_v4.l3_size() != NNUE_V4_L3_SIZE ||
            net_v4.king_buckets() != NNUE_V4_KING_BUCKETS || net_v4.output_buckets() != NNUE_V4_OUTPUT_BUCKETS) {
            std::cerr << "FAIL: NNUEV4 metadata mismatch\n";
            return 1;
        }
        // Corrupted CRC, truncated buffer, and bad L2 dimension must fail without corrupting loaded net
        {
            auto bad = v4_bytes;
            bad.back() ^= 0x20U;
            if (net_v4.load_from_bytes(bad.data(), bad.size(), &err)) {
                std::cerr << "FAIL: corrupted NNUEV4 CRC accepted\n";
                return 1;
            }
            if (net_v4.load_from_bytes(v4_bytes.data(), v4_bytes.size() - 4, &err)) {
                std::cerr << "FAIL: truncated NNUEV4 accepted\n";
                return 1;
            }
            auto bad_dim = v4_bytes;
            bad_dim[24] = 12;  // non-multiple of 16
            if (net_v4.load_from_bytes(bad_dim.data(), bad_dim.size(), &err)) {
                std::cerr << "FAIL: invalid NNUEV4 L2 dim accepted\n";
                return 1;
            }
            if (!net_v4.is_loaded() || net_v4.version() != NNUE_V4_VERSION) {
                std::cerr << "FAIL: failed NNUEV4 reload corrupted active network\n";
                return 1;
            }
        }

        Position pos;
        pos.set_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
        int nnz_c = 0, tot_c = 0;
        net_v4.measure_v4_nnz_stats(pos, nnz_c, tot_c);
        if (tot_c != NNUE_V4_HIDDEN_SIZE / 4 || nnz_c <= 0 || nnz_c >= tot_c) {
            std::cerr << "FAIL: unexpected NNUEV4 sparsity stats: " << nnz_c << "/" << tot_c << "\n";
            return 1;
        }

        NNUEStack stack;
        stack.reset(net_v4, pos);
        uint32_t rng = 0x11223344U;
        DirtyList dirty;
        for (int step = 0; step < 500; ++step) {
            int inc_eval = stack.evaluate(net_v4, pos);
            NNUEAccumulator ref_acc;
            net_v4.refresh_accumulator(pos, ref_acc);
            int simd_eval = net_v4.evaluate_accumulator(ref_acc, pos.side_to_move());
            int scalar_eval = net_v4.evaluate_v4_scalar_reference(ref_acc, pos.side_to_move());
            if (inc_eval != simd_eval || simd_eval != scalar_eval) {
                std::cerr << "FAIL: NNUEV4 mismatch at step " << step
                          << " inc=" << inc_eval << " simd=" << simd_eval << " scalar=" << scalar_eval << "\n";
                return 1;
            }
            Move legal[MAX_MOVES];
            int n = generate_legal(pos, legal, false);
            if (n == 0 || pos.is_draw(0)) {
                pos.set_fen("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1");
                stack.reset(net_v4, pos);
                continue;
            }
            rng = rng * 1664525U + 1013904223U;
            Move m = legal[rng % static_cast<uint32_t>(n)];
            pos.make_move(m, &dirty);
            stack.push_apply(net_v4, pos, dirty);
            if ((step % 9) == 8) {
                stack.pop();
                pos.unmake_move();
            }
        }
        std::cout << "PASS: NNUEV4 format, CRC32, SDOT-vs-scalar 0-cp parity, and 500-step Finny parity (nnz="
                  << nnz_c << "/" << tot_c << ")\n";
    }

    // 2c. Static Exchange Evaluation (SEE) unit checks
    {
        Position p;
        // Queen takes pawn defended by pawn -> losing capture (SEE < 0)
        p.set_fen("4k3/8/5p2/4p3/8/8/4Q3/4K3 w - - 0 1");
        Move qxp = parse_uci_move(p, "e2e5");
        if (Searcher::see_ge(p, qxp, 0)) {
            std::cerr << "FAIL: QxP defended by pawn should have SEE < 0\n";
            return 1;
        }
        // Rook battery x-ray: Re1+Re2 vs Re5+Re8 -> Rxe5 wins rook (SEE >= 0)
        p.set_fen("4r1k1/8/8/4r3/8/8/4R3/4R1K1 w - - 0 1");
        Move rxr = parse_uci_move(p, "e2e5");
        if (!Searcher::see_ge(p, rxr, 0)) {
            std::cerr << "FAIL: Rook battery Rxe5 should have SEE >= 0\n";
            return 1;
        }
        // Single rook takes defended pawn -> losing (SEE < 0)
        p.set_fen("4k3/8/5p2/4p3/8/8/4R3/4K3 w - - 0 1");
        Move rxp = parse_uci_move(p, "e2e5");
        if (Searcher::see_ge(p, rxp, 0)) {
            std::cerr << "FAIL: RxP defended by pawn should have SEE < 0\n";
            return 1;
        }
        std::cout << "PASS: Static Exchange Evaluation (SEE) and X-ray checks\n";
    }

    // 3. Tactical mate-in-1 and qsearch-in-check mate-in-2 verification
    {
        Position pos;
        // White to move: Qxf7#
        pos.set_fen("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4");
        Searcher searcher;
        NNUENetwork empty_net;
        SearchLimits lim;
        lim.max_depth = 4;
        auto res = searcher.search(pos, empty_net, lim, false);
        if (move_to_uci(res.best_move) != "h5f7") {
            std::cerr << "FAIL: missed mate in 1, played " << move_to_uci(res.best_move) << "\n";
            return 1;
        }
        // Forced capture-check mate in 2 via qsearch: 1. Rxe8+ Rxe8 2. Rxe8#
        pos.set_fen("3rr1k1/5ppp/8/8/8/Q7/qq2RPPP/4R1K1 w - - 0 1");
        lim.max_depth = 1;
        res = searcher.search(pos, empty_net, lim, false);
        if (move_to_uci(res.best_move) != "e2e8") {
            std::cerr << "FAIL: missed qsearch-in-check mate in 2, played "
                      << move_to_uci(res.best_move) << "\n";
            return 1;
        }
        std::cout << "PASS: tactical mate-in-1 and qsearch-in-check mate-in-2\n";
    }

    // 4. Hardened UCI fuzzing: malformed castling/EP/piece-count FENs, async stop, wtime 0, 400-ply history
    {
        // Malformed castling (no rook), malformed EP (no enemy pawn), and >16 piece overflow must be rejected
        const char* bad_fens[] = {
            "4k3/8/8/8/8/8/8/4K3 w K - 0 1",
            "4k3/8/8/4P3/8/8/8/4K3 w - d6 0 1",
            "krQQQQQQ/pp5Q/Q6Q/Q6Q/Q6Q/Q6Q/Q6Q/KQQQQQQQ w - - 0 1",
        };
        for (const char* bf : bad_fens) {
            Position p;
            if (p.set_fen(bf)) {
                std::cerr << "FAIL: dangerous malformed FEN accepted: " << bf << "\n";
                return 1;
            }
        }

        UCIEngine uci;
        std::ostringstream out;
        uci.process_command("uci", out);
        if (out.str().find("uciok") == std::string::npos ||
            out.str().find("option name Hash type spin default 64 min 1 max 4096") == std::string::npos) {
            std::cerr << "FAIL: uciok or Hash max 4096 missing\n";
            return 1;
        }
        uci.process_command("setoption name Hash value notanumber", out);
        uci.process_command("setoption name Hash value 0", out);
        uci.process_command("setoption name Hash value -50", out);
        uci.process_command("setoption name Hash value 64", out);
        uci.process_command("setoption name EvalFile value /nonexistent/path.nnue", out);
        uci.process_command("position fen totally invalid garbage string", out);
        uci.process_command("position startpos moves e2e4 e7e5 invalidmove g1f3", out);

        // Build a 400-ply legal shuffling move sequence
        std::string long_cmd = "position startpos moves";
        for (int i = 0; i < 100; ++i) {
            long_cmd += " g1f3 g8f6 f3g1 f6g8";
        }
        uci.process_command(long_cmd, out);
        if (uci.position().history_size() != 400) {
            std::cerr << "FAIL: 400-ply history not preserved (got "
                      << uci.position().history_size() << ")\n";
            return 1;
        }

        // Non-blocking `go infinite` + `stop`
        out.str("");
        uci.process_command("position startpos", out);
        uci.process_command("go infinite", out);
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        uci.process_command("stop", out);
        uci.wait_for_search();
        if (out.str().find("bestmove ") == std::string::npos) {
            std::cerr << "FAIL: go infinite + stop did not return bestmove\n";
            return 1;
        }

        // Emergency zero-clock `go wtime 0` must terminate quickly (not untimed depth 8)
        out.str("");
        auto t0 = std::chrono::steady_clock::now();
        uci.process_command("position fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", out);
        uci.process_command("go wtime 0 btime 5000", out);
        uci.wait_for_search();
        auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - t0)
                      .count();
        if (out.str().find("bestmove ") == std::string::npos || dt > 500) {
            std::cerr << "FAIL: wtime 0 took too long or missed bestmove (dt=" << dt << "ms)\n";
            return 1;
        }

        // Tight Blitz clock (<5s remaining)
        out.str("");
        uci.process_command("position startpos moves e2e4 c7c5 g1f3 d7d6", out);
        uci.process_command("go wtime 2500 btime 2500 winc 0 binc 0", out);
        uci.wait_for_search();
        std::string resp = out.str();
        if (resp.find("bestmove ") == std::string::npos || resp.find("bestmove 0000") != std::string::npos) {
            std::cerr << "FAIL: invalid bestmove under tight Blitz clock: " << resp << "\n";
            return 1;
        }
        std::cout << "PASS: hardened UCI fuzzing, async stop, wtime 0, 400-ply history, and tight Blitz clock\n";
    }

    // 8. Multi-threaded Lazy SMP (Threads=4) & lockless TT stress test (TSan-verified)
    {
        auto smp_v3_bytes = make_synthetic_nnue_v3_bytes();
        UCIEngine uci;
        std::string smp_err;
        if (!uci.network().load_from_bytes(smp_v3_bytes.data(), smp_v3_bytes.size(), &smp_err)) {
            std::cerr << "FAIL: could not load synthetic NNUEV3 for SMP test: " << smp_err << "\n";
            return 1;
        }
        std::ostringstream out;
        uci.process_command("uci", out);
        if (out.str().find("option name Threads type spin default 1 min 1 max 64") == std::string::npos) {
            std::cerr << "FAIL: Threads UCI option missing\n";
            return 1;
        }
        uci.process_command("setoption name Hash value 8", out);
        uci.process_command("setoption name Threads value 4", out);
        if (uci.searcher().threads() != 4) {
            std::cerr << "FAIL: Threads option did not apply\n";
            return 1;
        }

        // Fixed depth multi-threaded search on complex Kiwipete position
        out.str("");
        uci.process_command("position fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", out);
        uci.process_command("go depth 6", out);
        uci.wait_for_search();
        if (out.str().find("bestmove ") == std::string::npos || out.str().find("bestmove 0000") != std::string::npos) {
            std::cerr << "FAIL: Threads=4 depth search failed: " << out.str() << "\n";
            return 1;
        }

        // Concurrent go infinite + async stop + ucinewgame + second search
        for (int round = 0; round < 3; ++round) {
            out.str("");
            uci.process_command("ucinewgame", out);
            uci.process_command("position startpos moves e2e4 e7e5 g1f3 b8c6 f1b5", out);
            uci.process_command("go infinite", out);
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
            uci.process_command("stop", out);
            uci.wait_for_search();
            if (out.str().find("bestmove ") == std::string::npos ||
                out.str().find("bestmove 0000") != std::string::npos) {
                std::cerr << "FAIL: Threads=4 async stop round " << round << " failed\n";
                return 1;
            }
        }
        std::cout << "PASS: Lazy SMP (Threads=4) & lockless atomic TT stress test\n";
    }

    // 9. Deep-ply secondary-thread stack safety (512 KB macOS std::thread stack regression test)
    {
        UCIEngine uci;
        std::ostringstream out;
        uci.process_command("setoption name Hash value 8", out);
        // Locked endgame position that rapidly reaches ply >= 100 on std::thread
        uci.process_command("position fen 8/p1p1p1p1/P1P1P1P1/1p1p1p1p/1P1P1P1P/8/6K1/6k1 w - - 0 1", out);
        uci.process_command("go depth 110 nodes 30000", out);
        uci.wait_for_search();
        if (out.str().find("bestmove ") == std::string::npos ||
            out.str().find("bestmove 0000") != std::string::npos) {
            std::cerr << "FAIL: deep-ply std::thread search failed: " << out.str() << "\n";
            return 1;
        }
        std::cout << "PASS: deep-ply std::thread stack safety (ply 110 locked endgame)\n";
    }

    // 10. Native in-search Syzygy probing (UCI option checks + real-table 6p->5p, 50-move cursed-win, 3-fold & TSan)
    {
        UCIEngine uci;
        std::ostringstream out;
        uci.process_command("uci", out);
        if (out.str().find("option name SyzygyPath ") == std::string::npos ||
            out.str().find("option name SyzygyProbeDepth ") == std::string::npos ||
            out.str().find("option name SyzygyProbeLimit ") == std::string::npos) {
            std::cerr << "FAIL: Syzygy UCI options missing\n";
            return 1;
        }
        out.str("");
        uci.process_command("setoption name SyzygyPath value /nonexistent/syzygy/path", out);
        uci.process_command("setoption name SyzygyPath value <empty>", out);

        const char* tb_env = std::getenv("TEST_SYZYGY_PATH");
        if (tb_env && tb_env[0] != '\0') {
            out.str("");
            uci.process_command(std::string("setoption name SyzygyPath value ") + tb_env, out);
            if (out.str().find("Loaded SyzygyPath (") == std::string::npos) {
                std::cerr << "FAIL: SyzygyPath failed to load real tables from " << tb_env << ": " << out.str() << "\n";
                return 1;
            }

            // (a) 6-piece position with forced capture into winning 5-piece TB -> must record tbhits > 0
            out.str("");
            uci.process_command("ucinewgame", out);
            uci.process_command("setoption name Threads value 4", out);
            uci.process_command("position fen 8/8/8/3k4/3p4/3P4/3Q4/3K1r2 w - - 0 1", out);
            uci.process_command("go depth 6", out);
            uci.wait_for_search();
            if (out.str().find("tbhits ") == std::string::npos || out.str().find("bestmove ") == std::string::npos) {
                std::cerr << "FAIL: 6p->5p in-search Syzygy probe did not report tbhits: " << out.str() << "\n";
                return 1;
            }

            // (b) 50-move rule cursed-win / high halfmove_clock safety: KQ vs KR at halfmove_clock=98
            out.str("");
            uci.process_command("ucinewgame", out);
            uci.process_command("setoption name Threads value 1", out);
            uci.process_command("position fen 7k/5r2/8/8/8/8/4Q3/6K1 w - - 98 80", out);
            uci.process_command("go depth 6", out);
            uci.wait_for_search();
            if (out.str().find("bestmove ") == std::string::npos ||
                out.str().find("bestmove 0000") != std::string::npos) {
                std::cerr << "FAIL: high-halfmove Syzygy root probe failed: " << out.str() << "\n";
                return 1;
            }

            // (c) 3-fold repetition avoidance on winning root position (KRvK repeated once)
            out.str("");
            uci.process_command("ucinewgame", out);
            uci.process_command("position fen 4k3/8/8/8/8/8/4R3/4K3 w - - 0 1 moves e1d1 e8d8 d1e1 d8e8", out);
            uci.process_command("go depth 4", out);
            uci.wait_for_search();
            if (out.str().find("bestmove ") == std::string::npos ||
                out.str().find("bestmove e1d1") != std::string::npos) {
                std::cerr << "FAIL: Syzygy root probe walked into repetition or failed: " << out.str() << "\n";
                return 1;
            }

            uci.process_command("setoption name SyzygyPath value <empty>", out);
            std::cout << "PASS: native Fathom Syzygy (real tables: 6p->5p tbhits, 50-move, 3-fold, Threads=4)\n";
        } else {
            std::cout << "PASS: native Fathom Syzygy UCI option & graceful empty-path checks\n";
        }
    }

    // 11. 4-Way Cache-Line TT cluster (collision coexistence, raw_eval, tt_pv) & Position::major_hash parity
    {
        TranspositionTable tt(1);
        // 4 distinct hashes sharing the exact same cluster index (low 14 bits identical)
        const uint64_t h0 = 0x1000000000000042ULL;
        const uint64_t h1 = 0x2000000000000042ULL;
        const uint64_t h2 = 0x3000000000000042ULL;
        const uint64_t h3 = 0x4000000000000042ULL;
        tt.store(h0, make_move(make_square(4, 1), make_square(4, 3), FLAG_DOUBLE_PUSH), 45, 8, BOUND_EXACT, 32, true);
        tt.store(h1, make_move(make_square(3, 1), make_square(3, 3), FLAG_DOUBLE_PUSH), -12, 6, BOUND_LOWER, -25, false);
        tt.store(h2, make_move(make_square(6, 0), make_square(5, 2), FLAG_QUIET), 18, 5, BOUND_UPPER, 14, true);
        tt.store(h3, make_move(make_square(2, 1), make_square(2, 3), FLAG_DOUBLE_PUSH), 5, 4, BOUND_EXACT, 0, false);

        TTEntry e0, e1, e2, e3;
        if (!tt.probe(h0, e0) || !tt.probe(h1, e1) || !tt.probe(h2, e2) || !tt.probe(h3, e3)) {
            std::cerr << "FAIL: 4-way TT cluster did not retain all 4 same-bucket keys\n";
            return 1;
        }
        if (e0.raw_eval != 32 || !e0.tt_pv || e1.raw_eval != -25 || e1.tt_pv ||
            e2.raw_eval != 14 || !e2.tt_pv || e3.raw_eval != 0 || e3.tt_pv) {
            std::cerr << "FAIL: 4-way TT raw_eval / tt_pv roundtrip mismatch\n";
            return 1;
        }

        Position pos;
        uint64_t rng_state = 20261213ULL;
        for (int step = 0; step < 300; ++step) {
            if (pos.major_hash() != pos.compute_major_hash_from_scratch()) {
                std::cerr << "FAIL: major_hash drift at step " << step << "\n";
                return 1;
            }
            Move moves[MAX_MOVES];
            int n = generate_legal(pos, moves, false);
            if (n == 0) {
                pos.set_fen(Position::STARTPOS_FEN);
                continue;
            }
            rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
            pos.make_move(moves[(rng_state >> 33) % static_cast<uint64_t>(n)]);
        }
        std::cout << "PASS: 4-way TT cluster (raw_eval + tt_pv) & 300-step major_hash parity\n";
    }

    // 12. UCI Ponder support (`Ponder` option, `bestmove ... ponder ...`, `go ponder` -> `ponderhit` / `stop`, Threads=4)
    {
        UCIEngine uci;
        std::ostringstream out;
        uci.process_command("uci", out);
        if (out.str().find("option name Ponder type check default false") == std::string::npos) {
            std::cerr << "FAIL: Ponder UCI option missing\n";
            return 1;
        }
        uci.process_command("setoption name Hash value 8", out);
        uci.process_command("setoption name Threads value 4", out);
        uci.process_command("setoption name Ponder value true", out);

        // (a) Normal search emits legal `bestmove <m> ponder <p>`
        out.str("");
        uci.process_command("position startpos", out);
        uci.process_command("go depth 6", out);
        uci.wait_for_search();
        if (out.str().find("bestmove ") == std::string::npos ||
            out.str().find(" ponder ") == std::string::npos) {
            std::cerr << "FAIL: depth-6 search did not emit ponder move: " << out.str() << "\n";
            return 1;
        }

        // (b) `go ponder` -> `ponderhit` transitions seamlessly to timed search
        out.str("");
        uci.process_command("position startpos moves e2e4 e7e5", out);
        uci.process_command("go ponder wtime 3000 btime 3000 winc 50 binc 50", out);
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        uci.process_command("ponderhit", out);
        uci.wait_for_search();
        if (out.str().find("bestmove ") == std::string::npos ||
            out.str().find("bestmove 0000") != std::string::npos) {
            std::cerr << "FAIL: go ponder -> ponderhit failed: " << out.str() << "\n";
            return 1;
        }

        // (c) `go ponder` -> `stop` terminates cleanly and quickly (ponder miss)
        out.str("");
        uci.process_command("position startpos moves d2d4 d7d5", out);
        uci.process_command("go ponder wtime 60000 btime 60000", out);
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        auto t0 = std::chrono::steady_clock::now();
        uci.process_command("stop", out);
        uci.wait_for_search();
        auto stop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now() - t0)
                           .count();
        if (out.str().find("bestmove ") == std::string::npos || stop_ms > 500) {
            std::cerr << "FAIL: go ponder -> stop took " << stop_ms << "ms: " << out.str() << "\n";
            return 1;
        }
        std::cout << "PASS: UCI Ponder (`bestmove ... ponder ...`, `ponderhit`, `stop` in " << stop_ms
                  << " ms, Threads=4)\n";
    }

    // 13. NNUEV5 (32 king buckets, hidden=1536) + Dual Small (128-wide) / Big lazy Finny parity & UCI options
    {
#if defined(__SANITIZE_THREAD__)
        constexpr int kTestV5Hidden = 512;
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
        constexpr int kTestV5Hidden = 512;
#else
        constexpr int kTestV5Hidden = 1536;
#endif
#else
        constexpr int kTestV5Hidden = 1536;
#endif
        auto v5_bytes = make_synthetic_nnue_v5_bytes(kTestV5Hidden, -40);
        auto small_bytes = make_synthetic_nnue_v3_small_bytes(128);
        NNUENetwork dual_net;
        std::string verr;
        if (!dual_net.load_from_bytes(v5_bytes.data(), v5_bytes.size(), &verr)) {
            std::cerr << "FAIL: valid NNUEV5 (32 KB, H=" << kTestV5Hidden << ") rejected: " << verr << "\n";
            return 1;
        }
        if (dual_net.version() != NNUE_V5_VERSION || dual_net.king_buckets() != 32 ||
            dual_net.hidden_size() != kTestV5Hidden) {
            std::cerr << "FAIL: NNUEV5 metadata mismatch\n";
            return 1;
        }
        // Check 0-cp SDOT-vs-scalar parity across 32-king-bucket positions
        Position p_v5;
        p_v5.set_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
        NNUEAccumulator acc_v5;
        dual_net.refresh_accumulator(p_v5, acc_v5);
        int simd_v5 = dual_net.evaluate_accumulator(acc_v5, p_v5.side_to_move());
        int ref_v5 = dual_net.evaluate_v4_scalar_reference(acc_v5, p_v5.side_to_move());
        if (simd_v5 != ref_v5) {
            std::cerr << "FAIL: NNUEV5 SDOT-vs-scalar mismatch: " << simd_v5 << " != " << ref_v5 << "\n";
            return 1;
        }

        // Attach 128-wide Small Net and verify 250-step Dual lazy accumulator parity (both Small & Big routes!)
        if (!dual_net.load_small_from_bytes(small_bytes.data(), small_bytes.size(), &verr)) {
            std::cerr << "FAIL: valid Small NNUEV3 (H=128) rejected: " << verr << "\n";
            return 1;
        }
        dual_net.set_dual_threshold(200);  // Low material threshold so both Small and Big paths fire frequently!
        NNUEStack dual_stack;
        Position pos;
        pos.set_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
        dual_stack.reset(dual_net, pos);

        int small_hits = 0;
        int big_hits = 0;
        uint64_t rng = 0x9E3779B97F4A7C15ULL;
        std::vector<Move> played;
        for (int step = 0; step < 250; ++step) {
            int inc = dual_stack.evaluate(dual_net, pos);
            int fresh = dual_net.evaluate_position(pos);
            if (inc != fresh) {
                std::cerr << "FAIL: Dual NNUEV5 lazy stack parity drift at step " << step
                          << ": inc=" << inc << " fresh=" << fresh << "\n";
                return 1;
            }
            if (nnue_simple_material_diff(pos) >= dual_net.dual_threshold()) ++small_hits;
            else ++big_hits;

            Move moves[MAX_MOVES];
            int n = generate_legal(pos, moves, false);
            if (n == 0 || played.size() >= 14) {
                while (!played.empty()) {
                    dual_stack.pop();
                    pos.unmake_move();
                    played.pop_back();
                }
                continue;
            }
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            Move m = moves[(rng >> 33) % static_cast<uint64_t>(n)];
            DirtyList dirty;
            pos.make_move(m, &dirty);
            dual_stack.push_apply(dual_net, pos, dirty);
            played.push_back(m);
        }

        // Verify EvalFileSmall & DualNetThreshold UCI options advertised
        UCIEngine uci_dual;
        std::ostringstream uout;
        uci_dual.process_command("uci", uout);
        if (uout.str().find("option name EvalFileSmall type string") == std::string::npos ||
            uout.str().find("option name DualNetThreshold type spin") == std::string::npos) {
            std::cerr << "FAIL: Dual-Net UCI options missing\n";
            return 1;
        }
        // Verify unloading Small Net reverts cleanly to Big-only evaluation
        dual_net.unload_small();
        dual_stack.reset(dual_net, p_v5);
        if (dual_net.has_small() || dual_stack.evaluate(dual_net, p_v5) != simd_v5) {
            std::cerr << "FAIL: unload_small did not cleanly revert to Big-only eval\n";
            return 1;
        }

        int nnz_v5 = 0, tot_v5 = 0;
        dual_net.measure_v4_nnz_stats(p_v5, nnz_v5, tot_v5);
        std::cout << "PASS: NNUEV5 (32 KB, H=" << kTestV5Hidden << ", 0-cp SDOT parity) & Dual Small(128)+Big 250-step lazy parity "
                  << "(small_hits=" << small_hits << ", big_hits=" << big_hits
                  << ", nnz=" << nnz_v5 << "/" << tot_v5 << ")\n";
    }

    // 14. UCI Contempt: option advertisement, repetition avoidance vs preference, perpetual-check survival, and TSan safety
    {
        UCIEngine uci_c;
        std::ostringstream cout_buf;
        uci_c.process_command("uci", cout_buf);
        if (cout_buf.str().find("option name Contempt type spin default 0 min -100 max 100") == std::string::npos) {
            std::cerr << "FAIL: Contempt UCI option missing or wrong bounds\n";
            return 1;
        }
        uci_c.process_command("setoption name Contempt value notanumber", cout_buf);
        uci_c.process_command("setoption name Contempt value 250", cout_buf);
        uci_c.process_command("setoption name Contempt value -250", cout_buf);
        uci_c.process_command("setoption name Contempt value 0", cout_buf);

        // (a) Symmetric position with 2-fold history: immediate repetition move f8e8 vs playing on
        Position rep_pos;
        rep_pos.set_fen("4k3/ppp2ppp/8/8/8/8/PPP2PPP/4K3 w - - 0 1");
        const char* hist_moves[] = {"e1f1", "e8f8", "f1e1", "f8e8", "e1f1", "e8f8", "f1e1"};
        for (const char* u : hist_moves) {
            Move m = parse_uci_move(rep_pos, u);
            if (m == MOVE_NONE) {
                std::cerr << "FAIL: invalid setup move " << u << "\n";
                return 1;
            }
            rep_pos.make_move(m);
        }
        // Now Black to move; playing f8e8 triggers an immediate 3-fold repetition!
        NNUENetwork empty_net;
        SearchLimits lim;
        lim.max_depth = 4;

        Searcher s_pos;
        s_pos.params().contempt = 50;
        Position p1 = rep_pos;
        auto res_avoid = s_pos.search(p1, empty_net, lim, false);
        if (move_to_uci(res_avoid.best_move) == "f8e8") {
            std::cerr << "FAIL: Contempt=+50 still chose immediate repetition f8e8 (score=" << res_avoid.score << ")\n";
            return 1;
        }

        Searcher s_neg;
        s_neg.params().contempt = -50;
        Position p2 = rep_pos;
        auto res_seek = s_neg.search(p2, empty_net, lim, false);
        if (move_to_uci(res_seek.best_move) != "f8e8" || res_seek.score != 50) {
            std::cerr << "FAIL: Contempt=-50 did not choose repetition f8e8 with +50 score (got "
                      << move_to_uci(res_seek.best_move) << " score=" << res_seek.score << ")\n";
            return 1;
        }

        // (b) Down two full rooks (Black threatens mate), Contempt=+25 MUST still take forced perpetual check!
        Position perp_pos;
        perp_pos.set_fen("5r1k/5p2/5p2/8/6Q1/8/qr6/7K w - - 0 1");
        Searcher s_perp;
        s_perp.params().contempt = 25;
        SearchLimits perp_lim;
        perp_lim.max_depth = 6;
        auto res_perp = s_perp.search(perp_pos, empty_net, perp_lim, false);
        if (move_to_uci(res_perp.best_move) != "g4h5" || res_perp.score != -25) {
            std::cerr << "FAIL: Contempt=+25 missed forced perpetual check g4h5/-25 (got "
                      << move_to_uci(res_perp.best_move) << " score=" << res_perp.score << ")\n";
            return 1;
        }

        // (c) Multi-threaded search (Threads=4) with non-zero Contempt under TSan
        uci_c.process_command("setoption name Threads value 4", cout_buf);
        uci_c.process_command("setoption name Contempt value 25", cout_buf);
        uci_c.process_command("position startpos moves e2e4 e7e5 g1f3 b8c6", cout_buf);
        cout_buf.str("");
        uci_c.process_command("go depth 5", cout_buf);
        uci_c.wait_for_search();
        if (cout_buf.str().find("bestmove ") == std::string::npos) {
            std::cerr << "FAIL: multi-threaded search with Contempt=25 produced no bestmove\n";
            return 1;
        }
        std::cout << "PASS: UCI Contempt (+50 avoids rep -> " << move_to_uci(res_avoid.best_move)
                  << ", -50 seeks rep -> f8e8/+50, +25 keeps perpetual -> g4h5/" << res_perp.score
                  << ", Threads=4 TSan-clean)\n";
    }

    return 0;
}

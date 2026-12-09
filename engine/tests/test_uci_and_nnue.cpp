#include "../src/eval.hpp"
#include "../src/movegen.hpp"
#include "../src/nnue.hpp"
#include "../src/position.hpp"
#include "../src/search.hpp"
#include "../src/uci.hpp"

#include <chrono>
#include <cstdint>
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
        if (out.str().find("uciok") == std::string::npos) {
            std::cerr << "FAIL: uciok missing\n";
            return 1;
        }
        uci.process_command("setoption name Hash value 99999999", out);
        uci.process_command("setoption name Hash value -50", out);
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

    return 0;
}

#include "../src/movegen.hpp"
#include "../src/position.hpp"

#include <cassert>
#include <iostream>
#include <string>
#include <vector>

using namespace nnue_chess;

struct PerftCase {
    const char* name;
    const char* fen;
    int depth;
    uint64_t expected;
};

int main() {
    bb::init();
    Position::init_zobrist();

    const std::vector<PerftCase> cases = {
        {"Startpos d1", Position::STARTPOS_FEN, 1, 20},
        {"Startpos d2", Position::STARTPOS_FEN, 2, 400},
        {"Startpos d3", Position::STARTPOS_FEN, 3, 8902},
        {"Startpos d4", Position::STARTPOS_FEN, 4, 197281},
        {"Startpos d5", Position::STARTPOS_FEN, 5, 4865609},
        {"Kiwipete d1", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 1, 48},
        {"Kiwipete d2", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 2, 2039},
        {"Kiwipete d3", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 3, 97862},
        {"Kiwipete d4", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 4, 4085603},
        {"EP Pin Pos3 d5", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5, 674624},
        {"Promo/Castle Pos4 d4", "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 4, 422333},
        {"Pos5 d4", "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 4, 2103487},
        {"Pos6 d4", "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 4, 3894594},
    };

    for (const auto& tc : cases) {
        Position pos;
        if (!pos.set_fen(tc.fen)) {
            std::cerr << "FAIL: invalid FEN for " << tc.name << "\n";
            return 1;
        }
        uint64_t h0 = pos.hash();
        uint64_t got = perft(pos, tc.depth);
        uint64_t h1 = pos.hash();
        if (got != tc.expected || h0 != h1 || h1 != pos.compute_hash_from_scratch()) {
            std::cerr << "FAIL: " << tc.name << " expected=" << tc.expected
                      << " got=" << got << " hash_ok=" << (h0 == h1) << "\n";
            return 1;
        }
        std::cout << "PASS: " << tc.name << " = " << got << "\n";
    }

    // Draw rules: threefold repetition, 50-move, insufficient material
    {
        Position pos;
        const char* rep_moves[8] = {"g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"};
        for (int i = 0; i < 8; ++i) {
            Move m = parse_uci_move(pos, rep_moves[i]);
            if (m == MOVE_NONE) {
                std::cerr << "FAIL: could not parse rep move " << rep_moves[i] << "\n";
                return 1;
            }
            pos.make_move(m);
        }
        if (!pos.is_repetition(0)) {
            std::cerr << "FAIL: threefold repetition not detected\n";
            return 1;
        }
        std::cout << "PASS: threefold repetition\n";
    }

    {
        Position pos;
        if (!pos.set_fen("8/8/8/8/8/3k4/8/3K4 w - - 100 60")) return 1;
        if (!pos.is_fifty_move_draw() || !pos.is_insufficient_material()) {
            std::cerr << "FAIL: 50-move or insufficient material not detected\n";
            return 1;
        }
        // c6 (light) and e2 (light) are same-color bishops -> insufficient material
        if (!pos.set_fen("7k/8/2b5/8/8/8/4B3/K7 w - - 0 1") || !pos.is_insufficient_material()) {
            std::cerr << "FAIL: same-color bishop insufficient material not detected\n";
            return 1;
        }
        // d6 (dark) and e2 (light) are opposite-color bishops -> sufficient material
        if (!pos.set_fen("7k/8/3b4/8/8/8/4B3/K7 w - - 0 1") || pos.is_insufficient_material()) {
            std::cerr << "FAIL: opposite-color bishops wrongly marked insufficient\n";
            return 1;
        }
        std::cout << "PASS: 50-move and insufficient material\n";
    }

    // Malformed FEN rejection
    const char* bad_fens[] = {
        "",
        "8/8/8/8/8/8/8/8 w - - 0 1",          // missing kings
        "4k3/8/8/8/8/8/8/4K2P w - - 0 1",     // pawn on rank 1
        "4k2p/8/8/8/8/8/8/4K3 w - - 0 1",     // pawn on rank 8
        "4k3/8/8/8/8/8/4R3/4K3 w - - 0 1",    // opponent already in check
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR x KQkq - 0 1",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq e4 0 1",
        "not a fen at all",
    };
    for (const char* bf : bad_fens) {
        Position pos;
        if (pos.set_fen(bf)) {
            std::cerr << "FAIL: malformed FEN accepted: " << bf << "\n";
            return 1;
        }
    }
    std::cout << "PASS: malformed FEN rejection\n";
    return 0;
}

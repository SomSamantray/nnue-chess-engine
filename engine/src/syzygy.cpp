#include "syzygy.hpp"
#include "movegen.hpp"
#include "tbprobe.h"

#include <algorithm>
#include <atomic>
#include <mutex>

namespace nnue_chess {

namespace syzygy {

namespace {

std::mutex g_tb_init_mtx;
std::atomic<int> g_tb_max_pieces{0};

PieceType tb_promo_to_pt(unsigned tb_promo) {
    switch (tb_promo) {
        case TB_PROMOTES_QUEEN: return QUEEN;
        case TB_PROMOTES_ROOK: return ROOK;
        case TB_PROMOTES_BISHOP: return BISHOP;
        case TB_PROMOTES_KNIGHT: return KNIGHT;
        default: return NO_PIECE_TYPE;
    }
}

Move match_legal_move(Position& pos, unsigned from_sq, unsigned to_sq, unsigned tb_promo) {
    Move legal[MAX_MOVES];
    int n = generate_legal(pos, legal, false);
    PieceType want_promo = tb_promo_to_pt(tb_promo);
    for (int i = 0; i < n; ++i) {
        Move m = legal[i];
        if (static_cast<unsigned>(move_from(m)) != from_sq) continue;
        if (static_cast<unsigned>(move_to(m)) != to_sq) continue;
        if (want_promo == NO_PIECE_TYPE) {
            if (!is_promotion(m)) return m;
        } else {
            if (is_promotion(m) && promo_piece_type(m) == want_promo) return m;
        }
    }
    return MOVE_NONE;
}

}  // namespace

bool init(const std::string& path) {
    std::lock_guard<std::mutex> lock(g_tb_init_mtx);
    if (path.empty() || path == "<empty>") {
        tb_free();
        g_tb_max_pieces.store(0, std::memory_order_release);
        return true;
    }
    bool ok = tb_init(path.c_str());
    g_tb_max_pieces.store(ok ? static_cast<int>(TB_LARGEST) : 0, std::memory_order_release);
    return ok;
}

void free_tables() {
    std::lock_guard<std::mutex> lock(g_tb_init_mtx);
    tb_free();
    g_tb_max_pieces.store(0, std::memory_order_release);
}

int max_pieces() {
    return g_tb_max_pieces.load(std::memory_order_acquire);
}

SyzygyWDL probe_wdl(const Position& pos) {
    int largest = max_pieces();
    if (largest == 0) return SyzygyWDL::FAILED;
    if (pos.castling_rights() != NO_CASTLING || pos.halfmove_clock() != 0) {
        return SyzygyWDL::FAILED;
    }
    if (popcount(pos.pieces()) > largest) {
        return SyzygyWDL::FAILED;
    }

    unsigned ep = (pos.ep_square() == NO_SQ) ? 0U : static_cast<unsigned>(pos.ep_square());
    bool turn = (pos.side_to_move() == WHITE);
    unsigned res = tb_probe_wdl(
        pos.pieces(WHITE),
        pos.pieces(BLACK),
        pos.pieces(KING),
        pos.pieces(QUEEN),
        pos.pieces(ROOK),
        pos.pieces(BISHOP),
        pos.pieces(KNIGHT),
        pos.pieces(PAWN),
        0U,
        0U,
        ep,
        turn);

    switch (res) {
        case TB_LOSS: return SyzygyWDL::LOSS;
        case TB_BLESSED_LOSS: return SyzygyWDL::BLESSED_LOSS;
        case TB_DRAW: return SyzygyWDL::DRAW;
        case TB_CURSED_WIN: return SyzygyWDL::CURSED_WIN;
        case TB_WIN: return SyzygyWDL::WIN;
        default: return SyzygyWDL::FAILED;
    }
}

bool probe_root(Position& pos, Move& best_move, int& wdl_score) {
    int largest = max_pieces();
    if (largest == 0) return false;
    if (pos.castling_rights() != NO_CASTLING) return false;
    if (popcount(pos.pieces()) > largest) return false;

    unsigned ep = (pos.ep_square() == NO_SQ) ? 0U : static_cast<unsigned>(pos.ep_square());
    bool turn = (pos.side_to_move() == WHITE);
    bool has_repeated = pos.is_repetition(0);

    TbRootMoves root_moves{};
    int ok = tb_probe_root_dtz(
        pos.pieces(WHITE),
        pos.pieces(BLACK),
        pos.pieces(KING),
        pos.pieces(QUEEN),
        pos.pieces(ROOK),
        pos.pieces(BISHOP),
        pos.pieces(KNIGHT),
        pos.pieces(PAWN),
        static_cast<unsigned>(pos.halfmove_clock()),
        0U,
        ep,
        turn,
        has_repeated,
        true,
        &root_moves);

    if (!ok || root_moves.size == 0) {
        ok = tb_probe_root_wdl(
            pos.pieces(WHITE),
            pos.pieces(BLACK),
            pos.pieces(KING),
            pos.pieces(QUEEN),
            pos.pieces(ROOK),
            pos.pieces(BISHOP),
            pos.pieces(KNIGHT),
            pos.pieces(PAWN),
            static_cast<unsigned>(pos.halfmove_clock()),
            0U,
            ep,
            turn,
            true,
            &root_moves);
    }

    if (!ok || root_moves.size == 0) return false;

    // Sort descending by tbRank (higher rank = better WDL and shorter DTZ).
    std::sort(root_moves.moves, root_moves.moves + root_moves.size,
              [](const TbRootMove& a, const TbRootMove& b) { return a.tbRank > b.tbRank; });

    int32_t top_rank = root_moves.moves[0].tbRank;
    Move chosen = MOVE_NONE;
    int chosen_score = 0;

    auto rank_to_score = [](int32_t rank) -> int {
        if (rank > 0) return TB_WIN_SCORE;
        if (rank < 0) return -TB_WIN_SCORE;
        return 0;
    };

    for (unsigned i = 0; i < root_moves.size; ++i) {
        const TbRootMove& rm = root_moves.moves[i];
        Move m = match_legal_move(pos, TB_MOVE_FROM(rm.move), TB_MOVE_TO(rm.move), TB_MOVE_PROMOTES(rm.move));
        if (m == MOVE_NONE) continue;

        // On winning positions, avoid any move that immediately triggers a 3-fold repetition draw.
        if (top_rank > 0 && rm.tbRank > 0) {
            pos.make_move(m, nullptr);
            bool repeats = pos.is_repetition(0);
            pos.unmake_move();
            if (repeats) continue;
        }

        chosen = m;
        chosen_score = rank_to_score(rm.tbRank);
        break;
    }

    if (chosen == MOVE_NONE) return false;
    best_move = chosen;
    wdl_score = chosen_score;
    return true;
}

}  // namespace syzygy

}  // namespace nnue_chess

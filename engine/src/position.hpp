#pragma once

#include "bitboard.hpp"
#include "types.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace nnue_chess {

struct DirtyPieceChange {
    Piece piece = NO_PIECE;
    Square sq = NO_SQ;
    bool added = false;
};

struct DirtyList {
    std::array<DirtyPieceChange, 4> changes{};
    int count = 0;

    void clear() { count = 0; }
    void push(Piece p, Square sq, bool added) {
        changes[count++] = DirtyPieceChange{p, sq, added};
    }
};

struct UndoState {
    Move move = MOVE_NONE;
    Piece captured = NO_PIECE;
    uint8_t castling = 0;
    Square ep_sq = NO_SQ;
    int halfmove_clock = 0;
    uint64_t hash = 0;
    uint64_t pawn_hash = 0;
    uint64_t non_pawn_hash[2] = {0, 0};
    uint64_t minor_hash = 0;
    uint64_t major_hash = 0;
};

class Position {
public:
    static constexpr const char* STARTPOS_FEN =
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

    Position();

    static void init_zobrist();

    bool set_fen(std::string_view fen);
    std::string to_fen() const;

    void make_move(Move m, DirtyList* dirty = nullptr);
    void unmake_move();
    void make_null_move();
    void unmake_null_move();

    Bitboard pieces() const { return by_color_[WHITE] | by_color_[BLACK]; }
    Bitboard pieces(Color c) const { return by_color_[static_cast<uint8_t>(c)]; }
    Bitboard pieces(PieceType pt) const { return by_type_[static_cast<uint8_t>(pt)]; }
    Bitboard pieces(Color c, PieceType pt) const {
        return by_color_[static_cast<uint8_t>(c)] & by_type_[static_cast<uint8_t>(pt)];
    }

    Piece piece_on(Square s) const { return board_[s]; }
    Square king_sq(Color c) const { return lsb(pieces(c, KING)); }
    Color side_to_move() const { return stm_; }
    uint8_t castling_rights() const { return castling_; }
    Square ep_square() const { return ep_sq_; }
    int halfmove_clock() const { return halfmove_clock_; }
    int fullmove_number() const { return fullmove_number_; }
    uint64_t hash() const { return hash_; }
    uint64_t pawn_hash() const { return pawn_hash_; }
    uint64_t non_pawn_hash(Color c) const { return non_pawn_hash_[static_cast<uint8_t>(c)]; }
    uint64_t minor_hash() const { return minor_hash_; }
    uint64_t major_hash() const { return major_hash_; }

    bool is_pseudo_legal(Move m) const;

    Bitboard attackers_to(Square sq, Bitboard occ) const;
    bool is_square_attacked(Square sq, Color by) const;
    bool in_check(Color c) const { return is_square_attacked(king_sq(c), ~c); }
    bool in_check() const { return in_check(stm_); }
    bool has_non_pawn_material(Color c) const {
        return (pieces(c) & ~(pieces(c, PAWN) | pieces(c, KING))) != 0;
    }

    bool is_repetition(int search_ply = 0) const;
    bool is_fifty_move_draw() const { return halfmove_clock_ >= 100; }
    bool is_insufficient_material() const;
    bool is_draw(int search_ply = 0) const {
        return is_fifty_move_draw() || is_repetition(search_ply) || is_insufficient_material();
    }

    uint64_t compute_hash_from_scratch() const;
    uint64_t compute_pawn_hash_from_scratch() const;
    uint64_t compute_non_pawn_hash_from_scratch(Color c) const;
    uint64_t compute_minor_hash_from_scratch() const;
    uint64_t compute_major_hash_from_scratch() const;
    size_t history_size() const { return history_.size(); }

private:
    struct EmptyTag {};
    explicit Position(EmptyTag);
    void put_piece(Piece p, Square s);
    void remove_piece(Square s);
    void clear();

    std::array<Bitboard, 6> by_type_{};
    std::array<Bitboard, 2> by_color_{};
    std::array<Piece, 64> board_{};
    Color stm_ = WHITE;
    uint8_t castling_ = NO_CASTLING;
    Square ep_sq_ = NO_SQ;
    int halfmove_clock_ = 0;
    int fullmove_number_ = 1;
    uint64_t hash_ = 0;
    uint64_t pawn_hash_ = 0;
    std::array<uint64_t, 2> non_pawn_hash_{};
    uint64_t minor_hash_ = 0;
    uint64_t major_hash_ = 0;
    std::vector<UndoState> history_;
};

}  // namespace nnue_chess

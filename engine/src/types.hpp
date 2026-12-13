#pragma once

#include <cstdint>
#include <string>

namespace nnue_chess {

using Bitboard = uint64_t;

enum Color : uint8_t {
    WHITE = 0,
    BLACK = 1,
    NO_COLOR = 2
};

constexpr Color operator~(Color c) {
    return static_cast<Color>(static_cast<uint8_t>(c) ^ 1U);
}

enum PieceType : uint8_t {
    PAWN = 0,
    KNIGHT = 1,
    BISHOP = 2,
    ROOK = 3,
    QUEEN = 4,
    KING = 5,
    NO_PIECE_TYPE = 6
};

enum Piece : uint8_t {
    W_PAWN = 0, W_KNIGHT = 1, W_BISHOP = 2, W_ROOK = 3, W_QUEEN = 4, W_KING = 5,
    B_PAWN = 6, B_KNIGHT = 7, B_BISHOP = 8, B_ROOK = 9, B_QUEEN = 10, B_KING = 11,
    NO_PIECE = 12
};

constexpr Piece make_piece(Color c, PieceType pt) {
    return static_cast<Piece>(static_cast<uint8_t>(c) * 6U + static_cast<uint8_t>(pt));
}

constexpr Color piece_color(Piece p) {
    return p == NO_PIECE ? NO_COLOR : static_cast<Color>(static_cast<uint8_t>(p) / 6U);
}

constexpr PieceType piece_type(Piece p) {
    return p == NO_PIECE ? NO_PIECE_TYPE : static_cast<PieceType>(static_cast<uint8_t>(p) % 6U);
}

using Square = uint8_t;
constexpr Square NO_SQ = 64;

constexpr int file_of(Square s) { return static_cast<int>(s & 7U); }
constexpr int rank_of(Square s) { return static_cast<int>(s >> 3U); }
constexpr Square make_square(int file, int rank) {
    return static_cast<Square>((rank << 3) | file);
}
constexpr Square mirror_square(Square s) { return static_cast<Square>(s ^ 56U); }

enum CastlingRights : uint8_t {
    NO_CASTLING = 0,
    WK_CASTLE = 1 << 0,
    WQ_CASTLE = 1 << 1,
    BK_CASTLE = 1 << 2,
    BQ_CASTLE = 1 << 3,
    ALL_CASTLING = 15
};

// Packed 16-bit move:
// bits 0..5:   from square (0..63)
// bits 6..11:  to square (0..63)
// bits 12..15: move flags
//   0 = quiet
//   1 = double pawn push
//   2 = king-side castle
//   3 = queen-side castle
//   4 = capture
//   5 = en passant capture
//   8..11 = quiet promotion (N, B, R, Q)
//  12..15 = capture promotion (N, B, R, Q)
using Move = uint16_t;
constexpr Move MOVE_NONE = 0;

enum MoveFlag : uint16_t {
    FLAG_QUIET = 0,
    FLAG_DOUBLE_PUSH = 1,
    FLAG_KCASTLE = 2,
    FLAG_QCASTLE = 3,
    FLAG_CAPTURE = 4,
    FLAG_EP = 5,
    FLAG_PROMO_N = 8,
    FLAG_PROMO_B = 9,
    FLAG_PROMO_R = 10,
    FLAG_PROMO_Q = 11,
    FLAG_CAP_PROMO_N = 12,
    FLAG_CAP_PROMO_B = 13,
    FLAG_CAP_PROMO_R = 14,
    FLAG_CAP_PROMO_Q = 15
};

constexpr Move make_move(Square from, Square to, MoveFlag flag = FLAG_QUIET) {
    return static_cast<Move>(
        (static_cast<uint16_t>(from) & 63U) |
        ((static_cast<uint16_t>(to) & 63U) << 6U) |
        ((static_cast<uint16_t>(flag) & 15U) << 12U)
    );
}

constexpr Square move_from(Move m) { return static_cast<Square>(m & 63U); }
constexpr Square move_to(Move m) { return static_cast<Square>((m >> 6U) & 63U); }
constexpr MoveFlag move_flag(Move m) { return static_cast<MoveFlag>((m >> 12U) & 15U); }
constexpr bool is_capture(Move m) { return (move_flag(m) & 4U) != 0; }
constexpr bool is_promotion(Move m) { return (move_flag(m) & 8U) != 0; }
constexpr bool is_ep(Move m) { return move_flag(m) == FLAG_EP; }
constexpr bool is_castle(Move m) {
    MoveFlag f = move_flag(m);
    return f == FLAG_KCASTLE || f == FLAG_QCASTLE;
}
constexpr PieceType promo_piece_type(Move m) {
    return static_cast<PieceType>((move_flag(m) & 3U) + static_cast<uint16_t>(KNIGHT));
}

inline std::string move_to_uci(Move m) {
    if (m == MOVE_NONE) return "0000";
    Square from = move_from(m);
    Square to = move_to(m);
    std::string s;
    s.reserve(5);
    s.push_back(static_cast<char>('a' + file_of(from)));
    s.push_back(static_cast<char>('1' + rank_of(from)));
    s.push_back(static_cast<char>('a' + file_of(to)));
    s.push_back(static_cast<char>('1' + rank_of(to)));
    if (is_promotion(m)) {
        static constexpr char PROMO_CHARS[4] = {'n', 'b', 'r', 'q'};
        s.push_back(PROMO_CHARS[move_flag(m) & 3U]);
    }
    return s;
}

constexpr int MAX_MOVES = 256;
constexpr int MAX_PLY = 128;

constexpr int INF_SCORE = 32000;
constexpr int MATE_SCORE = 31000;
constexpr int MATE_IN_MAX_PLY = MATE_SCORE - MAX_PLY;
constexpr int TB_WIN_SCORE = 28000;
constexpr int TB_WIN_IN_MAX_PLY = TB_WIN_SCORE - MAX_PLY;

}  // namespace nnue_chess

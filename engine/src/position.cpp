#include "position.hpp"

#include <algorithm>
#include <charconv>
#include <sstream>

namespace nnue_chess {

namespace {

std::array<std::array<uint64_t, 64>, 12> Z_PIECE{};
std::array<uint64_t, 16> Z_CASTLING{};
std::array<uint64_t, 9> Z_EP{};
uint64_t Z_SIDE = 0;
bool g_zobrist_init = false;

constexpr std::array<uint8_t, 64> CASTLING_MASK = []() {
    std::array<uint8_t, 64> m{};
    for (int i = 0; i < 64; ++i) m[i] = ALL_CASTLING;
    m[0] &= ~WQ_CASTLE;   // a1
    m[4] &= ~(WK_CASTLE | WQ_CASTLE);  // e1
    m[7] &= ~WK_CASTLE;   // h1
    m[56] &= ~BQ_CASTLE;  // a8
    m[60] &= ~(BK_CASTLE | BQ_CASTLE);  // e8
    m[63] &= ~BK_CASTLE;  // h8
    return m;
}();

uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

Piece char_to_piece(char ch) {
    switch (ch) {
        case 'P': return W_PAWN;
        case 'N': return W_KNIGHT;
        case 'B': return W_BISHOP;
        case 'R': return W_ROOK;
        case 'Q': return W_QUEEN;
        case 'K': return W_KING;
        case 'p': return B_PAWN;
        case 'n': return B_KNIGHT;
        case 'b': return B_BISHOP;
        case 'r': return B_ROOK;
        case 'q': return B_QUEEN;
        case 'k': return B_KING;
        default:  return NO_PIECE;
    }
}

char piece_to_char(Piece p) {
    static constexpr const char* CHARS = "PNBRQKpnbrqk";
    return p < NO_PIECE ? CHARS[static_cast<uint8_t>(p)] : '?';
}

bool parse_int(std::string_view sv, int& out, int min_v, int max_v) {
    if (sv.empty()) return false;
    int val = 0;
    const char* begin = sv.data();
    const char* end = sv.data() + sv.size();
    auto res = std::from_chars(begin, end, val);
    if (res.ec != std::errc{} || res.ptr != end) return false;
    if (val < min_v || val > max_v) return false;
    out = val;
    return true;
}

}  // namespace

void Position::init_zobrist() {
    if (g_zobrist_init) return;
    uint64_t seed = 0x20261207BEEFCAFEULL;
    for (int p = 0; p < 12; ++p) {
        for (int sq = 0; sq < 64; ++sq) {
            Z_PIECE[p][sq] = splitmix64(seed);
        }
    }
    for (int i = 0; i < 16; ++i) Z_CASTLING[i] = splitmix64(seed);
    for (int i = 0; i < 9; ++i) Z_EP[i] = splitmix64(seed);
    Z_SIDE = splitmix64(seed);
    g_zobrist_init = true;
}

Position::Position(EmptyTag) {
    bb::init();
    init_zobrist();
    history_.reserve(256);
    clear();
}

Position::Position() : Position(EmptyTag{}) {
    set_fen(STARTPOS_FEN);
}

void Position::clear() {
    by_type_.fill(0);
    by_color_.fill(0);
    board_.fill(NO_PIECE);
    stm_ = WHITE;
    castling_ = NO_CASTLING;
    ep_sq_ = NO_SQ;
    halfmove_clock_ = 0;
    fullmove_number_ = 1;
    hash_ = 0;
    pawn_hash_ = 0;
    non_pawn_hash_ = {0, 0};
    minor_hash_ = 0;
    major_hash_ = 0;
    history_.clear();
}

void Position::put_piece(Piece p, Square s) {
    if (p >= NO_PIECE) return;
    Bitboard b = sq_bb(s);
    board_[s] = p;
    uint8_t c = static_cast<uint8_t>(p) / 6U;
    uint8_t pt = static_cast<uint8_t>(p) % 6U;
    by_color_[c] |= b;
    by_type_[pt] |= b;
    uint64_t zp = Z_PIECE[static_cast<uint8_t>(p)][s];
    hash_ ^= zp;
    if (pt == PAWN) {
        pawn_hash_ ^= zp;
    } else {
        non_pawn_hash_[c] ^= zp;
        if (pt == KNIGHT || pt == BISHOP || pt == KING) {
            minor_hash_ ^= zp;
        }
        if (pt == ROOK || pt == QUEEN || pt == KING) {
            major_hash_ ^= zp;
        }
    }
}

void Position::remove_piece(Square s) {
    Piece p = board_[s];
    if (p >= NO_PIECE) return;
    Bitboard b = sq_bb(s);
    board_[s] = NO_PIECE;
    uint8_t c = static_cast<uint8_t>(p) / 6U;
    uint8_t pt = static_cast<uint8_t>(p) % 6U;
    by_color_[c] &= ~b;
    by_type_[pt] &= ~b;
    uint64_t zp = Z_PIECE[static_cast<uint8_t>(p)][s];
    hash_ ^= zp;
    if (pt == PAWN) {
        pawn_hash_ ^= zp;
    } else {
        non_pawn_hash_[c] ^= zp;
        if (pt == KNIGHT || pt == BISHOP || pt == KING) {
            minor_hash_ ^= zp;
        }
        if (pt == ROOK || pt == QUEEN || pt == KING) {
            major_hash_ ^= zp;
        }
    }
}

uint64_t Position::compute_pawn_hash_from_scratch() const {
    uint64_t h = 0;
    Bitboard wp = pieces(WHITE, PAWN);
    while (wp) {
        Square s = pop_lsb(wp);
        h ^= Z_PIECE[static_cast<uint8_t>(W_PAWN)][s];
    }
    Bitboard bp = pieces(BLACK, PAWN);
    while (bp) {
        Square s = pop_lsb(bp);
        h ^= Z_PIECE[static_cast<uint8_t>(B_PAWN)][s];
    }
    return h;
}

uint64_t Position::compute_non_pawn_hash_from_scratch(Color c) const {
    uint64_t h = 0;
    Bitboard bb = pieces(c) & ~pieces(c, PAWN);
    while (bb) {
        Square s = pop_lsb(bb);
        h ^= Z_PIECE[static_cast<uint8_t>(board_[s])][s];
    }
    return h;
}

uint64_t Position::compute_minor_hash_from_scratch() const {
    uint64_t h = 0;
    Bitboard bb = pieces(KNIGHT) | pieces(BISHOP) | pieces(KING);
    while (bb) {
        Square s = pop_lsb(bb);
        h ^= Z_PIECE[static_cast<uint8_t>(board_[s])][s];
    }
    return h;
}

uint64_t Position::compute_major_hash_from_scratch() const {
    uint64_t h = 0;
    Bitboard bb = pieces(ROOK) | pieces(QUEEN) | pieces(KING);
    while (bb) {
        Square s = pop_lsb(bb);
        h ^= Z_PIECE[static_cast<uint8_t>(board_[s])][s];
    }
    return h;
}

uint64_t Position::compute_hash_from_scratch() const {
    uint64_t h = 0;
    for (Square s = 0; s < 64; ++s) {
        if (board_[s] != NO_PIECE) {
            h ^= Z_PIECE[static_cast<uint8_t>(board_[s])][s];
        }
    }
    h ^= Z_CASTLING[castling_];
    if (ep_sq_ != NO_SQ && (bb::pawn_attacks(~stm_, ep_sq_) & pieces(stm_, PAWN))) {
        h ^= Z_EP[file_of(ep_sq_)];
    }
    if (stm_ == BLACK) h ^= Z_SIDE;
    return h;
}

bool Position::set_fen(std::string_view fen) {
    if (fen.empty() || fen.size() > 256) return false;

    // Split whitespace-delimited fields safely without allocating huge buffers.
    std::array<std::string_view, 6> fields{};
    int field_count = 0;
    size_t pos = 0;
    while (pos < fen.size()) {
        while (pos < fen.size() && (fen[pos] == ' ' || fen[pos] == '\t')) ++pos;
        if (pos >= fen.size()) break;
        size_t start = pos;
        while (pos < fen.size() && fen[pos] != ' ' && fen[pos] != '\t') ++pos;
        if (field_count >= 6) return false;
        fields[field_count++] = fen.substr(start, pos - start);
    }
    if (field_count < 4) return false;

    Position tmp(EmptyTag{});

    // 1. Piece placement
    int rank = 7;
    int file = 0;
    for (char ch : fields[0]) {
        if (ch == '/') {
            if (file != 8 || rank == 0) return false;
            --rank;
            file = 0;
        } else if (ch >= '1' && ch <= '8') {
            file += (ch - '0');
            if (file > 8) return false;
        } else {
            Piece p = char_to_piece(ch);
            if (p == NO_PIECE || file >= 8) return false;
            if (piece_type(p) == PAWN && (rank == 0 || rank == 7)) return false;
            tmp.put_piece(p, make_square(file, rank));
            ++file;
        }
    }
    if (rank != 0 || file != 8) return false;

    // Must have exactly one king per side and FIDE-bounded piece counts (prevents >256 pseudo-legal moves).
    if (popcount(tmp.pieces(WHITE, KING)) != 1 || popcount(tmp.pieces(BLACK, KING)) != 1) {
        return false;
    }
    for (int ci = 0; ci < 2; ++ci) {
        Color c = static_cast<Color>(ci);
        int total = popcount(tmp.pieces(c));
        int pawns = popcount(tmp.pieces(c, PAWN));
        if (total > 16 || pawns > 8) return false;
        int extra_promo = std::max(0, popcount(tmp.pieces(c, QUEEN)) - 1) +
                          std::max(0, popcount(tmp.pieces(c, ROOK)) - 2) +
                          std::max(0, popcount(tmp.pieces(c, BISHOP)) - 2) +
                          std::max(0, popcount(tmp.pieces(c, KNIGHT)) - 2);
        if (extra_promo > 8 - pawns) return false;
    }

    // 2. Side to move
    if (fields[1] == "w") {
        tmp.stm_ = WHITE;
    } else if (fields[1] == "b") {
        tmp.stm_ = BLACK;
    } else {
        return false;
    }

    // 3. Castling rights (validate matching king and rook placement)
    if (fields[2] != "-") {
        for (char ch : fields[2]) {
            switch (ch) {
                case 'K':
                    if (tmp.board_[4] != W_KING || tmp.board_[7] != W_ROOK) return false;
                    tmp.castling_ |= WK_CASTLE;
                    break;
                case 'Q':
                    if (tmp.board_[4] != W_KING || tmp.board_[0] != W_ROOK) return false;
                    tmp.castling_ |= WQ_CASTLE;
                    break;
                case 'k':
                    if (tmp.board_[60] != B_KING || tmp.board_[63] != B_ROOK) return false;
                    tmp.castling_ |= BK_CASTLE;
                    break;
                case 'q':
                    if (tmp.board_[60] != B_KING || tmp.board_[56] != B_ROOK) return false;
                    tmp.castling_ |= BQ_CASTLE;
                    break;
                default:
                    return false;
            }
        }
    }

    // 4. En passant square (must be empty with enemy pawn behind it)
    if (fields[3] != "-") {
        if (fields[3].size() != 2) return false;
        char fc = fields[3][0], rc = fields[3][1];
        if (fc < 'a' || fc > 'h' || (rc != '3' && rc != '6')) return false;
        if (tmp.stm_ == WHITE && rc != '6') return false;
        if (tmp.stm_ == BLACK && rc != '3') return false;
        Square ep = make_square(fc - 'a', rc - '1');
        Square cap_sq = static_cast<Square>(tmp.stm_ == WHITE ? ep - 8 : ep + 8);
        if (tmp.board_[ep] != NO_PIECE || tmp.board_[cap_sq] != make_piece(~tmp.stm_, PAWN)) {
            return false;
        }
        tmp.ep_sq_ = ep;
    }

    // 5. Halfmove clock (optional)
    if (field_count >= 5) {
        if (!parse_int(fields[4], tmp.halfmove_clock_, 0, 10000)) return false;
    }

    // 6. Fullmove number (optional)
    if (field_count >= 6) {
        if (!parse_int(fields[5], tmp.fullmove_number_, 1, 100000)) return false;
    }

    // Side NOT to move cannot already be in check.
    if (tmp.is_square_attacked(tmp.king_sq(~tmp.stm_), tmp.stm_)) {
        return false;
    }

    tmp.hash_ = tmp.compute_hash_from_scratch();
    tmp.pawn_hash_ = tmp.compute_pawn_hash_from_scratch();
    tmp.non_pawn_hash_[WHITE] = tmp.compute_non_pawn_hash_from_scratch(WHITE);
    tmp.non_pawn_hash_[BLACK] = tmp.compute_non_pawn_hash_from_scratch(BLACK);
    tmp.minor_hash_ = tmp.compute_minor_hash_from_scratch();
    tmp.major_hash_ = tmp.compute_major_hash_from_scratch();
    *this = std::move(tmp);
    return true;
}

std::string Position::to_fen() const {
    std::ostringstream oss;
    for (int r = 7; r >= 0; --r) {
        int empty = 0;
        for (int f = 0; f < 8; ++f) {
            Piece p = board_[make_square(f, r)];
            if (p == NO_PIECE) {
                ++empty;
            } else {
                if (empty > 0) {
                    oss << empty;
                    empty = 0;
                }
                oss << piece_to_char(p);
            }
        }
        if (empty > 0) oss << empty;
        if (r > 0) oss << '/';
    }
    oss << (stm_ == WHITE ? " w " : " b ");
    if (castling_ == NO_CASTLING) {
        oss << '-';
    } else {
        if (castling_ & WK_CASTLE) oss << 'K';
        if (castling_ & WQ_CASTLE) oss << 'Q';
        if (castling_ & BK_CASTLE) oss << 'k';
        if (castling_ & BQ_CASTLE) oss << 'q';
    }
    oss << ' ';
    if (ep_sq_ == NO_SQ) {
        oss << '-';
    } else {
        oss << static_cast<char>('a' + file_of(ep_sq_))
            << static_cast<char>('1' + rank_of(ep_sq_));
    }
    oss << ' ' << halfmove_clock_ << ' ' << fullmove_number_;
    return oss.str();
}

bool Position::is_pseudo_legal(Move m) const {
    if (m == MOVE_NONE) return false;
    Square from = move_from(m);
    Square to = move_to(m);
    if (from == to) return false;
    MoveFlag flag = move_flag(m);
    // Flags 6 and 7 are unassigned in MoveFlag.
    if (static_cast<uint16_t>(flag) == 6U || static_cast<uint16_t>(flag) == 7U) return false;

    Piece p = board_[from];
    if (p >= NO_PIECE || piece_color(p) != stm_) return false;

    PieceType pt = piece_type(p);
    Piece cap = board_[to];
    if (cap != NO_PIECE && (piece_color(cap) == stm_ || piece_type(cap) == KING)) {
        return false;
    }

    Color us = stm_;
    Color them = ~us;
    Bitboard occ = pieces();

    if (flag == FLAG_KCASTLE) {
        if (pt != KING) return false;
        if (us == WHITE) {
            return from == 4 && to == 6 && (castling_ & WK_CASTLE) &&
                   !(occ & ((1ULL << 5) | (1ULL << 6))) &&
                   !is_square_attacked(4, BLACK) && !is_square_attacked(5, BLACK) &&
                   !is_square_attacked(6, BLACK);
        }
        return from == 60 && to == 62 && (castling_ & BK_CASTLE) &&
               !(occ & ((1ULL << 61) | (1ULL << 62))) &&
               !is_square_attacked(60, WHITE) && !is_square_attacked(61, WHITE) &&
               !is_square_attacked(62, WHITE);
    }
    if (flag == FLAG_QCASTLE) {
        if (pt != KING) return false;
        if (us == WHITE) {
            return from == 4 && to == 2 && (castling_ & WQ_CASTLE) &&
                   !(occ & ((1ULL << 1) | (1ULL << 2) | (1ULL << 3))) &&
                   !is_square_attacked(4, BLACK) && !is_square_attacked(3, BLACK) &&
                   !is_square_attacked(2, BLACK);
        }
        return from == 60 && to == 58 && (castling_ & BQ_CASTLE) &&
               !(occ & ((1ULL << 57) | (1ULL << 58) | (1ULL << 59))) &&
               !is_square_attacked(60, WHITE) && !is_square_attacked(59, WHITE) &&
               !is_square_attacked(58, WHITE);
    }
    if (flag == FLAG_EP) {
        if (pt != PAWN || ep_sq_ == NO_SQ || to != ep_sq_ || cap != NO_PIECE) return false;
        if (!(bb::pawn_attacks(them, to) & sq_bb(from))) return false;
        Square cap_sq = static_cast<Square>(us == WHITE ? to - 8 : to + 8);
        return board_[cap_sq] == make_piece(them, PAWN);
    }

    if (pt == PAWN) {
        int dir = (us == WHITE) ? 8 : -8;
        int from_rank = rank_of(from);
        bool on_promo_rank = (us == WHITE) ? (from_rank == 6) : (from_rank == 1);
        bool promo = is_promotion(m);
        if (promo != on_promo_rank) return false;

        if (flag == FLAG_DOUBLE_PUSH) {
            int start_rank = (us == WHITE) ? 1 : 6;
            if (from_rank != start_rank || static_cast<int>(to) != static_cast<int>(from) + 2 * dir) {
                return false;
            }
            return cap == NO_PIECE && board_[static_cast<Square>(from + dir)] == NO_PIECE;
        }
        if (is_capture(m)) {
            return cap != NO_PIECE && (bb::pawn_attacks(us, from) & sq_bb(to)) != 0;
        }
        return cap == NO_PIECE && static_cast<int>(to) == static_cast<int>(from) + dir;
    }

    // Non-pawn piece: only FLAG_QUIET or FLAG_CAPTURE are valid
    if (flag != FLAG_QUIET && flag != FLAG_CAPTURE) return false;
    if ((flag == FLAG_CAPTURE) != (cap != NO_PIECE)) return false;

    Bitboard att = 0;
    switch (pt) {
        case KNIGHT: att = bb::knight_attacks(from); break;
        case BISHOP: att = bb::bishop_attacks(from, occ); break;
        case ROOK:   att = bb::rook_attacks(from, occ); break;
        case QUEEN:  att = bb::queen_attacks(from, occ); break;
        case KING:   att = bb::king_attacks(from); break;
        default:     return false;
    }
    return (att & sq_bb(to)) != 0;
}

Bitboard Position::attackers_to(Square sq, Bitboard occ) const {
    Bitboard diag = pieces(BISHOP) | pieces(QUEEN);
    Bitboard ortho = pieces(ROOK) | pieces(QUEEN);
    return (bb::pawn_attacks(BLACK, sq) & pieces(WHITE, PAWN)) |
           (bb::pawn_attacks(WHITE, sq) & pieces(BLACK, PAWN)) |
           (bb::knight_attacks(sq) & pieces(KNIGHT)) |
           (bb::king_attacks(sq) & pieces(KING)) |
           (bb::bishop_attacks(sq, occ) & diag) |
           (bb::rook_attacks(sq, occ) & ortho);
}

bool Position::is_square_attacked(Square sq, Color by) const {
    Bitboard occ = pieces();
    if (bb::pawn_attacks(~by, sq) & pieces(by, PAWN)) return true;
    if (bb::knight_attacks(sq) & pieces(by, KNIGHT)) return true;
    if (bb::king_attacks(sq) & pieces(by, KING)) return true;
    Bitboard diag = pieces(by, BISHOP) | pieces(by, QUEEN);
    if (bb::bishop_attacks(sq, occ) & diag) return true;
    Bitboard ortho = pieces(by, ROOK) | pieces(by, QUEEN);
    if (bb::rook_attacks(sq, occ) & ortho) return true;
    return false;
}

void Position::make_move(Move m, DirtyList* dirty) {
    if (dirty) dirty->clear();

    UndoState undo;
    undo.move = m;
    undo.castling = castling_;
    undo.ep_sq = ep_sq_;
    undo.halfmove_clock = halfmove_clock_;
    undo.hash = hash_;
    undo.pawn_hash = pawn_hash_;
    undo.non_pawn_hash[0] = non_pawn_hash_[0];
    undo.non_pawn_hash[1] = non_pawn_hash_[1];
    undo.minor_hash = minor_hash_;
    undo.major_hash = major_hash_;

    Square from = move_from(m);
    Square to = move_to(m);
    MoveFlag flag = move_flag(m);
    Color us = stm_;
    Color them = ~us;
    Piece moving = board_[from];
    Piece captured = NO_PIECE;

    // Clear old EP (if previously hashed) and castling from hash
    if (ep_sq_ != NO_SQ && (bb::pawn_attacks(them, ep_sq_) & pieces(us, PAWN))) {
        hash_ ^= Z_EP[file_of(ep_sq_)];
    }
    hash_ ^= Z_CASTLING[castling_];

    ep_sq_ = NO_SQ;
    ++halfmove_clock_;

    if (flag == FLAG_EP) {
        Square cap_sq = static_cast<Square>(us == WHITE ? to - 8 : to + 8);
        captured = board_[cap_sq];
        remove_piece(cap_sq);
        if (dirty) dirty->push(captured, cap_sq, false);
        halfmove_clock_ = 0;
    } else if (is_capture(m)) {
        captured = board_[to];
        remove_piece(to);
        if (dirty) dirty->push(captured, to, false);
        halfmove_clock_ = 0;
    }
    undo.captured = captured;

    remove_piece(from);
    if (dirty) dirty->push(moving, from, false);

    if (is_promotion(m)) {
        Piece promo = make_piece(us, promo_piece_type(m));
        put_piece(promo, to);
        if (dirty) dirty->push(promo, to, true);
        halfmove_clock_ = 0;
    } else {
        put_piece(moving, to);
        if (dirty) dirty->push(moving, to, true);
        if (piece_type(moving) == PAWN) {
            halfmove_clock_ = 0;
            if (flag == FLAG_DOUBLE_PUSH) {
                ep_sq_ = static_cast<Square>(us == WHITE ? from + 8 : from - 8);
                if (bb::pawn_attacks(us, ep_sq_) & pieces(them, PAWN)) {
                    hash_ ^= Z_EP[file_of(ep_sq_)];
                }
            }
        }
    }

    if (flag == FLAG_KCASTLE) {
        Square r_from = (us == WHITE) ? 7 : 63;
        Square r_to = (us == WHITE) ? 5 : 61;
        Piece rook = board_[r_from];
        remove_piece(r_from);
        put_piece(rook, r_to);
        if (dirty) {
            dirty->push(rook, r_from, false);
            dirty->push(rook, r_to, true);
        }
    } else if (flag == FLAG_QCASTLE) {
        Square r_from = (us == WHITE) ? 0 : 56;
        Square r_to = (us == WHITE) ? 3 : 59;
        Piece rook = board_[r_from];
        remove_piece(r_from);
        put_piece(rook, r_to);
        if (dirty) {
            dirty->push(rook, r_from, false);
            dirty->push(rook, r_to, true);
        }
    }

    castling_ &= CASTLING_MASK[from] & CASTLING_MASK[to];
    hash_ ^= Z_CASTLING[castling_];

    if (us == BLACK) ++fullmove_number_;
    stm_ = them;
    hash_ ^= Z_SIDE;

    history_.push_back(undo);
}

void Position::unmake_move() {
    UndoState undo = history_.back();
    history_.pop_back();

    stm_ = ~stm_;
    Color us = stm_;
    if (us == BLACK) --fullmove_number_;

    Move m = undo.move;
    Square from = move_from(m);
    Square to = move_to(m);
    MoveFlag flag = move_flag(m);

    if (flag == FLAG_KCASTLE) {
        Square r_from = (us == WHITE) ? 7 : 63;
        Square r_to = (us == WHITE) ? 5 : 61;
        Piece rook = board_[r_to];
        remove_piece(r_to);
        put_piece(rook, r_from);
    } else if (flag == FLAG_QCASTLE) {
        Square r_from = (us == WHITE) ? 0 : 56;
        Square r_to = (us == WHITE) ? 3 : 59;
        Piece rook = board_[r_to];
        remove_piece(r_to);
        put_piece(rook, r_from);
    }

    Piece moved = board_[to];
    remove_piece(to);
    if (is_promotion(m)) {
        put_piece(make_piece(us, PAWN), from);
    } else {
        put_piece(moved, from);
    }

    if (flag == FLAG_EP) {
        Square cap_sq = static_cast<Square>(us == WHITE ? to - 8 : to + 8);
        put_piece(undo.captured, cap_sq);
    } else if (undo.captured != NO_PIECE) {
        put_piece(undo.captured, to);
    }

    castling_ = undo.castling;
    ep_sq_ = undo.ep_sq;
    halfmove_clock_ = undo.halfmove_clock;
    hash_ = undo.hash;
    pawn_hash_ = undo.pawn_hash;
    non_pawn_hash_[0] = undo.non_pawn_hash[0];
    non_pawn_hash_[1] = undo.non_pawn_hash[1];
    minor_hash_ = undo.minor_hash;
    major_hash_ = undo.major_hash;
}

void Position::make_null_move() {
    UndoState undo;
    undo.move = MOVE_NONE;
    undo.captured = NO_PIECE;
    undo.castling = castling_;
    undo.ep_sq = ep_sq_;
    undo.halfmove_clock = halfmove_clock_;
    undo.hash = hash_;
    undo.pawn_hash = pawn_hash_;
    undo.non_pawn_hash[0] = non_pawn_hash_[0];
    undo.non_pawn_hash[1] = non_pawn_hash_[1];
    undo.minor_hash = minor_hash_;
    undo.major_hash = major_hash_;
    history_.push_back(undo);

    if (ep_sq_ != NO_SQ) {
        if (bb::pawn_attacks(~stm_, ep_sq_) & pieces(stm_, PAWN)) {
            hash_ ^= Z_EP[file_of(ep_sq_)];
        }
        ep_sq_ = NO_SQ;
    }
    ++halfmove_clock_;
    stm_ = ~stm_;
    hash_ ^= Z_SIDE;
}

void Position::unmake_null_move() {
    UndoState undo = history_.back();
    history_.pop_back();
    stm_ = ~stm_;
    castling_ = undo.castling;
    ep_sq_ = undo.ep_sq;
    halfmove_clock_ = undo.halfmove_clock;
    hash_ = undo.hash;
    pawn_hash_ = undo.pawn_hash;
    non_pawn_hash_[0] = undo.non_pawn_hash[0];
    non_pawn_hash_[1] = undo.non_pawn_hash[1];
    minor_hash_ = undo.minor_hash;
    major_hash_ = undo.major_hash;
}

bool Position::is_repetition(int search_ply) const {
    int limit = std::min(halfmove_clock_, static_cast<int>(history_.size()));
    int count = 0;
    int last = static_cast<int>(history_.size()) - 1;
    int idx = last - 1;
    int dist = 2;
    while (dist <= limit && idx >= 0) {
        // Stop before crossing any null-move boundary inside the search tree.
        if (history_[static_cast<size_t>(idx + 1)].move == MOVE_NONE ||
            history_[static_cast<size_t>(idx)].move == MOVE_NONE) {
            break;
        }
        if (history_[static_cast<size_t>(idx)].hash == hash_) {
            if (dist <= search_ply) return true;
            ++count;
            if (count >= 2) return true;
        }
        idx -= 2;
        dist += 2;
    }
    return false;
}

bool Position::is_insufficient_material() const {
    if (pieces(PAWN) | pieces(ROOK) | pieces(QUEEN)) return false;
    int total_minors = popcount(pieces(KNIGHT) | pieces(BISHOP));
    if (total_minors <= 1) return true;
    if (total_minors == 2 && pieces(KNIGHT) == 0 &&
        popcount(pieces(WHITE, BISHOP)) == 1 && popcount(pieces(BLACK, BISHOP)) == 1) {
        Square wb = lsb(pieces(WHITE, BISHOP));
        Square bb_sq = lsb(pieces(BLACK, BISHOP));
        bool w_light = ((file_of(wb) + rank_of(wb)) & 1) != 0;
        bool b_light = ((file_of(bb_sq) + rank_of(bb_sq)) & 1) != 0;
        return w_light == b_light;
    }
    return false;
}

}  // namespace nnue_chess

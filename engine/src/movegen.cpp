#include "movegen.hpp"

namespace nnue_chess {

namespace {

inline void push_move(Move*& out, Move* end, Move m) {
    if (out < end) *out++ = m;
}

inline void add_promotions(Move*& out, Move* end, Square from, Square to, bool is_cap) {
    if (is_cap) {
        push_move(out, end, make_move(from, to, FLAG_CAP_PROMO_Q));
        push_move(out, end, make_move(from, to, FLAG_CAP_PROMO_R));
        push_move(out, end, make_move(from, to, FLAG_CAP_PROMO_B));
        push_move(out, end, make_move(from, to, FLAG_CAP_PROMO_N));
    } else {
        push_move(out, end, make_move(from, to, FLAG_PROMO_Q));
        push_move(out, end, make_move(from, to, FLAG_PROMO_R));
        push_move(out, end, make_move(from, to, FLAG_PROMO_B));
        push_move(out, end, make_move(from, to, FLAG_PROMO_N));
    }
}

}  // namespace

int generate_pseudo_legal(const Position& pos, Move* list, bool captures_only) {
    Move* out = list;
    Move* end = list + MAX_MOVES;
    Color us = pos.side_to_move();
    Color them = ~us;
    Bitboard own = pos.pieces(us);
    Bitboard enemy = pos.pieces(them);
    Bitboard occ = own | enemy;
    Bitboard empty = ~occ;

    // 1. Pawns
    Bitboard pawns = pos.pieces(us, PAWN);
    if (us == WHITE) {
        Bitboard promo_pawns = pawns & RANK_7;
        Bitboard normal_pawns = pawns & ~RANK_7;

        Bitboard push1 = (normal_pawns << 8) & empty;
        if (!captures_only) {
            Bitboard b = push1;
            while (b) {
                Square to = pop_lsb(b);
                push_move(out, end, make_move(static_cast<Square>(to - 8), to, FLAG_QUIET));
            }
            Bitboard push2 = ((push1 & (RANK_2 << 8)) << 8) & empty;
            while (push2) {
                Square to = pop_lsb(push2);
                push_move(out, end, make_move(static_cast<Square>(to - 16), to, FLAG_DOUBLE_PUSH));
            }
        }
        Bitboard promo_push = (promo_pawns << 8) & empty;
        while (promo_push) {
            Square to = pop_lsb(promo_push);
            if (captures_only) {
                push_move(out, end, make_move(static_cast<Square>(to - 8), to, FLAG_PROMO_Q));
            } else {
                add_promotions(out, end, static_cast<Square>(to - 8), to, false);
            }
        }

        Bitboard cap_l = ((normal_pawns & ~FILE_A) << 7) & enemy;
        while (cap_l) {
            Square to = pop_lsb(cap_l);
            push_move(out, end, make_move(static_cast<Square>(to - 7), to, FLAG_CAPTURE));
        }
        Bitboard cap_r = ((normal_pawns & ~FILE_H) << 9) & enemy;
        while (cap_r) {
            Square to = pop_lsb(cap_r);
            push_move(out, end, make_move(static_cast<Square>(to - 9), to, FLAG_CAPTURE));
        }
        Bitboard pcap_l = ((promo_pawns & ~FILE_A) << 7) & enemy;
        while (pcap_l) {
            Square to = pop_lsb(pcap_l);
            add_promotions(out, end, static_cast<Square>(to - 7), to, true);
        }
        Bitboard pcap_r = ((promo_pawns & ~FILE_H) << 9) & enemy;
        while (pcap_r) {
            Square to = pop_lsb(pcap_r);
            add_promotions(out, end, static_cast<Square>(to - 9), to, true);
        }

        if (pos.ep_square() != NO_SQ) {
            Bitboard ep_attackers = bb::pawn_attacks(BLACK, pos.ep_square()) & normal_pawns;
            while (ep_attackers) {
                Square from = pop_lsb(ep_attackers);
                push_move(out, end, make_move(from, pos.ep_square(), FLAG_EP));
            }
        }
    } else {
        Bitboard promo_pawns = pawns & RANK_2;
        Bitboard normal_pawns = pawns & ~RANK_2;

        Bitboard push1 = (normal_pawns >> 8) & empty;
        if (!captures_only) {
            Bitboard b = push1;
            while (b) {
                Square to = pop_lsb(b);
                push_move(out, end, make_move(static_cast<Square>(to + 8), to, FLAG_QUIET));
            }
            Bitboard push2 = ((push1 & (RANK_7 >> 8)) >> 8) & empty;
            while (push2) {
                Square to = pop_lsb(push2);
                push_move(out, end, make_move(static_cast<Square>(to + 16), to, FLAG_DOUBLE_PUSH));
            }
        }
        Bitboard promo_push = (promo_pawns >> 8) & empty;
        while (promo_push) {
            Square to = pop_lsb(promo_push);
            if (captures_only) {
                push_move(out, end, make_move(static_cast<Square>(to + 8), to, FLAG_PROMO_Q));
            } else {
                add_promotions(out, end, static_cast<Square>(to + 8), to, false);
            }
        }

        Bitboard cap_l = ((normal_pawns & ~FILE_H) >> 7) & enemy;
        while (cap_l) {
            Square to = pop_lsb(cap_l);
            push_move(out, end, make_move(static_cast<Square>(to + 7), to, FLAG_CAPTURE));
        }
        Bitboard cap_r = ((normal_pawns & ~FILE_A) >> 9) & enemy;
        while (cap_r) {
            Square to = pop_lsb(cap_r);
            push_move(out, end, make_move(static_cast<Square>(to + 9), to, FLAG_CAPTURE));
        }
        Bitboard pcap_l = ((promo_pawns & ~FILE_H) >> 7) & enemy;
        while (pcap_l) {
            Square to = pop_lsb(pcap_l);
            add_promotions(out, end, static_cast<Square>(to + 7), to, true);
        }
        Bitboard pcap_r = ((promo_pawns & ~FILE_A) >> 9) & enemy;
        while (pcap_r) {
            Square to = pop_lsb(pcap_r);
            add_promotions(out, end, static_cast<Square>(to + 9), to, true);
        }

        if (pos.ep_square() != NO_SQ) {
            Bitboard ep_attackers = bb::pawn_attacks(WHITE, pos.ep_square()) & normal_pawns;
            while (ep_attackers) {
                Square from = pop_lsb(ep_attackers);
                push_move(out, end, make_move(from, pos.ep_square(), FLAG_EP));
            }
        }
    }

    Bitboard target = captures_only ? enemy : ~own;

    // 2. Knights
    Bitboard knights = pos.pieces(us, KNIGHT);
    while (knights) {
        Square from = pop_lsb(knights);
        Bitboard att = bb::knight_attacks(from) & target;
        while (att) {
            Square to = pop_lsb(att);
            push_move(out, end, make_move(from, to, (enemy & sq_bb(to)) ? FLAG_CAPTURE : FLAG_QUIET));
        }
    }

    // 3. Bishops
    Bitboard bishops = pos.pieces(us, BISHOP);
    while (bishops) {
        Square from = pop_lsb(bishops);
        Bitboard att = bb::bishop_attacks(from, occ) & target;
        while (att) {
            Square to = pop_lsb(att);
            push_move(out, end, make_move(from, to, (enemy & sq_bb(to)) ? FLAG_CAPTURE : FLAG_QUIET));
        }
    }

    // 4. Rooks
    Bitboard rooks = pos.pieces(us, ROOK);
    while (rooks) {
        Square from = pop_lsb(rooks);
        Bitboard att = bb::rook_attacks(from, occ) & target;
        while (att) {
            Square to = pop_lsb(att);
            push_move(out, end, make_move(from, to, (enemy & sq_bb(to)) ? FLAG_CAPTURE : FLAG_QUIET));
        }
    }

    // 5. Queens
    Bitboard queens = pos.pieces(us, QUEEN);
    while (queens) {
        Square from = pop_lsb(queens);
        Bitboard att = bb::queen_attacks(from, occ) & target;
        while (att) {
            Square to = pop_lsb(att);
            push_move(out, end, make_move(from, to, (enemy & sq_bb(to)) ? FLAG_CAPTURE : FLAG_QUIET));
        }
    }

    // 6. King
    Square ksq = pos.king_sq(us);
    Bitboard katt = bb::king_attacks(ksq) & target;
    while (katt) {
        Square to = pop_lsb(katt);
        push_move(out, end, make_move(ksq, to, (enemy & sq_bb(to)) ? FLAG_CAPTURE : FLAG_QUIET));
    }

    // 7. Castling (checks empty path + non-attacked squares)
    if (!captures_only) {
        uint8_t cr = pos.castling_rights();
        if (us == WHITE) {
            if ((cr & WK_CASTLE) && !(occ & ((1ULL << 5) | (1ULL << 6))) &&
                !pos.is_square_attacked(4, BLACK) &&
                !pos.is_square_attacked(5, BLACK) &&
                !pos.is_square_attacked(6, BLACK)) {
                push_move(out, end, make_move(4, 6, FLAG_KCASTLE));
            }
            if ((cr & WQ_CASTLE) && !(occ & ((1ULL << 1) | (1ULL << 2) | (1ULL << 3))) &&
                !pos.is_square_attacked(4, BLACK) &&
                !pos.is_square_attacked(3, BLACK) &&
                !pos.is_square_attacked(2, BLACK)) {
                push_move(out, end, make_move(4, 2, FLAG_QCASTLE));
            }
        } else {
            if ((cr & BK_CASTLE) && !(occ & ((1ULL << 61) | (1ULL << 62))) &&
                !pos.is_square_attacked(60, WHITE) &&
                !pos.is_square_attacked(61, WHITE) &&
                !pos.is_square_attacked(62, WHITE)) {
                push_move(out, end, make_move(60, 62, FLAG_KCASTLE));
            }
            if ((cr & BQ_CASTLE) && !(occ & ((1ULL << 57) | (1ULL << 58) | (1ULL << 59))) &&
                !pos.is_square_attacked(60, WHITE) &&
                !pos.is_square_attacked(59, WHITE) &&
                !pos.is_square_attacked(58, WHITE)) {
                push_move(out, end, make_move(60, 58, FLAG_QCASTLE));
            }
        }
    }

    return static_cast<int>(out - list);
}

int generate_captures(const Position& pos, Move* list, bool include_underpromos) {
    Move* out = list;
    Move* end = list + MAX_MOVES;
    Color us = pos.side_to_move();
    Color them = ~us;
    Bitboard own = pos.pieces(us);
    Bitboard enemy = pos.pieces(them);
    Bitboard occ = own | enemy;
    Bitboard empty = ~occ;

    Bitboard pawns = pos.pieces(us, PAWN);
    if (us == WHITE) {
        Bitboard promo_pawns = pawns & RANK_7;
        Bitboard normal_pawns = pawns & ~RANK_7;

        Bitboard promo_push = (promo_pawns << 8) & empty;
        while (promo_push) {
            Square to = pop_lsb(promo_push);
            if (include_underpromos) {
                add_promotions(out, end, static_cast<Square>(to - 8), to, false);
            } else {
                push_move(out, end, make_move(static_cast<Square>(to - 8), to, FLAG_PROMO_Q));
            }
        }
        Bitboard cap_l = ((normal_pawns & ~FILE_A) << 7) & enemy;
        while (cap_l) {
            Square to = pop_lsb(cap_l);
            push_move(out, end, make_move(static_cast<Square>(to - 7), to, FLAG_CAPTURE));
        }
        Bitboard cap_r = ((normal_pawns & ~FILE_H) << 9) & enemy;
        while (cap_r) {
            Square to = pop_lsb(cap_r);
            push_move(out, end, make_move(static_cast<Square>(to - 9), to, FLAG_CAPTURE));
        }
        Bitboard pcap_l = ((promo_pawns & ~FILE_A) << 7) & enemy;
        while (pcap_l) {
            Square to = pop_lsb(pcap_l);
            add_promotions(out, end, static_cast<Square>(to - 7), to, true);
        }
        Bitboard pcap_r = ((promo_pawns & ~FILE_H) << 9) & enemy;
        while (pcap_r) {
            Square to = pop_lsb(pcap_r);
            add_promotions(out, end, static_cast<Square>(to - 9), to, true);
        }
        if (pos.ep_square() != NO_SQ) {
            Bitboard ep_attackers = bb::pawn_attacks(BLACK, pos.ep_square()) & normal_pawns;
            while (ep_attackers) {
                Square from = pop_lsb(ep_attackers);
                push_move(out, end, make_move(from, pos.ep_square(), FLAG_EP));
            }
        }
    } else {
        Bitboard promo_pawns = pawns & RANK_2;
        Bitboard normal_pawns = pawns & ~RANK_2;

        Bitboard promo_push = (promo_pawns >> 8) & empty;
        while (promo_push) {
            Square to = pop_lsb(promo_push);
            if (include_underpromos) {
                add_promotions(out, end, static_cast<Square>(to + 8), to, false);
            } else {
                push_move(out, end, make_move(static_cast<Square>(to + 8), to, FLAG_PROMO_Q));
            }
        }
        Bitboard cap_l = ((normal_pawns & ~FILE_H) >> 7) & enemy;
        while (cap_l) {
            Square to = pop_lsb(cap_l);
            push_move(out, end, make_move(static_cast<Square>(to + 7), to, FLAG_CAPTURE));
        }
        Bitboard cap_r = ((normal_pawns & ~FILE_A) >> 9) & enemy;
        while (cap_r) {
            Square to = pop_lsb(cap_r);
            push_move(out, end, make_move(static_cast<Square>(to + 9), to, FLAG_CAPTURE));
        }
        Bitboard pcap_l = ((promo_pawns & ~FILE_H) >> 7) & enemy;
        while (pcap_l) {
            Square to = pop_lsb(pcap_l);
            add_promotions(out, end, static_cast<Square>(to + 7), to, true);
        }
        Bitboard pcap_r = ((promo_pawns & ~FILE_A) >> 9) & enemy;
        while (pcap_r) {
            Square to = pop_lsb(pcap_r);
            add_promotions(out, end, static_cast<Square>(to + 9), to, true);
        }
        if (pos.ep_square() != NO_SQ) {
            Bitboard ep_attackers = bb::pawn_attacks(WHITE, pos.ep_square()) & normal_pawns;
            while (ep_attackers) {
                Square from = pop_lsb(ep_attackers);
                push_move(out, end, make_move(from, pos.ep_square(), FLAG_EP));
            }
        }
    }

    Bitboard knights = pos.pieces(us, KNIGHT);
    while (knights) {
        Square from = pop_lsb(knights);
        Bitboard att = bb::knight_attacks(from) & enemy;
        while (att) push_move(out, end, make_move(from, pop_lsb(att), FLAG_CAPTURE));
    }
    Bitboard bishops = pos.pieces(us, BISHOP);
    while (bishops) {
        Square from = pop_lsb(bishops);
        Bitboard att = bb::bishop_attacks(from, occ) & enemy;
        while (att) push_move(out, end, make_move(from, pop_lsb(att), FLAG_CAPTURE));
    }
    Bitboard rooks = pos.pieces(us, ROOK);
    while (rooks) {
        Square from = pop_lsb(rooks);
        Bitboard att = bb::rook_attacks(from, occ) & enemy;
        while (att) push_move(out, end, make_move(from, pop_lsb(att), FLAG_CAPTURE));
    }
    Bitboard queens = pos.pieces(us, QUEEN);
    while (queens) {
        Square from = pop_lsb(queens);
        Bitboard att = bb::queen_attacks(from, occ) & enemy;
        while (att) push_move(out, end, make_move(from, pop_lsb(att), FLAG_CAPTURE));
    }
    Square ksq = pos.king_sq(us);
    Bitboard katt = bb::king_attacks(ksq) & enemy;
    while (katt) push_move(out, end, make_move(ksq, pop_lsb(katt), FLAG_CAPTURE));

    return static_cast<int>(out - list);
}

int generate_quiets(const Position& pos, Move* list) {
    Move* out = list;
    Move* end = list + MAX_MOVES;
    Color us = pos.side_to_move();
    Bitboard own = pos.pieces(us);
    Bitboard occ = own | pos.pieces(~us);
    Bitboard empty = ~occ;

    Bitboard pawns = pos.pieces(us, PAWN);
    if (us == WHITE) {
        Bitboard normal_pawns = pawns & ~RANK_7;
        Bitboard push1 = (normal_pawns << 8) & empty;
        Bitboard b = push1;
        while (b) {
            Square to = pop_lsb(b);
            push_move(out, end, make_move(static_cast<Square>(to - 8), to, FLAG_QUIET));
        }
        Bitboard push2 = ((push1 & (RANK_2 << 8)) << 8) & empty;
        while (push2) {
            Square to = pop_lsb(push2);
            push_move(out, end, make_move(static_cast<Square>(to - 16), to, FLAG_DOUBLE_PUSH));
        }
    } else {
        Bitboard normal_pawns = pawns & ~RANK_2;
        Bitboard push1 = (normal_pawns >> 8) & empty;
        Bitboard b = push1;
        while (b) {
            Square to = pop_lsb(b);
            push_move(out, end, make_move(static_cast<Square>(to + 8), to, FLAG_QUIET));
        }
        Bitboard push2 = ((push1 & (RANK_7 >> 8)) >> 8) & empty;
        while (push2) {
            Square to = pop_lsb(push2);
            push_move(out, end, make_move(static_cast<Square>(to + 16), to, FLAG_DOUBLE_PUSH));
        }
    }

    Bitboard knights = pos.pieces(us, KNIGHT);
    while (knights) {
        Square from = pop_lsb(knights);
        Bitboard att = bb::knight_attacks(from) & empty;
        while (att) push_move(out, end, make_move(from, pop_lsb(att), FLAG_QUIET));
    }
    Bitboard bishops = pos.pieces(us, BISHOP);
    while (bishops) {
        Square from = pop_lsb(bishops);
        Bitboard att = bb::bishop_attacks(from, occ) & empty;
        while (att) push_move(out, end, make_move(from, pop_lsb(att), FLAG_QUIET));
    }
    Bitboard rooks = pos.pieces(us, ROOK);
    while (rooks) {
        Square from = pop_lsb(rooks);
        Bitboard att = bb::rook_attacks(from, occ) & empty;
        while (att) push_move(out, end, make_move(from, pop_lsb(att), FLAG_QUIET));
    }
    Bitboard queens = pos.pieces(us, QUEEN);
    while (queens) {
        Square from = pop_lsb(queens);
        Bitboard att = bb::queen_attacks(from, occ) & empty;
        while (att) push_move(out, end, make_move(from, pop_lsb(att), FLAG_QUIET));
    }
    Square ksq = pos.king_sq(us);
    Bitboard katt = bb::king_attacks(ksq) & empty;
    while (katt) push_move(out, end, make_move(ksq, pop_lsb(katt), FLAG_QUIET));

    uint8_t cr = pos.castling_rights();
    if (us == WHITE) {
        if ((cr & WK_CASTLE) && !(occ & ((1ULL << 5) | (1ULL << 6))) &&
            !pos.is_square_attacked(4, BLACK) && !pos.is_square_attacked(5, BLACK) &&
            !pos.is_square_attacked(6, BLACK)) {
            push_move(out, end, make_move(4, 6, FLAG_KCASTLE));
        }
        if ((cr & WQ_CASTLE) && !(occ & ((1ULL << 1) | (1ULL << 2) | (1ULL << 3))) &&
            !pos.is_square_attacked(4, BLACK) && !pos.is_square_attacked(3, BLACK) &&
            !pos.is_square_attacked(2, BLACK)) {
            push_move(out, end, make_move(4, 2, FLAG_QCASTLE));
        }
    } else {
        if ((cr & BK_CASTLE) && !(occ & ((1ULL << 61) | (1ULL << 62))) &&
            !pos.is_square_attacked(60, WHITE) && !pos.is_square_attacked(61, WHITE) &&
            !pos.is_square_attacked(62, WHITE)) {
            push_move(out, end, make_move(60, 62, FLAG_KCASTLE));
        }
        if ((cr & BQ_CASTLE) && !(occ & ((1ULL << 57) | (1ULL << 58) | (1ULL << 59))) &&
            !pos.is_square_attacked(60, WHITE) && !pos.is_square_attacked(59, WHITE) &&
            !pos.is_square_attacked(58, WHITE)) {
            push_move(out, end, make_move(60, 58, FLAG_QCASTLE));
        }
    }

    return static_cast<int>(out - list);
}

int generate_legal(Position& pos, Move* list, bool captures_only) {
    Move pseudo[MAX_MOVES];
    int n = generate_pseudo_legal(pos, pseudo, captures_only);
    int legal = 0;
    Color us = pos.side_to_move();
    for (int i = 0; i < n; ++i) {
        pos.make_move(pseudo[i]);
        if (!pos.in_check(us)) {
            list[legal++] = pseudo[i];
        }
        pos.unmake_move();
    }
    return legal;
}

Move parse_uci_move(Position& pos, std::string_view uci) {
    if (uci.size() < 4 || uci.size() > 5) return MOVE_NONE;
    Move legal[MAX_MOVES];
    int n = generate_legal(pos, legal, false);
    for (int i = 0; i < n; ++i) {
        if (move_to_uci(legal[i]) == uci) {
            return legal[i];
        }
    }
    return MOVE_NONE;
}

uint64_t perft(Position& pos, int depth) {
    if (depth <= 0) return 1;
    Move legal[MAX_MOVES];
    int n = generate_legal(pos, legal, false);
    if (depth == 1) return static_cast<uint64_t>(n);
    uint64_t nodes = 0;
    for (int i = 0; i < n; ++i) {
        pos.make_move(legal[i]);
        nodes += perft(pos, depth - 1);
        pos.unmake_move();
    }
    return nodes;
}

}  // namespace nnue_chess

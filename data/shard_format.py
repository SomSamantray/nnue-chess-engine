"""Compact 32-byte binary WDL shard format (.wbin) for NNUE training.

Record layout (32 bytes, little-endian):
  - occ      : uint64  (8B)  bitboard of occupied squares (a1=0 .. h8=63)
  - pieces   : uint8[16] (16B) 4-bit piece codes (0..5=W P..K, 6..11=B P..K)
               packed low-nibble first in ascending bit order of `occ`
  - score    : int16   (2B)  centipawn eval from side-to-move's perspective
  - result   : uint8   (1B)  game result from side-to-move's perspective (0=loss, 1=draw, 2=win)
  - stm      : uint8   (1B)  0=WHITE, 1=BLACK
  - reserved : uint8[4] (4B) zero padding
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

RECORD_SIZE = 32
RECORD_STRUCT = struct.Struct("<Q16shBB4s")
assert RECORD_STRUCT.size == RECORD_SIZE

PIECE_CHAR_TO_CODE = {
    "P": 0, "N": 1, "B": 2, "R": 3, "Q": 4, "K": 5,
    "p": 6, "n": 7, "b": 8, "r": 9, "q": 10, "k": 11,
}
CODE_TO_PIECE_CHAR = "PNBRQKpnbrqk"

WBIN_DTYPE = np.dtype([
    ("occ", "<u8"),
    ("pieces", "u1", (16,)),
    ("score", "<i2"),
    ("result", "u1"),
    ("stm", "u1"),
    ("reserved", "u1", (4,)),
])
assert WBIN_DTYPE.itemsize == RECORD_SIZE


@dataclass(frozen=True)
class PositionRecord:
    occ: int
    pieces: List[Tuple[int, int]]  # list of (square 0..63, piece_code 0..11)
    score: int  # centipawns from side-to-move perspective
    result: int  # 0=loss, 1=draw, 2=win from side-to-move perspective
    stm: int  # 0=WHITE, 1=BLACK


NNUE_V2_KING_BUCKETS = 8
NNUE_V2_OUTPUT_BUCKETS = 8
NNUE_V2_KING_BUCKET_MAP = np.array(
    [
        0, 1, 2, 3, 3, 2, 1, 0,
        4, 4, 5, 5, 5, 5, 4, 4,
        6, 6, 6, 6, 6, 6, 6, 6,
        6, 6, 6, 6, 6, 6, 6, 6,
        7, 7, 7, 7, 7, 7, 7, 7,
        7, 7, 7, 7, 7, 7, 7, 7,
        7, 7, 7, 7, 7, 7, 7, 7,
        7, 7, 7, 7, 7, 7, 7, 7,
    ],
    dtype=np.int64,
)


def nnue_feature_index(perspective: int, piece_code: int, sq: int) -> int:
    """Must match C++ `nnue_feature_index` bit-for-bit."""
    pc = 0 if piece_code < 6 else 1
    pt = piece_code % 6
    s = sq if perspective == 0 else (sq ^ 56)
    color_offset = 0 if pc == perspective else 384
    return color_offset + pt * 64 + s


def nnue_v2_king_bucket(perspective: int, king_sq: int) -> int:
    oriented = king_sq if perspective == 0 else (king_sq ^ 56)
    return int(NNUE_V2_KING_BUCKET_MAP[oriented])


def nnue_v2_king_mirror(king_sq: int) -> bool:
    return (king_sq & 7) >= 4


def nnue_v2_feature_index(
    perspective: int, piece_code: int, sq: int, king_bucket: int, h_mirror: bool
) -> int:
    """Must match C++ `nnue_v2_feature_index` bit-for-bit."""
    pc = 0 if piece_code < 6 else 1
    pt = piece_code % 6
    s = sq if perspective == 0 else (sq ^ 56)
    if h_mirror:
        s ^= 7
    color_offset = 0 if pc == perspective else 384
    return king_bucket * 768 + color_offset + pt * 64 + s


def nnue_output_bucket(piece_count: int, num_buckets: int = NNUE_V2_OUTPUT_BUCKETS) -> int:
    if num_buckets <= 1:
        return 0
    return max(0, min(num_buckets - 1, (piece_count - 2) // 4))


def parse_fen_pieces(fen: str) -> Tuple[List[Tuple[int, int]], int]:
    """Parse board piece list [(sq, piece_code)] and stm (0=W, 1=B) from a FEN."""
    parts = fen.strip().split()
    if len(parts) < 2:
        raise ValueError(f"Malformed FEN: {fen!r}")
    board_part, stm_part = parts[0], parts[1]
    if stm_part not in ("w", "b"):
        raise ValueError(f"Invalid side-to-move in FEN: {stm_part!r}")
    stm = 0 if stm_part == "w" else 1

    ranks = board_part.split("/")
    if len(ranks) != 8:
        raise ValueError(f"Expected 8 ranks in FEN, got {len(ranks)}")

    pieces: List[Tuple[int, int]] = []
    for r_idx, rank_str in enumerate(ranks):
        rank = 7 - r_idx
        file = 0
        for ch in rank_str:
            if "1" <= ch <= "8":
                file += int(ch)
            elif ch in PIECE_CHAR_TO_CODE:
                if file >= 8:
                    raise ValueError(f"Rank overflow in FEN: {rank_str!r}")
                sq = rank * 8 + file
                pieces.append((sq, PIECE_CHAR_TO_CODE[ch]))
                file += 1
            else:
                raise ValueError(f"Unknown FEN piece char: {ch!r}")
        if file != 8:
            raise ValueError(f"Incomplete rank in FEN: {rank_str!r}")

    if len(pieces) > 32:
        raise ValueError(f"Too many pieces ({len(pieces)} > 32)")

    pieces.sort(key=lambda x: x[0])
    return pieces, stm


def pack_record(
    pieces: List[Tuple[int, int]],
    stm: int,
    score: int,
    result: int,
) -> bytes:
    """Pack a single position into a 32-byte .wbin record."""
    if stm not in (0, 1):
        raise ValueError(f"Invalid stm: {stm}")
    if result not in (0, 1, 2):
        raise ValueError(f"Invalid WDL result: {result}")
    if len(pieces) > 32:
        raise ValueError(f"Too many pieces: {len(pieces)}")

    sorted_pieces = sorted(pieces, key=lambda x: x[0])
    occ = 0
    nibbles = bytearray(16)
    for idx, (sq, code) in enumerate(sorted_pieces):
        if not (0 <= sq < 64) or not (0 <= code < 12):
            raise ValueError(f"Invalid square/piece: ({sq}, {code})")
        if occ & (1 << sq):
            raise ValueError(f"Duplicate piece on square {sq}")
        occ |= 1 << sq
        if (idx & 1) == 0:
            nibbles[idx >> 1] |= code & 0x0F
        else:
            nibbles[idx >> 1] |= (code & 0x0F) << 4

    clamped_score = max(-30000, min(30000, int(score)))
    return RECORD_STRUCT.pack(occ, bytes(nibbles), clamped_score, result, stm, b"\x00\x00\x00\x00")


def pack_fen_record(fen: str, score: int, result: int) -> bytes:
    pieces, stm = parse_fen_pieces(fen)
    return pack_record(pieces, stm, score, result)


def unpack_record(raw: bytes) -> PositionRecord:
    if len(raw) != RECORD_SIZE:
        raise ValueError(f"Expected {RECORD_SIZE} bytes, got {len(raw)}")
    occ, nibbles, score, result, stm, _ = RECORD_STRUCT.unpack(raw)
    pieces: List[Tuple[int, int]] = []
    bb = occ
    idx = 0
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        byte = nibbles[idx >> 1]
        code = (byte & 0x0F) if (idx & 1) == 0 else ((byte >> 4) & 0x0F)
        if code >= 12:
            raise ValueError(f"Invalid piece code {code} in record")
        pieces.append((sq, code))
        bb ^= lsb
        idx += 1
    return PositionRecord(occ=occ, pieces=pieces, score=score, result=result, stm=stm)


def decode_batch_features(records: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decode a numpy structured array of WBIN_DTYPE into flat EmbeddingBag inputs.

    Returns:
      us_indices   : int64 1D array of STM-perspective active features
      them_indices : int64 1D array of NSTM-perspective active features
      offsets      : int64 1D array of length B (start offset per position)
      scores       : float32 1D array of length B (STM centipawns)
      results      : float32 1D array of length B (0.0, 0.5, 1.0)
    """
    n = len(records)
    if n == 0:
        empty_i64 = np.empty(0, dtype=np.int64)
        empty_f32 = np.empty(0, dtype=np.float32)
        return empty_i64, empty_i64, empty_i64, empty_f32, empty_f32

    # Unpack 64 occupancy bits (LSB=sq 0 .. MSB=sq 63) for the whole batch in C/NumPy.
    occ_bytes = np.ascontiguousarray(records["occ"]).view(np.uint8).reshape(n, 8)
    bits = np.unpackbits(occ_bytes, axis=1, bitorder="little")  # [N, 64]
    counts = bits.sum(axis=1, dtype=np.int64)  # [N]
    total = int(counts.sum())

    offsets = np.empty(n, dtype=np.int64)
    offsets[0] = 0
    if n > 1:
        np.cumsum(counts[:-1], out=offsets[1:])

    row_ids, squares = np.nonzero(bits)  # sorted by (row, square ascending)

    # Extract 32 piece nibbles per row [N, 32]
    pbytes = records["pieces"]  # [N, 16]
    nibbles = np.empty((n, 32), dtype=np.uint8)
    nibbles[:, 0::2] = pbytes & 0x0F
    nibbles[:, 1::2] = (pbytes >> 4) & 0x0F

    # Within-row piece index for each active square
    within_idx = np.arange(total, dtype=np.int64) - np.repeat(offsets, counts)
    piece_codes = nibbles[row_ids, within_idx].astype(np.int64)

    stm_per_piece = np.repeat(records["stm"].astype(np.int64), counts)
    pc = (piece_codes >= 6).astype(np.int64)
    pt = piece_codes % 6

    # STM ("us") perspective
    us_sq = np.where(stm_per_piece == 0, squares, squares ^ 56)
    us_color_off = np.where(pc == stm_per_piece, 0, 384)
    us_indices = us_color_off + pt * 64 + us_sq

    # NSTM ("them") perspective
    them_persp = 1 - stm_per_piece
    them_sq = np.where(them_persp == 0, squares, squares ^ 56)
    them_color_off = np.where(pc == them_persp, 0, 384)
    them_indices = them_color_off + pt * 64 + them_sq

    scores = records["score"].astype(np.float32)
    results = records["result"].astype(np.float32) * 0.5
    return us_indices, them_indices, offsets, scores, results


def decode_batch_features_v2(
    records: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decode WBIN_DTYPE records into NNUEV2 (King Buckets + H-Mirror + Output Buckets) inputs."""
    n = len(records)
    if n == 0:
        empty_i64 = np.empty(0, dtype=np.int64)
        empty_f32 = np.empty(0, dtype=np.float32)
        return empty_i64, empty_i64, empty_i64, empty_i64, empty_f32, empty_f32

    occ_bytes = np.ascontiguousarray(records["occ"]).view(np.uint8).reshape(n, 8)
    bits = np.unpackbits(occ_bytes, axis=1, bitorder="little")
    counts = bits.sum(axis=1, dtype=np.int64)
    total = int(counts.sum())

    offsets = np.empty(n, dtype=np.int64)
    offsets[0] = 0
    if n > 1:
        np.cumsum(counts[:-1], out=offsets[1:])

    row_ids, squares = np.nonzero(bits)

    pbytes = records["pieces"]
    nibbles = np.empty((n, 32), dtype=np.uint8)
    nibbles[:, 0::2] = pbytes & 0x0F
    nibbles[:, 1::2] = (pbytes >> 4) & 0x0F

    within_idx = np.arange(total, dtype=np.int64) - np.repeat(offsets, counts)
    piece_codes = nibbles[row_ids, within_idx].astype(np.int64)

    # Locate white king (code 5) and black king (code 11) per row
    wk_sq = np.zeros(n, dtype=np.int64)
    bk_sq = np.zeros(n, dtype=np.int64)
    wk_mask = piece_codes == 5
    bk_mask = piece_codes == 11
    wk_sq[row_ids[wk_mask]] = squares[wk_mask]
    bk_sq[row_ids[bk_mask]] = squares[bk_mask]

    stm_row = records["stm"].astype(np.int64)
    us_ksq_row = np.where(stm_row == 0, wk_sq, bk_sq)
    th_ksq_row = np.where(stm_row == 0, bk_sq, wk_sq)

    us_oriented_k = np.where(stm_row == 0, us_ksq_row, us_ksq_row ^ 56)
    th_oriented_k = np.where(stm_row == 0, th_ksq_row ^ 56, th_ksq_row)

    us_bucket_piece = np.repeat(NNUE_V2_KING_BUCKET_MAP[us_oriented_k], counts)
    th_bucket_piece = np.repeat(NNUE_V2_KING_BUCKET_MAP[th_oriented_k], counts)
    us_mirror_piece = np.repeat((us_ksq_row & 7) >= 4, counts)
    th_mirror_piece = np.repeat((th_ksq_row & 7) >= 4, counts)

    stm_per_piece = np.repeat(stm_row, counts)
    pc = (piece_codes >= 6).astype(np.int64)
    pt = piece_codes % 6

    us_sq = np.where(stm_per_piece == 0, squares, squares ^ 56)
    us_sq = np.where(us_mirror_piece, us_sq ^ 7, us_sq)
    us_color_off = np.where(pc == stm_per_piece, 0, 384)
    us_indices = us_bucket_piece * 768 + us_color_off + pt * 64 + us_sq

    them_persp = 1 - stm_per_piece
    them_sq = np.where(them_persp == 0, squares, squares ^ 56)
    them_sq = np.where(th_mirror_piece, them_sq ^ 7, them_sq)
    them_color_off = np.where(pc == them_persp, 0, 384)
    them_indices = th_bucket_piece * 768 + them_color_off + pt * 64 + them_sq

    out_buckets = np.clip((counts - 2) // 4, 0, NNUE_V2_OUTPUT_BUCKETS - 1).astype(np.int64)
    scores = records["score"].astype(np.float32)
    results = records["result"].astype(np.float32) * 0.5
    return us_indices, them_indices, offsets, out_buckets, scores, results

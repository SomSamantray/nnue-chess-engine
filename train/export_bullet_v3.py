"""Convert jw1912/bullet quantised.bin exports into CRC32-verified NNUEV3 .nnue files.

Also provides a pure-Python bit-exact NNUEV3 reference evaluator (16 king buckets,
horizontal mirroring, Pairwise CReLU, 8 material output buckets) to verify 0-cp
parity against the C++ engine's AVX2 / ARM NEON inference.
"""

from __future__ import annotations

import argparse
import struct
import zlib
from pathlib import Path
from typing import List, Tuple

MAGIC_V3 = b"NNUEV3\x00\x00"
NNUE_V3_VERSION = 3
NNUE_INPUT_SIZE = 768
NNUE_V3_KING_BUCKETS = 16
NNUE_V3_HIDDEN_SIZE = 1024
NNUE_V3_OUTPUT_BUCKETS = 8
NNUE_QA = 255
NNUE_QB = 64
NNUE_SCALE = 400

KING_BUCKET_MAP_V3 = (
    0, 1, 2, 3, 3, 2, 1, 0,
    4, 5, 6, 7, 7, 6, 5, 4,
    8, 9, 10, 11, 11, 10, 9, 8,
    8, 9, 10, 11, 11, 10, 9, 8,
    12, 12, 13, 13, 13, 13, 12, 12,
    12, 12, 13, 13, 13, 13, 12, 12,
    14, 14, 15, 15, 15, 15, 14, 14,
    14, 14, 15, 15, 15, 15, 14, 14,
)

HEADER_FMT = "<8s9I"  # 8 + 36 = 44 bytes


def expected_payload_bytes(
    king_buckets: int = NNUE_V3_KING_BUCKETS,
    hidden_size: int = NNUE_V3_HIDDEN_SIZE,
    output_buckets: int = NNUE_V3_OUTPUT_BUCKETS,
) -> int:
    ft_w = king_buckets * NNUE_INPUT_SIZE * hidden_size
    ft_b = hidden_size
    out_w = output_buckets * hidden_size  # pairwise: 2 * (hidden_size // 2)
    out_b = output_buckets
    return (ft_w + ft_b + out_w) * 2 + out_b * 4


def pack_nnue_v3_from_quantised(
    raw_quantised: bytes,
    *,
    king_buckets: int = NNUE_V3_KING_BUCKETS,
    hidden_size: int = NNUE_V3_HIDDEN_SIZE,
    output_buckets: int = NNUE_V3_OUTPUT_BUCKETS,
    l1b_is_i16: bool = False,
) -> bytes:
    """Wrap raw bullet quantised.bin bytes in a 44-byte NNUEV3 header + CRC32."""
    ft_w = king_buckets * NNUE_INPUT_SIZE * hidden_size
    ft_b = hidden_size
    out_w = output_buckets * hidden_size
    i16_bytes = (ft_w + ft_b + out_w) * 2
    in_out_b_bytes = output_buckets * (2 if l1b_is_i16 else 4)
    in_needed = i16_bytes + in_out_b_bytes

    if len(raw_quantised) < in_needed:
        raise ValueError(
            f"quantised.bin too small: expected at least {in_needed} bytes, got {len(raw_quantised)}"
        )
    trailing = raw_quantised[in_needed:]
    valid_zero_pad = all(b == 0 for b in trailing)
    bullet_pattern = (b"bullet" * ((len(trailing) // 6) + 2))[: len(trailing)]
    valid_bullet_pad = trailing == bullet_pattern
    if len(trailing) > 64 or not (valid_zero_pad or valid_bullet_pad):
        raise ValueError(
            f"Unexpected trailing padding ({len(trailing)} bytes) in quantised.bin"
        )

    if l1b_is_i16:
        biases = struct.unpack_from(f"<{output_buckets}h", raw_quantised, i16_bytes)
        out_b_raw = struct.pack(f"<{output_buckets}i", *biases)
        payload = raw_quantised[:i16_bytes] + out_b_raw
    else:
        payload = raw_quantised[:in_needed]

    if len(payload) != expected_payload_bytes(king_buckets, hidden_size, output_buckets):
        raise ValueError("Internal payload size mismatch")

    crc = zlib.crc32(payload) & 0xFFFFFFFF
    header = struct.pack(
        HEADER_FMT,
        MAGIC_V3,
        NNUE_V3_VERSION,
        NNUE_INPUT_SIZE,
        king_buckets,
        hidden_size,
        output_buckets,
        NNUE_QA,
        NNUE_QB,
        NNUE_SCALE,
        crc,
    )
    return header + payload


def _parse_fen_pieces(fen: str) -> Tuple[List[Tuple[int, int, int]], int]:
    """Return ([(color, piece_type, sq), ...], stm) from FEN (0=White, 1=Black)."""
    parts = fen.strip().split()
    board_part, stm_part = parts[0], parts[1]
    piece_map = {
        "P": (0, 0), "N": (0, 1), "B": (0, 2), "R": (0, 3), "Q": (0, 4), "K": (0, 5),
        "p": (1, 0), "n": (1, 1), "b": (1, 2), "r": (1, 3), "q": (1, 4), "k": (1, 5),
    }
    pieces: List[Tuple[int, int, int]] = []
    rank = 7
    file_idx = 0
    for ch in board_part:
        if ch == "/":
            rank -= 1
            file_idx = 0
        elif ch.isdigit():
            file_idx += int(ch)
        elif ch in piece_map:
            c, pt = piece_map[ch]
            pieces.append((c, pt, rank * 8 + file_idx))
            file_idx += 1
    stm = 0 if stm_part == "w" else 1
    return pieces, stm


def evaluate_nnue_v3_fen(nnue_bytes: bytes, fen: str) -> int:
    """Bit-exact Python reference evaluation matching engine/src/nnue.cpp NNUEV3."""
    magic, version, input_sz, kb, h, ob, qa, qb, scale, crc = struct.unpack_from(HEADER_FMT, nnue_bytes, 0)
    if magic != MAGIC_V3 or version != NNUE_V3_VERSION:
        raise ValueError("Not an NNUEV3 buffer")
    payload = nnue_bytes[44:]
    if (zlib.crc32(payload) & 0xFFFFFFFF) != crc:
        raise ValueError("CRC32 mismatch")

    ft_w_count = kb * input_sz * h
    out_w_count = ob * h
    ft_w = struct.unpack_from(f"<{ft_w_count}h", payload, 0)
    off = ft_w_count * 2
    ft_b = struct.unpack_from(f"<{h}h", payload, off)
    off += h * 2
    out_w = struct.unpack_from(f"<{out_w_count}h", payload, off)
    off += out_w_count * 2
    out_b = struct.unpack_from(f"<{ob}i", payload, off)

    pieces, stm = _parse_fen_pieces(fen)
    wk = next(sq for c, pt, sq in pieces if c == 0 and pt == 5)
    bk = next(sq for c, pt, sq in pieces if c == 1 and pt == 5)

    def build_acc(persp: int, king_sq: int) -> List[int]:
        oriented_k = king_sq if persp == 0 else (king_sq ^ 56)
        bucket = KING_BUCKET_MAP_V3[oriented_k]
        h_mirror = (king_sq & 7) >= 4
        acc = list(ft_b)
        for c, pt, sq in pieces:
            s = sq if persp == 0 else (sq ^ 56)
            if h_mirror:
                s ^= 7
            color_off = 0 if c == persp else 384
            f_idx = bucket * input_sz + color_off + pt * 64 + s
            base = f_idx * h
            for j in range(h):
                # Match int16_t wraparound semantics
                v = (acc[j] + ft_w[base + j]) & 0xFFFF
                if v >= 0x8000:
                    v -= 0x10000
                acc[j] = v
        return acc

    acc_w = build_acc(0, wk)
    acc_b = build_acc(1, bk)
    us = acc_w if stm == 0 else acc_b
    them = acc_b if stm == 0 else acc_w

    out_bucket = max(0, min(ob - 1, (len(pieces) - 2) // 4))
    half = h // 2
    w_base = out_bucket * h
    total_sum = 0
    for j in range(half):
        a_u = max(0, min(qa, us[j]))
        b_u = max(0, min(qa, us[j + half]))
        a_t = max(0, min(qa, them[j]))
        b_t = max(0, min(qa, them[j + half]))
        total_sum += (a_u * b_u) * out_w[w_base + j]
        total_sum += (a_t * b_t) * out_w[w_base + half + j]

    total = total_sum + out_b[out_bucket] * qa
    denom = qa * qa * qb
    # C++ truncating integer division toward zero
    num = total * scale
    return int(num / denom) if num >= 0 else -int((-num) / denom)


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert bullet quantised.bin to NNUEV3 .nnue")
    ap.add_argument("--input", type=Path, required=True, help="Path to bullet quantised.bin")
    ap.add_argument("--output", type=Path, required=True, help="Output .nnue path")
    ap.add_argument("--l1b-i16", action="store_true", help="Read l1b as int16 instead of int32")
    args = ap.parse_args()

    raw = args.input.read_bytes()
    nnue_bytes = pack_nnue_v3_from_quantised(raw, l1b_is_i16=args.l1b_i16)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(args.output.suffix + ".tmp")
    tmp.write_bytes(nnue_bytes)
    tmp.replace(args.output)
    print(f"Exported NNUEV3 ({len(nnue_bytes)} bytes) -> {args.output}")


if __name__ == "__main__":
    main()

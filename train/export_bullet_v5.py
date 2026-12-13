"""Convert jw1912/bullet NNUEV5 (32 king buckets) & Small NNUEV3 (H=128) exports to .nnue files.

Includes Stockfish-style FT pairwise-neuron activation permutation (0-cp mathematically exact)
to pack active neurons into dense 4-byte SDOT chunks and maximize zero-chunk skipping on ARM64.
"""

from __future__ import annotations

import argparse
import struct
import subprocess
import zlib
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np

from train.export_bullet_v4 import (
    BENCH_FENS,
    HEADER_FMT,
    NNUE_INPUT_SIZE,
    NNUE_QA,
    NNUE_SCALE,
    NNUE_V4_L1_SCALE,
    NNUE_V4_L2_SCALE,
    NNUE_V4_L2_SIZE,
    NNUE_V4_L3_SCALE,
    NNUE_V4_L3_SIZE,
    NNUE_V4_OUTPUT_BUCKETS,
    NNUE_V4_Q1,
    NNUE_V4_Q2,
    NNUE_V4_Q3,
    _c_div_trunc,
    _parse_fen_pieces,
)

MAGIC_V3 = b"NNUEV3\x00\x00"
MAGIC_V5 = b"NNUEV5\x00\x00"
NNUE_V3_VERSION = 3
NNUE_V5_VERSION = 5
NNUE_V3_KING_BUCKETS = 16
NNUE_V5_KING_BUCKETS = 32
NNUE_QB = 64
HEADER_V3_FMT = "<8s9I"  # 44 bytes

KING_BUCKET_MAP_V5 = (
     0,  1,  2,  3,  3,  2,  1,  0,
     4,  5,  6,  7,  7,  6,  5,  4,
     8,  9, 10, 11, 11, 10,  9,  8,
    12, 13, 14, 15, 15, 14, 13, 12,
    16, 17, 18, 19, 19, 18, 17, 16,
    20, 21, 22, 23, 23, 22, 21, 20,
    24, 25, 26, 27, 27, 26, 25, 24,
    28, 29, 30, 31, 31, 30, 29, 28,
)


def expected_v5_payload_bytes(
    king_buckets: int = NNUE_V5_KING_BUCKETS,
    hidden_size: int = 1024,
    l2_size: int = NNUE_V4_L2_SIZE,
    l3_size: int = NNUE_V4_L3_SIZE,
    output_buckets: int = NNUE_V4_OUTPUT_BUCKETS,
) -> int:
    ft_w = king_buckets * NNUE_INPUT_SIZE * hidden_size
    ft_b = hidden_size
    l1_w = output_buckets * hidden_size * l2_size
    l1_b = output_buckets * l2_size
    l2_w = output_buckets * l2_size * l3_size
    l2_b = output_buckets * l3_size
    l3_w = output_buckets * l3_size
    l3_b = output_buckets
    return (ft_w + ft_b) * 2 + (l1_w + l2_w + l3_w) + (l1_b + l2_b + l3_b) * 4


def _compute_ft_pair_permutation(
    ft_w: np.ndarray,
    ft_b: np.ndarray,
    fens: Iterable[str],
    king_buckets: int,
) -> np.ndarray:
    """Compute a descending activation-frequency permutation of the H/2 pairwise FT channels.

    Permuting channel i -> perm[i] simultaneously in both halves of the FT (i and i + H/2) and
    in both STM/NTM halves of L1 preserves the exact integer dot product bit-for-bit while
    clustering active neurons into dense 4-byte SDOT chunks and inactive neurons into zero chunks.
    """
    h = ft_b.shape[0]
    half = h // 2
    counts = np.zeros(half, dtype=np.int64)
    kmap = KING_BUCKET_MAP_V5 if king_buckets == 32 else None
    for fen in fens:
        pieces, _ = _parse_fen_pieces(fen)
        wk = next(sq for c, pt, sq in pieces if c == 0 and pt == 5)
        bk = next(sq for c, pt, sq in pieces if c == 1 and pt == 5)
        for persp, king_sq in ((0, wk), (1, bk)):
            oriented_k = king_sq if persp == 0 else (king_sq ^ 56)
            bucket = kmap[oriented_k] if kmap is not None else 0
            h_mirror = (king_sq & 7) >= 4
            acc = ft_b.astype(np.int32).copy()
            for c, pt, sq in pieces:
                s = sq if persp == 0 else (sq ^ 56)
                if h_mirror:
                    s ^= 7
                color_off = 0 if c == persp else 384
                f_idx = bucket * NNUE_INPUT_SIZE + color_off + pt * 64 + s
                acc = ((acc + ft_w[f_idx].astype(np.int32) + 32768) & 0xFFFF) - 32768
            a = np.clip(acc[:half], 0, NNUE_QA)
            b = np.clip(acc[half:], 0, NNUE_QA)
            act = (a * b) >> 9
            counts += (act > 0).astype(np.int64)
    # Sort descending by activation count (stable tiebreak on index)
    return np.argsort(-counts, kind="mergesort")


def pack_nnue_v5_from_bullet_raw(
    raw_bytes: bytes,
    *,
    king_buckets: int = NNUE_V5_KING_BUCKETS,
    hidden_size: int = 1024,
    l2_size: int = NNUE_V4_L2_SIZE,
    l3_size: int = NNUE_V4_L3_SIZE,
    output_buckets: int = NNUE_V4_OUTPUT_BUCKETS,
    permute_fens: Optional[Iterable[str]] = None,
) -> bytes:
    ft_w_n = king_buckets * NNUE_INPUT_SIZE * hidden_size
    ft_b_n = hidden_size
    l1_w_n = output_buckets * hidden_size * l2_size
    l1_b_n = output_buckets * l2_size
    l2_w_n = output_buckets * l2_size * l3_size
    l2_b_n = output_buckets * l3_size
    l3_w_n = output_buckets * l3_size
    l3_b_n = output_buckets

    ft_bytes = (ft_w_n + ft_b_n) * 2
    head_floats = l1_w_n + l1_b_n + l2_w_n + l2_b_n + l3_w_n + l3_b_n
    needed = ft_bytes + head_floats * 4

    if len(raw_bytes) < needed:
        raise ValueError(f"bullet raw export too small: expected >= {needed} bytes, got {len(raw_bytes)}")
    trailing = raw_bytes[needed:]
    valid_zero = all(b == 0 for b in trailing)
    bullet_pat = (b"bullet" * ((len(trailing) // 6) + 2))[: len(trailing)]
    if len(trailing) > 64 or not (valid_zero or trailing == bullet_pat):
        raise ValueError(f"Unexpected trailing padding ({len(trailing)} bytes) in bullet export")

    ft_w = np.frombuffer(raw_bytes, dtype="<i2", count=ft_w_n, offset=0).reshape(
        king_buckets * NNUE_INPUT_SIZE, hidden_size
    ).copy()
    ft_b = np.frombuffer(raw_bytes, dtype="<i2", count=ft_b_n, offset=ft_w_n * 2).copy()
    head = np.frombuffer(raw_bytes, dtype="<f4", count=head_floats, offset=ft_bytes)

    off = 0
    l1_w_f = head[off : off + l1_w_n].reshape(hidden_size, output_buckets, l2_size).copy()
    off += l1_w_n
    l1_b_f = head[off : off + l1_b_n].reshape(output_buckets, l2_size)
    off += l1_b_n
    l2_w_f = head[off : off + l2_w_n].reshape(l2_size, output_buckets, l3_size)
    off += l2_w_n
    l2_b_f = head[off : off + l2_b_n].reshape(output_buckets, l3_size)
    off += l2_b_n
    l3_w_f = head[off : off + l3_w_n].reshape(l3_size, output_buckets)
    off += l3_w_n
    l3_b_f = head[off : off + l3_b_n].reshape(output_buckets)

    if permute_fens is not None:
        half = hidden_size // 2
        perm = _compute_ft_pair_permutation(ft_w, ft_b, permute_fens, king_buckets)
        full_perm = np.concatenate([perm, perm + half])
        ft_w = ft_w[:, full_perm]
        ft_b = ft_b[full_perm]
        l1_w_f = l1_w_f[full_perm, :, :]

    l1_w_q = np.clip(np.rint(np.transpose(l1_w_f, (1, 0, 2)) * NNUE_V4_Q1), -127, 127).astype(np.int8)
    l1_b_q = np.rint(l1_b_f * NNUE_V4_L1_SCALE).astype("<i4")
    l2_w_q = np.clip(np.rint(np.transpose(l2_w_f, (1, 0, 2)) * NNUE_V4_Q2), -127, 127).astype(np.int8)
    l2_b_q = np.rint(l2_b_f * NNUE_V4_L2_SCALE).astype("<i4")
    l3_w_q = np.clip(np.rint(np.transpose(l3_w_f, (1, 0)) * NNUE_V4_Q3), -127, 127).astype(np.int8)
    l3_b_q = np.rint(l3_b_f * NNUE_V4_L3_SCALE).astype("<i4")

    payload = (
        ft_w.astype("<i2").tobytes()
        + ft_b.astype("<i2").tobytes()
        + l1_w_q.tobytes()
        + l1_b_q.tobytes()
        + l2_w_q.tobytes()
        + l2_b_q.tobytes()
        + l3_w_q.tobytes()
        + l3_b_q.tobytes()
    )
    exp_len = expected_v5_payload_bytes(king_buckets, hidden_size, l2_size, l3_size, output_buckets)
    if len(payload) != exp_len:
        raise ValueError(f"Internal payload size mismatch: {len(payload)} != {exp_len}")

    crc = zlib.crc32(payload) & 0xFFFFFFFF
    header = struct.pack(
        HEADER_FMT,
        MAGIC_V5,
        NNUE_V5_VERSION,
        NNUE_INPUT_SIZE,
        king_buckets,
        hidden_size,
        l2_size,
        l3_size,
        output_buckets,
        NNUE_QA,
        NNUE_V4_Q1,
        NNUE_V4_Q2,
        NNUE_V4_Q3,
        NNUE_SCALE,
        crc,
    )
    return header + payload


def pack_nnue_v3_small_from_bullet_raw(
    raw_bytes: bytes,
    *,
    king_buckets: int = NNUE_V3_KING_BUCKETS,
    hidden_size: int = 128,
    output_buckets: int = NNUE_V4_OUTPUT_BUCKETS,
) -> bytes:
    ft_w_n = king_buckets * NNUE_INPUT_SIZE * hidden_size
    ft_b_n = hidden_size
    out_w_n = output_buckets * hidden_size
    out_b_n = output_buckets
    needed = (ft_w_n + ft_b_n + out_w_n) * 2 + out_b_n * 4
    if len(raw_bytes) < needed:
        raise ValueError(f"bullet small export too small: expected >= {needed}, got {len(raw_bytes)}")
    trailing = raw_bytes[needed:]
    valid_zero = all(b == 0 for b in trailing)
    bullet_pat = (b"bullet" * ((len(trailing) // 6) + 2))[: len(trailing)]
    if len(trailing) > 64 or not (valid_zero or trailing == bullet_pat):
        raise ValueError(f"Unexpected trailing padding ({len(trailing)} bytes) in small export")

    payload = raw_bytes[:needed]
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    header = struct.pack(
        HEADER_V3_FMT,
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


def evaluate_nnue_v5_fen(nnue_bytes: bytes, fen: str) -> int:
    (
        magic, version, input_sz, kb, h, l2, l3, ob, qa, q1, q2, q3, scale, crc
    ) = struct.unpack_from(HEADER_FMT, nnue_bytes, 0)
    if magic != MAGIC_V5 or version != NNUE_V5_VERSION:
        raise ValueError("Not an NNUEV5 buffer")
    payload = nnue_bytes[60:]
    if (zlib.crc32(payload) & 0xFFFFFFFF) != crc:
        raise ValueError("CRC32 mismatch")
    if (qa, q1, q2, q3, scale) != (NNUE_QA, NNUE_V4_Q1, NNUE_V4_Q2, NNUE_V4_Q3, NNUE_SCALE):
        raise ValueError("Unexpected NNUEV5 quantization constants")

    off = 0
    ft_w_n = kb * input_sz * h
    ft_w = np.frombuffer(payload, dtype="<i2", count=ft_w_n, offset=off).reshape(kb * input_sz, h)
    off += ft_w_n * 2
    ft_b = np.frombuffer(payload, dtype="<i2", count=h, offset=off)
    off += h * 2

    l1_w_n = ob * h * l2
    l1_w = np.frombuffer(payload, dtype="i1", count=l1_w_n, offset=off).reshape(ob, h, l2)
    off += l1_w_n
    l1_b = np.frombuffer(payload, dtype="<i4", count=ob * l2, offset=off).reshape(ob, l2)
    off += ob * l2 * 4

    l2_w_n = ob * l2 * l3
    l2_w = np.frombuffer(payload, dtype="i1", count=l2_w_n, offset=off).reshape(ob, l2, l3)
    off += l2_w_n
    l2_b = np.frombuffer(payload, dtype="<i4", count=ob * l3, offset=off).reshape(ob, l3)
    off += ob * l3 * 4

    l3_w = np.frombuffer(payload, dtype="i1", count=ob * l3, offset=off).reshape(ob, l3)
    off += ob * l3
    l3_b = np.frombuffer(payload, dtype="<i4", count=ob, offset=off)

    pieces, stm = _parse_fen_pieces(fen)
    wk = next(sq for c, pt, sq in pieces if c == 0 and pt == 5)
    bk = next(sq for c, pt, sq in pieces if c == 1 and pt == 5)

    def build_acc(persp: int, king_sq: int) -> np.ndarray:
        oriented_k = king_sq if persp == 0 else (king_sq ^ 56)
        bucket = KING_BUCKET_MAP_V5[oriented_k]
        h_mirror = (king_sq & 7) >= 4
        acc = ft_b.astype(np.int32).copy()
        for c, pt, sq in pieces:
            s = sq if persp == 0 else (sq ^ 56)
            if h_mirror:
                s ^= 7
            color_off = 0 if c == persp else 384
            f_idx = bucket * input_sz + color_off + pt * 64 + s
            acc = ((acc + ft_w[f_idx].astype(np.int32) + 32768) & 0xFFFF) - 32768
        return acc

    acc_w = build_acc(0, wk)
    acc_b = build_acc(1, bk)
    us = acc_w if stm == 0 else acc_b
    them = acc_b if stm == 0 else acc_w

    half = h // 2
    a_us = np.clip(us[:half], 0, qa)
    b_us = np.clip(us[half:], 0, qa)
    a_th = np.clip(them[:half], 0, qa)
    b_th = np.clip(them[half:], 0, qa)
    hl1 = np.concatenate([(a_us * b_us) >> 9, (a_th * b_th) >> 9]).astype(np.int32)

    bucket = max(0, min(ob - 1, (len(pieces) - 2) // 4))
    acc_l1 = l1_b[bucket].astype(np.int64) + hl1.astype(np.int64) @ l1_w[bucket].astype(np.int64)
    skip_raw = int(acc_l1[0])

    c1 = np.clip(acc_l1 >> 6, 0, 127)
    hl2 = (c1 * c1) >> 7

    acc_l2 = l2_b[bucket].astype(np.int64) + hl2.astype(np.int64) @ l2_w[bucket].astype(np.int64)
    c2 = np.clip(acc_l2 >> 6, 0, 126)
    hl3 = (c2 * c2) >> 7

    acc_l3 = int(l3_b[bucket]) + int(hl3.astype(np.int64) @ l3_w[bucket].astype(np.int64))
    out_cp = _c_div_trunc(acc_l3 * scale, NNUE_V4_L3_SCALE)
    skip_cp = _c_div_trunc(skip_raw * scale, NNUE_V4_L1_SCALE)
    return int(out_cp + skip_cp)


def verify_v5_cpp_parity(nnue_path: Path, engine_bin: Path, fens: Tuple[str, ...] = BENCH_FENS) -> int:
    nnue_bytes = nnue_path.read_bytes()
    cmds = [f"setoption name EvalFile value {nnue_path}", "isready"]
    for fen in fens:
        cmds.append(f"position fen {fen}")
        cmds.append("eval")
    cmds.append("quit")
    proc = subprocess.run(
        [str(engine_bin)],
        input="\n".join(cmds) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    cpp_evals = [int(l.split()[2]) for l in proc.stdout.splitlines() if l.startswith("eval nnue ")]
    if len(cpp_evals) != len(fens):
        raise RuntimeError(f"Expected {len(fens)} C++ evals, got {len(cpp_evals)}:\n{proc.stdout}")
    max_diff = 0
    for idx, (fen, cpp_cp) in enumerate(zip(fens, cpp_evals)):
        py_cp = evaluate_nnue_v5_fen(nnue_bytes, fen)
        diff = abs(py_cp - cpp_cp)
        max_diff = max(max_diff, diff)
        if diff != 0:
            raise AssertionError(f"FEN[{idx}] NNUEV5 parity mismatch: py={py_cp} cpp={cpp_cp} fen={fen}")
    return max_diff


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert bullet NNUEV5 / Small NNUEV3 exports to .nnue")
    ap.add_argument("--arch", choices=("v5", "v3_small"), default="v5")
    ap.add_argument("--input", type=Path, required=True, help="Path to bullet quantised.bin")
    ap.add_argument("--output", type=Path, required=True, help="Output .nnue path")
    ap.add_argument("--hidden-size", type=int, default=1024, help="Hidden size (1024/1536 for v5, 128 for v3_small)")
    ap.add_argument("--permute-epd", type=Path, default=None, help="Optional EPD file of FENs for FT neuron permutation")
    ap.add_argument("--verify-engine", type=Path, default=None, help="Optional C++ engine binary for 0-cp parity check")
    args = ap.parse_args()

    raw = args.input.read_bytes()
    if args.arch == "v5":
        perm_fens = None
        if args.permute_epd is not None and args.permute_epd.exists():
            lines = [l.strip().split(";")[0].strip() for l in args.permute_epd.read_text().splitlines() if l.strip()]
            perm_fens = lines[:2000]
        nnue_bytes = pack_nnue_v5_from_bullet_raw(raw, hidden_size=args.hidden_size, permute_fens=perm_fens)
    else:
        nnue_bytes = pack_nnue_v3_small_from_bullet_raw(raw, hidden_size=args.hidden_size)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(args.output.suffix + ".tmp")
    tmp.write_bytes(nnue_bytes)
    tmp.replace(args.output)
    print(f"Exported {args.arch} ({len(nnue_bytes)} bytes) -> {args.output}")

    if args.verify_engine is not None and args.arch == "v5":
        max_diff = verify_v5_cpp_parity(args.output, args.verify_engine)
        print(f"PASS: 0-cp Python-to-C++ NNUEV5 parity verified across {len(BENCH_FENS)} FENs (max_diff={max_diff})")


if __name__ == "__main__":
    main()

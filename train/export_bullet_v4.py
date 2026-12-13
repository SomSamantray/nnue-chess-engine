"""Convert jw1912/bullet NNUEV4 quantised.bin exports into CRC32-verified NNUEV4 .nnue files."""

from __future__ import annotations

import argparse
import struct
import subprocess
import zlib
from pathlib import Path
from typing import List, Tuple

import numpy as np

MAGIC_V4 = b"NNUEV4\x00\x00"
NNUE_V4_VERSION = 4
NNUE_INPUT_SIZE = 768
NNUE_V4_KING_BUCKETS = 16
NNUE_V4_HIDDEN_SIZE = 1024
NNUE_V4_L2_SIZE = 16
NNUE_V4_L3_SIZE = 32
NNUE_V4_OUTPUT_BUCKETS = 8
NNUE_QA = 255
NNUE_V4_Q1 = 64
NNUE_V4_Q2 = 64
NNUE_V4_Q3 = 64
NNUE_V4_L1_SCALE = 127 * NNUE_V4_Q1  # 8128
NNUE_V4_L2_SCALE = 126 * NNUE_V4_Q2  # 8064
NNUE_V4_L3_SCALE = 124 * NNUE_V4_Q3  # 7936
NNUE_SCALE = 400

KING_BUCKET_MAP_V4 = (
    0, 1, 2, 3, 3, 2, 1, 0,
    4, 5, 6, 7, 7, 6, 5, 4,
    8, 9, 10, 11, 11, 10, 9, 8,
    8, 9, 10, 11, 11, 10, 9, 8,
    12, 12, 13, 13, 13, 13, 12, 12,
    12, 12, 13, 13, 13, 13, 12, 12,
    14, 14, 15, 15, 15, 15, 14, 14,
    14, 14, 15, 15, 15, 15, 14, 14,
)

HEADER_FMT = "<8s13I"  # 60 bytes

BENCH_FENS = (
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "r2q1rk1/1b2bppp/p2p1n2/1ppPp3/4P3/2P1BN2/PPB2PPP/RN1Q1RK1 w - - 0 11",
    "2r2rk1/1p2qppp/p1n1pn2/3p4/3P4/2NBPN2/PP2QPPP/2RR2K1 w - - 0 14",
    "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w - - 0 8",
    "6k1/5ppp/4p3/3pP3/2pP4/2P3P1/5P1P/4R1K1 w - - 0 32",
    "r1b2rk1/pp1nqppp/2p1p3/3pP3/3P4/2NB1N2/PPP2PPP/R2Q1RK1 w - - 0 11",
    "3r2k1/pp3ppp/2n1b3/2p1p3/4P3/2P2N2/PP1N1PPP/3R2K1 w - - 0 18",
)


def expected_payload_bytes(
    king_buckets: int = NNUE_V4_KING_BUCKETS,
    hidden_size: int = NNUE_V4_HIDDEN_SIZE,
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


def _c_div_trunc(num: int, denom: int) -> int:
    return num // denom if num >= 0 else -((-num) // denom)


def pack_nnue_v4_from_bullet_raw(
    raw_bytes: bytes,
    *,
    king_buckets: int = NNUE_V4_KING_BUCKETS,
    hidden_size: int = NNUE_V4_HIDDEN_SIZE,
    l2_size: int = NNUE_V4_L2_SIZE,
    l3_size: int = NNUE_V4_L3_SIZE,
    output_buckets: int = NNUE_V4_OUTPUT_BUCKETS,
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

    ft_raw = raw_bytes[:ft_bytes]
    head = np.frombuffer(raw_bytes, dtype="<f4", count=head_floats, offset=ft_bytes)

    off = 0
    l1_w_f = head[off : off + l1_w_n].reshape(hidden_size, output_buckets, l2_size)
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

    l1_w_q = np.clip(np.rint(np.transpose(l1_w_f, (1, 0, 2)) * NNUE_V4_Q1), -127, 127).astype(np.int8)
    l1_b_q = np.rint(l1_b_f * NNUE_V4_L1_SCALE).astype("<i4")
    l2_w_q = np.clip(np.rint(np.transpose(l2_w_f, (1, 0, 2)) * NNUE_V4_Q2), -127, 127).astype(np.int8)
    l2_b_q = np.rint(l2_b_f * NNUE_V4_L2_SCALE).astype("<i4")
    l3_w_q = np.clip(np.rint(np.transpose(l3_w_f, (1, 0)) * NNUE_V4_Q3), -127, 127).astype(np.int8)
    l3_b_q = np.rint(l3_b_f * NNUE_V4_L3_SCALE).astype("<i4")

    payload = (
        ft_raw
        + l1_w_q.tobytes()
        + l1_b_q.tobytes()
        + l2_w_q.tobytes()
        + l2_b_q.tobytes()
        + l3_w_q.tobytes()
        + l3_b_q.tobytes()
    )
    exp_len = expected_payload_bytes(king_buckets, hidden_size, l2_size, l3_size, output_buckets)
    if len(payload) != exp_len:
        raise ValueError(f"Internal payload size mismatch: {len(payload)} != {exp_len}")

    crc = zlib.crc32(payload) & 0xFFFFFFFF
    header = struct.pack(
        HEADER_FMT,
        MAGIC_V4,
        NNUE_V4_VERSION,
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


def _parse_fen_pieces(fen: str) -> Tuple[List[Tuple[int, int, int]], int]:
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


def evaluate_nnue_v4_fen(nnue_bytes: bytes, fen: str) -> int:
    (
        magic, version, input_sz, kb, h, l2, l3, ob, qa, q1, q2, q3, scale, crc
    ) = struct.unpack_from(HEADER_FMT, nnue_bytes, 0)
    if magic != MAGIC_V4 or version != NNUE_V4_VERSION:
        raise ValueError("Not an NNUEV4 buffer")
    payload = nnue_bytes[60:]
    if (zlib.crc32(payload) & 0xFFFFFFFF) != crc:
        raise ValueError("CRC32 mismatch")
    if (qa, q1, q2, q3, scale) != (NNUE_QA, NNUE_V4_Q1, NNUE_V4_Q2, NNUE_V4_Q3, NNUE_SCALE):
        raise ValueError("Unexpected NNUEV4 quantization constants")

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
        bucket = KING_BUCKET_MAP_V4[oriented_k]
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


def verify_cpp_parity(nnue_path: Path, engine_bin: Path, fens: Tuple[str, ...] = BENCH_FENS) -> int:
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
    cpp_evals: List[int] = []
    for line in proc.stdout.splitlines():
        if line.startswith("eval nnue "):
            cpp_evals.append(int(line.split()[2]))
    if len(cpp_evals) != len(fens):
        raise RuntimeError(f"Expected {len(fens)} C++ evals, got {len(cpp_evals)}:\n{proc.stdout}")

    max_diff = 0
    for idx, (fen, cpp_cp) in enumerate(zip(fens, cpp_evals)):
        py_cp = evaluate_nnue_v4_fen(nnue_bytes, fen)
        diff = abs(py_cp - cpp_cp)
        max_diff = max(max_diff, diff)
        if diff != 0:
            raise AssertionError(f"FEN[{idx}] parity mismatch: py={py_cp} cpp={cpp_cp} fen={fen}")
    return max_diff


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert bullet NNUEV4 quantised.bin to NNUEV4 .nnue")
    ap.add_argument("--input", type=Path, required=True, help="Path to bullet quantised.bin")
    ap.add_argument("--output", type=Path, required=True, help="Output .nnue path")
    ap.add_argument("--verify-engine", type=Path, default=None, help="Optional C++ engine binary for 0-cp parity check")
    args = ap.parse_args()

    raw = args.input.read_bytes()
    nnue_bytes = pack_nnue_v4_from_bullet_raw(raw)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(args.output.suffix + ".tmp")
    tmp.write_bytes(nnue_bytes)
    tmp.replace(args.output)
    print(f"Exported NNUEV4 ({len(nnue_bytes)} bytes) -> {args.output}")

    if args.verify_engine is not None:
        max_diff = verify_cpp_parity(args.output, args.verify_engine)
        print(f"PASS: 0-cp Python-to-C++ NNUEV4 parity verified across {len(BENCH_FENS)} FENs (max_diff={max_diff})")


if __name__ == "__main__":
    main()

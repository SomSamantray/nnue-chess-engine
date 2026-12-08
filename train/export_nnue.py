"""Quantized .nnue binary exporter and bit-exact Python reference evaluator (v1 & v2)."""

from __future__ import annotations

import struct
import sys
import zlib
from pathlib import Path
from typing import Union

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
if str(DATA_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_DIR))

from shard_format import (
    nnue_feature_index,
    nnue_output_bucket,
    nnue_v2_feature_index,
    nnue_v2_king_bucket,
    nnue_v2_king_mirror,
    parse_fen_pieces,
)
from model import (
    NNUE_HIDDEN_SIZE,
    NNUE_INPUT_SIZE,
    NNUE_QA,
    NNUE_QB,
    NNUE_SCALE,
    NNUE_V2_HIDDEN_SIZE,
    NNUE_V2_KING_BUCKETS,
    NNUE_V2_OUTPUT_BUCKETS,
    NNUE_V2_VERSION,
    NNUE_VERSION,
    PerspectiveNNUE,
    PerspectiveNNUEv2,
)

HEADER_STRUCT = struct.Struct("<8sIIIIIII")
HEADER_V2_STRUCT = struct.Struct("<8sIIIIIIIII")
assert HEADER_STRUCT.size == 36
assert HEADER_V2_STRUCT.size == 44
MAGIC = b"NNUEV1\x00\x00"
MAGIC_V2 = b"NNUEV2\x00\x00"


def _c_trunc_div(num: int, den: int) -> int:
    """Exact C++ integer division truncating toward zero."""
    if num >= 0:
        return num // den
    return -((-num) // den)


def export_quantized_nnue(
    model: Union[PerspectiveNNUE, PerspectiveNNUEv2], output_path: Path
) -> bytes:
    """Quantize PerspectiveNNUE (v1 or v2) and write a CRC32-verified .nnue binary."""
    if isinstance(model, PerspectiveNNUEv2):
        return export_quantized_nnue_v2(model, output_path)

    if model.input_size != NNUE_INPUT_SIZE or model.hidden_size != NNUE_HIDDEN_SIZE:
        raise ValueError("Model dimensions do not match NNUEV1 format constants")

    with torch.no_grad():
        ft_w = model.ft.weight.detach().cpu().float().numpy()  # [768, 512]
        ft_b = model.ft_bias.detach().cpu().float().numpy()  # [512]
        out_w = model.out.weight.detach().cpu().float().numpy().reshape(-1)  # [1024]
        out_b = float(model.out.bias.detach().cpu().float().item())

    ft_w_q = np.clip(np.round(ft_w * NNUE_QA), -32768, 32767).astype("<i2")
    ft_b_q = np.clip(np.round(ft_b * NNUE_QA), -32768, 32767).astype("<i2")
    out_w_q = np.clip(np.round(out_w * NNUE_QB), -32768, 32767).astype("<i2")
    out_b_q = int(np.clip(round(out_b * NNUE_QA * NNUE_QB), -(2**31), 2**31 - 1))

    payload = (
        ft_w_q.tobytes()
        + ft_b_q.tobytes()
        + out_w_q.tobytes()
        + struct.pack("<i", out_b_q)
    )
    crc = zlib.crc32(payload) & 0xFFFFFFFF

    header = HEADER_STRUCT.pack(
        MAGIC,
        NNUE_VERSION,
        NNUE_INPUT_SIZE,
        NNUE_HIDDEN_SIZE,
        NNUE_QA,
        NNUE_QB,
        NNUE_SCALE,
        crc,
    )
    raw = header + payload
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(raw)
    return raw


def export_quantized_nnue_v2(model: PerspectiveNNUEv2, output_path: Path) -> bytes:
    """Quantize PerspectiveNNUEv2 and write a CRC32-verified NNUEV2 binary."""
    if (
        model.input_size != NNUE_INPUT_SIZE
        or model.king_buckets != NNUE_V2_KING_BUCKETS
        or model.hidden_size != NNUE_V2_HIDDEN_SIZE
        or model.output_buckets != NNUE_V2_OUTPUT_BUCKETS
    ):
        raise ValueError("Model dimensions do not match NNUEV2 format constants")

    with torch.no_grad():
        ft_w = model.ft.weight.detach().cpu().float().numpy()  # [6144, 1024]
        ft_b = model.ft_bias.detach().cpu().float().numpy()  # [1024]
        out_w = model.out.weight.detach().cpu().float().numpy()  # [8, 2048]
        out_b = model.out.bias.detach().cpu().float().numpy()  # [8]

    ft_w_q = np.clip(np.round(ft_w * NNUE_QA), -32768, 32767).astype("<i2")
    ft_b_q = np.clip(np.round(ft_b * NNUE_QA), -32768, 32767).astype("<i2")
    out_w_q = np.clip(np.round(out_w * NNUE_QB), -32768, 32767).astype("<i2")
    out_b_q = np.clip(np.round(out_b * NNUE_QA * NNUE_QB), -(2**31), 2**31 - 1).astype("<i4")

    payload = (
        ft_w_q.tobytes()
        + ft_b_q.tobytes()
        + out_w_q.tobytes()
        + out_b_q.tobytes()
    )
    crc = zlib.crc32(payload) & 0xFFFFFFFF

    header = HEADER_V2_STRUCT.pack(
        MAGIC_V2,
        NNUE_V2_VERSION,
        NNUE_INPUT_SIZE,
        NNUE_V2_KING_BUCKETS,
        NNUE_V2_HIDDEN_SIZE,
        NNUE_V2_OUTPUT_BUCKETS,
        NNUE_QA,
        NNUE_QB,
        NNUE_SCALE,
        crc,
    )
    raw = header + payload
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(raw)
    return raw


def quantized_eval_fen(nnue_bytes: bytes, fen: str) -> int:
    """Bit-exact Python equivalent of C++ `NNUENetwork::evaluate_position` (v1 & v2)."""
    if len(nnue_bytes) < HEADER_STRUCT.size:
        raise ValueError("Truncated NNUE buffer")
    if nnue_bytes[:8] == MAGIC_V2:
        return quantized_eval_fen_v2(nnue_bytes, fen)

    magic, version, inp, hid, qa, qb, scale, expected_crc = HEADER_STRUCT.unpack_from(nnue_bytes, 0)
    if magic != MAGIC or version != NNUE_VERSION or inp != NNUE_INPUT_SIZE or hid != NNUE_HIDDEN_SIZE:
        raise ValueError("Invalid NNUE header")

    payload = nnue_bytes[HEADER_STRUCT.size :]
    if (zlib.crc32(payload) & 0xFFFFFFFF) != expected_crc:
        raise ValueError("CRC32 mismatch")

    ft_w_bytes = inp * hid * 2
    ft_b_bytes = hid * 2
    out_w_bytes = 2 * hid * 2
    ft_w = np.frombuffer(payload, dtype="<i2", count=inp * hid, offset=0).reshape(inp, hid)
    ft_b = np.frombuffer(payload, dtype="<i2", count=hid, offset=ft_w_bytes)
    out_w = np.frombuffer(payload, dtype="<i2", count=2 * hid, offset=ft_w_bytes + ft_b_bytes)
    (out_b,) = struct.unpack_from("<i", payload, ft_w_bytes + ft_b_bytes + out_w_bytes)

    pieces, stm = parse_fen_pieces(fen)
    white_acc = ft_b.astype(np.int16).copy()
    black_acc = ft_b.astype(np.int16).copy()
    for sq, code in pieces:
        wf = nnue_feature_index(0, code, sq)
        bf = nnue_feature_index(1, code, sq)
        white_acc = (white_acc.astype(np.int32) + ft_w[wf].astype(np.int32)).astype(np.int16)
        black_acc = (black_acc.astype(np.int32) + ft_w[bf].astype(np.int32)).astype(np.int16)

    us = white_acc if stm == 0 else black_acc
    them = black_acc if stm == 0 else white_acc

    v_us = np.clip(us.astype(np.int64), 0, qa)
    v_th = np.clip(them.astype(np.int64), 0, qa)
    total_sum = int(np.sum((v_us * v_us) * out_w[:hid].astype(np.int64))) + int(
        np.sum((v_th * v_th) * out_w[hid:].astype(np.int64))
    )
    total = total_sum + int(out_b) * int(qa)
    denom = int(qa) * int(qa) * int(qb)
    return _c_trunc_div(total * int(scale), denom)


def quantized_eval_fen_v2(nnue_bytes: bytes, fen: str) -> int:
    """Bit-exact Python equivalent of C++ NNUEV2 `NNUENetwork::evaluate_position`."""
    if len(nnue_bytes) < HEADER_V2_STRUCT.size:
        raise ValueError("Truncated NNUEV2 buffer")
    magic, version, inp, kbuckets, hid, obuckets, qa, qb, scale, expected_crc = (
        HEADER_V2_STRUCT.unpack_from(nnue_bytes, 0)
    )
    if (
        magic != MAGIC_V2
        or version != NNUE_V2_VERSION
        or inp != NNUE_INPUT_SIZE
        or kbuckets != NNUE_V2_KING_BUCKETS
        or hid != NNUE_V2_HIDDEN_SIZE
        or obuckets != NNUE_V2_OUTPUT_BUCKETS
    ):
        raise ValueError("Invalid NNUEV2 header")

    payload = nnue_bytes[HEADER_V2_STRUCT.size :]
    if (zlib.crc32(payload) & 0xFFFFFFFF) != expected_crc:
        raise ValueError("NNUEV2 CRC32 mismatch")

    total_inp = kbuckets * inp
    ft_w_bytes = total_inp * hid * 2
    ft_b_bytes = hid * 2
    out_w_bytes = obuckets * 2 * hid * 2
    ft_w = np.frombuffer(payload, dtype="<i2", count=total_inp * hid, offset=0).reshape(total_inp, hid)
    ft_b = np.frombuffer(payload, dtype="<i2", count=hid, offset=ft_w_bytes)
    out_w = np.frombuffer(
        payload, dtype="<i2", count=obuckets * 2 * hid, offset=ft_w_bytes + ft_b_bytes
    ).reshape(obuckets, 2 * hid)
    out_b = np.frombuffer(
        payload, dtype="<i4", count=obuckets, offset=ft_w_bytes + ft_b_bytes + out_w_bytes
    )

    pieces, stm = parse_fen_pieces(fen)
    wk_sq = next(sq for sq, code in pieces if code == 5)
    bk_sq = next(sq for sq, code in pieces if code == 11)
    wb = nnue_v2_king_bucket(0, wk_sq)
    bb = nnue_v2_king_bucket(1, bk_sq)
    wm = nnue_v2_king_mirror(wk_sq)
    bm = nnue_v2_king_mirror(bk_sq)

    white_acc = ft_b.astype(np.int16).copy()
    black_acc = ft_b.astype(np.int16).copy()
    for sq, code in pieces:
        wf = nnue_v2_feature_index(0, code, sq, wb, wm)
        bf = nnue_v2_feature_index(1, code, sq, bb, bm)
        white_acc = (white_acc.astype(np.int32) + ft_w[wf].astype(np.int32)).astype(np.int16)
        black_acc = (black_acc.astype(np.int32) + ft_w[bf].astype(np.int32)).astype(np.int16)

    us = white_acc if stm == 0 else black_acc
    them = black_acc if stm == 0 else white_acc
    ob = nnue_output_bucket(len(pieces), obuckets)

    v_us = np.clip(us.astype(np.int64), 0, qa)
    v_th = np.clip(them.astype(np.int64), 0, qa)
    w_row = out_w[ob]
    total_sum = int(np.sum((v_us * v_us) * w_row[:hid].astype(np.int64))) + int(
        np.sum((v_th * v_th) * w_row[hid:].astype(np.int64))
    )
    total = total_sum + int(out_b[ob]) * int(qa)
    denom = int(qa) * int(qa) * int(qb)
    return _c_trunc_div(total * int(scale), denom)

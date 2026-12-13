"""Unit tests for NNUEV4 export, transpose ordering, CRC32, and 0-cp C++ parity."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from train.export_bullet_v4 import (
    BENCH_FENS,
    HEADER_FMT,
    MAGIC_V4,
    NNUE_INPUT_SIZE,
    NNUE_V4_HIDDEN_SIZE,
    NNUE_V4_KING_BUCKETS,
    NNUE_V4_L2_SIZE,
    NNUE_V4_L3_SIZE,
    NNUE_V4_OUTPUT_BUCKETS,
    expected_payload_bytes,
    pack_nnue_v4_from_bullet_raw,
    verify_cpp_parity,
)


class TestNNUEV4Export(unittest.TestCase):
    def _make_synthetic_bullet_raw(self) -> bytes:
        rng = np.random.default_rng(20261210)
        ft_w = rng.integers(-40, 41, size=NNUE_V4_KING_BUCKETS * NNUE_INPUT_SIZE * NNUE_V4_HIDDEN_SIZE, dtype="<i2")
        ft_b = rng.integers(-80, 20, size=NNUE_V4_HIDDEN_SIZE, dtype="<i2")
        l1_w = rng.uniform(-1.9, 1.9, size=(NNUE_V4_HIDDEN_SIZE, NNUE_V4_OUTPUT_BUCKETS, NNUE_V4_L2_SIZE)).astype("<f4")
        l1_b = rng.uniform(-0.5, 0.5, size=(NNUE_V4_OUTPUT_BUCKETS, NNUE_V4_L2_SIZE)).astype("<f4")
        l2_w = rng.uniform(-1.9, 1.9, size=(NNUE_V4_L2_SIZE, NNUE_V4_OUTPUT_BUCKETS, NNUE_V4_L3_SIZE)).astype("<f4")
        l2_b = rng.uniform(-0.5, 0.5, size=(NNUE_V4_OUTPUT_BUCKETS, NNUE_V4_L3_SIZE)).astype("<f4")
        l3_w = rng.uniform(-1.9, 1.9, size=(NNUE_V4_L3_SIZE, NNUE_V4_OUTPUT_BUCKETS)).astype("<f4")
        l3_b = rng.uniform(-0.5, 0.5, size=(NNUE_V4_OUTPUT_BUCKETS,)).astype("<f4")
        return (
            ft_w.tobytes()
            + ft_b.tobytes()
            + l1_w.tobytes()
            + l1_b.tobytes()
            + l2_w.tobytes()
            + l2_b.tobytes()
            + l3_w.tobytes()
            + l3_b.tobytes()
            + b"bulletbullet"
        )

    def test_pack_header_size_and_cpp_zero_cp_parity(self) -> None:
        raw = self._make_synthetic_bullet_raw()
        nnue_bytes = pack_nnue_v4_from_bullet_raw(raw)
        self.assertEqual(len(nnue_bytes), 60 + expected_payload_bytes())
        header = struct.unpack_from(HEADER_FMT, nnue_bytes, 0)
        self.assertEqual(header[0], MAGIC_V4)
        self.assertEqual(header[1], 4)
        self.assertEqual(header[4], NNUE_V4_HIDDEN_SIZE)
        self.assertEqual(header[5], NNUE_V4_L2_SIZE)
        self.assertEqual(header[6], NNUE_V4_L3_SIZE)

        repo_root = Path(__file__).resolve().parents[2]
        engine_bin = repo_root / "engine" / "build" / "nnue-chess"
        if not engine_bin.exists():
            self.skipTest(f"Compiled engine binary not found at {engine_bin}")

        with tempfile.TemporaryDirectory() as td:
            nnue_path = Path(td) / "synthetic_v4.nnue"
            nnue_path.write_bytes(nnue_bytes)
            max_diff = verify_cpp_parity(nnue_path, engine_bin, BENCH_FENS)
            self.assertEqual(max_diff, 0)


if __name__ == "__main__":
    unittest.main()

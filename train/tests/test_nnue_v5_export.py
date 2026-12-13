import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from train.export_bullet_v4 import (
    BENCH_FENS,
    NNUE_INPUT_SIZE,
    NNUE_V4_L2_SIZE,
    NNUE_V4_L3_SIZE,
    NNUE_V4_OUTPUT_BUCKETS,
)
from train.export_bullet_v5 import (
    NNUE_V3_KING_BUCKETS,
    NNUE_V5_KING_BUCKETS,
    evaluate_nnue_v5_fen,
    expected_v5_payload_bytes,
    pack_nnue_v3_small_from_bullet_raw,
    pack_nnue_v5_from_bullet_raw,
    verify_v5_cpp_parity,
)


def _make_synthetic_bullet_v5_raw(hidden: int = 1024) -> bytes:
    rng = np.random.default_rng(20261213)
    ft_w = rng.integers(-35, 36, size=NNUE_V5_KING_BUCKETS * NNUE_INPUT_SIZE * hidden, dtype="<i2")
    ft_b = rng.integers(-60, 20, size=hidden, dtype="<i2")
    l1_w = rng.uniform(-0.8, 0.8, size=hidden * NNUE_V4_OUTPUT_BUCKETS * NNUE_V4_L2_SIZE).astype("<f4")
    l1_b = rng.uniform(-0.2, 0.2, size=NNUE_V4_OUTPUT_BUCKETS * NNUE_V4_L2_SIZE).astype("<f4")
    l2_w = rng.uniform(-0.8, 0.8, size=NNUE_V4_L2_SIZE * NNUE_V4_OUTPUT_BUCKETS * NNUE_V4_L3_SIZE).astype("<f4")
    l2_b = rng.uniform(-0.2, 0.2, size=NNUE_V4_OUTPUT_BUCKETS * NNUE_V4_L3_SIZE).astype("<f4")
    l3_w = rng.uniform(-0.8, 0.8, size=NNUE_V4_L3_SIZE * NNUE_V4_OUTPUT_BUCKETS).astype("<f4")
    l3_b = rng.uniform(-0.1, 0.1, size=NNUE_V4_OUTPUT_BUCKETS).astype("<f4")
    return (
        ft_w.tobytes()
        + ft_b.tobytes()
        + l1_w.tobytes()
        + l1_b.tobytes()
        + l2_w.tobytes()
        + l2_b.tobytes()
        + l3_w.tobytes()
        + l3_b.tobytes()
        + b"bulletbullet"[:12]
    )


class TestNNUEV5Export(unittest.TestCase):
    def test_v5_pack_permutation_invariance_and_cpp_zero_cp_parity(self) -> None:
        raw = _make_synthetic_bullet_v5_raw(hidden=1024)
        base_bytes = pack_nnue_v5_from_bullet_raw(raw, hidden_size=1024, permute_fens=None)
        perm_bytes = pack_nnue_v5_from_bullet_raw(raw, hidden_size=1024, permute_fens=BENCH_FENS)

        self.assertEqual(len(base_bytes), 60 + expected_v5_payload_bytes(hidden_size=1024))
        self.assertEqual(len(perm_bytes), len(base_bytes))

        # Permuting FT neuron pairs + L1 rows must preserve EVERY eval bit-for-bit (0-cp diff)
        for fen in BENCH_FENS:
            self.assertEqual(
                evaluate_nnue_v5_fen(base_bytes, fen),
                evaluate_nnue_v5_fen(perm_bytes, fen),
            )

        engine_bin = Path(__file__).resolve().parents[2] / "engine" / "build" / "nnue-chess"
        if engine_bin.exists():
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "test_v5_perm.nnue"
                p.write_bytes(perm_bytes)
                self.assertEqual(verify_v5_cpp_parity(p, engine_bin), 0)

    def test_v3_small_128_pack_size(self) -> None:
        rng = np.random.default_rng(42)
        h = 128
        ft_w = rng.integers(-25, 26, size=NNUE_V3_KING_BUCKETS * NNUE_INPUT_SIZE * h, dtype="<i2")
        ft_b = rng.integers(-20, 21, size=h, dtype="<i2")
        out_w = rng.integers(-60, 61, size=NNUE_V4_OUTPUT_BUCKETS * h, dtype="<i2")
        out_b = rng.integers(-500, 501, size=NNUE_V4_OUTPUT_BUCKETS, dtype="<i4")
        raw = ft_w.tobytes() + ft_b.tobytes() + out_w.tobytes() + out_b.tobytes() + b"\x00" * 16
        packed = pack_nnue_v3_small_from_bullet_raw(raw, hidden_size=h)
        magic, ver, inp, kb, hs, ob = struct.unpack_from("<8s5I", packed, 0)
        self.assertEqual(magic, b"NNUEV3\x00\x00")
        self.assertEqual((ver, inp, kb, hs, ob), (3, 768, 16, 128, 8))


if __name__ == "__main__":
    unittest.main()

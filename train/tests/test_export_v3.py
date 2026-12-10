"""Tests for bullet quantised.bin -> NNUEV3 conversion and 0-cp C++ parity."""

from __future__ import annotations

import random
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "train"))

from export_bullet_v3 import (  # noqa: E402
    NNUE_INPUT_SIZE,
    NNUE_V3_HIDDEN_SIZE,
    NNUE_V3_KING_BUCKETS,
    NNUE_V3_OUTPUT_BUCKETS,
    evaluate_nnue_v3_fen,
    pack_nnue_v3_from_quantised,
)


def _make_synthetic_quantised_bin(seed: int = 42, pad_bytes: int = 32) -> bytes:
    rng = random.Random(seed)
    ft_w_count = NNUE_V3_KING_BUCKETS * NNUE_INPUT_SIZE * NNUE_V3_HIDDEN_SIZE
    # Use small deterministic pattern for fast test construction
    chunk_w = struct.pack("<1024h", *[rng.randint(-30, 30) for _ in range(1024)])
    ft_w = chunk_w * (NNUE_V3_KING_BUCKETS * NNUE_INPUT_SIZE)
    ft_b = struct.pack(f"<{NNUE_V3_HIDDEN_SIZE}h", *[rng.randint(-15, 15) for _ in range(NNUE_V3_HIDDEN_SIZE)])
    out_w = struct.pack(
        f"<{NNUE_V3_OUTPUT_BUCKETS * NNUE_V3_HIDDEN_SIZE}h",
        *[rng.randint(-40, 40) for _ in range(NNUE_V3_OUTPUT_BUCKETS * NNUE_V3_HIDDEN_SIZE)],
    )
    out_b = struct.pack(f"<{NNUE_V3_OUTPUT_BUCKETS}i", *[rng.randint(-500, 500) for _ in range(NNUE_V3_OUTPUT_BUCKETS)])
    assert len(ft_w) == ft_w_count * 2
    return ft_w + ft_b + out_w + out_b + (b"\x00" * pad_bytes)


class TestExportBulletV3(unittest.TestCase):
    def test_pack_strips_zero_padding_and_rejects_corrupt_tail(self) -> None:
        raw = _make_synthetic_quantised_bin(seed=7, pad_bytes=32)
        packed = pack_nnue_v3_from_quantised(raw)
        self.assertEqual(packed[:8], b"NNUEV3\x00\x00")
        with self.assertRaises(ValueError):
            pack_nnue_v3_from_quantised(raw[:-1] + b"\x01")
        with self.assertRaises(ValueError):
            pack_nnue_v3_from_quantised(raw[:100])

    def test_zero_cp_parity_with_cpp_engine(self) -> None:
        engine_bin = REPO_ROOT / "engine" / "build" / "nnue-chess"
        if not engine_bin.exists():
            self.skipTest("Compiled C++ engine binary not present")

        raw = _make_synthetic_quantised_bin(seed=123, pad_bytes=32)
        nnue_bytes = pack_nnue_v3_from_quantised(raw)

        test_fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 b - - 0 1",
            "r2q1rk1/1b2bppp/p2p1n2/1ppPp3/4P3/2P1BN2/PPB2PPP/RN1Q1RK1 b - - 0 11",
            "6k1/5ppp/4p3/3pP3/2pP4/2P3P1/5P1P/4R1K1 w - - 0 32",
        ]

        with tempfile.TemporaryDirectory() as td:
            nnue_path = Path(td) / "test_v3.nnue"
            nnue_path.write_bytes(nnue_bytes)
            cmds = [f"setoption name EvalFile value {nnue_path}"]
            for fen in test_fens:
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
            cpp_evals = [
                int(line.split()[2])
                for line in proc.stdout.splitlines()
                if line.startswith("eval nnue ")
            ]
            self.assertEqual(len(cpp_evals), len(test_fens))
            for fen, cpp_cp in zip(test_fens, cpp_evals):
                py_cp = evaluate_nnue_v3_fen(nnue_bytes, fen)
                self.assertEqual(cpp_cp, py_cp, f"Mismatch on FEN {fen}: cpp={cpp_cp} py={py_cp}")


if __name__ == "__main__":
    unittest.main()

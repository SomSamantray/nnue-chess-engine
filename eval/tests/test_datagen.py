from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[1]
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from datagen_selfplay import decode_bullet_record, run_datagen, validate_bullet_data_file

ROOT = Path(__file__).resolve().parents[2]
ENGINE_BIN = ROOT / "engine" / "build" / "nnue-chess"
EVAL_V3 = ROOT / "weights" / "best_v3.nnue"


class TestSelfPlayDatagen(unittest.TestCase):
    def test_native_cpp_datagen_bulletformat_roundtrip(self) -> None:
        self.assertTrue(ENGINE_BIN.exists(), f"Missing binary: {ENGINE_BIN}")
        self.assertTrue(EVAL_V3.exists(), f"Missing eval: {EVAL_V3}")
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "rl_smoke.data"
            final_path, stats = run_datagen(
                engine_bin=ENGINE_BIN,
                eval_file=EVAL_V3,
                out_path=out,
                positions=256,
                threads=2,
                nodes=600,
                hash_mb=8,
                seed=12345,
            )
            self.assertEqual(final_path, out)
            self.assertEqual(stats["total_positions"], 256)
            self.assertEqual(out.stat().st_size, 256 * 32)
            # Spot-check every record decodes cleanly with valid STM-oriented pieces & kings
            raw = out.read_bytes()
            for idx in range(256):
                rec = decode_bullet_record(raw[idx * 32 : (idx + 1) * 32])
                self.assertIn(rec["result"], (0, 1, 2))
                self.assertEqual(rec["extra"], b"\x00\x00\x00")
            # Re-validate explicitly
            reval = validate_bullet_data_file(out)
            self.assertEqual(reval["checked"], 256)


if __name__ == "__main__":
    unittest.main()

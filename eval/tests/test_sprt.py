"""Unit tests for fastchess SPRT command builder and output parser."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sprt import (  # noqa: E402
    build_sprt_command,
    parse_fastchess_output,
    parse_kv_options,
    scale_time_control,
)


class TestSprtRunner(unittest.TestCase):
    def test_scale_time_control_base_and_inc(self) -> None:
        self.assertEqual(scale_time_control("60+0.6", 1.0), "60+0.6")
        self.assertEqual(scale_time_control("60+0.6", 0.5), "30.000+0.3000")
        self.assertEqual(scale_time_control("10", 0.8), "8.000")
        with self.assertRaises(ValueError):
            scale_time_control("10+0.1", 0.0)

    def test_build_sprt_command_asymmetric_and_threads(self) -> None:
        cmd = build_sprt_command(
            fastchess_bin=Path("/usr/local/bin/fastchess"),
            new_engine=Path("/tmp/new"),
            base_engine=Path("/tmp/base"),
            openings=Path("/tmp/book.epd"),
            new_eval=Path("/tmp/best_v3.nnue"),
            base_eval=Path("/tmp/best_v2.nnue"),
            new_threads=4,
            base_threads=1,
            tc="60+0.6",
            new_tc_scale=0.85,
            elo0=-10.0,
            elo1=0.0,
            max_games=400,
            concurrency=6,
            use_sprt=True,
        )
        self.assertIn("tc=51.000+0.5100", cmd)
        self.assertIn("tc=60+0.6", cmd)
        self.assertIn("option.Threads=4", cmd)
        self.assertIn("-sprt", cmd)
        self.assertIn("elo0=-10.0", cmd)
        self.assertIn("elo1=0.0", cmd)
        self.assertIn("200", cmd)  # 400 games => 200 paired rounds

    def test_parse_h1_verdict_and_metrics(self) -> None:
        sample = """
Results of New vs Base (10+0.1, NULL, 64MB, sprt.epd):
Elo: 72.18 +/- 34.12, nElo: 88.40 +/- 41.20
Games: 200, Wins: 82, Losses: 41, Draws: 77, Points: 120.5 (60.25 %)
LLR: 2.98 (101.4%) (-2.94, 2.94) [0.00, 10.00]
"""
        res = parse_fastchess_output(sample, use_sprt=True, returncode=0)
        self.assertEqual(res.verdict, "H1")
        self.assertEqual((res.wins, res.losses, res.draws, res.games), (82, 41, 77, 200))
        self.assertAlmostEqual(res.elo or 0.0, 72.18, places=2)
        self.assertAlmostEqual(res.llr or 0.0, 2.98, places=2)
        self.assertEqual(res.crashes, 0)
        self.assertEqual(res.forfeits, 0)

    def test_parse_h0_and_forfeit_detection(self) -> None:
        sample = """
Warning: New loses on time
Elo: -81.40 +/- nan
Games: 100, Wins: 12, Losses: 35, Draws: 53, Points: 38.5 (38.50 %)
LLR: -2.97 (-101.0%) (-2.94, 2.94) [0.00, 10.00]
"""
        res = parse_fastchess_output(sample, use_sprt=True, returncode=0)
        self.assertEqual(res.verdict, "H0")
        self.assertIsNone(res.elo_err)
        self.assertEqual(res.forfeits, 1)
        self.assertEqual(res.games, 100)

    def test_parse_kv_options(self) -> None:
        self.assertEqual(parse_kv_options(["LMRBase=80", "AspWindow=30"]), {"LMRBase": "80", "AspWindow": "30"})
        with self.assertRaises(ValueError):
            parse_kv_options(["BadOption"])


if __name__ == "__main__":
    unittest.main()

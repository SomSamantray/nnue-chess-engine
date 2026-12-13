"""Unit and live-engine smoke tests for eval/gauntlet.py, match_runner.py, and tune_spsa.py."""

from __future__ import annotations

import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = REPO_ROOT / "eval"
ENGINE_BIN = REPO_ROOT / "engine" / "build" / "nnue-chess"

if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from gauntlet import build_fastchess_command, compute_elo_and_ci
from match_runner import UCIPlayerConfig, UCIProcess, play_single_game, run_match
from tune_spsa import (
    DEFAULT_SPECS,
    DEFAULT_TUNING_BOOK,
    load_checkpoint,
    save_checkpoint,
    spsa_perturb,
    spsa_update,
)


class TestEvalTools(unittest.TestCase):
    def test_elo_and_r7_gate_bounds(self) -> None:
        # 50% score vs 2600 opponent -> 0 diff, CI low < 2600 -> fails strict R7 gate
        rep_even = compute_elo_and_ci(100, 200, 100, opponent_elo=2600.0)
        self.assertAlmostEqual(rep_even.elo_diff, 0.0, places=1)
        self.assertFalse(rep_even.passes_r7_gate)

        # Strong score (220W/120D/60L = 70%) vs 2550 -> ~2697 Elo, CI low > 2600 -> passes R7
        rep_pass = compute_elo_and_ci(220, 120, 60, opponent_elo=2550.0)
        self.assertGreater(rep_pass.ci95_low, 2600.0)
        self.assertTrue(rep_pass.passes_r7_gate)

        # Any crash or insufficient games fails R7 gate
        rep_crash = compute_elo_and_ci(220, 120, 60, opponent_elo=2550.0, crashes=1)
        self.assertFalse(rep_crash.passes_r7_gate)
        rep_small = compute_elo_and_ci(80, 10, 10, opponent_elo=2600.0)
        self.assertFalse(rep_small.passes_r7_gate)

    def test_spsa_step_bounds(self) -> None:
        rng = random.Random(42)
        theta = {k: s.default for k, s in DEFAULT_SPECS.items()}
        tp, tm, signs = spsa_perturb(theta, DEFAULT_SPECS, iteration=5, rng=rng)
        updated = spsa_update(theta, DEFAULT_SPECS, signs, net_score_plus_minus=0.5, iteration=5)
        for name, spec in DEFAULT_SPECS.items():
            self.assertGreaterEqual(tp[name], spec.min_val)
            self.assertLessEqual(tp[name], spec.max_val)
            self.assertGreaterEqual(tm[name], spec.min_val)
            self.assertLessEqual(tm[name], spec.max_val)
            self.assertNotEqual(int(round(tp[name])), int(round(tm[name])))
            self.assertGreaterEqual(updated[name], spec.min_val)
            self.assertLessEqual(updated[name], spec.max_val)

    def test_spsa_expanded_specs_and_checkpoint_roundtrip(self) -> None:
        self.assertEqual(len(DEFAULT_SPECS), 50)
        core_expected = {
            "RFPMargin",
            "NMPBaseRed",
            "LMRBase",
            "LMRDiv",
            "AspWindow",
            "DeltaMargin",
            "FutilityMargin",
            "RazoringMargin",
            "ProbCutMargin",
            "LMPBase",
            "CorrHistWeight",
        }
        self.assertTrue(core_expected.issubset(set(DEFAULT_SPECS.keys())))
        for name in DEFAULT_SPECS:
            lower = name.lower()
            for forbidden in ("time", "clock", "overhead", "inc", "ponder"):
                self.assertNotIn(forbidden, lower, f"Time-management param leaked into short-TC SPSA: {name}")
        self.assertEqual(DEFAULT_TUNING_BOOK.name, "tuning.epd")

        # Verify every single SPSA param matches exact UCI option defaults & bounds advertised by C++ binary
        if ENGINE_BIN.exists():
            import subprocess
            out = subprocess.check_output([str(ENGINE_BIN)], input="uci\nquit\n", text=True)
            for name, spec in DEFAULT_SPECS.items():
                expected_line = (
                    f"option name {name} type spin default {int(spec.default)} "
                    f"min {int(spec.min_val)} max {int(spec.max_val)}"
                )
                self.assertIn(expected_line, out, f"C++/Python SPSA spec mismatch for {name}")

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "spsa_state.json"
            state = {
                "iteration": 12,
                "total_games": 240,
                "theta": {k: s.default + 1.5 for k, s in DEFAULT_SPECS.items()},
                "params": {k: int(round(s.default + 1.5)) for k, s in DEFAULT_SPECS.items()},
                "history": [{"iteration": 12, "wins": 11, "draws": 6, "losses": 3}],
            }
            save_checkpoint(ckpt, state)
            self.assertTrue(ckpt.exists())
            loaded = load_checkpoint(ckpt, DEFAULT_SPECS)
            self.assertEqual(loaded["iteration"], 12)
            self.assertEqual(loaded["total_games"], 240)
            self.assertEqual(len(loaded["history"]), 1)
            for name, spec in DEFAULT_SPECS.items():
                self.assertGreaterEqual(loaded["theta"][name], spec.min_val)
                self.assertLessEqual(loaded["theta"][name], spec.max_val)

    def test_fastchess_command_construction(self) -> None:
        cmd = build_fastchess_command(
            engine_bin=ENGINE_BIN,
            eval_file=Path("weights/best.nnue"),
            opponent_bin=Path("stockfish"),
            opponent_elo=2600,
            openings_epd=EVAL_DIR / "openings.epd",
            games=400,
        )
        joined = " ".join(cmd)
        self.assertIn("option.UCI_Elo=2600", joined)
        self.assertIn("option.EvalFile=weights/best.nnue", joined)
        self.assertIn("-rounds 200", joined)

    def test_live_compiled_uci_engine_smoke_match(self) -> None:
        self.assertTrue(ENGINE_BIN.exists(), f"Missing compiled binary at {ENGINE_BIN}")
        openings = ["rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"]
        summary = run_match(
            UCIPlayerConfig(binary=ENGINE_BIN, options={"Hash": "16"}, movetime_ms=20),
            UCIPlayerConfig(binary=ENGINE_BIN, options={"Hash": "16"}, movetime_ms=20),
            openings=openings,
            max_plies=40,
        )
        self.assertEqual(summary.games_played, 2)
        self.assertEqual(summary.crashes, 0)
        self.assertEqual(summary.forfeits, 0)

    def test_checkmate_scored_as_win_not_draw(self) -> None:
        self.assertTrue(ENGINE_BIN.exists(), f"Missing compiled binary at {ENGINE_BIN}")
        cfg = UCIPlayerConfig(binary=ENGINE_BIN, options={"Hash": "16"}, movetime_ms=40)
        pw = UCIProcess(cfg)
        pb = UCIProcess(cfg)
        try:
            # Forced mate in 1 for White: Qg7#
            res_w, crashed = play_single_game(pw, pb, start_fen="7k/5Q2/6K1/8/8/8/8/8 w - - 0 1", max_plies=10)
            self.assertFalse(crashed)
            self.assertEqual(res_w, 1)
        finally:
            pw.close()
            pb.close()


if __name__ == "__main__":
    unittest.main()

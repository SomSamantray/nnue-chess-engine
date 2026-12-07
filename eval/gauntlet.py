"""Baseline-first calibrated Elo verification gauntlet (R6, R7).

Supports:
  1. External `fastchess` or `cutechess-cli` calibrated 400+ game CCRL gauntlets.
  2. Built-in zero-dependency Python UCI smoke runner (`eval/match_runner.py`).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

from match_runner import UCIPlayerConfig, run_match


@dataclass(frozen=True)
class EloReport:
    wins: int
    draws: int
    losses: int
    total_games: int
    score_ratio: float
    opponent_elo: float
    elo_diff: float
    estimated_elo: float
    ci95_half_width: float
    ci95_low: float
    ci95_high: float
    crashes: int
    forfeits: int
    passes_r7_gate: bool


def _elo_from_score(p: float) -> float:
    p_clamped = max(1e-6, min(1.0 - 1e-6, p))
    return -400.0 * math.log10(1.0 / p_clamped - 1.0)


def compute_elo_and_ci(
    wins: int,
    draws: int,
    losses: int,
    opponent_elo: float,
    crashes: int = 0,
    forfeits: int = 0,
    min_games: int = 400,
    target_elo: float = 2600.0,
) -> EloReport:
    total = wins + draws + losses
    if total <= 0:
        raise ValueError("Total games must be > 0")

    score = (wins + 0.5 * draws) / total
    # Sample variance for trinomial W/D/L game outcomes
    var = (
        wins * (1.0 - score) ** 2
        + draws * (0.5 - score) ** 2
        + losses * (0.0 - score) ** 2
    ) / total
    se = math.sqrt(max(1e-12, var / total))
    z95 = 1.959963984540054

    p_low = max(1e-6, score - z95 * se)
    p_high = min(1.0 - 1e-6, score + z95 * se)

    elo_diff = _elo_from_score(score)
    elo_low = opponent_elo + _elo_from_score(p_low)
    elo_high = opponent_elo + _elo_from_score(p_high)
    est_elo = opponent_elo + elo_diff
    half_width = 0.5 * (elo_high - elo_low)

    passes = (
        total >= min_games
        and elo_low >= target_elo
        and crashes == 0
        and forfeits == 0
    )

    return EloReport(
        wins=wins,
        draws=draws,
        losses=losses,
        total_games=total,
        score_ratio=round(score, 4),
        opponent_elo=opponent_elo,
        elo_diff=round(elo_diff, 1),
        estimated_elo=round(est_elo, 1),
        ci95_half_width=round(half_width, 1),
        ci95_low=round(elo_low, 1),
        ci95_high=round(elo_high, 1),
        crashes=crashes,
        forfeits=forfeits,
        passes_r7_gate=passes,
    )


def build_fastchess_command(
    engine_bin: Path,
    eval_file: Optional[Path],
    opponent_bin: Path,
    opponent_elo: int,
    openings_epd: Path,
    games: int = 400,
    tc: str = "10+0.1",
    hash_mb: int = 64,
    concurrency: int = 1,
) -> list[str]:
    runner = shutil.which("fastchess") or shutil.which("cutechess-cli") or "fastchess"
    cmd = [
        runner,
        "-engine",
        f"cmd={engine_bin}",
        "name=NNUE-Chess",
        f"option.Hash={hash_mb}",
    ]
    if eval_file is not None:
        cmd.append(f"option.EvalFile={eval_file}")

    cmd.extend([
        "-engine",
        f"cmd={opponent_bin}",
        f"name=Ref-{opponent_elo}",
        f"option.Hash={hash_mb}",
        "option.Threads=1",
        "option.UCI_LimitStrength=true",
        f"option.UCI_Elo={opponent_elo}",
        "-each",
        "proto=uci",
        f"tc={tc}",
        "-openings",
        f"file={openings_epd}",
        "format=epd",
        "order=random",
        "-rounds",
        str(max(1, games // 2)),
        "-games",
        "2",
        "-repeat",
        "-concurrency",
        str(concurrency),
    ])
    return cmd


def main() -> None:
    ap = argparse.ArgumentParser(description="Run local Elo verification gauntlet (R6, R7).")
    ap.add_argument("--mode", choices=["smoke", "fastchess-cmd"], default="smoke")
    ap.add_argument("--engine", type=Path, required=True)
    ap.add_argument("--evalfile", type=Path, default=None)
    ap.add_argument("--opponent", type=Path, default=None)
    ap.add_argument("--opponent-elo", type=int, default=2600)
    ap.add_argument("--openings", type=Path, default=Path(__file__).parent / "openings.epd")
    ap.add_argument("--games", type=int, default=400)
    ap.add_argument("--movetime-ms", type=int, default=30)
    args = ap.parse_args()

    if args.mode == "fastchess-cmd":
        opp = args.opponent or Path("stockfish")
        cmd = build_fastchess_command(
            engine_bin=args.engine,
            eval_file=args.evalfile,
            opponent_bin=opp,
            opponent_elo=args.opponent_elo,
            openings_epd=args.openings,
            games=args.games,
        )
        print(" ".join(cmd))
        return

    opp_bin = args.opponent or args.engine
    opts_a = {"Hash": "32"}
    if args.evalfile:
        opts_a["EvalFile"] = str(args.evalfile)
    opts_b = {"Hash": "32"}
    if args.opponent is not None:
        opts_b.update({
            "Threads": "1",
            "UCI_LimitStrength": "true",
            "UCI_Elo": str(args.opponent_elo),
        })

    base_fens = [
        line.strip()
        for line in args.openings.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    pairs_needed = max(1, args.games // 2)
    fens = [base_fens[i % len(base_fens)] for i in range(pairs_needed)]

    summary = run_match(
        UCIPlayerConfig(binary=args.engine, options=opts_a, movetime_ms=args.movetime_ms),
        UCIPlayerConfig(binary=opp_bin, options=opts_b, movetime_ms=args.movetime_ms),
        openings=fens,
    )
    report = compute_elo_and_ci(
        summary.wins,
        summary.draws,
        summary.losses,
        opponent_elo=float(args.opponent_elo),
        crashes=summary.crashes,
        forfeits=summary.forfeits,
        min_games=args.games,
    )
    print(json.dumps(asdict(report), indent=2))


if __name__ == "__main__":
    main()

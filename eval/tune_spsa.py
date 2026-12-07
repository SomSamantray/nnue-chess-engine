"""Conditional SPSA search-parameter tuner (R6).

Runs ONLY when baseline Elo falls short of the R7 2600+ CCRL target.
Tunes exposed UCI search options (`RFPMargin`, `NMPBaseRed`, `LMRBase`, `LMRDiv`,
`AspWindow`, `DeltaMargin`) using simultaneous perturbation stochastic approximation.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

from match_runner import UCIPlayerConfig, run_match


@dataclass(frozen=True)
class ParamSpec:
    name: str
    default: float
    min_val: float
    max_val: float
    c_step: float
    r_step: float


DEFAULT_SPECS: Dict[str, ParamSpec] = {
    "RFPMargin": ParamSpec("RFPMargin", 90.0, 30.0, 250.0, 12.0, 4.0),
    "NMPBaseRed": ParamSpec("NMPBaseRed", 3.0, 1.0, 5.0, 1.2, 0.2),
    "LMRBase": ParamSpec("LMRBase", 75.0, 0.0, 200.0, 10.0, 3.0),
    "LMRDiv": ParamSpec("LMRDiv", 225.0, 100.0, 400.0, 15.0, 5.0),
    "AspWindow": ParamSpec("AspWindow", 35.0, 10.0, 150.0, 8.0, 2.5),
    "DeltaMargin": ParamSpec("DeltaMargin", 200.0, 50.0, 500.0, 20.0, 6.0),
}


def spsa_perturb(
    theta: Dict[str, float],
    specs: Dict[str, ParamSpec],
    iteration: int,
    rng: random.Random,
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, int]]:
    """Generate +delta and -delta parameter vectors with guaranteed integer separation."""
    gamma = 0.101
    scale_c = (iteration + 1) ** (-gamma)
    theta_plus: Dict[str, float] = {}
    theta_minus: Dict[str, float] = {}
    signs: Dict[str, int] = {}

    for name, spec in specs.items():
        sign = 1 if rng.random() < 0.5 else -1
        signs[name] = sign
        mag = max(0.6, spec.c_step * scale_c)
        delta = mag * sign
        p_val = max(spec.min_val, min(spec.max_val, theta[name] + delta))
        m_val = max(spec.min_val, min(spec.max_val, theta[name] - delta))
        if int(round(p_val)) == int(round(m_val)):
            p_val = max(spec.min_val, min(spec.max_val, theta[name] + sign))
            m_val = max(spec.min_val, min(spec.max_val, theta[name] - sign))
        theta_plus[name] = p_val
        theta_minus[name] = m_val

    return theta_plus, theta_minus, signs


def spsa_update(
    theta: Dict[str, float],
    specs: Dict[str, ParamSpec],
    signs: Dict[str, int],
    net_score_plus_minus: float,
    iteration: int,
) -> Dict[str, float]:
    """Update parameter vector from match result (+1..0..-1 for theta_plus vs theta_minus)."""
    alpha = 0.602
    scale_a = (iteration + 10) ** (-alpha)
    updated: Dict[str, float] = {}
    for name, spec in specs.items():
        step = spec.r_step * scale_a * net_score_plus_minus * signs[name]
        updated[name] = max(spec.min_val, min(spec.max_val, theta[name] + step))
    return updated


def format_uci_options(theta: Dict[str, float], evalfile: Path | None = None) -> Dict[str, str]:
    opts = {"Hash": "32"}
    if evalfile is not None:
        opts["EvalFile"] = str(evalfile)
    for k, v in theta.items():
        opts[k] = str(int(round(v)))
    return opts


def main() -> None:
    ap = argparse.ArgumentParser(description="Conditional SPSA tuner for search parameters.")
    ap.add_argument("--engine", type=Path, required=True)
    ap.add_argument("--evalfile", type=Path, default=None)
    ap.add_argument("--openings", type=Path, default=Path(__file__).parent / "openings.epd")
    ap.add_argument("--baseline-elo-ci-low", type=float, default=None)
    ap.add_argument("--target-ccrl", type=float, default=2600.0)
    ap.add_argument("--iterations", type=int, default=20)
    ap.add_argument("--pairs-per-iter", type=int, default=2)
    ap.add_argument("--movetime-ms", type=int, default=30)
    ap.add_argument("--output", type=Path, default=Path("tuned_params.json"))
    args = ap.parse_args()

    if args.baseline_elo_ci_low is not None and args.baseline_elo_ci_low >= args.target_ccrl:
        print(
            f"Baseline CI lower bound ({args.baseline_elo_ci_low:.1f}) already meets "
            f"R7 target ({args.target_ccrl:.1f}). Skipping automated SPSA tuning."
        )
        return

    openings = [
        line.strip()
        for line in args.openings.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rng = random.Random(20261207)
    theta = {k: s.default for k, s in DEFAULT_SPECS.items()}

    for it in range(args.iterations):
        tp, tm, signs = spsa_perturb(theta, DEFAULT_SPECS, it, rng)
        sample_openings = rng.sample(openings, min(args.pairs_per_iter, len(openings)))
        summary = run_match(
            UCIPlayerConfig(binary=args.engine, options=format_uci_options(tp, args.evalfile), movetime_ms=args.movetime_ms),
            UCIPlayerConfig(binary=args.engine, options=format_uci_options(tm, args.evalfile), movetime_ms=args.movetime_ms),
            openings=sample_openings,
            max_plies=100,
        )
        net = (summary.wins - summary.losses) / max(1, summary.games_played)
        theta = spsa_update(theta, DEFAULT_SPECS, signs, net, it)
        rounded = {k: int(round(v)) for k, v in theta.items()}
        print(f"[SPSA {it + 1}/{args.iterations}] W={summary.wins} D={summary.draws} L={summary.losses} params={rounded}")

    final = {k: int(round(v)) for k, v in theta.items()}
    args.output.write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    print(f"Saved tuned search parameters to {args.output}")


if __name__ == "__main__":
    main()

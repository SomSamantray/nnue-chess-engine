"""Multi-core SPSA search-parameter tuner.

Tunes exposed search-only UCI spin options using simultaneous perturbation
stochastic approximation (SPSA). Supports both the fast multi-core `fastchess`
backend (recommended for 10,000+ game overnight tuning) and the built-in
Python match runner fallback.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from match_runner import UCIPlayerConfig, run_match
from sprt import build_sprt_command, parse_fastchess_output, resolve_fastchess

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_TUNING_BOOK = EVAL_DIR / "books" / "tuning.epd"
FALLBACK_BOOK = EVAL_DIR / "openings.epd"


@dataclass(frozen=True)
class ParamSpec:
    name: str
    default: float
    min_val: float
    max_val: float
    c_step: float
    r_step: float


# Search-only UCI parameters (excludes time-management constants so short-TC
# tuning never overfits Blitz/Rapid clock allocation).
DEFAULT_SPECS: Dict[str, ParamSpec] = {
    "RFPMargin": ParamSpec("RFPMargin", 85.0, 30.0, 250.0, 12.0, 4.0),
    "NMPBaseRed": ParamSpec("NMPBaseRed", 3.0, 1.0, 5.0, 1.2, 0.2),
    "LMRBase": ParamSpec("LMRBase", 75.0, 0.0, 200.0, 10.0, 3.0),
    "LMRDiv": ParamSpec("LMRDiv", 225.0, 100.0, 400.0, 15.0, 5.0),
    "AspWindow": ParamSpec("AspWindow", 35.0, 10.0, 150.0, 8.0, 2.5),
    "DeltaMargin": ParamSpec("DeltaMargin", 200.0, 50.0, 500.0, 20.0, 6.0),
    "FutilityMargin": ParamSpec("FutilityMargin", 120.0, 40.0, 300.0, 15.0, 5.0),
    "RazoringMargin": ParamSpec("RazoringMargin", 280.0, 100.0, 600.0, 25.0, 8.0),
    "ProbCutMargin": ParamSpec("ProbCutMargin", 200.0, 80.0, 450.0, 20.0, 6.0),
    "LMPBase": ParamSpec("LMPBase", 3.0, 1.0, 10.0, 1.2, 0.3),
    "CorrHistWeight": ParamSpec("CorrHistWeight", 128.0, 32.0, 256.0, 16.0, 5.0),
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


def format_uci_options(
    theta: Dict[str, float],
    evalfile: Optional[Path] = None,
    hash_mb: int = 32,
) -> Dict[str, str]:
    opts = {"Hash": str(hash_mb)}
    if evalfile is not None:
        opts["EvalFile"] = str(evalfile)
    for k, v in theta.items():
        opts[k] = str(int(round(v)))
    return opts


def format_search_only_options(theta: Dict[str, float]) -> Dict[str, str]:
    return {k: str(int(round(v))) for k, v in theta.items()}


def save_checkpoint(path: Path, state: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def load_checkpoint(path: Path, specs: Dict[str, ParamSpec]) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    raw_theta = data.get("theta", data.get("params", data))
    theta: Dict[str, float] = {}
    for name, spec in specs.items():
        val = float(raw_theta.get(name, spec.default))
        theta[name] = max(spec.min_val, min(spec.max_val, val))
    return {
        "iteration": int(data.get("iteration", 0)),
        "total_games": int(data.get("total_games", 0)),
        "theta": theta,
        "history": list(data.get("history", [])),
    }


def run_fastchess_iteration(
    *,
    fastchess_bin: Path,
    engine: Path,
    evalfile: Optional[Path],
    theta_plus: Dict[str, float],
    theta_minus: Dict[str, float],
    sample_openings: Sequence[str],
    tc: str,
    concurrency: int,
    hash_mb: int,
    threads: int,
) -> Tuple[int, int, int, int, int]:
    """Play a paired mini-match of `2 * len(sample_openings)` games via fastchess."""
    with tempfile.NamedTemporaryFile("w", suffix=".epd", delete=False, encoding="utf-8") as tf:
        tf.write("\n".join(sample_openings) + "\n")
        tmp_epd = Path(tf.name)

    try:
        cmd = build_sprt_command(
            fastchess_bin=fastchess_bin,
            new_engine=engine.resolve(),
            base_engine=engine.resolve(),
            openings=tmp_epd,
            new_name="SPSA_Plus",
            base_name="SPSA_Minus",
            new_eval=evalfile.resolve() if evalfile else None,
            base_eval=evalfile.resolve() if evalfile else None,
            new_threads=threads,
            base_threads=threads,
            new_hash=hash_mb,
            base_hash=hash_mb,
            new_options=format_search_only_options(theta_plus),
            base_options=format_search_only_options(theta_minus),
            tc=tc,
            max_games=len(sample_openings) * 2,
            concurrency=concurrency,
            use_sprt=False,
            book_format="epd",
        )
        proc = subprocess.run(cmd, capture_output=True, text=True)
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        res = parse_fastchess_output(
            combined,
            use_sprt=False,
            returncode=proc.returncode,
            command=cmd,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"fastchess failed (rc={proc.returncode}): {combined[-1000:]}")
        return res.wins, res.draws, res.losses, res.crashes, res.forfeits
    finally:
        tmp_epd.unlink(missing_ok=True)


def default_openings_path() -> Path:
    return DEFAULT_TUNING_BOOK if DEFAULT_TUNING_BOOK.exists() else FALLBACK_BOOK


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-core SPSA tuner for search parameters.")
    ap.add_argument("--engine", type=Path, required=True)
    ap.add_argument("--evalfile", type=Path, default=None)
    ap.add_argument("--openings", type=Path, default=None)
    ap.add_argument("--backend", choices=["fastchess", "python"], default="fastchess")
    ap.add_argument("--fastchess", type=Path, default=None)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--hash", type=int, default=32)
    ap.add_argument("--tc", default="4+0.04")
    ap.add_argument("--baseline-elo-ci-low", type=float, default=None)
    ap.add_argument("--target-ccrl", type=float, default=2600.0)
    ap.add_argument("--iterations", type=int, default=500)
    ap.add_argument("--pairs-per-iter", type=int, default=10)
    ap.add_argument("--movetime-ms", type=int, default=30)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--resume", action="store_true", help="Resume from existing --output JSON checkpoint.")
    ap.add_argument("--output", type=Path, default=Path("weights/spsa_tuned.json"))
    args = ap.parse_args()

    if args.baseline_elo_ci_low is not None and args.baseline_elo_ci_low >= args.target_ccrl:
        print(
            f"Baseline CI lower bound ({args.baseline_elo_ci_low:.1f}) already meets "
            f"target ({args.target_ccrl:.1f}). Skipping automated SPSA tuning."
        )
        return

    openings_path = args.openings if args.openings is not None else default_openings_path()
    if openings_path.name == "validation.epd":
        raise SystemExit(
            "Refusing to tune on held-out validation.epd; pass eval/books/tuning.epd instead."
        )
    openings = [
        line.strip()
        for line in openings_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not openings:
        raise SystemExit(f"No openings found in {openings_path}")

    fastchess_bin: Optional[Path] = None
    if args.backend == "fastchess":
        fastchess_bin = resolve_fastchess(args.fastchess)

    start_iter = 0
    total_games = 0
    history: List[Dict[str, Any]] = []
    theta = {k: s.default for k, s in DEFAULT_SPECS.items()}

    if args.resume and args.output.exists():
        loaded = load_checkpoint(args.output, DEFAULT_SPECS)
        start_iter = loaded["iteration"]
        total_games = loaded["total_games"]
        theta = loaded["theta"]
        history = loaded["history"]
        print(f"Resuming SPSA from iteration {start_iter} ({total_games} games) via {args.output}")

    for it in range(start_iter, args.iterations):
        iter_rng = random.Random(args.seed + it * 1009)
        tp, tm, signs = spsa_perturb(theta, DEFAULT_SPECS, it, iter_rng)
        sample_openings = iter_rng.sample(openings, min(args.pairs_per_iter, len(openings)))

        if args.backend == "fastchess":
            assert fastchess_bin is not None
            wins, draws, losses, crashes, forfeits = run_fastchess_iteration(
                fastchess_bin=fastchess_bin,
                engine=args.engine,
                evalfile=args.evalfile,
                theta_plus=tp,
                theta_minus=tm,
                sample_openings=sample_openings,
                tc=args.tc,
                concurrency=args.concurrency,
                hash_mb=args.hash,
                threads=args.threads,
            )
        else:
            summary = run_match(
                UCIPlayerConfig(
                    binary=args.engine,
                    options=format_uci_options(tp, args.evalfile, hash_mb=args.hash),
                    movetime_ms=args.movetime_ms,
                ),
                UCIPlayerConfig(
                    binary=args.engine,
                    options=format_uci_options(tm, args.evalfile, hash_mb=args.hash),
                    movetime_ms=args.movetime_ms,
                ),
                openings=sample_openings,
                max_plies=100,
            )
            wins, draws, losses = summary.wins, summary.draws, summary.losses
            crashes, forfeits = summary.crashes, summary.forfeits

        games = wins + draws + losses
        total_games += games
        net = (wins - losses) / max(1, games)
        theta = spsa_update(theta, DEFAULT_SPECS, signs, net, it)
        rounded = {k: int(round(v)) for k, v in theta.items()}

        history.append(
            {
                "iteration": it + 1,
                "wins": wins,
                "draws": draws,
                "losses": losses,
                "crashes": crashes,
                "forfeits": forfeits,
                "net": round(net, 4),
            }
        )
        state = {
            "iteration": it + 1,
            "total_games": total_games,
            "backend": args.backend,
            "tc": args.tc,
            "openings": str(openings_path),
            "seed": args.seed,
            "theta": {k: round(v, 4) for k, v in theta.items()},
            "params": rounded,
            "history": history[-200:],
        }
        save_checkpoint(args.output, state)
        print(
            f"[SPSA {it + 1}/{args.iterations} | games={total_games}] "
            f"W={wins} D={draws} L={losses} crashes={crashes} forfeits={forfeits} params={rounded}",
            flush=True,
        )

    print(f"Saved tuned search parameters to {args.output} ({total_games} total games)")


if __name__ == "__main__":
    main()

"""fastchess SPRT and calibrated match runner for stage gating.

Supports:
  - Sequential Probability Ratio Test (SPRT) at STC (10+0.1) and LTC (60+0.6).
  - Non-regression SPRT (e.g., elo0=-10, elo1=0) for single-thread SMP checks.
  - Asymmetric time-control scaling (--new-tc-scale) for ARM64 NPS-calibrated
    proxy gating on a faster local workstation.
  - Fixed-game scaling matches (--no-sprt).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence


DEFAULT_FASTCHESS = Path(__file__).parent / "bin" / "fastchess"
DEFAULT_SPRT_BOOK = Path(__file__).parent / "books" / "sprt.epd"


@dataclass(frozen=True)
class SprtResult:
    verdict: str  # "H1", "H0", "INCONCLUSIVE", or "FIXED"
    wins: int
    draws: int
    losses: int
    games: int
    elo: Optional[float]
    elo_err: Optional[float]
    llr: Optional[float]
    crashes: int
    forfeits: int
    returncode: int
    command: List[str]


def scale_time_control(tc: str, scale: float) -> str:
    """Scale a 'base+inc' or 'base' time control string by a positive factor."""
    if scale <= 0.0:
        raise ValueError(f"Time control scale must be > 0, got {scale}")
    if abs(scale - 1.0) < 1e-6:
        return tc
    if "+" in tc:
        base_s, inc_s = tc.split("+", 1)
        base = float(base_s) * scale
        inc = float(inc_s) * scale
        return f"{base:.3f}+{inc:.4f}"
    return f"{float(tc) * scale:.3f}"


def resolve_fastchess(explicit: Optional[Path] = None) -> Path:
    if explicit is not None:
        if not explicit.exists():
            raise FileNotFoundError(f"fastchess binary not found at {explicit}")
        return explicit
    if DEFAULT_FASTCHESS.exists():
        return DEFAULT_FASTCHESS
    found = shutil.which("fastchess")
    if found:
        return Path(found)
    raise FileNotFoundError(
        f"fastchess binary not found at {DEFAULT_FASTCHESS} or on PATH"
    )


def build_sprt_command(
    fastchess_bin: Path,
    new_engine: Path,
    base_engine: Path,
    openings: Path,
    *,
    new_name: str = "New",
    base_name: str = "Base",
    new_eval: Optional[Path] = None,
    base_eval: Optional[Path] = None,
    new_threads: int = 1,
    base_threads: int = 1,
    new_hash: int = 64,
    base_hash: int = 64,
    new_options: Optional[Dict[str, str]] = None,
    base_options: Optional[Dict[str, str]] = None,
    tc: str = "10+0.1",
    new_tc_scale: float = 1.0,
    elo0: float = 0.0,
    elo1: float = 10.0,
    alpha: float = 0.05,
    beta: float = 0.05,
    max_games: int = 2000,
    concurrency: int = 6,
    use_sprt: bool = True,
    book_format: str = "epd",
) -> List[str]:
    new_tc = scale_time_control(tc, new_tc_scale)
    cmd: List[str] = [str(fastchess_bin)]

    # Engine 1 (candidate / new)
    cmd.extend([
        "-engine",
        f"cmd={new_engine}",
        f"name={new_name}",
        f"tc={new_tc}",
        f"option.Hash={new_hash}",
    ])
    if new_threads > 1:
        cmd.append(f"option.Threads={new_threads}")
    if new_eval is not None:
        cmd.append(f"option.EvalFile={new_eval}")
    for k, v in (new_options or {}).items():
        cmd.append(f"option.{k}={v}")

    # Engine 2 (baseline)
    cmd.extend([
        "-engine",
        f"cmd={base_engine}",
        f"name={base_name}",
        f"tc={tc}",
        f"option.Hash={base_hash}",
    ])
    if base_threads > 1:
        cmd.append(f"option.Threads={base_threads}")
    if base_eval is not None:
        cmd.append(f"option.EvalFile={base_eval}")
    for k, v in (base_options or {}).items():
        cmd.append(f"option.{k}={v}")

    rounds = max(1, max_games // 2)
    cmd.extend([
        "-each",
        "proto=uci",
        "timemargin=50",
        "-openings",
        f"file={openings}",
        f"format={book_format}",
        "order=random",
        "-rounds",
        str(rounds),
        "-games",
        "2",
        "-repeat",
        "-concurrency",
        str(max(1, concurrency)),
        "-recover",
        "-draw",
        "movenumber=40",
        "movecount=8",
        "score=15",
        "-resign",
        "movecount=4",
        "score=700",
    ])

    if use_sprt:
        cmd.extend([
            "-sprt",
            f"elo0={elo0}",
            f"elo1={elo1}",
            f"alpha={alpha}",
            f"beta={beta}",
        ])

    return cmd


_FASTCHESS_WDL_RE = re.compile(
    r"Games:\s*(\d+),\s*Wins:\s*(\d+),\s*Losses:\s*(\d+),\s*Draws:\s*(\d+)"
)
_SCORE_RE = re.compile(
    r"Score of .*?:\s*(\d+)\s*-\s*(\d+)\s*-\s*(\d+)"
)
_ELO_RE = re.compile(
    r"(?<![A-Za-z])Elo:\s*([+-]?(?:\d+(?:\.\d+)?|nan|inf))\s*\+/-\s*([+-]?(?:\d+(?:\.\d+)?|nan|inf))",
    flags=re.IGNORECASE,
)
_LLR_RE = re.compile(
    r"LLR:\s*([+-]?\d+(?:\.\d+)?)(?:\s*\([^)]*%\))?\s*\(([+-]?\d+(?:\.\d+)?),\s*([+-]?\d+(?:\.\d+)?)\)"
)


def _safe_float(token: str) -> Optional[float]:
    try:
        val = float(token)
        if val != val or val in (float("inf"), float("-inf")):
            return None
        return val
    except ValueError:
        return None


def parse_fastchess_output(
    output: str,
    *,
    use_sprt: bool = True,
    returncode: int = 0,
    command: Optional[Sequence[str]] = None,
) -> SprtResult:
    wins = draws = losses = 0
    fc_matches = _FASTCHESS_WDL_RE.findall(output)
    if fc_matches:
        _, w_s, l_s, d_s = fc_matches[-1]
        wins, losses, draws = int(w_s), int(l_s), int(d_s)
    else:
        score_matches = _SCORE_RE.findall(output)
        if score_matches:
            w_s, l_s, d_s = score_matches[-1]
            wins, losses, draws = int(w_s), int(l_s), int(d_s)

    elo: Optional[float] = None
    elo_err: Optional[float] = None
    elo_matches = _ELO_RE.findall(output)
    if elo_matches:
        elo = _safe_float(elo_matches[-1][0])
        elo_err = _safe_float(elo_matches[-1][1])

    llr: Optional[float] = None
    llr_low: Optional[float] = None
    llr_high: Optional[float] = None
    llr_matches = _LLR_RE.findall(output)
    if llr_matches:
        llr = _safe_float(llr_matches[-1][0])
        llr_low = _safe_float(llr_matches[-1][1])
        llr_high = _safe_float(llr_matches[-1][2])

    crashes = len(re.findall(r"crashed|disconnect|illegal move", output, flags=re.IGNORECASE))
    forfeits = len(re.findall(r"loses on time|forfeit", output, flags=re.IGNORECASE))

    if not use_sprt:
        verdict = "FIXED"
    elif "H1 was accepted" in output or (
        llr is not None and llr_high is not None and llr >= llr_high
    ):
        verdict = "H1"
    elif "H0 was accepted" in output or (
        llr is not None and llr_low is not None and llr <= llr_low
    ):
        verdict = "H0"
    else:
        verdict = "INCONCLUSIVE"

    return SprtResult(
        verdict=verdict,
        wins=wins,
        draws=draws,
        losses=losses,
        games=wins + draws + losses,
        elo=elo,
        elo_err=elo_err,
        llr=llr,
        crashes=crashes,
        forfeits=forfeits,
        returncode=returncode,
        command=list(command or []),
    )


def parse_kv_options(items: Sequence[str]) -> Dict[str, str]:
    opts: Dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected KEY=VALUE option, got: {item}")
        k, v = item.split("=", 1)
        opts[k.strip()] = v.strip()
    return opts


def main() -> None:
    ap = argparse.ArgumentParser(description="Run fastchess SPRT or calibrated match.")
    ap.add_argument("--fastchess", type=Path, default=None)
    ap.add_argument("--new-engine", type=Path, required=True)
    ap.add_argument("--base-engine", type=Path, required=True)
    ap.add_argument("--new-name", default="New")
    ap.add_argument("--base-name", default="Base")
    ap.add_argument("--new-eval", type=Path, default=None)
    ap.add_argument("--base-eval", type=Path, default=None)
    ap.add_argument("--new-threads", type=int, default=1)
    ap.add_argument("--base-threads", type=int, default=1)
    ap.add_argument("--new-hash", type=int, default=64)
    ap.add_argument("--base-hash", type=int, default=64)
    ap.add_argument("--new-opt", action="append", default=[])
    ap.add_argument("--base-opt", action="append", default=[])
    ap.add_argument("--openings", type=Path, default=DEFAULT_SPRT_BOOK)
    ap.add_argument("--book-format", choices=["epd", "pgn"], default="epd")
    ap.add_argument("--tc", default="10+0.1")
    ap.add_argument("--new-tc-scale", type=float, default=1.0)
    ap.add_argument("--elo0", type=float, default=0.0)
    ap.add_argument("--elo1", type=float, default=10.0)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--beta", type=float, default=0.05)
    ap.add_argument("--max-games", type=int, default=2000)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--no-sprt", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    fc_bin = resolve_fastchess(args.fastchess)
    cmd = build_sprt_command(
        fastchess_bin=fc_bin,
        new_engine=args.new_engine.resolve(),
        base_engine=args.base_engine.resolve(),
        openings=args.openings.resolve(),
        new_name=args.new_name,
        base_name=args.base_name,
        new_eval=args.new_eval.resolve() if args.new_eval else None,
        base_eval=args.base_eval.resolve() if args.base_eval else None,
        new_threads=args.new_threads,
        base_threads=args.base_threads,
        new_hash=args.new_hash,
        base_hash=args.base_hash,
        new_options=parse_kv_options(args.new_opt),
        base_options=parse_kv_options(args.base_opt),
        tc=args.tc,
        new_tc_scale=args.new_tc_scale,
        elo0=args.elo0,
        elo1=args.elo1,
        alpha=args.alpha,
        beta=args.beta,
        max_games=args.max_games,
        concurrency=args.concurrency,
        use_sprt=not args.no_sprt,
        book_format=args.book_format,
    )

    if args.dry_run:
        print(" ".join(cmd))
        return

    chunks = []
    with subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    ) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            chunks.append(line)
            if any(
                k in line
                for k in (
                    "Score of",
                    "Elo:",
                    "LLR:",
                    "Games:",
                    "H1 was",
                    "H0 was",
                    "Warning",
                    "Error",
                    "forfeit",
                    "loses on time",
                    "disconnect",
                    "illegal",
                )
            ):
                sys.stderr.write(line)
                sys.stderr.flush()
        returncode = proc.wait()
    combined = "".join(chunks)
    res = parse_fastchess_output(
        combined,
        use_sprt=not args.no_sprt,
        returncode=returncode,
        command=cmd,
    )
    payload = json.dumps(asdict(res), indent=2)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    if returncode != 0:
        sys.stderr.write(combined[-2000:])
        sys.exit(returncode)


if __name__ == "__main__":
    main()

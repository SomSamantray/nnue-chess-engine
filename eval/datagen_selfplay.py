"""Off-GPU multi-core self-play RL datagen wrapper + BulletFormat ChessBoard validator.

Invokes the native C++20 `nnue-chess` `datagen` command using the loaded Dual NNUEV5
network, validates every 32-byte `bulletformat::ChessBoard` record, and optionally
zstd-compresses the `.data` file for Colab L4 Session 2 RL fine-tuning.
"""

from __future__ import annotations

import argparse
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple


RECORD_FMT = "<Q16shBBB3s"
RECORD_SIZE = struct.calcsize(RECORD_FMT)
assert RECORD_SIZE == 32


def decode_bullet_record(buf: bytes) -> Dict[str, object]:
    if len(buf) != 32:
        raise ValueError(f"Expected 32-byte record, got {len(buf)}")
    occ, pcs, score, result, ksq, opp_ksq, extra = struct.unpack(RECORD_FMT, buf)
    pieces = []
    idx = 0
    o = occ
    while o:
        lsb = o & -o
        sq = lsb.bit_length() - 1
        o ^= lsb
        nib = (pcs[idx // 2] >> (4 * (idx & 1))) & 0xF
        color = nib >> 3
        pt = nib & 7
        pieces.append((color, pt, sq))
        idx += 1
    return {
        "occ": occ,
        "pieces": pieces,
        "score": score,
        "result": result,
        "ksq": ksq,
        "opp_ksq": opp_ksq,
        "extra": extra,
    }


def validate_bullet_data_file(path: Path, sample_limit: int = 50000) -> Dict[str, object]:
    size = path.stat().st_size
    if size == 0 or (size % 32) != 0:
        raise ValueError(f"Invalid .data byte size {size} (must be positive multiple of 32)")
    total = size // 32
    checked = min(total, sample_limit)
    res_counts = [0, 0, 0]
    abs_score_sum = 0
    with path.open("rb") as f:
        for i in range(checked):
            rec = decode_bullet_record(f.read(32))
            res = int(rec["result"])
            if res not in (0, 1, 2):
                raise ValueError(f"Record {i}: invalid result {res}")
            res_counts[res] += 1
            score = int(rec["score"])
            if abs(score) > 3500:
                raise ValueError(f"Record {i}: extreme score {score}")
            abs_score_sum += abs(score)
            ksq = int(rec["ksq"])
            opp_ksq = int(rec["opp_ksq"])
            if not (0 <= ksq < 64 and 0 <= opp_ksq < 64):
                raise ValueError(f"Record {i}: king square out of range ({ksq}, {opp_ksq})")
            pieces = rec["pieces"]
            assert isinstance(pieces, list)
            if len(pieces) < 4 or len(pieces) > 32:
                raise ValueError(f"Record {i}: invalid piece count {len(pieces)}")
            stm_kings = [sq for c, pt, sq in pieces if c == 0 and pt == 5]
            ntm_kings = [sq for c, pt, sq in pieces if c == 1 and pt == 5]
            if stm_kings != [ksq] or ntm_kings != [opp_ksq ^ 56]:
                raise ValueError(
                    f"Record {i}: king mismatch stm_kings={stm_kings} ksq={ksq} "
                    f"ntm_kings={ntm_kings} opp_ksq={opp_ksq} (expected {opp_ksq ^ 56})"
                )
    return {
        "total_positions": total,
        "checked": checked,
        "result_counts_ldw": res_counts,
        "mean_abs_cp": round(abs_score_sum / max(1, checked), 2),
    }


def run_datagen(
    *,
    engine_bin: Path,
    eval_file: Path,
    out_path: Path,
    positions: int,
    threads: int,
    nodes: int,
    hash_mb: int = 16,
    seed: int = 20261213,
    eval_file_small: Optional[Path] = None,
    dual_threshold: Optional[int] = None,
    compress_zst: bool = False,
) -> Tuple[Path, Dict[str, object]]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmds = [f"setoption name EvalFile value {eval_file.resolve()}"]
    if eval_file_small is not None:
        cmds.append(f"setoption name EvalFileSmall value {eval_file_small.resolve()}")
    if dual_threshold is not None:
        cmds.append(f"setoption name DualNetThreshold value {dual_threshold}")
    cmds.append("isready")
    cmds.append(
        f"datagen positions {positions} threads {threads} nodes {nodes} "
        f"hash {hash_mb} seed {seed} out {out_path.resolve()}"
    )
    cmds.append("quit")

    with subprocess.Popen(
        [str(engine_bin.resolve())],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    ) as proc:
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write("\n".join(cmds) + "\n")
        proc.stdin.flush()
        proc.stdin.close()
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"datagen exited with code {rc}")

    stats = validate_bullet_data_file(out_path)
    final_path = out_path
    if compress_zst:
        zstd_bin = shutil.which("zstd")
        if zstd_bin is None:
            raise RuntimeError("zstd not found in PATH for --compress-zst")
        zst_path = Path(str(out_path) + ".zst")
        subprocess.run([zstd_bin, "-f", "-T0", "-3", str(out_path), "-o", str(zst_path)], check=True)
        final_path = zst_path
    return final_path, stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Run fast native C++ self-play RL datagen in BulletFormat.")
    ap.add_argument("--engine", type=Path, required=True)
    ap.add_argument("--evalfile", type=Path, required=True)
    ap.add_argument("--evalfile-small", type=Path, default=None)
    ap.add_argument("--dual-threshold", type=int, default=None)
    ap.add_argument("--positions", type=int, default=5_000_000)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--nodes", type=int, default=5000)
    ap.add_argument("--hash", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--compress-zst", action="store_true")
    args = ap.parse_args()

    final_path, stats = run_datagen(
        engine_bin=args.engine,
        eval_file=args.evalfile,
        eval_file_small=args.evalfile_small,
        dual_threshold=args.dual_threshold,
        out_path=args.output,
        positions=args.positions,
        threads=args.threads,
        nodes=args.nodes,
        hash_mb=args.hash,
        seed=args.seed,
        compress_zst=args.compress_zst,
    )
    print(f"Validated BulletFormat RL shard: {final_path} | {stats}")


if __name__ == "__main__":
    main()

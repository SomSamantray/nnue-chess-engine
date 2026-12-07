"""Convert public scored WDL datasets into compact 32-byte .wbin shards.

Supported input formats:
  1. `text`:  `<FEN> | <score_cp> | <wdl>` (standard Viridithas / bullet / text format)
              where wdl is `0.0`/`0.5`/`1.0` (or `[0.0]`/`[0.5]`/`[1.0]`, `1/2-1/2`, `0`/`1`)
              from side-to-move's perspective (or White's with `--white-relative`).
  2. `bullet`: Bullet 32-byte binary format (STM-normalized `ChessBoard` records).
  3. `synthetic`: Deterministic synthetic WDL shards for fast local/CI smoke tests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import struct
from pathlib import Path
from typing import Iterable, Optional

from shard_format import (
    PIECE_CHAR_TO_CODE,
    RECORD_SIZE,
    pack_fen_record,
    pack_record,
)

BULLET_STRUCT = struct.Struct("<Q16shBBB3s")
assert BULLET_STRUCT.size == 32


def _parse_wdl(tok: str) -> Optional[int]:
    t = tok.strip()
    if t in ("0", "0.0", "[0.0]"):
        return 0
    if t in ("0.5", "[0.5]", "1/2-1/2"):
        return 1
    if t in ("1", "1.0", "[1.0]"):
        return 2
    return None


def convert_text_to_wbin(
    input_path: Path,
    output_dir: Path,
    shard_size: int = 2_000_000,
    max_abs_score: int = 10000,
    white_relative: bool = False,
    limit: Optional[int] = None,
) -> dict:
    """Convert pipe-delimited `<FEN> | <cp> | <wdl>` text file into .wbin shards."""
    output_dir.mkdir(parents=True, exist_ok=True)
    shard_idx = 0
    in_shard = 0
    total_written = 0
    skipped = 0
    manifest_shards = []

    def open_shard(idx: int):
        p = output_dir / f"shard_{idx:04d}.wbin"
        return p, open(p, "wb"), hashlib.sha256()

    cur_path, cur_fh, cur_hash = open_shard(shard_idx)
    try:
        with open(input_path, "r", encoding="utf-8") as fh:
            for line in fh:
                if limit is not None and total_written >= limit:
                    break
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = [p.strip() for p in line.split("|")]
                if len(parts) < 3:
                    skipped += 1
                    continue
                fen, score_str, wdl_str = parts[0], parts[1], parts[2]
                try:
                    score = int(float(score_str))
                except ValueError:
                    skipped += 1
                    continue
                if abs(score) > max_abs_score:
                    skipped += 1
                    continue
                wdl = _parse_wdl(wdl_str)
                if wdl is None:
                    skipped += 1
                    continue

                if white_relative:
                    fen_parts = fen.split()
                    if len(fen_parts) >= 2 and fen_parts[1] == "b":
                        score = -score
                        wdl = 2 - wdl

                try:
                    rec = pack_fen_record(fen, score, wdl)
                except ValueError:
                    skipped += 1
                    continue

                cur_fh.write(rec)
                cur_hash.update(rec)
                in_shard += 1
                total_written += 1

                if in_shard >= shard_size:
                    cur_fh.close()
                    manifest_shards.append({
                        "file": cur_path.name,
                        "records": in_shard,
                        "bytes": in_shard * RECORD_SIZE,
                        "sha256": cur_hash.hexdigest(),
                    })
                    shard_idx += 1
                    in_shard = 0
                    cur_path, cur_fh, cur_hash = open_shard(shard_idx)
    finally:
        cur_fh.close()

    if in_shard > 0:
        manifest_shards.append({
            "file": cur_path.name,
            "records": in_shard,
            "bytes": in_shard * RECORD_SIZE,
            "sha256": cur_hash.hexdigest(),
        })
    elif cur_path.exists():
        cur_path.unlink()

    manifest = {
        "format": "wbin-v1",
        "record_bytes": RECORD_SIZE,
        "total_records": total_written,
        "skipped": skipped,
        "shards": manifest_shards,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def convert_bullet_to_wbin(
    input_path: Path,
    output_dir: Path,
    shard_size: int = 2_000_000,
    max_abs_score: int = 10000,
    limit: Optional[int] = None,
) -> dict:
    """Convert Bullet 32-byte `.data` binary records into `.wbin` shards.

    Bullet's ChessBoard stores pieces STM-normalized (`0..5` = own P..K, `8..13` = opp P..K),
    which maps directly to our `stm=0` (WHITE-normalized) representation.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    shard_idx = 0
    in_shard = 0
    total_written = 0
    skipped = 0
    manifest_shards = []

    def open_shard(idx: int):
        p = output_dir / f"shard_{idx:04d}.wbin"
        return p, open(p, "wb"), hashlib.sha256()

    cur_path, cur_fh, cur_hash = open_shard(shard_idx)
    try:
        with open(input_path, "rb") as fh:
            while True:
                if limit is not None and total_written >= limit:
                    break
                chunk = fh.read(32)
                if len(chunk) < 32:
                    break
                occ, pbytes, score, result, _, _, _ = BULLET_STRUCT.unpack(chunk)
                if abs(score) > max_abs_score or result not in (0, 1, 2):
                    skipped += 1
                    continue

                pieces = []
                bb = occ
                idx = 0
                valid = True
                while bb:
                    lsb = bb & -bb
                    sq = lsb.bit_length() - 1
                    raw_code = (pbytes[idx >> 1] & 0x0F) if (idx & 1) == 0 else ((pbytes[idx >> 1] >> 4) & 0x0F)
                    if 0 <= raw_code <= 5:
                        code = raw_code
                    elif 8 <= raw_code <= 13:
                        code = (raw_code - 8) + 6
                    else:
                        valid = False
                        break
                    pieces.append((sq, code))
                    bb ^= lsb
                    idx += 1

                if not valid or len(pieces) < 2:
                    skipped += 1
                    continue

                rec = pack_record(pieces, stm=0, score=score, result=result)
                cur_fh.write(rec)
                cur_hash.update(rec)
                in_shard += 1
                total_written += 1

                if in_shard >= shard_size:
                    cur_fh.close()
                    manifest_shards.append({
                        "file": cur_path.name,
                        "records": in_shard,
                        "bytes": in_shard * RECORD_SIZE,
                        "sha256": cur_hash.hexdigest(),
                    })
                    shard_idx += 1
                    in_shard = 0
                    cur_path, cur_fh, cur_hash = open_shard(shard_idx)
    finally:
        cur_fh.close()

    if in_shard > 0:
        manifest_shards.append({
            "file": cur_path.name,
            "records": in_shard,
            "bytes": in_shard * RECORD_SIZE,
            "sha256": cur_hash.hexdigest(),
        })
    elif cur_path.exists():
        cur_path.unlink()

    manifest = {
        "format": "wbin-v1",
        "record_bytes": RECORD_SIZE,
        "total_records": total_written,
        "skipped": skipped,
        "shards": manifest_shards,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def generate_synthetic_shards(
    output_dir: Path,
    num_records: int = 8192,
    shard_size: int = 4096,
    seed: int = 20261207,
) -> dict:
    """Generate deterministic material-scored WDL .wbin shards for local/CI smoke tests."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    piece_values = [100, 320, 330, 500, 900, 0]

    manifest_shards = []
    written = 0
    shard_idx = 0
    while written < num_records:
        take = min(shard_size, num_records - written)
        p = output_dir / f"shard_{shard_idx:04d}.wbin"
        h = hashlib.sha256()
        with open(p, "wb") as fh:
            for _ in range(take):
                stm = rng.randint(0, 1)
                squares = rng.sample(range(64), rng.randint(6, 20))
                pieces = [(squares[0], PIECE_CHAR_TO_CODE["K"]), (squares[1], PIECE_CHAR_TO_CODE["k"])]
                mat = 0
                for sq in squares[2:]:
                    rank = sq // 8
                    color = rng.randint(0, 1)
                    pt = rng.randint(0 if 1 <= rank <= 6 else 1, 4)
                    code = color * 6 + pt
                    pieces.append((sq, code))
                    val = piece_values[pt]
                    mat += val if color == 0 else -val
                stm_score = mat if stm == 0 else -mat
                if stm_score > 150:
                    wdl = 2
                elif stm_score < -150:
                    wdl = 0
                else:
                    wdl = 1
                rec = pack_record(pieces, stm=stm, score=stm_score, result=wdl)
                fh.write(rec)
                h.update(rec)
        manifest_shards.append({
            "file": p.name,
            "records": take,
            "bytes": take * RECORD_SIZE,
            "sha256": h.hexdigest(),
        })
        written += take
        shard_idx += 1

    manifest = {
        "format": "wbin-v1",
        "record_bytes": RECORD_SIZE,
        "total_records": written,
        "skipped": 0,
        "shards": manifest_shards,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack chess WDL datasets into 32-byte .wbin shards.")
    ap.add_argument("--mode", choices=["text", "bullet", "synthetic"], required=True)
    ap.add_argument("--input", type=Path, help="Input file path (required for text/bullet)")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--shard-size", type=int, default=2_000_000)
    ap.add_argument("--max-abs-score", type=int, default=10000)
    ap.add_argument("--white-relative", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--num-records", type=int, default=8192)
    args = ap.parse_args()

    if args.mode == "synthetic":
        manifest = generate_synthetic_shards(args.output_dir, num_records=args.num_records, shard_size=args.shard_size)
    elif args.mode == "text":
        if not args.input:
            ap.error("--input is required for text mode")
        manifest = convert_text_to_wbin(
            args.input,
            args.output_dir,
            shard_size=args.shard_size,
            max_abs_score=args.max_abs_score,
            white_relative=args.white_relative,
            limit=args.limit,
        )
    else:
        if not args.input:
            ap.error("--input is required for bullet mode")
        manifest = convert_bullet_to_wbin(
            args.input,
            args.output_dir,
            shard_size=args.shard_size,
            max_abs_score=args.max_abs_score,
            limit=args.limit,
        )

    print(
        f"Packed {manifest['total_records']} records into {len(manifest['shards'])} shard(s) "
        f"(skipped {manifest['skipped']}) at {args.output_dir}"
    )


if __name__ == "__main__":
    main()

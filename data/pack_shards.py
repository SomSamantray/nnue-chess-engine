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
import shutil
import struct
import subprocess
from pathlib import Path
from typing import BinaryIO, Iterable, Optional

import numpy as np

from shard_format import (
    PIECE_CHAR_TO_CODE,
    RECORD_SIZE,
    WBIN_DTYPE,
    pack_fen_record,
    pack_record,
)

BULLET_STRUCT = struct.Struct("<Q16shBBB3s")
assert BULLET_STRUCT.size == 32

BULLET_DTYPE = np.dtype([
    ("occ", "<u8"),
    ("pieces", "u1", (16,)),
    ("score", "<i2"),
    ("result", "u1"),
    ("ksq", "u1"),
    ("opp_ksq", "u1"),
    ("extra", "u1", (3,)),
])
assert BULLET_DTYPE.itemsize == 32

DEFAULT_BULLET_ZST_URL = (
    "https://huggingface.co/datasets/linrock/bullet-training-data/resolve/main/"
    "S2/test77nov-unfilt-test79-maraprmay-v6-dd.skip-see-ge0.wdl-pdist.iter-1.bullet.bin.zst"
)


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


def _convert_bullet_chunk_np(raw_bytes: bytes, max_abs_score: int) -> tuple[bytes, int, int]:
    """Vectorized NumPy Bullet-32B -> .wbin-32B conversion (>20M records/sec)."""
    usable = (len(raw_bytes) // 32) * 32
    if usable == 0:
        return b"", 0, 0
    arr = np.frombuffer(raw_bytes[:usable], dtype=BULLET_DTYPE)
    n_total = len(arr)

    scores = arr["score"]
    results = arr["result"]
    occ = arr["occ"]

    # Validate score range, WDL in {0, 1, 2}, and at least 2 pieces (non-zero occ)
    valid = (np.abs(scores.astype(np.int32)) <= max_abs_score) & (results <= 2) & (occ != 0)
    if not np.any(valid):
        return b"", 0, n_total

    v = arr[valid]
    pbytes = v["pieces"]  # [M, 16]
    lo = pbytes & 0x0F
    hi = (pbytes >> 4) & 0x0F

    # Bullet piece codes: 0..5 own P..K, 8..13 opp P..K -> remap 8..13 to 6..11
    lo_ok = (lo <= 5) | ((lo >= 8) & (lo <= 13))
    hi_ok = (hi <= 5) | ((hi >= 8) & (hi <= 13))
    # Unused trailing nibbles beyond piece count are 0 (<=5), so lo_ok & hi_ok stays True.
    row_ok = np.all(lo_ok & hi_ok, axis=1)
    if not np.all(row_ok):
        v = v[row_ok]
        lo = lo[row_ok]
        hi = hi[row_ok]

    kept = len(v)
    if kept == 0:
        return b"", 0, n_total

    lo_mapped = np.where(lo >= 8, lo - 2, lo).astype(np.uint8)
    hi_mapped = np.where(hi >= 8, hi - 2, hi).astype(np.uint8)

    out = np.zeros(kept, dtype=WBIN_DTYPE)
    out["occ"] = v["occ"]
    out["pieces"] = lo_mapped | (hi_mapped << 4)
    out["score"] = v["score"]
    out["result"] = v["result"]
    out["stm"] = 0
    return out.tobytes(), kept, n_total - kept


def convert_bullet_stream_to_wbin(
    stream: BinaryIO,
    output_dir: Path,
    shard_size: int = 2_000_000,
    max_abs_score: int = 10000,
    limit: Optional[int] = None,
    chunk_records: int = 500_000,
) -> dict:
    """Stream Bullet 32-byte binary records into `.wbin` shards via vectorized NumPy."""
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
    leftover = b""
    try:
        while True:
            if limit is not None and total_written >= limit:
                break
            need_records = chunk_records
            if limit is not None:
                # Over-read slightly if skipped records exist, capped by chunk_records
                need_records = min(chunk_records, max(1024, limit - total_written))
            raw = stream.read(need_records * 32)
            if not raw:
                break
            buf = leftover + raw
            usable = (len(buf) // 32) * 32
            leftover = buf[usable:]
            if usable == 0:
                continue

            wbin_bytes, kept, sk = _convert_bullet_chunk_np(buf[:usable], max_abs_score)
            skipped += sk
            if kept == 0:
                continue

            if limit is not None and total_written + kept > limit:
                kept = limit - total_written
                wbin_bytes = wbin_bytes[: kept * 32]

            # Write across shard boundaries cleanly
            offset_rec = 0
            while offset_rec < kept:
                space = shard_size - in_shard
                take = min(space, kept - offset_rec)
                seg = wbin_bytes[offset_rec * 32 : (offset_rec + take) * 32]
                cur_fh.write(seg)
                cur_hash.update(seg)
                in_shard += take
                total_written += take
                offset_rec += take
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
    """Convert Bullet 32-byte `.data` binary file into `.wbin` shards."""
    with open(input_path, "rb") as fh:
        return convert_bullet_stream_to_wbin(
            fh, output_dir, shard_size=shard_size, max_abs_score=max_abs_score, limit=limit
        )


def stream_bullet_zst_url_to_wbin(
    url: str,
    output_dir: Path,
    limit: int = 100_000_000,
    shard_size: int = 2_000_000,
    max_abs_score: int = 10000,
) -> dict:
    """Stream-decompress one or more comma-separated `.bullet.bin.zst` URLs into `.wbin` shards."""
    urls = [u.strip() for u in url.split(",") if u.strip()]
    if not urls:
        raise ValueError("At least one URL is required for bullet-zst-url streaming")
    if not shutil.which("curl") or not shutil.which("zstd"):
        raise RuntimeError("Both `curl` and `zstd` are required for bullet-zst-url streaming")

    if len(urls) == 1:
        curl_proc = subprocess.Popen(
            ["curl", "-fsSL", urls[0]],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        assert curl_proc.stdout is not None
        zstd_proc = subprocess.Popen(
            ["zstd", "-d", "--stdout"],
            stdin=curl_proc.stdout,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        curl_proc.stdout.close()
        assert zstd_proc.stdout is not None
        try:
            return convert_bullet_stream_to_wbin(
                zstd_proc.stdout,
                output_dir=output_dir,
                shard_size=shard_size,
                max_abs_score=max_abs_score,
                limit=limit,
            )
        finally:
            for p in (zstd_proc, curl_proc):
                try:
                    p.terminate()
                    p.wait(timeout=5)
                except Exception:
                    try:
                        p.kill()
                        p.wait(timeout=3)
                    except Exception:
                        pass

    # Multi-URL streaming: stream each URL sequentially and renumber into one unified manifest.
    output_dir.mkdir(parents=True, exist_ok=True)
    remaining = limit
    shard_idx = 0
    total_written = 0
    total_skipped = 0
    all_shards = []

    for u in urls:
        if remaining <= 0:
            break
        sub_dir = output_dir / f"_tmp_url_{shard_idx}"
        sub_dir.mkdir(parents=True, exist_ok=True)
        sub_manifest = stream_bullet_zst_url_to_wbin(
            url=u,
            output_dir=sub_dir,
            limit=remaining,
            shard_size=shard_size,
            max_abs_score=max_abs_score,
        )
        for sh in sub_manifest["shards"]:
            src = sub_dir / sh["file"]
            dst_name = f"shard_{shard_idx:04d}.wbin"
            src.replace(output_dir / dst_name)
            all_shards.append({
                "file": dst_name,
                "records": sh["records"],
                "bytes": sh["bytes"],
                "sha256": sh["sha256"],
            })
            shard_idx += 1
        total_written += sub_manifest["total_records"]
        total_skipped += sub_manifest["skipped"]
        remaining = max(0, limit - total_written)
        shutil.rmtree(sub_dir, ignore_errors=True)

    manifest = {
        "format": "wbin-v1",
        "record_bytes": RECORD_SIZE,
        "total_records": total_written,
        "skipped": total_skipped,
        "shards": all_shards,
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
    ap.add_argument("--mode", choices=["text", "bullet", "bullet-zst-url", "synthetic"], required=True)
    ap.add_argument("--input", type=Path, help="Input file path (required for text/bullet)")
    ap.add_argument("--url", type=str, default=DEFAULT_BULLET_ZST_URL, help="Remote .bullet.bin.zst URL")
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
    elif args.mode == "bullet-zst-url":
        manifest = stream_bullet_zst_url_to_wbin(
            url=args.url,
            output_dir=args.output_dir,
            limit=args.limit if args.limit is not None else 100_000_000,
            shard_size=args.shard_size,
            max_abs_score=args.max_abs_score,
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

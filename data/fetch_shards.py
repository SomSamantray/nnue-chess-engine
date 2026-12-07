"""Checksum-verified downloader for pre-packed .wbin or Bullet WDL shards.

Designed for Colab T4/L4 local disk staging (<=30 min reconnect recovery without
storing multi-gigabyte datasets inside 15 GB Google Drive).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path
from typing import Optional


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_or_download(
    url: str,
    dest: Path,
    expected_sha256: Optional[str] = None,
    max_bytes: int = 20 * 1024 * 1024 * 1024,
) -> Path:
    """Download a pinned data-only shard file and verify its SHA-256 digest."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and expected_sha256:
        actual = sha256_file(dest)
        if actual.lower() == expected_sha256.lower():
            return dest

    tmp = dest.with_suffix(dest.suffix + ".part")
    h = hashlib.sha256()
    total = 0
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError(f"Download exceeded max_bytes cap ({max_bytes})")
                out.write(chunk)
                h.update(chunk)
        digest = h.hexdigest()
        if expected_sha256 and digest.lower() != expected_sha256.lower():
            raise ValueError(
                f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {digest}"
            )
        tmp.replace(dest)
        return dest
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def fetch_from_manifest(manifest_path: Path, output_dir: Path) -> list[Path]:
    """Fetch and verify all shards listed in a pinned JSON manifest."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if "shards" not in data or not isinstance(data["shards"], list):
        raise ValueError("Invalid shard manifest: missing 'shards' list")
    fetched = []
    for entry in data["shards"]:
        url = entry["url"]
        filename = Path(entry["file"]).name  # Prevent path traversal
        expected = entry.get("sha256")
        if not expected:
            raise ValueError(f"Pinned sha256 required for shard {filename}")
        dest = verify_or_download(url, output_dir / filename, expected_sha256=expected)
        fetched.append(dest)
    return fetched


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch checksum-verified WDL shards to local disk.")
    ap.add_argument("--manifest", type=Path, required=True, help="JSON manifest with pinned urls + sha256")
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    files = fetch_from_manifest(args.manifest, args.output_dir)
    print(f"Verified {len(files)} shard(s) in {args.output_dir}")


if __name__ == "__main__":
    main()

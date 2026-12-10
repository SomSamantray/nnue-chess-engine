#!/usr/bin/env bash
set -euo pipefail

# Build Disservin/fastchess into eval/bin/fastchess and partition a balanced
# UHO opening suite into strictly disjoint sprt, tuning, and validation splits.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN_DIR="$SCRIPT_DIR/bin"
BOOK_DIR="$SCRIPT_DIR/books"
mkdir -p "$BIN_DIR" "$BOOK_DIR"

if [ ! -x "$BIN_DIR/fastchess" ]; then
  TMP_BUILD="$(mktemp -d "${TMPDIR:-/tmp}/fastchess-build-XXXXXX")"
  trap 'rm -rf "$TMP_BUILD"' EXIT
  git clone --depth 1 https://github.com/Disservin/fastchess.git "$TMP_BUILD/fastchess"
  NPROC="$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)"
  make -C "$TMP_BUILD/fastchess" -j"$NPROC"
  cp "$TMP_BUILD/fastchess/fastchess" "$BIN_DIR/fastchess"
fi

if [ ! -s "$BOOK_DIR/sprt.epd" ] || [ ! -s "$BOOK_DIR/tuning.epd" ] || [ ! -s "$BOOK_DIR/validation.epd" ]; then
  RAW_EPD="$BOOK_DIR/UHO_Lichess_4852_v1.epd"
  if [ ! -s "$RAW_EPD" ]; then
    TMP_ZIP="$(mktemp "${TMPDIR:-/tmp}/uho-book-XXXXXX.zip")"
    curl -4 -fsSL "https://github.com/official-stockfish/books/raw/master/UHO_Lichess_4852_v1.epd.zip" -o "$TMP_ZIP"
    unzip -o "$TMP_ZIP" -d "$BOOK_DIR/"
    rm -f "$TMP_ZIP"
  fi
  python3 - "$RAW_EPD" "$BOOK_DIR" <<'PY'
import random, sys
from pathlib import Path

raw_path = Path(sys.argv[1])
book_dir = Path(sys.argv[2])
lines = [ln.strip() for ln in raw_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
unique_lines = list(dict.fromkeys(lines))
rng = random.Random(20261209)
rng.shuffle(unique_lines)

sprt = unique_lines[:5000]
tuning = unique_lines[5000:15000]
validation = unique_lines[15000:20000]

assert len(set(sprt) & set(tuning)) == 0
assert len(set(sprt) & set(validation)) == 0
assert len(set(tuning) & set(validation)) == 0

(book_dir / "sprt.epd").write_text("\n".join(sprt) + "\n", encoding="utf-8")
(book_dir / "tuning.epd").write_text("\n".join(tuning) + "\n", encoding="utf-8")
(book_dir / "validation.epd").write_text("\n".join(validation) + "\n", encoding="utf-8")
print(f"Partitioned {len(unique_lines)} openings -> sprt={len(sprt)}, tuning={len(tuning)}, validation={len(validation)} (strictly disjoint).")
PY
  rm -f "$RAW_EPD"
fi

"$BIN_DIR/fastchess" --version
wc -l "$BOOK_DIR/sprt.epd" "$BOOK_DIR/tuning.epd" "$BOOK_DIR/validation.epd"

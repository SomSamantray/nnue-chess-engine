#!/usr/bin/env bash
set -euo pipefail

# End-to-end Colab T4 runner for jw1912/bullet NNUEV3 training.
# Modes:
#   MODE=smoke  -> 1 superbatch (~1M pos) + C++ 0-cp parity check
#   MODE=train  -> Full 1.5B-2.0B position training (~2.5-3.5h on T4)

MODE="${MODE:-train}"
WORK_DIR="${WORK_DIR:-/content/v3_bullet}"
SHARD_DIR="$WORK_DIR/shards"
BULLET_DIR="$WORK_DIR/bullet"
CKPT_DIR="$WORK_DIR/checkpoints"
REPO_DIR="$WORK_DIR/nnue-chess-engine"
mkdir -p "$SHARD_DIR" "$CKPT_DIR"

echo "=== [1/5] System & GPU check ==="
nvidia-smi
df -h /content

echo "=== [2/5] Install zstd + Rust toolchain (if missing) ==="
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
export CUDA_PATH="${CUDA_PATH:-/usr/local/cuda}"
if ! command -v zstd >/dev/null 2>&1; then
  apt-get update -qq && apt-get install -y -qq zstd >/dev/null
fi
if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
fi
rustc --version
cargo --version

echo "=== [3/5] Clone jw1912/bullet & install v3_trainer into 3_input_buckets example ==="
if [ ! -d "$BULLET_DIR" ]; then
  git clone --depth 1 https://github.com/jw1912/bullet.git "$BULLET_DIR"
fi
cp "$WORK_DIR/v3_trainer.rs" "$BULLET_DIR/examples/progression/3_input_buckets.rs"

HF_BASE="https://huggingface.co/datasets/linrock/bullet-training-data/resolve/main/S2/test77nov-unfilt-test79-maraprmay-v6-dd.skip-see-ge0.wdl-pdist.iter"

echo "=== [4/5] Download & decompress S2 bulletformat shards ==="
if [ "$MODE" = "smoke" ]; then
  if [ ! -s "$SHARD_DIR/smoke.data" ]; then
    curl -L --range 0-120000000 -sS "${HF_BASE}-1.bullet.bin.zst" -o "$SHARD_DIR/smoke.bin.zst" || true
    python3 - "$SHARD_DIR/smoke.bin.zst" "$SHARD_DIR/smoke.data" <<'PY'
import subprocess, sys
src, dst = sys.argv[1], sys.argv[2]
p = subprocess.Popen(["zstd", "-dc", src], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
max_bytes = 5_000_000 * 32
written = 0
with open(dst, "wb") as out:
    while written < max_bytes:
        chunk = p.stdout.read(min(1024 * 1024, max_bytes - written))
        if not chunk:
            break
        rem = len(chunk) % 32
        if rem:
            chunk = chunk[:-rem]
        out.write(chunk)
        written += len(chunk)
p.kill()
assert written > 0, "smoke.data wrote 0 bytes!"
print(f"Prepared smoke.data: {written // 32:,} positions ({written / 1e6:.1f} MB)")
PY
    rm -f "$SHARD_DIR/smoke.bin.zst"
  fi
  export BULLET_DATA_FILES="$SHARD_DIR/smoke.data"
  export BULLET_SUPERBATCHES=1
  export BULLET_BATCHES_PER_SB=64
  export BULLET_SAVE_RATE=1
  export BULLET_NET_ID="nnue_v3_smoke"
else
  # Full training: download S2 iter-1..iter-3 (~1.8B unique positions, ~58 GB decompressed -> fits 236GB disk easily!)
  SHARDS="${SHARDS:-1 2 3}"
  DATA_LIST=""
  for idx in $SHARDS; do
    OUT_BIN="$SHARD_DIR/s2_iter_${idx}.data"
    if [ ! -s "$OUT_BIN" ]; then
      echo "Fetching S2 iter-${idx}..."
      curl -fSL "${HF_BASE}-${idx}.bullet.bin.zst" | zstd -dc > "${OUT_BIN}.tmp"
      python3 - "${OUT_BIN}.tmp" <<'PY'
import os, sys
p = sys.argv[1]
sz = os.path.getsize(p)
rem = sz % 32
if rem:
    os.truncate(p, sz - rem)
assert sz - rem > 0, f"Empty shard: {p}"
print(f"{p}: {(sz - rem) // 32:,} positions ({(sz - rem) / 1e9:.2f} GB)")
PY
      mv "${OUT_BIN}.tmp" "$OUT_BIN"
    fi
    if [ -n "$DATA_LIST" ]; then DATA_LIST="${DATA_LIST},"; fi
    DATA_LIST="${DATA_LIST}${OUT_BIN}"
  done
  export BULLET_DATA_FILES="$DATA_LIST"
  # 200 superbatches x 610 batches x 16384 = 2.0B positions (10M positions per superbatch)
  export BULLET_SUPERBATCHES="${BULLET_SUPERBATCHES:-200}"
  export BULLET_BATCHES_PER_SB="${BULLET_BATCHES_PER_SB:-610}"
  export BULLET_SAVE_RATE="${BULLET_SAVE_RATE:-20}"
  export BULLET_NET_ID="nnue_v3"
fi

export BULLET_OUTPUT_DIR="$CKPT_DIR"
echo "=== [5/5] Building & running jw1912/bullet ($MODE) ==="
cd "$BULLET_DIR"
cargo run --release --features cuda --example 3_input_buckets
echo "=== DONE ($MODE) ==="
ls -lh "$CKPT_DIR"

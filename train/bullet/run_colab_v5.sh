#!/usr/bin/env bash
set -euo pipefail

# End-to-end Colab L4 runner for Wave 2 Dual NNUEV5:
#   MODE=prep        : Build disk-bounded Hybrid Lc0 test80 + S2 corpus (<=134 GB peak, ~67 GB steady)
#   MODE=smoke       : 1-SB smoke run of both Small (128) & Big (32 KB) for 0-cp export parity gate
#   MODE=train_small : Train Small Net (~2B positions, 200 SB)
#   MODE=train_big   : Train Big Net (~25B positions, 2500 SB)
#   MODE=rl_finetune : Session 2 Big-Net-only RL fine-tune pass (interleaved RL + anchor)
MODE="${MODE:-train_big}"
WORK_DIR="${WORK_DIR:-/content/v5_bullet}"
SHARD_DIR="$WORK_DIR/shards"
BULLET_DIR="$WORK_DIR/bullet"
CKPT_DIR="$WORK_DIR/checkpoints"
mkdir -p "$SHARD_DIR" "$CKPT_DIR"

echo "=== [1/5] System, GPU & Disk Check ==="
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

echo "=== [3/5] Clone jw1912/bullet & install v5 trainers + binpack converter ==="
if [ ! -d "$BULLET_DIR" ]; then
  git clone --depth 1 https://github.com/jw1912/bullet.git "$BULLET_DIR"
fi
cp "$WORK_DIR/v5_small_trainer.rs" "$BULLET_DIR/examples/progression/3_input_buckets.rs"
cp "$WORK_DIR/v5_big_trainer.rs" "$BULLET_DIR/examples/progression/4_multi_layer.rs"
if [ -f "$WORK_DIR/binpack_to_bullet.rs" ]; then
  cp "$WORK_DIR/binpack_to_bullet.rs" "$BULLET_DIR/examples/progression/2_output_buckets.rs"
fi

HF_S2_BASE="https://huggingface.co/datasets/linrock/bullet-training-data/resolve/main/S2/test77nov-unfilt-test79-maraprmay-v6-dd.skip-see-ge0.wdl-pdist.iter"
HF_LC0_URL="${HF_LC0_URL:-https://huggingface.co/datasets/linrock/test80-2024/resolve/main/test80-2024-01-jan-2tb7p.min-v2.v6.binpack.zst}"
HYBRID_DATA="$SHARD_DIR/hybrid_lc0_s2.data"

if [ "$MODE" = "smoke" ]; then
  SMOKE_DATA="$SHARD_DIR/smoke_s2.data"
  if [ ! -s "$SMOKE_DATA" ]; then
    echo "=== [4/5] Streaming 12M S2 positions (~384 MB) for fast 1-SB smoke parity gate ==="
    python3 - "$SMOKE_DATA" "$HF_S2_BASE" <<'PY'
import os, subprocess, sys
out_path, hf_base = sys.argv[1], sys.argv[2]
max_bytes = 12_000_000 * 32
written = 0
url = f"{hf_base}-1.bullet.bin.zst"
p_curl = subprocess.Popen(["curl", "-fSL", url], stdout=subprocess.PIPE)
p_zstd = subprocess.Popen(["zstd", "-dc"], stdin=p_curl.stdout, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
p_curl.stdout.close()
with open(out_path + ".tmp", "wb") as out:
    while written < max_bytes:
        chunk = p_zstd.stdout.read(min(4 * 1024 * 1024, max_bytes - written))
        if not chunk: break
        rem = len(chunk) % 32
        if rem: chunk = chunk[:-rem]
        out.write(chunk); written += len(chunk)
p_zstd.kill(); p_curl.kill(); p_zstd.wait(); p_curl.wait()
os.replace(out_path + ".tmp", out_path)
print(f"Prepared smoke shard: {written // 32:,} positions")
PY
  fi
  cd "$BULLET_DIR"
  BULLET_DATA_FILES="$SMOKE_DATA" BULLET_TOTAL_SB=1 BULLET_BATCHES_PER_SB=64 BULLET_SAVE_RATE=1 \
    BULLET_NET_ID="smoke_small" BULLET_OUTPUT_DIR="$CKPT_DIR" \
    cargo run --release --features cuda --example 3_input_buckets
  BULLET_DATA_FILES="$SMOKE_DATA" BULLET_HL_SIZE="${BULLET_HL_SIZE:-1024}" BULLET_TOTAL_SB=1 \
    BULLET_BATCHES_PER_SB=64 BULLET_SAVE_RATE=1 BULLET_NET_ID="smoke_big" BULLET_OUTPUT_DIR="$CKPT_DIR" \
    cargo run --release --features cuda --example 4_multi_layer
  echo "=== DONE (smoke) ==="
  ls -lh "$CKPT_DIR"
  exit 0
fi

if [ "$MODE" = "prep" ] || { [ "$MODE" != "rl_finetune" ] && [ ! -s "$HYBRID_DATA" ]; }; then
  echo "=== [4/5] Preparing disk-bounded Hybrid Lc0 + S2 corpus (<=134 GB peak, ~67 GB steady) ==="
  LC0_DATA="$SHARD_DIR/lc0_test80.data"
  S2_DATA="$SHARD_DIR/s2_subset.data"
  LC0_MAX_POS="${LC0_MAX_POS:-720000000}"
  S2_MAX_POS="${S2_MAX_POS:-1340000000}"

  if [ ! -s "$LC0_DATA" ]; then
    if [ ! -s "$SHARD_DIR/lc0_test80.binpack" ]; then
      curl -fSL "$HF_LC0_URL" -o "$SHARD_DIR/lc0_test80.binpack.zst"
      zstd -d --rm "$SHARD_DIR/lc0_test80.binpack.zst" -o "$SHARD_DIR/lc0_test80.binpack"
    fi
    cd "$BULLET_DIR"
    BINPACK_IN="$SHARD_DIR/lc0_test80.binpack" BULLET_OUT="$LC0_DATA" MAX_POSITIONS="$LC0_MAX_POS" \
      cargo run --release --example 2_output_buckets
    rm -f "$SHARD_DIR/lc0_test80.binpack"
  fi

  if [ ! -s "$S2_DATA" ]; then
    python3 - "$S2_DATA" "$S2_MAX_POS" "$HF_S2_BASE" <<'PY'
import os, subprocess, sys
out_path, max_pos, hf_base = sys.argv[1], int(sys.argv[2]), sys.argv[3]
max_bytes = max_pos * 32
written = 0
with open(out_path + ".tmp", "wb") as out:
    for idx in (1, 2, 3):
        if written >= max_bytes: break
        url = f"{hf_base}-{idx}.bullet.bin.zst"
        p_curl = subprocess.Popen(["curl", "-fSL", url], stdout=subprocess.PIPE)
        p_zstd = subprocess.Popen(["zstd", "-dc"], stdin=p_curl.stdout, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        p_curl.stdout.close()
        while written < max_bytes:
            chunk = p_zstd.stdout.read(min(4 * 1024 * 1024, max_bytes - written))
            if not chunk: break
            rem = len(chunk) % 32
            if rem: chunk = chunk[:-rem]
            out.write(chunk); written += len(chunk)
        p_zstd.kill(); p_curl.kill(); p_zstd.wait(); p_curl.wait()
os.replace(out_path + ".tmp", out_path)
print(f"Prepared {out_path}: {written // 32:,} positions ({written / 1e9:.2f} GB)", flush=True)
PY
  fi

  cd "$BULLET_DIR"
  cargo run --release --bin bullet-utils -- interleave "$LC0_DATA" "$S2_DATA" --output "$HYBRID_DATA"
  rm -f "$LC0_DATA" "$S2_DATA"
  df -h /content
  ls -lh "$HYBRID_DATA"
fi

if [ "$MODE" = "prep" ]; then
  echo "=== DONE (prep) ==="
  exit 0
fi

cd "$BULLET_DIR"
export BULLET_OUTPUT_DIR="$CKPT_DIR"

if [ "$MODE" = "train_small" ]; then
  export BULLET_DATA_FILES="$HYBRID_DATA"
  export BULLET_TOTAL_SB="${BULLET_TOTAL_SB:-200}"
  export BULLET_BATCHES_PER_SB="${BULLET_BATCHES_PER_SB:-610}"
  export BULLET_SAVE_RATE="${BULLET_SAVE_RATE:-50}"
  export BULLET_NET_ID="${BULLET_NET_ID:-nnue_v5_small}"
  cargo run --release --features cuda --example 3_input_buckets
elif [ "$MODE" = "train_big" ]; then
  export BULLET_DATA_FILES="$HYBRID_DATA"
  export BULLET_HL_SIZE="${BULLET_HL_SIZE:-1024}"
  export BULLET_TOTAL_SB="${BULLET_TOTAL_SB:-2500}"
  export BULLET_START_SB="${BULLET_START_SB:-1}"
  export BULLET_END_SB="${BULLET_END_SB:-$BULLET_TOTAL_SB}"
  export BULLET_BATCHES_PER_SB="${BULLET_BATCHES_PER_SB:-610}"
  export BULLET_SAVE_RATE="${BULLET_SAVE_RATE:-250}"
  export BULLET_NET_ID="${BULLET_NET_ID:-nnue_v5_big}"
  cargo run --release --features cuda --example 4_multi_layer
elif [ "$MODE" = "rl_finetune" ]; then
  export BULLET_DATA_FILES="${BULLET_DATA_FILES:?Set BULLET_DATA_FILES for rl_finetune}"
  export BULLET_HL_SIZE="${BULLET_HL_SIZE:-1024}"
  export BULLET_TOTAL_SB="${BULLET_TOTAL_SB:-200}"
  export BULLET_START_SB="${BULLET_START_SB:-1}"
  export BULLET_END_SB="${BULLET_END_SB:-$BULLET_TOTAL_SB}"
  export BULLET_BATCHES_PER_SB="${BULLET_BATCHES_PER_SB:-610}"
  export BULLET_SAVE_RATE="${BULLET_SAVE_RATE:-50}"
  export BULLET_LR_INIT="${BULLET_LR_INIT:-0.00015}"
  export BULLET_LR_FINAL="${BULLET_LR_FINAL:-0.00001}"
  export BULLET_WDL_START="${BULLET_WDL_START:-0.50}"
  export BULLET_WDL_END="${BULLET_WDL_END:-0.70}"
  export BULLET_NET_ID="${BULLET_NET_ID:-nnue_v5_big_rl}"
  cargo run --release --features cuda --example 4_multi_layer
else
  echo "ERROR: Unknown MODE=$MODE" >&2
  exit 1
fi

echo "=== DONE ($MODE) ==="
ls -lh "$CKPT_DIR"

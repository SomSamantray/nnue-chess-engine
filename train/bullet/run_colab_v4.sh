#!/usr/bin/env bash
set -euo pipefail

# End-to-end Colab L4/T4 runner for jw1912/bullet NNUEV4 Hybrid Lc0 + S2 training.
MODE="${MODE:-train}"
WORK_DIR="${WORK_DIR:-/content/v4_bullet}"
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

echo "=== [3/5] Clone jw1912/bullet & install v4_trainer + binpack converter ==="
if [ ! -d "$BULLET_DIR" ]; then
  git clone --depth 1 https://github.com/jw1912/bullet.git "$BULLET_DIR"
fi
cp "$WORK_DIR/v4_trainer.rs" "$BULLET_DIR/examples/progression/4_multi_layer.rs"
if [ -f "$WORK_DIR/binpack_to_bullet.rs" ]; then
  cp "$WORK_DIR/binpack_to_bullet.rs" "$BULLET_DIR/examples/progression/2_output_buckets.rs"
fi

HF_S2_BASE="https://huggingface.co/datasets/linrock/bullet-training-data/resolve/main/S2/test77nov-unfilt-test79-maraprmay-v6-dd.skip-see-ge0.wdl-pdist.iter"
HF_LC0_URL="${HF_LC0_URL:-https://huggingface.co/datasets/linrock/test80-2024/resolve/main/test80-2024-01-jan-2tb7p.min-v2.v6.binpack.zst}"

HYBRID_DATA="$SHARD_DIR/hybrid_lc0_s2.data"

if [ "$MODE" = "prep" ] || [ ! -s "$HYBRID_DATA" ]; then
  echo "=== [4/5] Preparing disk-bounded Hybrid Lc0 + S2 corpus (<=134 GB peak, ~67 GB steady) ==="
  LC0_DATA="$SHARD_DIR/lc0_test80.data"
  S2_DATA="$SHARD_DIR/s2_subset.data"
  LC0_MAX_POS="${LC0_MAX_POS:-720000000}"   # ~23.0 GB (35% of 2.06B unique)
  S2_MAX_POS="${S2_MAX_POS:-1340000000}"    # ~42.9 GB (65% of 2.06B unique)

  if [ ! -s "$LC0_DATA" ]; then
    if [ ! -s "$SHARD_DIR/lc0_test80.binpack" ]; then
      echo "Downloading & decompressing Lc0 test80-2024 binpack..."
      curl -fSL "$HF_LC0_URL" -o "$SHARD_DIR/lc0_test80.binpack.zst"
      zstd -d --rm "$SHARD_DIR/lc0_test80.binpack.zst" -o "$SHARD_DIR/lc0_test80.binpack"
    fi
    df -h /content
    echo "Converting Lc0 test80 binpack -> bulletformat (cap=$LC0_MAX_POS)..."
    cd "$BULLET_DIR"
    BINPACK_IN="$SHARD_DIR/lc0_test80.binpack" \
    BULLET_OUT="$LC0_DATA" \
    MAX_POSITIONS="$LC0_MAX_POS" \
    cargo run --release --example 2_output_buckets
    rm -f "$SHARD_DIR/lc0_test80.binpack"
    df -h /content
  fi

  if [ ! -s "$S2_DATA" ]; then
    echo "Streaming S2 shards iter 1..3 up to $S2_MAX_POS positions (~42.9 GB)..."
    python3 - "$S2_DATA" "$S2_MAX_POS" "$HF_S2_BASE" <<'PY'
import os, subprocess, sys
out_path, max_pos, hf_base = sys.argv[1], int(sys.argv[2]), sys.argv[3]
max_bytes = max_pos * 32
written = 0
with open(out_path + ".tmp", "wb") as out:
    for idx in (1, 2, 3):
        if written >= max_bytes:
            break
        url = f"{hf_base}-{idx}.bullet.bin.zst"
        print(f"Streaming S2 iter-{idx}...", flush=True)
        p_curl = subprocess.Popen(["curl", "-fSL", url], stdout=subprocess.PIPE)
        p_zstd = subprocess.Popen(["zstd", "-dc"], stdin=p_curl.stdout, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        p_curl.stdout.close()
        while written < max_bytes:
            need = min(4 * 1024 * 1024, max_bytes - written)
            chunk = p_zstd.stdout.read(need)
            if not chunk:
                break
            rem = len(chunk) % 32
            if rem:
                chunk = chunk[:-rem]
            out.write(chunk)
            written += len(chunk)
        p_zstd.kill()
        p_curl.kill()
        p_zstd.wait()
        p_curl.wait()
os.replace(out_path + ".tmp", out_path)
print(f"Prepared {out_path}: {written // 32:,} positions ({written / 1e9:.2f} GB)", flush=True)
PY
    df -h /content
  fi

  echo "Auditing eval_scale & WDL alignment between Lc0 test80 and S2..."
  python3 - "$LC0_DATA" "$S2_DATA" <<'PY'
import numpy as np, sys
for label, path in [("Lc0_test80", sys.argv[1]), ("S2", sys.argv[2])]:
    dt = np.dtype([("occ", "<u8"), ("pcs", "u1", 16), ("score", "<i2"), ("res", "u1"), ("ksq", "u1"), ("opp_ksq", "u1"), ("pad", "u1", 3)])
    arr = np.fromfile(path, dtype=dt, count=2_000_000)
    sc = arr["score"].astype(np.float64)
    res = arr["res"]
    print(f"AUDIT {label}: n={len(arr)} mean|cp|={np.mean(np.abs(sc)):.1f} p95|cp|={np.percentile(np.abs(sc), 95):.1f} WDL_mean={np.mean(res)/2.0:.3f} (L={(res==0).mean():.3f} D={(res==1).mean():.3f} W={(res==2).mean():.3f})")
PY

  echo "Interleaving Lc0 + S2 -> $HYBRID_DATA using bullet-utils..."
  cd "$BULLET_DIR"
  cargo run --release --bin bullet-utils -- interleave "$LC0_DATA" "$S2_DATA" --output "$HYBRID_DATA"
  df -h /content
  rm -f "$LC0_DATA" "$S2_DATA"
  echo "Cleaned raw inputs; steady-state disk usage:"
  df -h /content
  ls -lh "$HYBRID_DATA"
fi

if [ "$MODE" = "prep" ]; then
  echo "=== DONE (prep) ==="
  exit 0
fi

export BULLET_DATA_FILES="$HYBRID_DATA"
export BULLET_TOTAL_SB="${BULLET_TOTAL_SB:-1010}"
export BULLET_START_SB="${BULLET_START_SB:-1}"
export BULLET_END_SB="${BULLET_END_SB:-$BULLET_TOTAL_SB}"
export BULLET_BATCHES_PER_SB="${BULLET_BATCHES_PER_SB:-610}"
export BULLET_SAVE_RATE="${BULLET_SAVE_RATE:-100}"
export BULLET_NET_ID="${BULLET_NET_ID:-nnue_v4}"
export BULLET_OUTPUT_DIR="$CKPT_DIR"

echo "=== [5/5] Building & running jw1912/bullet NNUEV4 ($MODE: SB $BULLET_START_SB..=$BULLET_END_SB / $BULLET_TOTAL_SB) ==="
cd "$BULLET_DIR"
cargo run --release --features cuda --example 4_multi_layer
echo "=== DONE ($MODE) ==="
ls -lh "$CKPT_DIR"

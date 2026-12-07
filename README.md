# NNUE-Chess

An original, from-scratch **C++20 NNUE + Alpha-Beta UCI Chess Engine**, **PyTorch/CUDA supervised NNUE training pipeline** sized for an **8–9 hour Google Colab T4/L4 run**, **local 2600+ CCRL Elo verification & conditional SPSA tuning harness**, and **hardened Lichess Bot deployment** setup.

## Architecture Overview

| Component | Path | Design |
|---|---|---|
| **Chess Engine** | `engine/` | Standalone C++20 single-threaded bitboard engine (magic bitboards, PVS, aspiration windows, Zobrist TT, QSearch, NMP, LMR, RFP, killer/history heuristics, Blitz/Rapid clock, PeSTO HCE fallback, bounds-checked UCI) |
| **NNUE Evaluator** | `engine/src/nnue.{hpp,cpp}` | Dual-perspective `(768 -> 512)x2 -> 1` SCReLU network (`QA=255, QB=64, SCALE=400`), AVX2/ARM NEON incremental accumulator updates, strict magic/version/dimension/size/CRC32 loader validation (~1.5 MB quantized `.nnue`) |
| **WDL Shard Pipeline** | `data/` | Compact 32-byte `.wbin` binary format (100M positions ≈ 3.2 GB on Colab T4 local disk), Bullet `.data` & scored text/EPD converters, SHA-256 verified shard fetcher |
| **PyTorch Trainer & Colab** | `train/`, `notebooks/` | Original `EmbeddingBag` PyTorch/CUDA trainer with deterministic `T4` (FP16, batch 16384) and `L4` (BF16, batch 32768) presets, safe `weights_only=True` resumable checkpoints, bit-exact `.nnue` exporter |
| **Verification & Tuning** | `eval/` | Baseline-first calibrated Elo gauntlet (`fastchess`/`cutechess-cli` wrapper + zero-dependency Python UCI runner) with 95% CI R7 gating (≥2600 CCRL over ≥400 host-matched games) and conditional SPSA search tuner |
| **Lichess Bot Deployment** | `deploy/` | Hardened `lichess-bot` config template (standard FIDE Blitz/Rapid only, `concurrency: 1`, `from_position: false`, optional public Polyglot book), `0600` runtime env-token launcher, and multi-stage Dockerfile |

## Trained Weights & Benchmarks (`weights/best.nnue`)

Pre-trained quantized NNUE weights and full training checkpoints are included in [`weights/`](weights/):

- **Hardware & Runtime:** Single Google Colab **Tesla T4** (`float16`, `batch_size=16384`, cosine LR `1e-3 → 1e-5`), **60 epochs** in **2h 11m** (`7,858.1s`, `~735k pos/s`, **5.76B** position-steps)
- **Dataset:** **100,000,000** real Stockfish/Leela WDL positions (`96M` train / `4M` val) streamed from `linrock/bullet-training-data`
- **Loss Convergence:** `train_loss` `0.019470 → 0.012578`; `val_loss` `0.018780 → 0.012930` (best at Epoch 59, exported to `weights/best.nnue`, `771 KB`)
- **Cross-Platform Parity:** **0-cp bit-exact parity** verified between Python `quantized_eval_fen`, x86_64 AVX2 C++, and Apple Silicon ARM NEON C++ (`Startpos: +84`, `White +Q: +3829`, `Black +Q: -3650`, `Kiwipete: -162`)
- **Smoke Match vs. PeSTO HCE (`40ms/move`, 20 games):** **12W – 8D – 0L** (`80.0%`, **`+240.8 Elo`** over PeSTO HCE, `0` crashes, `0` forfeits)
- **Artifacts Included:** `weights/best.nnue`, `weights/nnue_checkpoints.zip` (includes `latest_checkpoint.pt` for resuming training), `weights/training_summary.json`, `weights/train.log`, and `weights/match_vs_hce.json`

## 1. Local Build and Verification

```bash
# Build Release binary + run Perft, UCI/NNUE integrity, and ASan/UBSan suites
make -C engine test

# Run WDL shard pipeline tests
python3 -m unittest discover -s data/tests -v

# Run end-to-end PyTorch smoke training, checkpoint resume, and 0-cp C++ parity test
python3 -m unittest discover -s train/tests -v

# Run Elo/CI math, SPSA step, and live compiled UCI engine Blitz smoke match
python3 -m unittest discover -s eval/tests -v

# Validate deployment config rendering without exposing credentials
LICHESS_BOT_TOKEN=dry_run_check bash deploy/run_bot.sh --check
```

## 2. Train the NNUE on Google Colab (8–9 Hours, Single T4 or L4 GPU)

Open [`notebooks/train_nnue_colab.ipynb`](notebooks/train_nnue_colab.ipynb) in Google Colab (L4 or T4 runtime):

1. **Stage WDL shards onto fast local disk (`/content/shards`):**
   - Use played-game WDL corpora (such as Stockfish/Leela-derived Bullet `.data` or scored WDL EPD corpora containing both centipawn scores and game outcomes—do not use cloud-analysis FEN dumps that lack game outcomes).
   - Convert locally or on Colab via `data/pack_shards.py`, or fetch pre-packed `.wbin` shards via `data/fetch_shards.py --manifest <pinned_manifest.json>` (re-fetching directly to local disk on reconnect avoids exceeding Google Drive's 15 GB quota).
2. **Run training with deterministic presets:**
   ```bash
   python3 train/nnue_train.py \
     --shard-dir /content/shards \
     --output-dir /content/run_out \
     --preset auto \
     --max-wall-hours 8.5
   ```
   - `auto` selects `l4` (batch 32768, BF16, 6 workers) on L4/A100/H100 and `t4` (batch 16384, FP16, 2 workers) on T4.
   - Pass `--drive-mirror-dir /content/drive/MyDrive/nnue-chess-checkpoints` (opt-in) to mirror lightweight checkpoints (`~10 MB`) and `best.nnue` (`~1.5 MB`) safely.

## 3. Baseline-First 2600+ CCRL Verification and Conditional Tuning

Before deploying to Lichess, run a host-matched single-thread calibrated gauntlet (≥400 games, 95% CI lower bound ≥2600 CCRL, zero crashes/forfeits):

```bash
# Print the calibrated fastchess / cutechess-cli gauntlet command
python3 eval/gauntlet.py \
  --mode fastchess-cmd \
  --engine engine/build/nnue-chess \
  --evalfile weights/best.nnue \
  --opponent /path/to/stockfish \
  --opponent-elo 2600 \
  --games 400
```

If baseline strength falls short of 2600 CCRL (95% CI lower bound), run conditional SPSA search parameter tuning:

```bash
python3 eval/tune_spsa.py \
  --engine engine/build/nnue-chess \
  --evalfile weights/best.nnue \
  --baseline-elo-ci-low 2520 \
  --iterations 100
```

## 4. Deploy Live on Lichess

1. Create a fresh Lichess account (with no played games) and upgrade it to a **Bot** account via the Lichess Bot API.
2. Generate a Personal Access Token with **only** the `bot:play` scope. Never commit this token to git.
3. Run via `deploy/run_bot.sh` (or Docker):
   ```bash
   chmod +x deploy/run_bot.sh
   export LICHESS_BOT_TOKEN="lip_your_bot_play_token"
   export EVAL_FILE="$(pwd)/weights/best.nnue"
   ./deploy/run_bot.sh
   ```
   Or build and run in Docker:
   ```bash
   docker build -f deploy/Dockerfile -t nnue-chess-bot .
   docker run --rm \
     -e LICHESS_BOT_TOKEN="lip_your_bot_play_token" \
     -e EVAL_FILE=/app/weights/best.nnue \
     -v "$(pwd)/weights:/app/weights:ro" \
     nnue-chess-bot
   ```

> **Note on Lichess Bot Ratings:** Lichess Bot accounts cannot enter human quick-pairing pools and compete primarily in the bot-vs-bot pool (where ratings sit roughly 400–600 Elo below CCRL). Local verification anchors on host-matched **2600+ CCRL**, while live Lichess Bot rating and 100-game stability are tracked as deployment metrics.

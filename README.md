# NNUE-Chess

An original, from-scratch **C++20 NNUE + Alpha-Beta UCI Chess Engine**, **PyTorch/CUDA supervised NNUE training pipeline** sized for an **8–9 hour Google Colab T4/L4 run**, **local 2600+ CCRL Elo verification & conditional SPSA tuning harness**, and **hardened Lichess Bot deployment** setup.

## Architecture Overview

| Component | Path | Design |
|---|---|---|
| **Chess Engine** | `engine/` | Standalone C++20 single-threaded bitboard engine (`v2` search: magic bitboards, PVS, aspiration windows, Zobrist TT + QSearch TT, SEE + X-ray pruning, Pawn Correction History, 1-ply/2-ply Continuation History + Capture History + Gravity/Malus + Countermoves, NMP, RFP, Razoring, ProbCut, Singular Extensions + Multi-Cut, LMP, Futility Pruning, IIR, Improving heuristic, history-modulated LMR, PeSTO HCE fallback, hardened UCI) |
| **NNUE Evaluator** | `engine/src/nnue.{hpp,cpp}` | Backwards-compatible `NNUEV1` (`(768 → 512)×2 → 1`, `771 KB`) and `NNUEV2` (`(768×8 horizontal-mirrored King Buckets → 1024)×2 → 8 Output Buckets`, `12.0 MiB`) SCReLU networks (`QA=255, QB=64, SCALE=400`), Lazy Accumulator + fused SIMD `sub+add` + `int16` AVX2/ARM NEON inference, strict header + IEEE CRC32 validation |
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
- **Artifacts Included:** `weights/best.nnue`, `weights/best_v2.nnue`, `weights/training_summary.json`, `weights/training_summary_v2.json`, `weights/train.log`, `weights/train_v2.log`, and `weights/benchmarks_v2_v3.json` (full `69 MB` PyTorch checkpoint archive `nnue_v2_checkpoints.zip` published on GitHub Release `v2.0.0`)

### `v2` Search Overhaul + `v3` (`NNUEV2`) Upgrade Benchmarks
- **`v3` (`NNUEV2`) Training Run:** Single Google Colab **Tesla T4** (`float16`, `batch_size=16384`, cosine LR `1e-3 → 1e-5`, WDL lambda `0.25 → 0.45`), **16 epochs** over **400,000,000** unique Stockfish/Leela WDL positions (`S2/iter-1` + `S2/iter-2`, **6.4B** position-steps) in **5h 36m** (`20,180s`, `~311k pos/s`).
- **Validation Loss:** Improved from `v1`'s final 60-epoch `0.012930` down to **`0.011651`** (Epoch 12 best; cooled-down Epoch 16 `lr=1e-5` exported to `weights/best_v2.nnue`, `12.0 MiB`).
- **Cross-Platform 0-cp Parity:** Verified **0-cp diff** across Python, x86_64 AVX2, and Apple Silicon/Oracle ARM64 NEON (`Startpos: +100` for Ep16 / `+95` for Ep12).
- **Head-to-Head Blitz Benchmarks (`40 games`, `60ms/move`, `Hash=64`, `0` crashes/forfeits):**
  - **`v2` Search + `v3` (`best_v2.nnue`) vs. original `v1` engine:** **`19W – 20D – 1L` (`72.5%`, `+168.4 Elo`, 95% CI `[+100.3, +251.3]`)**
  - **`v2` Search + `v1` (`best.nnue`) vs. original `v1` engine:** **`19W – 18D – 3L` (`70.0%`, `+147.2 Elo`, 95% CI `[+72.8, +237.3]`)**
  - **Equal-Nodes (`15k nodes/move`) `v3` (`best_v2.nnue`) vs. `v1` (`best.nnue`):** **`16W – 11D – 13L` (`53.8%`, `+26.1 Elo`)** — higher positional accuracy per node (`1.39M nps` vs `2.03M nps` on Apple Silicon with Lazy + Fused SIMD).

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

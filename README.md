# NNUE-Chess

An original, from-scratch **C++20 NNUE + Alpha-Beta UCI Chess Engine** (`v100` Wave 1 + Wave 2: **32-King-Bucket `NNUEV5` (`1024 → 16 → 32 → 1 + skip`) with Stockfish-style FT neuron permutation & optional O(1) material-gated Dual-Net `SmallAccCache`**, **50-parameter SPSA-tuned search**, 64-byte **4-way lockless atomic TT with `raw_eval` caching, `tt_pv`, prefetch & Linux `MADV_HUGEPAGE`** up to `4 GB` `Hash`, **full UCI `Ponder` with triangular PV**, 7-table correction history, 4-ply continuation history, 1024-unit fractional-ply LMR with `tt_pv`/`tt_capture`/deeper re-search & guarded hindsight un-reduction, vendored MIT Fathom **native in-search 5- & 6-piece Syzygy probing** with dedicated `depth >= 6` 6-piece interior floor, native multi-threaded C++20 `BulletFormat` self-play `datagen`, Lazy SMP `Threads`, and backwards-compatible `NNUEV1`–`NNUEV5` evaluators), **`jw1912/bullet` CUDA & PyTorch NNUE training pipelines**, **local `fastchess` SPRT + 50-parameter multi-core SPSA tuning harness**, and **hardened Lichess Bot deployment**.

## Architecture Overview

| Component | Path | Design |
|---|---|---|
| **Chess Engine (`v5`–`v100`)** | `engine/` | Standalone C++20 bitboard engine: magic bitboards, split capture/quiet movegen + heap-buffered lazy staged `MovePicker`, PVS, aspiration windows, **64-byte 4-way lockless XOR-verified atomic TT (`Hash` 1–4096 MB, `raw_eval` + `tt_pv` + prefetch + Linux `MADV_HUGEPAGE`)**, Lazy SMP `SearchWorker` pool (`Threads` 1–64, TSan-verified), **full UCI `Ponder` (`go ponder`, `ponderhit`, race-free `prepare_go`, triangular PV)**, **UCI `Contempt` (`-100..+100` cp, default `0`)**, SEE + X-ray pruning, **7-table Correction History** (+ major-piece & 2-ply cont), **1/2/4-ply Continuation + Capture History**, NMP, RFP (`tt_pv`-aware), Razoring, ProbCut, Double (`+2`) & Negative (`-1`) Singular Extensions + Multi-Cut, **fractional-ply LMR (`tt_pv`, `tt_capture`, CutNode, deeper re-search) + guarded hindsight un-reduction**, LMP, Futility, IIR, **native in-search 5/6-piece Syzygy probing (`Fathom`, `depth >= 6` floor for 6-piece disk tables)**, deterministic `bench [depth]`, `make pgo` LTO+PGO build |
| **NNUE Evaluator (`V1`–`V5`)** | `engine/src/nnue.{hpp,cpp}` | Backwards-compatible `NNUEV1`–`NNUEV4` plus **`NNUEV5` (`(768×32 King Buckets → 1024)×2 → 16 → 32 → 1 + L1 skip`, `48.1 MiB`, Stockfish-style 0-cp FT neuron permutation cutting NNZ chunk density `54.6% → 42.7%`, branchless NEON NNZ LUT + 2× unrolled ARM64 `SDOT` + `0`-cp scalar fallback, live production default)** and optional **O(1) material-gated Dual-Net** (`EvalFileSmall` + `DualNetThreshold`, `94 KB` L2-resident `SmallAccCache`), per-thread Finny accumulator cache tables, fused SIMD `sub+add` & `sub+sub+add`, strict header + IEEE CRC32 validation |
| **`jw1912/bullet` CUDA Trainers** | `train/bullet/`, `train/export_bullet_v{3,4,5}.py` | Rust/CUDA `NNUEV3`/`V4`/`V5` Big (32 KB) & Small (128-wide) trainers (`binpack_to_bullet.rs` + Hybrid `Lc0 test80-2024` + `S2` corpus builder + FT neuron permutation exporter), cosine LR decay, WDL annealing, resumable checkpoints, and bit-exact `0`-cp Python-to-C++ verification |
| **WDL Shard & Self-Play Pipeline** | `data/`, `train/`, `engine/src/datagen.{hpp,cpp}`, `eval/datagen_selfplay.py` | Compact 32-byte `.wbin` binary format, native multi-threaded C++20 `datagen` emitting bit-exact 32-byte `bulletformat::ChessBoard` self-play shards, SHA-256 verified shard fetcher, and original PyTorch/CUDA `EmbeddingBag` trainer for `NNUEV1`/`NNUEV2` |
| **SPRT & 50-Param SPSA** | `eval/` | Local `Disservin/fastchess` installer (`eval/setup_fastchess.sh`), disjoint `sprt.epd` / `tuning.epd` / `validation.epd` suite, `eval/sprt.py` (STC/LTC SPRT + `--new-tc-scale` ARM64 calibration), and resumable multi-core `eval/tune_spsa.py --backend fastchess` across **50 hardware-neutral search-only UCI parameters** |
| **Lichess Bot Deployment (`v4`+)** | `deploy/` | Hardened `lichess-bot` config template with Polyglot GM book (`POLYGLOT_BOOK`, `POLYGLOT_MAX_DEPTH`), UCI `Contempt` (`ENGINE_CONTEMPT`), local 5/6-piece Syzygy tables (`SYZYGY_PATH`, `SYZYGY_PROBE_LIMIT`), 7-piece Lichess online EGTB (`ONLINE_EGTB_ENABLED`), `0600` runtime env-token launcher, multi-stage Dockerfile, and live Cloudflare Worker stats API (`deploy/stats-api/`) |

## Trained Weights & Benchmarks

### `v100` Wave 2 (32-King-Bucket `NNUEV5` + FT Permutation + 50-Param SPSA — Current Production)

- **`NNUEV5` Training (`weights/best_v5_big.nnue`, `48.1 MiB`, Release `v5.0.0`):** Single Colab **NVIDIA L4** via `jw1912/bullet` CUDA on **20.0 billion positions** (`2,000` superbatches over an interleaved `2.06B` unique Hybrid **Lc0 `test80-2024` (35%) + `S2` (65%)** corpus) at `~1.36M pos/sec` (`4.2 hrs`, `12.12 CU`), plus **2.0B-position 128-wide Small Net** (`weights/best_v5_small.nnue`, `3.0 MiB`).
- **Stockfish-Style FT Neuron Permutation:** Sorting pairwise FT neurons by activation frequency on `validation.epd` slashed ARM64 L1 NNZ chunk density from **`54.62%` → `42.71%`** (`1312/3072`) with **exact `0`-cp Python-to-C++ parity** (`max_diff = 0`).
- **50-Parameter Hardware-Neutral SPSA Tuning:** `5,120` paired games (`160` iterations at `2+0.02` on `eval/books/tuning.epd`, `0` crashes/forfeits, excluding all time-management constants) → validated on **held-out `eval/books/validation.epd`** (`5+0.05`, 200 games) at **`+20.87 ± 31.88 Elo`** (`74W–64D–62L`, `53.0%`) and baked into `SearchParams`.
- **Self-Play RL Gate (`R10` vs `R9`):** Generated `3,000,000` native C++20 `BulletFormat` self-play positions (`36,472` games) and fine-tuned `R10`; strict head-to-head gating rejected `R10` (`-171` to `-269 Elo` due to overfitting a 15M subset vs 2.06B unique positions), keeping `R9` as `weights/best_v5_big.nnue`.
- **Oracle ARM64 Neoverse-N1 PGO Calibration & Dual-Net Cutoff Sweep (`validation.epd`, `5+0.05`, 480 games, exact ARM64 `--new-tc-scale`):**
  - `Dual thr=350` (`811k nps`, `scale 0.938`): `+31.94 ± 41.86 Elo` (`50W–31D–39L`)
  - `Dual thr=550` (`735k nps`, `scale 0.998`): `+52.51 ± 42.33 Elo` (`49W–40D–31L`)
  - `Dual thr=700` (`673k nps`, `scale 0.891`): `+43.66 ± 49.00 Elo` (`49W–37D–34L`)
  - **`Big-Only (thr=∞, permuted best_v5_big.nnue, 629k nps, scale 0.894)`:** **`+88.74 ± 42.62 Elo`** (`55W–40D–25L`, `62.5%`, `nElo +135.93`) — selected for live VPS production!
- **ARM64-Calibrated LTC SPRT (`20+0.2`, `--new-tc-scale 0.894`, 200 games) vs Wave 1 `best_v3.nnue`:** **`+33.11 ± 31.46 Elo`** (`70W–79D–51L`, `54.75%`, strictly positive 95% CI, `0` crashes/forfeits).
- **External Elo-Calibrated Gauntlet vs Stockfish 19 (`10+0.1`, 1-core, `validation.epd`, 120 games):**
  - vs `SF19 (UCI_Elo=2800)`: **`29W–3D–8L` (`76.3%`, `+202.6 ± 127.1 Elo`)**
  - vs `SF19 (UCI_Elo=3000)`: **`23W–7D–10L` (`66.3%`, `+117.2 ± 101.8 Elo` — `+64.7 Elo` above Wave 1!)**
  - vs `SF19 (UCI_Elo=3150)`: **`16W–11D–13L` (`53.8%`, `+26.1 ± 103.7 Elo` → `~3176 Elo` on 1 core!)**
- **50-Game `Threads=2` UCI Ponder + `NNUEV5` Stress Test:** `900` moves, `600` ponder moves emitted, `300` live `ponderhit`s, `300` live `stop`s (`max_stop = 1.2 ms`, `0` crashes/hangs).
- Full structured results are recorded in [`weights/benchmarks_v100_wave2.json`](weights/benchmarks_v100_wave2.json).

### `v100` Wave 1 (4-Way `MADV_HUGEPAGE` TT + UCI Ponder + 7-Table Corrhist + Fractional LMR + 6-Piece Syzygy)

- **Head-to-Head vs `v18` (`best_v3.nnue`, 1-core non-ponder):**
  - `3+0.03` STC (240 games): **`+21.74 ± 38.28 Elo`** (`105W–45D–90L`, `53.1%`, `0` crashes/forfeits).
  - `30+0.3` LTC (100 games): **`+6.95 ± 44.35 Elo`** (`30W–42D–28L`, `51.0%`, `0` crashes/forfeits).
- **External Elo-Calibrated Gauntlet vs Stockfish 19 (`10+0.1`, 1-core, `validation.epd`, 120 games):**
  - vs `SF19 (UCI_Elo=2600)`: **`38W–0D–2L` (`95.0%`, `+511.5 Elo`)**
  - vs `SF19 (UCI_Elo=2800)`: **`29W–5D–6L` (`78.8%`, `+227.6 ± 102.7 Elo`)**
  - vs `SF19 (UCI_Elo=3000)`: **`21W–4D–15L` (`57.5%`, `+52.5 ± 105.2 Elo`, ~3052 Elo 1-core)**
- **50-Game `Threads=2` UCI Ponder Stress Test:** `50/50` games (`67.8s`, `0` crashes/hangs/TSan races), `2,903/2,936` ponder moves emitted (`98.9%`), **`1,701` live `ponderhit` transitions (`58.8%` hit rate)**, max `stop` latency `22.0 ms`.
- **Oracle ARM64 2-Core / 12 GB VPS Production Performance (`Threads=2`, `Hash=4096`, `Ponder=true`, `komodo.bin` GM book, RAM-warmed 5-piece + 195 promotion-closed 6-piece `.rtbw` Syzygy):**
  - 2-core `Hash=4096` `startpos`: reaches `depth 17` in **`1.64s` at `1.47–1.54M nps`** (`22%` faster than `v18`'s `2.1s`).
  - Cold-cache 6-piece Syzygy (`KRPPvKRP` → 6-piece WDL, depth 14): **`294` TB hits in `29 ms` at `1.13M nps`**.
  - Full structured results are recorded in [`weights/benchmarks_v100_wave1.json`](weights/benchmarks_v100_wave1.json).

### `v18` Super-GM Upgrade (PGO + In-Search Syzygy + U6 Search + Deep `NNUEV4`)

- **U6 Search (`Double/Negative Singular Extensions + CutNode LMR`, `10+0.1` STC, `best_v3.nnue`):** **`+19.13 ± 15.73 Elo`** (`248W–348D–204L`, `800` games, 95% CI `[+3.4, +34.9]`, `0` crashes, `0` forfeits).
- **U5 Native In-Search 5-Piece Syzygy (`Fathom`, 50 real 3-4-5 tables, 80-game endgame test):** **`+4.34 ± 8.41 Elo`** (`21W–39D–20L`, `0` crashes, `0` forfeits; Oracle VPS Depth-12 probe latency `27 ms` warm / `623` TB hits; `0` TSan races under `Threads=4`).
- **Deep `NNUEV4` Training (`weights/best_v4.nnue`, `24.1 MiB`, Release `v4.0.0`):** Single Colab **NVIDIA L4** via `jw1912/bullet` CUDA on **10.09 billion positions** (`1010` superbatches over an interleaved `2.06B` unique Hybrid **Lc0 `test80-2024` (35%) + `S2` (65%)** corpus) in **`1h 39m 17s`** (`~1.70M pos/sec`), verified **0-cp Python-to-C++ parity** across 12 FENs (`56.8%` NNZ chunk density).
- **Idle 1-Core Oracle ARM64 Neoverse-N1 PGO `bench 11` & Network Selection:**
  - `v18` + `best_v3.nnue` (PGO): **`816,553 nps`** (`1,121 ms` ARM64; `1,823,420 nps` Apple Silicon)
  - `v18` + `best_v4.nnue` (PGO): **`611,271 nps`** (`1,581 ms` ARM64; `1,502,986 nps` Apple Silicon)
  - Head-to-Head ARM64-calibrated LTC (`60+0.6`, `--new-tc-scale 0.9082`, 100 games): `-3.47 ± 38.06 Elo` (`29W–41D–30L`, dead even). Live production deploys **`v18` + `best_v3.nnue`** (preserving full `NNUEV4` support and `best_v4.nnue` on Release `v4.0.0`) on the upgraded **2-core / 12 GB Oracle VPS** (`Threads: 2`, `Hash: 2048 MB`, RAM-cached 5-piece Syzygy).
  - Full structured results are recorded in [`weights/benchmarks_v18.json`](weights/benchmarks_v18.json).

### `v4`–`v8` Engine + `NNUEV3` (`weights/best_v3.nnue`) Benchmarks

- **`NNUEV3` Training Run:** Single Google Colab **Tesla T4** via `jw1912/bullet` CUDA (`batch_size=16384`, `200` superbatches × `610` batches = **2.00 billion positions** from `linrock/bullet-training-data` `S2/iter-1..3`, cosine LR `1e-3 → 1e-5`, WDL `0.25 → 0.50`) in **37m 05s** (`~950k pos/sec`), exported to `weights/best_v3.nnue` (`24.0 MiB`; full `154 MiB` checkpoint archive `nnue_v3_checkpoints.zip` published on GitHub Release `v3.0.0`).
- **Cross-Platform 0-cp Parity:** Verified **0-cp bit-exact parity** across all 7 test positions between Python `evaluate_nnue_v3_fen` and C++ AVX2 / ARM64 NEON (`Startpos: +83`, `Kiwipete: -194`, `White +Q: +3167`, `Black STM +Q: -2971`, `Endgame +R: +3763`, `Mirrored Kings: +5537`, `Tactical Mid: +134`).
- **Idle Oracle ARM64 Neoverse-N1 & Apple Silicon `bench 11` Speed:**
  - `best.nnue` (V1 512): `1,030,936` nodes — `1,172,850 nps` (`879 ms` ARM64)
  - `best_v2.nnue` (V2 1024 + Finny): `944,450` nodes — `757,377 nps` (`1,247 ms` ARM64)
  - **`best_v3.nnue` (V3 16KB Pairwise CReLU + Finny):** **`775,688` nodes** — **`825,200 nps` (`940 ms` ARM64, `+18.1%` above `v3`'s `699k` baseline; `1,762,927 nps` / `440 ms` on Apple Silicon after heap-buffered `MovePicker`)**
- **`fastchess` SPRT & Calibrated Match Results (`eval/books/sprt.epd`):**
  - **`v5` Search vs `v3` (`10+0.1` STC SPRT `[0, 10]`, `best_v2.nnue`):** **H1 ACCEPTED** — **`+103.5 ± 30.6 Elo`** (`160W–90D–68L`, `64.5%`, `LLR +2.97`, `0` crashes, `0` forfeits)
  - **`v6` Lazy SMP `Threads=4` vs `Threads=1` (`10+0.1`, 40 games):** **`+137.0 ± 69.2 Elo`** (`22W–11D–7L`, `68.8%`, `0` crashes, `0` forfeits; `0` TSan data races)
  - **`best_v3.nnue` vs `best.nnue` (`15+0.15`, ARM64-calibrated `--new-tc-scale 0.9200`, 100 games):** **`+34.9 ± 35.2 Elo`** (`33W–44D–23L`, `55.0%`, `0` crashes, `0` forfeits)
  - **`best_v3.nnue` vs `best_v2.nnue` (`15+0.15`, ARM64-calibrated `--new-tc-scale 0.9163`, 100 games):** **`+34.9 ± 45.9 Elo`** (`37W–36D–27L`, `55.0%`, `0` crashes, `0` forfeits)
  - **Cumulative Release Gate — `v8` (`best_v3.nnue`) vs `v3` (`best_v2.nnue`, `60+0.6` LTC SPRT `[0, 15]`, `--new-tc-scale 0.9163`):** **H1 ACCEPTED** — **`+57.6 ± 22.0 Elo`** (`102W–136D–54L`, `58.2%`, `LLR +2.99`, `0` forfeits)
  - **Post-Stack-Fix Stability (`4+0.04`, 50 games):** **`+56.1 ± 74.4 Elo`** (`23W–12D–15L`, `0` crashes, `0` forfeits)
  - Full structured results are recorded in [`weights/benchmarks_v4_v8.json`](weights/benchmarks_v4_v8.json).

### Historical `v1`–`v3` Weights (`weights/best.nnue`, `weights/best_v2.nnue`)

- **`v1` (`weights/best.nnue`, `771 KB`):** Single T4, 100M WDL positions, 60 epochs in 2h 11m (`val_loss 0.012930`), `+240.8 Elo` over PeSTO HCE (`12W–8D–0L`).
- **`v3` (`weights/best_v2.nnue`, `12.0 MiB`):** Single T4, 400M `S2` positions (6.4B position-steps), 16 epochs in 5h 36m (`val_loss 0.011651`), `+168.4 Elo` over `v1` (`19W–20D–1L`).

## 1. Local Build and Verification

```bash
# Build Release binary + run Perft, UCI/NNUE (V1/V2/V3) integrity, and ASan/UBSan suites
make -C engine test

# Run ThreadSanitizer (-fsanitize=thread) Lazy SMP Threads=4 race check
make -C engine test-tsan

# Run WDL shard pipeline, Bullet V3 export parity, and SPRT/SPSA eval tests
python3 -m unittest discover -s data/tests -v
python3 -m unittest discover -s train/tests -v
python3 -m unittest discover -s eval/tests -v

# Validate deployment config rendering without exposing credentials
LICHESS_BOT_TOKEN=dry_run_check bash deploy/run_bot.sh --check
```

## 2. Train `NNUEV3` via `jw1912/bullet` CUDA on Colab T4

```bash
# On a CUDA-enabled Linux / Colab T4 instance:
MODE=train SHARDS="1 2 3" BULLET_SUPERBATCHES=200 BULLET_BATCHES_PER_SB=610 \
  bash train/bullet/run_colab_v3.sh

# Export quantised.bin -> CRC32-verified NNUEV3 .nnue
python3 train/export_bullet_v3.py \
  --input /content/v3_bullet/checkpoints/nnue_v3-200/quantised.bin \
  --output weights/best_v3.nnue
```

## 3. Local `fastchess` SPRT Gating & Multi-Core SPSA Tuning

```bash
# Build local fastchess + download disjoint sprt.epd / tuning.epd / validation.epd suites
bash eval/setup_fastchess.sh

# Run an SPRT match (supports STC 10+0.1, LTC 60+0.6, and --new-tc-scale calibration)
python3 eval/sprt.py \
  --new-engine engine/build/nnue-chess \
  --base-engine /path/to/baseline \
  --new-eval weights/best_v3.nnue \
  --base-eval weights/best_v2.nnue \
  --tc 60+0.6 --elo0 0 --elo1 15 --concurrency 4

# Run resumable multi-core SPSA tuning on held-in eval/books/tuning.epd (10,000+ games)
python3 eval/tune_spsa.py \
  --engine engine/build/nnue-chess \
  --evalfile weights/best_v3.nnue \
  --backend fastchess --concurrency 4 --tc 4+0.04 \
  --iterations 500 --pairs-per-iter 10 \
  --openings eval/books/tuning.epd \
  --output weights/spsa_v8_tuned.json
```

## 4. Deploy Live on Lichess

1. Create a fresh Lichess account (with no played games) and upgrade it to a **Bot** account via the Lichess Bot API.
2. Generate a Personal Access Token with **only** the `bot:play` scope. Never commit this token to git.
3. Run via `deploy/run_bot.sh` (or Docker):
   ```bash
   chmod +x deploy/run_bot.sh
   export LICHESS_BOT_TOKEN="lip_your_bot_play_token"
   export EVAL_FILE="$(pwd)/weights/best_v3.nnue"
   export POLYGLOT_BOOK="/path/to/gm2001.bin"
   export SYZYGY_PATH="/path/to/syzygy"
   export ONLINE_EGTB_ENABLED=true
   ./deploy/run_bot.sh
   ```
   Or build and run in Docker:
   ```bash
   docker build -f deploy/Dockerfile -t nnue-chess-bot .
   docker run --rm \
     -e LICHESS_BOT_TOKEN="lip_your_bot_play_token" \
     -e EVAL_FILE=/app/weights/best_v3.nnue \
     -v "$(pwd)/weights:/app/weights:ro" \
     nnue-chess-bot
   ```

## 5. Live Lichess Stats API (Cloudflare Worker + KV)

A lightweight, CORS-enabled Cloudflare Worker ([`deploy/stats-api/worker.js`](deploy/stats-api/worker.js)) backed by Cloudflare KV and kept fresh on-change from the Oracle VPS ([`deploy/stats-api/sync_lichess_stats.py`](deploy/stats-api/sync_lichess_stats.py)) exposes Neurazor's live Lichess ELO rating, games played, wins, losses, draws, and live game link behind a single fast `GET` endpoint:

```bash
curl -s https://neurazor-api.som-samantray-316.workers.dev/
# Health check:
curl -s https://neurazor-api.som-samantray-316.workers.dev/health
# Run unit tests locally:
node --test deploy/stats-api/worker.test.mjs
```

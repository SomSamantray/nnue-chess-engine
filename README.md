# NNUE-Chess

An original, from-scratch **C++20 NNUE + Alpha-Beta UCI Chess Engine** (`v18`: ARM64/x86_64 PGO + LTO build, vendored MIT Fathom **native in-search 5-piece Syzygy probing**, path-bounded **Double & Negative Singular Extensions + CutNode LMR**, staged `MovePicker`, 5-table correction history, dynamic time management, lockless XOR-verified atomic TT up to `16 GB` `Hash`, Lazy SMP `Threads`, and `NNUEV1`–`NNUEV4` evaluators including deep `1024 → 16 → 32 → 1 + skip` NEON `SDOT`), **`jw1912/bullet` CUDA & PyTorch NNUE training pipelines**, **local `fastchess` SPRT + multi-core SPSA tuning harness**, and **hardened Lichess Bot deployment**.

## Architecture Overview

| Component | Path | Design |
|---|---|---|
| **Chess Engine (`v5`–`v18`)** | `engine/` | Standalone C++20 bitboard engine: magic bitboards, split capture/quiet movegen + heap-buffered lazy staged `MovePicker`, PVS, aspiration windows, 16-byte lockless XOR-verified atomic TT (`Hash` 1–16384 MB), Lazy SMP `SearchWorker` pool (`Threads` 1–64, TSan-verified), SEE + X-ray pruning, 5-table Correction History, 1-ply/2-ply Continuation + Capture History, NMP, RFP, Razoring, ProbCut, **Double (`+2`) & Negative (`-1`) Singular Extensions + Multi-Cut + CutNode LMR**, LMP, Futility, IIR, **native in-search 5-piece Syzygy probing (`Fathom`, `TB_WIN_IN_MAX_PLY` safe)**, deterministic `bench [depth]`, deterministic `make pgo` LTO+PGO build, hardened UCI |
| **NNUE Evaluator (`V1`–`V4`)** | `engine/src/nnue.{hpp,cpp}` | Backwards-compatible `NNUEV1` (`(768 → 512)×2 → 1`, `771 KB`), `NNUEV2` (`(768×8 → 1024)×2 → 8`, `12.0 MiB`), **`NNUEV3` (`(768×16 King Buckets → 1024)×2 → Pairwise CReLU → 8 Output Buckets`, `24.0 MiB`, live production default)**, and **`NNUEV4` (`(768×16 → 1024)×2 → 16 → 32 → 1 + L1 skip`, `24.1 MiB`, branchless NEON NNZ LUT + 2× unrolled ARM64 `SDOT` + `0`-cp scalar fallback)**, per-thread Finny accumulator cache tables, fused SIMD `sub+add` & `sub+sub+add`, strict header + IEEE CRC32 validation |
| **`jw1912/bullet` CUDA Trainers** | `train/bullet/`, `train/export_bullet_v{3,4}.py` | Rust/CUDA `NNUEV3` & deep `NNUEV4` trainers (`binpack_to_bullet.rs` + Hybrid `Lc0 test80-2024` + `S2` corpus builder), cosine LR decay, WDL annealing, resumable checkpoints, and bit-exact `0`-cp Python-to-C++ verification |
| **WDL Shard & PyTorch Pipeline** | `data/`, `train/`, `notebooks/` | Compact 32-byte `.wbin` binary format, Bullet `.data` converters, SHA-256 verified shard fetcher, and original PyTorch/CUDA `EmbeddingBag` trainer for `NNUEV1`/`NNUEV2` |
| **SPRT & Multi-Core SPSA** | `eval/` | Local `Disservin/fastchess` installer (`eval/setup_fastchess.sh`), disjoint `sprt.epd` / `tuning.epd` / `validation.epd` suite, `eval/sprt.py` (STC/LTC SPRT + `--new-tc-scale` ARM64 calibration), and resumable multi-core `eval/tune_spsa.py --backend fastchess` across 11 search-only UCI parameters |
| **Lichess Bot Deployment (`v4`)** | `deploy/` | Hardened `lichess-bot` config template with Polyglot GM book (`POLYGLOT_BOOK`), local 3-4-5-piece Syzygy tables (`SYZYGY_PATH`), 7-piece Lichess online EGTB (`ONLINE_EGTB_ENABLED`), `0600` runtime env-token launcher, and multi-stage Dockerfile |

## Trained Weights & Benchmarks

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

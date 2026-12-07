---
title: From-Scratch NNUE Chess Engine and Lichess Bot - Plan
type: feat
date: 2026-12-07
topic: nnue-chess-engine
artifact_contract: ce-unified-plan/v1
product_contract_source: ce-brainstorm
execution: code
---

# From-Scratch NNUE Chess Engine and Lichess Bot - Plan

## Goal Capsule

- **Objective:** Play competitive online chess games on Lichess using an original, publicly reproducible 2600+ CCRL chess engine trained by the author.
- **Means:** Build a from-scratch C++20 NNUE + Alpha-Beta UCI chess engine (KTD1, KTD2, KTD5), original PyTorch/CUDA supervised training code on pre-packed WDL binary shards for an 8–9 hour Colab run (KTD3, KTD4), a host-matched gauntlet and conditional tuning harness (KTD6), and a hardened turnkey Lichess bot setup published to `SomSamantray/nnue-chess-engine` (KTD7, KTD8).
- **Product Authority:** Confirmed Product Contract below (requirements-only brainstorm enriched in place); R-IDs govern product behavior and KTD-IDs govern implementation mechanisms within those bounds.
- **Execution Profile:** Single pull request shipping U1 through U6 cleanly verified by local compilation, sanitizers, Perft, UCI/weight fuzzing, PyTorch-to-C++ NNUE parity tests, and GitHub Actions CI. Post-merge operator run executes the 8–9 hour Colab GPU training session and live Lichess bot launch with the author's credentials.
- **Stop Conditions:** Stop if Perft fails on any standard position, ASan/UBSan flags memory errors on malformed UCI or truncated `.nnue` files, or PyTorch quantized export diverges from C++ incremental NNUE evaluation.
- **Open Blockers:** None.

---

## Product Contract

### Summary

Build an original, from-scratch NNUE + Alpha-Beta UCI chess engine and original GPU training code designed to run within 8–9 hours on a single Google Colab L4 or T4 GPU using pre-packed public game evaluations with win-draw-loss outcomes. Verify strength immediately via a host-matched local calibrated gauntlet—running automated search tuning if baseline strength falls short of 2600+ CCRL—then package a hardened turnkey Lichess bot deployment configuration in a public GitHub repository under `SomSamantray`.

### Problem Frame

Building a strong, genuinely original chess engine from scratch typically stalls on one of two walls: pure reinforcement learning (AlphaZero-style self-play) demands thousands of accelerator hours beyond consumer cloud budgets, while wrapping an existing engine or pretrained weights undermines the goal of owning and understanding the full stack. At the same time, deploying a heavy neural network for live online play usually incurs ongoing GPU hosting costs. A disciplined scope is needed so one developer can train a master-strength engine within a single day of Colab GPU time, prove its strength objectively, run it reliably against live online players on CPU, and share the complete reproducible system publicly.

### Key Decisions

- **NNUE + Alpha-Beta architecture** `(session-settled: user-directed — chosen over supervised ResNet/Transformer + MCTS and pure AlphaZero RL: reaches 2600+ Elo far faster within an 8–9 hour training budget and deploys cheaply on CPU as a UCI bot)` — Governs R1, R2, R8.
- **Single Google Colab L4 or T4 GPU target** `(session-settled: user-approved — chosen over sharding across 3–4 separate Colab/Kaggle runtimes and adapting NNUE to Kaggle TPU v5e-8: NNUE sparse accumulator training is CUDA-native and saturates one GPU cleanly without multi-notebook synchronization overhead)` — Governs R4, R5.
- **Pure supervised training on curated public engine evaluations** `(session-settled: user-directed — chosen over hybrid supervised-plus-self-play and pure self-play from scratch: keeps the entire 8–9 hour GPU window at maximum utilization with zero CPU self-play bottlenecks)` — Governs R3, R4, R5.
- **From-scratch engine and training codebase** — Requires 100% original engine source, NNUE architecture definition, training code, and randomly initialized weights while permitting standard GPU frameworks such as PyTorch and CUDA (no wrapped engines or pretrained weights). Governs R1, R2, R4, R9.
- **Lichess as primary live deployment target via standard UCI** — Lichess exposes an open official Bot API compatible with any standard UCI engine (`lichess-bot`), keeping the engine portable to other UCI GUIs and platforms without custom web infrastructure. Governs R2, R8.

### Actors

- A1. **Engine Author / Operator (`SomSamantray`)** — Runs the Colab training notebook, executes local search tuning and Elo gauntlets, operates the Lichess bot account, and maintains the public GitHub repository.
- A2. **Online Lichess Opponents (Humans and Bots)** — Challenge and play live Blitz and Rapid games against the deployed Lichess bot account.
- A3. **Public Repository Readers** — Clone, compile, test, or reproduce training from the published GitHub repository.

### Requirements

**From-Scratch Chess Engine and Search**

- R1. The repository contains an original, from-scratch alpha-beta chess engine with incremental NNUE evaluation that plays legal chess under all FIDE rules including castling, en passant, promotions, threefold repetition, fifty-move rule, and insufficient material draws.
- R2. The engine implements single-threaded standard UCI commands (`uci`, `isready`, `ucinewgame`, `position`, `go`, `stop`, `quit`, and configurable `Hash`) with Blitz/Rapid time management and bounds-checked, fail-safe handling of long move histories, malformed FEN/UCI inputs, and out-of-range options.

**Dataset Pipeline and GPU Training**

- R3. A reproducible data pipeline fetches pre-packed binary shards from a curated public played-game corpus containing both engine evaluations and win-draw-loss outcomes, fitting within Colab T4 local disk and staging in 30 minutes or less without multi-hour in-session CPU conversion.
- R4. Original GPU training code built on standard frameworks such as PyTorch and CUDA runs end-to-end on a single Google Colab L4 or T4 GPU using deterministic hardware presets sized to converge within an 8–9 hour wall-clock budget on a T4 (including dataset staging) while keeping CPU incremental NNUE speed within Blitz/Rapid search targets.
- R5. The training pipeline saves resumable checkpoints, logs training and validation metrics throughout the run, and exports quantized NNUE weight files whose format, version, dimensions, and size integrity the engine validates before loading.

**Elo Verification and Conditional Search Tuning**

- R6. An automated gauntlet and tuning harness runs a calibrated local baseline gauntlet immediately after NNUE export at single-thread CPU throughput matching the target Lichess host, triggering automated search parameter tuning only when baseline strength falls below R7.
- R7. The engine achieves a verified local calibrated strength of at least 2600 CCRL-equivalent (95% confidence lower bound at or above 2600 CCRL over at least 400 games on host-matched single-thread CPU) with zero crashes or illegal-move forfeits.

**Lichess Bot Deployment and Public Repository**

- R8. A turnkey `lichess-bot` deployment configuration connects the compiled UCI binary to a Lichess Bot account with optional lightweight public Polyglot opening-book support, restricting accepted challenges to standard FIDE Blitz and Rapid games, capping concurrent games and hash memory within host VPS limits, and keeping API tokens outside version control.
- R9. The complete project—engine source, Colab training notebook and scripts, gauntlet and tuning harness, Lichess deployment config, trained NNUE weights, and reproducibility documentation—is published to a public GitHub repository under `SomSamantray`.

```mermaid
flowchart TB
  D["Pre-Packed WDL Game Shards, <=30m Staging (R3)"] --> T["Original Colab T4/L4 NNUE Trainer, <=8-9h (R4, R5)"]
  T --> W["Validated Quantized NNUE Weights (R5)"]
  W --> E["From-Scratch Single-Thread Alpha-Beta + NNUE UCI Engine (R1, R2)"]
  E --> G["Host-Matched Calibrated Gauntlet & Conditional Tuning (R6, R7)"]
  G -->|"Verified >= 2600 CCRL (95% CI)"| L["Hardened Lichess Bot Runner via UCI (R8)"]
  G -->|"Repo + Docs + Weights"| R["Public GitHub Repo under SomSamantray (R9)"]
```

### Key Flows

- F1. **Colab 8–9 Hour Training Run**
  - **Trigger:** A1 opens the training notebook on a Google Colab L4 or T4 GPU runtime.
  - **Actors:** A1
  - **Steps:** The pipeline downloads pre-packed WDL binary shards onto Colab local disk within 30 minutes per R3, selects the matching L4 or T4 deterministic preset per R4, runs training with periodic checkpointing per R5 (fetching pre-packed shards directly on reconnect rather than relying on Drive dataset storage), and exports the quantized weight file.
  - **Outcome:** A trained, integrity-checkable quantized NNUE weight file and training logs are saved within the 8–9 hour budget.
  - **Covered by:** R3, R4, R5

- F2. **Local Elo Verification and Conditional Search Tuning**
  - **Trigger:** A1 loads the exported NNUE weights into the compiled local engine binary.
  - **Actors:** A1
  - **Steps:** A1 runs perft, UCI input-safety, and weight-integrity checks, then executes the calibrated host-matched baseline gauntlet per R6; if baseline strength falls below R7, A1 runs automated search parameter tuning and re-verifies against the gauntlet.
  - **Outcome:** Verified strength meeting R7 with zero crashes or illegal moves; weights and parameters are locked for release.
  - **Covered by:** R1, R2, R5, R6, R7

- F3. **Live Lichess Bot Match**
  - **Trigger:** A2 challenges the deployed Lichess Bot account to a standard Blitz or Rapid game.
  - **Actors:** A1, A2
  - **Steps:** The hardened `lichess-bot` runner filters out non-standard variants and excess concurrent challenges per R8, optionally serves early public Polyglot book moves, and forwards positions and clocks to the single-threaded UCI binary until checkmate, draw, or resignation.
  - **Outcome:** The bot completes rated online games reliably on CPU while recording observed live Lichess Bot rating alongside stability metrics.
  - **Covered by:** R1, R2, R8

### Acceptance Examples

- AE1. **Deterministic hardware presets for L4 and T4**
  - **Covers R3, R4, R5.**
  - **Given:** A1 launches the Colab training notebook on either a 24 GB L4 or 16 GB T4 GPU.
  - **When:** Training stages pre-packed shards and runs through the configured schedule.
  - **Then:** The trainer applies the GPU-appropriate batch size, precision, and loader preset without out-of-memory errors, completes the converged position schedule within 8–9 hours on a T4 (faster on an L4), writes resumable checkpoints, and exports a valid quantized NNUE weight file passing engine load validation.

- AE2. **Strict legal move, input safety, and UCI time-control safety**
  - **Covers R1, R2, R5, R8.**
  - **Given:** The engine is playing a Blitz game on Lichess with under 5 seconds remaining on its clock, or receives malformed UCI/FEN strings, a 400-ply move history, or a truncated weight file.
  - **When:** The bot runner issues `position ...`, `go wtime ... btime ...`, an early `stop`, or invalid inputs.
  - **Then:** The engine responds with a strictly legal `bestmove` before flagging on valid games and fails safely without crashing or corrupting memory on malformed inputs or corrupted weight files.

- AE3. **Baseline-first Elo verification gate prior to deployment**
  - **Covers R6, R7.**
  - **Given:** Training completes and quantized NNUE weights are loaded into the compiled binary.
  - **When:** A1 executes the local host-matched calibrated gauntlet harness.
  - **Then:** The harness reports the estimated CCRL Elo and 95% confidence interval over completed games, confirming R7 before deployment (and invoking automated search tuning only if baseline strength falls short).

- AE4. **Public repository hygiene and reproducibility**
  - **Covers R8, R9.**
  - **Given:** A3 clones the public repository under `SomSamantray`.
  - **When:** A3 inspects the repository and follows the documented build and setup steps.
  - **Then:** No Lichess API tokens or private credentials exist in git history, the engine compiles cleanly from source, and the Colab training and Lichess deployment steps are reproducible from the repository documentation.

### Success Criteria

- Training completes the planned converged position schedule and target validation loss within 8–9 hours on a Colab T4 (faster on an L4) including ≤30-minute shard staging, while keeping CPU incremental NNUE evaluation fast enough for Blitz and Rapid search (R3, R4).
- Calibrated host-matched local gauntlet meets R7 before live launch with zero crashes or illegal-move forfeits (R6, R7).
- Live Lichess bot completes a 100-game Blitz/Rapid validation streak with zero crashes, zero illegal moves, and zero time-management forfeits, with observed live Lichess Bot rating documented in the repository (R1, R2, R8).
- A third-party reader (A3) can clone the public repository, build the engine binary, run the automated legality/UCI checks, and launch Colab training without undocumented manual steps (R9).

### Scope Boundaries

**Deferred for later**

- Multi-threaded SMP parallel search and lockless transposition tables.
- Dynamic runtime GPU throughput auto-tuning frameworks.
- Self-play data generation and self-play fine-tuning passes.
- Multi-generation SPRT co-evolution loops.
- Post-launch live Lichess game ingestion and blunder-feedback retraining pipelines.
- Custom curated opening book authoring and Syzygy endgame tablebase probing.

**Outside this product's identity**

- Deep learning ResNet/Transformer + MCTS engines or searchless Transformer models.
- Multi-node Google Colab TPU/GPU cluster orchestration.
- Custom browser/WebAssembly chessboard web interfaces.
- Chess.com proprietary partner bot integrations.

### Dependencies / Assumptions

- Assumes access to a Google Colab L4 or T4 GPU runtime for an 8–9 hour continuous or checkpoint-resumed training run; lightweight model checkpoints persist to Google Drive while pre-packed dataset shards re-fetch directly to local disk on reconnect so free 15 GB Drive storage is never exceeded.
- Assumes A1 will create or provide a fresh Lichess account upgraded to a Bot account via the Lichess Bot API, plus a CPU machine or lightweight VPS to host the running `lichess-bot` process.
- Assumes the hard 2600+ Elo gate is anchored on local host-matched **2600+ CCRL-equivalent** strength (R7); because Lichess Bot accounts are excluded from human quick-pairing pools and compete primarily in a bot-heavy pool where ratings sit 400–600 Elo below CCRL, live Lichess Bot rating is tracked as an observed metric rather than a 2900+ CCRL deployment blocker.
- Assumes GitHub CLI authentication under `SomSamantray` remains active for creating and pushing the public repository.

### Outstanding Questions

**Resolve Before Planning**

- None.

**Deferred to Planning**

- **Engine implementation language:** C++17/20 is immediately ready locally via `clang++`/`g++`; Rust is an alternative if installing `rustc`/`cargo` is preferred.
- **Exact NNUE topology and quantization layout:** Choice of input feature set, hidden accumulator width, activation function, and integer quantization format sized for both fast CPU SIMD inference and 8–9 hour T4 convergence.
- **Pre-packed WDL dataset selection and licensing:** Specific public played-game binpack/shard source (such as Leela/Stockfish played-game training binpacks), quiet-position filtering, score clamping, win-draw-loss blending weight, and dataset license compatibility with publishing trained weights publicly.
- **Local Elo calibration suite and host CPU matching:** Exact match runner (`fastchess` or `cutechess-cli`), source-built or checksum-verified reference baseline engines, target VPS CPU class (core count and AVX2/NEON SIMD), and opening book suite.
- **Weight artifact hosting and secret injection:** Direct git commit versus GitHub Release asset for quantized weights, least-privilege `bot:play` Lichess token injection without log/notebook leaks, and ASan/UBSan + UCI fuzzing gates if C++ is chosen.

### Sources / Research

- **Google Colab accelerator availability and limits:** Standard Colab provisions single-chip runtimes (`T4`, `L4`, `v5e-1`, `v6e-1`) with dynamic single-accelerator session caps and no inter-notebook ICI fabric; T4 runtimes (~16 GB VRAM, 2 vCPUs, ~12.7 GB RAM, ephemeral disk) dictate dataset shard sizing and deterministic preset targets.
- **Public WDL chess training corpora:** Played-game binpacks from Stockfish/Leela training pipelines supply both centipawn evaluations and played game outcomes (WDL) in compact binary shards suitable for ≤30-minute Colab staging and 8–9 hour single-GPU convergence, whereas cloud-analysis FEN dumps such as `Lichess/chess-position-evaluations` lack played game outcomes.
- **Lichess Bot integration and rating pool:** Lichess supports official Bot accounts via `lichess-bot` talking directly to any standard UCI engine binary on CPU; Bot accounts cannot enter human quick-pairing pools and primarily earn ratings against other bots, where ratings typically sit well below CCRL.
- **Local environment baseline:** Verified `gh` authenticated to `SomSamantray`, `git`, `g++`, `clang++`, and `python3` available locally, with no pre-existing chess repository.

---

## Planning Contract

### Key Technical Decisions

- KTD1. **C++20 standalone engine codebase (`engine/`)** — Zero external runtime dependencies, native `clang++`/`g++` builds on macOS ARM64 and Linux x86_64, compile-time SIMD (`__AVX2__` / `__ARM_NEON`) incremental NNUE evaluation, and ASan/UBSan verification. Governs R1, R2, R5.
- KTD2. **Perspective `(768 -> 512)x2 -> 1` SCReLU NNUE with int16/int32 quantization** — 768 piece-square features per perspective (white and vertically mirrored black), 512 hidden units per side (`QA = 255`, `QB = 64`, `SCALE = 400`), producing a ~1.5 MB quantized `.nnue` file (~790K weights) that converges within 8–9 hours on a Colab T4 while evaluating incrementally on CPU at over 1M nodes/sec. `(session-settled: user-directed — chosen over supervised ResNet/Transformer + MCTS and pure AlphaZero RL: reaches 2600+ Elo far faster within an 8–9 hour training budget and deploys cheaply on CPU as a UCI bot)` Governs R1, R4, R5, R7.
- KTD3. **Compact 32-byte `.wbin` binary WDL shard format (`data/`)** — Fixed 32-byte records storing occupancy bitboard, nibble-packed piece types, side-to-move centipawn score, and played game result (`0=loss`, `1=draw`, `2=win`) compatible with Bullet's 32-byte layout so 100M positions occupy ~3.2 GB on Colab T4 local disk and stream without in-session CPU FEN conversion. `(session-settled: user-directed — chosen over hybrid supervised-plus-self-play and pure self-play from scratch: keeps the entire 8–9 hour GPU window at maximum utilization with zero CPU self-play bottlenecks)` Governs R3, R4.
- KTD4. **Original PyTorch/CUDA `EmbeddingBag` trainer with deterministic T4 and L4 presets (`train/`)** — Uses PyTorch `EmbeddingBag(mode="sum")` for coalesced sparse feature-transformer updates, AdamW with cosine decay, WDL-blended sigmoid MSE loss, deterministic `T4` (batch 16384, FP16 AMP, 2 workers) and `L4` (batch 32768, BF16 AMP, 8 workers) presets, safe `weights_only=True` checkpoints with opt-in Google Drive sync, and a binary `.nnue` exporter carrying an 8-byte magic header `"NNUEV1\0\0"`, format version, architecture dimensions, and CRC32 checksum. `(session-settled: user-approved — chosen over sharding across 3–4 separate Colab/Kaggle runtimes and adapting NNUE to Kaggle TPU v5e-8: NNUE sparse accumulator training is CUDA-native and saturates one GPU cleanly without multi-notebook synchronization overhead)` Governs R3, R4, R5.
- KTD5. **Single-threaded modern alpha-beta search with PeSTO HCE fallback (`engine/`)** — Magic/sliding bitboard movegen, Principal Variation Search, aspiration windows, Zobrist-keyed configurable Transposition Table, quiescence search with MVV-LVA ordering, Null Move Pruning, Late Move Reductions, Reverse Futility Pruning, killer and history heuristics, Blitz/Rapid time allocation, and a built-in tapered handcrafted evaluator fallback when no `.nnue` file is loaded. Governs R1, R2, R7.
- KTD6. **Baseline-first calibrated gauntlet and conditional SPSA tuner (`eval/`)** — Wraps `fastchess` or `cutechess-cli` for 400-game 95% CI host-matched CCRL calibration (with a zero-dependency Python UCI match runner for local smoke games) and provides an SPSA search-parameter tuner invoked only when baseline strength falls below R7. Governs R6, R7.
- KTD7. **Hardened turnkey `lichess-bot` deployment (`deploy/`)** — Ships `deploy/config.yml.example`, `deploy/run_bot.sh`, and `deploy/Dockerfile` restricting accepted games to standard FIDE Blitz and Rapid, capping concurrency to 1 game and bounded `Hash`, supporting an optional public Polyglot opening book, and injecting `LICHESS_BOT_TOKEN` exclusively via environment variables outside git. Governs R8, R9.
- KTD8. **Public repository and automated GitHub Actions CI (`SomSamantray/nnue-chess-engine`)** — Runs Release and ASan/UBSan builds, Perft legality checks, UCI and malformed-weight fuzz tests, and PyTorch-to-C++ quantized NNUE parity checks on every push and pull request. Governs R9.

### High-Level Technical Design

```mermaid
flowchart TB
  subgraph Training["Colab L4/T4 Pipeline (Python + PyTorch)"]
    S["data/pack_shards.py (.wbin 32B WDL shards)"] --> TR["train/nnue_train.py (EmbeddingBag + T4/L4 presets)"]
    TR --> EX["Quantized .nnue Exporter (Magic + Dims + CRC32)"]
  end
  subgraph Engine["Standalone C++20 Engine (engine/)"]
    EX --> LD["NNUE Loader & CRC32 Validator"]
    LD --> EV["SIMD Incremental Accumulator (768->512)x2->1"]
    EV --> SR["Alpha-Beta PVS / TT / QSearch / LMR / NMP"]
    SR --> UCI["Bounds-Checked UCI & Blitz/Rapid Clock"]
  end
  subgraph VerifyDeploy["Verification & Deployment"]
    UCI --> EVL["eval/gauntlet.py & eval/tune_spsa.py"]
    UCI --> BOT["deploy/lichess-bot Runner (Standard Blitz/Rapid)"]
  end
```

### Sequencing and Operational Boundary

Units U1 through U6 execute sequentially so each layer validates against the layer below it: board legality (U1) → search, NNUE inference, and UCI safety (U2) → `.wbin` shard pipeline (U3) → PyTorch trainer, Colab notebook, and exact PyTorch-vs-C++ parity (U4) → gauntlet and conditional SPSA harness (U5) → hardened Lichess deployment, CI, and repository docs (U6). Local execution verifies compilation, sanitizers, Perft, UCI/weight fuzzing, mini-run training, and exact numerical parity; the full 8–9 hour Colab GPU training run, 400-game host-matched CCRL gauntlet, and live Lichess Bot account connection execute as documented operator steps once the repository is live.

---

## Implementation Units

### U1. Bitboard Move Generator, FIDE Legality, and Perft Suite

- **Goal:** Deliver a fast, bug-free C++20 bitboard chess position representation and legal move generator passing standard Perft benchmarks.
- **Requirements:** R1
- **Files:** `engine/Makefile`, `engine/src/types.hpp`, `engine/src/bitboard.hpp`, `engine/src/bitboard.cpp`, `engine/src/position.hpp`, `engine/src/position.cpp`, `engine/src/movegen.hpp`, `engine/src/movegen.cpp`, `engine/tests/test_perft.cpp`
- **Approach:** Implement 64-bit bitboards, precomputed knight/king/pawn tables, sliding attack generation, incremental Zobrist hashing, full undo stack, strict FIDE rules (castling rights, en passant horizontal pins, underpromotions, threefold repetition, 50-move rule, insufficient material), and strict bounds-checked FEN parsing.
- **Test Scenarios:** Perft depth 1–5 on initial position (4,865,609 nodes at depth 5), Kiwipete depth 1–4 (4,085,603 nodes), en passant pin position (`8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1`) depth 1–5, promotion/castling stress positions, threefold repetition and 50-move draw detection, and malformed FEN rejection.
- **Verification:** `make -C engine test-perft` passes in Release and ASan/UBSan builds with zero mismatches.

### U2. Incremental NNUE Evaluator, Search Engine, and Hardened UCI Loop

- **Goal:** Build the single-threaded alpha-beta search, quantized incremental `(768 -> 512)x2 -> 1` SCReLU NNUE evaluator with strict weight validation, PeSTO HCE fallback, and bounds-checked UCI protocol.
- **Requirements:** R1, R2, R5, R7
- **Files:** `engine/src/nnue.hpp`, `engine/src/nnue.cpp`, `engine/src/eval.hpp`, `engine/src/eval.cpp`, `engine/src/tt.hpp`, `engine/src/search.hpp`, `engine/src/search.cpp`, `engine/src/uci.hpp`, `engine/src/uci.cpp`, `engine/src/main.cpp`, `engine/tests/test_uci_and_nnue.cpp`
- **Approach:** Implement dual-perspective int16 accumulators incrementally updated on make/unmake with compile-time AVX2/NEON SIMD and portable scalar fallback, verify magic header (`NNUEV1\0\0`), version, dimensions, exact byte length, and CRC32 before activating weights, implement PVS + aspiration windows + TT + QSearch + NMP + LMR + RFP + killer/history ordering + Blitz/Rapid time manager, and clamp `Hash` while safely ignoring malformed UCI tokens and ultra-long move histories (up to 1024+ plies without fixed-array overflow).
- **Test Scenarios:** Incremental accumulator vs. from-scratch refresh exact equality across 500+ random moves including captures, promotions, castling, and en passant; corrupted/truncated/bad-CRC/wrong-dim `.nnue` rejection; malformed FEN/UCI fuzzing and 500-ply move history under ASan/UBSan; `go wtime`/`btime`/`stop` responsiveness and legal `bestmove` return; mate-in-1/2/3 tactical puzzle tests.
- **Verification:** `make -C engine test-uci` and `make -C engine test-sanitizers` pass with zero errors or leaks.

### U3. Pre-Packed `.wbin` WDL Binary Shard Pipeline

- **Goal:** Provide a clean, reproducible 32-byte `.wbin` WDL dataset pipeline that converts PGN/EPD/Bullet `.data` corpora into compact binary shards and supports checksum-verified downloading on Colab T4 local disk.
- **Requirements:** R3
- **Files:** `data/shard_format.py`, `data/pack_shards.py`, `data/fetch_shards.py`, `data/tests/test_shards.py`
- **Approach:** Implement exact 32-byte binary packing/unpacking (`struct` + vectorized `numpy` reader) with quiet-position and score-clamping filters, streaming conversion from Bullet `.data` or scored PGN/EPD inputs, SHA-256 verified shard download with pinned URL support and local-disk caching for ≤30-minute Colab reconnect staging, and a deterministic synthetic shard generator for local CI smoke tests.
- **Test Scenarios:** Round-trip pack/unpack of board occupancy, pieces, side-to-move score, and WDL label; quiet/score filter validation; malformed input rejection; SHA-256 checksum mismatch rejection; vectorized numpy decode matches reference decoder on 1,000 positions.
- **Verification:** `python3 -m unittest discover -s data/tests -v` passes.

### U4. From-Scratch PyTorch/CUDA NNUE Trainer, Colab Notebook, and C++ Parity Suite

- **Goal:** Deliver original PyTorch/CUDA NNUE training code with deterministic T4/L4 presets, safe resumable checkpointing, quantized `.nnue` export, a turnkey 8–9 hour Colab notebook, and exact PyTorch-vs-C++ evaluation parity verification.
- **Requirements:** R3, R4, R5
- **Files:** `train/model.py`, `train/dataset.py`, `train/export_nnue.py`, `train/nnue_train.py`, `train/requirements.txt`, `notebooks/train_nnue_colab.ipynb`, `train/tests/test_parity.py`
- **Approach:** Implement `(768 -> 512)x2 -> 1` SCReLU model using `nn.EmbeddingBag`, vectorized memory-mapped `.wbin` dataset loader, deterministic hardware presets (`t4`, `l4`, `smoke`) auto-selected from detected GPU name, AdamW + cosine annealing + WDL-blended sigmoid MSE loss, safe `weights_only=True` checkpoints with opt-in Google Drive persistence, CRC32 quantized `.nnue` exporter, and a self-contained Colab notebook executing end-to-end training within 8–9 hours.
- **Test Scenarios:** End-to-end smoke training on synthetic `.wbin` shards, checkpoint save/resume verification, quantized `.nnue` export validation, and exact integer centipawn parity (`|py_eval - cpp_eval| == 0`) between Python quantized inference and compiled C++ engine across diverse test FENs including captures, promotions, and black-to-move positions.
- **Verification:** `python3 -m unittest discover -s train/tests -v` passes with exact 0-cp parity against `engine/build/nnue-chess`.

### U5. Baseline-First Elo Verification Gauntlet and Conditional SPSA Tuning Harness

- **Goal:** Provide automated local Elo calibration (`fastchess`/`cutechess-cli` wrapper + built-in Python UCI match runner) and a conditional SPSA search-parameter tuning script.
- **Requirements:** R6, R7
- **Files:** `eval/gauntlet.py`, `eval/match_runner.py`, `eval/tune_spsa.py`, `eval/openings.epd`, `eval/tests/test_eval_tools.py`
- **Approach:** Implement Elo + 95% confidence interval calculation (logistic Elo + Wilson/normal CI bounds) and pass/fail gating against R7 (≥2600 CCRL 95% CI lower bound over ≥400 games), wrap `fastchess`/`cutechess-cli` with single-thread host-matched presets, provide a built-in zero-dependency Python UCI match runner for immediate local self-match/smoke verification, and implement a conditional SPSA loop modifying engine search parameters only when baseline Elo falls short of R7.
- **Test Scenarios:** Elo + 95% CI math unit tests against known W/D/L tables; gate pass/fail boundary checks; live 2-game Blitz smoke match executed via `eval/match_runner.py` driving the compiled `nnue-chess` binary with zero illegal moves or crashes; SPSA perturbation update unit test.
- **Verification:** `python3 -m unittest discover -s eval/tests -v` passes including live compiled UCI engine match execution.

### U6. Hardened Lichess Bot Deployment, CI Workflow, and Public Repository Documentation

- **Goal:** Package the hardened turnkey `lichess-bot` configuration, GitHub Actions CI, security hygiene, and full operator documentation for `SomSamantray/nnue-chess-engine`.
- **Requirements:** R8, R9
- **Files:** `.gitignore`, `deploy/config.yml.example`, `deploy/run_bot.sh`, `deploy/Dockerfile`, `.github/workflows/ci.yml`, `README.md`, `LICENSE`
- **Approach:** Configure `lichess-bot` for standard FIDE Blitz/Rapid only (`variants: [standard]`, `fromPosition` declined, `concurrency: 1`, `Threads: 1`, bounded `Hash`, optional public Polyglot opening book toggle), inject `LICHESS_BOT_TOKEN` via environment variable in `deploy/run_bot.sh` (never committed), add `.github/workflows/ci.yml` executing all build, sanitizer, Perft, UCI/weight, shard, parity, and eval checks on Ubuntu, and author a concise, reproducible `README.md`.
- **Test Scenarios:** `deploy/run_bot.sh --dry-run` validates missing-token rejection and clean config rendering without leaking secrets; `git status` / secret scan verifies zero credentials in repository; CI workflow YAML syntax validation passes.
- **Verification:** `bash deploy/run_bot.sh --dry-run` (with dummy test env var) and `python3 -c "import yaml; yaml.safe_load(open('.github/workflows/ci.yml'))"` pass cleanly.

---

## Verification Contract

| Gate | Command | Scope | Pass Criterion |
|---|---|---|---|
| Engine Release Build & Perft | `make -C engine clean release test-perft` | U1 | Compiles cleanly with `-Wall -Wextra -Werror` and matches exact Perft node counts across all test positions |
| Engine UCI, NNUE & Sanitizers | `make -C engine test-uci test-sanitizers` | U2 | Zero ASan/UBSan faults on malformed UCI/FEN, 500-ply histories, corrupted `.nnue` files, and incremental vs. refresh accumulator parity |
| WDL Shard Pipeline Tests | `python3 -m unittest discover -s data/tests -v` | U3 | All shard pack/unpack, filtering, and checksum tests pass |
| Trainer Smoke & C++ Eval Parity | `python3 -m unittest discover -s train/tests -v` | U4 | Mini training + checkpoint resume + `.nnue` export passes with 0-cp exact parity against compiled C++ engine |
| Eval Harness & Live UCI Match | `python3 -m unittest discover -s eval/tests -v` | U5 | Elo/CI math, SPSA step tests, and live compiled UCI engine Blitz smoke match complete with zero errors |
| Deployment Dry-Run & Secret Hygiene | `bash -n deploy/run_bot.sh && bash deploy/run_bot.sh --check` | U6 | Deployment wrapper validates config/env guard cleanly with zero tokens tracked in git |
| GitHub Actions CI | `gh pr checks` | U1–U6 | All CI checks pass green on the public repository PR |

---

## Definition of Done

- All six units (U1–U6) are implemented cleanly from scratch in the repository root with zero dead-end or experimental leftover files.
- Every local gate in the Verification Contract passes in full with real command output recorded.
- No secrets, Lichess tokens, or large raw datasets exist in the working tree or git history.
- The public repository `SomSamantray/nnue-chess-engine` is created and pushed with an open Pull Request passing GitHub Actions CI, ready for the author to execute the 8–9 hour Colab L4/T4 training notebook, run the 400-game host-matched 2600+ CCRL gauntlet, and launch the live Lichess bot.


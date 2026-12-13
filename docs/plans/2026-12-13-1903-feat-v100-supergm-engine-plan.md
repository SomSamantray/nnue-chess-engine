---
title: "v100 Super-GM Engine and Dual NNUEV5 Upgrade - Plan"
type: feat
date: 2026-12-13
topic: v100-supergm-engine
artifact_contract: ce-unified-plan/v1
product_contract_source: ce-brainstorm
execution: code
---

# v100 Super-GM Engine and Dual NNUEV5 Upgrade - Plan

## Goal Capsule

- **Objective:** Lift `BOT Neurazor` on its 2-core / 12 GB ARM64 Oracle VPS into Super-GM playing strength while matching or exceeding `v18` + `best_v3.nnue` search speed and preserving zero-downtime live Lichess operation.
- **Means:** Deliver `v100` in two live-shipped waves: Wave 1 upgrades transposition table storage, Stockfish 18/19-era search heuristics, UCI pondering, 4 GB HugePage hash, selective 6-piece Syzygy tablebases, and a modern GM opening book; Wave 2 trains and deploys a Dual Small+Big Threat-Input Sparse `NNUEV5` evaluator on Colab L4 (25B Hybrid Lc0+S2 positions plus one self-play RL pass) and jointly tunes 50+ engine parameters with SPSA.
- **Product authority:** This document owns user-facing bot behavior, live resource envelopes, gating rules, and scope boundaries across Wave 1 and Wave 2; detailed C++/Rust implementation design belongs to downstream planning.
- **Open blockers:** None (`Resolve Before Planning` is empty).

---

## Product Contract

### Summary

`v100` upgrades `NNUE-Chess` (`BOT Neurazor`) across two independently gated live deployments so the engine plays dramatically stronger chess without sacrificing nodes per second on 128-bit ARM64 hardware. Wave 1 ships multi-entry transposition table evaluation caching, modern threat and hindsight search heuristics, continuous thinking on the opponent's clock (`Ponder`), 4 GB HugePage hash, top 6-piece Syzygy endgames, and a modern GM opening book. Wave 2 then pairs a fast 128-wide reflex network with a sparsity-regularized threat-input deep network trained on 25B positions plus Wave 1 self-play RL, finished with 50-parameter joint SPSA tuning.

### Problem Frame

`v18` established strong ARM64 PGO throughput (`816,553 nps` single-core and `1.44–1.53M nps` dual-core on `best_v3.nnue`) and proved deep `NNUEV4` parity (`best_v4.nnue`), but exposed a hard speed-versus-accuracy trade-off on Oracle Neoverse-N1 (`611,271 nps` on `best_v4.nnue`, `-25.1%` slower than `best_v3.nnue`). Because the `25%` node-rate loss cancelled `best_v4.nnue`'s per-node gains at ARM64-calibrated LTC (`-3.47 ± 38.06 Elo` across 100 games), production stayed on `best_v3.nnue`.

Meanwhile, three large sources of free strength remain unused on the upgraded 2-core / 12 GB RAM / 81 GB disk Oracle VPS. First, the single-slot transposition table drops collisions and stores neither `static_eval` nor `tt_pv`, forcing redundant NNUE evaluations on non-cutoff hits. Second, both CPU cores sit idle for roughly half of every Lichess game because the engine lacks UCI `Ponder`. Third, `v18` lacks the 2025–2026 search heuristics (threat-aware history, 4/6-ply and low-ply history, major-piece and 2-ply continuation correction history, hindsight depth adjustments, fractional-ply LMR) and threat-aware dual-network evaluation that separate ~2900–3100 engines from ~3500+ Super-GM engines.

### Key Decisions

- **Two live-shipped waves (Wave 1 then Wave 2)** — Ships immediate zero-GPU search, TT, and VPS gains first and uses the upgraded Wave 1 engine to generate higher-quality Wave 2 self-play RL data (session-settled: user-directed — chosen over Wave-1-only, Wave-2-only, and single monolithic deployment: delivers immediate live Elo gains and strengthens Wave 2 self-play). Governs R1, R2, R3, R4, R5, R6, R7, R8, R9, R10, R11, R12, R13, R14, R15.
- **Dual Small+Big Threat-Input Sparse `NNUEV5` with 1-pass Self-Play RL** — Routes obvious positions to a fast 128-wide net and sharp positions to a sparsity-regularized threat-input deep net so net speed matches or exceeds `best_v3.nnue` on 128-bit ARM64 (session-settled: user-directed — chosen over single wide shallow net and 2-generation RL: avoids 128-bit NEON slowdown while bounding RL complexity). Governs R8, R9, R10, R11.
- **Colab L4 full-scale Wave 2 budget (~8–11 hrs, ~22–30 CU, off-GPU datagen)** — Trains the Small Net (~2B positions) and Threat-Input Big Net (25B positions, `<= 180 GB` peak disk) plus one Big-Net-only self-play RL pass across checkpointed L4 sessions (~3% of the 858.31 CU balance) with self-play data generation offloaded to CPU (session-settled: user-approved — chosen over capping at 5–6 hrs and cutting Big Net positions: preserves full 25B Threat-Input quality and realistic L4 throughput). Governs R9, R10, R15.
- **Max out 2-core / 12 GB / 81 GB Oracle VPS live resources** — Enables UCI `Ponder`, 4 GB HugePage hash, top ~25 GB 6-piece Syzygy endgames, and a modern GM opening book while preserving `Threads: 2` and `concurrency: 1` (session-settled: user-directed — chosen over light-disk 5-piece-only, no-Ponder, and engine-only configs: extracts full strength from already-provisioned VPS capacity). Governs R1, R6, R7, R14.
- **Keep live Lichess matchmaking unchanged at `1800–2300 ± 300`** — Preserves the existing `3+2`/`3+3`/`5+2`/`5+3` Standard Rated opponent pool while upgrading engine strength underneath (session-settled: user-directed — chosen over raising the rating ceiling to 3400–3500: isolates engine strength changes without altering pairing behavior). Governs R14.
- **Strict ARM64-calibrated SPRT and zero-regression gate** — Every major Wave 1 and Wave 2 capability must prove net Elo gain or neutral-speed accuracy gain at true Oracle ARM64 speed ratios before promotion; losing features are tuned or reverted rather than shipped. Governs R12, R13.
- **Build on existing lazy `NNUEStack` rather than re-implementing deferral** — Code verification confirmed `engine/src/nnue.cpp` already defers accumulator materialization via `NNUEStack::push_apply`/`materialize`, so Wave 1 evaluation speedups come from TT static-eval caching and prefetching rather than stack deferral. Governs R1.

### Requirements

**Wave 1 — Transposition Table & Memory Performance**

- R1. Replace the single-slot transposition table with a cache-line-aligned multi-entry bucket table supporting `Hash` up to `4096` MB with Linux HugePage backing, storing raw `static_eval` and a `tt_pv` flag per entry so non-cutoff TT hits reuse cached evaluations instead of re-invoking NNUE.
- R2. Add software TT prefetching on child move generation and verify zero ThreadSanitizer data races under multi-threaded Lazy SMP (`Threads >= 2`).

**Wave 1 — Stockfish 18/19-Era Search Pack**

- R3. Add threat-aware quiet move history indexing moves by whether the moving piece starts on or enters an opponent-attacked square.
- R4. Expand move-ordering and evaluation-correction memory with 4-ply and 6-ply continuation history, low-ply history (`ply < 4`), major-piece (`Q`/`R`) correction history, and 2-ply continuation correction history.
- R5. Upgrade depth management with hindsight depth adjustments on unexpected static-evaluation swings and fractional-ply LMR incorporating `tt_pv`, `improving`, and deeper/shallower re-search conditions.

**Wave 1 — Live 2-Core / 12 GB VPS Superpowers**

- R6. Implement full UCI `Ponder` (`Ponder` option, `bestmove <move> ponder <move>`, `go ponder`, `ponderhit`, and clean `stop` interruption) with race-free clock handoff under `Threads: 2`.
- R7. Deploy Wave 1 to the Oracle VPS configured with `Threads: 2`, `Hash: 4096`, `Ponder: true`, `concurrency: 1`, RAM-pre-warmed 5-piece Syzygy plus ~25 GB of promotion-closed WDL-only (`.rtbw`) 6-piece Syzygy tables (`SyzygyProbeLimit: 6`, interior 6-piece probe depth `>= 6`, cold-cache VPS probe latency verified), and a modern Grandmaster Polyglot opening book replacing `gm2001.bin`.

**Wave 2 — Dual Small+Big Threat-Input Sparse `NNUEV5`**

- R8. Implement a backwards-compatible `NNUEV5` dual-network inference path pairing a fast 128-wide Small Net (returning immediately when `|small_eval|` exceeds a tunable cutoff) with a Threat-Input L1-Sparse deep Big Net, retaining 0-cp parity between Python export and C++ ARM64 NEON / scalar fallback.
- R9. Before launching full Colab training, pass a zero-GPU dummy-weight Oracle ARM64 throughput check and a 1-superbatch `jw1912/bullet` smoke export with `0`-cp C++ parity; then train the `NNUEV5` Small Net (~2B positions) and Threat-Input L1-Sparse Big Net (25B positions across a `<= 180 GB` peak-disk multi-month Hybrid Lc0 `test80-2024` + `S2` corpus, targeting `<= 25%` L1 non-zero chunk density) on Colab NVIDIA L4.
- R10. Generate a filtered self-play RL dataset (`>= 50M` sharp positions) off-GPU on local/CPU hardware using Wave 1 search paired with the trained R9 `NNUEV5` base checkpoint (with Colab L4 stopped per R15 during datagen), then run a single Big-Net-only RL fine-tune pass on a second Colab L4 session blended with the Hybrid Lc0+S2 anchor corpus while keeping the Small Net frozen.
- R11. Expand `eval/tune_spsa.py` to jointly tune 50+ hardware-neutral Wave 1 and Wave 2 search, fractional LMR, and correction-history parameters across `>= 40,000` local short-TC `fastchess` games (excluding live Blitz/Rapid time-management constants per `eval/tune_spsa.py`), and calibrate the Dual-Net cutoff threshold separately using an ARM64-speed-ratio sweep.

**Verification, Release Hygiene, and Live Operations**

- R12. Gate Wave 1 cumulative strength (`v100-wave1` vs `v18`), Wave 2 RL-vs-base (`R10` vs `R9` before SPSA), and Wave 2 cumulative strength (`v100-wave2` vs `v100-wave1` and vs `v18`) with ARM64-calibrated `fastchess` LTC SPRT (`60+0.6`) plus an offline gauntlet against 2–3 CCRL-calibrated open-source engines, requiring zero crashes, zero time forfeits, and zero sanitizer (`ASan`/`UBSan`/`TSan`) findings; if `NNUEV5` fails to beat Wave 1 at ARM64 speed, ship Wave 2's verified SPSA-tuned engine on `best_v3.nnue` while archiving `NNUEV5` on the release.
- R13. Publish Wave 2 weights and checkpoint archives on a GitHub Release while keeping large checkpoint zips, raw training binaries, books, and secrets out of git history and ensuring 100% green GitHub Actions CI before merging each wave to `main`.
- R14. Perform both Wave 1 and Wave 2 live Oracle VPS cutovers only when zero Lichess games are active (`playing == None`), keeping live matchmaking at `1800–2300 ± 300` (`3+2`/`3+3`/`5+2`/`5+3` Standard Rated) and `neurazor-bot.service` enabled on boot.
- R15. Destroy any Colab GPU instance immediately after SHA-256-verified weight and checkpoint download and double-verify `Active assignments: 0` and `Usage rate: 0.00/hr` before local gating begins.

### Key Flows

```mermaid
flowchart TB
  A[Enter Search Node] --> B{4-Way TT Hit?}
  B -->|Cutoff| C[Return TT Score]
  B -->|Hit, No Cutoff| D[Reuse Cached raw_eval + tt_pv]
  B -->|Miss| E[Run 128-Wide Small Net]
  E --> F{"|small_eval| > Cutoff?"}
  F -->|Yes ~45% nodes| G[Return Small Net Eval]
  F -->|No, Sharp Position| H[Run Sparse Threat-Input Big Net]
  D --> I[Apply 7-Table CorrHist + Search]
  G --> I
  H --> I
```

- F1. Dual-Net + TT Cached Evaluation Path
  - **Trigger:** Search reaches a non-check node requiring static evaluation.
  - **Steps:** Probe the 4-way TT cluster (`R1`); on a non-cutoff hit reuse cached `raw_eval` and `tt_pv`; on a miss evaluate the 128-wide Small Net (`R8`); if `|small_eval|` is within the sharp cutoff window, materialize and run the sparse Threat-Input Big Net; apply expanded correction history (`R4`).
  - **Outcome:** Sharp positions receive full threat-aware deep evaluation while TT hits and lopsided nodes bypass Big Net cost entirely.
  - **Covered by:** R1, R4, R8

- F2. Live UCI Ponder Cycle on Lichess
  - **Trigger:** `BOT Neurazor` plays a move with a valid ponder move while `Ponder: true` and `concurrency: 1`.
  - **Steps:** Engine outputs `bestmove <m> ponder <p>` (`R6`); `lichess-bot` starts `go ponder` on the predicted opponent reply across `Threads: 2`; if the opponent plays `<p>`, `lichess-bot` sends `ponderhit` and the engine transitions smoothly into timed search without discarding tree state; if the opponent plays another move, `lichess-bot` sends `stop` and starts a fresh timed search.
  - **Outcome:** Both ARM64 cores search continuously during opponent think time with zero clock forfeits or stale-search races.
  - **Covered by:** R2, R6, R7

- F3. Pre-Gating Colab Teardown and Zero-Interruption Wave Cutover
  - **Trigger:** For Wave 2, each Colab L4 training session (R9 base training, then R10 RL fine-tuning after off-GPU CPU datagen) finishes and weights/checkpoints are ready for download; for either wave's live cutover, all C++/Python/sanitizer suites, green CI, and ARM64-calibrated LTC SPRT pass (`R12`, `R13`).
  - **Steps:** After each Wave 2 Colab L4 session (before CPU datagen and before local SPRT gating), download and SHA-256-verify weights/checkpoints then immediately destroy Colab L4 and double-verify zero billing (`R15`); once a wave clears local gating and green CI (`R12`, `R13`), wait on Oracle VPS until zero live games are active (`R14`), rebuild the PGO binary from `main`, pre-warm 5-piece Syzygy in RAM, verify live UCI options (`Hash=4096`, `Threads=2`, `SyzygyPath`, `Ponder`), and restart `neurazor-bot.service`.
  - **Outcome:** GPU billing stops immediately after every training session (never running during CPU datagen or local SPRT), and each upgraded wave goes live with zero aborted games.
  - **Covered by:** R7, R10, R12, R13, R14, R15

### Acceptance Examples

- AE1. **Covers R1, R8.**
  - **Given** a non-cutoff TT hit on a previously evaluated position, **When** the node requires `static_eval`, **Then** the engine reuses the TT-cached `raw_eval` without invoking either the Small Net or Big Net.
- AE2. **Covers R8.**
  - **Given** a TT-miss position where the Small Net evaluates `+850 cp` (above the cutoff threshold) vs `+40 cp` (within the cutoff threshold), **When** `evaluate` runs, **Then** the `+850 cp` position returns immediately from the Small Net while the `+40 cp` position invokes the Threat-Input Big Net and matches Python reference evaluation within `0` cp.
- AE3. **Covers R6.**
  - **Given** `Threads=2`, `Ponder=true`, and an active `go ponder` search, **When** `ponderhit` arrives (or `stop` arrives on ponder miss), **Then** the engine transitions cleanly to real clock management (or stops within `< 50 ms`) with zero crashes, zero illegal moves, and zero TSan warnings.
- AE4. **Covers R7, R14.**
  - **Given** an active live Lichess game on `BOT Neurazor`, **When** a Wave 1 or Wave 2 VPS cutover is triggered, **Then** the deployment waits until `playing == None` before stopping `neurazor-bot.service`, preserves `opponent_min_rating: 1800` / `opponent_max_rating: 2300` / `opponent_rating_difference: 300`, and starts cleanly with `Hash: 4096`, `Threads: 2`, `Ponder: true`, and `SyzygyProbeLimit: 6`.
- AE5. **Covers R9, R12, R15.**
  - **Given** completed Colab L4 training for `NNUEV5`, **When** `quantised.bin` and checkpoints finish downloading and SHA-256 checks match, **Then** Colab is stopped and verified at `Active assignments: 0` / `Usage rate: 0.00/hr` twice before ARM64-calibrated LTC SPRT decides promotion against Wave 1.

### Success Criteria

- **Wave 1 Strength & Diagnostics:** Cumulative ARM64-calibrated LTC SPRT (`60+0.6`) gain of at least **`+70 Elo`** over `v18` (`best_v3.nnue`) before Ponder, verified `Ponder` stability over 50+ live/local ponder games, verified cold-cache 6-piece VPS probe latency without blitz forfeits, and idle Oracle ARM64 `bench 11` NPS recorded as an informational diagnostic against `v18` (`816,553 nps` 1-core / `1.44–1.53M nps` 2-core).
- **Wave 2 Strength & External Anchor:** Cumulative ARM64-calibrated LTC SPRT (`60+0.6`) gain of at least **`+60 Elo`** over Wave 1 (**`>= +130 Elo`** cumulative offline over `v18`, excluding Ponder's live gain) plus positive offline gauntlet performance against 2–3 CCRL-calibrated open-source engines, with idle Oracle ARM64 `bench 11` NPS and Big Net L1 NNZ density (`<= 25%` target) recorded as informational diagnostics.
- **VPS Resource Headroom:** Live 2-core Oracle VPS stays within `<= 6.5 GB` active RAM (`>= 4.5 GB` free/cache headroom for OS + 5-piece Syzygy) and `>= 45 GB` free disk after selective 6-piece Syzygy and modern GM book installation.
- **Reliability:** Zero crashes, zero time forfeits across all SPRT matches, zero ASan/UBSan/TSan findings, and `0`-cp Python-to-C++ `NNUEV5` export parity across all test FENs.

### Scope Boundaries

**Deferred for later**
- Multi-generation (`>= 2` round) self-play RL loops after Wave 2's first RL pass.
- Raising live Lichess matchmaking rating bands above `1800–2300 ± 300`.
- Selective ARMv8.6 `I8MM` (`vmmlaq_s32`) SIMD kernels (Oracle A1 Neoverse-N1 only supports `SDOT`).

**Out of scope**
- Downloading the full ~150 GB 6-piece or 7-piece Syzygy set locally (exceeds 81 GB free VPS disk; 7-piece stays on Lichess online EGTB).
- Multi-game concurrency (`concurrency > 1`) on the 2-core VPS.
- Re-implementing lazy `NNUEStack` deferral (already implemented in `v18`).
- Modifying the Cloudflare Pages live spectator redirect (`neurazor.pages.dev`).

### Dependencies and Assumptions

- **Colab L4 availability:** Assumes Colab L4 (`24 GB` VRAM, `236 GB` disk, ~`2.73 CU/hr`) remains accessible on the user's `858.31` CU account; if L4 capacity is temporarily unavailable (`HTTP 503`), Wave 2 retries L4 or falls back to T4 with adjusted superbatch checkpointing.
- **`jw1912/bullet` threat-input & sparsity support:** Assumes `jw1912/bullet` supports or permits custom sparse Threat-Input feature layouts and L1 sparsity regularization in Rust/CUDA without rewriting the CUDA kernel stack from scratch; validated at the start of Wave 2 planning.
- **Public 6-piece Syzygy & GM opening book mirrors:** Assumes publicly redistributable 6-piece Syzygy tables (`tablebase.lichess.ovh`) and a permissively licensed modern Polyglot `.bin` GM opening book are reachable from the Oracle VPS.
- **Oracle Always Free CPU policy:** Assumes continuous 2-core utilization under `Ponder: true` during active games remains within Oracle Always Free A1.Flex operating norms.

### Outstanding Questions

**Resolve Before Planning**
- None.

**Deferred to Planning**
- Exact 64-byte 4-entry TT bucket bit-packing layout (`key16`, `move`, `score`, `raw_eval`, `depth`, `bound`, `age`, `tt_pv`) and lockless atomic synchronization strategy under TSan.
- Exact Threat-Input feature encoding size and incremental update cost on ARM64 NEON (`FullThreats` vs compact attack/defense bit-features vs `32` king buckets).
- Exact list of ~25 GB highest-frequency 6-piece Syzygy table filenames (e.g., `KRPKR`, `KPPKP`, `KQPKQ`, `KRRKR`, `KRPKB`, `KRPKN`, `KBBKN`, etc.) and chosen modern Polyglot GM opening book source.
- Exact `bullet` L1 sparsity penalty schedule and Dual-Net initial cutoff threshold prior to ARM64-speed-ratio calibration.
- Selection of 2–3 CCRL-calibrated open-source reference engines for the offline external gauntlet in R12.
- Off-GPU CPU compute distribution for R10 self-play RL data generation (`>= 50M` positions across local Apple Silicon and/or non-GPU CPU workers while Colab L4 stays stopped).

### Sources and Research

- `engine/src/tt.hpp` — Confirmed single-slot `AtomicTTEntry`, `MAX_HASH_MB = 4096`, no `raw_eval`/`static_eval`, no `tt_pv`.
- `engine/src/nnue.hpp`, `engine/src/nnue.cpp` — Confirmed 60-byte `NNUEHeaderV4` and existing lazy `NNUEStack::push_apply`/`materialize` + Finny caching.
- `engine/src/search.hpp`, `engine/src/search.cpp` — Confirmed 1-ply/2-ply `cont_history`, 5-table `corrhist`, integer `lmr_table_`, U6 Double/Negative SE + CutNode LMR, and absence of threat history, 4/6-ply & low-ply history, major-piece/2-ply cont corrhist, and hindsight depth adjustments.
- `engine/src/uci.cpp` — Confirmed UCI options (`Hash`, `Threads`, `EvalFile`, `Syzygy*`, 11 SPSA options) and absence of `Ponder` / `go ponder` / `ponderhit`.
- `train/bullet/v4_trainer.rs`, `train/bullet/run_colab_v4.sh` — Baseline Bullet CUDA `NNUEV4` trainer and disk-bounded Hybrid Lc0+S2 pipeline.
- `eval/tune_spsa.py` — Existing 11-parameter `fastchess` SPSA tuner.
- `deploy/config.yml.example`, `weights/benchmarks_v18.json` — Verified `v18` production baseline (`816,553 nps` `best_v3.nnue` vs `611,271 nps` `best_v4.nnue` on idle 1-core Oracle ARM64 PGO).
- External research (2025–2026): Stockfish 18/19 (`SFNNv10–16` Dual Small+Big NNUE, `FullThreats`, `ttPv`, Threat History, Hindsight depth adjustments, expanded Correction History), PlentyChess / Viridithas / Obsidian / Alexandria (`~3630–3645` CCRL threat inputs, self-play RL, multi-layer architectures), and `jw1912/bullet`.

---

## Planning Contract

### Key Technical Decisions

- KTD1. **64-byte 4-way lockless atomic TT cluster with zero extra memory per entry** — Pack `move` (16b), `score` (16b), `raw_eval` (16b, sentinel `-32001`), `depth` (7b), `bound` (2b), `tt_pv` (1b), and `age` (6b) into `uint64_t data` (64 bits total) paired with `key_xor_data` (`16 bytes/entry`, `4 entries = 64 bytes/cluster`, full 64-bit Zobrist verification, `0` TSan races) and Linux `madvise(..., MADV_HUGEPAGE)` for 2 MiB HugePage alignment. Governs R1, R2.
- KTD2. **Dedicated 6-piece interior Syzygy probe depth floor (`>= 6`)** — Keep RAM-cached 5-piece tables probing at `SyzygyProbeDepth` (`1`) while enforcing `depth >= max(SyzygyProbeDepth, 6)` whenever `piece_count == 6`, and download promotion-closed WDL-only (`.rtbw`) 6-piece families (~25 GB) so disk-backed probes never stall `3+2` blitz search. Governs R7.
- KTD3. **Triangular root PV + atomic `pondering_` / `start_time_ns_` UCI Ponder** — Track worker-0 triangular PV so `SearchResult` supplies `ponder_move` (`pv[1]` with TT fallback), ignore soft/hard limits while `pondering_` is true, wait for `stop` or `ponderhit` if max depth completes during ponder, and atomically reset `start_time_` on `ponderhit` with zero TSan races. Governs R6.
- KTD4. **Zero-GPU ARM64 throughput + 1-SB Bullet smoke gate before Wave 2 Colab training** — Require a dummy-weight idle Oracle ARM64 `bench 11` check and a 1-superbatch `jw1912/bullet` `0`-cp parity check before committing 8–11 hrs of Colab L4 compute to R9/R10. Governs R8, R9, R12, R15.
- KTD5. **Two-PR wave delivery** — Ship PR1 (`feat/v100-wave1-supergm-core`, Wave 1) through full verification, green CI, and live Oracle VPS cutover first, then PR2 (`feat/v100-wave2-dual-nnuev5`, Wave 2) using the deployed Wave 1 engine for off-GPU self-play RL datagen. Governs R1–R15.

---

## Implementation Units

### PR1: Wave 1 — TT Overhaul, Stockfish 18/19 Search Pack, UCI Ponder & Live VPS Cutover

Waits on: none.

### U1. 64-Byte 4-Way Lockless Atomic TT, Cached Static Eval, `tt_pv`, Prefetch & HugePages

- **Goal:** Replace single-slot `AtomicTTEntry` with 64-byte 4-entry clusters caching `raw_eval` and `tt_pv`, add Linux `MADV_HUGEPAGE` allocation and software prefetching, and reuse cached `raw_eval` on non-cutoff TT hits.
- **Files:** `engine/src/tt.hpp`, `engine/src/search.cpp`, `engine/tests/test_uci_and_nnue.cpp`
- **Test scenarios:** Unit test 4-way replacement under same-bucket collisions, `raw_eval` and `tt_pv` roundtrip, `Hash=4096` option range, and TSan `Threads=4` lockless stress test.
- **Verification:** `make -C engine clean release test-perft test-uci test-sanitizers test-tsan`

### U2. Stockfish 18/19-Era Search Monster Pack & 6-Piece Syzygy Depth Guard

- **Goal:** Add incremental `major_hash()` to `Position`, enemy-threat bitboard and threat-indexed quiet history (`history[2][64][64][2][2]`), 4-ply/6-ply continuation history, low-ply history (`ply < 4`), 7-table correction history (adding major-piece and 2-ply continuation corrhist), hindsight depth adjustments, 1024-unit fractional-ply LMR with `tt_pv` and deeper/shallower re-search, and 6-piece interior probe depth floor (`>= 6`).
- **Files:** `engine/src/position.hpp`, `engine/src/position.cpp`, `engine/src/search.hpp`, `engine/src/search.cpp`, `engine/tests/test_perft.cpp`, `engine/tests/test_uci_and_nnue.cpp`
- **Test scenarios:** `major_hash()` incremental-vs-scratch parity across perft & 300-move games; threat-history, hindsight, fractional LMR, and 7-table corrhist under ASan/UBSan/TSan; STC SPRT (`10+0.1`) non-regression/gain check over `v18`.
- **Verification:** `make -C engine clean release test-perft test-uci test-sanitizers test-tsan`

### U3. Full UCI `Ponder` Support

- **Goal:** Add triangular PV extraction (`best_move` + `ponder_move`), `option name Ponder type check default false`, `go ponder`, `ponderhit`, and clean ponder-stop synchronization across `Threads >= 1`.
- **Files:** `engine/src/search.hpp`, `engine/src/search.cpp`, `engine/src/uci.hpp`, `engine/src/uci.cpp`, `engine/tests/test_uci_and_nnue.cpp`, `deploy/config.yml.example`, `deploy/run_bot.sh`
- **Test scenarios:** UCI unit & TSan (`Threads=4`) tests for `bestmove <m> ponder <p>`, `go ponder` → `ponderhit`, `go ponder` → `stop` (< 50 ms stop latency), and ponder-completes-max-depth waiting until `stop`/`ponderhit`.
- **Verification:** `make -C engine test-uci test-sanitizers test-tsan` + `LICHESS_BOT_TOKEN=ci_dummy bash deploy/run_bot.sh --check`

### U4. Wave 1 ARM64 Calibration, LTC SPRT, CCRL Gauntlet, PR1 & Live VPS Cutover

- **Goal:** Calibrate Wave 1 PGO NPS on Oracle ARM64, pass ARM64-calibrated LTC SPRT (`60+0.6`, `v100-wave1` vs `v18`) and offline CCRL external gauntlet, verify ponder stability over 50+ games, land PR1 with green CI, and cut over Oracle VPS (`Threads: 2`, `Hash: 4096`, `Ponder: true`, promotion-closed `.rtbw` ~25 GB 6-piece Syzygy, modern GM Polyglot book, unchanged `1800–2300 ± 300` matchmaking) at zero active games.
- **Files:** `weights/benchmarks_v100_wave1.json`, `README.md`, Oracle VPS `/home/ubuntu/neurazor/{config.template.yml,start_bot.sh}`
- **Verification:** ARM64-calibrated `eval/sprt.py` LTC SPRT + cold-cache 6p Syzygy probe check on VPS + live `journalctl -u neurazor-bot.service` startup verification.

---

### PR2: Wave 2 — Dual Small+Big Threat-Input Sparse `NNUEV5`, Self-Play RL & 50-Param SPSA

Waits on: PR1 merged and Wave 1 deployed live.

### U5. Dual `NNUEV5` Inference, Bullet Trainer & Pre-Training ARM64 Speed Gate

- **Goal:** Implement backwards-compatible `NNUEV5` Dual Small (`128`) + Big Threat-Input L1-Sparse evaluator (`0`-cp scalar & ARM64 NEON parity), Bullet Rust/CUDA trainers with L1 sparsity regularization, and pass both the zero-GPU dummy-weight Oracle ARM64 `bench 11` check and 1-superbatch Bullet smoke parity gate before full training.
- **Files:** `engine/src/nnue.hpp`, `engine/src/nnue.cpp`, `engine/src/eval.cpp`, `engine/src/uci.cpp`, `engine/tests/test_uci_and_nnue.cpp`, `train/bullet/v5_small_trainer.rs`, `train/bullet/v5_big_trainer.rs`, `train/bullet/run_colab_v5.sh`, `train/export_bullet_v5.py`, `train/tests/test_nnue_v5_export.py`
- **Verification:** `make -C engine test-uci test-sanitizers test-tsan`, `python3 -m unittest discover -s train/tests -v`, idle Oracle ARM64 dummy-weight `bench 11`.

### U6. Colab L4 Dual `NNUEV5` Training, Off-GPU Self-Play RL & Immediate GPU Teardowns

- **Goal:** Train Small Net (~2B) and Threat-Input Sparse Big Net (25B, `<= 180 GB` peak disk, `<= 25%` L1 density) on Colab L4 Session 1 → SHA-256 download + double-verified `0` active GPU teardown → generate `>= 50M` sharp self-play RL positions off-GPU using Wave 1 search + R9 `NNUEV5` base net → run Big-Net-only RL fine-tune on Colab L4 Session 2 → SHA-256 download + double-verified `0` active GPU teardown.
- **Files:** `weights/best_v5_small.nnue`, `weights/best_v5_big.nnue` (plus gitignored `weights/nnue_v5_checkpoints.zip` for GitHub Release `v5.0.0`).
- **Verification:** `0`-cp Python-to-C++ parity, `nnuestats` density `<= 25%`, `colab sessions && colab usage` verified twice after every GPU session.

### U7. R10-vs-R9 Gate, 50-Param SPSA, ARM64 Cutoff Sweep, Release `v5.0.0`, PR2 & Live Cutover

- **Goal:** Gate R10 vs R9 via ARM64-calibrated SPRT, expand `eval/tune_spsa.py` to 50+ hardware-neutral search/LMR/corrhist parameters across `>= 40,000` short-TC games (excluding time management), sweep the Dual-Net cutoff on ARM64 speed ratios, run final LTC SPRT (`v100-wave2` vs `v100-wave1` and `v18` + CCRL gauntlet, falling back to `best_v3.nnue` if `NNUEV5` regresses), publish Release `v5.0.0`, merge PR2 with green CI, and cut over live Oracle VPS at zero active games.
- **Files:** `eval/tune_spsa.py`, `eval/tests/test_eval_tools.py`, `weights/benchmarks_v100_wave2.json`, `README.md`
- **Verification:** Full test suites, ARM64-calibrated LTC SPRT, green GitHub Actions CI, live VPS `journalctl` verification.

---

## Verification Contract

| Suite / Gate | Command | Applies To | Pass Signal |
|---|---|---|---|
| C++ Release + Perft + UCI + ASan/UBSan + TSan | `make -C engine clean release test-perft test-uci test-sanitizers test-tsan` | U1, U2, U3, U5, U7 | Exit 0, 0 warnings, 0 sanitizer findings |
| Python Unit Tests | `python3 -m unittest discover -s data/tests -v && python3 -m unittest discover -s train/tests -v && python3 -m unittest discover -s eval/tests -v` | U4, U5, U7 | 100% pass, 0-cp NNUE parity |
| Deploy Dry-Run Check | `bash -n deploy/run_bot.sh && LICHESS_BOT_TOKEN=ci_dummy bash deploy/run_bot.sh --check` | U3, U4, U7 | Exit 0, token redacted |
| ARM64-Calibrated LTC SPRT | `python3 eval/sprt.py --tc 60+0.6 --new-tc-scale <arm64_ratio> --elo0 0 --elo1 15` | U4, U7 | H1 accepted or target Elo floor met, 0 crashes/forfeits |
| Colab Zero-Billing Verification | `colab stop --all && colab sessions && colab usage` (run twice) | U6 | `Active assignments: 0`, `Usage rate: 0.00/hr` |
| Live VPS Cutover Health | `systemctl is-active neurazor-bot.service && journalctl -u neurazor-bot.service -n 30` | U4, U7 | `active`, `Engine configuration OK`, `Hash=4096`, `Threads=2`, `Ponder`, Syzygy loaded |

## Definition of Done

- PR1 (Wave 1) and PR2 (Wave 2) each pass all Verification Contract checks, code simplification, independent code review, and 100% green GitHub Actions CI before live cutover.
- Both live Oracle VPS cutovers execute with zero interrupted Lichess games and unchanged `1800–2300 ± 300` matchmaking.
- All Colab GPU sessions are destroyed and double-verified at `0` active sessions and `0.00/hr` immediately after verified weight download.

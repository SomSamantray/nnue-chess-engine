---
title: V3 to V8 Engine Upgrade Pipeline - Plan
type: feat
date: 2026-12-09
topic: v3-to-v8-pipeline
artifact_contract: ce-unified-plan/v1
product_contract_source: ce-brainstorm
execution: code
---

# V3 to V8 Engine Upgrade Pipeline - Plan

## Goal Capsule

- **Objective:** Lift `BOT Neurazor` from its current `v3` plateau (~2580 Lichess Blitz) toward master-to-grandmaster bot strength (~2850–3000+ Blitz) in a single-day staged rollout with zero live forfeits and statistically verified Elo gains.
- **Means:** An overlapped dual-track `v4`–`v8` upgrade pipeline (`KTD1`–`KTD9`) combining immediate VPS book/tablebase deployment, C++ search/threading upgrades, `fastchess` SPRT gating, Colab T4 `jw1912/bullet` `NNUEV3` training, and an overnight local SPSA tuning pass.
- **Product Authority:** This Product Contract owns the `v4` through `v8` upgrade pipeline (`deploy/`, `engine/`, `eval/`, `train/`, and Oracle VPS/Colab operations). Future Oracle Cloud 4-OCPU VM resizing, native in-search Syzygy probing, and `v9`–`v10` self-play data generation are outside active scope.
- **Execution Profile:** Single feature branch (`feat/v4-to-v8-pipeline`) and single PR to `main` (with `v4` deployed live on Oracle VPS immediately and `v8` cut over live once all SPRT and ARM64 gates pass), followed by launching the overnight local SPSA tuning job (`v7b` follow-on).
- **Stop Conditions:** Stop and escalate if any stage fails `fastchess` SPRT without a fixable regression, ThreadSanitizer/ASan/UBSan reports errors, Colab T4 teardown fails to reach `0` active assignments / `0.00/hr`, or a settled decision is invalidated by evidence.
- **Open Blockers:** None (`Resolve Before Planning` is empty).

---

## Product Contract

### Summary

Build and execute an overlapped dual-track **V4 → V8** upgrade pipeline today for `nnue-chess-engine` and live `BOT Neurazor`. We deploy `v4` opening books and endgame tablebases to the Oracle VPS immediately, then run `v8` `NNUEV3` training on Colab T4 in parallel with local `v5` search, `v6` Lazy SMP, and `v7` `fastchess` SPRT engineering. Once the complete stack clears SPRT against `v3`, we perform one clean live cutover to `v8`, tear down Colab, and start an overnight 10,000+ game SPSA tuning run locally.

### Problem Frame

`BOT Neurazor` currently runs `v3`, combining our `v2` search with the `NNUEV2` 1024-hidden network, on a 1-OCPU Oracle ARM64 VPS and has settled at **2580 Blitz** on Lichess (`15W – 20D – 7L` under `v3`, `0` forfeits). Its losses cluster against `2650+` bots that play deeper opening theory out of book, search significantly faster per second on single-core hardware, and convert sharp endgames without horizon errors.

Single-axis upgrades are now hitting diminishing returns: `v3`'s wider network already trades `1.46×` slower NPS against `v1` in fast time controls, while single-pass move generation, pawn-only correction history, lack of multi-threading support, and slow Python-orchestrated match loops bottleneck both playing strength and iteration speed.

### Key Decisions

- **Full V4 → V8 staged pipeline today** — execute all five stages in one coordinated push with per-stage verification gates `(session-settled: user-directed — chosen over narrower fast-track or search-only cuts: user explicitly wants V3 to V8 completed today)`. Governs R1, R3, R5, R7, R10.
- **Overlapped dual-track execution** — ship `v4` live first, then overlap Colab T4 `v8` training with local `v5`–`v7` engineering to compress wall-clock time from ~7–8h to ~4h with only two live VPS cutovers `(session-settled: user-directed — chosen over strict sequential execution and three-cutover live releases: finishes today with minimal live-bot disruption)`. Governs R2, R11, R13.
- **Colab T4 GPU only for `v8` training** — minimize compute-unit burn while training 1B–2B `S2` positions in ~2.5–3.5 hours via `jw1912/bullet` CUDA `(session-settled: user-directed — chosen over L4/A100 GPUs: user prioritized lowest compute-unit cost over shorter GPU runtime)`. Governs R11, R12.
- **Stay on 1 ARM OCPU on Oracle VPS today** — ship multi-core-verified Lazy SMP in C++ while keeping production at `Threads=1` until the user resizes the VM in Oracle Cloud Console `(session-settled: user-directed — chosen over resizing OCI VM today: avoids manual console interruption while keeping 4-core activation a one-line config flip)`. Governs R5, R6.
- **SPRT gating today plus overnight 10,000+ game SPSA** — gate every stage with `fastchess` SPRT during today's rollout and run deep SPSA parameter tuning in the background locally after `v8` ships `(session-settled: user-directed — chosen over short SPSA or SPRT-only: captures deep tuning gains without delaying today's live release or contending with the 1-core VPS)`. Governs R7, R8, R9.
- **Runner-level `v4` books and tablebases** — use `lichess-bot`'s Polyglot book, local 5-piece Syzygy, and 7-piece online EGTB rather than building native C++ Fathom probing today, delivering immediate live Elo with zero search-regression risk. Governs R1, R2.
- **Backwards-compatible `NNUEV3` with safe fallback** — preserve `NNUEV1`/`NNUEV2` weight loading so `v8` can be SPRT-tested directly against prior networks and gracefully fall back to the highest-scoring verified network among `best_v2.nnue` and `best.nnue` if `NNUEV3` underperforms in fixed-time ARM64 Blitz. Governs R10, R13, R14.
- **From-scratch weights and strict resource hygiene** — train all neural weights from scratch in this repo, isolate Lichess credentials outside git, and double-verify Colab GPU teardown after training `(session-settled: user-directed — carried forward from prior sessions over external pretrained weights and unverified session shutdown)`. Governs R2, R11, R12, R15.

### Requirements

**VPS Opening & Endgame Knowledge (`v4`)**

- R1. Configure a Polyglot GM opening book, local 3-4-5-piece Syzygy WDL/DTZ tablebases, and Lichess 7-piece online EGTB in the deployment template and live Oracle VPS bot configuration, extending the existing Polyglot scaffolding in `deploy/config.yml.example` and `deploy/run_bot.sh`.
- R2. Roll `v4` out live to `BOT Neurazor` before starting long-running engine builds, waiting for any active rated game to conclude before restarting the systemd service and keeping Lichess API tokens outside git with `0600` permissions.

**Search Speed, Accuracy & Threading (`v5` & `v6`)**

- R3. Replace upfront single-pass move generation and scoring in main search and quiescence search with a staged `MovePicker` that yields the transposition-table move, winning captures, killers and quiet moves, and losing captures incrementally.
- R4. Extend evaluation correction history beyond pawn hash to include non-pawn, minor-piece, and continuation correction tables alongside dynamic node-and-stability-based time management.
- R5. Add multi-threaded Lazy SMP search exposed via a standard `Threads` UCI spin option with lock-free/thread-safe shared transposition table access and deterministic worker startup and stop synchronization.
- R6. Validate `v6` multi-threading under ThreadSanitizer with zero data races and positive local multi-core scaling (`Threads=4` vs `Threads=1`) while keeping the live 1-OCPU Oracle VPS configured at `Threads=1`.

**Automated Statistical Verification & SPSA Tuning (`v7`)**

- R7. Add a `fastchess`-driven SPRT gating runner under `eval/` backed by an external balanced suite of at least 2,000 unique 6-to-8-ply EPD/PGN openings, using STC (`10+0.1`) for `v5` vs `v3` gain (`elo0=0, elo1=10`) and `v6` vs `v5` single-thread non-regression (`elo0=-10, elo1=0`) gates, and LTC (`60+0.6`, bounded `<= 400` games, `elo0=0, elo1=15`) for the final `v8` release gate and follow-on SPSA validation.
- R8. Upgrade the existing `eval/tune_spsa.py` harness to run high-concurrency `fastchess` matches across expanded search parameters using a dedicated tuning split from the 2,000+ opening suite, and launch a background 10,000+ game SPSA tuning run on local multi-core hardware after `v8` deploys live.
- R9. Require any follow-on `Post-SPSA Tuned Release (v7b)` to pass an independent LTC (`60+0.6`) `fastchess` SPRT match against untuned `v8` on a strictly disjoint validation opening split before merging or deploying tuned constants.

**Next-Generation Neural Network & Training Pipeline (`v8`)**

- R10. Implement `NNUEV3` in C++ with pairwise CReLU activation (`clamp(a, 0, QA) * clamp(b, 0, QA)`), 16 king buckets, Finny accumulator cache tables, and AVX2 plus ARM NEON SIMD kernels while maintaining full loading and evaluation compatibility with `NNUEV1` and `NNUEV2` weight files.
- R11. Freeze the `NNUEV3` binary header, quantization scales, and feature-indexing contract, then pass a pre-launch gate—benchmarking a dummy-weight ARM NEON Finny kernel on the Oracle VPS between games to confirm `>= 699k nps` and verifying a 1-superbatch `jw1912/bullet` smoke export achieves `0`-cp C++ parity—before launching full 1B–2B `S2` training on a Colab T4 GPU in parallel with local `v5`–`v7` engineering.
- R12. Execute Colab T4 training in a foreground session with checkpoint resume support, verify bit-exact `0`-cp parity between exported `best_v3.nnue` and C++ inference, and destroy the T4 runtime immediately upon completion with double verification (`0` active assignments and `0.00/hr` usage).

**Pipeline Rollout, Fallbacks & Release Hygiene**

- R13. Perform a single final live cutover on `BOT Neurazor` to the full `v8` binary and `best_v3.nnue` only after passing an ARM64 NPS-calibrated LTC (`60+0.6`) head-to-head SPRT against the incumbent best network, cumulative LTC SPRT against `v3`, and ARM64 zero-forfeit verification on the Oracle VPS.
- R14. Decide the ARM64 network gate by measuring exact single-core `bench` NPS ratios between `best_v3.nnue`, `best_v2.nnue`, and `best.nnue` on the idle Oracle VPS between games and applying that ratio as an asymmetric time/node handicap in local LTC `fastchess` SPRT; if `best_v3.nnue` fails to beat the strongest incumbent, deploy the SPRT-verified `v5 + v6` binary paired with the highest-scoring verified network instead.
- R15. Merge all verified changes through a CI-green pull request to `main` and publish weights and checkpoint archives on a tagged GitHub Release without committing secrets or oversized zip archives to git.

### Actors

- A1. **Bot Operator (User):** Approves execution milestones, monitors live `BOT Neurazor` Lichess rating, and optionally resizes the Oracle Cloud VM in OCI Console later.
- A2. **Oracle Cloud ARM64 VPS (`BOT Neurazor`):** Hosts the 24/7 `lichess-bot` service (`1` ARM64 Neoverse-N1 OCPU, `9.8 GiB` free RAM, `80 GB` free disk) playing rated Blitz games on Lichess.
- A3. **Local Workstation (Apple Silicon Mac):** Compiles and unit/TSan-tests C++ changes, runs multi-core `fastchess` SPRT gates, and hosts the overnight 10,000+ game SPSA tuning run.
- A4. **Google Colab T4 Runtime:** Streams `linrock/bullet-training-data` `S2` shards and trains `NNUEV3` via `jw1912/bullet` CUDA until completion, then terminates cleanly.

### Key Flows

```mermaid
flowchart TB
  V3["v3 Baseline (2580 Blitz)"] --> V4["Track 1: Deploy v4 Book & Syzygy Live on VPS"]
  V4 --> Spec["Freeze NNUEV3 Spec + ARM64 NPS & 1-Superbatch Parity Smoke"]
  Spec --> GPU["Colab T4 Track: bullet CUDA Train v8 (1B-2B S2)"]
  Spec --> CPU["Local Mac Track: v7 fastchess -> v5 Search (STC) -> v6 Lazy SMP (STC)"]
  GPU --> Export["Export best_v3.nnue & Double-Verify T4 Teardown"]
  CPU --> Integrate["Load best_v3.nnue & Verify 0-cp Parity"]
  Export --> Integrate
  Integrate --> Gate{"ARM64 NPS-Calibrated LTC SPRT (best_v3 vs Incumbent) + Cumulative vs v3"}
  Gate -->|Pass| LiveV8["Live Cutover: v8 Binary + best_v3.nnue + GitHub Release"]
  Gate -->|Net Regresses on 1-Core| Fallback["Live Cutover: v5+v6 Binary + Highest-Scoring Verified Net"]
  LiveV8 --> SPSA["Overnight Local Mac: Launch 10k+ Game v7 SPSA Run"]
  Fallback --> SPSA
```

- F1. **Immediate `v4` Live Upgrade**
  - **Trigger:** Pipeline execution starts.
  - **Actors:** A2, A3.
  - **Steps:** Provision Polyglot GM book and 3-4-5-piece Syzygy tables on A2; update deployment templates and VPS bot config with `online_egtb`; wait for any active Lichess game to finish; restart `neurazor-bot.service` and confirm book/tablebase loads cleanly.
  - **Outcome:** `BOT Neurazor` plays with opening book and endgame tablebases within ~20 minutes with zero forfeited games.
  - **Covered by:** R1, R2.
- F2. **Overlapped Colab T4 `v8` Training & Local `v5`–`v7` Engineering**
  - **Trigger:** `v4` is verified live.
  - **Actors:** A2, A3, A4.
  - **Steps:** Freeze the `NNUEV3` binary contract, build the C++ pairwise CReLU + Finny kernel, benchmark dummy weights on idle A2 between games (`>= 699k nps`), and pass a 1-superbatch `jw1912/bullet` `0`-cp parity smoke test; then launch full Colab T4 training on A4 in a foreground session with checkpointing while concurrently setting up `fastchess` with the 2,000+ opening suite on A3, implementing `v5` search improvements and passing STC (`10+0.1`) SPRT against `v3`, and implementing `v6` Lazy SMP and passing TSan, 4-thread scaling, and STC single-thread non-regression SPRT against `v5`.
  - **Outcome:** Both the trained `NNUEV3` weights and the SPRT-verified `v5 + v6 + NNUEV3` C++ binary finish within the same ~3–4 hour window with zero wasted T4 spend.
  - **Covered by:** R3, R4, R5, R6, R7, R10, R11, R12.
- F3. **Integration, Final Live Cutover & Teardown**
  - **Trigger:** Colab T4 training finishes and `best_v3.nnue` downloads locally.
  - **Actors:** A2, A3, A4.
  - **Steps:** Destroy A4 immediately and verify twice (`0` active sessions, `0.00/hr`); verify `0`-cp parity of `best_v3.nnue` in C++; measure single-core `bench` NPS ratios across `best_v3.nnue`, `best_v2.nnue`, and `best.nnue` on idle A2 between games; run NPS-calibrated LTC (`60+0.6`) head-to-head SPRT against the strongest incumbent plus cumulative LTC SPRT against `v3` on A3; open CI-green PR, merge to `main`, publish GitHub Release, and cut over `BOT Neurazor` between games (or fall back to the highest-scoring verified network per R14).
  - **Outcome:** Upgraded engine runs live 24/7 on A2 with zero lingering GPU spend and a reproducible GitHub release.
  - **Covered by:** R7, R10, R12, R13, R14, R15.
- F4. **Overnight Background SPSA Launch (`v7`)**
  - **Trigger:** Final `v8` live cutover succeeds.
  - **Actors:** A1, A3.
  - **Steps:** Launch and monitor the upgraded `eval/tune_spsa.py` harness backed by multi-core `fastchess` on A3 targeting 10,000+ ultra-fast games overnight on the dedicated tuning opening split, recording candidate constants for the follow-on `v7b` independent validation gate per R9.
  - **Outcome:** Background parameter tuning runs unattended on A3 without disturbing live VPS CPU headroom or adding a third live cutover today.
  - **Covered by:** R8, R9.

### Acceptance Examples

- AE1. **Safe live cutover during an active Lichess game**
  - **Covers R2, R13.**
  - **Given:** `BOT Neurazor` is mid-game in a rated Lichess Blitz match when `v4` or `v8` is ready to deploy.
  - **When:** The deployment step prepares to restart `neurazor-bot.service`.
  - **Then:** The restart waits until the active game ends cleanly and zero games are aborted or lost on time.
- AE2. **`v5` staged move picking preserves legality and boosts speed**
  - **Covers R3, R7.**
  - **Given:** The engine searches standard tactical and quiet benchmark positions with `best_v2.nnue`.
  - **When:** `v5` replaces single-pass move scoring with staged `MovePicker` and multi-correction history.
  - **Then:** All perft, unit, and ASan/UBSan tests pass, fixed-depth NPS increases on both Apple Silicon and Oracle ARM64, and `v5` passes `fastchess` SPRT against `v3`.
- AE3. **`v6` Lazy SMP scales cleanly without races while respecting 1-OCPU VPS**
  - **Covers R5, R6, R7.**
  - **Given:** `uci` advertises `option name Threads type spin` and `setoption name Threads value 4` is issued.
  - **When:** ThreadSanitizer runs multi-threaded `search`/`go infinite`/`stop` stress tests, a `Threads=4` vs `Threads=1` match runs on A3, and `v6` faces `v5` at `Threads=1` in `fastchess` SPRT.
  - **Then:** TSan reports zero data races, `Threads=4` beats `Threads=1` on A3, `v6` passes single-thread non-regression SPRT against `v5`, and the live VPS config remains `Threads=1` until the operator resizes OCI.
- AE4. **`NNUEV3` maintains `0`-cp parity and backwards weight loading**
  - **Covers R10, R12.**
  - **Given:** `best.nnue` (`NNUEV1`), `best_v2.nnue` (`NNUEV2`), and `best_v3.nnue` (`NNUEV3`) are available on disk.
  - **When:** The parity test suite loads each weight file and evaluates reference positions across AVX2, ARM NEON, and scalar/trainer reference implementations.
  - **Then:** All three formats load cleanly and `best_v3.nnue` matches reference evaluation with `0`-cp max error.
- AE5. **Graceful fallback if `NNUEV3` regresses on 1-core ARM64 Blitz**
  - **Covers R13, R14.**
  - **Given:** `v5 + v6` passes single-thread SPRT, but `v8` with `best_v3.nnue` fails to beat the stronger of `best_v2.nnue` and `best.nnue` at single-core Blitz time controls on the ARM64 target.
  - **When:** The final deployment gate evaluates release readiness.
  - **Then:** Production deploys the verified `v5 + v6` binary configured with the highest-scoring verified network among `best_v2.nnue` and `best.nnue`, while keeping `NNUEV3` code and `best_v3.nnue` artifacted for further optimization.
- AE6. **Colab T4 teardown verified twice**
  - **Covers R12.**
  - **Given:** `v8` training finishes or terminates early and checkpoints plus `best_v3.nnue` are downloaded locally.
  - **When:** The teardown step runs session termination and double-checks Colab status.
  - **Then:** Both `colab sessions` and `colab usage` report `Active assignments: 0` and `Usage rate: 0.00/hr`.

### Success Criteria

- **Statistical strength gain:** Incremental STC (`10+0.1`) stage gates (`v5` vs `v3`, `v6` vs `v5` single-thread non-regression) and LTC (`60+0.6`) release gates (ARM64 NPS-calibrated `best_v3.nnue` vs strongest incumbent plus cumulative `v5 + v6 + v8` vs `v3` at 1 thread) clear `fastchess` SPRT with `alpha=0.05` and `beta=0.05`, targeting `+150` to `+250` cumulative offline Elo over `v3`.
- **Speed preservation:** Combined `v5` staged `MovePicker` plus `v8` Finny tables and pairwise CReLU achieves ARM64 NPS at or above `v3`'s `699k nps` baseline on the Oracle VPS.
- **Reliability and parity:** `0` crashes, `0` illegal moves, `0` time forfeits across all offline SPRT matches and initial live Lichess games, `0` TSan/ASan/UBSan findings, and `0`-cp `NNUEV3` evaluation parity.
- **Cost and release discipline:** GitHub Actions CI passes green on `main`, Release assets are published cleanly, and Colab billing returns strictly to `0.00/hr`.

### Scope Boundaries

- **Deferred for later:**
  - Resizing the Oracle Cloud Ampere VM from `1` to `4` ARM OCPUs in OCI Console and flipping live bot config to `Threads=4` and `Hash=1024`.
  - Native C++ inside-search Syzygy tablebase probing (Fathom library integration) and 6-piece local Syzygy tables (~150 GB, exceeds VPS disk).
  - `v9`–`v10` self-play reinforcement learning data generation loops.
- **Outside active scope:**
  - Importing or fine-tuning external pretrained chess engine weights (e.g., Stockfish `.nnue` files).
  - Switching Colab GPU policy away from T4 to L4/A100 or running multi-GPU distributed training.
  - Altering live Lichess bot matchmaking rating bands (`1800–2300 ± 300`) or time controls (`3+2`, `3+3`, `5+2`, `5+3`).

<!-- ce-section: work-relationships -->
### How This Work Fits Together

This plan covers the **V4 → V8 staged engine, tooling, and network upgrade** on top of the completed `v1` baseline (`docs/plans/2026-12-07-2257-feat-nnue-chess-engine-plan.md`) and `v2`/`v3` release (`docs/plans/2026-12-08-2100-feat-v2-search-v3-nnue-plan.md`). The surrounding roadmap below reflects current understanding, not a committed backlog:

- **Oracle VPS 4-OCPU Activation** — *Depends on* `v6` Lazy SMP shipping in this plan and a manual Oracle Cloud Console resize; flips `Threads=4` and `Hash=1024` for an additional ~`+100–140` live Elo with no code changes.
- **Post-SPSA Tuned Release (`v7b`)** — *Depends on* the overnight 10,000+ game SPSA run started by this plan; merges and deploys tuned constants once validated by an independent `fastchess` SPRT gate.
- **Native In-Search Syzygy Probing (Fathom)** — *Can proceed independently of* `v8`; upgrades `v4`'s runner-level tablebase lookups to inside-tree WDL pruning if endgame conversions show missed wins.
- **Self-Play Reinforcement Loop (`v9`–`v10`)** — *Depends on* `v8` engine speed and `v7` match automation; generates engine-specific training positions to push beyond `S2` dataset ceilings.

### Dependencies and Assumptions

- **External datasets and tools:** `linrock/bullet-training-data` `S2` shards remain downloadable from Hugging Face on Colab, `jw1912/bullet` compiles cleanly on Colab T4 CUDA, `fastchess` and a balanced 2,000+ position EPD/PGN test opening suite install cleanly on Apple Silicon macOS, and public Polyglot GM book and 3-4-5-piece Syzygy mirrors remain reachable from the Oracle VPS.
- **Platform limits:** Colab T4 sessions experience a ~4-hour client WebSocket timeout mitigated by foreground execution and checkpoint resume. Lichess enforces bot-vs-bot daily game limits and requires clean restarts between games. The Oracle VPS has `80 GB` free disk, which easily holds ~1.0 GB of 3-4-5-piece Syzygy tables plus opening books.
- **Local compute availability:** Local Apple Silicon workstation remains awake and plugged in to run the overnight 10,000+ game SPSA tuning loop without competing with live VPS CPU.

### Outstanding Questions

**Resolve Before Planning**

- None.

**Deferred to Planning**

- Exact `NNUEV3` hidden-layer width (`1024` vs `1536` pairwise CReLU) and king-bucket symmetry layout that maximize quality-per-NPS on single-core ARM64 Neoverse-N1.
- Exact `jw1912/bullet` superbatch count, learning-rate schedule, WDL blend ratio, and shard streaming setup to fit cleanly inside a 2.5–3.5 hour Colab T4 run and `236 GB` Colab disk.
- Exact public Polyglot `.bin` book source and 3-4-5-piece Syzygy download mirror for `v4` on the Oracle VPS.
- Exact parameter set and perturbation ranges for the expanded `eval/tune_spsa.py` overnight SPSA run.

### Sources and Research

- Prior plans: `docs/plans/2026-12-07-2257-feat-nnue-chess-engine-plan.md` covers `v1` and `docs/plans/2026-12-08-2100-feat-v2-search-v3-nnue-plan.md` covers `v2` and `v3`.
- Verified single-threaded search and UCI options: `engine/src/uci.hpp`, `engine/src/uci.cpp`, `engine/src/search.hpp`, and `engine/src/search.cpp` expose 8 UCI options with no `Threads`, run a single `search_thread_`, score moves upfront via `generate_pseudo_legal` and `score_move`, and track pawn-only `corrhist_`.
- Verified NNUE architecture and lazy stack: `engine/src/nnue.hpp` and `engine/src/nnue.cpp` implement `NNUEV1` and `NNUEV2` with 8 king buckets, 1024 hidden units, 8 output buckets, SCReLU activation, and ancestor incremental updates without Finny tables or pairwise activation.
- Verified existing evaluation and deployment scaffolding: `eval/gauntlet.py` builds fixed-round commands without `-sprt`, `eval/tune_spsa.py` runs 6-parameter SPSA over `eval/match_runner.py`, and `deploy/config.yml.example` plus `deploy/run_bot.sh` already wire Polyglot book hooks without Syzygy or `online_egtb`.
- Live production baseline on `2026-12-09`: `BOT Neurazor` sits at `2580` Blitz across `47` rated games, with `42` `v3` games at `15W – 20D – 7L` and `0` forfeits. The Oracle VPS at `80.225.234.38` provides `1` ARM64 OCPU, `9.8 GiB` free RAM, and `80 GB` free disk, and Colab is idle with `0` active assignments and `910.60` compute units.

---

## Planning Contract

### Key Technical Decisions

- KTD1. **`v4` Runner-Level Polyglot + Syzygy + Online EGTB (`R1`, `R2`):** Configure `lichess-bot` on Oracle VPS with a public GM Polyglot `.bin` book, downloaded 3-4-5-piece Syzygy WDL+DTZ tables (~1.0 GB under `/home/ubuntu/neurazor/syzygy`), and `online_egtb` (`source: "lichess"`, `max_pieces: 7`) while extending `deploy/config.yml.example` and `deploy/run_bot.sh` with `SYZYGY_PATH` and `ONLINE_EGTB_ENABLED` toggles. Runner-level integration delivers immediate live Elo in ~20 minutes without touching C++ search.
- KTD2. **`NNUEV3` Architecture & Binary Format (`R10`, `R11`, `R12`):** Freeze `NNUEV3` at `(768 × 16 horizontal-mirrored King Buckets → 1024) × 2 → Pairwise CReLU (512 pairs/side) → 8 Output Buckets` with `QA=255`, `QB=64`, `SCALE=400`, a 44-byte `NNUEHeaderV3` (`magic="NNUEV3\0\0"`, `version=3`, IEEE CRC32), and per-thread Finny Tables (`[2][16][2]` cached accumulators + occupancy bitboards). Keeping `hidden_size=1024` keeps feature-transformer weights at `24 MiB` (vs `36 MiB` for `1536`) and halves output dot-product ops relative to `NNUEV2`, using exact `int16` (`clamp(a,0,255) * w`) × `int16` (`clamp(b,0,255)`) → `int32` SIMD (`vmlal_s16` / `_mm256_madd_epi16`) with automatic `int32` fallback if any `|w| > 127`.
- KTD3. **`jw1912/bullet` CUDA Trainer + Export Converter (`R11`, `R12`):** Train `NNUEV3` on Colab T4 using `jw1912/bullet` (`ChessBucketsMirrored` 16 buckets + `PairwiseMul` + 8 output buckets, `S2/iter-1..6` ~1.5B–2.0B positions, cosine LR schedule, WDL blend `0.25 → 0.50`) and convert `quantised.bin` to `NNUEV3` via `train/export_bullet_v3.py` with IEEE CRC32 and bit-exact `0`-cp Python-to-C++ verification. Pre-launch validation runs a dummy-weight ARM NEON `bench` on idle Oracle VPS (`>= 699k nps`) plus a 1-superbatch `bullet`→C++ `0`-cp smoke export before launching the full 2.5–3.5h T4 run.
- KTD4. **Staged `MovePicker` & Tactical Generation (`R3`):** Add `engine/src/movepicker.hpp` implementing lazy staged yielding (`TT_MOVE → GEN_CAPTURES → GOOD_CAPTURES → KILLER_1 → KILLER_2 → COUNTERMOVE → GEN_QUIETS → QUIETS → BAD_CAPTURES`) for main search and a compact tactical-only picker for `qsearch`, backed by `generate_captures()` and `generate_quiets()` helpers in `engine/src/movegen.{hpp,cpp}` so quiet moves are never generated or scored on early TT/capture cutoffs.
- KTD5. **Multi-Table Correction History & Node-Based Time Management (`R4`):** Maintain incremental `non_pawn_hash_[2]` and `minor_hash_` Zobrist keys in `Position`/`UndoState`, blend 4 bounded correction tables (`pawn`, `white_non_pawn`, `black_non_pawn`, `minor`, plus previous-move `continuation`) into `apply_corrhist`/`update_corrhist`, and track per-root-move node fractions, best-move stability, and iteration eval drops in `Searcher` to dynamically scale `soft_limit_ms_` while respecting `hard_limit_ms_`.
- KTD6. **Lockless XOR-Keyed Atomic TT & Lazy SMP Worker Pool (`R5`, `R6`):** Upgrade `TranspositionTable` (`engine/src/tt.hpp`) to lockless XOR-verified `std::atomic<uint64_t>` entries (`key_xor_data_` + `data_`, `memory_order_relaxed`) for zero data races under ThreadSanitizer, refactor per-thread search state (`NNUEStack`, Finny tables, killers, histories, corrhist, `nodes_`) into `SearchWorker`, and expose `option name Threads type spin default 1 min 1 max 64` in `engine/src/uci.cpp` with staggered helper-thread search depths (`tid % 2`).
- KTD7. **Local `fastchess` SPRT Runner & Disjoint 2,000+ Opening Suite (`R7`, `R8`, `R9`):** Compile `Disservin/fastchess` locally into `.local/bin` or `eval/bin/fastchess` (gitignored), download a balanced 2,000+ position 6-to-8-ply EPD suite split cleanly into disjoint `eval/books/tuning.epd` and `eval/books/validation.epd` (gitignored), and add `eval/sprt.py` supporting STC (`10+0.1`), LTC (`60+0.6`), non-regression bounds (`elo0=-10, elo1=0`), and asymmetric `--nps-ratio` time handicaps for ARM64 proxy SPRT.
- KTD8. **Upgraded Multi-Core `fastchess` SPSA Tuner (`R8`, `R9`):** Extend `eval/tune_spsa.py` with a `--backend fastchess` runner (`--concurrency 6`, `--tc 4+0.04`), resumable JSON checkpoint state, and an expanded search-only parameter vector (pruning/reduction/history UCI options, explicitly excluding `R4` dynamic time-management constants from ultra-fast SPSA so live Blitz clock safety stays intact).
- KTD9. **Build System, CI & Release Hygiene (`R6`, `R15`):** Add `test-tsan` (`-fsanitize=thread`) and `bench` (`uci` `bench` command for deterministic single-core NPS calibration) targets in `engine/Makefile` and `engine/src/uci.cpp`, add `eval/bin/` and `eval/books/` to `.gitignore`, preserve CI-green Ubuntu GCC + ASan/UBSan + Python tests, and publish `best_v3.nnue` (or winning net) plus checkpoints via tagged GitHub Release.

### High-Level Technical Design

```mermaid
flowchart LR
  subgraph VPS["Oracle ARM64 VPS (1 OCPU)"]
    Bot["lichess-bot + v4 Book/Syzygy/OnlineEGTB"]
    EngARM["nnue-chess (ARM NEON, Threads=1)"]
    Bot <--> EngARM
  end
  subgraph Colab["Google Colab T4"]
    S2["S2 Shards (1B-2B)"] --> Bullet["jw1912/bullet CUDA"]
    Bullet --> Exp["export_bullet_v3.py"]
  end
  subgraph Mac["Local Apple Silicon Mac (8 Cores)"]
    Code["C++20 Engine (v5 MovePicker + v6 LazySMP + v8 NNUEV3/Finny)"]
    FC["fastchess SPRT (STC/LTC + ARM64 NPS Proxy)"]
    SPSA["tune_spsa.py (10k+ Games Overnight)"]
    Code --> FC
    Code --> SPSA
  end
  Exp -->|"best_v3.nnue + 0-cp Parity"| Code
  EngARM -->|"Idle bench NPS Ratio"| FC
  FC -->|"Verified Release + PR"| Bot
```

### Sequencing & Concurrency Plan

1. **U1 (`v4` Live Book & Syzygy):** Ship immediately on Oracle VPS (`~20 min`) + update `deploy/` templates.
2. **U2 (`NNUEV3` C++ Pairwise CReLU + Finny Tables + Export Converter + Pre-Launch Gate):** Implement `NNUEV3` + `bench` UCI command + `train/export_bullet_v3.py`, verify dummy-weight ARM NEON `bench >= 699k nps` on idle VPS, and pass 1-superbatch `bullet`→C++ `0`-cp smoke parity on Colab T4.
3. **U3 (Colab T4 `v8` Training Launch — runs asynchronously 2.5–3.5h):** Launch foreground `colab exec --timeout 0` `jw1912/bullet` run on 1B–2B `S2` positions with periodic checkpointing.
4. **U4 (`v7` Local `fastchess` + 2,000+ Disjoint Openings + `eval/sprt.py`)** → **U5 (`v5` Staged `MovePicker` + Multi-CorrHist + Dynamic Time Mgmt + STC SPRT)** → **U6 (`v6` Lockless TT + Lazy SMP + TSan + 4-Thread Scaling + STC Non-Regression SPRT)** → **U7 (`eval/tune_spsa.py` Multi-Core `fastchess` Upgrade):** Execute locally on Mac while U3 trains on Colab T4!
5. **U8 (`v8` Integration, T4 Double-Verified Teardown, ARM64 NPS-Calibrated LTC SPRT & Live Cutover):** Download `best_v3.nnue`, destroy T4 (verify twice), confirm `0`-cp parity, measure idle VPS `bench` NPS ratios, run NPS-calibrated LTC SPRT against strongest incumbent + cumulative LTC SPRT against `v3`, cut over `BOT Neurazor` cleanly between games (applying R14 fallback if needed).
6. **U9 (PR, CI, GitHub Release & Overnight 10k+ SPSA Launch):** Simplify/review/merge/release and kick off overnight local `eval/tune_spsa.py` background run.

---

## Implementation Units

### U1. Deploy `v4` Opening Book & Syzygy/Online EGTB
- **Goal:** Upgrade live `BOT Neurazor` on Oracle VPS with Polyglot GM opening book, local 3-4-5-piece Syzygy tablebases, and Lichess 7-piece online EGTB, and mirror the configuration hooks in `deploy/`.
- **Requirements:** R1, R2, KTD1.
- **Files:** `deploy/config.yml.example`, `deploy/run_bot.sh`, Oracle VPS `/home/ubuntu/neurazor/{books,syzygy,config.template.yml,start_bot.sh}`.
- **Approach:** Add `lichess_bot_tbs.syzygy` and `online_egtb` template blocks to `deploy/config.yml.example` and `SYZYGY_PATH`/`ONLINE_EGTB_ENABLED` wiring + validation to `deploy/run_bot.sh`. On Oracle VPS, download a verified GM Polyglot `.bin` book and 3-4-5-piece Syzygy WDL+DTZ files (~1.0 GB), inspect `lichess-bot/config.yml.default` for exact schema keys, update `config.template.yml`, wait until `BOT Neurazor` has no active game, restart `neurazor-bot.service`, and verify startup logs show book + Syzygy + online EGTB loaded cleanly.
- **Test Scenarios:**
  - `deploy/run_bot.sh --check` succeeds with and without `POLYGLOT_BOOK` / `SYZYGY_PATH` set and leaves no unreplaced placeholders or leaked tokens.
  - `journalctl -u neurazor-bot` confirms `lichess-bot` starts with zero YAML/schema errors and zero interrupted games.
- **Verification:** `LICHESS_BOT_TOKEN=dummy_test bash deploy/run_bot.sh --check` locally and live service health check via SSH on Oracle VPS.

### U2. Implement `NNUEV3` C++ Pairwise CReLU + Finny Tables, `bench` Command & Pre-Launch Smoke Gate
- **Goal:** Implement `NNUEV3` loading, pairwise CReLU AVX2/ARM NEON SIMD evaluation, Finny accumulator cache tables, UCI `bench` command, and `train/export_bullet_v3.py`, then pass the ARM64 NPS and 1-superbatch `bullet` `0`-cp parity smoke gate before launching full T4 training.
- **Requirements:** R10, R11, R12, KTD2, KTD3, KTD9.
- **Files:** `engine/src/nnue.hpp`, `engine/src/nnue.cpp`, `engine/src/uci.cpp`, `engine/tests/test_uci_and_nnue.cpp`, `train/export_bullet_v3.py`, `train/bullet/v3_trainer.rs`, `train/tests/test_export_v3.py`.
- **Approach:** Add `NNUEHeaderV3` (`magic="NNUEV3\0\0"`, `version=3`, 16 horizontal-mirrored king buckets, `hidden_size=1024`, 8 output buckets, `QA=255`, `QB=64`, `SCALE=400`), Finny cache `[2][16][2]` inside `NNUEStack` (incrementally updating cached accumulators by XORing occupancy bitboards when king bucket/mirror changes), and overflow-proof `int16` pairwise CReLU SIMD kernels for AVX2 and ARM NEON while preserving `NNUEV1`/`NNUEV2` paths untouched. Add a deterministic 12-position `bench [depth]` UCI command reporting nodes and NPS. Build `train/export_bullet_v3.py` (converts `bullet`'s `quantised.bin` to `NNUEV3` with CRC32) and `train/bullet/v3_trainer.rs`. Run a dummy-weight ARM64 `bench` on idle VPS between games to confirm `>= 699k nps`, and run a 1-superbatch `bullet` smoke train on Colab T4 exported through `export_bullet_v3.py` to confirm `0`-cp parity before committing U3.
- **Test Scenarios:**
  - `NNUEV1` (`weights/best.nnue`), `NNUEV2` (`weights/best_v2.nnue`), and synthetic `NNUEV3` all load and pass exact scalar-vs-SIMD and Finny-vs-from-scratch accumulator parity (`0`-cp diff across 200+ random moves including castling, captures, promotions, king bucket transitions, and horizontal mirror flips).
  - Corrupt CRC32 or truncated `NNUEV3` buffer is rejected cleanly without crashing.
  - 1-superbatch `bullet` export matches C++ `eval` with `0`-cp max error across 50 test FENs.
  - Idle Oracle VPS dummy-weight `NNUEV3` `bench` confirms `>= 699k nps` (or informs width adjustment before full training).
- **Verification:** `make -C engine test`, `python3 -m unittest discover -s train/tests -v`, idle VPS ARM64 `bench`, and 1-superbatch Colab `0`-cp parity check.

### U3. Launch Overlapped Colab T4 `jw1912/bullet` Training Run (`v8`)
- **Goal:** Stream 1B–2B `linrock/bullet-training-data` `S2` positions onto Colab T4 and train `NNUEV3` from scratch via `jw1912/bullet` CUDA in the background while local U4–U7 execute.
- **Requirements:** R11, R12, KTD3.
- **Files:** `train/bullet/run_colab_v3.sh`, `train/bullet/v3_trainer.rs`.
- **Approach:** Run a foreground `colab exec --timeout 0` job on standard `--gpu T4` (`1.32 units/hr`) that downloads and decompresses `S2` `.zst` shards cleanly within the 236 GB disk budget, installs Rust toolchain + compiles `jw1912/bullet` with CUDA support, trains `NNUEV3` for ~1.5B–2.0B positions with cosine LR decay and WDL annealing (`0.25 → 0.50`), and saves checkpoints every 10 superbatches (supporting resume if WebSocket drops). Monitor asynchronously while executing U4–U7 locally.
- **Test Scenarios:**
  - Training starts cleanly on T4 with `> 1.0M pos/s` throughput, decreasing loss, and verified checkpoint files written to disk.
- **Verification:** Colab process log inspection (`pos/s`, loss curve, checkpoint artifacts).

### U4. Build Local `fastchess`, Provision 2,000+ Disjoint Openings & Add `eval/sprt.py` (`v7` Harness)
- **Goal:** Establish statistically rigorous `fastchess` SPRT gating with a 2,000+ position opening book partitioned into strictly disjoint tuning and validation sets.
- **Requirements:** R7, R8, R9, KTD7, KTD9.
- **Files:** `.gitignore`, `eval/setup_fastchess.sh`, `eval/sprt.py`, `eval/tests/test_sprt.py`.
- **Approach:** Compile `Disservin/fastchess` locally into `eval/bin/fastchess` (gitignored), download a verified balanced 2,000+ position 6–8-ply opening suite (e.g., `UHO_Lichess_4852_v1.epd` or `8moves_v3.pgn`), shuffle deterministically and split into disjoint `eval/books/tuning.epd` (~1,500 lines) and `eval/books/validation.epd` (~1,000+ lines) plus `eval/books/sprt.epd` (gitignored). Write `eval/sprt.py` supporting `--tc` (`10+0.1` STC / `60+0.6` LTC), `--elo0`/`--elo1`, `--nps-ratio` (asymmetric TC scaling for ARM64 proxy gating), `--concurrency`, and JSON summary parsing (LLR, Elo, WDL, crashes, forfeits, H0/H1 verdict).
- **Test Scenarios:**
  - Unit tests verify `fastchess` CLI argument generation (including asymmetric `--nps-ratio` TC calculation), output parsing for H0/H1 verdicts, and disjointness check between tuning and validation opening files.
  - Smoke 10-game `eval/sprt.py` run executes cleanly on Apple Silicon with `0` crashes/forfeits.
- **Verification:** `python3 -m unittest discover -s eval/tests -v` and `eval/bin/fastchess --version`.

### U5. Implement `v5` Search Overhaul (Staged `MovePicker`, Multi-CorrHist, Dynamic Time Mgmt)
- **Goal:** Deliver major single-core NPS and Elo gains through lazy staged move generation, multi-table correction history, and node-based time management, gated by STC SPRT against `v3`.
- **Requirements:** R3, R4, R7, KTD4, KTD5.
- **Files:** `engine/src/movegen.hpp`, `engine/src/movegen.cpp`, `engine/src/movepicker.hpp`, `engine/src/position.hpp`, `engine/src/position.cpp`, `engine/src/search.hpp`, `engine/src/search.cpp`, `engine/tests/test_perft.cpp`, `engine/tests/test_uci_and_nnue.cpp`.
- **Approach:** Add `generate_captures()` and `generate_quiets()` to `movegen.{hpp,cpp}` (verified equal in union to `generate_pseudo_legal()` across perft positions). Implement `MovePicker` (`engine/src/movepicker.hpp`) for main search and `qsearch`. Add incremental `non_pawn_hash_[2]` and `minor_hash_` Zobrist keys in `Position` + `UndoState` (verified against from-scratch recomputation in tests) and wire 4 correction tables (`pawn`, `non_pawn[2]`, `minor`, `continuation`) into `apply_corrhist`/`update_corrhist`. Add `root_node_counts_[64][64]`, best-move stability, and eval-drop scaling for `soft_limit_ms_` in `Searcher` while keeping `hard_limit_ms_` safe against forfeits.
- **Test Scenarios:**
  - `generate_captures() ∪ generate_quiets()` matches `generate_pseudo_legal()` identically across all perft suites; all perft depths pass.
  - Incremental `non_pawn_hash_` and `minor_hash_` match from-scratch computation across make/unmake including promotions, castling, and en passant.
  - `bench` NPS increases measurably over `v3` baseline on Apple Silicon (`> 1.39M nps`) and Oracle ARM64 (`> 699k nps`).
  - `eval/sprt.py` STC (`10+0.1`, `elo0=0, elo1=10`) passes H1 for `v5` vs `v3` binary on `best_v2.nnue` with `0` crashes/forfeits.
- **Verification:** `make -C engine test` + `eval/sprt.py` STC SPRT (`v5` vs `v3`).

### U6. Implement `v6` Multi-Threaded Lazy SMP & Lockless Atomic TT
- **Goal:** Add race-free multi-threaded Lazy SMP search exposed via `option name Threads`, verified under ThreadSanitizer, multi-core scaling, and single-thread non-regression SPRT against `v5`.
- **Requirements:** R5, R6, R7, KTD6, KTD9.
- **Files:** `engine/src/tt.hpp`, `engine/src/search.hpp`, `engine/src/search.cpp`, `engine/src/uci.hpp`, `engine/src/uci.cpp`, `engine/Makefile`, `engine/tests/test_uci_and_nnue.cpp`.
- **Approach:** Convert `TranspositionTable` (`engine/src/tt.hpp`) to lockless XOR-verified `std::atomic<uint64_t>` pairs (`memory_order_relaxed`). Extract per-thread search state (`NNUEStack`, `ss_`, `killers_`, `countermove_`, histories, `corrhist`, `nodes_`) into `SearchWorker`, keeping `tt_` and `stop_flag_` shared in `Searcher`. Expose `option name Threads type spin default 1 min 1 max 64` in `uci.cpp`. Spawn `threads_ - 1` helper workers with staggered depth/aspiration offsets (`depth + (tid % 2)`), join all workers cleanly before emitting `bestmove`, and add a `test-tsan` target in `engine/Makefile`.
- **Test Scenarios:**
  - `make -C engine test-tsan` runs multi-threaded `Threads=4` `search` / `go infinite` / `stop` / `ucinewgame` stress loops with `0` ThreadSanitizer data races.
  - `Threads=4` vs `Threads=1` match on Apple Silicon shows positive Elo gain (`0` crashes/forfeits).
  - `eval/sprt.py` STC (`10+0.1`, `elo0=-10, elo1=0`) passes non-regression for `v6` (`Threads=1`) vs `v5`.
- **Verification:** `make -C engine test`, `make -C engine test-tsan`, `Threads=4` vs `Threads=1` match, and `v6` vs `v5` STC non-regression SPRT.

### U7. Upgrade `eval/tune_spsa.py` for Multi-Core `fastchess` Overnight Tuning
- **Goal:** Upgrade the existing SPSA tuner to drive high-concurrency `fastchess` matches across expanded search-only UCI parameters with resumable state for the overnight 10,000+ game run.
- **Requirements:** R8, R9, KTD8.
- **Files:** `engine/src/search.hpp`, `engine/src/uci.cpp`, `eval/tune_spsa.py`, `eval/tests/test_eval_tools.py`.
- **Approach:** Expose additional safe search pruning/reduction/history UCI spin options (e.g., `FutilityMargin`, `LMPBase`, `ProbCutMargin`, `RazoringMargin`, `CorrHistWeight` — explicitly excluding dynamic time-management constants). Add `--backend fastchess`, `--concurrency`, `--tc`, `--resume`, and JSON checkpoint logging to `eval/tune_spsa.py`, defaulting to `eval/books/tuning.epd` so `eval/books/validation.epd` stays strictly untouched for follow-on `v7b` SPRT validation.
- **Test Scenarios:**
  - `unittest` cases verify SPSA perturbation/update with expanded specs, resumable JSON state round-trip, and `fastchess` backend score parsing.
  - 2-iteration smoke run of `eval/tune_spsa.py --backend fastchess` finishes cleanly and writes valid checkpoint JSON.
- **Verification:** `python3 -m unittest discover -s eval/tests -v` and 2-iteration smoke run.

### U8. Finalize `v8` Weights, Double-Verify T4 Teardown, Run ARM64-Calibrated LTC SPRT & Cut Over Live
- **Goal:** Retrieve `best_v3.nnue`, terminate Colab T4 cleanly (double-verified), verify `0`-cp parity and ARM64 NPS-calibrated LTC SPRT, and perform the single final live cutover on `BOT Neurazor` (with R14 fallback if `best_v3.nnue` regresses).
- **Requirements:** R10, R12, R13, R14, KTD2, KTD3, KTD7.
- **Files:** `weights/best_v3.nnue` (or release asset), `weights/benchmarks_v4_v8.json`, Oracle VPS `/home/ubuntu/neurazor/nnue-chess-engine` & `config.template.yml`.
- **Approach:** Download trained `quantised.bin` + checkpoints from Colab, export `weights/best_v3.nnue` via `train/export_bullet_v3.py`, zip checkpoints locally (`weights/nnue_v3_checkpoints.zip`, gitignored), and **immediately destroy Colab T4**, verifying twice with `colab sessions` and `colab usage` (`0` active assignments, `0.00/hr`). Confirm `0`-cp parity in C++. Build the `v8` binary on Oracle ARM64 VPS and measure idle single-core `bench` NPS for `best_v3.nnue`, `best_v2.nnue`, and `best.nnue` between live games. Run ARM64 NPS-calibrated LTC (`60+0.6`) `fastchess` SPRT on Mac comparing `best_v3.nnue` against the stronger incumbent plus cumulative LTC SPRT against `v3`, saving results to `weights/benchmarks_v4_v8.json`. Cut over `BOT Neurazor` between games to `v8` + winning verified network (keeping `Threads: 1`), and verify clean startup and initial live game health (`0` forfeits).
- **Test Scenarios:**
  - `colab sessions` and `colab usage` both confirm `Active assignments: 0` and `Usage rate: 0.00/hr`.
  - `best_v3.nnue` achieves `0`-cp parity between reference evaluator and C++ AVX2/ARM NEON.
  - Cumulative LTC SPRT clears `H1` against `v3`; winning network between `best_v3.nnue`, `best_v2.nnue`, and `best.nnue` is selected strictly by ARM64 NPS-calibrated LTC SPRT.
  - Live `neurazor-bot.service` restarts between games with `0` aborted/forfeited games and logs the upgraded engine/weights cleanly.
- **Verification:** `colab sessions`, `colab usage`, `eval/sprt.py` LTC JSON reports, and Oracle VPS `systemctl status` + `journalctl` inspection.

### U9. Ship PR, CI Green, GitHub Release & Launch Overnight 10k+ SPSA Run
- **Goal:** Run final simplification/review, open a clean PR on `feat/v4-to-v8-pipeline`, watch GitHub Actions CI to green, publish GitHub Release artifacts, and kick off the overnight local 10,000+ game SPSA tuning job.
- **Requirements:** R8, R9, R15, KTD8, KTD9.
- **Files:** `README.md`, `.gitignore`, GitHub PR & Release `v3.0.0`.
- **Approach:** Update `README.md` with verified `v4`–`v8` architecture, benchmark tables, and `v7` SPRT/SPSA usage; ensure no secrets, `eval/bin/`, `eval/books/`, or oversized zip archives are staged; run full test suite (`make -C engine test && make -C engine test-tsan && pytest`); push branch, open PR, watch CI to green; upload checkpoint/weight assets to Release; launch detached overnight `eval/tune_spsa.py --backend fastchess` run on local Mac targeting 10,000+ games on `eval/books/tuning.epd` with log + checkpoint path reported to user.
- **Test Scenarios:**
  - `git status` and `git diff` contain zero secrets, no temporary/abandoned files, and no files exceeding GitHub limits.
  - GitHub Actions `build-and-test` CI passes green on the PR.
  - Overnight SPSA process is running cleanly and writing iteration checkpoints on local Mac.
- **Verification:** `make -C engine test && make -C engine test-tsan && python3 -m unittest discover -s data/tests -v && python3 -m unittest discover -s train/tests -v && python3 -m unittest discover -s eval/tests -v`, `gh pr checks`, and SPSA process log verification.

---

## Verification Contract

| Gate | Command / Method | Required Pass Condition | Covers |
|---|---|---|---|
| C++ Unit, Perft & ASan/UBSan | `make -C engine test` | `0` failures, `0` sanitizer errors across perft, UCI, `NNUEV1`/`V2`/`V3` parity | U2, U5, U6, U9 |
| C++ ThreadSanitizer | `make -C engine test-tsan` | `0` data races under `Threads=4` stress (`search`, `go infinite`, `stop`, `ucinewgame`) | U6, U9 |
| Python Data/Export/Eval Tests | `python3 -m unittest discover -s {data,train,eval}/tests -v` | All `unittest` suites pass (`0`-cp `NNUEV3` parity, SPRT parser, SPSA checkpointing) | U2, U4, U7, U9 |
| Deploy Template Guard | `LICHESS_BOT_TOKEN=dummy_test bash deploy/run_bot.sh --check` | Clean exit `0`, token redacted, Polyglot/Syzygy/EGTB flags rendered | U1 |
| Pre-Launch ARM64 NPS & Parity | Idle VPS `bench` + 1-superbatch `bullet` smoke export | ARM64 dummy-weight `NNUEV3 >= 699k nps` and `0`-cp C++ parity before U3 | U2, U3 |
| Per-Stage STC SPRT | `python3 eval/sprt.py --tc 10+0.1` | `v5` vs `v3` passes H1 (`elo0=0, elo1=10`); `v6` vs `v5` passes non-regression (`elo0=-10, elo1=0`); `0` crashes/forfeits | U4, U5, U6 |
| Multi-Core Scaling | `eval/sprt.py` `Threads=4` vs `Threads=1` on Mac | Positive Elo gain, `0` crashes/forfeits | U6 |
| Final ARM64-Calibrated LTC SPRT | `python3 eval/sprt.py --tc 60+0.6 --max-games 400 --elo0 0 --elo1 15 --nps-ratio <A2_ratio>` | Cumulative vs `v3` passes H1 (`0` crashes/forfeits); head-to-head `best_v3.nnue` vs strongest incumbent selects `best_v3.nnue` on H1 or triggers R14 fallback to highest-scoring verified incumbent | U8 |
| Colab GPU Teardown | `colab sessions` & `colab usage` (checked twice) | `Active assignments: 0` and `Usage rate: 0.00/hr` | U8 |
| Live Bot & CI | VPS `systemctl`/`journalctl` + `gh pr checks` | `neurazor-bot.service` active with `0` forfeits; GitHub Actions CI green | U1, U8, U9 |

---

## Definition of Done

- **Global:**
  - All units `U1`–`U9` completed in dependency order with every Verification Contract gate satisfied (honoring the R14 network fallback path if `best_v3.nnue` fails the ARM64 head-to-head LTC check).
  - Live `BOT Neurazor` on Oracle VPS runs `v4` book/Syzygy/online EGTB and the SPRT-verified upgraded engine + highest-scoring verified network (`Threads: 1`) with `0` aborted or forfeited games.
  - Colab T4 runtime is destroyed and double-verified at `0` active assignments and `0.00/hr` usage rate.
  - Overnight 10,000+ game SPSA tuning run is cleanly launched on the local Mac using `eval/books/tuning.epd` (leaving `eval/books/validation.epd` untouched for follow-on `v7b`).
  - Abandoned-attempt or temporary scratch code is removed from the repository; PR is open on GitHub with CI green and zero committed secrets or oversized archives.


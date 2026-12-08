# Implementation Plan: v2 Search Overhaul & v3 NNUE v2 (Colab T4 Pipeline)

**Branch:** `feat/v2-search-and-v3-nnue`  
**Date:** 2026-12-08  
**Settled Decisions (User-Directed):**
1. Execute **`v2` (Search Overhaul)** first, then **`v3` (NNUE v2 Retrain)** in a single non-stop `/lfg` pipeline.
2. Train `v3` strictly on **Google Colab Tesla T4 GPU only** (`--gpu T4 --high-mem`).
3. Keep all training, export, and verification 100% self-contained in this repository with backwards compatibility for `NNUEV1` (`weights/best.nnue`).

---

## Unit 1: `v2` Search Overhaul & SIMD NNUE Inference (`engine/`)

### Goals
- Add the highest-ROI modern alpha-beta search features missing in `v1` (`+300–500 Elo` expected over `v1` with the same `weights/best.nnue`).
- Vectorize `NNUENetwork::evaluate_accumulator` (AVX2 + ARM NEON, bit-exact) to reclaim 2–3× evaluation speed and offset `v3`'s wider `1024` hidden layer.

### Exact Changes
1. **`engine/src/position.{hpp,cpp}`:**
   - Add incremental `uint64_t pawn_hash_` updated in `put_piece` / `remove_piece` for `PAWN` pieces only, stored in `UndoState`, exposed via `Position::pawn_hash()`, and verified via `compute_pawn_hash_from_scratch()`.
   - Add `Position::attackers_to(Square sq, Bitboard occ) const` for exact X-ray Static Exchange Evaluation (SEE).
2. **`engine/src/nnue.cpp`:**
   - Vectorize `evaluate_accumulator` with AVX2 (`__AVX2__`) and ARM NEON (`__ARM_NEON`) using overflow-proof `int32`/`int64` accumulation bit-exact with scalar C++ and Python.
3. **`engine/src/search.{hpp,cpp}`:**
   - **SEE (`see_ge(const Position&, Move, int threshold)`):** Exact swap-off evaluation with slider X-rays. Used for:
     - Move ordering: TT → Good captures (`SEE >= 0`, MVV-LVA + capture history) → Promotions → Killers → Countermove → Quiet moves (main history + 1-ply/2-ply continuation history) → Bad captures (`SEE < 0`).
     - QSearch: prune non-evasion captures with `!see_ge(pos, m, 0)` + TT probe/store in QSearch.
     - Main search: shallow SEE pruning (`depth <= 6`, captures `< -90*depth`, quiets `< -50*depth*depth`).
   - **History Gravity + Malus + Continuation History (1-ply & 2-ply) + Capture History:**
     - Bounded `[-16384, +16384]` gravity formula `entry += bonus - entry * abs(bonus) / 16384`.
     - Penalize all previously tried quiet/capture moves on beta cutoff (malus).
     - Track per-ply `SearchStack` (`move`, `moved_piece`, `static_eval`, `excluded_move`, `cont_hist_1`, `cont_hist_2`).
   - **Pawn Correction History (`corrhist_[2][16384]`):**
     - Apply `corr = corrhist_[us][pawn_hash & 16383] / 256` to `static_eval` (clamped safely within `[-MATE_IN_MAX_PLY + 1, MATE_IN_MAX_PLY - 1]`).
     - Update on non-check nodes where best move is quiet/none and search score disagrees with static eval.
   - **Modern Pruning & Extensions:**
     - **Improving heuristic:** `improving = !in_chk && ply >= 2 && ss[ply].static_eval > ss[ply - 2].static_eval`.
     - **Internal Iterative Reductions (IIR):** `if (depth >= 4 && tt_move == MOVE_NONE && !excluded) --depth`.
     - **Futility Pruning:** at `depth <= 6`, non-PV, `!in_chk`, quiet moves when `static_eval + 120 * depth <= alpha`.
     - **Late Move Pruning (LMP):** at `depth <= 4`, non-PV, `!in_chk`, skip late quiet moves past `(3 + depth * depth) / (2 - improving)`.
     - **History-modulated LMR:** adjust table reduction by `-clamp(hist / 4096, -2, 2)`, `+1` if `!improving`, `-1` if `is_pv`.
     - **ProbCut:** at `depth >= 5`, `!is_pv`, `!in_chk`, `!excluded`, `abs(beta) < MATE_IN_MAX_PLY`, verify captures with `see_ge(m, probcut_beta - static_eval)` at `depth - 4`.
     - **Singular Extensions + Multi-Cut:** at `depth >= 8`, `!is_root`, `!excluded`, TT hit with `tte.depth >= depth - 3` and `(bound == BOUND_LOWER || bound == BOUND_EXACT)` and `abs(tt_score) < MATE_IN_MAX_PLY`, search with `excluded = tt_move` at `(depth - 1) / 2` around `s_beta = tt_score - 2 * depth`; extend `+1` if `< s_beta`, or return `s_beta` (Multi-Cut) if `s_beta >= beta`.
4. **Unit 1 Verification Gate:**
   - `make -C engine test` (Release + Perft + UCI/NNUE/SEE unit tests + ASan/UBSan).
   - 40-game local Blitz match (`40ms/move`) of `v2` vs `/tmp/nnue-chess-v1-baseline` (both loading `weights/best.nnue`) proving clear positive Elo gain and 0 crashes/forfeits.

---

## Unit 2: `v3` NNUE v2 Format, Engine & Trainer (`engine/`, `data/`, `train/`)

### Architecture Specification (`NNUEV2`)
- **Topology:** `(768 × 8 King Buckets, horizontal-mirrored → 1024)×2 → 8 Output Buckets`, SCReLU activation (`QA=255, QB=64, SCALE=400`).
- **King Buckets (8 buckets, mirror-folded on files `e–h`):**
  - If perspective king is on files `e–h` (`(ksq & 7) >= 4`), mirror all piece squares horizontally (`sq ^= 7`).
  - Bucket map on perspective-oriented king square (`0..63`):
    - Rank 1: `{0,1,2,3,3,2,1,0}`
    - Rank 2: `{4,4,5,5,5,5,4,4}`
    - Ranks 3–4: `6`
    - Ranks 5–8: `7`
  - Feature index: `bucket * 768 + color_offset + pt * 64 + sq_mirrored` (`0..6143`).
- **Output Buckets (8 buckets by piece count):**
  - `output_bucket = clamp((popcount(occ) - 2) / 4, 0, 7)`.
- **Binary Container (`NNUEV2`, 44-byte header, ~12.6 MB total):**
  - `magic[8] = "NNUEV2\0\0"`, `version=2`, `input_size=768`, `king_buckets=8`, `hidden_size=1024`, `output_buckets=8`, `qa=255`, `qb=64`, `scale=400`, `payload_crc32`.
  - Payload: `ft_weights[6144 * 1024]` (`int16`), `ft_bias[1024]` (`int16`), `out_weights[8 * 2048]` (`int16`), `out_bias[8]` (`int32`).
  - **Backwards compatibility:** `NNUENetwork::load_from_bytes` supports BOTH `NNUEV1` (`512` hidden, 1 bucket) and `NNUEV2` (`1024` hidden, 8 king buckets, 8 output buckets) seamlessly!
- **Accumulator Stack Optimization:**
  - Each `NNUEAccumulator` stores `white[1024]`, `black[1024]`, `white_bucket`, `black_bucket`, `white_mirror`, `black_mirror`, and `hidden_size`.
  - Incremental `push_apply` checks whether White's or Black's king changed bucket or mirror flag; only refreshes the affected perspective when crossed (>95% of moves remain O(1) incremental!).

### Training Pipeline Updates (`data/`, `train/`)
1. `data/shard_format.py`: add `king_bucket_and_mirror`, `nnue_v2_feature_index`, `output_bucket_from_count`, and vectorized `decode_batch_features_v2`.
2. `data/pack_shards.py`: support `--urls` (multiple `.bullet.bin.zst` URLs streamed sequentially into one shard directory so we can pack 500M–1B+ positions across `S2/iter-1..4` cleanly).
3. `train/model.py`: add `PerspectiveNNUEv2` (`EmbeddingBag(6144, 1024)` + 8-bucket output head).
4. `train/export_nnue.py`: add `export_quantized_nnue_v2` and bit-exact `quantized_eval_fen_v2`.
5. `train/dataset.py` & `train/nnue_train.py`: add `--arch {v1,v2}` (default `v1` for backwards compatibility), FP16 AMP + `pin_memory` + `non_blocking` + multi-worker prefetch tuned for **Tesla T4** (`--preset t4`, `batch_size=16384`, cosine LR `1e-3 → 1e-5`, WDL lambda schedule).
6. **Unit 2 Verification Gate:**
   - All C++ tests (`make -C engine test`) + Python shard, parity, and eval test suites pass with **0-cp exact parity** on both `NNUEV1` and `NNUEV2` (including king-mirror flips, bucket transitions, castling, promotions, and all 8 output buckets).

---

## Unit 3: Colab T4 Training of `v3` (`NNUEV2`) + Double-Verified Teardown

1. Provision `colab new --gpu T4 --high-mem -s nnue-v3` (**Tesla T4 ONLY**).
2. Stream **large multi-file `S2` dataset** (`S2/iter-1` through `S2/iter-3`, **500,000,000+ unique Stockfish/Leela WDL positions**, ~16 GB `.wbin` on Colab's 236 GB local disk — 5× more unique positions than v1!).
3. Train `NNUEV2` (`768×8 → 1024×2 → 8`) in the foreground of the active Colab Jupyter kernel (`colab exec --timeout 0`) for **10 epochs** (~5B position-steps, ~3.5–4.5 hours on T4, well inside the 8h budget, with hourly local checkpoint backups via `schedule`).
4. On completion on VM: verify **0-cp parity**, run 40-game Blitz match of **`v2 + v3` vs `v2 + v1`**, zip checkpoints (`/content/nnue_v2_checkpoints.zip`), download `weights/best_v2.nnue` + `weights/nnue_v2_checkpoints.zip` + `weights/training_summary_v2.json` + `weights/train_v2.log` locally.
5. **Destroy Colab T4 (`colab stop -s nnue-v3`) and verify TWICE (`Active assignments: 0`, `Usage rate: 0.00/hr`).**

---

## Unit 4: Code Simplify, Code Review, Benchmark & PR

1. Run `ce-simplify-code` and `ce-code-review` on the branch diff; apply all eligible fixes and re-run all tests + ASan/UBSan.
2. Run final local 40-game Blitz benchmark: `v2 + v3` vs `v2 + v1` vs `v1` baseline.
3. Commit all changes + `weights/best_v2.nnue` (and metrics/README updates), push `feat/v2-search-and-v3-nnue`, open GitHub PR, and watch GitHub Actions CI pass green.

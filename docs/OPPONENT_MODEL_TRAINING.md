# Opponent model training: decision log

Running record of how the opponent model is built and why. Newest decisions are
appended at the end of each section; nothing is deleted, superseded entries say
so. Code: `opponent_model/` (dataset, model, train, tests).

## Goal

Weight every board in our belief by how likely the opponent's actual moves were
on it: w(board) ← w(board) · π(opponent move | board). The search already uses
the weights: fresh root sampling draws 64 of its 128 roots by weight, and the KL
root gadget uses them as its prior p (`docs/obscuro_fresh_roots_kl.md`). A belief
switches this on by exposing per-state `weights`.

Motivation: another team's oracle test showed a better belief is worth far more
than compute (+120 to +300 Elo vs +22 for 2× think time). We are not copying
their design; their deck is evidence, and decisions below say where we differ.

## Decisions

### 2026-12-07: data

- **Source:** arena replays from `download_games.py --min-elo 1700 --require
  either` (games where at least one side is rated ≥ 1700). `--require either`
  was added because the script only kept games where both sides qualified.
- **Which moves are examples:** only moves by a mover rated ≥ 1700. We only
  train this model for strong opponents; a weak side's moves in a qualifying
  game are dropped. Ratings are the leaderboard snapshot at download time, not
  at game time.
- **Input window: the mover's last 8 decisions, not the whole game.** Fixed,
  small input; recent views carry most of what drives the next move; the cost
  matters because the model runs on many belief boards per move.
- **Mover's information only, never the true board.** Each row is the mover's
  own observation before a decision, plus the moves it made. This is what makes
  π(move | board) computable for a hypothesised board: rebuild what the
  opponent would have seen on it.
- **Legal mask from the true board** (referee pseudo-legal moves). The mover's
  legal set is determined by its own view, so it is available at inference too.
- **Target:** from·64 + to (4,096 classes); promotions share their from/to
  class.
- **Black mirrored to look like White** (ranks reversed, colours swapped), so
  one model serves both colours without learning everything twice.
- **Replays are replayed and checked** against every recorded board; a bad
  replay is skipped and listed rather than producing wrong legal masks.
- **Cache:** the parsed dataset is saved to `.npz` (`cache=`), recording its
  Elo cutoff and mirroring; a mismatched cache raises. Standing rule in
  `AGENTS.md`: every real run uses it.
- **Opponent identity features: not for now.** Their deck gains from per-team
  experts, but a general model transfers well to new versions and strong teams
  barely change. Revisit after the general model works.

### 2026-12-07: evaluation

Three levels, in order:
1. **Log-loss on held-out games** (nats per move), with the uniform-over-legal
   baseline and top-1/top-5 accuracy alongside. Split is **random by game**
   (90/5/5): not by move, because moves within a game are correlated; not by
   date, since we don't expect much drift.
2. **Belief test:** replay held-out games with the real belief, where the true
   board is known; measure the true board's weight share and how often it is
   among the 128 boards searched, against a uniform belief.
3. **Arena:** real games at tournament conditions (AGENTS.md benchmarking rule).

### 2026-12-07: architecture

- **Transformer, not CNN.** Fog-of-war needs board-wide inference (a piece
  vanishing on one wing says something about the other); attention links any
  two squares in one layer where a CNN needs depth. The output is a from→to
  pair, which a per-square embedding and a bilinear head fit naturally. Leela
  Chess Zero moved from residual CNNs to transformers and got stronger at equal
  compute. A CNN would be faster per parameter on CPU; speed is deferred (can
  distill or quantize later; LoRA helps fine-tuning, not inference speed).
- **Compact tokens: 64 square tokens, not 8 × 64.** Each square's token sums an
  embedding of its state in each of the 8 views (one table per time slot),
  flags for being the origin/destination of each earlier own move, flags for
  being a legal origin/destination now, and a square embedding. 8× fewer tokens
  than one per (turn, square), so attention is ~64× cheaper.
- **10 layers, d = 256, 8 heads, MLP ×4** as the starting point (Jesus: deeper
  than their 8). Depth and width are flags; sweep 6/10/14 once real data is in.
- **Smolgen attention bias (Leela).** Each layer adds a per-head 64×64 bias to
  attention, generated from the position: tokens → 32 features per square →
  flattened → 256-d summary → per-head 256-d → one 256→4,096 map shared by all
  layers (as in Leela), zero-initialised so training starts from plain
  attention. Reason: board geometry (diagonals, files, knight jumps) and its
  position-dependent relevance do not have to be relearned from embeddings;
  Leela reports smolgen worth more than extra depth. `--pair-bias static`
  (fixed table) and `none` are kept for ablation.
- **Head:** logit(from, to) = ⟨q(from), k(to)⟩ / √d, masked to legal moves.

### 2026-12-07: training

- **Loss:** cross-entropy of the played move over legal moves only. This is
  exactly the π(move | board) the belief multiplies by.
- **Calibration:** after training, a temperature is fitted on validation
  (golden-section on log T) and stored in the checkpoint. Calibration matters
  more than accuracy here, because the weights multiply across many moves.
- **Uniform floor at inference:** π = (1 − ε)·softmax + ε/|legal|
  (`move_log_probs`), so one surprising move cannot zero out the true board.
  ε is to be tuned on the belief test.
- **Optimizer:** Muon for the 2-D weight matrices in the transformer blocks and
  the q/k head; AdamW for embeddings, norms, flag projection, pair biases and
  smolgen's shared output map. Muon's `match_rms_adamw` scaling so one learning
  rate schedule serves both. Linear warmup, cosine decay, gradient clipping at 1,
  bf16 autocast on CUDA. Best checkpoint by validation log-loss.
- **Run command:**
  `python -m opponent_model.train --data game_data_1700 --cache out/cache/opponent_<snapshot>_elo1700.npz --out out/opponent/<run>`

### 2026-12-07: belief integration

- **Weights live in the Rust belief** (`course_belief.rs`). Each state carries
  a log weight. On the opponent's move, a child gets parent log weight +
  log π(move | parent); several histories reaching one state add (log-sum-exp).
  Our own moves, repairs and subsamples carry weights unchanged. Without a
  scorer nothing changes (uniform).
- **Opponent history per state:** `CourseStateBelief.opponent_queries(window)`
  replays each state's representative path and returns the opponent's views
  before its last 7 decisions, the moves it made, its current view and its
  legal moves: the same format as training (`encode_query`; a test checks it
  equals the dataset items for a whole game).
- **Search:** `NativeStateBelief.weights` (key order) feeds fresh root
  sampling's weighted half and the KL prior.
- **Tournament driver:** `--opponent-model best.pt` (needs torch, so not
  arena-ready yet), `--opponent-model-floor` (default 0.02). Promotions: the
  queen promotion takes the from/to class probability, under-promotions 1% of it.
- **Superseded: "one model call per distinct opponent view".** Measured on a
  real game: 51,154 states gave 51,154 distinct queries. States differ in where
  the opponent's own pieces are, which the opponent always sees, so its views
  differ in every state. The grouping stays (free), but it does not cut cost.
- **Cost (measured, CPU, contended):** building queries 0.3 s for 51k states;
  the 10-layer model 5.7 ms per state, so ~290 s for 51k states. Scoring every
  state with the big model is not feasible; a subset scheme is needed (open).

### 2026-12-07: which states get the model (Jesus: top-weighted only)

- Each opponent move, only the **256 heaviest states** (`--opponent-model-top`)
  go to the model; every other state gets uniform odds 1/|legal| for its
  moves. Ties are broken by the smallest history, so it is deterministic.
  Chosen over a second small distilled model (needs another training run) and
  a random subset (wastes the model on states that barely matter).
- Measured with an untrained 10-layer model in a 16-ply game (CPU, contended):
  ~1.2 s per opponent move for 256 states. That time comes out of the move's
  search budget, so the cutoff may need to drop to 128 at 5 s per move.
- How the last 8 turns are known for a searched board: nothing extra is
  stored. Each state keeps its full move path; `opponent_queries` replays it
  and records the opponent's view before each of its moves. When several
  histories merge into one state, the representative history is used (their
  weights still add); after a belief repair the pre-repair history is
  approximate.

### 2026-12-07: running it in the arena (ONNX)

- **The arena already ships ONNX Runtime 1.24.2 and PyTorch 2.10 CPU** (course
  README, runtime table), so nothing is bundled but the model file. ONNX only,
  no numpy fallback (Jesus).
- `python -m opponent_model.export best.pt opponent.onnx --int8` writes the
  fp32 export (checked against torch: max logit difference 8e-7) and an int8
  dynamic-quantized copy. Config and fitted temperature are ONNX metadata.
  `OpponentScorer.load` picks the backend by file type; ONNX Runtime runs with
  2 intra-op threads (the arena's 2 cores; the search is idle during the belief
  step).
- **Measured, 10-layer model, 256 real belief queries, 2 threads, idle CPU:**
  torch ≈ ONNX fp32 ≈ 2.0 s (both compute-bound: ~1.2 GFLOP per query, much of
  it smolgen's 256→4096 maps); int8 1.2–1.5 s; encoding the queries 0.02 s.
  int8 changed probabilities by at most 0.001 on random weights; recheck on
  the trained model before using it.
- **Size:** fp32 79 MB, int8 24 MB. A submission with the int8 model is 56.5 MiB
  compressed (limit 128).
- **Submission:** `make_submission.py --opponent-model opponent_int8.onnx`
  bundles the model and the `opponent_model` package; `run.sh` passes
  `--opponent-model` when the model is present. A 20-ply game through the
  driver with the int8 model: every move searched, model step 0.2–1.2 s.
- **Speed is still the issue:** 1.2 s per opponent move at top-256 comes out of
  a 5 s search. Options if it hurts: top-128, fewer layers, or a narrower
  smolgen.

### 2026-12-07: first test runs crashed Jesus's Mac (memory)

- Measured afterwards: one training step of the 10-layer model needs ~6.1 GB at
  batch 512 and ~1.9 GB at batch 128 (CPU, peak RSS). On Apple silicon the GPU
  shares system RAM, and the Mac was low on disk (too little for swap to
  grow), so batch 512 plus the dataset build plus the running downloader was
  too much. **Default batch is now 128**, DataLoader workers 2.
- The dataset build kept every decision in Python lists (~2.1 KB per
  decision; 20k games ≈ 1M+ decisions ≈ 2.5 GB). It now stores compact numpy
  arrays per game (~0.4 KB per decision while building).

### 2026-12-07: three 10-minute learning-rate tests (Jesus's Mac, MPS)

- Setup: 20,000-game snapshot of the ≥ 1700 download (1.30M decisions: 1.17M
  train / 66k val / 64k test, split by game), 10 layers × 256 + smolgen,
  batch 128, 2 workers, `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.45`, watchdog
  (kill on swap +1 GB or free disk < 3 GB; never fired). Uniform over legal
  moves scores 3.383 test nll.
- Results (test set):

  | run | Muon / Adam lr | steps | test nll | top-1 | top-5 | T |
  |---|---|---|---|---|---|---|
  | lr01 | 0.01 / 1.5e-4 | 822 | **2.459** | 32.9% | 61.8% | 1.015 |
  | lr02 | 0.02 / 3e-4 | 766 | 2.505 | 32.2% | 60.5% | 0.999 |
  | lr04 | 0.04 / 6e-4 | 751 | 2.594 | 30.3% | 58.1% | 0.987 |

- lr01 led at every validation check; lr04 plateaued between steps 250 and
  500. Each run saw only ~100k examples (< 0.1 epoch) and loss was still
  falling, so this compares the early phase only.
- Fitted temperature ≈ 1.0 everywhere: raw probabilities are already
  calibrated.
- Speed: ~1.2 steps/s (~150 examples/s) at batch 128; one epoch of 1.17M
  decisions ≈ 2.2 h. Validation over 66k decisions takes ~1 min, so
  `--eval-every 250` cost ~30% of a 10-minute run.
- Memory: trainer peaked at 5.6–6.0 GB, swap growth ≤ 133 MB (a one-off bump
  around validation), no NaNs or GPU errors.
- **Decision:** defaults are now Muon 0.01 / Adam 1.5e-4 and
  `--eval-every 2000` for the big run. Drop lr04.

### 2026-12-08: speed and progress output for the big run (Mac mini, 24 GB)

- Full ≥ 1700 download: 210,850 games, ~13.7M decisions (~12.3M train). At
  the MacBook's ~150 examples/s, one pass is ~23 h, so 10 passes is out.
  **Default is now 2 passes** (`--epochs 2`): with this much data the model
  is unlikely to overfit in 1–2 passes.
- Why it's slow: ~20M weights × 64 tokens × 10 layers ≈ 8 GFLOP per example
  forward + backward; 150 ex/s ≈ 1.2 TFLOP/s, near what the MacBook GPU
  sustains in fp32. The GPU is busy, not starved for data.
- **Mixed precision on Macs:** autocast used to be CUDA-only. `--precision
  auto` (default) now uses fp16 with loss scaling on mps, bf16 on cuda, fp32
  on CPU. Weights and optimizer state stay fp32, and the loss is computed in
  fp32. Measured on the MacBook (M4): fp16 at batch 256 ran **374 examples/s**
  vs ~210 for fp32 at batch 128 (~1.8x), 3.3 GB on the GPU, loss 3.33 → 2.86
  in 100 steps, loss scale steady, no NaNs. If the loss misbehaves, rerun with
  `--precision fp32`.
- Run length: 2 passes over ~13.4M training decisions at 374 ex/s ≈ 20 h on
  an M4; the progress bar's ETA gives the real number on the mini. Use
  `--max-minutes` to cap it.
- **Default batch 256** (fits easily in ~17 GB, 70% of the mini's 24 GB).
  Learning rates stay at the lr01 values tuned at batch 128; batch 512 also
  fits but is untested.
- **Progress output:** a tqdm bar for training showing the running train loss,
  the uniform baseline on the same batches, train top-1, grad norm, lr and
  examples/s (`--log-every 25`); a quick validation on 40 val batches every 250
  steps (`--quick-eval-every`, `--quick-eval-batches`); a full validation every
  2000 steps (checkpoint selection). All rows go to metrics.jsonl with
  `kind` = quick or full. Validation, temperature fit and test have their own
  bars.
- **Default split is now 0.98 / 0.01 / 0.01** (~137k val and test decisions
  each on the full data; a full check takes ~2 min instead of ~10 at 5%).

### 2026-12-08: first full run went NaN in fp16 (Mac mini)

- About 1–1.5 h into the full run, val nll and grad norm became NaN and every
  other metric froze for an hour. Most likely an fp16 overflow in the forward
  pass (fp16 tops out at 65504; activations in the residual stream or the
  attention/smolgen bias grew past it). After that every step produced
  non-finite gradients, GradScaler skipped every update, and the weights
  stopped changing. best.pt is safe: it is only written when val nll
  improves, and NaN never compares lower.
- **Fixes:** `--precision auto` now means **bf16** on mps (same exponent range
  as fp32, so no overflow; fp16 stays available as `--precision fp16`).
  `--nan-patience 200` stops the run with a clear message after 200
  non-finite steps in a row instead of burning hours. `--init best.pt`
  restarts from a checkpoint's weights (fresh optimizer and schedule).

### 2026-12-09: big run v1 (Mac mini, bf16, 2 passes)

- Restarted in bf16 after the fp16 NaN; no NaNs. ~2.99 steps/s at batch 256
  (~765 examples/s) on the Mac mini; 2 passes (97.7k steps) took 9.1 h.
- **Test (128,559 held-out decisions): nll 1.915** vs 3.351 uniform,
  **top-1 42.7%, top-5 77.6%**, temperature 1.006. Val: 1.910 / 42.8% / 77.8%.
- Val nll at the last full checks: 80k 1.945 · 84k 1.930 · 88k 1.919 ·
  92k 1.912 · 96k 1.910 · end 1.910. It fell ~0.007 per 1000 steps until the
  cosine tail flattened it. Train loss ~1.88–1.89 vs val 1.91: no
  overfitting. **Under-trained:** more passes (or a continuation with
  `--init`) should still help.
- Export: opponent.onnx (fp32, 79 MB, matches torch to 6e-5) and
  opponent_int8.onnx (24 MB). int8 vs fp32 on 2,048 decisions: nll +0.004,
  top-1 equal, top-5 within 0.1 pt, top pick agrees 94.9%. On the M4, int8 is
  not faster (0.68 vs 0.63 s per 256 states, 2 threads).

### 2026-12-09: stability switches for future runs (off by default)

- After the fp16 overflow, three standard fixes are available as flags; the
  defaults reproduce the big_v1 architecture, so its checkpoints still load:
  - `--qk-norm`: LayerNorm on each head's q and k before the dot product, so
    attention scores stay bounded.
  - `--smolgen-cap 10`: the smolgen bias (added to the scores after the
    sqrt(d) scaling, uncapped; the top overflow suspect) becomes
    10·tanh(b/10).
  - `--sandwich-norm`: LayerNorm on each attention/MLP output before it is
    added to the residual stream (Gemma 2/3 style), which stops the stream
    from growing layer by layer.
- The move head now divides q by sqrt(d) before its dot product (same
  output, no 16-bit overflow of the raw sum).
- These change the architecture, so a run with them starts from scratch (no
  `--init` from big_v1). Untested at scale: compare against big_v1 at equal
  time before relying on them, and only then retry `--precision fp16`.

### 2026-12-09: arena check, big_v1 vs the deployed bot (20 games)

- Roster `experiments/obscuro/rosters/opponent-model-vs-deployed-mac.json`:
  deployed defaults + big_v1 (int8 ONNX, top 256 states) vs deployed
  defaults with uniform belief. 20 colour-paired games at 180+2, 5 s search
  cap, on Jesus's MacBook (sides not pinned to separate CPUs).
- First attempt was invalid: the compiled Rust engine predated the KL gadget,
  so every search failed. Rebuilt (`maturin develop --release`) and reran.
- **SUPERSEDED (same day): this match did not test the model.** Both sides
  used carry root sampling, and carry never reads belief weights (it tops up
  roots uniformly with reach 1); only fresh sampling uses them. So the model
  side was the deployed bot plus ~0.7 s/move of unused scoring, and 12–8 is
  noise (the 95% interval includes 0). `tournament.py` now refuses
  `--opponent-model` without `--root-sampling fresh`, and run.sh pairs the
  model with fresh roots + KL.
- Result as played: model side 12–8 (60%), 95% interval −68 to +237 Elo.
  5–5 as White, 7–3 as Black. All games ended by king capture; 0 failures,
  0 search failures, 0 fallback moves.
- Cost: belief step 0.73 s/move mean (uniform side 0.08), p90 1.53 s, worst
  7.57 s; median search 755k nodes vs 867k (≈ −13%). Lowest clock 10 s vs
  21 s.
- Next: rerun as `fresh-kl-model-vs-deployed-mac.json` (the full new bot vs
  deployed) and `fresh-kl-model-vs-fresh-kl-mac.json` (isolates the model).
  Then top-128 vs top-256 to trade a little belief quality for search time;
  swap in big_v2 if its val nll beats 1.910; ~60 games narrows the interval
  to about ±90 Elo.

### 2026-12-09: first belief test (big_v1, 4 replayed match games)

- Replayed 4 of the day's match games through the belief with big_v1
  (floor 0.02) and measured the weight on the true hidden board.
- Mean log-lift **+2.4** over the truth's uniform share (median 10.5x);
  truth favoured at 86% of checkpoints; on average in the top 9% of states by
  weight; never pruned.
- In beliefs > 64 states (median 593), the truth was in the fresh 64w+64u
  root sample **87%** of the time vs **36%** for uniform sampling.
- Cost: in a smoke game the belief reached ~335k states and the model step
  took 2.4–3 s per opponent move. Choosing the top 256 still touches every
  state, so cost grows with belief size; worth optimising before shipping.
- Floor ε is still untuned: sweep 0 / 0.005 / 0.02 / 0.05 / 0.1 on this test.

### 2026-12-09: carry-weighted roots (model inside the deployed search)

- Fresh + KL + model vs deployed was level at half time (5–5), and it changes
  three things at once (fresh roots, KL gadget, model). Jesus asked for the
  model inside the current setup instead.
- `--root-sampling carry-weighted`: paper C.1 carryover as deployed (retained
  subtree, top-up to 256 roots, Resolve/Maxmargin), except that half of the
  top-up states are drawn by opponent-model weight and half uniformly
  (`sample_topup_indices`). **Every new root keeps reach 1**, so the gadget
  and its guarantee are unchanged; the model only decides which boards get
  searched. Without a model it falls back to the plain uniform top-up.
- `tournament.py` accepts `--opponent-model` with carry-weighted or fresh
  and still rejects it with plain carry. Telemetry: `coverage.weighted_topup`.
- Roster: `carry-weighted-model-vs-deployed-mac.json`.

### 2026-12-09: fresh + KL + model vs deployed (20 games, MacBook)

- Roster `fresh-kl-model-vs-deployed-mac.json`, 180+2, seed 1, one game at a
  time on Jesus's MacBook (same hardware for both sides).
- **New bot 10.5–9.5 (52.5%), ≈ +17 Elo, 95% interval −92 to +130.** As
  White 7–3; as Black 3–6 with 1 draw. 0 search failures, 0 fallbacks.
- Belief step per move (mean / p90 / max): new 0.62 / 1.13 / 5.22 s, deployed
  0.11 / 0.19 / 4.25 s. Median nodes per move 689k vs 877k (−21%).
- Reading: roughly even while searching ~21% fewer nodes (model time + no
  tree reuse). Next: carry-weighted + model vs deployed, same seed.

### 2026-12-10: scorer batch 256 → 32 (memory)

- In the carry-weighted match the model side's RSS climbed to 3.2–3.35 GB by
  mid-game (deployed ~2.5 GB). Above `--rss-soft-gb 2.9` the driver drops the
  carried tree, so from ply ~42 the new bot lost tree reuse every move, the
  handicap this match was meant to remove. Fresh mode never carries a tree,
  so the earlier match was unaffected.
- Cause: ONNX Runtime keeps the peak working memory of a 256-board batch
  (~500–650 MB) and macOS does not return it. Measured per 256 boards:
  batch 256 0.93 s / +500–650 MB, 64 0.87 s / +180 MB, 32 0.91 s / +60 MB.
- **`OpponentScorer` default batch is now 32**: same predictions and speed,
  ~0.5 GB less. Matters in the arena too (4 GiB limit, same valve). The
  carry-weighted match was restarted on this version.

### 2026-12-10: the model version = carry-weighted + KL with belief priors

- Why: in carry-weighted with Resolve/Maxmargin every root has reach 1, so the
  model only picks which states fill the top-up. Measured: no effect on 54% of
  moves (belief ≤ 256 states), none on 33% (no top-up), ~68 of 256 roots on
  the other 13%. The search itself never sees the probabilities.
- Change (part of the new version, not a separate option): with
  `--opponent-model`, tournament.py now defaults to `--root-sampling
  carry-weighted --root-gadget kl`. Each root group's KL prior p(J), retained
  or new, is the summed model weight of the belief states it holds
  (`NativeStateBelief.group_masses`, `_belief_group_prior`). The model stays
  outside the search; it only sets this prior. Groups whose states left the
  belief get the smallest positive mass (telemetry `belief_prior_unmatched`;
  0 in tests). Tree reuse and 256 roots are unchanged. run.sh passes only
  `--opponent-model`.
- Why it should help: KL beat Resolve/Maxmargin by +115 Elo and plain
  expectation by +66 in the other team's ablation, and only KL turns belief
  probabilities into search weight. Our fresh+KL tie came despite ~21% fewer
  nodes; this keeps tree reuse.
- Scoring can't be skipped: the prior now uses weights even when the belief
  has ≤ 256 states, and a single-parent belief still splits by π(move).
- Old carry-weighted roster pins `--root-gadget resolve-maxmargin` so it means
  what it did. New roster: `carry-weighted-kl-model-vs-deployed-mac.json`.

### 2026-12-10: big_v2 finished; `./mm` runs the model-version match on a Mac

- big_v2 (continuation of big_v1): best at step 96000, essentially the last
  step; quick val nll ~1.77 (big_v1 1.910), train ≈ val and still falling.
- The MacBook model-version match was cancelled after game 1 (0–1, a clean
  small-belief game) to rerun it on the mini with big_v2.
- `./mm [best.pt]` (default out/opponent/big_v2/best.pt): sets up what's missing
  (fow_rust, Stockfish 14, onnxruntime), exports int8, runs
  `python -m opponent_model.kl_check` (builds the session through the
  driver's own `parse_args`, plays 8 moves with the real model, fails unless
  every move after the first uses the KL gadget at λ 0.15 with one belief-mass
  prior per root group and none unmatched), then plays 10 colour-paired
  pairs at 180+2 (resumable) and counts belief-prior KL moves in telemetry.
- Checked here with a random 2-layer model: priors track belief weights
  (max/min 3 to 1.2e4 as the belief grows), 0 unmatched groups.

### 2026-12-10: capture losses, belief cap by weight, model scoring during the opponent's turn

- Loss analysis of all 171 v5 arena losses (`losses.py`, `why.py`): the
  biggest bucket is a piece lost to an unseen attacker (82), often our queen
  or rook capturing into a square a hidden piece defends (38 games).
- `recap.py` replays those 38 decisions. Deployed repeats the losing capture
  in 23/38; depth 2–4 or 10 s: 19–24 (noise). Tracing gm19ok9u: the search
  is right on the true board (−7 pawns) but the defending rook is on f8 in
  only 7% of the uniform belief. With big_v1 weights the share of boards
  where the real recapture is possible jumps in most positions (9→87%,
  24→88%, 43→98%), and the model version repeats only **12/38**.
- Belief cap: on overflow the driver used to keep a uniform random subset of
  parents, which dropped the true board in 2 of the 38 (hyeemdad,
  ryvvncnh). With the opponent model it now keeps the heaviest half of the
  subset plus a uniform draw from the rest (`_cap_subset`; needs
  `CourseStateBelief.internal_logw`, so rebuild fow_rust). Kept states keep
  their weights.
- Prefetch (with `--opponent-model`; `--prefetch-top 512`, 0 turns it off):
  the arena sends the view after our move only once the opponent has
  replied, so right after sending our move a background thread applies the
  move to every belief state without that view
  (`CourseStateBelief.advance_own_unfiltered`, a superset of the next
  belief), takes the opponent queries of its 512 heaviest states and scores
  them into `OpponentScorer.cache` while the opponent thinks. Our turn stops
  it (at most one more batch) and the belief step scores only cache misses.
  On the v5 loss replays top 512 covers 91% of the next step's queries; in a
  50-ply game against the deployed bot every model step was fully cached
  (~0 s instead of ~0.7 s) and the search budget went from ~4.2 s back to
  ~4.9 s. Skipped above 150k belief states (`--prefetch-max-states`: it
  copies the belief once). Telemetry: `prefetch` (queries, scored, seconds,
  error), `opponent_model.cached`.

### 2026-12-10: slow arena turns at the belief cap (no wasted step, score once, heaviest prefetch first)

- Arena v7 (the big_v2 model build, 52 games): 5.6% of our moves took over
  10 s (max 19.5 s) against 0.2% for v5 on the arena and 0.3% for the same
  bot on a MacBook; 15 games had 3+ such moves and scored 20% (the other 37:
  74%); two time forfeits with ~16 s left. In zebrbf27 plies 43-57 took
  12-19 s each, then the clock was gone.
- Replaying zebrbf27 through the deployed belief code (model big_v2, our
  views and moves; script in the session notes) timed every part of each
  turn. From ply 44 the belief sits at ~350k of the 467k cap and every
  opponent step overflows: the full step (opponent queries, model on 256
  queries, native advance of all 350k) ran only to return 'limit', then the
  subsample ran it all again; the prefetch was skipped (> 150k states), so
  none of the 512 model queries were cached; and where the prefetch ran, the
  opponent often replied (0.1-2 s) before it finished, its queries being in
  state-index order. Mac, under load: 4.4-5.4 s of belief work per slow turn
  (model ~2.4 s, native advance 2 x ~0.65 s, own step ~0.6 s).
- Fixes: (A) `NativeStateBelief._step` probes the step's growth on 256
  random parents first when the belief is above 1/8 of the cap and
  subsamples up front when the step is predicted to exceed 0.9 of the cap
  (`_growth`); a step that still overflows takes the old path. (B)
  `OpponentScorer.score` keeps scored misses in the cache, so a repeated step
  in the same move costs nothing, and stops scoring at the belief step's own
  deadline (uniform odds for the rest); the driver clears the cache when no
  prefetch ran. (D) `opponent_queries_after` returns queries heaviest first.
- Same replay, same load, old vs new on-clock belief seconds: ply 42 0.83 ->
  0.16 (prefetch now covers all 256 queries, was 116), 44 3.79 -> 1.07, 46
  4.37 -> 1.79, 48 4.93 -> 2.23, 50 4.60 -> 2.07, 52 5.42 -> 2.39, 56 2.70 ->
  0.53; whole game 53.2 -> 25.6 s. Belief sizes are unchanged (~350k).
- Telemetry: `opponent_model.uniform`, `prefetch.join_seconds`; the per-move
  stderr line adds `model=<s>/<queries>(c<cached>,u<uniform>) batch_s join`.
- Tests: `analysis/test_obscuro_belief_cap.py` (an overflowing step never runs
  on the full parent set; a fitting step is one full step),
  `opponent_model/test_scorer_deadline.py`.
- Prefetch in place (`CourseStateBelief.opponent_queries_after(own_action,
  window, top)`): the prefetch used to build the whole belief after our move
  (`advance_own_unfiltered`: every state with its history copied) only to
  read the opponent queries off it, so it was skipped above 150k states,
  exactly the slow turns. The native method applies our move on the fly,
  groups successors as `step` merges them (same position and repetition
  positions: after a pawn move or capture different histories merge, and the
  query shows the representative's history) by a hash only, sums each
  group's weight, and builds queries for the `top` heaviest groups, heaviest
  first. Equal to the copy-based queries (test in
  `analysis/test_obscuro_belief_cap.py`). `--prefetch-max-states` now
  defaults to no limit with this engine (150k with an older one).
  zebrbf27 replay, prefetch cut at half the opponent's arena think time:
  queries for a 350k belief in 0.06-0.13 s; on-clock belief work over the
  game 25.6 -> 20.9 s; plies 44-52 now 0.8-1.8 s (were 3.8-5.4 s before
  these fixes).

### 2026-12-10: filter instead of recompute for our move

The arena sends the view after our move only with the opponent's reply, so
our move's belief step used to run on our clock. Now, after the prefetch has
scored its queries and while the opponent still thinks,
`NativeStateBelief.prepare_own(move)` applies our move to every state
(`advance_own_unfiltered`), and the next `advance` with that move only keeps
the successors matching the view (`CourseStateBelief.filter`). Equal to the
step, because the step's merge does not depend on the view
(`PreparedOwnMove` tests compare records). Scoring goes first: it saves more
of our clock per second (in the zebrbf27 replay, preparing before scoring
removed the own step, 2.7 s over the game, but left model time on our clock
going 3.8 s -> 7.9 s). With scoring first, 13-14 of 36 own steps were
filtered. The prepared belief is a second copy of the belief until the reply;
with the per-state path copies of this engine that is up to ~1 GB at the cap,
which the history-tree rewrite (docs/BELIEF_TREE_PLAN.md) removes.

### 2026-12-10: adaptive time plan (`--time-plan adaptive`, off by default)

- v5 losses ended with a median 56 s unused; v9's smoke game with 67 s. The
  fixed rule is clock/20 + 0.8·inc capped at 5 s, and the cap always binds.
- Plan: spread (clock − 20 s reserve) over the moves likely left
  (max(10, 38 − our moves so far)) + 0.8·inc, times a criticality factor
  from what is known before searching: ×1.5 when a queen or rook can capture
  (×1.2 any capture), ×1.5 when our king is attacked by a visible piece,
  ×1.2 above 20k belief states, ×0.6 in the first 4 moves; clamped to
  [0.5, 2]; search cap 12 s. Below 60 s on the clock it falls back to the
  fixed rule, and tonight's per-move ceiling (reserve/2) still bounds every
  move. Telemetry: `time_plan` per move.
- Simulated 180+2 games: a 40-move game ends ~15+ s closer to the reserve
  than fixed; never below the ceiling even at ×2 every move; no closer to
  emergency mode than fixed over 90 moves.
- Expectation: modest. 10 s did not fix the fog captures (24/38 vs 23/38),
  so this is general search quality, not that leak. Test: `./ab "--time-plan
  adaptive"` (model version with vs without it, 20 games at 180+2).

### 2026-12-10: big_v3 (fine-tune of big_v2, `./tr`, 9 h)

- `--init big_v2/best.pt`, halved LRs (Muon 0.0025, Adam 3.75e-5), same
  cache. Best at the last check (step 97,718).
- **Val 1.75, test 1.76** (big_v2 val 1.794, big_v1 1.910); **test top-1 46%,
  top-5 81%** (big_v1 42.7% / 77.6%). Train ~1.69.
- Diminishing returns: v1→v2 −0.116 val nll, v2→v3 −0.044. The train/val
  gap grew from ~0.03 (v1) to ~0.06: the same games have now been seen ~6
  times, so further passes start to memorize. "Best = last step" is expected
  with a cosine schedule that ends at the last step, not proof of more to gain.
- Next lever is more data (games played since the Dec 8 download) rather
  than another pass over the same data.

## Results

Best so far (big run v1, 2 passes on the full >= 1700 download): test nll
1.915 vs 3.351 uniform, top-1 42.7%, top-5 77.6%. See the 2026-12-09 entry.

## Open questions

- Is the window of 8 right? Try 4 / 8 / 16 once data is in.
- Which states get the big model each move (top by weight, sampled, a cheap
  model for the rest)? Needed because scoring all states is ~1000x too slow.
- ε for the floor and how to update weights when the opponent's move is only
  partly observed (we see its effects, not the move itself): sum π over the
  opponent moves consistent with what we observed.

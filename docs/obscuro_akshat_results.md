> Imported from merged main `9790a19` for integration review. Original measured
> results below are preserved. Correction: local Obscuro C.5 specifies depth 1,
> not depth 11; ZS21 D.1 specifies tanh(cp/600). The depth-11/tau500 discussion
> below records the earlier interpretation and is not the reproduction target.

# Akshat merged-main Obscuro parity matrix

Paper: Zhang and Sandholm, arXiv [2506.01242v2](https://arxiv.org/abs/2506.01242v2).
Work split: [akshat_improvements.md](../akshat_improvements.md) (K1–K4) and
[jesus_improvements.md](../jesus_improvements.md) (J1–J4).

**Status values:**
- **verified:** an independent test exists.
- **approximate:** behaviour is close, but it deviates or is untested.
- **missing**
- **underspecified:** the paper leaves the detail open, and this doc records the choice made.

Code paths are relative to `vendor/misty/` unless they start with `bots/`, `experiments/` or `docs/`.
Line numbers refer to tag `misty-baseline-5ba2c31-local`.

## Baseline and environment (M0)

**Engine source**
- `vendor/misty` is upstream `5ba2c31e52868ba79e34e3eb2e042e14847ab4a9` with no local edits. It was imported in commit 45f20e7.
- The local behaviour change is `king-safe-prune-v1` (`bots/misty/king_safe_prune.py`). It is installed at runtime by `bots/misty/arena.py`.
- Tag `misty-baseline-5ba2c31-local` marks this state. Branch `integration/obscuro` starts from it.

**Development environment (Akshat's machine)**
- conda env `obscuro` with Python 3.12.16; rustc 1.100.1; maturin 1.16.0. The release `fow_rust` extension is built with `maturin develop --release --locked`.
- Hardware: 28 CPU threads and 31 GB RAM.
- Stockfish: the binary in use is **Stockfish 19**. It is a development stand-in: the pinned-baseline numbers and K3 parity need Stockfish 14 with `nn-3475407dc199`, and the paper uses SF14 (see K3).

**Test results**
- `pytest vendor/misty/tests`
  - Without Stockfish on PATH: 561 passed, 83 skipped (all because Stockfish was missing), 1 xfailed.
  - With SF19 on PATH: 641 passed, 3 failed, 1 xfailed.
  - All 3 failures are Stockfish-version dependent. The belief sizes |P| still match the recorded goldens; only search values differ.
    - `test_pick_move_golden_trace` was recorded with a different machine and Stockfish build. Its docstring says it is a same-machine gate.
    - `test_merged_eq_equiv::test_merged_eq_converges_like_two_pass` picks d2d4 vs e2e4 on a near-tie.
    - `test_kluss_soft::test_hard_kluss_starves_singleton_belief` gives 196 expansions, where the test expects fewer than 50.
- `cargo test`: 6 passed. `bots.misty.test_king_safe_prune`: 8 passed.

**Gates**
- **Baseline-preservation gate on this machine:** `python -m experiments.obscuro.local_golden check`. It replays the same harness as the vendored golden test against a machine-local SF19 trace (`out/obscuro/golden/`). Two consecutive runs matched exactly, so search is deterministic here.
- **Native enforcement:** `FOW_REQUIRE_RUST=1` is now enforced by `bots/misty/arena.py` and the bench harness (`require_native`), which also requires the `PEnumState` and `EqEngine` classes.
  - Proposed joint PR: also enforce it in `EngineV2.__init__`. Today `engine_v2.py:235` only warns.

**Benchmark**
- `python -m experiments.obscuro.bench_replay` replays the 10 games in `tests/fixtures/games/fow-eval-seed1` from both sides.
- It records belief update time separately from search-loop time, plus iterations, nodes, infosets, belief size and status, and peak RSS.

**Baseline bench result (M0 gate).**
- **Setup:** `m0-baseline-v1.6-b0.5-cap500k-s1-merged` = v1.6, 0.5 s search budget, belief cap 500k, seed 1, SF19.
- **Corpus:** all 10 fixture games from both sides, 971 decisions. Games 0–8 come from run `-r2`; game 9 from run `-r2-g9`. The first attempt crashed in game 9, before the harness handled an empty belief.
- **Guard caveat:** the bench uses the profile's own (upstream) catastrophe prune. The arena's default `king-safe-prune-v1` is not installed by the bench.

| Phase | n | Search loop (median) | Whole `pick_move` median / p90 / p99 / max (ms) | Belief update median / p99 / max (ms) | Iterations | Nodes | Infosets | Belief size \|P\| (median) | Downsampled |
|---|---|---|---|---|---|---|---|---|---|
| all | 971 | 500 ms | 2211 / 3338 / 4548 / 5708 | 5 / 460 / 1429 | 447 | 8,872 | 2,671 | 6,606 | 721 (74%) |
| opening (≤20) | 200 | | 2289 / 2784 / 3353 / 3504 | 5 / 705 / 1429 | 325 | 9,865 | 2,902 | 13,988 | 35 |
| middlegame | 340 | | 2545 / 3493 / 4822 / 5225 | 6 / 460 / 538 | 380 | 8,987 | 2,757 | 9,355 | 271 |
| endgame (>60) | 431 | | 1783 / 3314 / 4387 / 5708 | 4 / 425 / 930 | 930 | 7,952 | 2,299 | 4,058 | 415 |

- **The search budget is respected; the move is not.** The search loop stays at 0.5 s (p99 504 ms). Each `pick_move` spends a further median 1.7 s (p90 2.8 s, max 5.2 s) **outside the budget**.
  - A cProfile of one decision attributes almost all of that to the post-search commit guards, `_commit_material_check` and `_catastrophe_prune` (`engine_v2.py:686, 836`). They are pure-Python SEE/material scans over every sampled world and candidate move.
  - Obscuro has no such guards. Jesus's J4 proposes disabling vetoes in `obscuro-repro`.
- **Belief collapse:** one belief ran empty (`game-0009`, White, own move at ply 51). The cap had dropped the true world, and a later own move fitted no remaining one. Live play switches to the fallback bot only when `arena.py` gets `--fallback-checkpoint`; otherwise the bot exits and forfeits (see the M5 smoke).
- **Peak memory:** 811 MB RSS for the engine process.

## Akshat (K1–K4)

| Item | Paper | Code | Current behaviour | Gap | Status |
|---|---|---|---|---|---|
| Exact belief, no silent truncation | §5 "stores at all times the entire set of possible states"; mean 17,264 | `p_enum/enumerator.py` (`status`, `BeliefResourceExhausted`, `FOW_BELIEF_EXACT_LIMIT`); `bots/misty/arena.py --belief-cap exact` | Uncapped mode never truncates; above `FOW_BELIEF_EXACT_LIMIT` it raises `BeliefResourceExhausted` (checked after each update, so the Rust build's transient peak is not bounded). `status` is `exact` until a cap first fires, then `downsampled`; the bench records it per decision. **Measured exact sizes on the 10 fixture games are far above the paper:** 5–23M positions within 15–51 plies on 16 of 20 game sides (limit 5M; one unbounded run exceeded 28 GB RSS). The halfmove clock is part of the packed state and inflates P 1.7–3.7× (game-0005 black ply 19: 1.90M → 0.51M without it); still 0.5–1.6M. | Decide with Jesus whether worlds that differ only by halfmove clock should merge (the referee enforces the 50-move rule). Check whether the fixture games (tier-1 opponents) are typical. | approximate (K1.1 done; size gap open) |
| Belief correctness (rules, visibility, filtering; Python/Rust parity) | App. A | `bots/misty/test_belief_oracle.py` (independent oracle: course `referee.py` rules and view strings through `arena.misty_observation`); `tests/test_p_enum_*`, `test_rust_diff_*` | Exhaustive histories up to 3 plies, both sides, both storage paths: exact belief equals the referee's indistinguishable set. Truth always in the exact belief on 30 seeded games (25 promotions, 18 en passant, 8 castlings) and all 10 fixture games (each side checked until \|P\| > 3M). **Fixed:** the Python-set path ignored the own-move observation (`update_own_move(move, obs)`), so its belief was a strict superset of the Rust path's between an own move and the next opponent move. It now applies the same visible-square filter. | Depth 4 is not run (≈197k histories). | verified (K1.2) |
| Root sampling without replacement, excluding retained roots | §C.1 "sampling at random without replacement"; MinInfosetSize 256 | `enumerator.py` `sample_without_replacement(count, seed, excluded)`; Rust `PEnumState.index_of` | Seeded, uniform over P minus the excluded set (excluded given as FENs or boards; ones not in P ignored), clamped to \|P minus excluded\|. Tests: distinctness, determinism, exclusion, chi-square uniformity, both storage paths. `index_of` scans packed positions (P is unsorted after `downsample`) and also backs `in` on the Rust path, so it no longer decodes P. | Not yet called by the search (`sample_root_fens` is unchanged); wiring belongs with Jesus's retained-root KLUSS (J1). | verified (K1.3) |
| PCFR+ update | §3.2, §C.4 | `fow_rust/src/lib.rs` `eq_traverse` (regret update ~:2422), `eq_traverse_merged`; new `eq_traverse_cf` / `equilibrium_pass_cf` | **Legacy passes are not a valid CFR update:** regret `r = av - v` is not weighted by counterfactual (opponent) reach below the root, and `max(R + r, 0)` is applied per node visit, so later nodes of an infoset see a different iterate. Evidence (`tests/test_eq_pass_cf.py`): loading Kuhn into `EqEngine` as 6 roots, the two-pass full-CFV and merged passes plateau at Nash gap ≈ 0.33 (sampled: ≈ 0.66) after 2000 passes; the reference reaches 6e-9. The new opt-in `equilibrium_pass_cf` (cf-reach weighted, deferred per-infoset update, explicit root weights) matches `cfr/reference_pcfr.py` iterates to 1e-12 and converges (gap < 1e-6). | **Wired** behind `FOW_EQ_PASS=legacy\|cf\|cf_pruned` (default `legacy`; `gt_cfr._eq_toggles`), uniform root weights. It replaces the non-gadget passes only; the gadget-weighted and merged variants still use the legacy update. Default play unchanged (local golden OK); `cf`/`cf_pruned` change the trace. | verified for the new pass (K1.4); legacy: deviation |
| Full-width traversal | §C.4: the solver works on the game tree; summarised Fig. 11 skips only opponent-zero-reach nodes | `lib.rs:2359-2462` | The opponent node uses **external sampling** (one child per visit) unless `full_cfv_backprop` is set, which only happens with the Resolve gadget (`engine_v2.py:401`). | Deviation: the paper is full-width. | approximate (K1.4) |
| Read-out strategy | §C.7: last iterate of PCFR+ | `gt_cfr.py:2103` `current_strategy` | Reads the *predicted* strategy `[R + last_r]^+` (the next iterate), not the last played iterate (`last_strategy`). No average strategy is kept. `last_strategy` of the perspective player is overwritten during the opponent's pass with the *next* iterate, so it is not the strategy played in the final pass. | Decide: last iterate = `last_strategy`. Average and last-iterate Nash-gap diagnostics are missing. | approximate (K1.4/K1.5) |
| Local initialisation at a new infoset | §C.5: "placing all weight on the best child of z as evaluated by Stockfish" | `lib.rs:3200-3240` `seed_expansion` | Sets regret 1 on the best child and 0 elsewhere. It does this on **every** expansion, overwriting accumulated regrets at an infoset that other nodes already share. | **Opt-in fix:** `FOW_EQ_SEED=local` (`seed_expansion(..., local=True)`) seeds an infoset only the first time any of its nodes is expanded (test: `test_seed_expansion_local_keeps_existing_infoset_seed`). Default `overwrite` unchanged. Confirm the semantics with Jesus. | approximate (K1.4); fix opt-in |
| Solver result interface (last iterate, values, CFVs, reach, diagnostics) | §C.7–C.8 | `gt_cfr.py:751-790` `MultiRootGTCFRSolution` | Root strategy, action values, iteration count, `t_half`, component timings. | **Added:** `EqEngine.cf_pass_result()`, `average_strategy()`, `cf_iteration()` and the adapter `solver_api.eq_iteration_result(eng)` fill `IterationResult` (last played iterate, t²-weighted average, CFVs, own reach, cf reach) from the last `equilibrium_pass_cf`. They match `ReferencePCFRPlus` to 1e-12 on Kuhn and the multi-root game, and the Rust average reaches Nash gap < 1e-3 on Kuhn. Not tracked: `value` (NaN), legacy passes, gadget fields (Jesus). Under `cf_pruned` the average skips pruned subtrees. | verified for the cf pass (K1.5) |
| Kuhn / small-game validation | §C.7 | `cfr/reference_pcfr.py`, `cfr/exploitability.py`, `tests/test_reference_pcfr.py`, `tests/test_eq_pass_cf.py` | Reference full-width PCFR+: Kuhn value −1/18, P1's unique equilibrium actions, average gap 5.9e-9 at 2000 iterations, last-iterate gap reported separately; exact matching-pennies gaps; a nonuniform multi-root chance game; zero-reach rule. `EqEngine` is exercised on Kuhn via `add_node`/`link_children`. | Leduc-sized fixture and Jesus's LP oracle when available. | verified (K1.4) |
| Partial pruning | §C.6 remark 2 (cites Brown & Sandholm 2015; not defined further); summarised Fig. 11 "no need to explore nodes to which the opponent does not play" | `cfr/reference_pcfr.py` `prune_zero_reach`; `EqEngine.equilibrium_pass_cf(..., prune_zero_reach=True)` | Zero-reach pruning: skip opponent and chance branches with probability exactly 0 (PCFR+ produces exact zeros). The PCFR+ prediction of an infoset the pass did not reach is set to 0, as the unpruned update would. Tests: regrets, predictions and strategies are identical to unpruned at every iteration on Kuhn, a multi-root chance game (which exercises the prediction reset) and a dominated-action game, in both the reference and Rust. Not maintained: average-strategy accumulation and PUCT statistics inside skipped subtrees. Negative-regret pruning (RBP) is not implemented: RM+/PCFR+ floor regrets at 0, so RBP's skip bounds do not carry over without further work. | Wire into the search with the cf pass. | verified (K2.2), zero-reach only |
| Scope counters (nodes in scope vs visited) | §C.6 | `EqEngine.scope_stats()` (nodes, internal nodes, infosets, KLUSS keep-set, cumulative infoset visits); `bench_replay` records `internal_nodes`, `kluss_keep`, `visits_per_iter` | Equilibrium passes traverse the whole tree under the roots; the KLUSS keep-set restricts leaf selection only. | Restrict passes to the constructed subgame once Jesus's retained-subgame spec exists (M2). | verified (K2.1) |
| Expansion cap | — | `engine_profile.py:406` `expansion_budget=2000`; `gt_cfr.py` `FOW_EXPANSION_CAP` | Fixed budget of 2000 expansions per search. **Measured, the cap never binds:** at 2 s/move on games 0003 and 0007 (255 decisions) the most expansions in any search was 1,407. Expansion is limited by Stockfish time in the opening and by KLUSS starvation later (next row). `FOW_EXPANSION_CAP=<n>\|none` (default unset = unchanged) lifts it; with soft KLUSS and no cap, sequential expansion runs at about 340/s, so the cap would bind only above ~6 s/move. | Lift in the joint `obscuro-repro` profile. | measured (K2.5/K3) |
| Exploring player alternation | §3.3 (odd/even iterations); §C.4 fn. 15 (after every expansion); the two disagree | `gt_cfr.py:2007, 2025` `t % 2 == 0` | Alternates per iteration. | Record which reading is used. | underspecified (K3) |
| Expansion policy ½ x̃_Max + ½ x̃_PUCT | §C.4 (C = 1; check the printed constant in the PDF) | `lib.rs` `select_leaf`, `eq_puct` (`PUCT_C = 1.0`); tests `tests/test_k3_expansion.py` | Verified on small trees: the explorer picks uniformly over its strategy's support with probability ½ and by PUCT argmax otherwise (ties go to the first action); the other player samples its current strategy, never entering a zero-probability action; terminal subtrees are never selected. **Deviation:** PUCT's N(I,a) counts full-width equilibrium-pass visits, not selections, so every action of an infoset has the same count and the bonus differs only through σ̂ (GT-CFR, Schmid et al., counts simulations). **Starvation (measured, `expansion_stats`):** with v1.6's hard KLUSS (k = 2), after ply 14 leaf selection finds no in-scope leaf on ~98% of iterations (legacy, 2 s: median 9,191 empty of 9,390; the cf pass: 2,487 of 2,631 at 0.5 s). Soft KLUSS (`FOW_KLUSS_SOFT=1`, existing) removes it (0 empty selections, 2.4× more expansions: 678 vs 284 median on game 0007) but then every iteration waits for Stockfish (iterations 713 vs 7,063). | Which N the paper means; KLUSS scope during expansion is Jesus's (J1). | approximate (K3) |
| Leaf evaluator | §C.5: Stockfish 14, MultiPV, **depth 11**, clamped to [−1, 1] as in ZS21 | `cfr/leaf_eval_stockfish.py` (`FOW_SF_LEAF_DEPTH`, default 1; new `FOW_SF_LEAF_MOVETIME`, default 500 ms, 0 = no time cap), `tanh(cp/500)` | **SF14 built** (`out/external/stockfish14`, tag `sf_14`, `ARCH=x86-64-bmi2`; reports `Stockfish 14`; network `nn-3475407dc199.nnue` SHA-256 matches the pinned hash). Pinned by `tests/test_leaf_eval_semantics.py`, passing on SF14 and SF19: values are from the perspective player (not the side to move), children are scored from the perspective, mate saturates (> 0.99), two evaluators agree at depth 1 and at depth 5 with no time cap, and a king capture is a terminal ±1 in the Rust expansion. The leaf is a depth-N UCI search; Stockfish's static eval is not used, which matches the paper's depth-11 search. The 500 ms cap makes deeper leaves time-dependent, so depth 11 needs `FOW_SF_LEAF_MOVETIME=0`. Value magnitudes differ by version (a queen up: ~0.96 on SF14, ~0.77 on SF19). | Depth 1 vs 11 (throughput cost unmeasured). The utility formula is underspecified (ZS21 clamp vs tanh(cp/500)). The python-chess fallback path (`FOW_LEAN_UCI=0`) ignores the depth setting. | approximate (K3) |
| Stable tree IDs, snapshot, remap | §C.1 (previous tree and strategy carried over) | `gt_cfr.py:1678-1689` `reset_tree`; `lib.rs:2635` | The tree is reset every move. Carryover modes exist but are off from v1.2. | **Added (not wired into play):** `EqEngine` stable node ids (`stable_ids`, `dense_ids`, never reused) and `tree_generation`; `retain_and_remap(keep, reset_regrets=True)` compacts nodes and infosets, rejects a partial child set, turns a node whose children are all dropped into a leaf, and rebuilds the intern and parent maps; `snapshot(roots, perspective)` copies both players' current strategies and root values. Python: `cfr/tree_store.py` (`TreeStore`, `TreeView`, `IdRemap`, `SearchSnapshot`). Tests (`tests/test_tree_store.py`, mock keep-sets): after retaining one copy of Kuhn from a tree whose second copy shares every infoset, cf passes are bit-identical to a fresh Kuhn tree (and fail without the regret reset); stable ids survive 3 remaps; snapshots do not change under later passes. Open for the M2 gate: the retention policy, warm-start rules (`reset_regrets=False` keeps all state) and wiring into `engine_v2` (Jesus, joint). | implemented, gate pending (M2) |
| Opponent information at roots | §C.1: "At newly-added nodes h, the opponent is assumed to have perfect information" | `lib.rs:2913-2915` (roots get history hash 0 for both sides) | Opponent infosets after the roots depend only on the opponent's observations, so different root worlds can share an opponent infoset. | Probable deviation. Infoset semantics are Jesus's (J1); storage support is Akshat's. | approximate (raise with Jesus) |
| Concurrency: 1 solver + 2 expanders, expanders stopped first | §3.4 | `gt_cfr._concurrent_grow` (`FOW_WORKERS=3`, default 1); `lib.rs` `equilibrium_pass_cf` releases the GIL | Opt-in, and only with `FOW_EQ_PASS=cf\|cf_pruned` and no iterative gadget (v1.6 runs the gadget for ply ≤ 14; those searches stay sequential). Every EqEngine call holds one FIFO ticket lock (a plain lock let the solver starve the expanders). An expander selects under the lock, queries its own Stockfish process without it, then expands and seeds in one locked step, so a pass never sees an unvalued child. In-flight or already-expanded leaves are skipped. Expanders stop `FOW_K4_REFINE_FRAC` (default 0.1, assumed) before the deadline. Tests (`tests/test_k4_concurrency.py`, fake latency evaluator): no duplicate children, valid ids, one parent per node, finite values, normalised strategies; a 10k-expansion run on 2 seeds (~290k nodes) also passes. **Bench** (game 0007 after ply 14, 2 s, cf_pruned, soft KLUSS, no cap): passes 1,963 vs 694 sequential, but expansions 539 vs 635: the expanders often pick the same in-flight leaf (median 187 skipped selections per move) and each expansion waits behind solver passes for the lock twice. | Virtual loss in `select_leaf` (avoid in-flight leaves); finer-grained locking so expansion doesn't queue behind passes; scaling at 32/128/256 roots. Not deterministic; `FOW_WORKERS=1` is. | implemented, not yet faster at expansion (K4) |
| Time budget | App. D: 5 s main loop, excludes belief enumeration | `bots/misty/arena.py` (`--budget`); `cfr/time_manager.py` | v1.6 campaign: 0.5 s; the budget excludes the belief update. | Parity runs use 5 s. | approximate (M5) |

## Performance (K2.3/K2.4)

**Baseline search-loop profile.** v1.6, 0.5 s budget, 500k cap, SF19, first 459 decisions of `m0-baseline-v1.6-b0.5-cap500k-s1-r2`. Timings are `component_ms`, and expansion includes Stockfish.

| Component | Share of search loop |
|---|---|
| Expansion (`expand_seed`) | 65% |
| … of which Stockfish child evaluation (`sf_children`) | 53% |
| Equilibrium passes (`eq_pass`) | 31% |
| Leaf selection | 1.3% |
| KLUSS | 1.0% |

- Medians: 496 iterations, 8.5k tree nodes, 2.5k infosets.
- 355 of 459 decisions searched a downsampled belief.

**Pass cost on real trees.** Measured with `experiments/obscuro/bench_eq_pass.py`: 4 fixture positions, 400 iterations, 32 roots, about 13k nodes and 430 internal nodes per tree, 200 passes per mode.

| Mode | Internal nodes visited per pass | Median pass time |
|---|---|---|
| Legacy full | 792–864 | 318–365 µs |
| `cf` | 792–864 | 304–381 µs |
| `cf` pruned | 519–691 | 162–251 µs |

- The pruned cf pass is 1.45–2.0× faster than the legacy pass.
- The first version of the cf pass deferred regrets in a per-pass `(infoset, action)` hash map and ran 20–55% slower than legacy. Keeping the pending regret in `ActionStats` with a touched-infoset list removed that gap; tests are unchanged.
- Throughput is dominated by Stockfish expansion, not CFR. Pruning can at most recover part of the 31% spent in passes. The paper's 1.07M-node trees imply far cheaper per-node evaluation (K3).

### Counterfactual pass in the live search (K1, 0.5 s, games 0003 and 0007, 227 decisions after ply 14)

Decisions at ply ≤ 14 use v1.6's iterative gadget, which the toggle does not replace.

| Pass (`FOW_EQ_PASS`) | Iterations | Tree nodes | Pass time (ms) | Expansion time (ms) |
|---|---|---|---|---|
| legacy (default) | 909 | 8,131 | 151 | 342 |
| cf | 2,631 | 5,032 | 306 | 183 |
| cf_pruned | 3,040 | 5,305 | 282 | 206 |

The extra iterations do not come from a faster pass: per-pass cost is higher than legacy's sampled pass. Under hard KLUSS fewer iterations expand (see the starvation row), which leaves time for passes. Strength is not measured; use `experiments/obscuro/match.py` with `rosters/eq-pass-ablation.json`.

### Match harness smoke (M5)

- **Runner:** `experiments/obscuro/match.py` plays colour pairs under `referee.run_match` and resumes with `--resume`. It is torch-free; `experiments/evaluate.py` needs torch.
- **Smoke run** `out/obscuro/match/e-smoke-v1.6-mirror-p10-s1`: v1.6 vs v1.6, 0.5 s, cap 500k, 180 s + 2 s, 10 pairs.
  - The first player scored 0.45 (7 W, 4 D, 9 L), 95% interval 0.27–0.63, which includes 0.5.
  - The pair-score SD of 0.28 implies about 124 pairs for ±0.05.
- **Caveat: belief collapse forfeits without a fallback.** In 1 of the 20 games a capped belief became empty after the bot's own move ("P became empty", ply 65), and the bot exited.
  - `arena.py` switches to a fallback only with `--fallback-checkpoint`, a torch policy. The rosters here don't pass one.
  - Earlier notes in this doc saying that live play "falls back" assumed that flag.

### Strength: new v1.6 + `cf_pruned` vs old Misty (M5)

- **Run:** `out/obscuro/match/f-cfpruned-vs-oldmisty-p50-s1000`, roster `experiments/obscuro/rosters/cf-pruned-vs-old-misty.json`.
- **Players:**
  - New: v1.6 with `FOW_EQ_PASS=cf_pruned`.
  - Old: upstream Misty `db06fc7` in `../misty`, which has uncommitted telemetry-only edits.
  - Both play through the same `arena.py` adapter and guard, at 0.5 s/move, belief cap 500k, SF19, and 180 s + 2 s.
  - The old engine has its own Rust build, `out/external/oldmisty/site`.
- **Result over 50 colour pairs (100 games):** new scored **0.55** (50 W, 10 D, 40 L), 95% interval **0.46–0.64**. The interval includes 0.5, so the difference is not significant. It would take about 169 pairs to resolve ±0.05.
- **By colour:** new scored 0.66 as White and 0.44 as Black.
- **Forfeits:** 3 games ended with an empty capped belief (new 2, old 1).
- **Move time from the referee clocks:**

  | Engine | Median s/move | Mean s/move | p95 s/move |
  |---|---|---|---|
  | New | 0.74 | 1.20 | 3.13 |
  | Old | 0.76 | 1.24 | 3.21 |

### Rerun: 200 games, same matchup (M5)

- **Run:** `out/obscuro/match/g-cfpruned-vs-oldmisty-p100-s2000`, 100 colour pairs, seeds 2000–2099. These don't overlap the first run; all settings are as above.
- **Result:** new scored **0.5525** (98 W, 25 D, 77 L), 95% interval **0.487–0.618**.
- **By colour:** 0.60 as White, 0.505 as Black.
- **Forfeits from an empty capped belief:** 5, all but one by old Misty (new 1, old 4).
- **Move time:** median 0.90 s vs 0.89 s, p95 5.14 s vs 5.09 s. Both are slower than in the first run, which suggests more load on the machine during this run; the two engines are equal.
- **Both runs combined (300 games, 150 pairs):** new scored **0.552**, 95% interval **0.498–0.605**. That is borderline significant, the lower bound just under 0.5. Of the ~16 points above an even score, forfeits account for a net 2 (old Misty forfeited 5 times, the new engine 3).

## `obscuro-repro` systems measurements (K1.1, K2.3, M5): December 2026

This section measures Jesus's integrated `obscuro-repro` path (`bots/obscuro_native/arena.py`, `IncrementalChessSession`), not the v1.6 path above.

**Setup**
- Bench: `experiments/obscuro/bench_repro.py`. It replays the 10 fixture games from both sides through the same objects as the native arena; the recorded move is played.
- Engine settings: Stockfish 14 with the pinned network, `material` fallback, 0.5 s budget, 1 search worker, 256 roots.
- Per-phase timings come from new telemetry fields only (`phase_seconds`, evaluator `eval_seconds`, arena `belief_seconds`, `peak_rss_mb`).

**Finding 1: the exact belief was the binding constraint.**
- The pure-Python `ExactStateBelief` took 15 s to go from 1.4k to 30k states, and 235 s for 381k states (game 0000, Black, ply 9).
- From about 3k states, `prepare` exceeded the 0.5 s budget, so the search did 1 iteration per move.
- Every one of the 20 game sides stopped by ply 15.
- Live pilot (3 pairs against old Misty, `out/obscuro/match/h-repro-vs-oldmisty-pilot-p3-s3000`): 3 of 6 games were forfeited on `ResourceLimit` (100k states) at plies 36–56.

**Fixes**
- *Exact Python fast path*: `ExactStateBelief.advance`. The old loop is kept as `advance_reference`. 3.4× faster, with step-by-step differential tests.
- *Native belief*: `fow_rust.CourseStateBelief` with the wrapper `NativeStateBelief`, now the default backend.
  - It reproduces the referee and python-chess semantics that the Python keys depend on, including the ep square after every double push and python-chess castling letters.
  - Tests check every state, private history and root sample for equality with the Python belief, and check the referee primitives against python-chess on 80 random 300-ply games.

| States after the update (game 0000, Black) | Python | Native |
|---|---|---|
| 1.4k → 30k (ply 7) | 51 s (15 s fast path) | 0.02 s |
| 22.7k → 381k (ply 9) | 235 s (fast path) | 0.26 s |
| 680k → 7.5M (ply 15) | — | 7.7 s, 8 GB RSS |

Native costs about 1 KB per state, so a 1M-state limit costs about 1.2 GB and under 1 s per update.

**Corpus bench, native belief** (`out/obscuro/bench_repro/p2-native-*`)

| Limit | Decisions | Stops (`ResourceLimit` / other) | Median stop ply | Median belief / prepare / search s | Median iterations |
|---|---|---|---|---|---|
| Python, 100k | 99 | 17 / 3 | 10 | 1.27 / 0.34 / 0.15 | 2 |
| Native, 100k | 70 | 14 / 6 | 10 | 0.002 / 0.28 / 0.22 | 4 |
| Native, 1M | 196 | 16 / 3 | 15 | 0.008 / 0.36 / 0.15 | 2 |

- **Exact support is large on these fixture games:** 7–10M states in the early middlegame. No practical limit covers it. In live play against old Misty the beliefs stayed smaller (the 100k limit bound only at plies 36–56).
- **Next bottleneck: `prepare`.** Median 0.28–0.36 s, mostly 256 single Stockfish root evaluations (median evaluator time 0.15–0.20 s per decision). At a 0.5 s budget that leaves 2–4 solver iterations; at the paper's 5 s it is minor.
- **Crash for Jesus (`UndefinedBlueprintValue`):** "Opponent root has zero counterfactual reach" (`analysis/obscuro_partial.py:318`) fires at White's second decision in 1–6 of 10 White replays per run. The count varies because the first search is timing-dependent. It happens when the recorded opponent move lands in a root the previous blueprint gave zero counterfactual reach, the zero-CF root case his runbook lists as unsupported. In live play it would crash the bot.

**Evaluator: lean UCI client.**
- `ChessEvaluator` now uses Misty's lean UCI client instead of python-chess's asyncio engine. The client gained `id` and `configure()`.
- Values are identical over the same ordered single and MultiPV query sequence: new test in `vendor/misty/tests/test_leaf_eval_semantics.py`, passing on SF14 and SF19.
- A single depth-1 evaluation drops from 1.18 ms to 0.36 ms, so the 256 root evaluations per decision fall from about 0.40 s to 0.17 s.

**Search-loop profile** (game 0000 Black first decision, 3 s budget, 1 worker): 33 iterations, about 48 ms each without the profiler.

| Share of the loop | What |
|---|---|
| ~45% expansion | `ChessExpander` builds ~21 children per expansion in Python chess (`_advance_history`: FEN parse, both observations, outcome). Stockfish MultiPV is only ~7 ms. |
| ~30% selection and snapshots | Exact `fractions.Fraction` arithmetic in `_conditional`, `freeze_blueprint` and the gadget rebind: 311k Fraction operations in 33 iterations. |
| ~25% solver | The native frozen pass is ~7 ms; the rest is rebinding Python snapshots. |

- **Remaining cost is outside the belief and evaluator.** Pure Python chess and exact rationals in the growing search cost two to three orders of magnitude of throughput relative to the paper (about 1M nodes in 5 s).
- **Options:**
  - *Native child construction:* the Rust referee core above can build children and observations natively, about 2× per iteration.
  - *Floats and a native growing search:* moving the loop to floating point in a native implementation is a design decision with Jesus, since it replaces his exact-rational reference arithmetic on the live path.

## Jesus (J1–J4)

To be filled by Jesus: KLUSS, persistent blueprint, gifts and gadgets, purification.

## Open questions for joint review

1. Opponent perfect information at new roots (row above). This needs a history definition from J1 before storage changes.
2. Regret-seed overwrite at shared infosets. Is "first strategy" per infoset or per node?
3. The read-out iterate: `last_strategy` or the predicted strategy. §C.7 says "last iterate".
4. Hard KLUSS starves expansion after the opening (~98% of iterations select no leaf). Soft KLUSS fixes that but changes the subgame scope. Which scope should expansion use?
5. PUCT's N(I,a): equilibrium-pass visits (current) or selection visits?

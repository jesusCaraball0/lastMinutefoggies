# Obscuro optimizations: from 1.3k to 1.5M nodes, and fast under gVisor

This is the master list of every performance change made to our Obscuro
reimplementation, in the order they landed. For each one it says what changed,
why it helps, how to replicate it, and what the benchmark showed before and
after.

The short version:

| Stage | Nodes per 5 s move | Where measured |
| --- | ---: | --- |
| Starting point (Python search, exact rationals) | 1,369 | game3 replay, Linux 4 vCPU |
| After Python fixes 1–14 | 31,849 | same |
| Rust search tree + native carryover + fast pass | 408,118 | same |
| v4: 0.5 KB nodes, 1.5M cap, faster solver (unloaded Mac) | 1.0–1.5M (cap) | arena replays, Mac |
| v5 (expander feeding, faster carryover) | 0.97–1.21M | arena replays, Mac |
| v6 under gVisor, 2 CPUs | 342k → 408k | gVisor container |
| v7/v8 under gVisor, 2 CPUs (in-process Stockfish, CPU-counter clock) | 834k | gVisor container |
| Paper (Appendix D) | 1,070,552 | 6-core i5 desktop |

The numbers come from three different benchmarks on three different machines
(described below). Compare rows within one benchmark; don't multiply speedups
across benchmarks.

Primary sources: `docs/obscuro_performance_20261204.md` (the detailed log),
`docs/obscuro_akshat_results.md` (native belief), `docs/OBSCURO_SUBMISSION.md`
(tournament driver and build) and the commit messages cited for each item.

---

## 0. How performance was measured

There are three benchmarks. Each item below says which one it used.

**A. game3 replay bench (Linux container, 4 vCPU).**
`experiments/obscuro_perf/bench.py` replays a 20-ply game (White seed 54 vs
uniform random seed 104, 10 White decisions) with the paper configuration:
5 s search, 256-root target, 1 solver + 2 expanders, Stockfish 14 depth-1
MultiPV with the pinned network, exact belief. The recorded game move is always
played, so every version searches the same positions; when the engine's choice
differs, the carried blueprint is reset. Raw per-decision JSON goes to
`experiments/obscuro_perf/results/<label>.json`. "256" columns are decisions
whose belief had at least 256 states. Run-to-run noise is about ±10%.

**B. Arena-position replays (Apple Silicon Mac, 10 cores, idle).** The first
16 decisions of two real arena games, `ka7kyuzz` (we are Black) and `u681cfcy`
(we are White), replaying the real observations through the same search with a
5 s budget, 256 roots, 1 solver + 2 expanders, strict SF14 and the native
belief. Two runs of the same code differ by about 5% in nodes.

**C. gVisor container (Docker on the Mac, 2 CPUs, 4 GB).** `python:3.14-slim`
plus compilers and Rust 1.85, the submission ZIP built inside it
(`SF_ARCH=armv8`), run under Google's gVisor runtime (`runsc`
release-20261130, systrap platform) to mimic the arena sandbox. Workload: the
first 10 Black decisions of `ka7kyuzz`. For v7, configurations were toggled by
environment variable inside one bundle and run interleaved; reported numbers
are the mean of the three quietest rounds.

**Strength checks** were full 180+2 games through `referee.py` with the
tournament driver, 2 games at a time on the Mac (or 1 at a time in gVisor).

---

## Phase 1: Python search hot path (1,369 → 31,849 nodes)

Benchmark A. Starting point: Jesus's local working copy (commit `96d895b`),
where the search loop was Python built around a native PCFR+ solver pass, with
exact `fractions.Fraction` bookkeeping on every iteration.

| Step | Nodes (all) | Nodes (256) | Solver iters (all) | Iters (256) | Expansions (256) | Max depth (256) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 1,369 | 1,249 | 205 | 62 | 22.8 | 2.2 |
| Fix 1 | 2,851 | 2,682 | 2,570 | 967 | 58.6 | 2.4 |
| Fix 2 | 4,565 | 4,320 | 1,914 | 722 | 103.4 | 2.6 |
| Fix 3 | 5,088 | 4,801 | 1,232 | 642 | 115.4 | 2.8 |
| Fix 4 | 5,893 | 5,620 | 891 | 396 | 139.4 | 4.0 |
| Fix 5 | 6,206 | 6,259 | 905 | 595 | 154.8 | 3.4 |
| Fix 6 | 7,277 | 7,235 | 845 | 560 | 181.6 | 4.0 |
| Fix 7 (+ leaf-value bug fix) | 10,266 | 10,138 | 860 | 503 | 268.6 | 7.2 |
| Fix 8a | 10,859 | 10,586 | 846 | 521 | 284.2 | 6.2 |
| Fix 8 | 9,723 | 9,367 | 839 | 498 | 250.6 | 6.6 |
| Fix 9 | 14,042 | 14,173 | 970 | 664 | 378.4 | 6.4 |
| Fix 10 | 19,108 | 19,286 | 1,233 | 925 | 515.6 | 6.8 |
| Fix 11a | 18,434 | 17,609 | 1,125 | 853 | 474.8 | 6.8 |
| Fix 11b | 18,953 | 18,592 | 1,259 | 891 | 500.4 | 6.6 |
| Merge with native belief | 18,421 | 17,947 | 1,246 | 881 | 483.4 | 6.8 |
| Fix 13 | 29,344 | 27,787 | 711 | 333 | 752.6 | 7.8 |
| Fix 14 | 31,849 | 30,660 | 761 | 372 | 818.2 | 8.0 |

### Fix 1: float hot path, exact receipt only at commit (`8f3d4eb`)
1,369 → 2,851 nodes (2.1x), 205 → 2,570 solver iterations (12x).

- **What:** the live loop used to rebuild an exact-rational snapshot,
  re-fingerprint the whole continuation and validate a full `Fraction` policy on
  every solver iteration and every expansion selection. Now the solver pass,
  root blend, `_mark_seen`, `_conditional` and selection read float state from
  the native engine, cached until the next pass or publication.
- **Why it helps:** exact rationals were the dominant cost, and they were only
  needed for the final, audited decision.
- **How:** each iteration records only the root infoset's support set and
  elapsed time (all that C.8 stability needs). At commit, build one exact
  snapshot and one validated controller step from the final native state;
  `commit_recorded` applies the same purification rules as `commit_last` (top
  action, stable actions after half the budget, at most 3 under Maxmargin, mass
  to top, exact rational sampling). Algorithm unchanged; 88 focused tests pass.

### Fix 2: one-parse child construction (`d09fec6`)
2,851 → 4,565 nodes.

- **What:** `ChessExpander` called `_advance_history` per child, which re-parsed
  the parent FEN, regenerated its moves and parsed each child FEN about four
  times.
- **How:** `_child_histories` parses the parent once, pushes each move on a
  copy, and reuses the belief module's verified bitboard observation and
  placement helpers.
- **Correctness:** `analysis/test_obscuro_perf_equivalence.py` checks >5,000
  children over 24 random playouts (both colours): id, FEN, both private
  histories, repetition keys and outcome equal the reference.

### Fix 3: release the GIL during native solver passes (`d09fec6`)
4,565 → 5,088 nodes.

- **What/how:** `equilibrium_pass_frozen` now wraps its work in `py.detach`
  (pyo3), like `equilibrium_pass_cf` already did.
- **Why:** expanders can build and evaluate children while the solver pass runs,
  instead of waiting for the GIL.

### Fix 4: lean UCI client for Stockfish 14 (`d09fec6`, `d8d25b0`)
5,088 → 5,893 nodes. Single depth-1 query 1.18 ms → 0.36 ms (3.2x); 256 root
evaluations per decision 0.40 s → 0.17 s.

- **What:** `ChessEvaluator` went through python-chess's asyncio engine with full
  PV parsing. It now uses Misty's `_FaithfulUCIClient`, which sends the
  byte-identical command stream.
- **How:** the lean client gained `id name` (for the SF14 identity check) and
  `configure()` (to pin `EvalFile`).
- **Correctness:** 800 MultiPV parent evaluations along 20 random games gave
  identical results from both clients; a parity test was added to
  `vendor/misty/tests/test_leaf_eval_semantics.py`.

### Fix 5: vectorized root optimizers, incremental New marking (`796dbfa`)
5,893 → 6,206 nodes (256-root iterations 396 → 595).

- **What:** the 256 Resolve (exit/play) PRM+ minimizers and the Maxmargin PRM+
  became one numpy-vectorized object (`_VectorRootRMs`). Figure 11's New flag
  (`_mark_seen`) walks each New node up to its root instead of traversing the
  whole tree twice per iteration.
- **Correctness:** vectorized RM matches `_PredictiveRM` to 1e-12 over 300 random
  iterations; New marking matches the full traversal at every pass of 40
  solver/expansion rounds, both colours.

### Fix 6: evaluate only nonterminal children; trusted histories (`796dbfa`)
6,206 → 7,277 nodes. Per-expansion worker time ~70 ms → ~30 ms.

- **What:** `ChessEvaluator.children` re-pushed every child and recomputed
  outcomes and repetition keys the expander already had. The new `children_for`
  takes the expander's nonterminal children directly. Child histories are
  appended through a trusted constructor (no re-check of earlier events), and
  child FENs are assembled from the already computed placement.
- **Why:** raw SF14 MultiPV depth 1 costs ~0.6 ms; the other ~69 ms was Python.

### Fix 7: native conditional values, and a leaf-value bug fix (`69a0c41`)
7,277 → 10,266 nodes; max depth 4.0 → 7.2.

- **Bug:** `NativeGrowingSearch` called
  `engine.add_node(to_move, is_terminal, leaf_value, terminal_val, infoset)` with
  the last two values swapped for nonterminal nodes. **The native PCFR+ solver saw
  every unexpanded leaf as 0** and learned only from king captures. The Python
  audit layer read correct values, which hid it. A regression test now checks
  native leaf values against the evaluator. After the fix, decisions mix
  Resolve and Maxmargin (before, every move was Resolve).
- **Optimization:** the frozen native pass now accumulates each own infoset's
  counterfactual-reach-weighted child values and stores u(x,y|I,a) for C.4's
  Q-bar. Selection reads it along the sampled path instead of re-running a
  full-tree Python traversal after every pass. Falls back to the exact Python
  computation when an infoset has no native value yet. Checked against Python
  to 1e-9.

### Fix 8: bulk UCI reads, trusted pass, undo-log publication (`ce8c4e7`) — neutral
10,266 → 9,723–10,859 nodes (within ±10% noise).

- Unbuffered chunked stdout reads for SF14 (8a); a trusted native pass that skips
  per-pass ownership revalidation (checked pass still every 64th iteration);
  publication records an undo log instead of copying identity dicts.
- Kept, but its value was the profile: each expansion spent ~37 ms in
  `ChessExpander` (7 ms in SF14), 11 ms in `publish_expansion` under the lock,
  2.5 ms waiting for the lock. The limit was Python per-node work and the GIL,
  which pointed at moving expansion to Rust.

### Fix 9: Rust child generation, incremental infoset hash, audits off live (`211bf5c`)
9,723 → 14,042 nodes (+37–45%).

- **Rust children:** `fow_rust.obscuro_children(fen)` computes, in one native call
  per expansion, each FoW child's move, python-chess `push` result, child FEN,
  referee position key, both observation strings and the repetition-independent
  part of `referee.outcome`. Checked field by field against python-chess and
  `referee.observation`; an ad hoc run compared 358,742 children with no
  difference.
- **Incremental infoset IDs:** the ID is `sha256` of the private-history JSON.
  Keep the parent's hash state and feed only the new event. Byte-identical.
- **Audit checks off in live play:** replay/revalidation, perfect-recall and
  ancestor separation checks stay on in all tests (`strict=True`) and with
  `OBSCURO_STRICT_AUDIT=1`.

### Fix 10: parent-grouped New marking, direct event JSON (`87ddbbf`)
14,042 → 19,108 nodes (+36%).

- **Why:** New nodes under zero-probability opponent actions stay New, and every
  pass re-walked each (~1,600 nodes, 1.3 s per decision).
- **How:** index the New set by parent; one memoized reachability check per
  parent plus a cheap per-edge test per child. Event JSON for the hash is
  formatted directly when no escaping is needed (byte-identical).

### Fix 11: trusted snapshots, memoized float evaluation (`93d1cdb`) — turn overhead
Nodes unchanged within noise. Time per 5 s decision 7.45 s → 6.12 s;
post-search 2.4 s → 1.1 s; next-turn setup 1.3–2.2 s → 0.5–1.0 s.

- Snapshots built in a `trusted_build()` context skip re-validating invariants.
- `evaluate_partial` is memoized per immutable profile and runs in floats for
  trusted snapshots, with each infoset normalizer summed exactly so chance sums
  are exactly 1 (a first float-normalizer version hit a 1 ± 1 ulp rejection).
- Trusted snapshots get per-object fingerprints instead of hashing the tree.
- Test: every node value, reach, CFV and conditional value matches the exact
  evaluator to 1e-9.

### Fix 12: zero-reach crash fallback — robustness
When the opponent reaches an infoset with zero counterfactual reach under the
previous profile, `_prepare` catches `UndefinedBlueprintValue` and builds that
turn from fresh C.1 roots instead of forfeiting. Not a speedup.

### Native belief (Akshat, `e5b3801`, `8036cbb`, merged in `def67f9`)
Not visible in the node bench (game3 beliefs are at most 3,117 states), but it
removed the belief update as a hard stop.

| Update (game 0000, Black) | Python | Python fast path | Native Rust |
| --- | ---: | ---: | ---: |
| 1.4k → 30k states | 51 s | 15 s | 0.02 s |
| 22.7k → 381k states | — | 235 s | 0.26 s |
| 680k → 7.5M states | — | — | 7.7 s, 8 GB RSS |

- **Python fast path:** parse each parent once, filter children by our
  observation before building histories, build each surviving history once,
  skip `__post_init__` revalidation. 3.4x.
- **Native:** `fow_rust.CourseStateBelief` ports `ExactStateBelief.advance` with
  the referee and python-chess semantics the keys depend on (ep square after
  every double push, castling letters, repetition). Records are materialized
  only for sampled roots. About 1 KB per state (measured 1,087–1,135 B as RSS).
- **Correctness:** lockstep equality of every state, history and root sample
  with the Python belief; referee primitives vs python-chess on 80 random
  300-ply games.

### Fix 13: solver thread owns the tree (`c8eafe1`)
18,421 → 29,344 nodes (+55%); solver iterations 1,246 → 711.

- **Why:** the two expanders spent about half their time waiting on the shared
  tree lock, which the solver held for each 1.3 ms pass.
- **How:** only the solver thread touches the tree. After each pass it publishes
  finished expansions and queues new selections (at most 4 outstanding);
  expanders only build and evaluate children from immutable records.
- **Trade-off:** publication (~1.7 ms) and selection (~0.9 ms) now run on the
  solver thread, so iterations fall. `OBSCURO_SHARED_LOCK_WORKERS=1` restores
  the old scheduling.

### Fix 14: cheaper selection and publication (`4b75350`)
29,344 → 31,849 nodes (+8%), +7% iterations.

- Selection reuses cached root-group keys and float root chance instead of
  rebuilding 256-entry dicts; publication converts each child value to float
  once; the exact `policy_at` copy is skipped when not strict; per-iteration root
  support reads one infoset's float policy.
- GIL switch interval probe (1 ms, 0.5 ms vs 5 ms default): within noise, default
  kept.

---

## Phase 2: the Rust search tree (31,849 → 408,118 nodes)

Benchmark A. This is the single biggest jump (about 11x) and it came from
moving the whole growing tree and search loop into Rust
(`vendor/misty/fow_rust/src/obscuro_tree.rs`).

| Step | Nodes (all) | Nodes (256) | Solver iters | Expansions (256) | Max depth (256) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fix 14 (Python search) | 31,849 | 30,660 | 761 | 818 | 8.0 |
| Rust tree, no carryover | 361,474 | 355,823 | 975 | 9,979 | 11.8 |
| + native carryover (default) | 385,687 | 364,674 | 695 | 9,330 | 11.2 |
| + dense-scratch compact solver pass | 408,118 | 378,910 | 1,187 | 9,990 | 10.4 |

### Phase 1 of the port: native SF14 evaluator (`840e79f`)
`fow_rust.ObscuroSfEvaluator` mirrors `ChessEvaluator.children_for` / `__call__`
on the lean UCI client: same command stream (so SF14's hash table evolves
identically), same score parse, tanh(cp/600) with mate mapping, the FoW
castling-child re-query, material fallback and caches. python-chess
`Board.is_valid()` was ported too. Checks: identical values on 11,402 children
from 400 random FoW positions; identical validity on 1,058,417 positions.

### Phases 2–3: native growing tree and threaded loop (`ff3b0f0`, `caf7e40`)
31.8k → 361k nodes.

- **What:** `fow_rust.ObscuroTree` holds the tree and runs the whole search. The
  calling thread is the solver (GIL released); two threads expand leaves, each
  with its own SF14 process. Expansion with referee rules and sha256 infoset IDs,
  publication with the same interning order and regret seed, New marking, the
  Figure 10 step (checked pass every 64th iteration), root Resolve/Maxmargin
  PRM+, and C.4 selection drawing from CPython's Mersenne Twister so it matches
  Python.
- **Promotion** skips the engine's O(nodes) whole-tree consistency scan; the
  tree checks action-set consistency per infoset itself.
- **Adaptive queue:** outstanding selections adapt to pass time / expansion time
  (4 to 64).
- **Native commit (`caf7e40`):** the decision is made natively (exact final root
  policy, recorded supports and pmax through the shared `obscuro_commit.purify`;
  previous value from native frontier values). Post-search time 27–37 s → 0.03 s.
  `OBSCURO_NATIVE_AUDIT=1` replays everything into Python for the audited path.
- **Correctness (`2482e46`, `analysis/test_obscuro_native_tree.py`):** referee
  oracle on >1,000 expansions; independent best-response gap on a frozen
  10,500-node tree (0.019 after 10 iterations, 0.003 after 1,200); threaded
  search invariants on a 200k-node search; lockstep cross-check against the
  Python search (values within 1e-9, identical New sets, all 120 selections).

### Native carryover (`3a1b200`, `f176f1e`)
361k → 386k nodes. Setup with up to 262k retained nodes 5–33 s (Python) →
0.05–0.66 s.

- **How:** `ObscuroTree.retain` computes on the old tree, under its final profile:
  our current histories, the k=2 knowledge set and descendants, complete opponent
  root groups with conditional values minus reach gifts (C.3), within-J chance
  and sequence reach. Python only samples the C.1 roots and computes alpha;
  `ObscuroTree.next_turn` copies the retained subtrees into a fresh engine with
  regrets seeded from the old profile.
- **Side effect:** big retained trees make each pass slower (iterations fall to
  120–280 at 400–490k nodes), which motivated the next item.

### Dense-scratch compact solver pass (`7d67e25`)
386k → 408k nodes; iterations 695 → 1,187; step time on a 443k-node tree
47.8 ms → 29.6 ms (~1.6x).

- **How:** trusted passes run the same arithmetic in the same order over a compact
  24-byte copy of the engine nodes (kept in sync on growth and promotion), with
  per-pass contributions in vectors indexed by infoset and each infoset's frozen
  strategy computed once per pass. The checked pass stays the engine's.
- **Correctness:** two searches in lockstep, one per pass implementation, must give
  bit-identical root values, optimizer state and selections over 150 iterations.

---

## Phase 3: arena builds v2–v4 (memory, node cap, solver)

After v1 went to the arena, profiling on the arena games' own positions
(benchmark B) showed the Rust tree at 540–655k nodes per move on the Mac, max
depth ~12, but **~2 KB per node**, so the 4 GiB arena limit forced a 400k node
cap.

### Arena profile and per-move telemetry (`9f465ef`, `ab66950`)
- One stderr line per move (nodes, expansions, passes, depth, belief seconds,
  RSS) so arena private logs show real throughput. This is what later revealed
  the arena ran at ~117k nodes per move.
- Finding: Stockfish was cheap locally (0.16 ms per depth-1 MultiPV call, 7 µs
  pipe round trip). The serial resource was the solver thread, which ran every
  pass and also selected/published every expansion, capped at 64 queued per pass.
  Expanders sat idle 50–70% of the time.

### Expansion queue cap 64 → 256 (`9f465ef`, shipped in v2 `ab66950`)
Same 16 Black decisions: cap 64 gave 644k nodes / 15.2k expansions / depth 12.0;
cap 256 gave **1.01M nodes** / 23.1k expansions / depth 12.6 (duplicate
selections 106 → 371).

- **How:** `OBSCURO_MAX_INFLIGHT` sets how many selections may be outstanding.
- **Strength caveat:** a 24-game check favoured 256 (13–0–11), but the later
  60-game consecutive-version match had v1 (cap 64) beating v2 13.5–6.5
  (+127 Elo, 95% range −21 to +347). Selections within one pass use staler
  statistics. This item was later superseded by expander feeding (v5).

### Bounded belief steps (v2, `ab66950`) — robustness
A sampled belief's exact replay could run unbounded (a test game lost on time at
ply 39). Belief steps got a deadline; on overrun the belief is re-derived from
the anchor with subsampling, and if that fails search is disabled for the game
instead of forfeiting.

### Node memory 2.1 KB → 0.7 KB (v3, `2132790`)
Measured with `ObscuroTree.memory_report(engine)` after 5 s searches at 400k
nodes, Black's first four moves of a local v2 game:

| Category | Before | After |
| --- | ---: | ---: |
| Publication log (only read by audit replay) | 286–300 MB | 0 |
| Leaf records (FEN, two SHA-256 states, repetition chain) | 200 MB | 8 MB |
| Infoset strings (three copies plus an undrained list) | 75–90 MB | 30–45 MB |
| Nodes, engine nodes, pass scratch, regrets | ~250 MB | ~250 MB |
| **Per node** | **2.0–2.2 KB** | **0.63–0.74 KB** |

Peak RSS over the same four moves 1.88 GB → 0.87 GB. None of this changes the
search.

- **Optional log:** `set_keep_log(False)` stops the publication log and
  `added_infosets` unless `OBSCURO_NATIVE_AUDIT=1`.
- **Infoset strings once:** one table with a 64-bit hash index (collisions fall
  back to a string map); interning keyed by `(player, id)`.
- **Leaves store no record:** a leaf's record is derived from its expanded parent
  and slot (`derive`) when needed; `test_threaded_search` checks derived records
  against Python's.
- **Result:** node cap 400k → 800k; the 800k build beat v2 6–4 in 10 games at
  180+2. With the cap lifted, the Mac reached 0.9–1.1M nodes per move.

### In-pass New marking (v4, `623c71c`)
25–40% more solver iterations per move.

- **Why:** `mark_seen` took 25–35% of solver time, rebuilding two hash maps and
  walking a path for every New group each pass.
- **How:** during `search`, the fast pass clears the New flag of every node it
  enters with cf > 0 (the same rule: every edge from a weighted root is passable
  for the traverser). An engine-node index maps each flag back to its tree node.
  Checked passes and `step()` outside `search` still call `mark_seen`. A
  temporary cross-check over 8 searches found no difference.
- **Also:** zero-weight roots skip zero-probability branches in the scratch copy
  (same value, less work).

### Node memory 0.7 KB → 0.5 KB, node cap 1.5M (v4, `623c71c`)
- Pass buffers freed after each search; `EqNode.pos` boxed (168 B → 120 B); node
  arrays reserved at the cap instead of doubling past it.
- Two full 180+2 games at a 1.5M cap peaked at 1.4–1.9 GB RSS with beliefs up to
  379k states, so the tournament cap became **1.5M nodes**. Unloaded on the Mac,
  moves reached 1–1.5M nodes.

### Carryover setup without board parsing (v4, `623c71c`)
Worst setup 4.8 s → under 1 s.

- `relevant_positions` no longer parses a board (a record's last position is its
  own key; the halfmove clock comes from the FEN), and exact root weights are
  computed once per row instead of four times.

### Belief rescue at the cap (v3/v4) — robustness
Three recorded stalls: exact replay took 20 s, 262 s and >186 s; the old 20k
resample failed on all three; resampling at the belief cap recovered two in
2–20 s. The driver uses it for up to 60 s, at most a third of the clock.

### Strength result for v1–v4
60 games at 180+2, three at a time on the Mac: v1–v2 13.5–6.5, v2–v3 8–12,
v3–v4 8–12. Net v4 ≈ v1. Two reasons: v3's wins/losses were mostly its belief
stalls (7 games, all lost), and under that load every version ran at ~400k nodes,
so the larger cap rarely mattered (v4 reached 1M on 2% of moves). **Throughput,
not memory, was now the limit.**

---

## Phase 4: v5 speed items

Benchmark B, 1.5M cap, queue cap 256.

| Mean per decision | Black before | Black v5 | White before | White v5 |
| --- | ---: | ---: | ---: | ---: |
| Nodes | 1,086k | 1,212k | 762k | 966k |
| Expansions | 26.5k | 30.1k | 18.9k | 23.7k |
| Expander busy, s of 9 | 6.7 | 7.8 | 8.0 | 8.7 |
| Solver iterations | 1,165 | 1,326 | 1,618 | 1,633 |
| Carryover setup, s (max) | 0.48 (3.6) | 0.19 (0.8) | 0.06 (0.12) | 0.05 (0.11) |

### Expander feeding between half passes (`09f92a1`)
Expanders 76–88% → 96–98% busy; +9.5% / +6% expansions, +12% / +4% nodes.

- **How:** the solver hands out work after each player's half pass instead of
  after both, with 1.5x slack per expander. New `sf_seconds` telemetry showed
  72–75% of expander time is inside Stockfish.
- **Why not full expander self-selection (paper design):** once expanders are
  98% busy, letting them select their own leaves can't add throughput here.

### Allocation-free solver passes (`95d7ac5`) — no measurable gain
Child values and strategies on a reused stack, strategies written in place, no
per-pass table over all infosets, root weights once per iteration. Bitwise
tests pass, but the pass is bound by memory access (50–65 ns per node visited).
Iterations still fall to 100–300 per move when a 1.5M tree is carried.

### Faster carryover setup (`95d7ac5`)
Black mean 0.48 s → 0.19 s (max 3.6 s → 0.8 s), identical results.

- `carry_root_specs` computes chance weights, alternates and C.3 alphas in exact
  integer arithmetic (every input is a binary float), giving the same floats as
  the old `Fraction` construction (kept as `carry_root_specs_reference`;
  `OBSCURO_CARRY_CHECK=1` compares them live).
- `next_turn` remaps infoset ids once per old id and generates each parent's
  children once (3x faster); `retain` builds opponent infoset members only for
  retained groups.

### 1 vs 2 expanders at 2 CPUs (`abbf0e5`)
Benchmark C without gVisor: 2 expanders gave 813k nodes / 19.5k expansions /
1,116 iterations; 1 expander gave 653k / 15.6k / 2,162. Two stay the default
(paper configuration, +25% expansions). Key finding: 2 CPUs alone cost little;
the arena's ~117k nodes per move (v2 arena log) came from slower cores plus the
gVisor sandbox.

### Strength result
v5 vs v4, 20 games at 180+2: 10–10. A 10–15% speed gain is too small to show in
20 games; no regression.

### Tried and reverted: time-capped belief steps
Sizing belief steps to ~1 s made the slowest 10% of steps faster (>0.26 s →
>0.05 s) but raised mid-game belief breakdowns from 4 to 7 of 20 sides. Not
shipped.

---

## Phase 5: making it fast under gVisor (v6–v8)

The arena runs bots in gVisor, where every system call (pipe I/O, thread
wake-ups, clock reads) traps into the sandbox kernel. Benchmark C, first 10
Black decisions of `ka7kyuzz`.

| Build | Nodes/move | Expansions | Solver iters | Stockfish ms/expansion |
| --- | ---: | ---: | ---: | ---: |
| v5, no gVisor | 813k | 19.5k | 1,116 | 0.33 |
| v5, gVisor | 342k | 9.4k | — | 0.79 |
| + one pipe write per query, fixed MultiPV 500 | 377k | 9.7k | — | 0.77 |
| + Stockfish clock patch (v6) | 377k–410k | 9.9k–10.6k | 2,070 | 0.69–0.74 |
| + in-process Stockfish | 806k | 20.3k | 1,040 | 0.26 |
| + CPU-counter clock (v7/v8) | **834k** | **20.4k** | **1,290** | 0.26 |
| v7, same container without gVisor | 777k | 20.4k | 1,290 | 0.28 |

(The v6 row was measured twice: 377k in the v6 session and 410k as the v7
session's baseline. Both are shown.)

### One pipe write per query, fixed MultiPV (v6, `2e7f352`)
0.79 → 0.77 ms per Stockfish call; 342k → 377k nodes (small).

- Write `setoption`/`position`/`go` as one buffer instead of several `write`
  calls, and set MultiPV once to a fixed 500 (covers every legal move) instead of
  re-sending it per query. Fewer syscalls per query.

### Stockfish clock-read patch at depth 1 (v6, `2e7f352`)
Raw MultiPV depth-1 query under gVisor 1.33 ms → 0.39 ms (3.4x; 0.34 ms without
gVisor either way). In the full search the gain was small because both CPUs
were already saturated.

- **Why:** Stockfish 14 reads the clock once per root move to decide whether to
  print `currmove` progress after 3 s. MultiPV over ~29 moves means ~29 clock
  reads per query, each a trapped syscall.
- **How:** `make_submission.py` applies `SF_PATCHES` to `search.cpp`:
  - `if (rootNode && thisThread == Threads.main() && Time.elapsed() > 3000)` →
    add `depth > 1 &&`
  - `(Threads.stop || pvIdx + 1 == multiPV || Time.elapsed() > 3000))` →
    `(rootDepth > 1 && Time.elapsed() > 3000)`
- **Correctness:** UCI output on 600 positions identical apart from `time`/`nps`.

### Belief repair (v6, `82c7973`) — robustness
Mid-game breakdowns 4/20 sides → 0/20 on the 10 biggest-belief games; slowest
belief step 60 s → 5 s.

- **Why:** in a failing game the exact replay from a 29k-state anchor over
  37 plies didn't finish in 600 s, so no time cap could save it.
- **How:** exact replay gets 2 s (`OBSCURO_EXACT_RECOVERY_SECONDS`), sampled
  re-derivation 2 s (`OBSCURO_REDERIVE_SECONDS`); if both fail,
  `CourseStateBelief.repair` edits the kept states' successors to match the
  current observation (visible squares as observed, hidden opponent pieces moved
  or swapped to fit) and makes them a new root. `OBSCURO_BELIEF_REPAIR=0` turns
  it off.

### In-process Stockfish (v7, `5a72784`; loader fix v8, `619fdc3`)
Under gVisor: 410k → 806k nodes, 10.6k → 20.3k expansions; Stockfish
0.69 → 0.26 ms per expansion. After this, gVisor no longer costs measurable
throughput.

- **Why:** each expansion was a pipe round trip to a separate Stockfish process:
  writes, reads and cross-process wake-ups, all trapped syscalls under gVisor.
- **How:**
  1. Build Stockfish 14's own objects into `libsf.so` with
     `bots/obscuro_native/stockfish_lib/sf_api.cpp`, which exposes C functions:
     `sf_init(evalfile, hash_mb, argv0)` (the UCI init sequence, `std::cout`
     redirected to a null buffer), `sf_newgame()` (= `ucinewgame`) and
     `sf_go(fen, multipv, depth, out, cap)`, which runs the same search as
     `position fen` + `go depth` and returns the final `info` lines UCI would
     have printed, so the existing parser is reused unchanged.
  2. Patch `thread.h`/`thread.cpp` (`SF_LIB_PATCHES`) with an `InlineSearch`
     flag so `ThreadPool::start_thinking` calls `main()->search()` on the
     caller's thread instead of waking Stockfish's own thread.
  3. Stockfish keeps its engine in globals, so one process can hold only one
     engine. Each expander loads a **private copy** of the library with
     `RTLD_LOCAL`, and every object is compiled with hidden visibility so each
     copy binds only to its own globals (`vendor/misty/fow_rust/src/obscuro_sf.rs`).
  4. The network is read from `bin/` (`NNUE_EMBEDDING_OFF`).
- **v8 loader fix:** the server's `/tmp` is mounted noexec, so copies made there
  failed with "failed to map segment from shared object" and the v7 build was
  rejected. `build.sh` now makes `bin/libsf-<k>.so` per engine at build time; the
  loader falls back to a copy beside the library, then the temp dir, then the UCI
  process with a warning. Verified with a noexec `/tmp` and a read-only bundle.
- **Correctness:** identical results to the UCI binary on 600 positions (MultiPV
  500 and 1); `build.sh` checks one position against UCI on the server.
  `OBSCURO_SF_INPROC=0` keeps the UCI process.
- **Costs:** 1-core build 63 s → 73 s (Stockfish objects linked twice); memory
  guards raised 0.3 GB (2.6/3.2 → 2.9/3.5 GiB) because the ~0.1 GB per engine now
  counts in our own RSS. Total footprint unchanged.

### Syscall-free clock (v7, `5a72784`)
806k → 834k nodes; expansions unchanged; solver iterations 1,040 → 1,290 (+24%).

- **Why:** the tree and evaluator read the clock several times per expansion
  (deadlines, expander pacing, telemetry); each read can be a trapped syscall.
- **How:** `vendor/misty/fow_rust/src/fastclock.rs` reads the CPU counter:
  `cntvct_el0` on aarch64 (frequency from `cntfrq_el0`), the invariant TSC on
  x86_64 (rate calibrated once against `Instant` over 20 ms). Any other
  architecture, or `OBSCURO_FAST_CLOCK=0`, uses `Instant`. Unit test against the
  system clock.
- **Caveat:** measured on arm64. On the x86 arena, gVisor's vDSO may already make
  clock reads cheap, so the gain there may be smaller. **Not measured on x86.**

### Strength result for the gVisor work
- On the Mac without gVisor, v7 vs v4: 9–11 over 20 games (even, as expected
  when both have full speed).
- Inside gVisor at 2 CPUs, v7 vs v4: **9.5–3.5** after 13 games (9 wins, 1 draw,
  3 losses); v7 averaged ~766k nodes per move vs v4's ~350k, with no search
  failures on either side. The match stopped at 13 of 20 when the session
  ended.

---

## Considered and not done

- **Fewer thread hand-offs** between solver and expanders: the last syscalls
  left in the hot loop, deliberately kept for paper parity.
- **Expanders selecting their own leaves** (paper design): unnecessary once
  feeding kept them 96–98% busy.
- **Deeper Stockfish at endgame leaves:** a strength idea, not a speed one; the
  paper uses depth 1 everywhere.

## What is not measured

- **Real arena node counts for v7/v8.** The only arena log read so far was v2
  (~117k nodes per move). Local gVisor is the best proxy; an arena log from v8
  would confirm it.
- **x86 numbers for the CPU-counter clock** (all gVisor runs were arm64 Docker on
  the Mac).
- **Per-item nodes for v3 and v4 on a fixed benchmark.** Those items were judged
  by memory per node, peak RSS, iterations and short matches, not a node-count
  replay; the v5 "before" column (benchmark B) is the closest v4 snapshot.
- **The belief-repair and queue-cap changes' effect on strength** beyond the
  matches listed.

The benchmarks were not rerun for this write-up: they need the pinned
Stockfish 14 build and, for gVisor, the Docker + `runsc` setup on Jesus's Mac.
Every number above is copied from the performance log, commit messages or the
reports made when each change landed.

## Reproducing

- Benchmark A: `experiments/obscuro_perf/bench.py` (see
  `docs/obscuro_performance_20261204.md`, "Optimization log").
- Benchmarks B and C: replay arena games (`/api/games/<id>`) with the same bench
  pattern; build the ZIP with `python bots/obscuro_native/make_submission.py`,
  then run it in `python:3.14-slim` with `--cpus 2 --memory 4g --runtime runsc`.
- Toggles for A/B tests: `OBSCURO_NATIVE_TREE`, `OBSCURO_NATIVE_CARRY`,
  `OBSCURO_MAX_INFLIGHT`, `OBSCURO_EXPANDERS`, `OBSCURO_SF_INPROC`,
  `OBSCURO_FAST_CLOCK`, `OBSCURO_STRICT_AUDIT`, `OBSCURO_NATIVE_AUDIT`,
  `OBSCURO_BELIEF_REPAIR`, `OBSCURO_CARRY_CHECK`.

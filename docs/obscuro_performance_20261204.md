# Obscuro paper-configured performance check — December 4, 2026

The check is delivered. The combined implementation runs the requested configuration
without observed worker, evaluator or resource failures, but its search throughput
is far below the paper's published measurements. Algorithmic mechanisms being
connected does not establish computational or playing-strength parity.

## Configuration and sample

- Stockfish14, pinned NNUE, parent depth-one MultiPV, tanh(cp/600), exact referee
  terminals; strict evaluator with no material fallback. Surviving FoW-only
  castling retains the documented extra SF query adaptation.
- 256-root supplementation target, uncapped exact feasible-state enumeration,
  one solver plus two expanders, persistent evaluators, nominal 5-second search.
- Explicit two-million-node memory safeguard; not reached in any decision.
- Three sequential live games against uniform random, 19 engine decisions total.
  Five decisions had beliefs of at least 256 positions and used exactly 256
  current search roots. Smaller beliefs legitimately used fewer roots.
- White seed50 / random100: win after 10 plies, 26.101seconds wall.
  Black seed51 / random101: win after 9 plies, 20.862seconds wall.
  White seed54 / random104: stopped at the declared 20-ply performance cap,
  53.368seconds wall. This capped draw is not a natural game completion.
- Referee clocks 1800+5 prevent shrinking the requested search budget. First two
  games had a 40-ply safety cap. These games are performance cases, not a strength
  or balanced-baseline comparison.

Host: macOS-26.6.2-arm64-arm-64bit-Mach-O, 10 logical CPUs, Python3.13.12.
The sandbox did not expose the CPU model/physical-memory sysctl; those are not
invented. Native extension SHA256: `413923c62de7f28824feefad39faaf3d6cfcb635155b98b03a35e89fb4a008a8`.
Git base `6a65ea086975184f14caf2fa26a526f789c6e392` plus uncommitted source hashes in settings.json.
All games ran sequentially to avoid competing benchmark actors.

## Measurements

Means are per engine decision unless explicitly labeled maximum.

| Metric | All 19 decisions | Five decisions with 256 roots |
| --- | ---: | ---: |
| Feasible positions | 374.9 | 1363.4 |
| Belief update time, seconds | 0.077 | 0.203 |
| Subgame/root setup, seconds | 0.085 | 0.187 |
| Budgeted phase incl setup, seconds | 5.004 | 5.008 |
| Active loop excluding setup, seconds | 4.920 | 4.821 |
| Post-search commit/accounting, seconds | 0.123 | 0.117 |
| choose() wall time, seconds | 5.127 | 5.125 |
| Search tree nodes | 1860.8 | 1963.4 |
| Expanded acting infosets | 19.84 | 6.20 |
| Carried nodes | 145.3 | 56.4 |
| Carried acting infosets | 1.26 | 0.40 |
| Maximum depth per decision, mean | 6.26 | 2.40 |
| Mean leaf depth per decision, mean | 2.50 | 0.97 |
| Completed solver passes | 845.1 | 111.8 |
| Published worker expansions | 49.2 | 40.6 |
| Maximum actor peak RSS, MiB | 231.7 | 201.7 |

No worker errors, evaluator fallbacks or node-limit hits occurred. choose() ranged
5.078–5.264seconds. Its nominal
five-second window includes root construction; the active solver/expander loop
therefore averaged 4.920seconds. Final publications/passes and immutable blueprint
capture/commit account for additional time. This is not a hard five-second
end-to-end turn limit. Belief enumeration is measured outside that window, as
specified in Appendix D footnote20.

Depth is explicitly the number of edges below each retained/supplemented frontier
root; both maximum and mean leaf depth are shown. Acting infosets count distinct
expanded player/infoset pairs, excluding unexpanded boundary placeholders. These
definitions are not assumed identical to unspecified paper instrumentation.
RSS is the bot process lifetime high-water mark, including Python/native tree
and belief memory, **excluding external Stockfish processes**. It is not an
instantaneous sum for the whole process family.

## Interpretation and next work

Appendix D reports 1,070,552 nodes, 14,404 infosets, 181,421 carried nodes,
3,162 carried infosets and 10.7-plies average search depth, over 1,000 games.
Our small mostly opening sample, random opponents and ARM hardware differ, so
these are reference values, not directly comparable speed ratios or thresholds.
Nevertheless, five real 256-root decisions produced only about 1,963 nodes and
maximum depths 2–3. The practical throughput gap is substantial and should not
be described as merely an established hardware difference.

One extra five-second cold-start diagnostic used the game3 ply14 private
transcript. It is excluded from all averages. The single-worker profile points
to Python work around the native solver: expansion selection/conditional-value
traversal, full child-history/FEN construction, rational policy conversion and
snapshot/controller rebinding. Example cumulative times in the profiled run:
expand_next 2.72s, solve_once 1.95s, _conditional 1.08s, _advance_history 0.91s,
_simplex 0.72s and snapshot 0.64s. These calls are nested; times must not be added
or treated as an unprofiled three-worker CPU breakdown. The threaded diagnostic
also has non-additive/interleaved totals and is not used for CPU percentages.

The next useful optimization is to remove repeated Python reconstruction and
exact-rational bookkeeping from the live search hot path while keeping the
independent rational oracle for correctness tests. Reuse cached/native policy
and value buffers and publish immutable audit snapshots at necessary boundaries.
Then repeat this same small check and run the short balanced Misty comparison.
No new algorithm, full ablation campaign or matching the published win rate is
required to close the measurement task.

## Evidence and rerun

Raw settings, source/binary hashes, private-wire telemetry, full referee replays,
per-decision JSON and profiles:
`out/experiments/obscuro-performance-20261204/`.

After activating the rebuilt runtime, set PYTHONPATH to vendor/misty/src and the
repo root, FOW_REQUIRE_RUST=1 and FOW_STOCKFISH to pinned SF14. For the256-root
case, run:

```sh
python referee.py --trusted-local \
  --white 'python -u bots/misty/arena.py --profile obscuro-repro --budget 5 --belief-cap exact --seed 54 --telemetry out/perf/game3-engine.jsonl' \
  --black 'python -u uniform_random.py --seed 104' \
  --base-time 1800 --increment 5 --max-plies 20 --output out/perf/game3.json
```

The first two cases use seeds 50/100 White and 51/101 Black, with max-plies 40.
Instrumentation-only changes were checked with the two existing focused live
session tests; both passed. No Rust source changed and no rebuild or broad
regression rerun was needed for this measurement.

## Optimization log — December 5, 2026 (branch `claude/project-thread-79nzlm`)

Benchmark: `experiments/obscuro_perf/bench.py`. It replays the game3 transcript
above (White seed54 vs uniform-random seed104, 20 plies, 10 White decisions)
with the paper configuration: 5-second search, 256-root target, 1 solver + 2
expanders, strict SF14 depth-1 MultiPV, uncapped exact belief. The recorded
game move is always played, so every version searches the same positions; when
the engine's own choice differs, the carried blueprint is reset (carryover is
undefined for an unchosen move). Host: Linux cloud container, 4 vCPUs,
Python 3.13, SF14 built from the same source with the pinned network (x86-64-avx2).
Absolute numbers differ from the macOS report; compare rows with each other.
Raw per-decision JSON: `experiments/obscuro_perf/results/<label>.json`.

"256" columns are the decisions whose belief had at least 256 states.

| Step | Nodes (all) | Nodes (256) | Solver iters (all) | Iters (256) | Expansions (256) | Max depth (256) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (local working copy snapshot) | 1,369 | 1,249 | 205 | 62 | 22.8 | 2.2 |
| Fix 1: float hot path, exact receipt only at commit | 2,851 | 2,682 | 2,570 | 967 | 58.6 | 2.4 |
| Fix 2: one-parse child construction with bitboard observations | 4,565 | 4,320 | 1,914 | 722 | 103.4 | 2.6 |
| Fix 3: release the GIL during native solver passes | 5,088 | 4,801 | 1,232 | 642 | 115.4 | 2.8 |
| Fix 4: Misty's byte-identical lean UCI client for SF14 | 5,893 | 5,620 | 891 | 396 | 139.4 | 4.0 |
| Fix 5: vectorized root optimizers, incremental New-marking | 6,206 | 6,259 | 905 | 595 | 154.8 | 3.4 |
| Fix 6: evaluator scores only nonterminal children; trusted child histories | 7,277 | 7,235 | 845 | 560 | 181.6 | 4.0 |
| Fix 7: native C.4 conditional values + **leaf-value bug fix** | 10,266 | 10,138 | 860 | 503 | 268.6 | 7.2 |
| Fix 8a: bulk unbuffered UCI reads | 10,859 | 10,586 | 846 | 521 | 284.2 | 6.2 |
| Fix 8: trusted native pass + undo-log publication | 9,723 | 9,367 | 839 | 498 | 250.6 | 6.6 |
| Fix 9: Rust child generation, incremental infoset hash, audit checks off in live play | 14,042 | 14,173 | 970 | 664 | 378.4 | 6.4 |
| Fix 10: New-marking grouped by parent; direct event JSON | 19,108 | 19,286 | 1,233 | 925 | 515.6 | 6.8 |
| Fix 11a: trusted snapshots, memoized evaluation | 18,434 | 17,609 | 1,125 | 853 | 474.8 | 6.8 |
| Fix 11b: float evaluation and per-object fingerprints for trusted snapshots | 18,953 | 18,592 | 1,259 | 891 | 500.4 | 6.6 |
| Merged with Akshat's native belief (`--belief native`) | 18,421 | 17,947 | 1,246 | 881 | 483.4 | 6.8 |
| Fix 13: solver thread owns the tree (no shared lock for expanders) | 29,344 | 27,787 | 711 | 333 | 752.6 | 7.8 |
| Fix 14: cached root-group keys, float publication, no redundant exact policy copy | 31,849 | 30,660 | 761 | 372 | 818.2 | 8.0 |
| Rust tree (opt-in `OBSCURO_NATIVE_TREE=1`): native tree, solver + 2 expander threads, native C.8 commit; no carryover yet | 361,474 | 355,823 | 975 | 980 | 9,979 | 11.8 |
| Rust tree with native carryover; now the default (`OBSCURO_NATIVE_TREE=0` restores the Python search) | 385,687 | 364,674 | 695 | 675 | 9,330 | 11.2 |
| Rust tree: dense-scratch, compact-node solver pass (bit-identical to the engine pass) | 408,118 | 378,910 | 1,187 | 965 | 9,990 | 10.4 |

**Fix 1.** The live loop rebuilt an exact-rational snapshot, re-fingerprinted the
whole continuation and validated a full `Fraction` policy on every solver
iteration and every expansion selection. Now the solver pass, root blend,
`_mark_seen`, `_conditional` and selection use float state read from the native
engine (cached until the next pass or publication). Each iteration records only
the root infoset's support set and elapsed time, which is all C.8 stability needs.
At commit, one exact snapshot and one validated controller step are built from
the final native state, and `commit_recorded` applies the same purification
rules as `commit_last` (top action, stable actions after half budget, at most 3
under Maxmargin, mass to top, exact rational sampling). Algorithm unchanged;
88 focused tests pass.

**Fix 2.** `ChessExpander` called `_advance_history` per child, which re-parsed
the parent FEN, regenerated its moves, and parsed each child FEN about four
times (history validation, terminal evidence, outcome). `_child_histories`
parses the parent once, pushes each move on a copy, and reuses the belief
module's verified bitboard observation/placement helpers. A new randomized
test (`analysis/test_obscuro_perf_equivalence.py`, >5,000 children over 24
playouts, both colours) checks that every child's id, FEN, both private
histories, repetition keys and outcome equal the reference `_advance_history`.

**Fix 3.** `equilibrium_pass_frozen` now releases the GIL (`py.detach`), like
Akshat's `equilibrium_pass_cf` already did. Expanders build and evaluate
children outside the shared FIFO lock while the solver pass runs.

**Fix 4.** `ChessEvaluator` pinned `use_lean=False`, so every MultiPV call went
through python-chess's asyncio engine and full PV parsing. Misty's
`_FaithfulUCIClient` mirrors python-chess's exact command stream (upstream
byte-parity gate). I rechecked it here: 800 MultiPV parent evaluations along 20
random games gave identical results from both clients. The lean client now
reports `id name` (for the SF14 identity check) and supports `configure` (for
the pinned `EvalFile`). Telemetry identity records `uci_client`.

**Fix 5.** The 256 Resolve (exit/play) PRM+ minimizers and the Maxmargin PRM+
are now one numpy-vectorized object (`_VectorRootRMs`) with the same update;
a test checks it against `_PredictiveRM` to 1e-12 over 300 random iterations.
`_mark_seen` (Fig. 11's New flag) walks each New node up to its root instead of
traversing the whole tree twice per iteration, and fetches only the policies it
needs. A test compares it with the full traversal at every pass of 40
solver/expansion rounds, for both colours.

**Fix 6.** `ChessEvaluator.children` re-pushed every child and recomputed its
outcome and repetition key, which the expander had already done. The new
`children_for` takes the expander's nonterminal children and returns the same
SF14 values (castling adaptation and strict fallback unchanged). Child private
histories are appended through a trusted constructor, so earlier events are not
re-checked for every child, and child FENs are assembled from the already
computed placement (the equivalence test checks FEN equality). Per-expansion
worker time fell from about 70 ms to about 30 ms. Raw MultiPV depth 1 in SF14
costs only about 0.6 ms; the rest was Python.

**Fix 7 (includes a correctness bug fix).** `NativeGrowingSearch` called
`engine.add_node(to_move, is_terminal, leaf_value, terminal_val, infoset)` with
the last two values swapped for nonterminal nodes, in both `_compile` and
`publish_expansion`. Every unexpanded node's SF14 value went into the unused
terminal slot, so **the native PCFR+ solver saw every unexpanded leaf as 0**
and learned only from king-capture terminals and the best-child seeds. The
Python audit layer (`evaluate_partial`, commit receipts, previous-value v*)
read the correct values, which hid the problem. Verified on the baseline
code: engine values `[0, 0, ...]` for children evaluated `[0.46, 0.21, ...]`.
A regression test now checks native leaf values against the evaluator. After
the fix, decisions mix Resolve and Maxmargin; before, every move was Resolve.

Also in this step: the frozen native pass now accumulates each own infoset's
counterfactual-reach-weighted child values (including unexpanded members'
constant leaf values) and stores u(x,y|I,a) for C.4's Q-bar. Selection reads it
only along the sampled path, plus the latest pass's root margins, instead of
re-running a full-tree Python traversal after every pass or publication. If an
infoset has no native value yet, selection falls back to the exact Python
computation. A test checks native values against the Python reference to 1e-9
after real chess passes. Selection now uses the values of the latest pass,
computed under the strategy profile that pass used (u(x^t, y^t | I, a)).

Turn overhead is now visible: the exact audit snapshot and receipts after the
search add about 1.0–1.4 s, and subgame setup up to 0.8 s. The next fix targets those.

**Fix 8 (neutral, within run-to-run noise of about ±10%).** Three smaller
changes: the SF14 client reads stdout through an unbuffered pipe in chunks
instead of line by line (8a); the native frozen pass gets a trusted variant
that skips per-pass ownership revalidation (the checked pass still runs every
64th iteration, and a test checks the two agree); and publishing an expansion
records an undo log instead of copying the identity dictionaries. None moved
node counts beyond noise. Profiling with 3 workers at ply 14 shows why: each
expansion spends about 37 ms in `ChessExpander` (7 ms of it in SF14
`children_for`, the rest Python child construction), 11 ms in
`publish_expansion` under the lock, and about 2.5 ms waiting for the lock.
Solver steps cost 1.5 ms. The limit is now Python per-node work and the GIL,
not the solver, so further big gains need tree growth and expansion in Rust.

**Fix 9 (+37–45% nodes over fixes 7–8).** Three changes to the per-expansion
Python work:

- `fow_rust.obscuro_children(fen)` computes, in one native call per
  expansion, each FoW child's move, python-chess `push` result, child FEN,
  referee position key, both observation strings and the
  repetition-independent parts of `referee.outcome`. Repetition counting stays
  in Python. A test compares every field against python-chess and
  `referee.observation` over random FoW playouts biased toward castling, en
  passant and promotions; an ad hoc run compared 358,742 children with no
  difference. Child boards for the evaluator are now parsed lazily, only for
  the castling/fallback cases.
- Infoset IDs (`sha256` of the whole private-history JSON) are now computed
  incrementally from the parent's cached hash state plus the one new event.
  The digests are byte-identical, so saved states and other callers agree.
- Audit-only invariant checks (replaying and re-validating our own records
  before expansion, the infoset identity maps, perfect-recall and
  ancestor/descendant separation checks on publication) are skipped in the
  live session. They catch bugs in our code, not game facts. They remain on
  by default and in all tests (`strict=True`); set `OBSCURO_STRICT_AUDIT=1` to
  run them live. The action-label consistency and history-alias checks stay on.

**Fix 10 (+36% nodes).** After fix 9, Figure 11's New-marking became the
top cost: New nodes under zero-probability opponent actions stay New, and
every solver pass re-walked each of them (about 1,600 nodes, 1.3 s per
decision). The New set is now indexed by parent, so a pass does one memoized
reachability check per parent and one cheap per-edge test for its New
children. The result is identical to the whole-tree reference (existing
equivalence test). Event JSON for the infoset hash is now formatted directly
when no escaping is needed (byte-identical, checked).

The time per decision (choose) is now about 7.4 s for a 5 s search budget.
The post-search exact audit (snapshot, `evaluate_partial`,
`freeze_blueprint`, fingerprints) and the next turn's setup scale with tree
size, which is the next target.

**Fix 11 (turn overhead; nodes unchanged within noise).** Mean time per
5 s decision went from 7.45 s (fix 10) to 6.12 s; post-search work from about
2.4 s to 1.1 s, and next-turn setup at retained-root turns from 1.3–2.2 s to
0.5–1.0 s. In the live session with strict audits off:

- Snapshots of the search tree are built in a `trusted_build()` context:
  `HistoryForest` and `BlueprintSnapshot` still normalize their inputs but skip
  re-validating invariants the search already maintains.
- `evaluate_partial` is memoized per (immutable) profile. The saved profile was
  evaluated after search and again when the next turn retained its roots.
- For trusted snapshots, `evaluate_partial` runs in floats and reports exact
  Fractions of the float results, with each infoset normalizer summed exactly
  from the reported reaches so derived within-infoset chance sums to exactly 1.
  (The first version used a float normalizer; the benchmark caught a
  `RootGroup` rejection from a sum of 1 ± 1 ulp, now fixed.) A test checks
  every node value, reach, CFV, conditional value and action CFV against the
  exact evaluator to 1e-9 after real chess search.
- Trusted snapshots get a unique per-object fingerprint instead of hashing
  the whole tree; these fingerprints are only compared within one turn's
  controller and commit receipts.

Strict mode (`OBSCURO_STRICT_AUDIT=1`, and all tests by default) keeps the
exact path.

**Fix 12 (robustness: zero-reach crash).** When the opponent reaches an
infoset that the previous profile gave zero counterfactual reach, its C.3
conditional value is undefined and `partial_retained_root_groups` raised
`UndefinedBlueprintValue`, which forfeited the game. `_prepare` now catches
it, discards the stale retained tree for that turn, and builds the subgame
from freshly sampled C.1 singleton roots (alternates from the previous search
expectation). The reason is reported as `retention_reset` in the search
status. `bench.py --carry` keeps the blueprint even when the recorded move
differs from the engine's: on game3 the fallback fired at ply 10 and all ten
decisions completed (mean 16,979 nodes). A unit test forces the error and
checks the fallback.

**Merge with Akshat's `codex/akshat/repro-perf`.** His Rust exact
course-state belief (`fow_rust.CourseStateBelief`, `NativeStateBelief`),
per-phase telemetry and replay bench are merged. Overlaps were resolved in
favor of this branch's equivalent work (lean UCI reader, Rust child
generation) and the local fast `ExactStateBelief.advance`; the original
enumeration is kept as `advance_reference` for his differential tests. All
350 obscuro/leaf-eval tests pass. On game3 the beliefs are small (at most
3,117 states), so node counts and setup are unchanged within noise; the
native belief matters on large beliefs and in the belief update between
moves, which `choose` does not include. The arena now defaults to the native
backend with an explicit 1M-state cap when `--max-states` is not given.


**Belief memory budget.** The paper keeps the full set P of possible
positions uncapped (Section 3; usually at most about 10^6) and excludes
enumeration time from the 5 s move budget (footnote 20). The native belief
needs an explicit cap, so the arena now derives it from a memory budget:
`--belief-memory-gb` (default 3.5, leaving room under a 4 GB engine limit),
converted at 1,150 bytes per state, measured as RSS on game3 replays
(331,948 states: 1,087 B/state; 2,176,586 states: 1,135 B/state). The default
cap is 3,267,909 states. An explicit `--max-states` or `belief_cap` still
overrides it.

**Fix 13 (+55% nodes; fewer solver iterations).** Profiling with 3 workers
showed the two expanders spending about half their time waiting on the shared
FIFO tree lock, which the solver held for each 1.3 ms pass. Now the solver
thread is the only thread that touches the tree: after each pass it publishes
finished expansions and queues new selections (at most 4 outstanding), and
the expanders only build and evaluate children from immutable records. Nodes
rose from 18,421 to 29,344 per decision and publications from about 500 to
800, but solver iterations fell from 1,246 to 711 (256-root decisions: 881 to
333), because publication (about 1.7 ms each) and selection (about 0.9 ms)
now run on the solver thread. In the paper the solver and expanders run
independently, so this trades some solver time for growth; making
publication and selection cheaper (or native) recovers it. Post-search time
grows with the tree (about 1.9 s). `OBSCURO_SHARED_LOCK_WORKERS=1` restores
the old shared-lock scheduling. New tests check that publications happen only
on the solver thread, that evaluated work is published at join, and that node
caps and evaluator errors are reported.

**Fix 14 (+8% nodes, +7% iterations).** Solver-thread trimming after fix 13:
selection reuses cached root-group keys and float root chance instead of
rebuilding 256-entry dicts per call; publication converts each child value to
float once and picks the seeded best child from those floats (exact: values
are float evaluator outputs or 0/+-1); the exact `policy_at` copy into
`self.policies` is skipped when not strict, because snapshots overwrite every
acting key with `current_policy()`; and the per-iteration root support reads
one infoset's float policy instead of rebuilding the whole policy dict.

GIL switch-interval probe (solver-owned mode, `OBSCURO_SWITCH_INTERVAL`):
1 ms gave 33,952 nodes / 787 iterations, 0.5 ms gave 30,392 / 790. Both are
within run-to-run noise of the 5 ms default (31,849 / 761), so the default is
unchanged.

**Paper concurrency notes (Section 3.4, Figure 11, Appendix).** One solver
thread and two expander threads share the tree. Expanders lock only to avoid
expanding the same node; the solver uses no locks and walks only the expanded
part. Expanders stop first at the deadline, then the solver. One SF14 depth-1
MultiPV call per expansion. Hardware: a 6-core i5 desktop; 5 cores per side
in ablations. Reported: 1,070,552 nodes, 14,404 infosets, depth 10.7 plies
per 5 s move. That is roughly 35,000 expansions in 5 s on two threads, or
about 0.3 ms per expansion including the evaluator, against about 8 ms here
(roughly half of it the UCI round trip). Parity therefore needs a native
shared tree (no GIL) and an in-process evaluator.

## Rust search tree (in progress)

Plan: (1) a native SF14 client and child valuation with the Python
evaluator's exact semantics; (2) the growing tree in Rust (topology, New
marking, infoset hashing, C.4 selection, root Resolve/Maxmargin optimizers,
solver step on the existing PCFR+ pass); (3) a native search loop with one
solver and two expander threads and no GIL, with Python rebuilding its audit
structures from an expansion log; (4) differential tests, benchmark, then the
default with a switch back to the Python path.

**Phase 1 done: `fow_rust.ObscuroSfEvaluator`.** It mirrors
`ChessEvaluator.children_for` / `__call__` on Misty's lean UCI client: the
same command stream (so SF14's transposition table evolves identically for the
same query order), the same score parse and tanh(cp/600) transform with mate
mapping, the FoW castling-child re-query, the material fallback, and the
children/eval caches. python-chess `Board.is_valid()` is ported
(`fow_rust.python_chess_is_valid`). Ad hoc checks: identical values on 11,402
children from 400 random FoW positions (plus root values), and identical
validity on 1,058,417 positions, 273,299 of them invalid. Both checks are now
in the test suite at a smaller size.

**Phases 2-3: `fow_rust.ObscuroTree` (opt-in).** `vendor/misty/fow_rust/src/obscuro_tree.rs`
holds the growing tree and runs the whole search: the calling thread is the
solver (GIL released) and two threads expand leaves, each with its own SF14
process (`SfEval`). It mirrors `NativeGrowingSearch` (non-strict) and the
solver-owned worker loop: expansion with referee rules and sha256 infoset IDs,
publication with the same interning order and smart regret seed, New marking
per player, the Figure 10 step (checked pass every 64th iteration), root
Resolve/Maxmargin PRM+, and C.4 selection drawing from CPython's Mersenne
Twister. Promotion skips the engine's whole-tree consistency scan (O(nodes)
per promotion); the tree checks action-set consistency per infoset itself.
The number of outstanding selections adapts to pass time / expansion time
(4 to 64). `analysis/obscuro_native_tree.py` exports a freshly built search
and can replay every publication into the Python structures
(`OBSCURO_NATIVE_AUDIT=1` runs the full audited commit on the replayed tree).

Without the audit, the decision is made natively: the exact root policy of the
final iterate, the recorded per-iteration supports and pmax go through the
same C.8 purification as `commit_recorded` (factored out as
`obscuro_commit.purify`), and the previous-search value is the same
entry-conditional expectation as `evaluate_partial`, from native frontier
values. Post-search time fell from 27-37 s (full replay plus exact audit on
a 10x bigger tree) to about 0.03 s; peak RSS for the 20-ply run is 1.4 GB.

Known deviations (documented, small): when an expanding infoset has no
conditional values from a pass yet, native selection skips that pick (the
Python search recomputes the values in floats); this happened 14-22 times
per 2 s search in tests. The searched tree is not yet carried to the next
turn in the native path, so every decision starts from freshly sampled roots
(as after a blueprint reset; the benchmark already resets whenever the engine
move differs from the recorded game). Native carryover is next.

Correctness checks (`analysis/test_obscuro_native_tree.py`):
- referee oracle: >1,000 expansions from random FoW playouts, both colors,
  including repetition and king-capture endings; children, FEN, repetition
  key, outcome, terminal value and infoset IDs (recomputed as
  sha256(json.dumps(events))) match `referee.py`/`_advance_history`; leaf
  values match the Python SF14 evaluator exactly;
- independent solver check: grow a 10,500-node first-move tree natively,
  freeze it, and measure the best-response gap with a plain Python BR: 0.019
  after 10 iterations, 0.003 after 1,200;
- threaded search: a 2 s concurrent search (node cap 200k reached, 6,252
  publications), then referee records on 300 sampled new histories,
  normalized policies, consistent topology, and the audit snapshot accepts
  the replayed tree;
- lockstep cross-check against the Python search (60 iterations, 9 root
  groups): solver values within 1e-9, identical New sets, all 120 selections,
  nodes, records, infoset indices and final policies. The Python search is a
  cross-check, not ground truth.

Rust tree benchmark (20 plies, `OBSCURO_NATIVE_TREE=1`): 361,474 nodes per
decision (256-root decisions 355,823), 975 solver iterations, about 10,800
expansions, max depth 12.4, 4,273 acting infosets, 5.28 s per choose. Paper:
1,070,552 nodes, 14,404 infosets, depth 10.7, on a 6-core desktop; this host
has 4 vCPUs shared by the solver, two expander threads and two SF14
processes.

**Native carryover; the Rust tree is now the default.** The decided tree and
its engine stay in Rust. Next turn, `ObscuroTree.retain` computes on the old
tree, under its final profile and post-iterate root reach: our current
histories, the k=2 knowledge set and its descendants, the complete opponent
root groups with their conditional values minus reach gifts (C.3), within-J
chance and sequence reach. Python builds the `RootGroup`s (exact Fractions of
the native floats), samples the C.1 singleton roots from the belief as
before, and computes alpha; `ObscuroTree.next_turn` then copies the retained
subtrees into a fresh engine (the `_compile` construction, regrets seeded from
the old profile, every node New) and adds the new roots. If retention is
undefined (zero reach or an incomplete old group) the turn uses fresh roots
only, keeping the previous value for alternates, like the Python fallback.
Setup with up to 262k retained nodes is 0.05-0.66 s (Python: 5-33 s).
`OBSCURO_NATIVE_TREE=0` restores the Python search and `OBSCURO_NATIVE_CARRY=0`
turns native carryover off. A new test checks the native retention (current
histories, retained subtree, group chance, alternates, sequence reach)
against the Python `_retain` on the audited replay of the same real search.

Benchmark (20 plies, default settings): 385,687 nodes per decision
(256-root decisions 364,674), retained up to 262k nodes, 5.29 s per choose,
peak RSS 1.6 GB. With `--carry` (blueprint kept even when the recorded move
differs): 372,022 nodes, retention undefined on 2 of 9 later turns.
Large retained trees make each solver pass slower: iterations fall to about
120-280 when the tree has 400-490k nodes (about 1,000-1,650 on fresh trees).
Faster passes are the next lever.

**Faster solver pass.** The tree's trusted passes no longer use the engine's
`frozen_pass_trusted`: the same arithmetic in the same order runs over a
compact 24-byte copy of the engine nodes (kept in sync on growth and
promotion), with per-pass contributions in vectors indexed by infoset and
each infoset's frozen strategy computed once per pass. The checked pass every
64th iteration is still the engine's. A test drives two identical searches in
lockstep, one per pass implementation, and requires bit-identical root values,
root optimizer state and selections over 150 iterations. Step time on a
443k-node tree: 29.6 ms against 47.8 ms. Benchmark: 408,118 nodes per
decision (up to 580,787), 1,187 solver iterations (was 695), peak RSS 1.9 GB.


## Matches against Misty — December 5, 2026

Setup: `python -m experiments.obscuro.match --roster
experiments/obscuro/rosters/rust-obscuro-vs-misty-original.json --pairs N
--seed S --base-time 3600 --increment 0 --workers 1`. Both bots search a flat
5 s per move, as in the paper's AI-vs-AI matches (footnote 20: the stated time
is the main search loop, without a game clock). The opponent is Misty v1.6 at
9790a19, the last commit before "integrate obscuro repr" (6a65ea0), run from
its own worktree with its own `fow_rust` build. 6a65ea0 added strict
initialize-once and shared-infoset checks to Misty's tree; with them Misty
crashed in 4 of 6 games as White ("Initialized infoset has inconsistent
expansion action set", then "Shared infoset has inconsistent owner/action
set"). `FOW_MISTY_LEGACY_SEED=1` restores the first of those on the current
tree; the genuine old checkout covers both.

Fixes found by the matches:

1. **Forfeit on time with a big belief.** The arena logged
   `len(belief.histories)`, which builds a record for every state: about 190 s
   at 1.9M states. It now logs `belief.size`. The search budget is also capped
   at `remaining/20 + 0.8*increment`, so a 5 s budget cannot flag at 3+2.
2. **C.2 gift scale.** Alternates are conditional values at the opponent root
   J, but the reach gift subtracted from them was an unnormalized CFV
   difference at the ancestor J', which carries the old root weight times our
   reach (about 0.13 in the inspected position). Gifts were about 8x too
   small, so after an opponent blunder in the old tree the alternate stayed
   near +0.9 and most margins were badly negative. Gift terms are now divided
   by J''s counterfactual reach normalizer (Rust `retain` and the Python
   `estimated_reach_gift`/`partial_reach_gift`); the example alternate goes
   from 0.859 to about 0.47, the value at J' before the mistake. The fixture
   tests that pinned the old scale were updated.
3. **C.1 coverage on carryover.** New roots were topped up by the number of
   retained histories, not distinct states; duplicates left possible states
   out of the solve (for example 2,282 of 3,601 covered with no sampling).
   `represented_count` now counts distinct states on both belief backends.
4. **Belief over the memory cap.** The exact belief passed the 3.27M-state cap
   (3.5 GB) in 2 of 4 games and the arena forfeited. With
   `OBSCURO_BELIEF_SAMPLE=1` (set by the arena) an overflowing step advances a
   uniform random subset of parents sized from a probe to fill the cap. If the
   sampled belief later empties, the exact belief is recomputed from the last
   exact one in parent chunks through the transitions since, then merged with
   deduplication (Rust `subsample`, `merge`); it is exact again when it fits.
   On replays of all match games at 20k-100k caps, 31 of 32 sides survive.

One loss analyzed (batch 1, ply 16, e5f6): in 9 of 10 possible states SF14
scores exf6 at +8.4 to +9.8 pawns (depth 8); in the tenth (queen on e7) it
loses the king. The resolve solve took that gamble; it is not an evaluation
error.

Results (flat 5 s per move, games that finished normally):

| Batch | Opponent | W-D-L | Notes |
| --- | --- | --- | --- |
| 1 | Misty v1.6 (current tree) | 3-0-1 | before fixes 2-4; 1 Misty crash, 2 runs voided by a rebuild |
| 2-3 | Misty v1.6 (current tree) | 3-0-0 | 4 Misty crashes |
| 4 | Misty v1.6 at 9790a19 | 2-0-0 | 2 Obscuro forfeits on belief overflow (before fix 4) |
| 5 | Misty v1.6 at 9790a19 | 9-1-2 | 79.2%, 95% CI [0.59, 0.99], no failures |
| random1 | uniform random mover, Obscuro at 1 s | 10-0-0 | wins in 13-35 plies (paper: 1000/1000) |

ZS21, the paper's AI opponent (85.1% for Obscuro), has no public code, so that
match cannot be replicated. Batch 5 against Misty is in the same range.

Solve-only phase: expansion stopping at 60% instead of 90% of the budget was
measured on 134 positions replayed from batch 5 (Obscuro's side, game moves
forced, chosen move scored by SF14 depth 12 on the true board): mean loss 107
against 121 cp, paired difference -14 +/- 16 cp, same blunder count (21).
Within noise; the default stays at 90% (`OBSCURO_EXPAND_FRACTION`).


## Profile on arena positions and the remaining gap — December 5, 2026

After the first arena submission lost four games to 1,760–1,860-rated teams,
the search was profiled on those games' own positions
(`u681cfcy` as White, 27 decisions; `ka7kyuzz` as Black, 46 decisions), replaying
the real observations with the paper configuration: 5 s, 256 roots, 1 solver +
2 expanders, strict SF14, native belief capped at 466k states, no node cap.
Host: Apple Silicon Mac, 10 cores, nothing else running. The arena is 2 shared
cores under gVisor, so these are upper bounds there.

| Metric (mean per decision) | White game | Black game | Paper (App. D) |
| --- | ---: | ---: | ---: |
| Nodes | 655k | 544k | 1.07M |
| Expansions | 16.3k | 19.7k | about 35k (nodes / ~30 children) |
| Max frontier depth | 12.5 | 12.8 | 10.7 average depth (definition may differ) |
| Mean leaf depth | 4.4 | 4.2 | — |
| Acting infosets | 7.8k | 7.5k | 14.4k |
| Solver passes | 1,054 | 754 | — |
| Solver-thread time in passes, s | 4.55 | 4.30 | — |
| Expander busy time, s (2 threads, 9 s available) | 4.71 | 2.84 | — |
| choose() wall, s | 5.17 | 5.15 | — |
| Peak RSS, GiB | 4.3 | 4.1 | — |

Stockfish is not the local bottleneck: a depth-1 all-moves MultiPV call costs
0.16 ms including the pipe, and a bare UCI round trip is 7 µs. Expansions average
0.14–0.29 ms. The serial resource is the solver thread: it runs every full pass
(about 7 ms on a 500k-node tree) and also selects and publishes every expansion,
queuing at most 64 per pass. Expanders sit idle 50–70% of the time.

Experiment (same 16 Black decisions; new knob `OBSCURO_MAX_INFLIGHT`, default 64
unchanged): cap 64 gave 644k nodes, 15.2k expansions and max depth 12.0; cap 256
gave **1.01M nodes**, 23.1k expansions and depth 12.6, with duplicate selections
rising from 106 to 371. Strength is unmeasured: selections within one pass use the
same, staler statistics.

Memory is the arena's binding constraint: about 2 KB per node, and carryover
holds the old and new trees at once (1.36 GiB after the first 625k-node decision,
2.5 GiB after the second). The tournament driver therefore caps the tree at 400k
nodes, below what the Mac already reaches in 5 s.

### Ranked work list to reach the paper's search

1. **Measure the arena.** Print one stderr line per move (nodes, expansions,
   passes, depth, belief seconds, RSS) so the private log shows real throughput
   on 2 shared cores and gVisor. Every later choice depends on that number.
2. **Decouple expansion from the solver thread.** Quick: raise the inflight cap
   (above) after a strength check against cap 64. Paper design: expanders select
   and publish themselves, locking only to avoid duplicate expansions, while the
   solver works on the expanded part.
3. **Shrink nodes to fit 1M+ in 4 GiB.** Replace per-node FEN strings with packed
   boards, hex infoset strings with integer ids, and per-node `Vec`s with arenas.
   Drop payloads once a node is expanded, and release the old tree during
   carryover instead of holding both. Target ≤ 600 B per node; then raise the
   tournament node cap.
4. **Cheaper solver passes.** Pass cost grows linearly with the tree and takes
   85–90% of the solver thread. Options: skip subtrees whose strategy cannot
   change, compact children/probability arrays (cache locality), fewer passes per
   expansion batch once the tree is large.
5. **Fit 2 cores.** One solver, two expanders and their Stockfish processes means
   five runnable entities on two cores. Benchmark one versus two expanders on the
   arena; if pipes are costly under gVisor (item 1), link Stockfish 14's
   evaluation in-process.
6. **Belief step cost.** At 900k states a step took 4–8 s under load. It is now
   capped at 466k states and charged to the move. Parallelize it or bound it by
   time, as the paper excludes it from the 5 s search.
7. **Python turn overhead.** Setup takes 0.4–0.55 s on 256-root turns and commit
   about 0.1 s; move the remaining root sampling and grouping into Rust.

Items 1–3 are the arena path. 4–7 matter once the tree no longer runs out of
memory. Raw rows are in the session scratchpad and are not retained; rerun with
the arena replays (`/api/games/<id>`) and the bench script pattern in
`experiments/obscuro_perf/`.

## Node memory — December 5, 2026 (after v2)

The v2 per-move log showed that every move in two full local games against the
baseline stopped at the 400,000-node tournament cap. The scheduling of expansions
(item 2) does not bind while the cap does, so item 3 came first.

`ObscuroTree.memory_report(engine)` estimates heap bytes by category: capacity plus
16 B per allocation. Measured after 5 s searches at 400k nodes on Black's first
four moves of a local v2 game:

| Category | Before | After |
| --- | ---: | ---: |
| Publication log (every child's strings, only read by the audit replay) | 286–300 MB | 0 |
| Leaf records (FEN, two SHA-256 states, repetition chain) | 200 MB | 8 MB |
| Infoset strings (three copies, plus a list that was never drained) | 75–90 MB | 30–45 MB |
| Tree nodes, engine nodes, pass scratch, regrets and the rest | about 250 MB | about 250 MB |
| **Per node** | **2.0–2.2 KB** | **0.63–0.74 KB** |

Changes, none of which alter the search:

- **Optional log.** `set_keep_log(False)` stops the publication log and
  `added_infosets`. The live search turns it off unless `OBSCURO_NATIVE_AUDIT=1`.
  With the log off, `take_log` and `retain(entries=True)` raise an error instead
  of returning partial data.
- **Infoset strings stored once.** They live in one table with a 64-bit hash
  index (collisions fall back to a string map). The interning map is keyed by
  `(player, id)`.
- **Leaves store no record.** A leaf's record is derived from its expanded
  parent and its slot (`derive`). The expander derives it before expanding, and
  the record is kept once the node is expanded. Carryover roots and `records_of`
  derive it on demand. `test_threaded_search` now checks derived records against
  the Python records.

Peak RSS over the same four moves fell from 1.88 GB to 0.87 GB. With the cap
raised to 1.5M on the Mac (W=3, unloaded), a 16-move run reached 0.9–1.1M nodes on
most moves, against the paper's 1.07M. Peak RSS was 3.1 GB with beliefs up to
360k states.

Two costs remain, both outside memory:

- **Large retained trees slow the solver.** Carried trees of 0.4–0.8M nodes cut
  iterations to 23–106 per move, and one move with a 423k-node carryover
  published nothing. This is item 4, cheaper passes.
- **Remaining bytes per node.** `EqNode` is 168 B and is mostly unused fields.
  The pass scratch keeps a 24 B copy of every node. Infoset strings are about
  90 B each and could be stored as 32-byte digests.

## Solver, setup and belief recovery — December 5, 2026 (v4)

Measured with W=3 and the cap lifted, on Black's moves of a local v2 game (Mac):

- **New-node marking inside the pass.** `mark_seen` took 25–35% of solver time,
  because it rebuilt two hash maps and walked a path for every New group on each
  pass. During `search` the fast pass now clears the New flag of every node it
  enters with cf > 0. That is the same rule: every edge from a weighted root is
  passable for the traverser. An engine-node index maps each flag back to its
  tree node. Checked passes (every 64th) and `step()` outside `search` still call
  `mark_seen`. A temporary cross-check ran both over 8 searches and found no
  difference. The result is 25–40% more iterations per move.
- **Zero-weight roots.** These were valued with an unpruned `eq_eval` on every
  pass. The scratch copy now skips zero-probability branches, which gives the
  same value.
- **Memory.** About 0.5 KB per node, down from 0.7 KB:
  - pass buffers are freed after each search;
  - `EqNode.pos` is boxed, shrinking `EqNode` from 168 B to 120 B;
  - node arrays are reserved at the cap instead of doubling past it.
- **Carryover setup.** It took 4.8 s with 15.7k retained roots and 0.7–2.5 s on
  later runs. `relevant_positions` no longer parses a board: a record's last
  position is its own key, and the halfmove clock comes from the FEN. Exact root
  weights are computed once per row instead of four times.
- **Belief recovery.** Three stalls from local games were replayed offline:
  - the exact replay took 20 s, 262 s, and over 186 s;
  - the old 20k-sample resample failed on all three;
  - resampling at the belief cap recovered two in 2–20 s.

  The driver now uses that resample, for up to 60 s and at most a third of the
  clock, after a 12 s exact attempt.
- **Node cap 1.5M.** Two full 180+2 games against v2 peaked at 1.4–1.6 GB RSS,
  with beliefs up to 379k states.

## Remaining speed items — December 5, 2026 (v5)

The v1–v4 match (60 games, 180+2, three at once) showed v4 no stronger than v1
in games without belief stalls, and every version near 400k nodes per move
under that load. Throughput, not the node cap, limits the search. The four
remaining items were measured on the same replay as before: the first 16
decisions of each arena game (`ka7kyuzz` as Black, `u681cfcy` as White), 5 s,
1.5M node cap, queue cap 256 as in the tournament driver, Mac with nothing
else running.

| Mean per decision | Black before | Black v5 | White before | White v5 |
| --- | ---: | ---: | ---: | ---: |
| Nodes | 1,086k | 1,212k | 762k | 966k |
| Expansions | 26.5k | 30.1k | 18.9k | 23.7k |
| Expander busy, s of 9 | 6.7 | 7.8 | 8.0 | 8.7 |
| Solver iterations | 1,165 | 1,326 | 1,618 | 1,633 |
| Carryover setup, s (max) | 0.48 (3.6) | 0.19 (0.8) | 0.06 (0.12) | 0.05 (0.11) |

Two runs of the same code differ by about 5% in nodes, so only the larger
changes are meaningful.

- **Stockfish dominates expansion.** New `sf_seconds` telemetry: 72–75% of
  expander time is inside Stockfish round trips. A depth-1 all-moves MultiPV
  call costs 0.36 ms of Stockfish work plus about 15% for the pipe on this Mac.
  MultiPV over ~29 moves is about 7x a single-PV call; the paper specifies
  MultiPV depth 1, so it stays.
- **Item 2, expander feeding.** The solver now hands out work after each
  player's pass instead of after both, with 1.5x slack per expander. Expanders
  went from 76–88% to 96–98% busy (except when the node cap is reached):
  +6–10% expansions in an A/B on the same code. With expanders saturated, full
  self-selection by the expanders cannot add throughput here.
- **Item 3, solver passes.** Child values and strategies on a reused stack,
  strategies written in place, no per-pass table over all infosets, root
  weights once per iteration. Same arithmetic (bitwise tests pass), but no
  measurable gain: a pass costs 50–65 ns per node visited and is bound by
  memory access. Iterations fall to 100–300 per move when a 1.5M tree is
  carried, because each pass then visits 600k+ nodes.
- **Item 4, carryover setup.** Root groups were built with Python Fractions
  (up to 1 s on 16k groups). `carry_root_specs` now computes the same floats in
  exact integer arithmetic; `carry_root_specs_reference` keeps the Fraction
  construction for a unit test and for `OBSCURO_CARRY_CHECK=1`, which compared
  both on every carried move of a replay with no difference. `next_turn`
  remaps infoset ids once per old id and generates each parent's children
  once (3x faster), and `retain` builds opponent infoset members only for the
  groups it returns. Moves with several seconds of setup on this Mac slowed
  every step about 5x at once, which suggests the process ran on efficiency
  cores; the x86 arena has none.
- **Item 1, 2-core fit.** `OBSCURO_EXPANDERS` (default 2) sets the number of
  expander threads. Moving Stockfish into our process is not possible without
  rewriting it: Stockfish 14 keeps its search state in globals, so one process
  can hold one engine, and each expander needs its own with its own
  transposition table to keep the current values.
  Measured in a Linux container capped at 2 CPUs and 4 GB (Docker on this Mac,
  `python:3.14-slim` plus compilers, the v5 ZIP built with `SF_ARCH=armv8`;
  first 10 Black decisions of `ka7kyuzz`): 2 expanders gave 813k nodes,
  19.5k expansions and 1,116 solver iterations per move; 1 expander gave 653k
  nodes, 15.6k expansions and 2,162 iterations. Two expanders stay the default
  (the paper's configuration): 25% more expansions at the cost of half the
  iterations. Two CPUs alone cost little here, so the arena's much lower
  throughput (about 117k nodes per move in a v2 arena game) comes from its
  slower cores and the gVisor sandbox, not from the core count.

  The arena log also showed 7 of 53 moves left with 0.3 s of search because
  the belief step took 3–6 s at about 350k states, and in the local v5–v4 match
  each version lost search for the rest of the game in 2 of 20 games after a
  belief stall.

## gVisor and belief repair — December 5, 2026 (v6)

Measured in the same Docker setup under gVisor (`runsc`, systrap, 2 CPUs, 4 GB),
first 10 Black decisions of `ka7kyuzz`:

| Build | Nodes/move | Expansions | Stockfish ms/expansion |
| --- | --- | --- | --- |
| v5, no gVisor | 813k | 19.5k | 0.33 |
| v5, gVisor | 342k | 9.4k | 0.79 |
| + one pipe write per query, fixed MultiPV 500 | 377k | 9.7k | 0.77 |
| + Stockfish clock patch | 377k | 9.9k | 0.74 |
| + clock patch, 1 expander | 362k | 9.9k | 0.35 |

- Raw UCI on 400 random positions under gVisor: a MultiPV depth-1 query took
  1.33 ms with stock Stockfish 14 and 0.39 ms with the clock patch (0.34 ms
  without gVisor either way). Stockfish reads the clock once per root move to
  decide on progress output after 3 s; each read is a slow syscall in the
  sandbox. `make_submission.py` patches that check away at depth 1; output on
  600 positions is identical apart from `time`/`nps`.
- In the full search the gain is small because the 2 CPUs are saturated under
  gVisor: one expander gives as many expansions as two. The sentry's own
  syscall work competes with the solver and the Stockfish processes.
- Belief repair replaces long recoveries (see `docs/OBSCURO_SUBMISSION.md`). In a
  failing game the exact replay from a 29k-state anchor over 37 plies did not
  finish in 600 s, so no time cap could have saved it. On the 10 big-belief
  games: mid-game breakdowns 4/20 sides → 0/20, slowest step 60 s → 5 s,
  9 repairs over 6 sides.

## In-process Stockfish and a syscall-free clock — December 6, 2026 (v7)

Same gVisor setup; one bundle with the changes toggled by environment
(`OBSCURO_SF_INPROC`, `OBSCURO_FAST_CLOCK`), runs interleaved because a macOS
update was loading the host. Mean of the three quietest rounds:

| Configuration | Nodes/move | Expansions | Solver iterations | Stockfish ms/expansion |
| --- | --- | --- | --- | --- |
| UCI process, system clock (v6) | 410k | 10.6k | 2,070 | 0.69 |
| In-process Stockfish | 806k | 20.3k | 1,040 | 0.26 |
| In-process + CPU-counter clock | 834k | 20.4k | 1,290 | 0.26 |
| Same, without gVisor | 777k | 20.4k | 1,290 | 0.28 |

- **In-process Stockfish** (`bots/obscuro_native/stockfish_lib`): Stockfish 14
  built as `libsf.so`; each engine loads a private copy (Stockfish keeps its
  engine in globals) and searches on the expander's own thread. No pipes and no
  second process: expansions per move roughly double under gVisor, and the
  sandbox no longer costs measurable throughput. Results are identical to the
  UCI binary (600 positions, MultiPV 500 and 1; `build.sh` checks one position
  against UCI). Solver iterations drop because each pass covers a larger tree.
- **CPU-counter clock** (`fastclock.rs`): `cntvct_el0` / TSC instead of
  `Instant` in the tree and evaluator. Expansions unchanged, solver iterations
  about 24% higher. On the x86 arena gVisor's vDSO may already make clock reads
  cheap, so the gain there may be smaller.
- Build on 1 core: 63 s → 73 s (Stockfish objects linked twice).

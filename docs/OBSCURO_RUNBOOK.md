# Integrated Obscuro reproduction path

Setting up from a fresh clone? Start with [SETUP_FROM_FRESH_CLONE.md](SETUP_FROM_FRESH_CLONE.md).

Updated December 4, 2026. Akshat's PR is integrated from main `9790a19`, including
his solver APIs, storage/remap, belief status/sampling, concurrency and match
runner. Jesus's scoped games, blueprints, gifts, root gadgets and move selection
use the same rebuilt native library. This work, plus the Rust search tree, is merged into main (PR 2, `ac80885`).

## Run it

Use Python3.11+ with `chess` and a Rust extension rebuilt from this checkout.
Pin Stockfish14 and `nn-3475407dc199.nnue`. The existing Misty development skill
covers installing/building these dependencies. The setup guide builds these into
`.venv` (tested with Python 3.13).

```sh
export PYTHONPATH="$PWD/vendor/misty/src:$PWD"
export FOW_STOCKFISH="$PWD/out/external/stockfish14/src/stockfish"
export FOW_REQUIRE_RUST=1

python referee.py --trusted-local \
  --white 'python -u bots/misty/arena.py --profile obscuro-repro --budget 5 --belief-cap exact --seed 1' \
  --black 'python -u uniform_random.py --seed 2' \
  --base-time 180 --increment 2 --max-plies 80 --output out/smoke/obscuro-repro.json
```

`python` must be the interpreter containing the rebuilt extension; activate the
appropriate environment first. `obscuro-repro` defaults to **one solver and two
expanders**, 256 root supplementation, a two-million-node safety limit. `--belief-cap exact` enumerates the full
feasible belief without an arbitrary state-count cap. An explicit
`FOW_BELIEF_EXACT_LIMIT` or integer `--belief-cap` can impose an optional
fail-fast resource limit; it never silently truncates support. The former
100,000-state default was an engineering safeguard, not a paper requirement,
and has been removed. Historical v1.6 keeps its original cap semantics.

`--repro-workers 1` selects the deterministic sequential reference schedule.
`--repro-max-nodes` changes the explicit memory safety bound. The direct driver
at `bots/obscuro_native/arena.py` exposes the same incremental mode and additional
experiment controls. The older full-layer development path remains available
as `--search-mode layered`; it is not the default.

Referee-terminal children use exact game utility. Surviving FoW-only castling
children use an explicitly counted extra SF14 depth-one query at the child; the
paper does not specify this interface case. Other missing scores fail by default.
The optional `--repro-evaluator-fallback material` is a diagnostic deviation,
not the reproduction setting. This profile uses no learned fallback, opening book or king/material
move veto. SF14/network hashes, all three evaluators' counters, actual root mode,
last policy, proposal/commit, worker publication/overruns and resource status
are in JSONL telemetry (`--telemetry PATH`; otherwise `out/obscuro/repro/PID.jsonl`).

## What is integrated

- Frozen-profile per-infoset PCFR+ aggregation, correct opponent/chance reach,
  scoped solving, explicit chance and incremental native node promotion.
- Private-history KLUSS, retained histories without the 256-node cap, seeded
  state supplementation without replacement, and explicit perfect-information
  opponent assumptions at newly sampled roots.
- Immutable old policies separate from new optimizer state, partial-tree CFVs,
  modeled-path gifts and captured opponent-root prefix realization weights.
- Actual learned Resolve and Maxmargin roots over one shared continuation and
  their continuous unnormalized mixture, including off-current free decisions.
- Two-sided one-sided-GT-CFR expansion, current conditional action values,
  expansion-owned PUCT statistics, best-child initialization only at new infosets,
  and a regression preventing unselected actions from losing their prior variance.
- Last-iterate purification, nominal half-time stable support, at most three
  actions, excluded mass transferred to the top action, seeded selection and
  proposal-equals-commit tracing.
- Akshat's FIFO publication lock with evaluator calls outside it, two persistent
  worker evaluator processes, complete atomic publication, expander stop/refinement
  and a final fixed-tree solver iterate. `--repro-workers 1` remains available.

SF14 uses parent depth-one MultiPV and `tanh(cp/600)`, as required by C.5 and the
cited ZS21 D.1. The depth-11 reading in Akshat's original report was a footnote/
formatting misreading; his measured report is preserved separately in
[obscuro_akshat_results.md](obscuro_akshat_results.md) with that correction.

## Verification and practical status

```sh
python analysis/obscuro_integration_checks.py --output out/checks/obscuro.json
cargo test --locked --manifest-path vendor/misty/fow_rust/Cargo.toml
python -m pytest vendor/misty/tests -q
```

Current focused gate: **316 passed, no skips/xfails**, plus two targeted first-turn regressions. Rust: **8 passed**.
Full upstream: **705 passed, 2 known original P0 failures, 1 xfailed**.
The two failures are the hard-KLUSS starvation characterization and a
Stockfish-dependent old golden trace. Their expectations were not regenerated.
Akshat's two former full-CFV expected failures now pass as real regression tests.

Both colours complete 12-ply observation-only protocol games in sequential and
three-worker modes at a 0.5-second nominal search budget; the existing Misty CLI
alias also completes its smoke. These are bounded integration checks, not strength
measurements. New exact-state projection fixed the earlier 10k-history blowup
without losing future-relevant castling/EP/halfmove/repetition state.

Receipts/logs: `out/experiments/obscuro-main-integration-20261204/`.
The original P0 binary, primary paper, manifest and raw measurements remain
unchanged. This release native binary SHA-256 is
`331e5417c813360dcadc53124de3fa152de8b6331039d0ed257b47ed9e854fe1`.

## What is not yet certified

The paper's main techniques are implemented and connected; **full paper parity
and strength are not certified**. Remaining explicit qualifications:

1. Strict evaluator coverage for FoW-only actions; optional material fallback is
   approximate. Parent depth-one MultiPV and six-pawn normalization are verified.
2. Paper ambiguities/initialization choices are documented: literal empirical
   variance with selected-action samples; explorer-owned visit counts; a one-leaf evaluated public-start blueprint for the first turn; C.1 previous value is the raw prior-search continuation
   expectation conditional on entry, not a shifted margin or invented zero-CF
   current-infoset value. Prefix factors do not invent omitted physical ancestor
   gifts; gifts use the actual modeled old paths.
3. Long full-game reliability, paper-style 5-second performance/memory scaling,
   ablations and a sufficiently large balanced strength comparison. The 12-ply
   smokes do not establish these. Akshat's separate 100-game 55% result has an
   interval containing 50% and concerns his earlier profile, not this new one.
4. Native GIL-free `cf`/`cf_pruned` and the explicit frozen-pass API retain their
   documented differing zero-reach prediction schedules. The reproduction path
   uses the visited-infoset frozen schedule; these APIs are not relabeled as
   bit-identical. Legacy warm-carry flags remain noncanonical compatibility paths.

Next: run longer exact-belief games, collect performance by phase, and use
`experiments.obscuro.match` for balanced comparisons after failures are classified.
Use [the stage ledger](obscuro_stage_progress.md) and
[Jesus's worklist](../jesus_improvements.md) for historical gates and remaining work.

### First-turn correction

Every move, including the first, now uses the shared root gadgets and normal
purification. Initialization is one evaluated leaf at the known public game
start. Newly sampled first-turn states use `min(leaf_eval, public_start_eval)`;
no fabricated previous value is substituted. Two targeted regressions cover
both colours. The earlier plain-initial-game branch is no longer selected by
the reproduction driver.

### Full-game timeout correction

The former failing seed and both-colour controls now complete naturally at
120+1 clocks, 0.5-second search, strict SF14 and uncapped exact belief: three
wins, no failures. The former failing game takes 32 plies / 110.031 seconds
wall. Eleven focused state-belief/live-session tests pass.

The search deadline covers search, not exact belief construction before it.
The referee charges both. Enumeration is now substantially cheaper, but its
worst-case growth remains unbounded; no global clock guarantee or emergency
fallback is claimed. [Full report](obscuro_timeout_fix.md). This supersedes the
earlier 12-ply-only reliability status. Full ablations and reproducing published
win rates are follow-up research, not completion gates.

### Five-second performance measurement

The [paper-configured check](obscuro_performance_20261204.md) is delivered:
19 decisions across three sequential cases, including five with 256 roots.
Mean choose() 5.127s, mean tree 1,861 nodes, peak actor RSS 231.7MiB excluding SF
children; no worker errors, fallback or resource hits. The256-root subset
reaches only 2–3 plies maximum depth. Timing/depth/infoset definitions and sample
limitations are in the report. Computational parity is not established; the
profile points to Python history/value/policy/snapshot overhead around the
native solver. This supersedes the earlier unmeasured five-second status.

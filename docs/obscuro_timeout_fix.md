# Full-game timeout investigation — December 4, 2026

The failing five-game case was White seed54 against uniform-random seed104,
120+1 clocks, a 0.5-second search budget, 256-root target and three workers.
It forfeited after 24 plies. The search timer does not bound exact belief
construction before search; the referee clock includes that work.

## Changes

- Exact mode has no default feasible-state count cap. The former 100,000 limit
  was a local memory safeguard, not a paper requirement. Explicit integer caps
  or FOW_BELIEF_EXACT_LIMIT remain optional fail-fast controls, never sampling.
- Filter successors against observation bitboards before constructing histories.
- Compute canonical visibility and board placement with bitboards; share the
  actual own private history and defer opponent history construction until
  after filtering and deduplication.
- Reuse validated successor keys and states rather than reparsing/revalidating
  the whole support in both belief publication and 256-root sampling.
- Referee outcome/key functions accept optional already-computed current-state
  values; their default rules are unchanged. Empty-move checks stop on the first
  generated move instead of allocating all moves.
- Emit separate belief-update elapsed times and state counts in bot telemetry.

## Evidence

Eleven focused state-belief/live-session tests pass. New checks compare complete
state support with the independent full-history ledger for both colours, verify
canonical observations/placement/key/outcome over played positions and special
moves, preserve terminal evidence, and cover uncapped and explicit-cap modes.

The original replay reaches 418,358 feasible states at ply24. An intermediate
optimization completed that transition in 64.61 seconds versus 109.51 seconds
before the final serialization fix; the entire feasible support matched. Those
are diagnostic timings, not controlled benchmark speedups. Final full-game
results are recorded below once complete.

The initial optimization exposed the 100,000-state safeguard as an explicit
resource failure. Raising it to one million alone still produced a time forfeit.
Removing the cap does not itself establish clock safety. No emergency move policy
or truncated belief has been substituted for the paper search.

Raw settings, replays, telemetry and intermediate failures are preserved under
out/experiments/obscuro-timeout-fix-20261204/. Final-source game runs use verified/.

## Final-source results

Same 120+1 clocks, 0.5-second search, 256-root target, three workers, strict
SF14 evaluator, uncapped exact belief and 400-ply safety cap:

| Case | Engine colour / seed | Random seed | Result | Plies | Wall seconds |
| --- | --- | --- | --- | --- | --- |
| Original failing seed | White / 54 | 104 | Win, king capturable | 32 | 110.031 |
| White control | White / 50 | 100 | Win, king capturable | 10 | 3.032 |
| Black control | Black / 51 | 101 | Win, king capturable | 9 | 2.492 |

All three ended naturally, with no clock, legality, resource or process failure.
The original failing transition at ply24 retained 418,358 states and completed
in 30.825 seconds. This establishes recovery on the selected cases, not strength
or a universal clock guarantee. Exact enumeration precedes timed search and
can still grow exponentially; no emergency fallback was introduced.

Settings/source hashes and final replays: verified/settings.json,
verified/summary.json, verified/report.json and verified/game*-engine.jsonl
under the raw-output directory above.

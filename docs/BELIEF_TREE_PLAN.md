# Compact belief storage: a shared history tree instead of copied paths and a global position table

Status: plan, 2026-12-10. Scope: `vendor/misty/fow_rust/src/course_belief.rs`
(`CourseStateBelief`). The Python wrapper (`analysis/obscuro_state_belief.py`)
and its contract (exact support, representatives, key order, records,
weights, opponent queries) do not change.

## How a belief state is stored today

Each state (`CState`) holds:

| field | what | size |
|---|---|---|
| `pos` | the board (shakmaty `Board`: 8 bitboards) + side, castling rights, ep, clocks | ~96 B |
| `path` | the whole move history from the start, **copied into every state** | 2 B x ply + 16 B box + allocator overhead |
| `rel` | repetition positions since the last irreversible move, as ids into a table | 4 B x ~1-9 + 16 B box + overhead |
| `fix` | last repair along the path (Arc) | 8 B |
| `logw`, `ring` | opponent-model weight; hashes of the opponent's last 7 decisions | 8 + 56 B |

Every belief shares one `PosTable`: an **append-only** intern table of every
position any successor ever reached, keyed by `PosKey { board_fen: String, .. }`.
Each entry stores the key twice (vector and hash map, both with a heap FEN
string) plus a printable `repr` string: roughly 300-400 B per position, and
**nothing is ever removed**. During a step every candidate successor also
builds a `PosKey` with its own FEN `String`.

## Evidence that this is the memory problem

Replaying arena game zebrbf27 from our side through the native belief (no
model, the arena's 467k cap; `debug_memory` / `debug_prefixes` added for this):

| ply | states | RSS | table entries | B per state (RSS / states) |
|---|---|---|---|---|
| 41 | 135,206 | 280 MB | 69,477 | ~1.9 K |
| 43 | 344,939 | 575 MB | 211,972 | ~1.7 K |
| 49 | 369,632 | 1,188 MB | 1,186,612 | ~3.2 K |
| 55 | 368,175 | 1,667 MB | 2,474,289 | ~4.5 K |
| 61 | **2,404** | **1,686 MB** | 2,764,489 | (belief tiny, memory not returned) |
| 69 | 360,062 | 1,974 MB | 3,329,581 | ~5.5 K |
| 75 | 81,901 | 2,093 MB peak | 3,683,688 | |

The belief size is bounded by the cap, but the table grows by ~350k entries
per opponent step and never shrinks: 3.7 million positions by ply 75, about
1.2-1.5 GB of the process. Games w5ougbj2 and qn7sw9o4 show the same (2.8M
and 1.75M entries by ply 26 and 25). This is why the cap had to be set at
0.5 GiB / 1,150 B per state, why the driver needs RSS soft/hard limits and
memory trims, and why the prefetch could not afford a second belief.

## Why a tree

Histories share almost everything: the belief at ply t is the children of a
few parents at ply t-1, which are the children of fewer at t-2. Distinct
history prefixes among the live states (same replay):

| ply | states | 1 back | 2 back | 4 back | 8 back | 16 back | 32 back |
|---|---|---|---|---|---|---|---|
| 43 | 344,939 | 20,880 | 20,880 | 7,804 | 522 | 35 | 1 |
| 49 | 369,632 | 20,243 | 20,243 | 13,161 | 7,165 | 149 | 7 |
| 57 | 416,961 | 31,654 | 31,654 | 8,250 | 5,109 | 2,867 | 7 |
| 69 | 360,062 | 22,634 | 22,634 | 13,835 | 1,831 | 470 | 173 |
| w5ougbj2 26 | 374,664 | 15,709 | 15,709 | 10,036 | 4,151 | 21 | 1 |
| qn7sw9o4 21 | 370,560 | 18,688 | 18,688 | 11,872 | 5,058 | 18 | 1 |

So a tree with one node per distinct history prefix has about
states x 1.1-1.3 nodes in total, however long the game. Each node can hold
the position reached, which also replaces the repetition ids and the global
table: the repetition positions of a state are its own ancestors.

## Design

```text
Node { parent: Option<Arc<Node>>, pos: Pos, mv: u16, dec: u64, start: bool }
CState { node: Arc<Node>, logw: f64 }
```

* `pos` is the position after `mv` (the start position at the root; the
  edited position at a repair). Nodes are reference counted: when no live
  belief reaches a node it is freed, so memory follows the live beliefs.
* `start` marks where the repetition window restarts: the root, a position
  with half-move clock 0 (pawn move or capture), and a repair.
* `dec` is the decision hash of an opponent move (0 for ours); the ring of
  a state is its last 7 non-zero `dec` along the path (oldest first).
* Repetition positions (`rel`): walk from the state's node to the parent while
  the position's castling rights equal the state's, stopping after a `start`
  node. Equivalent to today's rule because the half-move clock either grows
  by one (keeping every earlier entry) or resets, and rights never come back
  (positions with the current rights are a suffix of the history).
* Merging (several histories reach the same position and repetition set):
  the map key is a 64-bit hash of the position and of the multiset of
  repetition positions, with **exact** equality checked from the nodes on a
  hash match, so no FEN strings and no table. The representative is still the
  smallest history (`history_cmp`, now walking both paths to the common
  ancestor).
* Records, opponent queries and the opponent's private events are read by
  walking the nodes (positions are stored, so no replay from the start and
  no `Fix` chain). Repairs become ordinary nodes with the edited position.
* Python key order `(fen, sorted (repr, count))` is unchanged: FEN strings
  are built for the sort as today; repetition reprs only for states whose
  FEN ties.

Expected size: node ~150 B (Pos 96 B + pointers + Arc/allocator overhead) x
~1.2 per state + 16 B per state = **about 200 B per live state, flat over
the game**, against 1.9-5.5 KB measured today. Steps also stop allocating a
FEN string per candidate and a path copy per child.

## What it enables (separately, after measuring)

* A much larger cap in the same 4 GiB (millions of states): far fewer
  memory-cap cuts, so the true board is dropped far less often.
* Keeping the "after our move" belief built during the opponent's turn and
  only filtering it on ours (the prefetch already computes the queries in
  place).
* Dropping the RSS soft/hard trims once the footprint is flat.

## Verification

* `analysis/test_obscuro_native_belief.py`: differential tests against the
  Python reference belief (support, representatives, key order, records).
* `analysis/test_obscuro_belief_cap.py`, `opponent_model/test_belief.py`:
  caps, in-place prefetch queries, model weights.
* The zebrbf27 replay: same belief sizes per ply, RSS per ply before/after.
* 20 colour-paired games at 180+2 against the previous upload (arena v5 =
  local `obscuro-v7`), per AGENTS.md tournament conditions as far as the
  MacBook allows.

## Result (implemented 2026-12-10)

Same replay of zebrbf27 (no model), the same 467k cap:

| ply | states | RSS before | RSS tree | nodes (tree) | step before | step tree |
|---|---|---|---|---|---|---|
| 43 | ~345-350k | 575 MB | 298 MB | 411k | 0.39 s | 0.15 s |
| 49 | ~368k | 1,188 MB | 522 MB | 479k | 0.47 s | 0.22 s |
| 61 | ~2.3k | 1,686 MB | 522 MB | 17k | | |
| 69 | ~361k | 1,974 MB | 524 MB | 474k | 0.50 s | 0.22 s |
| 75 | ~75k | 2,093 MB | 524 MB | 265k | 0.55 s | 0.34 s |

RSS now stops at the high-water mark of one capped step (~520 MB with the
transient merge map) instead of growing all game; nodes stay at 1.1-1.3 per
state. w5ougbj2 and qn7sw9o4: 490 MB and 670 MB peak (before: 1.85 GB by ply
26, 1.37 GB by ply 21). Belief sizes match the old engine up to subsampling
(which states a capped step keeps depends on internal order, which changed).

With the opponent model (big_v2 int8) and the in-place prefetch, the belief
time on our clock over the whole zebrbf27 game (`steps.py`): 53.2 s (arena
v7 code) -> 25.6 s (no wasted step) -> 20.9 s (in-place prefetch) -> **11.2 s**
(tree); the slowest ply 5.4 s -> 1.8 s.

Merge identity uses 64-bit hashes of the repetition positions (the position
itself is compared exactly); a collision would need two histories with the
same position whose repetition sets differ only in colliding keys.

All belief tests pass with the new engine: `analysis/test_obscuro_native_belief.py`
(differential vs the Python reference), `test_obscuro_state_belief.py`,
`test_obscuro_belief_cap.py`, `opponent_model/test_belief.py`,
`test_obscuro_native_tree.py`, `test_obscuro_root_sampling.py`,
`test_obscuro_incremental_live.py`, `test_obscuro_perf_equivalence.py`,
`bots/obscuro_native` tests.

Not done here: raising the state cap (now ~1.1 KB of RSS per capped state
at the peak, so the 0.5 GiB budget is still about right for the transient
step) and a smaller `Pos` (72-byte board + clocks).

## Measured in play (2026-12-10)

Match: the new build (prefetch fix + in-place top-512 queries + filter for
our move + tree; big_v2 int8, default fixed time plan) against the previous
upload (local `obscuro-v7` = arena v5), 20 colour-paired games at 180+2 on
the MacBook, one game at a time (no CPU pinning on macOS),
`out/experiments/tree-belief-vs-v7-20261210`:

**14 wins, 0 draws, 6 losses: 70%, about +147 Elo (95% interval 48-92%,
about -12 to +416 Elo).** 7/10 as white, 7/10 as black. No search failures,
no fallbacks, no time losses (all games ended by king capture).

Per-move telemetry (`/tmp/obscuro-*.jsonl`), new build vs the previous
upload in that match, and the model version before this work (old belief
code, big_v2, from the time-plan A/B's A side: 12 games, so its budgets
follow the adaptive plan):

| per move | new | previous upload (v7) | model version before |
|---|---|---|---|
| belief time on our clock, beliefs >= 100k states (median / max) | **0.21 s / 1.5 s** | 1.07 s / 3.0 s | 1.90 s / 7.4 s |
| belief time on our clock, all moves (mean) | 0.06 s | 0.09 s | 0.25 s |
| Stockfish leaf evaluations per move (median) | 25.5k | 24.6k | 25.2k |
| ... with beliefs >= 100k states (median) | 5.9k | 14.4k | 5.8k |
| search tree size (`model_nodes`, median) | 1.05M | 0.98M | 1.02M |
| process RSS at the move (median) | 1.89 GB | 1.77 GB | 1.62 GB |
| peak RSS per game (median) | 2.66 GB | 2.40 GB | 2.64 GB |
| clock left at game end (median) | 67 s | 64 s | 34 s (adaptive plan) |
| moves without search | 0 / 854 | 0 / 858 | 3 / 477 |

What this says:

* Belief work on our clock at large beliefs is ~9x smaller than the model
  version before (0.21 s vs 1.90 s median) and 5x smaller than v7, which has
  no model at all. That time goes back to search; the worst belief turn fell
  from 7.4 s to 1.5 s.
* In these games the belief rarely sits at the cap (states >= 100k on ~10% of
  moves), so process memory is dominated by the search tree (up to 1.5M
  nodes), not the belief: peak RSS per game did not drop. The memory gain
  shows on long capped stretches (the zebrbf27 replay above: 2.1 GB -> 520 MB
  for the belief), which is where the arena's slow turns and memory trims
  came from.
* Search volume per move is unchanged overall (same budget, ~25k leaves).
  At large beliefs the model version searches fewer leaves than v7 (5.9k vs
  14.4k) both before and after this work: its time there goes to the search
  tree's turn setup, not the belief. Next item.
* Outliers: 6 of 854 moves took 10-25 s, all in the search tree's
  `next_turn` (prepare phase 10-24 s, `prep_next_turn` 7-13 s, at 2k-372k
  states), not in the belief; the worst at 59 s on the clock. v7's worst move
  was 6.5 s. `ObscuroTree.next_turn` is not bounded by the move budget: fix
  before relying on the clock margin.

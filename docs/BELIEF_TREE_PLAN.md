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

# Submitting Obscuro to the course arena

This packages the Obscuro reproduction (incremental native tree, exact course-state
belief, Stockfish 14 depth-one leaves) as a course submission ZIP. The course
contract is the root [README](../README.md): protocol, 180+2 clock, sandbox limits
and validation.

## Build the ZIP

Needs the local setup from [SETUP_FROM_FRESH_CLONE.md](SETUP_FROM_FRESH_CLONE.md)
(cargo with the crates cached, and the Stockfish 14 source tree with its network in
`out/external/stockfish14/src`).

```bash
python bots/obscuro_native/make_submission.py
```

It writes `out/submission/obscuro/` and `out/submission/obscuro.zip`, and checks the
upload limits (128 MiB compressed, 512 MiB expanded, 10,000 entries). Upload the
ZIP on the Submit page.

## What is in the ZIP

| Path | Purpose |
| --- | --- |
| `run.sh` | Arena entry: `python3 -u bots/obscuro_native/tournament.py` |
| `build.sh` | Server build: Stockfish 14, the `fow_rust` extension, smoke checks, then deletes sources |
| `bots/obscuro_native/tournament.py` | Tournament driver (below) |
| `analysis/obscuro_*.py`, `referee.py`, `starters/shared/moves.py`, `vendor/misty/src/fow_chess/` | Python search, belief and rules code |
| `native/fow_rust/` | Rust extension source with every crate vendored (`cargo vendor`), so `cargo build --offline` works |
| `native/stockfish/src/` | Stockfish 14 source and `nn-3475407dc199.nnue`, so its Makefile does not download |
| `LICENSES/` | Misty and Stockfish GPL-3.0 texts |

`build.sh` also links the same Stockfish objects into `bin/libsf.so` (with
`sf_api.cpp` from `bots/obscuro_native/stockfish_lib`). The evaluator loads a private
copy per engine and searches in-process (`OBSCURO_SF_INPROC=0` keeps the UCI
process); the network is read from `bin/` (`NNUE_EMBEDDING_OFF`).

`make_submission.py` applies a two-line patch to `search.cpp` (`SF_PATCHES`): Stockfish 14 reads
the clock once per root move to decide whether to print progress after 3 s, and every
clock read is a slow syscall under gVisor. The patch skips that check at depth 1. Under
gVisor a MultiPV depth-1 query went from 1.33 to 0.39 ms (random positions, raw UCI), and
the UCI output on 600 positions is identical apart from `time`/`nps`.

`build.sh` picks the Stockfish `ARCH` from `/proc/cpuinfo` (`x86-64-avx2`, else
`x86-64-sse41-popcnt`, else `x86-64`). It builds Rust without maturin
(`cargo build --release --offline --locked --features pyo3/extension-module`) against
the runtime's `python3`, copies the library to `fow_rust.so`, and removes `native/`
so the build tree does not count toward the compiled bundle or the RAM-backed
workspace.

## Tournament driver

`bots/obscuro_native/tournament.py` runs the same search as
`bots/obscuro_native/arena.py`, plus the safeguards a rated game needs:

- **Never crashes out.** A failed search falls back to an observation-only move
  (take a visible king, else the best visible capture among moves that keep our
  king visibly safe). A belief step that fails, three consecutive search failures,
  or a missing Stockfish disable search for the rest of the game; the bot still
  plays legal moves.
- **Belief recovery.** When a sampled belief loses every state, its exact replay
  from the last exact belief gets 2 s (`OBSCURO_EXACT_RECOVERY_SECONDS`) and a
  sampled re-derivation another 2 s (`OBSCURO_REDERIVE_SECONDS`). If both fail, the
  belief is repaired (`CourseStateBelief.repair`): the successors of the kept states
  are edited to match the current observation (visible squares as observed, hidden
  opponent pieces moved or swapped to fit) and become a new root, provenance
  `repaired-to-current-observation`. Repaired states agree with what we see now, not
  necessarily with the whole history. `OBSCURO_BELIEF_REPAIR=0` turns this off.
  On the 10 local games with the biggest beliefs, mid-game breakdowns went from 4 of
  20 sides to 0, and the slowest belief step from 60 s to 5 s. The anchor resample
  (up to 60 s, at most a third of the clock) remains for a belief step that runs out
  of time some other way.
- **Protocol-only stdout.** Protocol lines go to a private duplicate of fd 1;
  fd 1 is pointed at stderr, so stray prints from Python, Rust or children cannot
  forfeit.
- **Clock.** Per-move time is `min(5 s, available/20 + 0.8 × increment)`; the belief
  step and the learned search overrun are subtracted from it to give the search
  budget (at least 0.3 s). Below 8 s remaining it plays the fallback move at once
  and queues belief updates, replaying them when the clock recovers.
- **Memory (4 GiB per bot).** Belief cap about 467,000 states (`--belief-memory-gb 0.5`
  at 1,150 B/state; a belief step peaks near 2.5 KB/state, measured), sampled above
  that; tree cap 1,500,000 nodes (about 0.5 KB each), SF14 evaluator caches cleared at 20,000
  positions (`OBSCURO_SF_CACHE_ENTRIES`). If resident memory passes 2.9 GiB the
  carried tree and caches are dropped; above 3.5 GiB it plays the fallback move
  and queues belief steps until memory allows a search again. These limits include
  the in-process Stockfish engines (about 0.1 GB each); they were 2.6/3.2 GiB when
  Stockfish ran as separate processes.
- **Threads.** Rayon is capped at 2 threads; one solver and two expander threads
  plus three Stockfish engines, in-process (`libsf.so`) or as UCI processes.
- Telemetry: one JSON line per move in `/tmp/obscuro-PID.jsonl`.

The research runners and their defaults are unchanged.

## Local verification

See the verification record at the end of this file for what was run before
the first upload.

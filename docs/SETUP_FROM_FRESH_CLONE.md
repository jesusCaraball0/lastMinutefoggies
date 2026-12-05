# Run our Obscuro bot from a fresh clone

This guide gets the integrated Obscuro reproduction (`bots/misty/arena.py
--profile obscuro-repro`) playing from a fresh `git clone`. Every command here
was run on an Apple Silicon Mac (macOS, arm64) on 2026-12-05 against main
`ac80885`. Linux differences are noted where they matter.

For what the profile implements and what is still uncertified, see
[OBSCURO_RUNBOOK.md](OBSCURO_RUNBOOK.md).

## 0. Prerequisites

| Need | Why | Check |
| --- | --- | --- |
| git | clone repo and Stockfish | `git --version` |
| CPython **3.11+** (tested: 3.13.12) | `fow_rust` and `misty-chess` require >= 3.11 | `python3 --version` |
| Rust + cargo (via [rustup](https://rustup.rs) or Homebrew; tested 1.99.1) | builds the native `fow_rust` extension | `cargo --version` |
| C++ toolchain (Xcode Command Line Tools on macOS: `xcode-select --install`; `build-essential` on Linux) | builds Stockfish 14 and links the extension | `g++ --version` |
| ~8 GB free RAM for games | the exact belief can grow large; the arena caps itself at ~3.5 GB | |

No weights, datasets or `out/` artifacts are needed for this bot.

## 1. Clone and create the Python environment

```bash
git clone git@github.com:jesusCaraball0/lastMinutefoggies.git fow
cd fow
python3 -m venv .venv            # must be a 3.11+ interpreter, e.g. python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e './vendor/misty[dev]' 'maturin>=1.13,<2'
```

Optional, only for training / ML analysis / `python -m experiments`:
`python -m pip install torch numpy matplotlib`.

## 2. Build the native Rust extension

```bash
cd vendor/misty/fow_rust
maturin develop --release --locked      # if conda is also active: env -u CONDA_PREFIX maturin develop --release --locked
cd ../../..
python -c "import fow_rust; print(fow_rust.__file__, hasattr(fow_rust,'ObscuroTree'), hasattr(fow_rust,'CourseStateBelief'))"
```

The path must be inside `.venv`, and both flags must print `True`. Always use
`--release`; a debug build is far too slow to play. Rerun `maturin develop`
after every change to `vendor/misty/fow_rust/src/*.rs` (or after pulling one).

## 3. Build Stockfish 14 (the pinned leaf evaluator)

```bash
mkdir -p out/external
git clone --depth 1 --branch sf_14 https://github.com/official-stockfish/Stockfish.git out/external/stockfish14
make -C out/external/stockfish14/src help          # lists ARCH values
make -C out/external/stockfish14/src -j build ARCH=apple-silicon
shasum -a 256 out/external/stockfish14/src/nn-3475407dc199.nnue
printf 'uci\nquit\n' | out/external/stockfish14/src/stockfish | head -1
```

- `ARCH` must match the CPU: `apple-silicon` on M-series Macs, e.g.
  `x86-64-avx2` (or `x86-64-bmi2` / `x86-64-modern`) on x86 Linux, `armv8` on other ARM64.
- The build downloads the network itself. The hash must be
  `3475407dc19973ea44467678634cce023d620e419770c111cc8937fe6689ec87`, and the
  last line must say `Stockfish 14`. Do not substitute another version: results
  are only comparable with SF14 + this net.
- The build takes about 10 seconds on an M-series Mac.

## 4. Environment (each new shell)

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/vendor/misty/src:$PWD"
export FOW_STOCKFISH="$PWD/out/external/stockfish14/src/stockfish"
export FOW_REQUIRE_RUST=1
```

`FOW_REQUIRE_RUST=1` makes a missing or stale extension a hard error instead of a
silent Python fallback. Don't put any old `out/external/misty-python` on `PYTHONPATH`:
it shadows the extension you just built.

## 5. Run the tests

```bash
python -m pytest -q analysis/test_obscuro*.py -p no:cacheprovider
```

Expected: **359 passed** in about 2.5 minutes on an M-series Mac. The native-tree
tests replay the recorded game in `experiments/obscuro_perf/data/game3.json`.

Rust unit tests (8 pass). On macOS the test binary must find `libpython`:

```bash
DYLD_FALLBACK_LIBRARY_PATH="$(python -c 'import sysconfig;print(sysconfig.get_config_var("LIBDIR"))')" \
  cargo test --locked --manifest-path vendor/misty/fow_rust/Cargo.toml
```

On Linux, plain `cargo test --locked --manifest-path vendor/misty/fow_rust/Cargo.toml` normally works. The full upstream suite
(`python -m pytest vendor/misty/tests -q`) has two known, tracked baseline
failures; see [obscuro_parity.md](obscuro_parity.md).

## 6. Play one game

```bash
python referee.py --trusted-local \
  --white 'python -u bots/misty/arena.py --profile obscuro-repro --budget 1 --belief-cap exact --seed 1' \
  --black 'python -u bots/random_mover/arena.py --seed 2' \
  --base-time 600 --increment 0 --max-plies 60 \
  --output out/smoke/obscuro-vs-random.json
```

It prints `1-0: King capturable; 16 plies; out/smoke/obscuro-vs-random.json` (about 10 s).
The game record (moves, observations, result) is written to the `--output` JSON.
Per-move search telemetry goes to `out/obscuro/repro/<pid>.jsonl`, or to the
path given by `--telemetry PATH`.

## 7. Run a colour-paired match

```bash
python -m experiments.obscuro.match \
  --roster experiments/obscuro/rosters/rust-obscuro-vs-random.json \
  --output out/match/local-random --pairs 1 --seed 1 \
  --base-time 3600 --increment 0 --max-plies 120 --workers 1
```

This one pair takes about 30 s, and `summary.json` reports `first_score: 1.0` (Obscuro won both games).
Each pair plays both colours. `--resume` continues an interrupted output. Rosters:

| Roster | Opponent |
| --- | --- |
| `rust-obscuro-vs-random.json` | random mover, 1 s budget: sanity check |
| `rust-obscuro-vs-misty.json` | Misty v1.6 from this checkout with original seeding (`FOW_MISTY_LEGACY_SEED=1`), 5 s each |
| `rust-obscuro-vs-misty-original.json` | the genuine pre-`6a65ea0` Misty. It uses hard-coded `/home/user/misty-orig*` paths for a **separate checkout with its own `fow_rust` build**, so edit those paths first |

Use a fresh `--output` directory for every new experiment configuration.
Each game uses several cores: the default is 1 solver + 2 expander threads plus
Stockfish processes. Keep `--workers` low on a laptop.

## Key settings

| Setting | Default | Meaning |
| --- | --- | --- |
| `--budget SECONDS` | required | Nominal search time per move |
| `--belief-cap exact\|N` | required | `exact` enumerates the full belief. An integer is a fail-fast state limit, not a truncation |
| `--repro-workers 1\|3` | 3 | 3 = 1 solver + 2 expanders; 1 = deterministic sequential reference |
| `--repro-max-nodes` | 2000000 | Tree node safety bound |
| `OBSCURO_NATIVE_TREE` | `1` | Rust search tree; `0` = Python reference tree (slow) |
| `OBSCURO_NATIVE_CARRY` | `1` | Build the next turn's tree from the previous one (paper carryover); `0` disables |
| `OBSCURO_BELIEF_SAMPLE` | set to `1` by the arena | When the belief exceeds its memory cap, sample roots instead of forfeiting |
| `OBSCURO_EXPAND_FRACTION` | `.9` | Fraction of the budget spent expanding before the final solve |
| `FOW_BELIEF_EXACT_LIMIT` | unset | Optional state limit when `--belief-cap exact` |
| `FOW_MISTY_LEGACY_SEED` | unset | `1` = Misty v1.6's original seeding, for the Misty baseline only |

## Troubleshooting

- **`maturin failed: Both VIRTUAL_ENV and CONDA_PREFIX are set`** (conda/miniforge
  installed, base env auto-activated): run `env -u CONDA_PREFIX maturin develop --release --locked`,
  or `conda deactivate` before activating `.venv`.
- **`ModuleNotFoundError: fow_rust`, or `Rebuild the integrated Rust extension; missing: ...`**:
  the extension wasn't built into the interpreter you're running. Check that
  `which python` is `.venv/bin/python`, then rerun step 2.
- **Missing `_Py...` symbols on import**: the extension was built for a different
  Python. Rebuild it inside this venv, and remove old paths from `PYTHONPATH`.
- **`requires-python >=3.11` or pip resolution errors**: the venv was created
  with an older Python. Recreate it with a 3.11+ interpreter.
- **Stockfish not found / no move output**: check that `FOW_STOCKFISH` is an
  absolute path to an executable, and that the `printf 'uci...'` check in step 3 works.
- **`cargo test`: `Library not loaded: @rpath/libpython3.x.dylib`** (macOS): use the
  `DYLD_FALLBACK_LIBRARY_PATH` form from step 5. Don't use `DYLD_LIBRARY_PATH`:
  with conda's lib dir it breaks Homebrew cargo itself (`Symbol not found: _iconv`).
- **`FileNotFoundError: experiments/obscuro_perf/data/game3.json`**: your checkout
  predates the committed fixture. Pull, or note that the root `.gitignore` ignores
  `*.json`, so new JSON fixtures need `git add -f`.

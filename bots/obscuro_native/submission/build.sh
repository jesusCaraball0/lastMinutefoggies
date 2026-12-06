#!/bin/bash
# Builds the Obscuro submission in the course sandbox: offline, Linux amd64,
# 2 cores, 5-minute limit. Produces bin/stockfish (+ its pinned network) and
# fow_rust.so, then deletes sources and build trees so the workspace (RAM)
# and the compiled bundle stay small.
set -euo pipefail
cd "$(dirname "$0")"
started=$(date +%s)
JOBS=${JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 2)}
PY=$(command -v python3)
NET=nn-3475407dc199.nnue
mkdir -p bin

# --- Stockfish 14 (the paper's pinned leaf evaluator) ---
if [ "$(uname -s)" = Darwin ]; then
    if [ "$(uname -m)" = arm64 ]; then ARCH=apple-silicon; else ARCH=x86-64-modern; fi
else
    flags=" $(grep -m1 '^flags' /proc/cpuinfo 2>/dev/null | cut -d: -f2) "
    if [[ $flags == *" avx2 "* && $flags == *" popcnt "* ]]; then ARCH=x86-64-avx2
    elif [[ $flags == *" sse4_1 "* && $flags == *" popcnt "* ]]; then ARCH=x86-64-sse41-popcnt
    else ARCH=x86-64
    fi
fi
ARCH=${SF_ARCH:-$ARCH}
echo "[build] stockfish ARCH=$ARCH jobs=$JOBS"
# Objects are shared by the UCI binary and the in-process library libsf.so
# (bots/obscuro_native/stockfish_lib): position-independent, hidden symbols,
# network loaded from bin/ instead of embedded.
SF_FLAGS="-fPIC -fvisibility=hidden -DNNUE_EMBEDDING_OFF"
make -C native/stockfish/src -j"$JOBS" build ARCH="$ARCH" EXTRACXXFLAGS="$SF_FLAGS" > native/stockfish-build.log 2>&1 \
    || { tail -40 native/stockfish-build.log; exit 1; }
SF_LIB_SRCS="$(sed -n '/^SRCS = /,/[^\\]$/p' native/stockfish/src/Makefile | sed 's/^SRCS = //; s/\\//g' | tr -s ' \n' ' ' | sed 's/ main\.cpp / /') sf_api.cpp"
make -C native/stockfish/src -j"$JOBS" build ARCH="$ARCH" EXTRACXXFLAGS="$SF_FLAGS" EXE=libsf.so \
    EXTRALDFLAGS="-shared" SRCS="$SF_LIB_SRCS" >> native/stockfish-build.log 2>&1 \
    || { tail -40 native/stockfish-build.log; exit 1; }
cp native/stockfish/src/stockfish bin/stockfish
cp native/stockfish/src/libsf.so bin/libsf.so
# One file per engine (Stockfish's globals are per loaded file), made here
# because /tmp may be noexec and the runtime directory read-only.
for k in 0 1 2 3 4 5 6 7; do cp bin/libsf.so bin/libsf-$k.so; done
cp native/stockfish/src/$NET bin/$NET
echo "[build] stockfish done after $(( $(date +%s) - started ))s"

# --- fow_rust native extension (vendored crates, no network) ---
if [ "$(uname -s)" = Darwin ]; then
    export RUSTFLAGS="${RUSTFLAGS:-} -C link-arg=-undefined -C link-arg=dynamic_lookup"
    LIB=libfow_rust.dylib
else
    LIB=libfow_rust.so
fi
( cd native/fow_rust && PYO3_PYTHON="$PY" cargo build --release --offline --locked \
      --features pyo3/extension-module -j "$JOBS" )
cp native/fow_rust/target/release/$LIB fow_rust.so
echo "[build] fow_rust done after $(( $(date +%s) - started ))s"

# --- drop sources and build trees (bundle and workspace size) ---
rm -rf native

# --- smoke checks ---
printf 'uci\nquit\n' | bin/stockfish | grep -q '^id name Stockfish 14' \
    || { echo "[build] stockfish smoke failed"; exit 1; }
"$PY" - <<'PY'
import sys
sys.path[:0] = ['.', 'vendor/misty/src']
import fow_rust
missing = [n for n in ('ObscuroTree', 'CourseStateBelief') if not hasattr(fow_rust, n)]
missing += [n for n in ('add_chance_node', 'equilibrium_pass_frozen', 'promote_node')
            if not hasattr(fow_rust.EqEngine, n)]
if missing:
    raise SystemExit('[build] fow_rust missing: ' + ', '.join(missing))
import analysis.obscuro_incremental_live, analysis.obscuro_state_belief, analysis.obscuro_chess_eval
print('[build] python %s, fow_rust and search modules import' % sys.version.split()[0])
import os
fen = 'r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4'
lib = fow_rust.ObscuroSfEvaluator('bin/stockfish')
os.environ['OBSCURO_SF_INPROC'] = '0'
uci = fow_rust.ObscuroSfEvaluator('bin/stockfish')
del os.environ['OBSCURO_SF_INPROC']
if 'in-process' not in lib.name():
    print('[build] WARNING: in-process stockfish unavailable, using the UCI process')
elif lib.value(fen, True) != uci.value(fen, True):
    raise SystemExit('[build] in-process stockfish differs from UCI')
else:
    print('[build] in-process stockfish matches UCI')
PY
echo "[build] finished in $(( $(date +%s) - started ))s"

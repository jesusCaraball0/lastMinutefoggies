#!/bin/bash
# Model-version match on a Mac: new bot (opponent model + carry-weighted + KL
# gadget with belief priors) vs the deployed bot, 20 games at 180+2.
#
#   ./mm                      # uses out/opponent/big_v2/best.pt
#   ./mm path/to/best.pt      # another checkpoint
#
# Steps: set up what's missing (Rust engine, Stockfish 14, onnxruntime),
# export the checkpoint to int8 ONNX, run opponent_model.kl_check (stops here
# if the KL gadget is not using the model's belief priors), play the match
# (resumable: run ./mm again to continue), then check the KL gadget was on in
# the match telemetry. Keeps the Mac awake while it runs.
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$PWD
CKPT=${1:-out/opponent/big_v2/best.pt}
[ -f "$CKPT" ] || { echo "no checkpoint at $CKPT"; exit 1; }
RUN=$(basename "$(dirname "$CKPT")")
OUT=out/experiments/model-version-$RUN-vs-deployed
SF=$ROOT/out/external/stockfish14/src/stockfish

source .venv/bin/activate
export PYTHONPATH="$ROOT/vendor/misty/src:$ROOT" FOW_STOCKFISH="$SF"

echo "== setup"
python -c "import onnxruntime, onnx" 2>/dev/null || pip install -q onnxruntime onnx
python -c "import fow_rust as f; f.ObscuroTree.set_kl_gadget; f.CourseStateBelief.opponent_queries; f.CourseStateBelief.internal_logw; f.CourseStateBelief.advance_own_unfiltered; f.CourseStateBelief.opponent_queries_after; f.CourseStateBelief.filter" 2>/dev/null || {
    echo "building the Rust engine (a few minutes)"
    command -v cargo >/dev/null || { echo "needs the Rust toolchain (rustup.rs), then run ./mm again"; exit 1; }
    python -c "import maturin" 2>/dev/null || pip install -q maturin
    (cd vendor/misty/fow_rust && env -u CONDA_PREFIX maturin develop --release --locked)
}
if [ ! -x "$SF" ]; then
    echo "building Stockfish 14"
    [ -d out/external/stockfish14 ] || git clone -q --depth 1 --branch sf_14 \
        https://github.com/official-stockfish/Stockfish.git out/external/stockfish14
    make -s -C out/external/stockfish14/src -j build ARCH=apple-silicon >/dev/null
fi

echo "== export $CKPT"
ONNX=$(dirname "$CKPT")/opponent.onnx
INT8=$(dirname "$CKPT")/opponent_int8.onnx
[ "$INT8" -nt "$CKPT" ] || python -m opponent_model.export "$CKPT" "$ONNX" --int8

echo "== KL check (real model, same settings as the match)"
python -m opponent_model.kl_check "$INT8" --stockfish "$SF"

echo "== match -> $OUT"
mkdir -p "$OUT"
python - "$(cd "$(dirname "$INT8")" && pwd)/$(basename "$INT8")" "$OUT/roster.json" <<'EOF'
import json, sys
model, dst = sys.argv[1:]
def bot(label, extra):
    return {"label": label, "type": "command", "argv": [
        "env", "FOW_REQUIRE_RUST=1", "OBSCURO_SF_INPROC=0", "python", "-u",
        "{root}/bots/obscuro_native/tournament.py",
        "--stockfish", "{root}/out/external/stockfish14/src/stockfish", "--seed", "{seed}"] + extra}
json.dump({"_note": "written by ./mm", "players": [
    # Telemetry on (default /tmp/obscuro-PID.jsonl) so the KL prior can be checked.
    bot("model version (carry-weighted + KL belief priors) + " + model, ["--opponent-model", model]),
    bot("deployed defaults (carry, Resolve/Maxmargin, uniform belief)", ["--telemetry", "-"]),
]}, open(dst, "w"), indent=2)
EOF
touch "$OUT/.started"
caffeinate -i python -m experiments.obscuro.match --roster "$OUT/roster.json" --output "$OUT" \
    --pairs 10 --seed 1 --base-time 180 --increment 2 --workers 1 --resume

echo "== KL in the match telemetry"
python - "$OUT" <<'EOF'
import json, pathlib, sys
out = pathlib.Path(sys.argv[1])
since = (out / ".started").stat().st_mtime
games = moves = kl = 0
for f in pathlib.Path("/tmp").glob("obscuro-*.jsonl"):
    if f.stat().st_mtime < since:
        continue
    rows = [json.loads(l) for l in f.open() if l.strip()]
    ident = next((r for r in rows if r.get("kind") == "identity"), {})
    if ident.get("root_gadget") != "kl":
        continue
    games += 1
    for r in rows:
        if r.get("kind") == "commit":
            moves += 1
            cov = ((r.get("search_status") or {}).get("coverage") or {})
            kl += bool(cov.get("belief_prior_groups"))
print("model-version games with telemetry: %d, moves: %d, moves with belief-prior KL: %d" % (games, moves, kl))
EOF

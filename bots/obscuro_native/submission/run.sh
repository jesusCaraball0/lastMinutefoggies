#!/bin/bash
# Course arena entry point for the Obscuro reproduction (see tournament.py).
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=2
# With a bundled opponent model (make_submission.py --opponent-model), weight
# the belief by it.
if [ -f models/opponent.onnx ]; then
    exec python3 -u bots/obscuro_native/tournament.py --opponent-model models/opponent.onnx
fi
exec python3 -u bots/obscuro_native/tournament.py

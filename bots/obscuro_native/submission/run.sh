#!/bin/bash
# Course arena entry point for the Obscuro reproduction (see tournament.py).
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=2
# With a bundled opponent model (make_submission.py --opponent-model), weight
# the belief by it. tournament.py then defaults to the model version: tree
# reuse + 256 roots, half the top-up by model weight, KL gadget whose prior is
# each root group's model mass.
if [ -f models/opponent.onnx ]; then
    exec python3 -u bots/obscuro_native/tournament.py --opponent-model models/opponent.onnx
fi
exec python3 -u bots/obscuro_native/tournament.py

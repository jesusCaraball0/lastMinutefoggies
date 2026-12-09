#!/bin/bash
# Course arena entry point for the Obscuro reproduction (see tournament.py).
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=2
# With a bundled opponent model (make_submission.py --opponent-model), weight
# the belief by it. Only fresh root sampling (64 by weight + 64 uniform) reads
# the weights, so the model goes with fresh roots and the KL gadget.
if [ -f models/opponent.onnx ]; then
    exec python3 -u bots/obscuro_native/tournament.py --opponent-model models/opponent.onnx \
        --root-sampling fresh --root-gadget kl
fi
exec python3 -u bots/obscuro_native/tournament.py

"""Uniform random mover on the course private wire.

The Obscuro paper's sanity baseline (Section 4: Obscuro won 1000 of 1000
games against a random opponent). Picks uniformly among the executable
moves the observation tracker allows.
"""
import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'vendor/misty/src'))

from starters.shared.moves import OBSERVATION_CHARACTERS, ObservationTracker, candidates


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, required=True)
    args = p.parse_args(argv)
    rng = random.Random(args.seed)
    if sys.stdin.readline().strip() != 'fow':
        raise ValueError('Expected fow wire header')
    color, _base, _increment = sys.stdin.readline().split()
    side = color == 'w'
    tracker = ObservationTracker(side)
    print('ready', flush=True)
    for raw in sys.stdin:
        line = raw.strip()
        if len(line) == 64 and set(line) <= OBSERVATION_CHARACTERS:
            tracker.observe(line)
            continue
        legal = candidates(tracker.current, side, tracker.rights,
                           tracker.previous, apply_king_safety=False)[1]
        move = rng.choice(sorted(legal, key=lambda m: m.uci()))
        tracker.record_move(move)
        print('move ' + move.uci(), flush=True)


if __name__ == '__main__':
    main()

"""Experimental bounded native Obscuro integration on the course private wire.

Not the production Misty profile and not a GT-CFR benchmark reproduction.
Resource exhaustion is an explicit error; there is no policy veto or fallback bot.
"""
import argparse
from dataclasses import asdict
from fractions import Fraction
import json
import os
from pathlib import Path
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'vendor/misty/src'))

from analysis.obscuro_chess_game import ExactBelief
from analysis.obscuro_state_belief import ExactStateBelief, NativeStateBelief
from analysis.obscuro_chess_eval import ChessEvaluator
from analysis.obscuro_live import NativeChessSession
from analysis.obscuro_incremental_live import IncrementalChessSession
from analysis.obscuro_root_sampling import add_root_arguments, session_root_kwargs
from starters.shared.moves import OBSERVATION_CHARACTERS, ObservationTracker, candidates
import chess


NATIVE_BELIEF_BYTES_PER_STATE = 1150


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stockfish', type=Path, required=True)
    p.add_argument('--evaluator-fallback', choices=('error', 'material'), default='error')
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--horizon', type=int, default=2)
    p.add_argument('--search-mode', choices=('incremental', 'layered'), default='incremental')
    p.add_argument('--min-roots', type=int, default=256)
    add_root_arguments(p)
    p.add_argument('--iterations', type=int, default=10000000)
    p.add_argument('--search-seconds', type=float, default=5.0)
    p.add_argument('--workers', type=int, choices=(1, 3), default=3)
    p.add_argument('--max-histories', type=int, default=10000)
    p.add_argument('--max-states', type=int, default=None,
                   help='optional fail-fast state limit; default is uncapped exact enumeration')
    p.add_argument('--belief-memory-gb', type=float, default=3.5,
                   help='native belief memory budget when --max-states is unset (about 1,150 bytes/state measured)')
    p.add_argument('--belief-backend', choices=('native', 'python'), default='native',
                   help='exact course-state belief: Rust (default) or the Python reference; identical support')
    p.add_argument('--max-nodes', type=int, default=250000)
    p.add_argument('--telemetry', type=Path, required=True)
    args = p.parse_args(argv)
    # Over the state cap, advance a random subset instead of forfeiting.
    os.environ.setdefault('OBSCURO_BELIEF_SAMPLE', '1')
    if sys.stdin.readline().strip() != 'fow':
        raise ValueError('Expected fow wire header')
    color, base, increment = sys.stdin.readline().split()
    if color not in ('w', 'b'):
        raise ValueError('Invalid private wire color')
    side = color == 'w'
    state_belief = NativeStateBelief if args.belief_backend == 'native' else ExactStateBelief
    # The native belief needs an explicit cap; uncapped Python enumeration keeps None.
    # Measured on game3 replays: the Rust belief holds about 1,150 bytes per
    # state (RSS). The paper keeps the full set P uncapped; this only turns the
    # memory budget into an explicit state cap for the native backend.
    max_states = (args.max_states if args.max_states is not None or args.belief_backend == 'python'
                  else int(args.belief_memory_gb * 2**30 / NATIVE_BELIEF_BYTES_PER_STATE))
    belief = (state_belief.initial(side, max_states=max_states)
              if args.search_mode == 'incremental' else
              ExactBelief.initial(side, max_histories=args.max_histories))
    tracker = ObservationTracker(side)
    evaluator = ChessEvaluator(args.stockfish, fallback=args.evaluator_fallback)
    session = (IncrementalChessSession(evaluator=evaluator, max_nodes=args.max_nodes,
                                      seed=args.seed, min_roots=args.min_roots, workers=args.workers,
                                      **session_root_kwargs(args))
               if args.search_mode == 'incremental' else
               NativeChessSession(evaluator=evaluator, horizon=args.horizon,
                                  max_nodes=args.max_nodes, seed=args.seed))
    args.telemetry.parent.mkdir(parents=True, exist_ok=True)
    try:
        with args.telemetry.open('w') as log:
            print(json.dumps(dict(kind='identity', profile='obscuro-'+args.search_mode+'-dev', search_mode=args.search_mode, workers=args.workers if args.search_mode == "incremental" else 1,
                evaluator=evaluator.identity(), horizon=args.horizon, seed=args.seed,
                max_nodes=args.max_nodes, max_histories=args.max_histories, max_states=max_states,
                belief_backend=args.belief_backend, belief_memory_gb=args.belief_memory_gb,
                search_seconds=args.search_seconds, iterations=args.iterations)), file=log, flush=True)
            print('ready', flush=True)
            pending, initial, ply, last_move = [], True, 0, None
            for raw in sys.stdin:
                line = raw.strip()
                if len(line) == 64 and set(line) <= OBSERVATION_CHARACTERS:
                    pending.append(line)
                    continue
                remaining = float(line)
                started = time.monotonic()
                if not pending:
                    raise ValueError('Clock prompt without private observation')
                belief_started = time.monotonic()
                for view in pending:
                    tracker.observe(view)
                    if initial:
                        if view != belief.current_observation:
                            raise ValueError('First observation disagrees with known public initial state')
                        initial = False
                    else:
                        own = (ply % 2 == 0) == side
                        belief_started = time.monotonic()
                        belief = belief.advance(view, own_action=last_move if own else None)
                        ply += 1
                        print(json.dumps(dict(kind='belief_update', ply=ply,
                            elapsed_seconds=time.monotonic()-belief_started,
                            states=belief.size, own_transition=own)), file=log, flush=True)
                pending.clear()
                belief_seconds = time.monotonic()-belief_started
                legal = candidates(tracker.current, side, tracker.rights,
                                   tracker.previous, apply_king_safety=False)[1]
                available = max(.001, remaining-(time.monotonic()-started)-.1)
                # Clock-aware cap (paper 3.4: budget set from remaining clock).
                # With a generous clock this is the flat --search-seconds; near the
                # end of a 3+2 game it shrinks so the bot cannot flag.
                share = max(.05, available/20 + .8*float(increment))
                budget = min(args.search_seconds, share, available) if args.search_seconds is not None else None
                result = session.choose(belief, [m.uci() for m in legal],
                    iterations=args.iterations, budget_seconds=budget)
                print(json.dumps(dict(kind='commit', ply=ply, clock=remaining,
                    result=asdict(result), search_status=getattr(session, 'last_search_status', {}),
                    evaluator=evaluator.identity(), belief_seconds=belief_seconds,
                    peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024), default=str), file=log, flush=True)
                chosen = chess.Move.from_uci(result.move)
                if chosen not in legal:
                    raise ValueError('Commit outside executable legal set')
                tracker.record_move(chosen)
                last_move = result.move
                print('move '+result.move, flush=True)
    finally:
        evaluator.close()


if __name__ == '__main__':
    main()

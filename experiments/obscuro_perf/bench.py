"""Fixed-trajectory throughput benchmark for the obscuro-repro search.

Replays the recorded game3 transcript (White seed54 vs uniform-random seed104
from docs/obscuro_performance_20261204.md) and runs IncrementalChessSession.choose
at every White decision with the paper configuration (5 s, 256 roots, 1 solver +
2 expanders, strict SF14). The recorded game move is then played regardless of
the engine's choice (resetting the carried blueprint when they differ), so every source version searches the same positions and
beliefs. The session persists across turns so carryover is exercised.

Usage (repo root, rebuilt fow_rust importable):
  FOW_STOCKFISH=... python experiments/obscuro_perf/bench.py --label NAME [--budget 5] [--plies 20]
"""
import argparse, json, os, resource, statistics, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'vendor/misty/src'))

import chess
from analysis.obscuro_chess_eval import ChessEvaluator
from analysis.obscuro_incremental_live import IncrementalChessSession
from analysis.obscuro_state_belief import ExactStateBelief
from starters.shared.moves import ObservationTracker, candidates


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--label', required=True)
    p.add_argument('--budget', type=float, default=5.0)
    p.add_argument('--plies', type=int, default=20)
    p.add_argument('--belief', choices=('python', 'native'), default='python')
    p.add_argument('--carry', action='store_true',
                   help='keep the blueprint even when the recorded move differs (exercises the zero-reach fallback)')
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--game', default=str(Path(__file__).parent / 'data/game3.json'))
    p.add_argument('--out', default=str(Path(__file__).parent / 'results'))
    a = p.parse_args()
    frames = json.loads(Path(a.game).read_text())['frames'][:a.plies + 1]
    evaluator = ChessEvaluator(os.environ['FOW_STOCKFISH'])
    session = IncrementalChessSession(evaluator=evaluator, max_nodes=2_000_000, seed=54,
                                      min_roots=256, workers=a.workers)
    belief = ExactStateBelief.initial(True, max_states=None) if 'max_states' in ExactStateBelief.initial.__code__.co_varnames else ExactStateBelief.initial(True)
    if a.belief == 'native':
        from analysis.obscuro_state_belief import NativeStateBelief
        belief = NativeStateBelief.initial(True, max_states=1000000)
    tracker = ObservationTracker(True)
    tracker.observe(frames[0]['white'])
    rows = []
    try:
        for ply in range(len(frames) - 1):
            frame, nxt = frames[ply], frames[ply + 1]
            if ply % 2 == 0:  # White (engine) decision before frame ply+1's move
                legal = candidates(tracker.current, True, tracker.rights, tracker.previous,
                                   apply_king_safety=False)[1]
                t = time.monotonic()
                r = session.choose(belief, [m.uci() for m in legal], iterations=10_000_000,
                                   budget_seconds=a.budget)
                s = session.last_search_status
                w = s.get('worker_status') or {}
                rows.append(dict(ply=ply, belief=len(belief.histories), nodes=r.model_nodes,
                    iterations=r.iterations, publications=w.get('publications'),
                    retained=s.get('retained_nodes'), sampled=s.get('sampled_roots'),
                    max_depth=s.get('max_frontier_depth'), mean_depth=s.get('mean_leaf_frontier_depth'),
                    infosets=s.get('acting_infosets'), setup=s.get('setup_seconds'),
                    post=s.get('post_search_seconds'), choose=time.monotonic() - t,
                    engine_move=r.move, game_move=nxt['move'], mode=r.mode))
                print(json.dumps(rows[-1]), flush=True)
                move = nxt['move']
                rows[-1]['retention_reset'] = s.get('retention_reset')
                if r.move != move and not a.carry:
                    # The engine's tree has no positive-reach continuation for a
                    # move it did not choose; carryover would be undefined. Reset
                    # the blueprint so throughput is still measured on this trajectory.
                    if hasattr(session, 'reset_blueprint'):
                        session.reset_blueprint()
                    else:
                        session.saved, session.records, session.previous_value = None, {}, None
                    rows[-1]['reset_after'] = True
                tracker.record_move(chess.Move.from_uci(move))
                tracker.observe(nxt['white'])
                belief = belief.advance(nxt['white'], own_action=move)
            else:
                tracker.observe(nxt['white'])
                belief = belief.advance(nxt['white'])
    finally:
        evaluator.close()
    keys = ['nodes', 'iterations', 'publications', 'retained', 'max_depth', 'infosets', 'choose']
    big = [r for r in rows if r['belief'] >= 256]
    summary = dict(label=a.label, budget=a.budget, workers=a.workers, decisions=len(rows),
        mean={k: statistics.mean(r[k] or 0 for r in rows) for k in keys},
        mean_256={k: statistics.mean(r[k] or 0 for r in big) for k in keys} if big else {},
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, rows=rows)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / (a.label + '.json')).write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k != 'rows'}, indent=2))


if __name__ == '__main__':
    main()

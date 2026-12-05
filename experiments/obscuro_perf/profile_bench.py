"""cProfile one choose() at a fixed game3 decision (default ply 14, 256 roots)."""
import argparse, cProfile, json, os, pstats, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'vendor/misty/src'))
import chess
from analysis.obscuro_chess_eval import ChessEvaluator
from analysis.obscuro_incremental_live import IncrementalChessSession
from analysis.obscuro_state_belief import ExactStateBelief
from starters.shared.moves import ObservationTracker, candidates
p = argparse.ArgumentParser(); p.add_argument('--ply', type=int, default=14); p.add_argument('--workers', type=int, default=1)
p.add_argument('--budget', type=float, default=5); p.add_argument('--top', type=int, default=30)
a = p.parse_args()
frames = json.loads((Path(__file__).parent / 'data/game3.json').read_text())['frames']
b = ExactStateBelief.initial(True); tr = ObservationTracker(True); tr.observe(frames[0]['white'])
for ply in range(a.ply):
    f = frames[ply + 1]
    if ply % 2 == 0:
        tr.record_move(chess.Move.from_uci(f['move']))
    tr.observe(f['white'])
    b = b.advance(f['white'], **({'own_action': f['move']} if ply % 2 == 0 else {}))
legal = candidates(tr.current, True, tr.rights, tr.previous, apply_king_safety=False)[1]
e = ChessEvaluator(os.environ['FOW_STOCKFISH'])
try:
    s = IncrementalChessSession(evaluator=e, max_nodes=2000000, seed=54, min_roots=256, workers=a.workers)
    pr = cProfile.Profile(); pr.enable()
    r = s.choose(b, [m.uci() for m in legal], iterations=10_000_000, budget_seconds=a.budget)
    pr.disable()
    pr.dump_stats('/tmp/obscuro_profile.out')
    print('belief', len(b.histories), 'nodes', r.model_nodes, 'iters', r.iterations)
    ws = s.last_search_status.get('worker_status') or {}
    print('workers', {k: ws.get(k) for k in ('attempts','select_none','duplicates','evaluations','publications')})
    pstats.Stats(pr).sort_stats('tottime').print_stats(a.top)
    pstats.Stats(pr).sort_stats('cumtime').print_stats(a.top)
finally:
    e.close()

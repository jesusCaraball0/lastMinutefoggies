from pathlib import Path
import sys,json,cProfile,pstats
ROOT=Path.cwd();sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'vendor/misty/src'))
from analysis.obscuro_chess_eval import ChessEvaluator
from analysis.obscuro_incremental_live import IncrementalChessSession
from analysis.obscuro_state_belief import ExactStateBelief
from starters.shared.moves import ObservationTracker,candidates
import chess
RUN=ROOT/'out/experiments/obscuro-performance-20261204'
frames=json.loads((RUN/'game3.json').read_text())['frames'][:15]
b=ExactStateBelief.initial(True);tracker=ObservationTracker(True);tracker.observe(frames[0]['white'])
for ply,f in enumerate(frames[1:],1):
 if ply%2:tracker.record_move(chess.Move.from_uci(f['move']))
 tracker.observe(f['white'])
 b=b.advance(f['white'],**({'own_action':f['move']} if ply%2 else {}))
legal=candidates(tracker.current,True,tracker.rights,tracker.previous,apply_king_safety=False)[1]
e=ChessEvaluator(ROOT/'out/external/stockfish14/src/stockfish')
try:
 s=IncrementalChessSession(evaluator=e,max_nodes=2000000,seed=54,min_roots=256,workers=1)
 p=cProfile.Profile();p.enable();r=s.choose(b,[m.uci() for m in legal],iterations=10000000,budget_seconds=5);p.disable()
 p.dump_stats(str(RUN/'single-thread.prof'))
 with (RUN/'single-thread-profile.txt').open('w') as f:
  print('Cold-start diagnostic at game3 ply14; single-worker diagnostic cProfile. Different schedule from the measured three-worker runs. Not part of performance averages.',file=f)
  pstats.Stats(p,stream=f).sort_stats('cumtime').print_stats(22)
  pstats.Stats(p,stream=f).sort_stats('tottime').print_stats(12)
 (RUN/'single-thread-case.json').write_text(json.dumps(dict(belief_states=len(b.histories),nodes=r.model_nodes,iterations=r.iterations,status=s.last_search_status),indent=2)+'\n')
finally:e.close()

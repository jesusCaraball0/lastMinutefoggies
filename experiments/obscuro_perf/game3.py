from pathlib import Path
import json,os,sys,time
ROOT=Path.cwd();sys.path.insert(0,str(ROOT))
from referee import run_match
RUN=ROOT/'out/experiments/obscuro-performance-20261204'
PYTHON=str(ROOT/'out/experiments/obscuro-main-integration-20261204/runtime/bin/python')
os.environ.update(PYTHONPATH=str(ROOT/'vendor/misty/src')+':'+str(ROOT),FOW_STOCKFISH=str(ROOT/'out/external/stockfish14/src/stockfish'),FOW_REQUIRE_RUST='1')
os.environ.pop('FOW_BELIEF_EXACT_LIMIT',None)
settings=json.loads((RUN/'settings.json').read_text());settings['seeds'].append(dict(engine=54,opponent=104,side='white',max_plies=20));(RUN/'settings.json').write_text(json.dumps(settings,indent=2)+'\n')
engine=[PYTHON,'-u',str(ROOT/'bots/misty/arena.py'),'--profile','obscuro-repro','--budget','5','--belief-cap','exact','--seed','54','--telemetry',str(RUN/'game3-engine.jsonl')]
opponent=[PYTHON,'-u',str(ROOT/'uniform_random.py'),'--seed','104']
t=time.monotonic();r=run_match(engine,opponent,base=1800,increment=5,max_plies=20,match_id='obscuro-performance-3',white_name='obscuro-repro',black_name='uniform-random')
(RUN/'game3.json').write_text(json.dumps(r,indent=2)+'\n')
row=dict(game=3,side='white',result=r['result'],reason=r['reason'],plies=len(r['frames'])-1,wall_seconds=time.monotonic()-t,failed_side=r.get('failedSide'),diagnostics=r.get('privateDiagnostics',{}))
rows=json.loads((RUN/'games.json').read_text());rows.append(row);(RUN/'games.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(row),flush=True)

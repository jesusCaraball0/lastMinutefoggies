from pathlib import Path
import hashlib,json,os,platform,sys,time,subprocess
ROOT=Path.cwd();sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'vendor/misty/src'))
from referee import run_match
import fow_rust
RUN=ROOT/'out/experiments/obscuro-performance-20261204'
PYTHON=str(ROOT/'out/experiments/obscuro-main-integration-20261204/runtime/bin/python')
os.environ['PYTHONPATH']=str(ROOT/'vendor/misty/src')+':'+str(ROOT)
os.environ['FOW_STOCKFISH']=str(ROOT/'out/external/stockfish14/src/stockfish')
os.environ['FOW_REQUIRE_RUST']='1'
os.environ.pop('FOW_BELIEF_EXACT_LIMIT',None)
sourcefiles=sorted((ROOT/'analysis').glob('obscuro_*.py'))+[ROOT/'referee.py',ROOT/'bots/misty/arena.py',ROOT/'bots/obscuro_native/arena.py',ROOT/'vendor/misty/fow_rust/src/lib.rs']
settings=dict(purpose='small live paper-configured computational sample, not strength',search_seconds=5,workers=3,min_roots=256,exact_state_limit=None,max_nodes=2000000,base=1800,increment=5,max_plies=40,sequential_games=True,opponent='uniform_random',seeds=[dict(engine=50,opponent=100,side='white'),dict(engine=51,opponent=101,side='black')],python=sys.version,platform=platform.platform(),machine=platform.machine(),processor=platform.processor(),logical_cpus=os.cpu_count(),native_path=fow_rust.__file__,native_sha256=hashlib.sha256(Path(fow_rust.__file__).read_bytes()).hexdigest(),git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sourcefiles},rss_definition='actor process lifetime peak RSS incl Python/Rust; external Stockfish processes excluded')
(RUN/'settings.json').write_text(json.dumps(settings,indent=2)+'\n')
rows=[]
for i,side in enumerate(('white','black'),1):
 engine=[PYTHON,'-u',str(ROOT/'bots/misty/arena.py'),'--profile','obscuro-repro','--budget','5','--belief-cap','exact','--seed',str(49+i),'--telemetry',str(RUN/f'game{i}-engine.jsonl')]
 random=[PYTHON,'-u',str(ROOT/'uniform_random.py'),'--seed',str(99+i)]
 white,black=(engine,random) if side=='white' else (random,engine)
 started=time.monotonic()
 replay=run_match(white,black,base=1800,increment=5,match_id=f'obscuro-performance-{i}',white_name='obscuro-repro' if side=='white' else 'uniform-random',black_name='obscuro-repro' if side=='black' else 'uniform-random',max_plies=40)
 (RUN/f'game{i}.json').write_text(json.dumps(replay,indent=2)+'\n')
 row=dict(game=i,side=side,result=replay['result'],reason=replay['reason'],plies=len(replay['frames'])-1,wall_seconds=time.monotonic()-started,failed_side=replay.get('failedSide'),diagnostics=replay.get('privateDiagnostics',{}))
 rows.append(row);print(json.dumps(row),flush=True)
 (RUN/'games.json').write_text(json.dumps(rows,indent=2)+'\n')

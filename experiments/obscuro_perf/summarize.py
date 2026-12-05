from pathlib import Path
import json,statistics
RUN=Path('out/experiments/obscuro-performance-20261204')
turns=[];identities=[]
for path in sorted(RUN.glob('game*-engine.jsonl')):
 game=int(path.name.split('-')[0][4:]);belief_s=0
 for r in map(json.loads,path.read_text().splitlines()):
  if r['kind']=='identity':identities.append(r)
  if r['kind']=='belief_update':belief_s+=r['elapsed_seconds']
  if r['kind']!='commit':continue
  x=r['result'];s=r['search_status'];w=s['worker_status']
  turns.append(dict(game=game,ply=r['ply'],belief_states=x['belief_histories'],belief_seconds=belief_s,choose_seconds=x['elapsed_seconds'],turn_seconds=r['turn_elapsed_seconds'],setup_seconds=s['setup_seconds'],loop_including_setup_seconds=s['loop_seconds_including_setup'],active_loop_seconds=s['loop_seconds_including_setup']-s['setup_seconds'],post_search_seconds=s['post_search_seconds'],nodes=x['model_nodes'],acting_infosets=s['acting_infosets'],retained_nodes=s['retained_nodes'],retained_acting_infosets=s['retained_acting_infosets'],current_roots=s['initial_current_roots'],sampled_roots=s['sampled_roots'],max_depth=s['max_frontier_depth'],mean_leaf_depth=s['mean_leaf_frontier_depth'],iterations=x['iterations'],publications=w['publications'],actor_peak_rss_MiB=r['actor_peak_rss_bytes']/2**20,node_limit=s['search_resource_limited'],evaluator_fallbacks=r['evaluator']['fallback_count']+sum(e['fallback_count'] for e in w['evaluator_identities'] if e),worker_errors=w['errors'],budget_seconds=x['trace']['budget_seconds']))
  belief_s=0
numeric=['belief_states','belief_seconds','choose_seconds','turn_seconds','setup_seconds','loop_including_setup_seconds','active_loop_seconds','post_search_seconds','nodes','acting_infosets','retained_nodes','retained_acting_infosets','current_roots','sampled_roots','max_depth','mean_leaf_depth','iterations','publications','actor_peak_rss_MiB']
def aggregate(rows):
 return {k:dict(mean=statistics.mean(r[k] for r in rows),median=statistics.median(r[k] for r in rows),min=min(r[k] for r in rows),max=max(r[k] for r in rows)) for k in numeric} if rows else {}
summary=dict(decisions=len(turns),games=json.loads((RUN/'games.json').read_text()),aggregate=aggregate(turns),large_belief_decisions=sum(r['belief_states']>=256 for r in turns),large_belief_aggregate=aggregate([r for r in turns if r['belief_states']>=256]),limits_hit=sum(r['node_limit'] for r in turns),fallbacks=max((r['evaluator_fallbacks'] for r in turns),default=0),worker_errors=[e for r in turns for e in r['worker_errors']],identities=identities,turns=turns)
(RUN/'report.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps({k:v for k,v in summary.items() if k not in ('turns','identities')},indent=2))

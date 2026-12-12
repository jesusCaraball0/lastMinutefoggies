import json, sys, glob
sys.path.insert(0, '/home/user/lastMinutefoggies')
from pathlib import Path
CUT = "2026-12-08T02:34:10"
OURS = "532b36bf63033c2f1183c9cc99580783"
src = Path('/mnt/user-data/uploads/fow/losses')
out = Path('/home/user/work/heldout'); outlo = Path('/home/user/work/heldout_lo'); outlo.mkdir(exist_ok=True); out.mkdir(exist_ok=True)
ratings = json.load(open('/mnt/user-data/uploads/fow/game_data_1700/_metadata/player_elos.json'))['ratings']
kept = []; before = 0; lowelo = 0
for f in sorted(src.glob('*.json')):
    r = json.load(open(f))
    if r['createdAt'] < CUT: before += 1; continue
    w, b = r['whitePlayerId'], r['blackPlayerId']
    opp = b if w == OURS else w
    oe = ratings.get(opp)
    r['downloadMetadata'] = dict(whiteCurrentElo=((oe or 1.0) if w == opp else 0.0), blackCurrentElo=((oe or 1.0) if b == opp else 0.0))
    if oe is None or oe < 1700:
        lowelo += 1; json.dump(r, open(outlo / f.name, 'w')); continue
    json.dump(r, open(out / f.name, 'w'))
    kept.append((r['id'], r['white'] if w == opp else r['black'], oe, r['createdAt']))
print("before cutoff", before, "opp<1700/unknown", lowelo, "kept", len(kept))
from collections import Counter
print(Counter(k[1] for k in kept).most_common())
print(min(k[3] for k in kept), max(k[3] for k in kept))

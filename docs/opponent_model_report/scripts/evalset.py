import sys, json, math, time
sys.path.insert(0, '/home/user/lastMinutefoggies')
import numpy as np, torch
from pathlib import Path
from opponent_model.dataset import OpponentMoveDataset, PAD, PAD_MOVE
from opponent_model.model import OpponentModel, ModelConfig
torch.set_num_threads(4)
U = Path('/mnt/user-data/uploads/fow/out/opponent')

def load(name):
    ck = torch.load(U / name / 'best.pt', map_location='cpu', weights_only=False)
    m = OpponentModel(ModelConfig(**ck['config'])); m.load_state_dict(ck['model']); m.eval()
    return m, ck.get('temperature', 1.0)

def batches(ds, bs=128):
    for i in range(0, len(ds), bs):
        items = [ds[j] for j in range(i, min(len(ds), i + bs))]
        yield {k: torch.stack([it[k] for it in items]) for k in items[0]}

def truncate(batch, k):
    """keep only the last k views/moves (k=1: current view only)"""
    b = dict(batch); W = b['views'].shape[1]
    if k >= W: return b
    v = b['views'].clone(); m = b['moves'].clone(); val = b['valid'].clone()
    v[:, :W - k] = PAD; m[:, :W - k] = PAD_MOVE; val[:, :W - k] = False
    b['views'], b['moves'], b['valid'] = v, m, val
    return b

@torch.no_grad()
def run(model, T, ds, k=8):
    rows = []
    for batch in batches(ds):
        batch = truncate(batch, k)
        logits = model(batch['views'], batch['moves'], batch['legal']) / T
        logp = torch.log_softmax(logits, -1)
        tgt = batch['target']
        lp = logp.gather(1, tgt[:, None])[:, 0]
        p = logp.exp()
        top = p.topk(5, -1)
        nleg = batch['legal'].sum(-1)
        ent = -(torch.where(p > 0, p * logp, torch.zeros_like(p))).sum(-1)
        rank = (logp > lp[:, None]).sum(-1)
        rows.append(np.stack([lp.numpy(), top.values[:, 0].numpy(), (top.indices[:, 0] == tgt).float().numpy(),
                              (top.indices == tgt[:, None]).any(-1).float().numpy(), nleg.float().numpy(),
                              batch['ply'].float().numpy(), ent.numpy(), rank.float().numpy()], 1))
    return np.concatenate(rows)
COLS = ['logp', 'ptop', 'top1', 'top5', 'nlegal', 'ply', 'entropy', 'rank']

if __name__ == '__main__':
    out = {}
    for setname, path, me in [('hi', '/home/user/work/heldout', 1700), ('lo', '/home/user/work/heldout_lo', 1.0)]:
        ds = OpponentMoveDataset(sorted(Path(path).glob('*.json')), min_elo=me)
        print(setname, len(ds), 'decisions; skipped', len(ds.skipped), ds.skipped[:2], flush=True)
        games = np.array(ds.data.games)
        np.save(f'/home/user/work/games_{setname}.npy', games)
        for name in ['big_v1', 'big_v2', 'big_v3']:
            if setname == 'lo' and name != 'big_v3': continue
            model, T = load(name)
            ks = [1, 2, 4, 8] if (name == 'big_v3' and setname == 'hi') else [8]
            for k in ks:
                t = time.time(); r = run(model, T, ds, k)
                np.save(f'/home/user/work/res_{setname}_{name}_k{k}.npy', r)
                print(setname, name, k, 'nll %.4f uni %.4f top1 %.4f top5 %.4f  %.0fs' % (-r[:, 0].mean(), np.log(r[:, 4]).mean(), r[:, 2].mean(), r[:, 3].mean(), time.time() - t), flush=True)

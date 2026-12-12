import sys, numpy as np, torch, matplotlib, json
matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, '/home/user/work'); sys.path.insert(0, '/home/user/lastMinutefoggies')
from evalset import load, batches, OpponentMoveDataset, Path
exec(open('/home/user/work/plots.py').read().split('# split big_v1')[0])
torch.set_num_threads(4)
m, T = load('big_v3')
ds = OpponentMoveDataset(sorted(Path('/home/user/work/heldout').glob('*.json')), min_elo=1700)
caught = {}
for li, blk in enumerate(m.blocks):
    blk.smolgen.register_forward_hook(lambda mod, inp, out, li=li: caught.setdefault(li, []).append(out.detach().mean(0)))
with torch.no_grad():
    for i, b in enumerate(batches(ds, 128)):
        m(b['views'], b['moves'], b['legal'])
        if i == 7: break
mean = {li: torch.stack(v).mean(0).numpy() for li, v in caught.items()}   # [H,64,64]
# paired bootstrap v1 vs v3
R = lambda n: np.load(W / f'res_hi_{n}_k8.npy')
games = np.load(W / 'games_hi.npy'); ug = np.unique(games); gidx = [np.where(games == g)[0] for g in ug]
d = R('big_v3')[:, 0] - R('big_v1')[:, 0]; d2 = R('big_v3')[:, 0] - R('big_v2')[:, 0]
rng = np.random.default_rng(1); est = []; est2 = []
for _ in range(2000):
    idx = np.concatenate([gidx[i] for i in rng.integers(0, len(ug), len(ug))]); est.append(-d[idx].mean()); est2.append(-d2[idx].mean())
print('v3-v1 nll diff %.3f CI %s ; v3-v2 %.3f CI %s' % (-d.mean(), np.percentile(est, [2.5, 97.5]), -d2.mean(), np.percentile(est2, [2.5, 97.5])))
q = 27  # d4 (a1=0)
fig, axs = plt.subplots(2, 8, figsize=(12, 3.4))
for row, li in enumerate([0, 9]):
    for h in range(8):
        ax = axs[row, h]; g = mean[li][h, q].reshape(8, 8)[::-1]   # rank 8 on top
        v = np.abs(g).max()
        ax.imshow(g, cmap='RdBu_r', vmin=-v, vmax=v)
        ax.scatter([q % 8], [7 - q // 8], marker='x', color='black', s=25, lw=1.5)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s in ax.spines.values(): s.set_visible(True); s.set_color('#dddddd')
        if row == 0: ax.set_title('head %d' % h, fontsize=8, fontweight='normal')
    axs[row, 0].set_ylabel('layer %d' % (li + 1), fontsize=9)
fig.suptitle('Smolgen attention bias from d4 (×) to every square, averaged over held-out positions (red = attend more)', fontsize=10)
save(fig, 'fig12_smolgen_bias.png')
# how big is the bias? per-layer std
print({li: float(mean[li].std()) for li in mean})

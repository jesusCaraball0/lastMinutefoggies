import numpy as np, matplotlib, json
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
exec(open('/home/user/work/plots.py').read().split('# split big_v1')[0])
R = lambda s, n, k=8: np.load(W / f'res_{s}_{n}_k{k}.npy')
games = np.load(W / 'games_hi.npy')
rng = np.random.default_rng(0)
ug = np.unique(games); gidx = [np.where(games == g)[0] for g in ug]
def boot(vals, B=2000):
    est = []
    for _ in range(B):
        pick = rng.integers(0, len(ug), len(ug)); idx = np.concatenate([gidx[i] for i in pick]); est.append(vals[idx].mean())
    return np.percentile(est, [2.5, 97.5])
summary = {}
for n in ['big_v1', 'big_v2', 'big_v3']:
    r = R('hi', n)
    summary[n] = dict(nll=float(-r[:, 0].mean()), nll_ci=[float(-x) for x in boot(r[:, 0])[::-1]], top1=float(r[:, 2].mean()), top1_ci=list(map(float, boot(r[:, 2]))), top5=float(r[:, 3].mean()), top5_ci=list(map(float, boot(r[:, 3]))))
r3 = R('hi', 'big_v3'); uni = np.log(r3[:, 4])
summary['uniform'] = dict(nll=float(uni.mean()), top1=float((1 / r3[:, 4]).mean()), top5=float(np.minimum(5 / r3[:, 4], 1).mean()))
rl = R('lo', 'big_v3'); summary['lo_v3'] = dict(n=len(rl), nll=float(-rl[:, 0].mean()), uni=float(np.log(rl[:, 4]).mean()), top1=float(rl[:, 2].mean()), top5=float(rl[:, 3].mean()))
summary['window'] = {k: dict(nll=float(-R('hi', 'big_v3', k)[:, 0].mean()), top1=float(R('hi', 'big_v3', k)[:, 2].mean())) for k in [1, 2, 4, 8]}
summary['n_hi'] = len(r3); summary['games_hi'] = len(ug)
json.dump(summary, open(W / 'summary.json', 'w'), indent=1); print(json.dumps(summary, indent=1))

# ---- fig 6: held-out comparison
fig, axs = plt.subplots(1, 2, figsize=(8.5, 3.4))
names = ['big_v1', 'big_v2', 'big_v3']; x = np.arange(3)
ax = axs[0]
v = [summary[n]['nll'] for n in names]; ci = np.array([summary[n]['nll_ci'] for n in names])
ax.bar(x, v, .55, color=C[0], yerr=[np.array(v) - ci[:, 0], ci[:, 1] - np.array(v)], capsize=4, ecolor=TXT2)
for i in x: ax.text(i, v[i] + .12, '%.3f' % v[i], ha='center', fontsize=9)
ax.axhline(summary['uniform']['nll'], color=GRAY, ls=':'); ax.text(2.4, summary['uniform']['nll'] - .2, 'uniform %.2f' % summary['uniform']['nll'], ha='right', fontsize=8, color=TXT2)
ax.set_xticks(x, names); ax.set_ylim(0, 3.7); ax.set_ylabel('NLL (nats per move)'); ax.set_title('Log-loss (lower is better)')
ax = axs[1]
for j, (key, col) in enumerate([('top1', C[6]), ('top5', C[2])]):
    v = np.array([100 * summary[n][key] for n in names]); ci = 100 * np.array([summary[n][key + '_ci'] for n in names])
    ax.bar(x + (j - .5) * .36, v, .34, color=col, yerr=[v - ci[:, 0], ci[:, 1] - v], capsize=3, ecolor=TXT2, label=key.replace('top', 'top-'))
    for i in x: ax.text(i + (j - .5) * .36, v[i] + 4, '%.0f' % v[i], ha='center', fontsize=8)
ax.set_xticks(x, names); ax.set_ylim(0, 100); ax.set_ylabel('accuracy (%)'); ax.set_title('Accuracy'); ax.legend(loc='upper left', fontsize=8, ncol=2)
fig.suptitle('Fresh held-out set: %d moves by ≥1700 opponents in %d games played after the training download' % (len(r3), len(ug)), fontsize=9, color=TXT2, y=-0.02)
save(fig, 'fig06_heldout_versions.png')

# ---- fig 7: how much history matters
fig, ax = plt.subplots(figsize=(5.5, 3.4))
ks = [1, 2, 4, 8]; v = [summary['window'][k]['nll'] for k in ks]
ax.plot(ks, v, marker='o', ms=7, color=C[0])
for k, y in zip(ks, v): ax.text(k, y + .05, '%.2f' % y, ha='center', fontsize=9)
ax.axhline(summary['uniform']['nll'], color=GRAY, ls=':'); ax.text(8, summary['uniform']['nll'] - .1, 'uniform', ha='right', fontsize=8, color=TXT2)
ax.set_xscale('log', base=2); ax.set_xticks(ks, [str(k) for k in ks]); ax.set_ylim(1.5, 3.6)
ax.set_xlabel('views of history given to big_v3 at test time'); ax.set_ylabel('held-out NLL')
ax.set_title('Masking history at inference (big_v3)'); save(fig, 'fig07_history_ablation.png')

# ---- fig 8: calibration
fig, axs = plt.subplots(1, 2, figsize=(8.5, 3.6))
ax = axs[0]
p = r3[:, 1]; hit = r3[:, 2]; bins = np.linspace(0, 1, 11); b = np.clip(np.digitize(p, bins) - 1, 0, 9)
xs = [p[b == i].mean() for i in range(10) if (b == i).sum() >= 20]; ys = [hit[b == i].mean() for i in range(10) if (b == i).sum() >= 20]; ns = [(b == i).sum() for i in range(10) if (b == i).sum() >= 20]
ax.plot([0, 1], [0, 1], color=GRAY, ls=':', lw=1.2)
ax.plot(xs, ys, marker='o', ms=6, color=C[0])
ece = sum(n * abs(x - y) for x, y, n in zip(xs, ys, ns)) / sum(ns)
ax.set_xlabel("model's probability for its top move"); ax.set_ylabel('how often the top move was played')
ax.set_title('Reliability of the top-1 probability'); ax.text(.05, .9, 'ECE %.3f' % ece, fontsize=9)
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax = axs[1]
ax.hist(p, bins=20, color=C[0], edgecolor='white', linewidth=1.5)
ax.set_xlabel("probability of the model's top move"); ax.set_ylabel('decisions'); ax.set_title('How confident the model is')
save(fig, 'fig08_calibration.png'); summary['ece'] = ece

# ---- fig 9: top-k curve
fig, ax = plt.subplots(figsize=(5.5, 3.4))
K = np.arange(1, 21)
for n, col in zip(names, [C[3], C[1], C[0]]):
    rk = R('hi', n)[:, 7]; ax.plot(K, [100 * (rk < k).mean() for k in K], color=col, label=n)
ax.plot(K, [100 * np.minimum(k / r3[:, 4], 1).mean() for k in K], color=GRAY, ls=':', label='uniform')
ax.set_xlabel('k'); ax.set_ylabel('played move in model top-k (%)'); ax.set_ylim(0, 100); ax.set_xticks([1, 5, 10, 15, 20])
ax.set_title('Top-k accuracy on the fresh held-out set'); ax.legend(loc='lower right', fontsize=8)
save(fig, 'fig09_topk_curve.png')

# ---- fig 10: by game phase and branching
fig, axs = plt.subplots(1, 2, figsize=(8.5, 3.4))
ply = r3[:, 5]; edges = [0, 10, 20, 40, 60, 80, 400]; labs = ['0-9', '10-19', '20-39', '40-59', '60-79', '80+']
ax = axs[0]; bi = np.digitize(ply, edges) - 1
m = [-r3[bi == i, 0].mean() for i in range(6)]; u = [np.log(r3[bi == i, 4]).mean() for i in range(6)]; cnt = [(bi == i).sum() for i in range(6)]
xx = np.arange(6)
ax.bar(xx - .18, u, .34, color=GRAY, label='uniform'); ax.bar(xx + .18, m, .34, color=C[0], label='big_v3')
for i in xx: ax.text(i, max(u[i], m[i]) + .08, 'n=%d' % cnt[i], ha='center', fontsize=7, color=TXT2)
ax.set_xticks(xx, labs); ax.set_xlabel('ply'); ax.set_ylabel('NLL'); ax.set_title('By game phase'); ax.legend(fontsize=8, loc='upper left', ncol=2)
ax.set_ylim(0, 5)
ax = axs[1]; nl = r3[:, 4]; e2 = [0, 15, 25, 35, 45, 200]; l2 = ['<15', '15-24', '25-34', '35-44', '45+']; bj = np.digitize(nl, e2) - 1
t1 = [100 * r3[bj == i, 2].mean() for i in range(5)]; uu = [100 * (1 / nl[bj == i]).mean() for i in range(5)]; c2 = [(bj == i).sum() for i in range(5)]
xx = np.arange(5)
ax.bar(xx - .18, uu, .34, color=GRAY, label='uniform'); ax.bar(xx + .18, t1, .34, color=C[6], label='big_v3')
for i in xx: ax.text(i + .18, t1[i] + 2, 'n=%d' % c2[i], ha='center', fontsize=7, color=TXT2)
ax.set_xticks(xx, l2); ax.set_xlabel('legal moves available'); ax.set_ylabel('top-1 accuracy (%)'); ax.set_title('By number of legal moves'); ax.legend(fontsize=8, loc='upper left', ncol=2); ax.set_ylim(0, 75)
save(fig, 'fig10_phase_and_branching.png')
summary['phase'] = dict(zip(labs, map(float, m))); summary['phase_uni'] = dict(zip(labs, map(float, u))); summary['branch_top1'] = dict(zip(l2, map(float, t1)))

# ---- fig 11: per-opponent predictability
import glob
team = {}
for f in glob.glob('/home/user/work/heldout/*.json'):
    d = json.load(open(f)); ours = '532b36bf63033c2f1183c9cc99580783'
    team[d['id']] = d['black'] if d['whitePlayerId'] == ours else d['white']
tg = np.array([team[g] for g in games])
stats = []
for t in set(tg):
    s = tg == t
    if len(set(games[s])) >= 3: stats.append((t, -r3[s, 0].mean(), np.log(r3[s, 4]).mean(), s.sum(), len(set(games[s]))))
stats.sort(key=lambda z: z[1])
fig, ax = plt.subplots(figsize=(7, 4.8))
y = np.arange(len(stats))
ax.barh(y, [s[1] for s in stats], color=C[0], height=.6, label='big_v3')
ax.scatter([s[2] for s in stats], y, color=TXT2, marker='|', s=120, label='uniform', zorder=3)
ax.set_yticks(y, ['%s (%d g)' % (s[0], s[4]) for s in stats], fontsize=8); ax.set_xlabel('held-out NLL (nats per move)')
ax.set_title('Predictability by opponent (teams with ≥3 held-out games)'); ax.legend(fontsize=8, loc='lower right'); ax.grid(axis='y', visible=False)
save(fig, 'fig11_per_opponent.png'); summary['teams'] = [(s[0], float(s[1]), float(s[2]), int(s[3]), int(s[4])) for s in stats]
json.dump(summary, open(W / 'summary.json', 'w'), indent=1)

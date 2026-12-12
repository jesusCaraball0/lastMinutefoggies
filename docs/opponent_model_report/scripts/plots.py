import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
U = Path('/mnt/user-data/uploads/fow/out/opponent'); W = Path('/home/user/work')
F = Path('/mnt/project-files/opponent_model_report/figures')
C = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
GRAY, TXT, TXT2 = '#9c9c9c', '#191919', '#666666'
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': '#bbbbbb', 'axes.labelcolor': TXT, 'xtick.color': TXT2, 'ytick.color': TXT2,
    'axes.grid': True, 'grid.color': '#eeeeee', 'grid.linewidth': 0.8, 'lines.linewidth': 2,
    'legend.frameon': False, 'figure.dpi': 150, 'savefig.bbox': 'tight', 'axes.titleweight': 'bold',
    'axes.titlesize': 11, 'axes.axisbelow': True})
def rows(r): return [json.loads(l) for l in open(U / r / 'metrics.jsonl')]
def save(fig, name): fig.savefig(F / name); plt.close(fig); print('wrote', name)

# split big_v1 into the failed fp16 attempt and the bf16 run
v1 = rows('big_v1'); cut = next(i for i in range(1, len(v1)) if v1[i]['step'] < v1[i-1]['step'])
v1_fp16, v1 = v1[:cut], v1[cut:]
runs = [('big_v1', v1), ('big_v2', rows('big_v2')), ('big_v3', rows('big_v3'))]
STEPS = 97718

# ---- fig 1: loss across the three stages
fig, ax = plt.subplots(figsize=(8, 4.2))
for i, (n, rs) in enumerate(runs):
    off = i * STEPS
    q = [r for r in rs if r['kind'] == 'quick']; f = [r for r in rs if r['kind'] == 'full']
    ax.plot([off + r['step'] for r in q], [r['train_loss'] for r in q], color=C[1], lw=1, alpha=.55, label='train loss (running)' if i == 0 else None)
    ax.plot([off + r['step'] for r in f], [r['val_nll'] for r in f], color=C[0], marker='o', ms=3, label='validation NLL (full, 126k moves)' if i == 0 else None)
    if i: ax.axvline(off, color=GRAY, lw=1, ls='--')
    ax.text(off + STEPS / 2, 2.66, n + ('' if i == 0 else ' (init from %s)' % runs[i-1][0]), ha='center', color=TXT2, fontsize=9)
ax.axhline(3.355, color=GRAY, lw=1.2, ls=':'); ax.text(3 * STEPS - 2000, 3.27, 'uniform over legal moves = 3.355', ha='right', color=TXT2, fontsize=9)
ax.set_ylim(1.6, 3.4); ax.set_xlim(0, 3 * STEPS)
ax.set_xlabel('optimizer step (cumulative, batch 256)'); ax.set_ylabel('nats per move')
ax.set_title('Opponent-model loss over training: big_v1 → v2 → v3')
ax.legend(loc='upper right', bbox_to_anchor=(1, .86))
save(fig, 'fig01_loss_over_steps.png')

# ---- fig 2: top-1 / top-5 over steps
fig, ax = plt.subplots(figsize=(8, 3.6))
for i, (n, rs) in enumerate(runs):
    off = i * STEPS; f = [r for r in rs if r['kind'] == 'full']
    ax.plot([off + r['step'] for r in f], [100 * r['val_top5'] for r in f], color=C[2], label='top-5' if i == 0 else None)
    ax.plot([off + r['step'] for r in f], [100 * r['val_top1'] for r in f], color=C[6], label='top-1' if i == 0 else None)
    if i: ax.axvline(off, color=GRAY, lw=1, ls='--')
ax.set_xlim(0, 3 * STEPS); ax.set_ylim(0, 90)
ax.set_xlabel('optimizer step (cumulative)'); ax.set_ylabel('validation accuracy (%)')
ax.set_title('Validation accuracy of the played move')
ax.legend(loc='lower right'); save(fig, 'fig02_accuracy_over_steps.png')

# ---- fig 3: train-val gap per stage (last 10k steps)
fig, ax = plt.subplots(figsize=(5.5, 3.4))
gaps = []
for n, rs in runs:
    q = [r for r in rs if r['kind'] == 'quick' and r['step'] > STEPS - 10000]
    gaps.append((np.mean([r['val_nll'] for r in q]), np.mean([r['train_loss'] for r in q])))
x = np.arange(3)
ax.bar(x - .18, [g[1] for g in gaps], .34, color=C[1], label='train (running mean)')
ax.bar(x + .18, [g[0] for g in gaps], .34, color=C[0], label='validation (quick)')
for i, g in enumerate(gaps): ax.text(i, max(g) + .02, 'gap %.3f' % (g[0] - g[1]), ha='center', fontsize=9, color=TXT)
ax.set_xticks(x, [r[0] for r in runs]); ax.set_ylim(1.5, 2.0); ax.set_ylabel('nats per move (last 10k steps)')
ax.set_title('Train vs validation loss at the end of each stage'); ax.legend(loc='upper right', fontsize=8)
save(fig, 'fig03_train_val_gap.png')

# ---- fig 4: LR sweep
fig, ax = plt.subplots(figsize=(6, 3.6))
for i, (n, lab) in enumerate([('test_lr01', 'Muon 0.01 / Adam 1.5e-4 (chosen)'), ('test_lr02', 'Muon 0.02 / Adam 3e-4'), ('test_lr04', 'Muon 0.04 / Adam 6e-4')]):
    rs = rows(n); ax.plot([r['step'] for r in rs], [r['val_nll'] for r in rs], marker='o', ms=5, color=C[i], label=lab)
ax.set_xlabel('step (batch 128, 10-minute budget)'); ax.set_ylabel('validation NLL')
ax.set_title('Learning-rate sweep: 10-minute runs on 20k games'); ax.legend(fontsize=8)
save(fig, 'fig04_lr_sweep.png')

# ---- fig 5: fp16 NaN incident
fig, ax = plt.subplots(figsize=(7, 3.6))
q16 = [r for r in v1_fp16 if r['kind'] == 'quick']; qbf = [r for r in v1 if r['kind'] == 'quick' and r['step'] <= 30000]
ok = [r for r in q16 if np.isfinite(r['val_nll'])]; nan = [r for r in q16 if not np.isfinite(r['val_nll'])]
ax.plot([r['step'] for r in qbf], [r['val_nll'] for r in qbf], color=C[0], lw=1.5, label='bf16 restart (used)')
ax.plot([r['step'] for r in ok], [r['val_nll'] for r in ok], color=C[7], lw=1.5, label='first attempt, fp16')
if nan:
    s0 = nan[0]['step']; ax.axvspan(s0, nan[-1]['step'], color=C[7], alpha=.08)
    ax.text((s0 + nan[-1]['step']) / 2, 2.45, 'fp16 run: loss = NaN\nfrom step %d on\n(%d evals, ~%.1f h lost)' % (s0, len(nan), (nan[-1]['seconds'] - nan[0]['seconds']) / 3600), ha='center', fontsize=9, color=TXT)
ax.set_ylim(1.9, 2.7); ax.set_xlabel('step'); ax.set_ylabel('quick validation NLL')
ax.set_title('The fp16 overflow: big_v1 first attempt vs bf16 restart'); ax.legend(loc='upper right', fontsize=8)
save(fig, 'fig05_fp16_nan_incident.png')
print('nan from', nan[0]['step'] if nan else None, 'last ok', ok[-1]['step'], ok[-1]['val_nll'])

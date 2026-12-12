exec(open('/home/user/work/plots.py').read().split('# split big_v1')[0])
fig, axs = plt.subplots(1, 2, figsize=(8.5, 3.4))
ax = axs[0]
ax.bar([0, 1], [36, 87], .55, color=[GRAY, C[0]])
for i, v in enumerate([36, 87]): ax.text(i, v + 2, '%d%%' % v, ha='center', fontsize=10)
ax.set_xticks([0, 1], ['uniform belief', 'big_v1 weights']); ax.set_ylim(0, 100)
ax.set_ylabel('true board among the 128 searched (%)'); ax.set_title('Belief test: does search see the truth?', fontsize=10)
ax.text(.5, -24, '4 replayed games, beliefs > 64 states (median 593)', ha='center', fontsize=8, color=TXT2)
ax = axs[1]
ax.bar([0, 1], [23, 12], .55, color=[GRAY, C[0]])
for i, v in enumerate([23, 12]): ax.text(i, v + .8, '%d / 38' % v, ha='center', fontsize=10)
ax.set_xticks([0, 1], ['deployed (uniform)', 'with opponent model']); ax.set_ylim(0, 38)
ax.set_ylabel('losing capture repeated'); ax.set_title('Replay: 38 losing captures into hidden defenders', fontsize=10)
save(fig, 'fig13_belief_and_recapture.png')

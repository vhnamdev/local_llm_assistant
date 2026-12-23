"""Figures for navigation/runs/baselines_v1/table.json: python -m navigation.plot_baselines RUN_DIR"""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

INK, MUTED, GRID = '#191919', '#666666', '#e5e5e5'
NAMES = {'goal_direct': 'Go-to-goal, no MPC', 'goal_mpc': 'MPC every tick (goal ref.)',
         'old_rl_mpc_every_tick': 'MPC every tick (old RL ref.)', 'student_check': 'Distilled student + check',
         'single_rl_alone': 'Single RL alone', 'single_rl_safety': 'Single RL + MPC safety',
         'experts_alone': '3-expert RL alone', 'experts_safety_no_escape': '3-expert RL + safety, no escape',
         'experts_safety': '3-expert RL + safety (ours)'}
KINDS = ['room', 'side', 'trap', 'corridor', 'gap']
OFFSET = {'single_rl_safety': (8, 6), 'student_check': (-8, -14), 'experts_safety_no_escape': (8, -12), 'goal_mpc': (-8, -14),
          'old_rl_mpc_every_tick': (-8, 6), 'single_rl_alone': (8, 4), 'experts_alone': (8, -16), 'experts_safety': (8, 4)}
SHOW = [('goal_mpc', '#257de0'), ('experts_alone', '#f2a600'), ('single_rl_safety', '#00b894'), ('experts_safety', '#f47230')]

run = Path(sys.argv[1]); t = json.loads((run / 'table.json').read_text())
rate = lambda c: 100 * c[0] / c[1]

fig, ax = plt.subplots(figsize=(7.2, 4.2))
for arm, v in t.items():
    if arm == 'goal_direct':
        continue
    a = v['all']; ours = arm == 'experts_safety'; safe = a['true_collision'] == 0
    ax.scatter(a['tick_ms_median'], rate(a['complete_of_reachable']), s=90 if ours else 55, zorder=3,
               color='#f47230' if ours else '#257de0' if safe else '#ec4647', edgecolor='white', linewidth=2)
    ax.annotate(f"{NAMES[arm]}\n{a['true_collision']} collisions" if not safe else NAMES[arm],
                (a['tick_ms_median'], rate(a['complete_of_reachable'])), xytext=OFFSET[arm], textcoords='offset points',
                ha='right' if OFFSET[arm][0] < 0 else 'left', fontsize=8, color=INK, fontweight='bold' if ours else 'normal')
ax.set_xscale('log'); ax.set_xlabel('Median controller tick (ms, workstation CPU, log scale)', color=MUTED)
ax.set_ylabel('Goals reached, % of reachable', color=MUTED); ax.set_ylim(78, 101); ax.set_xlim(.6, 120)
ax.grid(color=GRID, linewidth=.8); ax.set_axisbelow(True)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
ax.set_title(f"Success vs. compute on {t['experts_safety']['all']['complete_of_reachable'][1]} reachable held-out scenes"
             "\n(red = collides; go-to-goal without MPC: 14%, off scale)", fontsize=10, color=INK, loc='left')
fig.tight_layout(); fig.savefig(run / 'success_vs_tick.png', dpi=160)

fig, ax = plt.subplots(figsize=(7.2, 4.2)); w = .2
for i, (arm, color) in enumerate(SHOW):
    vals = [rate(t[arm][k]['complete_of_reachable']) for k in KINDS]
    ax.bar([k + (i - 1.5) * w for k in range(len(KINDS))], vals, w * .9, color=color, label=NAMES[arm])
ax.set_xticks(range(len(KINDS)), KINDS); ax.set_ylim(50, 102); ax.set_ylabel('Goals reached, %', color=MUTED)
ax.grid(axis='y', color=GRID, linewidth=.8); ax.set_axisbelow(True)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
ax.legend(fontsize=8, frameon=False, ncol=2, loc='upper left', bbox_to_anchor=(0, -.12))
ax.set_title('Per scene type (100 held-out scenes each; unreachable goals excluded)', fontsize=10, color=INK, loc='left')
fig.tight_layout(); fig.savefig(run / 'per_kind.png', dpi=160)

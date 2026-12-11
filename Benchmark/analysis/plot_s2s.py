import os
import sys
sys.path.insert(1, os.path.join(sys.path[0], '../'))
import json
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
from global_var import EXP_ID, GRASP_S2S, TRANSITIONS

'''
Results of policy/sim2sim_loop.py: success rate and episode reward of the training episodes (phase "gather") and of
the validation episodes (phase "eval") in the target sim. Run it from Benchmark/, also while the run is still going.
Round 0 is the source policy, before any fine-tuning.
Two definitions of success:
- the one of eleanor-sim: at the end the cylinder touches the trunk and has slipped less than 2 cm since the release
- last reward > 0: at the last step the cylinder is lifted by more than what the tip distance costs (a drop is < 0).
  The csv has only the episode totals, so the last rewards are read from the episodes saved in data/grasp-s2s/
'''

RUN = EXP_ID # or the id of another run
FILE = f'res_{RUN}_s2s.csv'
OUT = f"images/res_{RUN}_s2s.png"
X = 'round' # or 'target_episodes': all the target episodes used so far, training + validation
SMOOTH_WINDOW = 5 # rounds averaged in the training line (5 episodes each, very noisy alone); 1 = no smoothing

INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e1e0d9'
LINES = { # phase in the csv -> label, color
	'gather': ('Training', '#2a78d6'),
	'eval': ('Validation', '#eb6834'),
}
METRICS = { # column -> title, is it a rate
	'success': ('Success rate (held without slipping)', True),
	'last_positive': ('Success rate (last reward > 0)', True),
	'rew': ('Episode reward', False),
}

def add_last_positive(data:pd.DataFrame) -> pd.DataFrame:
	'''Add the column last_positive: 1 if the reward of the last step of the episode is positive, else 0'''
	for phase, folder in (('gather', 'tr'), ('eval', 'vl')):
		rows = data.index[data['phase'] == phase]
		path = f"{GRASP_S2S['img_dir']}{folder}/round_{RUN}/{TRANSITIONS}"
		with open(path) as f:
			episodes = json.load(f)['reward'][:len(rows)] # same order as the csv, which is written just after
		if len(episodes) != len(rows) or any(abs(sum(e) - r) > 0.002 for e, r in zip(episodes, data.loc[rows, 'rew'])):
			raise SystemExit(f'The episodes in {path} are not those of {FILE}')
		data.loc[rows, 'last_positive'] = [float(e[-1] > 0) for e in episodes]
	return data

def main():
	data = add_last_positive(pd.read_csv(FILE))
	fig, axes = plt.subplots(len(METRICS), 1, figsize=(8, 9.5), sharex=True)
	for ax, (metric, (title, is_rate)) in zip(axes, METRICS.items()):
		for phase, (label, color) in LINES.items():
			mean = data[data['phase'] == phase].groupby(X)[metric].mean()
			if phase == 'gather':
				if SMOOTH_WINDOW > 1:
					ax.plot(mean.index, mean, color=color, alpha=0.25, linewidth=1)
					label += f' (mean of last {SMOOTH_WINDOW} rounds, faint: each round)'
				ax.plot(mean.index, mean.rolling(SMOOTH_WINDOW, min_periods=1).mean(), color=color, linewidth=2, label=label)
			else:
				ax.plot(mean.index, mean, color=color, linewidth=2, marker='o', markersize=7, markeredgecolor='white', label=label)
		ax.set_title(title, loc='left', color=INK, fontsize=11)
		ax.grid(True, axis='y', color=GRID, linewidth=0.8)
		ax.set_axisbelow(True)
		ax.spines[['top', 'right', 'left']].set_visible(False)
		ax.spines['bottom'].set_color(GRID)
		ax.tick_params(colors=MUTED, length=0)
		if is_rate:
			ax.set_ylim(-0.03, 1.03)
			ax.yaxis.set_major_formatter(PercentFormatter(1))
	axes[-1].xaxis.set_major_locator(MaxNLocator(integer=True))
	axes[-1].set_xlabel('Fine-tuning round (0 = source policy)' if X == 'round' else 'Target-sim episodes used', color=MUTED)
	handles, labels = axes[0].get_legend_handles_labels()
	fig.suptitle(f'Sim-to-sim fine-tuning, {FILE}', x=0.02, ha='left', color=INK, fontsize=13)
	fig.legend(handles, labels, loc='upper left', bbox_to_anchor=(0.01, 0.968), ncols=2, frameon=False, labelcolor=MUTED)
	fig.tight_layout(rect=(0, 0, 1, 0.945))
	os.makedirs(os.path.dirname(OUT), exist_ok=True)
	fig.savefig(OUT, dpi=200)
	print(f'Saved {OUT}')

	for phase, (label, _) in LINES.items():
		d = data[data['phase'] == phase].groupby('round')[list(METRICS)].agg(['mean', 'size'])
		print(f"{label}: " + ' -> '.join(
			f"round {r}: success {d.loc[r, ('success', 'mean')]:.0%}, last reward > 0 {d.loc[r, ('last_positive', 'mean')]:.0%}, reward {d.loc[r, ('rew', 'mean')]:.2f} ({d.loc[r, ('rew', 'size')]} episodes)"
			for r in dict.fromkeys([d.index[0], d.index[-1]])))

if __name__ == '__main__':
	main()

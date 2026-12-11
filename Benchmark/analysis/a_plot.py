import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RUNS_PER_POLICY = 10
SMOOTH_WINDOW = 3
EVAL_EVERY = 5100
ACC = False
if ACC:
    pos=1
    min_y = 0
    max_y = 1
else:
    pos=0
    min_y = -22
    max_y = 5

# file -> label shown in the legend
files = {
    #"res_0.csv": "run 0 truncated",
    #"res_1.csv": "run 1 truncated",
    #"res_2.csv": "run 2 truncated",
    #"res_3.csv": "run 3 truncated",
    # "res_4.csv": "run 4 terminated",
    # "res_5.csv": "run 5 terminated",
    # "res_6.csv": "run 6 terminated",
    # "res_7.csv": "run 7 terminated",
    "res_8.csv": "run 8 high reward",
    "res_9.csv": "run 9 high reward",
    "res_10.csv": "run 10 high reward",
    "res_11.csv": "run 11 high reward",
    "res_dr.csv": "Dreamer partial",
}

def load(path):
    data = pd.read_csv(path).iloc[:, pos]
    if path.startswith("res_"):
        run = path.removeprefix("res_").removesuffix(".csv")
        if run.isdigit() and 8 <= int(run) <= 11:
            data = data / 5
    per_policy = data.groupby(np.arange(len(data)) // RUNS_PER_POLICY).mean()
    smoothed = per_policy.rolling(window=SMOOTH_WINDOW, min_periods=1).mean()
    steps = (per_policy.index + 1) * EVAL_EVERY
    return steps, per_policy, smoothed

for path, label in files.items():
    steps, per_policy, smoothed = load(path)
    line, = plt.plot(steps, smoothed, label=label)
    plt.plot(steps, per_policy, alpha=0.2, color=line.get_color())

plt.ylim(min_y, max_y)
plt.xlabel("Training steps")
plt.ylabel("Mean result")
plt.gca().xaxis.set_major_formatter(lambda x, _: f"{x/1000:.0f}k")
plt.minorticks_on()
plt.grid(True, which="major", alpha=0.4)
plt.grid(True, which="minor", alpha=0.15, linestyle=":")
plt.legend()
plt.savefig("vq_rec_default.png", dpi=300)
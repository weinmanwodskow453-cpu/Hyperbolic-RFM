"""Plot the refined retest and its zero-correction control."""

import json

import matplotlib
import numpy as np

from hyperrfm.paths import DATA, FIGURES

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGURES.mkdir(parents=True, exist_ok=True)

root = DATA
fine = root / "retest" / "100_0.1_1_fine"
fig, axes = plt.subplots(2, 2, figsize=(10, 5.5), layout="constrained")
for ax, key, title in zip(
    axes.flat, ["box1", "burg1", "sod1"], ["Square pulse", "Burgers shock", "Sod density"]
):
    data = np.load(fine / (key + ".npz"))
    old = np.load(root / ("guard" if key == "sod1" else "hybrid") / (key + ".npz"))
    for y, color, label in [
        (old["u"], "#9a9a9a", "Previous"),
        (data["ref"], "#162e49", "Exact"),
        (data["u"], "#c44317", "FV + RFM"),
    ]:
        ax.plot(data["z"][:, 0], y[:, 0], lw=1.4, color=color, label=label)
    ax.set(title=title, xlim=(0, 1), xlabel="x")
    ax.grid(alpha=0.2)
axes[0, 0].legend(fontsize=8, frameon=False)
ax = axes[1, 1]
keys = ["box1", "burg1", "sod1", "box2", "burg2", "contact2"]
rows = [json.loads((fine / (k + ".json")).read_text()) for k in keys]
x = np.arange(len(keys))
for i, (field, color, name) in enumerate(
    [("predictor_L1", "#22776f", "FV"), ("L1", "#c44317", "FV + RFM")]
):
    ax.bar(x + 0.36 * (i - 0.5), [r[field][0] for r in rows], 0.36, color=color, label=name)
ax.set_xticks(x, keys, fontsize=8)
ax.set_title("Terminal mean absolute error")
ax.legend(frameon=False, fontsize=8)
fig.savefig(FIGURES / "jump_retest.pdf")

"""Audit the complete design and render the two closing figures."""

import csv

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from hyperrfm.paths import FIGURES
FIGURES.mkdir(exist_ok=True,parents=True)

from validation.final_study import CASES, METHODS, OUT

data = list(csv.DictReader((OUT / "study.csv").open()))
expected = {
    (c, m, n, s)
    for c in CASES
    for m in METHODS
    for n in [64, 128, 256]
    if n == 128 or m in ("old", "joint", "single", "P2", "relaxed", "adapt", "bank", "bank_soft")
    for s in range(100, 103 if METHODS[m][1] else 101)
}
assert len(expected) == len(data) and expected == {
    (r["case"], r["method"], int(r["n"]), int(r["seed"])) for r in data
}
keys = list(data[0])[4:]


def group(c, m, n, k):
    return np.array(
        [
            float(r[k])
            for r in data
            if r["case"] == c and r["method"] == m and int(r["n"]) == n and r[k]
        ]
    )


with (OUT / "means.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["case", "method", "n", "runs", "L1_sd"] + keys)
    for c, m, n in sorted(set(x[:3] for x in expected)):
        a = group(c, m, n, "L1")
        fields = [group(c, m, n, k) for k in keys]
        assert all(np.isfinite(x).all() for x in fields)
        writer.writerow(
            [c, m, n, len(a), a.std(ddof=1) if len(a) > 1 else ""]
            + [x.mean() if len(x) else "" for x in fields]
        )
print("runs", len(data))
for k in ("gram", "balance", "overshoot", "condition", "square", "check_square"):
    print(k, max(float(r[k]) for r in data))
for m in ("bank", "bank_soft", "adapt"):
    print(m, "L1", [[round(group(c, m, n, "L1").mean(), 6) for n in (64, 128, 256)] for c in CASES])
    print(
        "K", [[round(group(c, m, n, "check_k").mean(), 8) for n in (64, 128, 256)] for c in CASES]
    )
    print("active", [round(group(c, m, 128, "active").mean(), 3) for c in CASES])
    print("switches", [group(c, m, 128, "switches").mean() for c in CASES])
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
labels = ["Fan", "Shock", "Periodic", "Box", "Sine"]
x = np.arange(5)
for ax, k, title in zip(
    axs, ("L1", "check_k"), ("Terminal L1 / baseline", "Held-out entropy defect / baseline")
):
    for j, (m, label, col) in enumerate(
        [
            ("adapt", "Adaptive", "#3a6483"),
            ("bank", "Strict", "#ca5824"),
            ("bank_soft", "Relaxed", "#279577"),
        ]
    ):
        ratio = [group(c, m, 128, k).mean() / group(c, "old", 128, k).mean() for c in CASES]
        ax.bar(x + (j - 1) * 0.24, ratio, 0.23, label=label, color=col)
    ax.axhline(1, color="#282828", lw=1, ls="--")
    ax.set_xticks(x, labels)
    ax.set_title(title)
    ax.set_yscale("log")
    ax.grid(axis="y", alpha=0.25)
axs[0].legend(fontsize=8, frameon=False)
fig.savefig(FIGURES / "mode_tradeoff.pdf")
fig, axs = plt.subplots(1, 3, figsize=(10, 3), layout="constrained")
for ax, c, limits in zip(axs, CASES[:2] + ("box1",), [(0.25, 0.45), (0.575, 0.625), (0.30, 0.4)]):
    for m, col in [("old", "#3a6483"), ("bank", "#ca5824"), ("bank_soft", "#279577")]:
        d = np.load(OUT / f"{c}_{m}.npz")
        if m == "old":
            ax.plot(d["x"], d["truth"], color="#222", ls="--", label="Exact")
        ax.plot(
            d["x"],
            d["u"],
            color=col,
            label={"old": "Baseline", "bank": "Strict", "bank_soft": "Relaxed"}[m],
        )
    ax.set(xlim=limits, title=c, xlabel="x")
    ax.grid(alpha=0.25)
axs[0].legend(fontsize=7, frameon=False)
fig.savefig(FIGURES / "mode_profiles.pdf")

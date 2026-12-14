"""Aggregate the DG experiments, export all scalar diagnostics and render figures."""

import csv
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from hyperrfm.paths import FIGURES
FIGURES.mkdir(exist_ok=True,parents=True)

from validation.dg_batch import configs
from validation.dg_study import CASES, OUT

rows = [json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))]
keys = {(r["case"], r["n"], r["method"], r["seed"], r["width"]) for r in rows}
assert set(configs()) <= keys
rows = [
    r for r in rows if (r["case"], r["n"], r["method"], r["seed"], r["width"]) in set(configs())
]
with (OUT / "summary.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=sorted(set().union(*(r.keys() for r in rows))))
    writer.writeheader()
    writer.writerows(rows)
print(len(rows), "rows; worst balance", max(abs(x) for r in rows for x in r["balance"]))


def series(case, n, method, field="L1", width=1.0):
    return np.array(
        [
            np.ravel(r[field])[0]
            for r in rows
            if r["case"] == case and r["method"] == method and r["n"] == n and r["width"] == width
        ]
    )


for case in CASES:
    n = 128 if case.endswith("1") else 32
    print(
        case,
        *["%.7f" % series(case, n, m)[0] for m in ("fv", "p1", "rf")],
        "fv2",
        "%.7f" % series(case, 256, "fv")[0] if n == 128 else "-",
    )
    if case in ("fan1", "shock1", "burg1", "burg2"):
        for size in (n // 2, n, n * 2):
            a = series(case, size, "rf")
            print(size, "%.7f %.2g" % (a.mean(), a.std(ddof=1)), end=" | ")
        print()
        if n == 128:
            print(
                "k",
                *[max(series(case, size, "filtered", "k_excess")) for size in (64, 128, 256)],
                "width",
                series(case, n, "rf", width=0.4).mean(),
            )
filtered = [r for r in rows if r["method"] == "filtered"]
print(
    "filter",
    len(filtered),
    max(r["excess"] for r in filtered),
    sum(r["infeasible"] for r in filtered),
)
print("raw", max(r["excess"] for r in rows if r["method"] == "rf" and "excess" in r))
fig, axes = plt.subplots(2, 2, figsize=(10, 5.8), layout="constrained")
for ax, c, title in zip(
    axes.flat,
    ["fan1", "shock1", "burg1", "sod1"],
    ["Transonic fan", "Moving shock", "Periodic Burgers", "Sod density"],
):
    for m, color in [("fv", "#95845c"), ("p1", "#057889"), ("rf_100_1", "#c34623")]:
        data = np.load(OUT / f"{c}_128_{m}.npz")
        x = data["x"][:, 0]
        if m == "fv":
            ax.plot(x, data["ref"][:, 0], color="#1f2537", lw=2, label="Exact")
        ax.plot(
            x,
            data["u"][:, 0],
            color=color,
            lw=1.3,
            label={"fv": "FV", "p1": "P1 DG", "rf_100_1": "DG-RFM"}[m],
        )
    if c == "fan1":
        ax.plot(x, np.sign(x - 0.5), ":", color="grey", label="Expansion shock")
    ax.set_title(title)
    ax.set_xlim(
        *{"fan1": (0.24, 0.76), "shock1": (0.56, 0.64), "burg1": (0, 0.13), "sod1": (0.2, 0.93)}[c]
    )
    ax.grid(alpha=0.2)
axes[0, 0].legend(fontsize=7, frameon=False)
fig.savefig(FIGURES / "dg_profiles.pdf")
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
for c, title in zip(
    ("fan1", "shock1", "burg1", "burg2"), ("Fan", "Shock", "Burgers 1D", "Burgers 2D")
):
    ns = [16, 32, 64] if c == "burg2" else [64, 128, 256]
    axes[0].loglog(ns, [series(c, n, "rf").mean() for n in ns], "o-", label=title)
    if c != "burg2":
        axes[1].loglog(
            ns, [max(series(c, n, "filtered", "k_excess")) for n in ns], "o-", label=title
        )
for ax, title in zip(
    axes, ["Mean terminal L1 error", "Worst Kruzkov defect after quadratic filter"]
):
    ax.set(title=title, xlabel="Cells per axis")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(which="both", alpha=0.2)
fig.savefig(FIGURES / "dg_rates.pdf")

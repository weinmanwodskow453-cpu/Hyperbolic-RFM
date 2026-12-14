"""Render the stored terminal fields without rerunning the optimizer."""

import matplotlib
import numpy as np

from hyperrfm.paths import DATA, FIGURES

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGURES.mkdir(parents=True, exist_ok=True)

root = DATA
out = FIGURES
out.mkdir(parents=True, exist_ok=True)
fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), layout="constrained")
for ax, key, title in zip(
    axes.flat,
    ["box1", "burg1", "sod1", "sod1", "sod1", "contact2"],
    [
        "Advection | square pulse",
        "Burgers | shock",
        "Sod | density",
        "Sod | velocity",
        "Sod | pressure",
        "Euler | contact, y = 0.505",
    ],
):
    data = np.load(root / ("guard" if key == "sod1" else "hybrid") / (key + ".npz"))
    mask = slice(48, None, 96) if key == "contact2" else slice(None)
    for name, color in [("ref", "#192f48"), ("u", "#c44d24")]:
        u = data[name]
        y = u[:, 0]
        if "velocity" in title:
            y = u[:, 1] / y
        if "pressure" in title:
            y = 0.4 * (u[:, 2] - 0.5 * u[:, 1] ** 2 / y)
        ax.plot(
            data["z"][mask, 0],
            y[mask],
            color=color,
            lw=1.6,
            label="Exact" if name == "ref" else "Weak RFM",
        )
    ax.set(title=title, xlim=(0, 1), xlabel="x")
    ax.grid(alpha=0.2)
axes[0, 0].legend(frameon=False, fontsize=8)
fig.savefig(out / "profiles.pdf")
fig, axes = plt.subplots(2, 3, figsize=(10, 6), layout="constrained")
for axs, key in zip(axes, ["burg2", "contact2"]):
    data = np.load(root / "hybrid" / (key + ".npz"))
    ref, u = [data[k][:, 0].reshape(96, 96).T for k in ("ref", "u")]
    for i, (ax, a) in enumerate(zip(axs, [ref, u, abs(u - ref)])):
        kw = (
            dict(vmin=min(ref.min(), u.min()), vmax=max(ref.max(), u.max()))
            if i < 2
            else dict(vmin=0)
        )
        im = ax.imshow(
            a,
            origin="lower",
            extent=(0, 1, 0, 1),
            interpolation="nearest",
            cmap="viridis" if i < 2 else "magma",
            **kw,
        )
        ax.set(
            title=("Burgers" if key == "burg2" else "Contact density")
            + " | "
            + ["Exact", "Weak RFM", "Absolute error"][i],
            xlabel="x",
            ylabel="y",
        )
        fig.colorbar(im, ax=ax, shrink=0.78)
fig.savefig(out / "fields.pdf")

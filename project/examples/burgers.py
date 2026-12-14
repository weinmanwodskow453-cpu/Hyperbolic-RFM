"""Solve a moving shock and save the sampled state and a comparison plot."""

import argparse

import matplotlib
import numpy as np

from hyperrfm.dg.adaptive_modes import ScalarDG
from hyperrfm.paths import OUTPUT

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def initial(x):
    return (x < 0.5).astype(float)


def main(n=128, time=0.2):
    if not 0 < time < 1:
        raise ValueError("Choose 0 < time < 1 so the shock stays inside the domain.")
    solver = ScalarDG(
        n, periodic=False, p=2, adaptive=True, bank=True, entropy="family", count=17, seed=100
    )
    solver.solve(initial, T=time, cfl=0.1)
    x = (np.arange(4096) + 0.5) / 4096
    u = solver.evaluate(x)
    exact = (x < 0.5 + 0.5 * time).astype(float)
    print(
        "L1",
        np.abs(u - exact).mean(),
        "balance",
        abs((solver.U[:, 0] - solver.start).mean() - solver.net_inflow),
        "held-out entropy defect",
        solver.independent[1:].max(),
    )
    out = OUTPUT / "examples"
    out.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        out / "burgers.csv",
        np.column_stack((x, u, exact)),
        delimiter=",",
        header="x,numerical,exact",
        comments="",
    )
    fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
    ax.plot(x, exact, "--", color="#26364a", label="Exact")
    ax.plot(x, u, color="#c64622", label="DG-RFM")
    ax.set(xlabel="x", ylabel="u", title=f"Burgers shock at t = {time:g}, {n} cells")
    ax.legend()
    fig.savefig(out / "burgers.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cells", type=int, default=128)
    parser.add_argument("--time", type=float, default=0.2)
    args = parser.parse_args()
    main(args.cells, args.time)

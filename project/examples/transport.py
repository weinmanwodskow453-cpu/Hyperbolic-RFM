"""Two-dimensional periodic advection with a user-supplied flux and speed."""

import matplotlib
import torch

from hyperrfm.dg.dg_rfm import ModalDG
from hyperrfm.paths import OUTPUT

matplotlib.use("Agg")
import matplotlib.pyplot as plt


velocity = (0.5, -0.25)


def initial(x):
    phase = (x[:, 0] + x[:, 1]) % 1
    return torch.sin(2 * torch.pi * phase)[:, None]


def flux_speed(u, axis):
    a = velocity[axis]
    return a * u, torch.full_like(u[..., :1], abs(a))


def main():
    torch.set_num_threads(1)
    t = 0.2
    dg = ModalDG(2, 32, flux_speed, periodic=True, seed=100)
    dg.solve(initial, t, cfl=0.18)
    a = (torch.arange(192, dtype=torch.float64) + 0.5) / 192
    x = torch.cartesian_prod(a, a)
    u = dg.evaluate(x)
    ref = initial(x - t * x.new_tensor(velocity))
    print("L1", float((u - ref).abs().mean()), "mass change", float((dg.U[0] - dg.initial).mean()))
    out = OUTPUT / "examples"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(dict(points=x, solution=u, reference=ref, time=t), out / "transport.pt")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), layout="constrained")
    for i, (ax, v, title) in enumerate(
        zip(axes, [ref, u, (ref - u).abs()], ["Exact", "DG-RFM", "Absolute error"])
    ):
        colors = dict(vmin=-1, vmax=1, cmap="viridis") if i < 2 else dict(vmin=0, cmap="magma")
        im = ax.imshow(v.view(len(a), len(a)).T, origin="lower", extent=(0, 1, 0, 1), **colors)
        fig.colorbar(im, ax=ax, shrink=0.75)
        ax.set(title=title, xlabel="x", ylabel="y")
    fig.savefig(out / "transport.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()

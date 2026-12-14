"""Reproducible scalar DG ablations. One BLAS thread for small matrices."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import csv
from time import perf_counter

import numpy as np

from hyperrfm.dg.adaptive_modes import ScalarDG
from hyperrfm.paths import DATA

OUT = DATA / "mode_results"
CASES = ("fan1", "shock1", "burg1", "box1", "smooth")
METHODS = {
    "bank": (2, 1, True, "family"),
    "bank_soft": (2, 1, True, "family"),
    "relaxed": (2, 1, True, "family"),
    "narrow": (2, 0.4, True, "family"),
    "binary": (2, 1, True, "family"),
    "P2adapt": (2, 0, True, "family"),
    "P1": (1, 0, False, "square"),
    "old": (1, 1, False, "square"),
    "P2": (2, 0, False, "family"),
    "multi": (2, 1, False, "square"),
    "adapt": (2, 1, True, "square"),
    "family": (2, 1, False, "family"),
    "joint": (2, 1, True, "family"),
    "cubic": (3, 1, True, "family"),
    "single": (1, 1, False, "family"),
}


def ref(case, x, t):
    if case == "fan1":
        return np.clip((x - 0.5) / max(t, 1e-15), -1, 1)
    if case == "shock1":
        return (x < 0.5 + 0.5 * t).astype(float)
    if case == "burg1":
        return 0.25 + ((x - 0.25 * t) % 1 - 0.5) / (1 + t)
    if case == "box1":
        return (abs((x - 0.5 * t) % 1 - 0.5) < 0.25).astype(float)
    if case == "smooth":
        return np.sin(2 * np.pi * (x - 0.5 * t))
    raise ValueError(case)


def run(case, method, n, seed=100, save=False):
    p, width, adapt, entropy = METHODS[method]
    start = perf_counter()
    dg = ScalarDG(
        n,
        p=p,
        seed=seed,
        width=width,
        adaptive=adapt,
        entropy=entropy,
        blend=method != "binary",
        periodic=case not in ("fan1", "shock1"),
        linear=case in ("box1", "smooth"),
        relax=4.0 if method in ("relaxed", "bank_soft") else 0.0,
        bank=method.startswith("bank"),
    )
    dg.solve(lambda x: ref(case, x, 0.0))
    elapsed = perf_counter() - start
    x = (np.arange(8192) + 0.5) / 8192
    u = dg.evaluate(x)
    truth = ref(case, x, 0.2)
    if save and n == 128 and seed == 100:
        np.savez_compressed(OUT / f"{case}_{method}.npz", x=x, u=u, truth=truth)
    err = abs(u - truth)
    return dict(
        case=case,
        method=method,
        n=n,
        seed=seed,
        steps=dg.steps,
        L1=err.mean(),
        Linf=err.max(),
        balance=abs((dg.U[:, 0] - dg.start).mean() - (0.1 if case == "shock1" else 0.0)),
        square=dg.excess[0],
        train_k=max(dg.excess[1:], default=""),
        check_k=dg.independent[1:].max(),
        check_square=dg.independent[0],
        active=dg.active / max(1, dg.total),
        fallback=dg.fallback / dg.faces,
        switches=dg.switches,
        condition=dg.b.condition,
        gram=dg.b.gram_error,
        seconds=elapsed,
        overshoot=max(0.0, u.max() - dg.start.max(), dg.start.min() - u.min()),
    )


if __name__ == "__main__":
    import sys

    full = "--full" in sys.argv
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ("study.csv" if full else "pilot.csv")).open("w", newline="") as f:
        writer = None
        for n in [128, 64, 256] if full else [64]:
            for case in CASES:
                for method in METHODS:
                    if (
                        n != 128
                        and full
                        and method
                        not in (
                            "old",
                            "joint",
                            "single",
                            "P2",
                            "relaxed",
                            "adapt",
                            "bank",
                            "bank_soft",
                        )
                    ):
                        continue
                    for seed in range(100, 103 if full and METHODS[method][1] else 101):
                        row = run(case, method, n, seed, full)
                        if writer is None:
                            writer = csv.DictWriter(f, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        if seed == 100:
                            print(
                                n,
                                case,
                                method,
                                *[
                                    "%.3g" % row[k]
                                    for k in ("L1", "check_k", "fallback", "seconds")
                                ],
                                flush=True,
                            )
                f.flush()

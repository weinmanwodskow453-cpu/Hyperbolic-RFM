"""Matched-grid comparison of MUSCL, P1 DG and random modal DG."""

import argparse
import json
from time import perf_counter

import numpy as np
import torch

from hyperrfm.dg.dg_entropy import BurgersAudit
from hyperrfm.dg.dg_rfm import ModalDG
from hyperrfm.dg.jump_lift import JumpLift
from hyperrfm.paths import DATA
from validation.benchmarks import G, exact, gas_flux, grid, primitive

OUT = DATA / "dg_results"
CASES = ("fan1", "shock1", "burg1", "box1", "sod1", "burg2", "box2", "contact2")


def reference(case, x, t):
    if case in ("fan1", "shock1"):
        if case == "fan1":
            return ((x - 0.5) / max(t, 1e-14)).clamp(-1, 1)
        return (x < 0.5 + 0.5 * t).to(x)
    return exact(case, torch.cat((x, x.new_full((len(x), 1), t)), 1))


def experiment(case, n, method, seed=100, width=1.0, save=False):
    if case not in CASES:
        raise ValueError(case)
    d = int(case[-1])
    gas = case in ("contact2", "sod1")
    linear = case.startswith("box")
    periodic = case not in ("sod1", "fan1", "shock1")
    T = 0.2

    def initial(x):
        return reference(case, x, 0.0)

    def flux(u, j):
        if linear:
            a = (0.5, 0.25)[j]
            return a * u, torch.full_like(u, a)
        if not gas:
            return 0.5 * u.square(), u.abs()
        flat = u.reshape(-1, d + 2)
        r, v, p = primitive(flat)
        a = v[:, j : j + 1].abs() + (G * p / r).sqrt()
        return gas_flux(flat, flat)[:, :, j].reshape_as(u), a.reshape(*u.shape[:-1], 1)

    def admissible(u):
        r, v, p = primitive(u.reshape(-1, d + 2))
        return ((r > 0.01) & (p > 0.01)).reshape(*u.shape[:-1], 1)

    def psi(u, j):
        return (0.5 * (0.5, 0.25)[j] * u.square()) if linear else u**3 / 6

    start = perf_counter()
    row = dict(case=case, n=n, method=method, seed=seed, width=width)
    if method == "fv":
        fv = JumpLift(
            d,
            n,
            T,
            initial,
            flux,
            periodic=periodic,
            admissible=admissible if gas else None,
            cfl=0.18,
        )
        start_avg, end_avg = fv.frames[0], fv.frames[-1]
        row["steps"] = len(fv.times) - 1
    else:
        audit = BurgersAudit() if case in ("fan1", "burg1", "shock1") else None
        dg = ModalDG(
            d,
            n,
            flux,
            periodic=periodic,
            physical=admissible if gas else None,
            seed=seed,
            width=0.0 if method == "p1" else width,
            entropy_potential=None if gas else psi,
            entropy_filter=method == "filtered",
        ).solve(initial, T, observer=audit)
        if audit:
            row.update(
                k_excess=float(audit.excess.max()), worst_k=float(audit.k[audit.excess.argmax()])
            )
        start_avg, end_avg = dg.initial, dg.U[0]
        row["steps"] = dg.steps
        if not gas:
            row.update(excess=dg.entropy_excess, peak=dg.entropy_peak, infeasible=dg.infeasible)
    row["seconds"] = perf_counter() - start
    z = grid(d, 8192 if d == 1 else 257, [T])[0]
    x = z[:, :d]
    u = fv(z) if method == "fv" else dg.evaluate(x)
    ref = reference(case, x, T)
    balance = (end_avg - start_avg).reshape(-1, u.shape[-1]).mean(0)
    if case == "sod1":
        balance[1] -= 0.9 * T
    if case == "shock1":
        balance[0] -= 0.5 * T
    row.update(
        L1=(u - ref).abs().mean(0).tolist(),
        Linf=(u - ref).abs().amax(0).tolist(),
        balance=balance.tolist(),
    )
    if gas:
        r, v, p = primitive(u)
        _, vr, pr = primitive(ref)
        row.update(
            minrho=float(r.min()),
            minp=float(p.min()),
            velocity=float((v - vr).abs().mean()),
            pressure=float((p - pr).abs().mean()),
        )
    else:
        row.update(low=float(u.min()), high=float(u.max()))
        if case == "fan1":
            row["nonentropy_L1"] = float((u - initial(x)).abs().mean())
        if case == "shock1":
            row["position_error"] = abs(float((u > 0.5).double().mean()) - 0.6)
    if save:
        OUT.mkdir(parents=True, exist_ok=True)
        key = f"{case}_{n}_{method}" + (
            f"_{seed}_{width:g}" if method in ("rf", "filtered") else ""
        )
        (OUT / (key + ".json")).write_text(json.dumps(row, indent=2, allow_nan=False))
        if seed == 100 and width == 1:
            np.savez_compressed(OUT / (key + ".npz"), x=x.numpy(), u=u.numpy(), ref=ref.numpy())
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cases", nargs="*")
    p.add_argument("--n", type=int)
    p.add_argument("--seeds", type=int, nargs="+", default=[100])
    p.add_argument("--width", type=float, default=1.0)
    p.add_argument("--rf-only", action="store_true")
    p.add_argument("--filtered", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    for case in args.cases or CASES:
        for method in (
            ["filtered"] if args.filtered else ["rf"] if args.rf_only else ["fv", "p1", "rf"]
        ):
            for seed in args.seeds if method in ("rf", "filtered") else [100]:
                n = args.n or (128 if case.endswith("1") else 32)
                row = experiment(case, n, method, seed, args.width, True)
                print(case, n, method, seed, "%.6g" % row["L1"][0], row.get("excess"), flush=True)

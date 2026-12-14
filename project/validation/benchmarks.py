"""Reproducible finite-budget space-time weak RFM benchmarks."""

import json
from itertools import product
from math import pi, prod, sqrt

import torch

import pyrfm as rf
from hyperrfm.paths import DATA
from hyperrfm.weak.adaptive import hat_builder, solve
from hyperrfm.weak.constraints import StateConstraints
from hyperrfm.weak.entropy import Entropy
from hyperrfm.weak.weak_form import Face

CASES = ("adv1", "adv2", "box1", "box2", "burg1", "burg2", "euler1", "euler2", "contact2", "sod1")
G = 1.4


def conserved(r, v, p):
    return torch.cat((r, r * v, p / (G - 1) + 0.5 * r * v.square().sum(-1, keepdim=True)), 1)


def primitive(u):
    r, m = u[:, :1], u[:, 1:-1]
    v = m / r
    return r, v, (G - 1) * (u[:, -1:] - 0.5 * (m * v).sum(1, keepdim=True))


def gas_flux(z, u):
    r, v, p = primitive(u)
    return torch.cat(
        (
            u[:, 1:-1].unsqueeze(1),
            u[:, 1:-1, None] * v[:, None, :]
            + p[:, :, None] * torch.eye(v.shape[1], device=u.device, dtype=u.dtype),
            ((u[:, -1:] + p) * v).unsqueeze(1),
        ),
        1,
    )


def star():
    # Match the left isentropic fan to the right Rankine-Hugoniot shock.
    lo, hi = 0.1, 1.0
    for _ in range(60):
        p = (lo + hi) / 2
        left = 2 * sqrt(G) / (G - 1) * (1 - p ** ((G - 1) / (2 * G)))
        right = (p - 0.1) * sqrt(2 / ((G + 1) * 0.125) / (p + 0.1 * (G - 1) / (G + 1)))
        if left > right:
            lo = p
        else:
            hi = p
    return p, left


def sod(z):
    x, t = z[:, :1] - 0.5, z[:, 1:]
    s = x / t.clamp_min(1.0e-14)
    p, v = star()
    a, b = sqrt(G), (G - 1) / (G + 1)
    tail = v - a * p ** ((G - 1) / (2 * G))
    shock = sqrt(((G + 1) * p + (G - 1) * 0.1) / (0.25))
    fan = (2 - (G - 1) * s / a).clamp_min(0) / (G + 1)

    def combine(l, f, ls, rs, r):
        return torch.where(
            s < -a,
            l,
            torch.where(s < tail, f, torch.where(s < v, ls, torch.where(s < shock, rs, r))),
        )

    rho = combine(
        1.0, fan ** (2 / (G - 1)), p ** (1 / G), 0.125 * (p / 0.1 + b) / (b * p / 0.1 + 1), 0.125
    )
    vel = combine(0.0, 2 * (a + s) / (G + 1), v, v, 0.0)
    pressure = combine(1.0, fan ** (2 * G / (G - 1)), p, p, 0.1)
    return conserved(rho, vel, pressure)


def exact(case, z):
    if case == "sod1":
        return sod(z)
    x, t = z[:, :-1], z[:, -1:]
    if case.startswith("burg"):
        # flux in each direction u^2/2, planar shock with speed d*c
        d, c = x.shape[1], 0.25
        return c + ((x.sum(1, keepdim=True) - d * c * t) % 1 - 0.5) / (1 + d * t)
    v = z.new_tensor([0.5, 0.25][: x.shape[1]])
    y = (x - v * t) % 1
    if case.startswith("box"):
        return ((y >= 0.25) & (y < 0.75)).all(1, keepdim=True).to(z)
    phase = y.sum(1, keepdim=True) % 1
    wave = torch.sin(2 * pi * phase)
    if case.startswith("adv"):
        return wave
    r = 1 + 0.2 * (wave if case.startswith("euler") else torch.where(phase < 0.5, 1.0, -1.0))
    return conserved(r, v.expand_as(x), torch.ones_like(r))


def plane(space, q, axis, value):
    xs, ws = rf.GaussQuad().rule(q)
    axes = []
    for j, ((a, b), n) in enumerate(zip(space.bounds, space.cells)):
        h = (b - a) / n
        axes.append(
            [(value, 1.0)]
            if j == axis
            else [(a + (i + x) * h, w * h) for i in range(n) for x, w in zip(xs, ws)]
        )
    rule = rf.QuadratureRule()
    for node in product(*axes):
        z, w = zip(*node)
        rule.eval_integrand(torch.tensor(z, dtype=torch.float64), prod(w))
    return rule


def grid(d, n, times):
    a = (torch.arange(n, dtype=torch.float64) + 0.5) / n
    x = torch.cartesian_prod(*([a] * d)).reshape(-1, d)
    return torch.stack([torch.cat((x, x.new_full((len(x), 1), t)), 1) for t in times])


class Hybrid(rf.STRFMBase):
    """WeakForm value features only. Replace some random columns at fixed cost."""

    def features(self, *, xt):
        raw = super().features(xt=xt)
        k = [[i] for i in range(1, 5)] if self.dim == 1 else [[1, 0], [0, 1], [1, 1], [1, -1]]
        phase = 2 * pi * (xt[:, :-1] @ xt.new_tensor(k).T)
        space = torch.cat((phase.cos(), phase.sin()), 1)
        t = (xt[:, -1:] - self.time_interval[0]) / (self.time_interval[1] - self.time_interval[0])
        extra = torch.cat([space * t**i for i in range(3)], 1)
        values = torch.cat((raw.cat(dim=1)[:, extra.shape[1] :], extra), 1)
        return type(raw)([values], shape=raw.shape)


def run(
    case,
    seed=100,
    hybrid=False,
    damping=1e-6,
    guard=False,
    *,
    jump_n=None,
    ridge=0.0,
    refined=False,
):
    from hyperrfm.dg.jump_lift import InitialGate, JumpLift

    d = int(case[-1])
    tube = case == "sod1"
    gas = case.startswith(("euler", "contact", "sod"))
    burg = case.startswith("burg")
    T = 0.2
    bounds = [(0.0, 1.0)] * d + [(0.0, T)]
    cells = (16, 4) if d == 1 else (6, 6, 3)
    modes = ["free" if tube else "periodic"] * d

    def model(i):
        cls = Hybrid if hybrid and not tube else rf.STRFMBase
        if jump_n:
            cls = InitialGate
        return cls(
            dim=d,
            domain=[0.0, 1.0] * d,
            time_interval=[0.0, T],
            n_hidden=(36 if d == 1 else 48) + 8 * i,
            seed=seed,
            dtype=torch.float64,
        )

    def flux(z, u):
        if gas:
            return gas_flux(z, u)
        if burg:
            return (0.5 * u.square()).unsqueeze(-1).expand(-1, -1, d)
        return u.unsqueeze(-1) * z.new_tensor([0.5, 0.25][:d])

    if jump_n:
        if hybrid or guard:
            raise ValueError("incompatible lifting options")

        def initial(x):
            return exact(case, torch.cat((x, torch.zeros_like(x[:, :1])), 1))

        def physical(u):
            r, v, p = primitive(u.reshape(-1, d + 2))
            return ((r > 0.01) & (p > 0.01)).reshape(*u.shape[:-1], 1)

        def normal(u, j):
            flat = u.reshape(-1, u.shape[-1])
            f = flux(flat, flat)[:, :, j]
            if gas:
                r, v, p = primitive(flat)
                speed = v[:, j : j + 1].abs() + (G * p / r).sqrt()
            else:
                speed = flat.abs() if burg else torch.full_like(flat, [0.5, 0.25][j])
            return f.reshape_as(u), speed.reshape(*u.shape[:-1], 1)

        predictor = JumpLift(
            d, jump_n, T, initial, normal, periodic=not tube, admissible=physical if gas else None
        )
    if jump_n and refined:
        init_rule = rf.QuadratureRule()
        for point in grid(d, jump_n, [0.0])[0]:
            init_rule.eval_integrand(point, 1.0 / jump_n**d)

    def options(space, q, plan):
        faces = []
        if tube:
            for side in (0, 1):

                def outward(z, u, sign=2 * side - 1):
                    # Constant exterior states until the waves reach the boundary.
                    return u.new_tensor([0.0, -1.0 if sign < 0 else 0.1, 0.0]).expand_as(u)

                faces.append(Face(plane(space, q, 0, float(side)), outward))

        def lift(z):
            r = z.new_ones(len(z), 1)
            if guard:
                h = torch.tanh((0.5 - z[:, :1]) * 20)
                return conserved(0.5625 + 0.4375 * h, r * 0, 0.55 + 0.45 * h)
            return conserved(
                r * (0.5625 if tube else 1.0),
                r * z.new_tensor([0.0] if tube else [0.5, 0.25][:d]),
                r * (0.55 if tube else 1.0),
            )

        return dict(
            flux=flux,
            components=d + 2 if gas else 1,
            faces=faces,
            lift=predictor if jump_n else lift if gas else None,
            initial=(
                init_rule if jump_n and refined else plane(space, q, d, 0.0),
                lambda z: exact(case, z),
            ),
        )

    order = (6 if d == 1 else 4) if refined else (3 if d == 1 else 2)
    build = hat_builder(bounds, cells, model, options, boundary=modes, order=order)

    def constraints(f, p, check):
        n = (64 if d == 1 else 12) + 2 * p.samples + int(check) * 5
        z = grid(d, n, torch.linspace(0, T, 6 + int(check), dtype=torch.float64).tolist())
        if guard:
            z = grid(1, 257 if check else 128, torch.linspace(0, T, 17 if check else 11).tolist())
        if gas:

            def margin(z, u):
                flat = u.flatten(0, 1)
                r, v, pressure = primitive(flat)
                g = torch.cat((r, pressure), 1).reshape(*u.shape[:2], 2) - 0.01
                if guard and not check:
                    return torch.where(g < 0.03, torch.full_like(g, -torch.inf), g)
                return g

            return None, StateConstraints(f, z, margin=margin)
        lo, hi = (-0.25, 0.75) if burg else ((0.0, 1.0) if case.startswith("box") else (-1.0, 1.0))
        e = Entropy(f, f.tests if check else f.original_space, [0.0, 0.25, 0.5]) if burg else None
        return e, StateConstraints(
            f, z, lower=lo, upper=hi, periodic=d == 1, tv_limit=2 * (hi - lo) if d == 1 else None
        )

    def assemble(p):
        f, c = build(p)
        f.original_space = f.tests
        return f, c

    weights = {"domain": 1.0} if gas else {"bounds": 0.01}
    if d == 1 and not gas:
        weights["tv"] = 0.0001
    if burg:
        weights["entropy"] = 0.00001
    limits = {k: {"bounds": 0.05, "domain": 0.0, "tv": 0.2, "entropy": 0.5}[k] for k in weights}
    result = solve(
        assemble,
        target=1e-5,
        matrix_tol=0.05,
        residual_tol=0.005,
        weights=weights,
        constraints=constraints,
        limits=limits,
        rounds=2,
        iterations=12,
        chunk_size=32,
        damping=damping,
        ridge=ridge,
    )
    z = grid(d, 1024 if d == 1 else 96, [0.0, T])
    u = result.form.evaluate(z.flatten(0, 1), result.w).reshape(2, len(z[0]), -1)
    ref = torch.stack([exact(case, x) for x in z])
    err = u[-1] - ref[-1]
    last = result.history[-1]
    row = dict(
        case=case,
        seed=seed,
        accepted=result.accepted,
        actions=[s.action for s in result.history],
        flags=last.flags,
        beta=last.audit.beta_check,
        residual=last.audit.pool_residual,
        violations=last.check,
        L1=err.abs().mean(0).tolist(),
        L2=err.square().mean(0).sqrt().tolist(),
        Linf=err.abs().amax(0).tolist(),
        initial_L1=(u[0] - ref[0]).abs().mean(0).tolist(),
        balance=(
            (u[-1] - ref[0]).mean(0) - (u.new_tensor([0.0, 0.9 * T, 0.0]) if tube else 0)
        ).tolist(),
    )
    if gas:
        r, v, p = primitive(u[-1])
        _, vr, pr = primitive(ref[-1])
        row.update(
            v_L1=(v - vr).abs().mean(0).tolist(),
            p_L1=float((p - pr).abs().mean()),
            min_rho=float(r.min()),
            min_p=float(p.min()),
        )
    if jump_n:
        base = predictor(z[-1])
        a = last.audit
        row.update(
            n=jump_n,
            ridge=ridge,
            refined=refined,
            steps=len(predictor.times) - 1,
            metric_change=a.orthogonality_check,
            coupling_change=a.coupling_change,
            predictor_L1=(base - ref[-1]).abs().mean(0).tolist(),
            correction_L1=(base - u[-1]).abs().mean(0).tolist(),
            predictor_balance=(
                (base - ref[0]).mean(0) - (u.new_tensor([0.0, 0.9 * T, 0.0]) if tube else 0)
            ).tolist(),
            quadrature_change=a.residual_change,
            predictor_residual=float(result.form.residual(torch.zeros_like(result.w)).norm()),
            corrected_residual=float(result.form.residual(result.w).norm()),
        )
    return row, z[-1], u[-1], ref[-1]


if __name__ == "__main__":
    import sys

    torch.set_num_threads(2)
    hybrid = "--hybrid" in sys.argv
    damped = "--damped" in sys.argv
    guard = "--guard" in sys.argv
    out = DATA / ("guard" if guard else "damped" if damped else "hybrid" if hybrid else "results")
    out.mkdir(parents=True, exist_ok=True)
    if damped and hybrid:
        raise ValueError("choose one comparison at a time")
    if guard and (hybrid or damped):
        raise ValueError("guard is a separate Sod experiment")
    for case in [x for x in sys.argv[1:] if x not in ("--hybrid", "--damped", "--guard")] or (
        ["sod1"] if guard else CASES[:-1] if hybrid else CASES
    ):
        if case not in CASES or (hybrid and case == "sod1"):
            raise ValueError(case)
        if guard and case != "sod1":
            raise ValueError(case)
        row, z, u, ref = run(case, hybrid=hybrid, damping=0.01 if damped else 1e-6, guard=guard)
        if guard:
            row["guard"] = True
        if damped:
            row["damping"] = 0.01
        if case == "sod1" or hybrid and case in ("box1", "burg1", "contact2", "burg2"):
            import numpy as np

            np.savez_compressed(out / (case + ".npz"), z=z.numpy(), u=u.numpy(), ref=ref.numpy())
        row["hybrid"] = hybrid
        print(case, row["accepted"], row["flags"], row["L1"], flush=True)
        (out / (case + ".json")).write_text(json.dumps(row, indent=2, allow_nan=False))

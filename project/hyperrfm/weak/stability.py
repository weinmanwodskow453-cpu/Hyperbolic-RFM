"""Finite-dimensional dual norms and stability diagnostics in component-major order."""

import math
from dataclasses import dataclass, replace

import torch
from torch import Tensor


def gram(values, weights, derivatives=None, *, scales=None):
    """Mass Gram, optionally plus scaled derivative products (Q,N,axes)."""
    weights = weights.reshape(-1)
    if values.ndim != 2 or len(weights) != len(values):
        raise ValueError("expected (Q,N) values and Q weights")
    g = values.T @ (weights[:, None] * values)
    if derivatives is not None:
        if derivatives.ndim != 3 or derivatives.shape[:2] != values.shape:
            raise ValueError("expected derivatives (Q,N,axes)")
        d = derivatives
        if scales is not None:
            s = torch.as_tensor(scales, dtype=g.dtype, device=g.device)
            if s.shape != (d.shape[2],) or not torch.isfinite(s).all() or (s <= 0).any():
                raise ValueError("one positive finite scale per axis required")
            d = d * s
        g = g + torch.einsum("qia,qja,q->ij", d, d, weights)
    elif scales is not None:
        raise ValueError("scales require derivatives")
    return (g + g.T) / 2


def _factor(g, name):
    if not torch.isfinite(g).all() or not torch.allclose(g, g.T):
        raise ValueError(f"{name} must be finite and symmetric")
    L, info = torch.linalg.cholesky_ex((g + g.T) / 2)
    if info.item() or not torch.isfinite(L).all():
        raise ValueError(f"{name} is not positive definite; check quadrature and basis rank")
    return L


@dataclass(frozen=True)
class Stability:
    beta: float
    direction: Tensor
    rank: int
    singular_values: Tensor


def inf_sup(B, G, H):
    """Smallest normalized gain and H-unit trial vector, including rectangular kernels."""
    n, m = B.shape
    if not n or not m or G.shape != (n, n) or H.shape != (m, m):
        raise ValueError("inconsistent coupling and Gram dimensions")
    if not torch.isfinite(B).all():
        raise ValueError("coupling must be finite")
    lg, lh = _factor(G, "test Gram"), _factor(H, "trial Gram")
    left = torch.linalg.solve_triangular(lg, B, upper=False)
    C = torch.linalg.solve_triangular(lh, left.T, upper=False).T
    _, s, vh = torch.linalg.svd(C, full_matrices=n < m)
    rank = int((s > max(n, m) * torch.finfo(s.dtype).eps * s[0]).sum())
    direction = torch.linalg.solve_triangular(lh.T, vh[-1, :, None], upper=True)
    return Stability(float(s[-1]) if rank == m else 0.0, direction, rank, s)


@dataclass(frozen=True)
class Enrichment:
    indices: tuple
    metric: Tensor
    stability: Stability
    history: tuple
    reason: str
    trial_basis: object = None

    @property
    def reached(self):
        return self.reason == "target"


def enrich(B, G, H, levels, *, target, greedy_steps=2, max_tests=None):
    """Select scalar tests in groups across components; G is the shared scalar Gram.

    B contains unwhitened rows for all components, H is the full trial Gram.
    All candidate rows must be assembled using the same quadrature and state.
    """
    levels = tuple(levels)
    n = len(levels)
    if not n or G.shape != (n, n) or B.shape[0] % n or not B.shape[0]:
        raise ValueError("incompatible candidate dimensions")
    if 0 not in levels or any(type(i) is not int or i < 0 for i in levels):
        raise ValueError("levels must be nonnegative integers including zero")
    if (
        not math.isfinite(target)
        or target <= 0
        or type(greedy_steps) is not int
        or greedy_steps < 0
    ):
        raise ValueError("need positive target and nonnegative greedy_steps")
    chosen = [i for i, level in enumerate(levels) if level == 0]
    budget = n if max_tests is None else max_tests
    if type(budget) is not int or budget < len(chosen):
        raise ValueError("budget must fit the coarse space")
    if not torch.isfinite(B).all():
        raise ValueError("nonfinite coupling")
    _factor(G, "candidate Gram")
    components = B.shape[0] // n
    eye = torch.eye(components, dtype=B.dtype, device=B.device)
    blocks = B.reshape(components, n, -1)
    history = []
    remaining = greedy_steps
    while True:
        g = G[chosen][:, chosen]
        b = blocks[:, chosen].reshape(-1, B.shape[1])
        check = inf_sup(b, torch.kron(eye, g.contiguous()), H)
        history.append((len(chosen), check.beta))
        if check.beta >= target:
            reason = "target"
            break
        if len(chosen) == n:
            reason = "exhausted"
            break
        if len(chosen) >= budget:
            reason = "budget"
            break
        selected = set(chosen)
        pool = [j for j in range(n) if j not in selected]
        ell = min(levels[j] for j in pool)
        layer = [j for j in pool if levels[j] == ell]
        if remaining:
            # Schur complement diagonal = squared orthogonal remainder norms.
            cross = G[chosen][:, pool]
            coeff = torch.cholesky_solve(cross, torch.linalg.cholesky(g))
            diag = G.diagonal()[pool]
            norm2 = diag - (cross * coeff).sum(0)
            values = (B @ check.direction).reshape(components, n)
            delta = values[:, pool] - values[:, chosen] @ coeff
            valid = norm2 > torch.finfo(G.dtype).eps * n * diag
            gain = torch.where(valid, delta.square().sum(0) / norm2, -1.0)
            best = int(gain.argmax())
            if gain[best] > 0:
                chosen.append(pool[best])
                remaining -= 1
                continue
        if len(chosen) + len(layer) > budget:
            reason = "budget"
            break
        chosen.extend(layer)
        remaining = greedy_steps
    return Enrichment(tuple(chosen), g, check, tuple(history), reason)


def form_grams(form, metric="h1", scales=None):
    """Return test Gram and full component-major trial Gram."""
    if isinstance(metric, Tensor):
        if scales is not None:
            raise ValueError("scales apply only to h1")
        G = metric
    elif metric in ("l2", "h1"):
        G = form.vector_gram(
            gram(form.V, form.weights, form.D if metric == "h1" else None, scales=scales)
        )
    else:
        raise ValueError("expected l2, h1 or a scalar test Gram")
    H = gram(form.P, form.weights)
    if form.m > 1:
        H = torch.kron(torch.eye(form.m, dtype=H.dtype, device=H.device), H.contiguous())
    return G, H


def adapt(
    form,
    space,
    w,
    *,
    target,
    metric="h1",
    scales=None,
    greedy_steps=2,
    max_tests=None,
    chunk_size=None,
    full_pool=False,
):
    """Diagnose a fixed WeakForm linearization and return a reduced WeakForm plus selection."""
    if form.tests is not space:
        raise ValueError("pass the same HatSpace instance used for assembly")
    G, H = form_grams(form, metric, scales)
    B = form.raw_jacobian(w, chunk_size=chunk_size).detach()
    levels = (0,) * form.n if full_pool else space.levels
    result = enrich(B, G, H, levels, target=target, max_tests=max_tests, greedy_steps=greedy_steps)
    return form.restrict(result.indices, result.metric), replace(
        result, trial_basis=form.trial_basis
    )

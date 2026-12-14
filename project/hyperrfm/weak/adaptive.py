"""Bounded least squares with independent feedback, no problem-specific defaults."""

from dataclasses import dataclass, replace
from math import isfinite, sqrt

import torch

from hyperrfm.weak.audit import audit
from hyperrfm.weak.entropy import JointResidual
from hyperrfm.weak.stability import adapt


@dataclass(frozen=True)
class Plan:
    # Refinement counters, interpreted by the problem's assembly callbacks.
    quadrature: int = 0
    tests: int = 0
    trial: int = 0
    samples: int = 0
    full_pool: bool = False


@dataclass(frozen=True)
class Step:
    plan: Plan
    weights: dict
    optimizer: str
    objective: float
    selected: int
    selection_status: str
    audit: object
    train: dict
    check: dict
    flags: tuple
    action: str


@dataclass(frozen=True)
class Result:
    form: object
    w: torch.Tensor
    history: tuple

    @property
    def accepted(self):
        return not self.history[-1].flags


def hat_builder(bounds, cells, model_factory, options, *, boundary=None, level=0, order=3):
    """Build paired views. options(space, order, plan) supplies WeakForm keyword data."""
    from hyperrfm.weak.hat_space import HatSpace
    from hyperrfm.weak.weak_form import WeakForm

    last_trial, model = None, None

    def build(plan):
        nonlocal last_trial, model
        if last_trial != plan.trial:
            model = model_factory(plan.trial)
            last_trial = plan.trial
        space = HatSpace(bounds, cells, level=level + plan.tests, boundary=boundary)

        def view(q):
            return WeakForm(model, space.quadrature(q), space, **options(space, q, plan))

        q = order + plan.quadrature
        fit = view(q).orthogonalize()
        return fit, view(q + 1).with_trial_basis(fit.trial_basis)

    return build


def least_squares(problem, w0, *, iterations=30, damping=1e-6, tol=1e-9, chunk_size=None):
    """Damped Gauss-Newton with augmented QR and backtracking on the joint objective."""
    if not isfinite(damping) or damping <= 0 or not isfinite(tol) or tol <= 0 or iterations < 1:
        raise ValueError("positive damping, tol and iterations required")
    w = w0.detach().reshape(-1, 1).clone()
    eye = torch.eye(w.numel(), dtype=w.dtype, device=w.device)
    r = problem.residual(w).detach()
    loss = r.square().sum()
    if not torch.isfinite(loss):
        raise ValueError(
            "nonfinite starting objective; check the initial state and physical domain"
        )
    for _ in range(iterations):
        if loss.sqrt() <= tol:
            return w, "residual", float(loss)
        J = problem.jacobian(w, chunk_size=chunk_size).detach()
        if not torch.isfinite(J).all():
            raise ValueError("nonfinite joint derivative")
        grad = J.T @ r
        if grad.abs().max() <= tol:
            return w, "stationary", float(loss)
        matrix = torch.cat((J, sqrt(damping) * eye))
        rhs = torch.cat((-r, torch.zeros_like(w)))
        p = torch.linalg.lstsq(matrix, rhs, driver="gels").solution
        slope = (grad * p).sum()
        for i in range(18):
            alpha = 0.5**i
            candidate = w + alpha * p
            nxt = problem.residual(candidate).detach()
            value = nxt.square().sum()
            if torch.isfinite(value) and value < loss and value <= loss + 2e-4 * alpha * slope:
                w, r, loss = candidate, nxt, value
                break
        else:
            return w, "stalled", float(loss)
        if (alpha * p).norm() <= tol * (1 + w.norm()):
            return w, "step", float(loss)
    return w, "iterations", float(loss)


def _transfer(previous, w, form):
    if previous.model is form.model:
        original = previous.coefficients(w)
        if form.trial_basis is not None:
            original = form.trial_basis.project(original)
        return original.T.contiguous().reshape(-1, 1)
    # The basis changed. Project the old full field on the new volume samples.
    if previous.m != form.m or previous.d != form.d or (form.weights <= 0).any():
        raise ValueError("transfer needs matching state dimensions and positive weights")
    target = previous.evaluate(form.xt, w) - form._offset
    a = form.weights.sqrt()[:, None]
    C = torch.linalg.pinv(a * form.P) @ (a * target)
    return C.T.contiguous().reshape(-1, 1)


def _joint(form, plan, validating, constraints, weights, ridge=0.0):
    entropy, state = constraints(form, plan, validating) if constraints else (None, None)
    return JointResidual(
        form,
        entropy,
        weight=weights.get("entropy", 0.0),
        constraints=state,
        ridge=ridge,
        penalties={k: v for k, v in weights.items() if k != "entropy"},
    )


def solve(
    build,
    *,
    target,
    matrix_tol,
    residual_tol,
    constraints=None,
    weights=None,
    limits=None,
    w0=None,
    rounds=5,
    iterations=30,
    metric="h1",
    chunk_size=None,
    growth=4.0,
    max_weight=1e6,
    damping=1e-6,
    tol=1e-9,
    ridge=0.0,
):
    """build(plan) -> full (fit,check); constraints(view,plan,validating) -> (entropy,state).

    A metric callback returns a full Gram per view. The caller controls mesh sizes,
    physics, data and resource limits. Always check Result.accepted before use.
    """
    weights, limits = dict(weights or {}), dict(limits or {})
    if (
        type(rounds) is not int
        or rounds < 1
        or not isfinite(growth)
        or growth <= 1
        or not isfinite(max_weight)
        or max_weight <= 0
        or set(weights) != set(limits)
        or any(not isfinite(x) or x < 0 for x in (*limits.values(), matrix_tol, residual_tol))
        or any(not isfinite(x) or x <= 0 or x > max_weight for x in weights.values())
    ):
        raise ValueError("invalid budget, weights or acceptance limits")
    history = []
    plan = Plan()
    previous = None
    w = None
    for _ in range(rounds):
        fit, check = build(plan)
        if previous is None:
            w = fit.xt.new_zeros(fit.size, 1) if w0 is None else w0.to(fit.xt).reshape(-1, 1)
        else:
            w = _transfer(previous, w, fit)
        if not torch.isfinite(w).all() or w.shape != (fit.size, 1):
            raise ValueError("invalid starting coefficients")
        gm = metric(fit) if callable(metric) else metric
        pair = (gm, metric(check)) if callable(metric) else metric
        small, selected = adapt(
            fit,
            fit.tests,
            w,
            target=target,
            metric=gm,
            full_pool=plan.full_pool,
            chunk_size=chunk_size,
        )
        joint = _joint(small, plan, False, constraints, weights, ridge)
        verify = _joint(check, plan, True, constraints, weights)
        if set(joint.weights) != set(weights) or set(verify.weights) != set(weights):
            raise ValueError("training and check constraints must match the configured weights")
        w, status, loss = least_squares(
            joint, w, iterations=iterations, damping=damping, tol=tol, chunk_size=chunk_size
        )
        report = audit(fit, check, selected, w, metric=pair, chunk_size=chunk_size)
        train, validation = joint.maxima(w), verify.maxima(w)
        flags = report.flags(target=target, matrix_tol=matrix_tol, residual_tol=residual_tol)
        if report.pool_residual > residual_tol:
            flags += ("pool",)
        if float(small.residual(w).norm()) > residual_tol:
            flags += ("training",)
        failed = [k for k in weights if max(train[k], validation[k]) > limits[k]]
        flags += tuple(failed)
        new_weights = weights.copy()
        next_plan = plan
        if not flags:
            action = "accepted"
        elif "quadrature" in flags or "trial_metric" in flags:
            action = "quadrature"
            next_plan = replace(plan, quadrature=plan.quadrature + 1)
        elif "trial_truncation" in flags:
            action = "trial"
            next_plan = replace(plan, trial=plan.trial + 1)
        elif (
            "stability" in flags
            or "test_space" in flags
            or ("pool" in flags and "fit" not in flags and len(selected.indices) < fit.n)
        ):
            if len(selected.indices) < fit.n:
                action = "full_pool"
                next_plan = replace(plan, full_pool=True)
            else:
                action = "tests"
                next_plan = replace(plan, tests=plan.tests + 1, full_pool=True)
        elif any(train[k] <= limits[k] < validation[k] for k in failed):
            action = "samples"
            next_plan = replace(plan, samples=plan.samples + 1)
        elif failed and any(weights[k] < max_weight for k in failed):
            action = "penalty"
            for k in failed:
                new_weights[k] = min(max_weight, weights[k] * growth)
        elif status == "iterations":
            action = "continue"
        else:
            action = "trial"
            next_plan = replace(plan, trial=plan.trial + 1)
        history.append(
            Step(
                plan,
                weights,
                status,
                loss,
                len(selected.indices),
                selected.reason,
                report,
                train,
                validation,
                flags,
                action,
            )
        )
        if not flags:
            break
        plan, weights, previous = next_plan, new_weights, small
    return Result(small, w, tuple(history))

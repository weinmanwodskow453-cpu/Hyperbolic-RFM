"""Independent quadrature diagnostics. A second finite rule is not a continuous bound."""

from dataclasses import dataclass
from math import isfinite, sqrt

import torch

from hyperrfm.weak.stability import _factor, form_grams, inf_sup


def _left(L, A):
    return torch.linalg.solve_triangular(L, A, upper=False)


def _normalized(A, left, right):
    return _left(right, _left(left, A).T).T


def stability_bound(beta, eps_g, eps_h, eps_b):
    """Lower bound given externally justified relative Gram and coupling bounds."""
    if not all(isfinite(x) and x >= 0 for x in (beta, eps_g, eps_h, eps_b)):
        raise ValueError("bounds must be finite and nonnegative")
    return max(0.0, sqrt(max(0.0, 1 - eps_g) * max(0.0, 1 - eps_h)) * beta - eps_b)


@dataclass(frozen=True)
class Audit:
    beta_fit: float
    beta_check: float
    check_lower: float
    gram_test_change: float
    gram_trial_change: float
    coupling_change: float
    residual_change: float
    selected_residual: float
    pool_residual: float
    missed_residual: float
    discarded_fit: float = 0.0
    discarded_check: float = 0.0
    orthogonality_fit: float = 0.0
    orthogonality_check: float = 0.0

    def flags(self, *, target, matrix_tol, residual_tol):
        """Absolute residual tolerances refer to the check-rule test norm."""
        if (
            not all(isfinite(x) and x >= 0 for x in (matrix_tol, residual_tol, target))
            or target == 0
        ):
            raise ValueError("need positive target and nonnegative tolerances")
        flags = []
        if self.discarded_check > matrix_tol or self.discarded_fit > matrix_tol:
            flags.append("trial_truncation")
        if max(self.orthogonality_fit, self.orthogonality_check) > matrix_tol:
            flags.append("trial_metric")
        if (
            max(self.gram_test_change, self.gram_trial_change, self.coupling_change) > matrix_tol
            or self.residual_change > residual_tol
        ):
            flags.append("quadrature")
        if min(self.beta_fit, self.beta_check) < target:
            flags.append("stability")
        if self.missed_residual > residual_tol:
            flags.append("test_space")
        if self.selected_residual > residual_tol:
            flags.append("fit")
        return tuple(flags)


@torch.no_grad()
def _compare(fit, check, w, indices, gf, hf, gc, hc, chunk_size):
    # Columns are state components. Whitening each column avoids a Kronecker
    # product for residuals, while the Jacobian uses component-major blocks.
    rf, rc = fit.raw(w).detach(), check.raw(w).detach()
    if not torch.isfinite(rf).all() or not torch.isfinite(rc).all():
        raise ValueError("nonfinite raw residual")
    L = _factor(gc, "check pool Gram")
    sub = gc[indices][:, indices]
    ls = _factor(sub, "check selected Gram")
    # Project the Riesz representative, without subtracting squared norms.
    selected = rc[indices]
    remainder = rc - gc[:, indices] @ torch.cholesky_solve(selected, ls)
    eye = torch.eye(rf.shape[1], device=gf.device, dtype=gf.dtype)
    Gf = torch.kron(eye, gf[indices][:, indices].contiguous())
    Gc = torch.kron(eye, sub.contiguous())

    def coupling(form):
        small = form.restrict(indices, None)
        return small.raw_jacobian(w, chunk_size=chunk_size)

    Bf, Bc = coupling(fit), coupling(check)
    bf = inf_sup(Bf, Gf, hf).beta
    bc = inf_sup(Bc, Gc, hc).beta
    lg = _factor(Gc, "check test Gram")
    lh = _factor(hc, "check trial Gram")
    dg = float(torch.linalg.matrix_norm(_normalized(Gf - Gc, lg, lg), ord=2))
    dh = float(torch.linalg.matrix_norm(_normalized(hf - hc, lh, lh), ord=2))
    db = float(torch.linalg.matrix_norm(_normalized(Bf - Bc, lg, lh), ord=2))
    basis = getattr(fit, "trial_basis", None)
    diagnostics = {}
    if basis is not None:
        for label, form in (("fit", fit), ("check", check)):
            probe = basis.check(form.original_P, form.weights)
            diagnostics["discarded_" + label] = probe.relative_discarded
            diagnostics["orthogonality_" + label] = probe.orthogonality_error
    result = Audit(
        bf,
        bc,
        stability_bound(bf, dg, dh, db),
        dg,
        dh,
        db,
        float(_left(L, rf - rc).norm()),
        float(_left(ls, selected).norm()),
        float(_left(L, rc).norm()),
        float(_left(L, remainder).norm()),
        **diagnostics,
    )
    if not all(isfinite(value) for value in vars(result).values()):
        raise ValueError("nonfinite audit diagnostic; check precision and quadrature")
    return result


def audit(fit, check, selection, w, *, metric="h1", scales=None, chunk_size=None):
    """Compare two full WeakForms at one fixed state, without reselecting tests.

    Use the same model, candidate object, data, flux and boundary conventions.
    Provide different volume rules and refine surface rules separately as needed.
    For custom metrics supply (fit_gram, check_gram) on the full candidate pool.
    """
    if fit.model is not check.model or fit.tests is not check.tests or fit.m != check.m:
        raise ValueError("expected the same frozen model, test pool and component count")
    if not (
        getattr(fit, "trial_basis", None)
        is getattr(check, "trial_basis", None)
        is selection.trial_basis
    ):
        raise ValueError("reuse the same trial basis for selection, fit and check")
    if torch.equal(fit.xt, check.xt) and torch.equal(fit.weights, check.weights):
        raise ValueError("supply a distinct volume quadrature rule")
    if isinstance(metric, tuple) and len(metric) == 2:
        mf, mc = metric
    elif isinstance(metric, str):
        mf = mc = metric
    else:
        raise ValueError("provide a metric name or a pair of full test Grams")
    gf, hf = form_grams(fit, mf, scales)
    gc, hc = form_grams(check, mc, scales)
    for G, form in ((gf, fit), (gc, check)):
        if G.shape != (form.n, form.n):
            raise ValueError("expected a full scalar test Gram")
    idx = list(selection.indices)
    if not torch.allclose(gf[idx][:, idx], selection.metric):
        raise ValueError("use the same fitting metric and scales as adapt")
    return _compare(fit, check, w, idx, gf, hf, gc, hc, chunk_size)

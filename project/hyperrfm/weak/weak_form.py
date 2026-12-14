"""Space-time weak assembly for pyRFM. Coordinates are (x_1, ..., x_d, t)."""

from copy import copy
from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor

from hyperrfm.weak.trial_basis import TrialBasis
from pyrfm import QuadratureRule, RFMBase, STRFMBase


@dataclass(frozen=True)
class Face:
    """Signed outward space-time flux, including the normal. Subtracted once."""

    rule: QuadratureRule
    flux: Callable[[Tensor, Tensor], Tensor]


def compact_tests(centers: Tensor, radii: Tensor):
    """Nonnegative tensor-product smooth bumps. Input to the returned function is one point."""
    if centers.ndim != 2 or not centers.numel() or not centers.is_floating_point():
        raise ValueError("centers must be a nonempty floating (N, d+1) tensor")
    centers = centers.detach().clone()
    radii = torch.as_tensor(radii, device=centers.device, dtype=centers.dtype)
    radii = radii.expand_as(centers).detach().clone()
    if not (torch.isfinite(centers).all() and torch.isfinite(radii).all() and (radii > 0).all()):
        raise ValueError("centers must be finite and radii finite and positive")

    def evaluate(z):
        gap = 1 - ((z - centers.to(z)) / radii.to(z)).square()
        inside = gap > 0
        safe = torch.where(inside, gap, torch.ones_like(gap))
        bump = torch.exp(1 - safe.reciprocal())
        return torch.where(inside, bump, torch.zeros_like(bump)).prod(dim=-1)

    return evaluate


def _checked(value, shape, ref, name):
    if not isinstance(value, Tensor) or value.shape != shape:
        raise ValueError(f"{name} must return a tensor of shape {shape}")
    if value.device != ref.device or value.dtype != ref.dtype:
        raise ValueError(f"{name} must match the input dtype and device")
    return value


class WeakForm:
    """Global first-order balance law with shared scalar tests per component.

    tests(z) -> (N,) at a single point. Optional gradient(z) -> (N, d+1).
    flux(xt, u) -> (Q, m, d), source(xt, u) -> (Q, m).
    initial=(rule, u0), u0(xt) -> (Q0, m). All rules include time.
    faces contain outward space-time fluxes, excluding the supplied initial face.
    Optional lift(xt) -> (Q,m) adds prescribed data to the pyRFM expansion.
    """

    def __init__(
        self,
        model,
        volume,
        tests,
        flux,
        *,
        components=1,
        source=None,
        initial=None,
        faces=(),
        gradient=None,
        metric=None,
        lift=None,
    ):
        if not isinstance(model, (RFMBase, STRFMBase)):
            raise TypeError("expected a pyRFM RFMBase or STRFMBase")
        self.model = model
        self.spacetime = isinstance(model, STRFMBase)
        self.d = model.dim if self.spacetime else model.dim - 1
        if self.d < 1 or not isinstance(components, int) or components < 1:
            raise ValueError("need spatial coordinates, time and at least one component")
        self.m = components
        self.flux, self.source = flux, source
        self.tests = tests
        self.lift = lift
        self.xt, weights = self._nodes(volume)
        self.P = self._features(self.xt)
        self.original_P = self.P
        self.trial_basis = None
        self.size = self.P.shape[1] * self.m

        def values(points):
            v = torch.vmap(tests)(points)
            if v.ndim != 2 or not v.shape[1]:
                raise ValueError("tests(z) must return a nonempty vector")
            return _checked(
                v, (len(points), getattr(self, "n", v.shape[1])), points, "tests"
            ).detach()

        self.V = values(self.xt)
        self.n = self.V.shape[1]
        vectors = getattr(tests, "test_vectors", None)
        self.test_vectors = None
        if vectors is not None:
            self.test_vectors = (
                _checked(vectors.to(self.xt), (self.n, self.m), self.xt, "test_vectors")
                .detach()
                .clone()
            )
        derivative = torch.func.jacfwd(tests) if gradient is None else gradient
        self.D = _checked(
            torch.vmap(derivative)(self.xt), (len(self.xt), self.n, self.d + 1), self.xt, "gradient"
        ).detach()
        if not (torch.isfinite(self.D).all() and torch.isfinite(self.V).all()):
            raise ValueError("non-finite test values or derivatives")
        self.weights = weights
        self._time = (self.D[:, :, -1] * weights[:, None]).T @ self.P
        self._space = self.D[:, :, :-1] * weights[:, None, None]
        self._value = self.V * weights[:, None]
        self._offset = self._lifting(self.xt)
        self._initial = (self.D[:, :, -1] * weights[:, None]).T @ self._offset
        self.initial_data = None
        if initial is not None:
            rule, u0 = initial
            z, a = self._nodes(rule)
            data = _checked(u0(z), (len(z), self.m), z, "initial data")
            self.initial_data = (z, a, data.detach().clone())
            self._initial = self._initial + (values(z).T @ (a[:, None] * data)).detach()
        self._faces = []
        self.face_rules = []
        for face in faces:
            z, a = self._nodes(face.rule)
            self.face_rules.append((z, a))
            self._faces.append(
                (z, self._features(z), self._lifting(z), (values(z) * a[:, None]).T, face.flux)
            )

        self.gram = self._gram(metric)
        self._L = None
        if self.gram is not None:
            self._L, info = torch.linalg.cholesky_ex(self.gram)
            if info.item() or not torch.isfinite(self._L).all():
                raise ValueError(
                    "Gram matrix must be positive definite; check test rank and quadrature"
                )

    def _nodes(self, rule):
        z = rule.positions().to(device=self.model.device, dtype=self.model.dtype)
        a = rule.weights().to(z).reshape(-1)
        if z.ndim != 2 or not len(z) or z.shape != (a.numel(), self.d + 1):
            raise ValueError(f"expected nonempty quadrature points (Q, {self.d + 1}), time last")
        if not z.is_floating_point() or not torch.isfinite(z).all() or not torch.isfinite(a).all():
            raise ValueError("quadrature must use finite real points and weights")
        return z.detach(), a.detach()

    def _features(self, z):
        blocks = self.model.features(xt=z) if self.spacetime else self.model.features(z)
        return blocks.cat(dim=1).detach()

    def _lifting(self, z):
        if self.lift is None:
            return z.new_zeros(len(z), self.m)
        return _checked(self.lift(z), (len(z), self.m), z, "lift").detach()

    def evaluate(self, xt, w):
        """Full state at new points, including lifting, without mutating model.W."""
        values = self._features(xt)
        if self.trial_basis is not None:
            values = values @ self.trial_basis.transform
        return values @ self._coordinates(w) + self._lifting(xt)

    def vector_gram(self, scalar_gram):
        """For tests v_i = l_i p_i multiply scalar products by l_i dot l_j."""
        if self.test_vectors is None:
            return scalar_gram
        return scalar_gram * (self.test_vectors @ self.test_vectors.T)

    def _gram(self, metric):
        if metric is None:
            return None
        if isinstance(metric, Tensor):
            g = _checked(metric, (self.n, self.n), self.xt, "metric").detach()
        elif metric in ("l2", "h1"):
            g = self.V.T @ self._value
            if metric == "h1":
                g = g + torch.einsum("qia,qja,q->ij", self.D, self.D, self.weights)
            g = self.vector_gram(g)
        else:
            raise ValueError("metric must be None, 'l2', 'h1' or a Gram tensor")
        if not torch.allclose(g, g.T):
            raise ValueError("Gram matrix must be symmetric")
        return (g + g.T) / 2

    def orthogonalize(self, *, rtol=None, atol=0.0):
        """Fit the trial basis on this volume rule and return a new solver view."""
        if self.trial_basis is not None:
            raise ValueError("use the untransformed form to fit trial coordinates")
        basis = TrialBasis.fit(self.P, self.weights, rtol=rtol, atol=atol, model=self.model)
        return self.with_trial_basis(basis)

    def with_trial_basis(self, basis):
        """Reuse the fitting transform on a different quadrature, including all traces."""
        if self.trial_basis is not None or basis.model is not self.model:
            raise ValueError("expected untransformed form and basis from the same model")
        out = copy(self)
        out.trial_basis = basis
        out.P = self.P @ basis.transform
        out.size = basis.rank * self.m
        out._time = (self.D[:, :, -1] * self.weights[:, None]).T @ out.P
        out._faces = [
            (z, p @ basis.transform, lift, trace, fn) for z, p, lift, trace, fn in self._faces
        ]
        return out

    def _coordinates(self, w):
        if w.shape not in ((self.size,), (self.size, 1)):
            raise ValueError(f"expected {self.size} coefficients as vector or column")
        _checked(w, w.shape, self.xt, "coefficients")
        return w.reshape(self.m, -1).T

    def coefficients(self, w):
        """Return the original pyRFM model.W, even when solving in reduced coordinates."""
        C = self._coordinates(w)
        return C if self.trial_basis is None else self.trial_basis.transform @ C

    def raw(self, w):
        """Before whitening: (N,m) for shared scalar tests, (N,1) for vector tests."""
        C = self._coordinates(w)
        u = self.P @ C + self._offset
        f = _checked(self.flux(self.xt, u), (*u.shape, self.d), u, "flux")
        r = self._time @ C + torch.einsum("qid,qmd->im", self._space, f)
        if self.source is not None:
            r = r + self._value.T @ _checked(self.source(self.xt, u), u.shape, u, "source")
        r = r + self._initial
        for z, p, lift, trace, flux in self._faces:
            normal_flux = _checked(flux(z, p @ C + lift), (len(z), self.m), z, "face flux")
            r = r - trace @ normal_flux
        if self.test_vectors is not None:
            return (r * self.test_vectors).sum(dim=1, keepdim=True)
        return r

    def residual(self, w):
        """Column residual for pyrfm.nonlinear_least_square(fcn=..., method='newton')."""
        r = self.raw(w)
        if self._L is not None:
            r = torch.linalg.solve_triangular(self._L, r, upper=False)
        return r.T.reshape(-1, 1)

    def raw_jacobian(self, w, *, chunk_size=None):
        """Unweighted coupling in component-major order, regardless of self.gram."""

        def column(x):
            return self.raw(x).T.reshape(-1)

        return torch.func.jacrev(column, chunk_size=chunk_size)(w).reshape(-1, self.size)

    def restrict(self, indices, metric):
        """Reuse frozen quadrature and trial data, selecting only the requested tests."""
        indices = tuple(indices)
        idx = torch.tensor(indices, device=self.xt.device, dtype=torch.long)
        if not indices or idx.min() < 0 or idx.max() >= self.n or len(set(indices)) != len(indices):
            raise ValueError("expected distinct valid test indices")
        out = copy(self)
        out.n = len(indices)
        out.tests = lambda z: self.tests(z).index_select(-1, idx.to(z.device))
        if self.test_vectors is not None:
            out.test_vectors = self.test_vectors[idx]
            out.tests.test_vectors = out.test_vectors
        out.V, out.D = self.V[:, idx], self.D[:, idx]
        out._space, out._value = self._space[:, idx], self._value[:, idx]
        out._initial, out._time = self._initial[idx], self._time[idx]
        out._faces = [(z, p, lift, trace[idx], fn) for z, p, lift, trace, fn in self._faces]
        out.gram = out._gram(metric)
        out._L = None if out.gram is None else torch.linalg.cholesky(out.gram)
        return out

    def jacobian(self, w, *, chunk_size=None):
        """Dense derivative of the same weighted residual, optionally in row batches."""
        return torch.func.jacrev(self.residual, chunk_size=chunk_size)(w).reshape(-1, self.size)

    def linear_system(self, *, chunk_size=None):
        """Return A,b for affine callbacks only, with residual(w) = A @ w - b."""
        zero = self.xt.new_zeros(self.size, 1)
        return self.jacobian(zero, chunk_size=chunk_size), -self.residual(zero)

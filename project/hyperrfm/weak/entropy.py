"""One-sided entropy constraints on a separate, nonnegative test family."""

from dataclasses import dataclass
from math import isfinite, sqrt

import torch

from hyperrfm.weak.hat_space import HatSpace
from hyperrfm.weak.weak_form import _checked


@dataclass(frozen=True)
class EntropyReport:
    maximum: float
    rms: float
    test_index: int
    parameter: float


class Entropy:
    """Mass-normalized inequalities E >= 0, with one column per parameter.

    Built-in Kruzkov pairs require a scalar homogeneous law with flux f(u).
    Custom pair(xt,u,k) returns eta (Q,K), q (Q,K,d); k has shape (K,).
    Boundary callbacks return signed outward entropy flux (Q,K), in form face order.
    """

    def __init__(self, form, tests, parameters, *, pair=None, entropy_source=None, face_fluxes=()):
        if not isinstance(tests, HatSpace):
            raise TypeError("use a separate nonnegative HatSpace for entropy tests")
        if form.initial_data is None:
            raise ValueError(
                "initial-face quadrature and data are required for nodal entropy tests"
            )
        if pair is None and (form.m != 1 or form.source is not None or entropy_source is not None):
            raise ValueError("built-in Kruzkov pairs require a scalar law without a source")
        if form.source is not None and entropy_source is None:
            raise ValueError("supply the entropy source for this balance law")
        self.form = form
        self.tests = tests.nodal()
        self.k = (
            torch.as_tensor(parameters, dtype=form.xt.dtype, device=form.xt.device).detach().clone()
        )
        if self.k.ndim != 1 or not self.k.numel() or not torch.isfinite(self.k).all():
            raise ValueError("expected a nonempty finite parameter vector")
        if (self.k[1:] <= self.k[:-1]).any():
            raise ValueError("parameters must be strictly increasing")
        self.pair = pair
        self.entropy_source = entropy_source
        self.face_fluxes = tuple(face_fluxes)
        if len(self.face_fluxes) != len(form._faces):
            raise ValueError("provide one outward entropy flux per face")
        if not self.face_fluxes and any(
            mode not in ("zero", "periodic") for mode in tests.boundary
        ):
            raise ValueError("open entropy test traces require explicit face fluxes")
        z = form.xt
        if (form.weights <= 0).any():
            raise ValueError("positive entropy quadrature weights required")
        box = z.new_tensor(self.tests.bounds)
        if box.shape[0] != z.shape[1] or (z < box[:, 0]).any() or (z > box[:, 1]).any():
            raise ValueError("volume quadrature outside entropy test bounds")
        V = self.tests(z)
        D = torch.vmap(torch.func.jacfwd(self.tests))(z)
        self.weighted = (V * form.weights[:, None]).T
        self.mass = self.weighted.sum(1, keepdim=True)
        if (self.mass <= 0).any() or not torch.isfinite(self.mass).all():
            raise ValueError("unresolved entropy tests; refine volume quadrature")
        self.time = (D[:, :, -1] * form.weights[:, None]).T
        self.space = D[:, :, :-1] * form.weights[:, None, None]
        x0, a, data = form.initial_data
        if not torch.allclose(x0[:, -1], box[-1, 0].expand(len(x0))):
            raise ValueError("initial nodes must lie on the initial time plane")
        if (a <= 0).any():
            raise ValueError("positive initial quadrature weights required")
        traces0 = self.tests(x0)
        # The terminal basis is removed, but the entire initial layer must be sampled.
        if int((traces0.T @ a > 0).sum()) < len(self.tests) // self.tests.cells[-1]:
            raise ValueError("refine initial quadrature to cover every initial entropy test")
        eta0 = (data - self.k).abs() if pair is None else self._custom(x0, data)[0]
        self.initial = (traces0.T @ (a[:, None] * eta0)).detach()
        self.traces = []
        for points, weights in form.face_rules:
            if (weights <= 0).any():
                raise ValueError("positive face quadrature weights required")
            self.traces.append((self.tests(points) * weights[:, None]).T)
        if pair is None:
            # Evaluate f(k) only once. The same pointwise flux is used in conservation.
            self.fk = torch.stack(
                [
                    _checked(
                        form.flux(z, torch.ones_like(z[:, :1]) * k), (len(z), 1, form.d), z, "flux"
                    )[:, 0, :]
                    for k in self.k
                ],
                dim=1,
            ).detach()
            if not torch.isfinite(self.fk).all() or not torch.allclose(
                self.fk, self.fk[:1].expand_as(self.fk)
            ):
                raise ValueError("built-in pairs require finite autonomous flux f(u)")

    def _custom(self, z, u):
        eta, q = self.pair(z, u, self.k)
        shape = (len(z), len(self.k))
        return (
            _checked(eta, shape, z, "entropy"),
            _checked(q, (*shape, self.form.d), z, "entropy flux"),
        )

    def raw(self, w):
        """Signed, unnormalized E: positive dissipation is admissible."""
        form = self.form
        C = form._coordinates(w)
        u = form.P @ C + form._offset
        if self.pair is None:
            diff = u - self.k
            eta = diff.abs()
            q = diff.sign()[..., None] * (form.flux(form.xt, u) - self.fk)
        else:
            eta, q = self._custom(form.xt, u)
        E = self.initial + self.time @ eta + torch.einsum("qid,qkd->ik", self.space, q)
        if self.entropy_source is not None:
            s = self.entropy_source(form.xt, u, self.k)
            E = E + self.weighted @ _checked(s, eta.shape, u, "entropy source")
        for face, trace, callback in zip(form._faces, self.traces, self.face_fluxes):
            z, p, lift, _, _ = face
            outward = callback(z, p @ C + lift, self.k)
            E = E - trace @ _checked(outward, (len(z), len(self.k)), z, "outward entropy flux")
        return E

    def violations(self, w):
        return torch.relu(-self.raw(w)) / self.mass

    def residual(self, w):
        v = self.violations(w)
        return v.reshape(-1, 1) / sqrt(v.numel())

    @torch.no_grad()
    def report(self, w):
        v = self.violations(w)
        if not torch.isfinite(v).all():
            raise ValueError("nonfinite entropy violations")
        i, j = divmod(int(v.argmax()), len(self.k))
        return EntropyReport(float(v[i, j]), float(v.square().mean().sqrt()), i, float(self.k[j]))


class JointResidual:
    """Whitened equations plus separately normalized, one-sided residual blocks."""

    def __init__(
        self, form, entropy=None, *, weight=0.0, constraints=None, penalties=None, ridge=0.0
    ):
        if not isfinite(ridge) or ridge < 0:
            raise ValueError("invalid coefficient regularization")
        self.ridge = ridge
        if any(x is not None and x.form is not form for x in (entropy, constraints)):
            raise ValueError("all constraints must share the solver view")
        if entropy is None and weight != 0:
            raise ValueError("entropy weight requires an entropy object")
        self.form, self.entropy, self.weight = form, entropy, weight
        self.constraints = constraints
        self.weights = dict(penalties or {})
        if not set(self.weights) <= {"tv", "bounds", "domain"}:
            raise ValueError("unknown state penalty")
        if entropy is not None:
            self.weights["entropy"] = weight
        if any(not isfinite(a) or a < 0 for a in self.weights.values()):
            raise ValueError("weights must be finite and nonnegative")
        if constraints is None:
            expected = set()
        else:
            expected = set()
            if constraints.tv_limit is not None:
                expected.add("tv")
            if constraints.lower is not None or constraints.upper is not None:
                expected.add("bounds")
            if constraints.margin is not None:
                expected.add("domain")
        if set(self.weights) - {"entropy"} != expected:
            raise ValueError("provide one penalty per active state constraint")

    def blocks(self, w):
        blocks = {} if self.constraints is None else self.constraints.violations(w)
        if self.entropy is not None:
            blocks["entropy"] = self.entropy.violations(w)
        return blocks

    @torch.no_grad()
    def maxima(self, w):
        result = {}
        for name, value in self.blocks(w).items():
            if not torch.isfinite(value).all():
                raise ValueError("nonfinite constraint: " + name)
            result[name] = float(value.max())
        return result

    def residual(self, w):
        rows = [self.form.residual(w)]
        if self.ridge:
            rows.append(sqrt(self.ridge) * w.reshape(-1, 1))
        if any(self.weights.values()):
            for name, value in self.blocks(w).items():
                if self.weights[name]:
                    rows.append(sqrt(self.weights[name] / value.numel()) * value.reshape(-1, 1))
        return torch.cat(rows)

    def jacobian(self, w, *, chunk_size=None):
        return torch.func.jacrev(self.residual, chunk_size=chunk_size)(w).reshape(
            -1, self.form.size
        )

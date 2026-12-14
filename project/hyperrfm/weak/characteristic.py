"""Frozen characteristic packets for first-order systems, coordinates (x...,t)."""

import math

import torch

from hyperrfm.weak.weak_form import compact_tests


def graph_gram(form, matrices, *, mass=1.0):
    """Gram for Dv = v_t + sum A_j^T v_xj; matrices at quadrature nodes."""
    if form.test_vectors is None:
        raise ValueError("graph_gram requires vector tests")
    if mass < 0 or not math.isfinite(mass):
        raise ValueError("mass must be finite and nonnegative")
    A = torch.as_tensor(matrices, dtype=form.xt.dtype, device=form.xt.device).detach()
    if A.ndim == 3:
        A = A.expand(len(form.xt), -1, -1, -1)
    if A.shape != (len(form.xt), form.d, form.m, form.m) or not torch.isfinite(A).all():
        raise ValueError("expected finite (d,m,m) or (Q,d,m,m) matrices")
    L = form.test_vectors
    Dv = form.D[:, :, -1, None] * L
    Dv = Dv + torch.einsum("qjab,ia,qij->qib", A, L, form.D[:, :, :-1])
    G = torch.einsum("qia,qja,q->ij", Dv, Dv, form.weights)
    if mass:
        G = G + mass * form.vector_gram(form.V.T @ (form.weights[:, None] * form.V))
    return (G + G.T) / 2


def flux_jacobians(flux, centers, states):
    """Pointwise flux (Q,m,d) -> frozen matrices (K,d,m,m), output index first."""
    if centers.ndim != 2 or states.ndim != 2 or len(states) != len(centers):
        raise ValueError("expected centers (K,d+1) and states (K,m)")
    d = centers.shape[1] - 1

    def point(z, u):
        f = flux(z[None], u[None])
        if f.shape != (1, len(u), d):
            raise ValueError("flux must return (Q,m,d)")
        return f[0].T

    return torch.vmap(torch.func.jacrev(point, argnums=1))(centers, states).detach()


def left_modes(symbol, *, max_condition=None):
    """Real left modes as columns; do not silently discard complex speeds."""
    if (
        symbol.ndim < 2
        or symbol.shape[-1] != symbol.shape[-2]
        or not symbol.numel()
        or symbol.dtype not in (torch.float32, torch.float64)
        or not torch.isfinite(symbol).all()
    ):
        raise ValueError("expected finite real square symbols")
    A = symbol.detach().mT
    eps = torch.finfo(A.dtype).eps
    limit = eps ** (-0.5) if max_condition is None else max_condition
    if not math.isfinite(limit) or limit < 1:
        raise ValueError("max_condition must be finite and >= 1")
    if torch.equal(A, A.mT):
        return torch.linalg.eigh(A)
    eig, L = torch.linalg.eig(A)
    if (eig.imag != 0).any() or (L.imag != 0).any():
        raise ValueError("complex spectrum or modes; verify hyperbolicity and precision")
    speeds, order = eig.real.sort(dim=-1)
    L = L.real.gather(-1, order.unsqueeze(-2).expand_as(L))
    cond = torch.linalg.cond(L)
    if not torch.isfinite(cond).all() or (cond > limit).any():
        raise ValueError("defective or ill-conditioned left eigenbasis")
    return speeds, L


class CharacteristicSpace:
    """Combine all component hats with vector-valued characteristic tests.

    Each center has a compact envelope. For each normal, include all wave families.
    __call__ returns scalar factors. WeakForm contracts each row with test_vectors.
    """

    def __init__(self, base, centers, radii, normals, widths, matrices, *, max_condition=None):
        c = centers.detach().clone()
        if (
            c.ndim != 2
            or not c.numel()
            or c.shape[1] != len(base.bounds)
            or c.dtype not in (torch.float32, torch.float64)
        ):
            raise ValueError("centers must be float32 or float64 (K,d+1)")
        k, d = len(c), c.shape[1] - 1

        def tensor(x):
            return torch.as_tensor(x, dtype=c.dtype, device=c.device).detach().clone()

        r = tensor(radii).expand_as(c)
        box = tensor(base.bounds)
        if ((c - r < box[:, 0]) | (c + r > box[:, 1])).any():
            raise ValueError("packet envelope must stay inside space-time bounds")
        self._envelope = compact_tests(c, r)
        nu = tensor(normals)
        if nu.ndim != 2 or not nu.numel() or nu.shape[1] != d:
            raise ValueError("normals must be (directions,d)")
        length = torch.linalg.vector_norm(nu, dim=1, keepdim=True)
        if not torch.isfinite(length).all() or (length == 0).any():
            raise ValueError("finite nonzero normals required")
        nu = nu / length
        if len(nu) > 1:
            cosine = (nu @ nu.T).abs().triu(1)
            if (cosine >= 1 - 8 * torch.finfo(c.dtype).eps).any():
                raise ValueError("parallel or opposite normals duplicate the even packets")
        A = tensor(matrices)
        if A.ndim == 3:
            A = A.expand(k, -1, -1, -1)
        if A.ndim != 4 or A.shape[:2] != (k, d):
            raise ValueError("expected (d,m,m) or (K,d,m,m) normalized principal matrices")
        self.m = A.shape[-1]
        symbol = torch.einsum("rd,kdij->krij", nu, A)
        speeds, L = left_modes(symbol, max_condition=max_condition)
        h = tensor(widths).expand_as(speeds)
        if not torch.isfinite(h).all() or (h <= 0).any():
            raise ValueError("phase widths must be finite and positive")
        self.base, self.centers, self.normals = base, c, nu
        self.speeds, self.widths = speeds, h
        self.base_count = self.m * len(base)
        self.test_vectors = torch.cat(
            (
                torch.eye(self.m, dtype=c.dtype, device=c.device).repeat_interleave(len(base), 0),
                L.mT.reshape(-1, self.m),
            )
        )
        # Leave coarse hats as mandatory tests; packets are candidates from level one.
        self.levels = base.levels * self.m + (1,) * speeds.numel()

    def __len__(self):
        return len(self.levels)

    def __call__(self, z):
        dz = z - self.centers.to(z)
        distance = dz[:, :-1] @ self.normals.to(z).T
        phase = (distance[..., None] - dz[:, -1, None, None] * self.speeds.to(z)) / self.widths.to(
            z
        )
        gap = 1 - phase.square()
        safe = torch.where(gap > 0, gap, torch.ones_like(gap))
        profile = torch.where(gap > 0, torch.exp(1 - safe.reciprocal()), torch.zeros_like(gap))
        packet = self._envelope(z)[:, None, None] * profile
        return torch.cat((self.base(z).repeat(self.m), packet.flatten()))

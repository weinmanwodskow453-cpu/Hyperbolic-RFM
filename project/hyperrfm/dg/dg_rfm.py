"""Cartesian modal DG with local random tanh modes. No predicted solution."""

import numpy as np
import torch

from hyperrfm.dg.jump_lift import minmod


def gauss(q):
    x, w = np.polynomial.legendre.leggauss(q)
    return torch.from_numpy(x), torch.from_numpy(w / 2)


class ModalDG:
    """Unit box. flux_speed(U,j) uses last component axis; constant exterior traces."""

    def __init__(
        self,
        d,
        n,
        flux_speed,
        *,
        periodic=True,
        physical=None,
        seed=100,
        width=1.0,
        order=5,
        entropy_potential=None,
        entropy_filter=False,
    ):
        if d not in (1, 2) or n < 2 or not 0 <= width <= 2 or order < 3:
            raise ValueError("invalid dimension, resolution, width or quadrature")
        self.d, self.n, self.flux = d, n, flux_speed
        self.periodic, self.physical = periodic, physical
        self.psi = entropy_potential
        if entropy_filter and entropy_potential is None:
            raise ValueError("entropy filter requires a scalar quadratic entropy potential")
        self.filter = entropy_filter
        self.x, self.w = gauss(order)
        rng = torch.Generator().manual_seed(seed)
        self.width = width
        self.a = [
            width * (0.3 + 0.7 * torch.rand((*[n] * d, 1), generator=rng, dtype=torch.float64))
            for _ in range(d)
        ]
        self.basis = [self.mode(j, self.x) for j in range(d)]
        self.mass = [(b * b * self.w).sum(-1, keepdim=True) for b in self.basis]
        self.db = [
            ((1 - (b * a.tanh()) ** 2) * a / a.tanh() if width else torch.ones_like(b))
            for b, a in zip(self.basis, self.a)
        ]
        self.entropy_excess = 0.0
        self.entropy_peak = 0.0
        self.steps = 0

    def mode(self, j, x):
        a = self.a[j]
        return (a * x).tanh() / a.tanh() if self.width else x.expand(*a.shape[:-1], x.numel())

    def neighbor(self, u, j, shift):
        v = u.roll(shift, j)
        if not self.periodic:
            i = 0 if shift == 1 else -1
            v.select(j, i).copy_(u.select(j, i))
        return v

    def limit(self, U):
        m, *s = U
        slopes = [
            minmod(v, minmod(m - self.neighbor(m, j, 1), self.neighbor(m, j, -1) - m))
            for j, v in enumerate(s)
        ]
        if self.physical is not None:
            ok = torch.ones_like(m[..., :1], dtype=torch.bool)
            for k in range(2**self.d):
                corner = m + sum(v if k & (1 << j) else -v for j, v in enumerate(slopes))
                ok &= self.physical(corner)
            slopes = [torch.where(ok, v, 0.0) for v in slopes]
        elif self.d == 2:
            # Bound all corners by the cross of cell averages.
            adj = [self.neighbor(m, j, k) for j in range(2) for k in (-1, 1)]
            lo, hi = torch.stack([m, *adj]).amin(0), torch.stack([m, *adj]).amax(0)
            factor = (
                torch.minimum(hi - m, m - lo) / sum(v.abs() for v in slopes).clamp_min(1e-30)
            ).clamp_max(1.0)
            slopes = [factor * v for v in slopes]
        return [m, *slopes]

    def energy(self, U):
        return 0.5 * (U[0].square() + sum(m * s.square() for m, s in zip(self.mass, U[1:])))

    def contract(self, U, budget):
        # Feasibility requires budget >= mean^2/2. Always audit the actual result.
        variance = sum(m * s.square() for m, s in zip(self.mass, U[1:]))
        cap = (2 * budget - U[0].square()).clamp_min(0.0)
        theta = torch.where(variance > cap, (cap / variance.clamp_min(1e-300)).sqrt(), 1.0)
        return [U[0]] + [theta * s for s in U[1:]]

    def rhs(self, U):
        m, *s = U
        out = [torch.zeros_like(m) for _ in U]
        divq = torch.zeros_like(m) if self.psi else None
        speed = 0.0
        for j in range(self.d):
            # For d=2 a face is integrated over the other coordinate.
            k = 1 - j
            mid = m.unsqueeze(-2)
            if self.d == 2:
                mid = mid + self.basis[k].unsqueeze(-1) * s[k].unsqueeze(-2)
            a = mid + s[j].unsqueeze(-2)
            inside = mid - s[j].unsqueeze(-2)
            b = self.neighbor(inside, j, -1)
            fa, sa = self.flux(a, j)
            fb, sb = self.flux(b, j)
            alpha = torch.maximum(sa, sb)
            speed += float(alpha.max())
            H = 0.5 * (fa + fb - alpha * (b - a))
            prev = self.neighbor(H, j, 1)
            if self.psi:
                Q = 0.5 * ((a + b) * H - self.psi(a, j) - self.psi(b, j))
                prevQ = self.neighbor(Q, j, 1)
            if not self.periodic:
                for ix, V, F in [(0, inside, prev), (-1, a, H)]:
                    edge = V.select(j, ix)
                    f, _ = self.flux(edge, j)
                    F.select(j, ix).copy_(f)
                    if self.psi:
                        (prevQ if ix == 0 else Q).select(j, ix).copy_(edge * f - self.psi(edge, j))

            def avg(v):
                return (v * self.w[:, None]).sum(-2) if self.d == 2 else v.squeeze(-2)

            out[0] -= avg(H - prev)
            if self.psi:
                divq += avg(Q - prevQ)
            if self.d == 2:
                out[k + 1] -= avg((H - prev) * self.basis[k].unsqueeze(-1))
            # Integrate the constant flux exactly since phi(1)-phi(-1)=2.
            f0 = self.flux(m, j)[0]
            vol = f0.clone()
            for i, w in enumerate(self.w):
                state = mid + (self.basis[j][..., i : i + 1] * s[j]).unsqueeze(-2)
                vol += w * self.db[j][..., i : i + 1] * (avg(self.flux(state, j)[0]) - f0)
            out[j + 1] += 2 * vol - avg(H + prev)
        return [self.n * out[0]] + [self.n * v / M for v, M in zip(out[1:], self.mass)], speed, divq

    @torch.no_grad()
    def solve(self, initial, T, cfl=0.18, observer=None):
        if T <= 0 or not 0 < cfl <= 0.25:
            raise ValueError("invalid time or CFL")
        x = (torch.arange(self.n, dtype=torch.float64) + 0.5) / self.n
        z = torch.cartesian_prod(*([x] * self.d)).reshape(-1, self.d)
        m = initial(z).reshape(*([self.n] * self.d), -1)

        def valid(v):
            return torch.isfinite(v).all() and (self.physical is None or self.physical(v).all())

        if not valid(m):
            raise ValueError("invalid initial average")
        U = [m] + [torch.zeros_like(m) for _ in range(self.d)]
        self.initial = m
        self.steps = self.entropy_excess = self.entropy_peak = 0
        self.infeasible = 0
        t = 0.0
        while t < T:
            r, s, q = self.rhs(U)
            dt = min(T - t, cfl / (self.n * max(s, 1e-12)))
            for _ in range(20):
                A = [u + dt * v for u, v in zip(U, r)]
                if valid(A[0]):
                    A = self.limit(A)
                    r2, s2, q2 = self.rhs(A)
                    B = [0.5 * (u + a + dt * v) for u, a, v in zip(U, A, r2)]
                    if valid(B[0]) and self.n * dt * s2 <= cfl * (1 + 1e-10):
                        break
                dt *= 0.5
            else:
                raise RuntimeError("stage rejected")
            B = self.limit(B)
            if self.psi:
                budget = self.energy(U) - 0.5 * dt * self.n * (q + q2)
                if self.filter:
                    self.infeasible += int((budget < 0.5 * B[0].square() - 1e-13).sum())
                    B = self.contract(B, budget)
                defect = self.energy(B) - budget
                self.entropy_excess += float(defect.relu().mean())
                self.entropy_peak = max(self.entropy_peak, float(defect.max()))
            if observer is not None:
                observer(self, U, A, B, dt)
            U = B
            t += dt
            self.steps += 1
        self.U = U
        return self

    def evaluate(self, x):
        y = (x * self.n).clamp(0, self.n)
        ix = y.long().clamp_max(self.n - 1)
        xi = 2 * (y - ix) - 1
        idx = tuple(ix.unbind(1))
        u = self.U[0][idx]
        for j, v in enumerate(self.U[1:]):
            a = self.a[j][idx]
            r = xi[:, j : j + 1]
            u = u + v[idx] * ((a * r).tanh() / a.tanh() if self.width else r)
        return u

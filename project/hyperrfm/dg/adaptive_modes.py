"""One-dimensional scalar modal DG, shared face fallback and convex entropy budgets."""

import numpy as np
from numpy.polynomial.legendre import leggauss


class LocalModes:
    def __init__(self, n, p, seed, width, order, bias=0.0):
        if p not in (1, 2, 3) or order < 2 * p + 1 or not 0 <= width <= 2:
            raise ValueError("bad degree, quadrature or width")
        self.n, self.p = n, p
        self.x, self.w = leggauss(order)
        self.w *= 0.5
        self.a = np.random.default_rng(seed).uniform(0.3, 1, (n, 1)) * width
        self.random = width > 0
        self.bias = np.full((n, 1), bias, dtype=float)
        raw, der = self.raw(self.x[None, :])
        _, R = np.linalg.qr(raw * np.sqrt(self.w)[None, :, None])
        self.condition = float(np.linalg.cond(R).max())
        if self.condition > 1e6:
            raise ValueError("rank deficient local basis")
        self.C = np.linalg.inv(R) * np.sign(np.diagonal(R, axis1=1, axis2=2))[:, None, :]
        self.V = raw @ self.C
        self.D = der @ self.C
        self.edge = self.values(np.array([[-1.0, 1.0]]))
        self.gram_error = float(
            np.abs(
                self.V.transpose(0, 2, 1) @ (self.V * self.w[None, :, None]) - np.eye(p + 1)
            ).max()
        )

    def raw(self, x, idx=None):
        a = self.a if idx is None else self.a[idx]
        if self.random:
            t = np.tanh(a * x)
            b, db = t / np.tanh(a), a * (1 - t * t) / np.tanh(a)
        else:
            b, db = np.broadcast_arrays(x, np.ones_like(a))
        raw = np.stack([b**i for i in range(self.p + 1)], -1)
        der = np.stack(
            [np.zeros_like(b)] + [i * b ** (i - 1) * db for i in range(1, self.p + 1)], -1
        )
        if self.p == 2 and self.random:
            bias = self.bias if idx is None else self.bias[idx]
            scale = a * (1 + abs(bias))
            t = np.tanh(scale * (x - bias))
            raw[:, :, 2] = (t / np.tanh(scale)) ** 2
            der[:, :, 2] = 2 * scale * t * (1 - t * t) / np.tanh(scale) ** 2
        return raw, der

    def values(self, x):
        return self.raw(x)[0] @ self.C


def apply(M, U):
    return (M @ U[:, :, None])[:, :, 0]


def minmod(a, b):
    return 0.5 * (np.sign(a) + np.sign(b)) * np.minimum(abs(a), abs(b))


class ScalarDG:
    def __init__(
        self,
        n,
        *,
        p=2,
        seed=100,
        width=1.0,
        order=8,
        adaptive=False,
        periodic=True,
        linear=False,
        entropy="family",
        count=17,
        blend=True,
        relax=0.0,
        bank=False,
    ):
        if n < 4 or count < 2 or entropy not in ("family", "square", "off"):
            raise ValueError("bad grid or entropy family")
        self.b = LocalModes(n, p, seed, width, order)
        self.n, self.periodic, self.linear = n, periodic, linear
        self.adaptive, self.entropy = adaptive, entropy
        self.blend = blend
        if relax < 0 or not np.isfinite(relax):
            raise ValueError("invalid budget relaxation")
        self.relax = relax
        self.train = np.linspace(-1.0, 1.0, count) if entropy == "family" else np.empty(0)
        self.hold = (np.arange(16) + 0.5) / 8 - 1
        self.audit_x, self.audit_w = leggauss(24)
        self.audit_w *= 0.5
        self.audit_V = self.b.values(self.audit_x[None, :])
        self.nodes = np.concatenate((self.b.edge, self.b.V), axis=1)
        self.bank = {}
        if bank:
            if not adaptive or p != 2 or not width:
                raise ValueError("directional bank requires adaptive two-mode RF")
            for bias in (-0.35, 0.0, 0.35):
                b = LocalModes(n, p, seed, width, order, bias)
                self.bank[bias] = b, b.values(self.audit_x[None, :])
                self.b.condition = max(self.b.condition, b.condition)
                self.b.gram_error = max(self.b.gram_error, b.gram_error)

    def orient(self, U):
        m = U[:, 0]
        dl, dr = abs(m - self.shift(m, 1)), abs(self.shift(m, -1) - m)
        chosen = np.where(np.maximum(dl, dr) > 0.02 * self.span, 0.35 * np.sign(dr - dl), 0.0)
        change = (U[:, 2] == 0) & (chosen != self.b.bias[:, 0])
        for bias, (base, audit) in self.bank.items():
            ix = change & (chosen == bias)
            if ix.any():
                self.switches += int(ix.sum())
                for name in ("bias", "C", "V", "D", "edge"):
                    getattr(self.b, name)[ix] = getattr(base, name)[ix]
                self.audit_V[ix] = audit[ix]
                self.nodes[ix] = np.concatenate((base.edge[ix], base.V[ix]), axis=1)

    def shift(self, x, i):
        y = np.roll(x, i, axis=0)
        if not self.periodic:
            j = 0 if i == 1 else -1
            y[j] = x[j]
        return y

    def f(self, u):
        return 0.5 * u if self.linear else 0.5 * u * u

    def H(self, l, r):
        return (
            0.5 * l
            if self.linear
            else 0.25 * (l * l + r * r) - 0.5 * np.maximum(abs(l), abs(r)) * (r - l)
        )

    def traces(self, U):
        L, R = apply(self.b.edge, U).T
        l, r = R, self.shift(L, -1)
        if not self.periodic:
            l, r = np.r_[L[0], R], np.r_[L, R[-1]]
        return l, r

    def diff(self, x):
        return x - np.roll(x, 1, axis=0) if self.periodic else x[1:] - x[:-1]

    def rhs(self, U):
        l, r = self.traces(U)
        h = self.H(l, r)
        left, right = (np.roll(h, 1), h) if self.periodic else (h[:-1], h[1:])
        m = U[:, 0:1]
        volume = 2 * ((self.f(apply(self.b.V, U)) - self.f(m)) * self.b.w)[:, None, :] @ self.b.D
        rhs = volume[:, 0, :] + self.b.edge[:, 0, :] * (left[:, None] - self.f(m))
        rhs -= self.b.edge[:, 1, :] * (right[:, None] - self.f(m))
        rhs[:, 0] = -self.diff(h)
        return rhs, (l, r, h)

    def limit(self, U):
        m = U[:, 0]
        dl, dr = m - self.shift(m, 1), self.shift(m, -1) - m
        edge = self.b.edge[:, 1, 1]
        U[:, 1] = minmod(U[:, 1] * edge, minmod(dl, dr)) / edge
        if self.b.p > 1:
            if self.adaptive:
                # Keep curvature in resolved regions. Remove it near sharp changes.
                jump = np.maximum(abs(dl), abs(dr))
                rough = abs(dr - dl) / np.maximum(abs(dl) + abs(dr), 1e-14)
                high = (jump > 1e-9) & (jump < 0.18 * self.span) & (rough < 0.55)
                U[~high, 2:] = 0.0
                self.active += int(high.sum())
            else:
                self.active += self.n
            self.total += self.n
            delta = apply(self.nodes[:, :, 1:], U[:, 1:])
            pos = np.maximum.reduce([np.zeros_like(m), -dl, dr])
            neg = np.maximum.reduce([np.zeros_like(m), dl, -dr])
            theta = np.minimum(
                1.0,
                np.minimum(
                    pos / np.maximum(delta.max(1), 1e-30), neg / np.maximum(-delta.min(1), 1e-30)
                ),
            )
            U[:, 1:] *= theta[:, None]
        return U

    def Q(self, face, k):
        l, r, h = (a[:, None] for a in face)
        psi = lambda x: x * x / 4 if self.linear else x**3 / 6
        q = 0.5 * ((l + r) * h - psi(l) - psi(r))
        return np.hstack(
            (
                q,
                self.H(np.maximum(l, k), np.maximum(r, k))
                - self.H(np.minimum(l, k), np.minimum(r, k)),
            )
        )

    def E(self, U, k, check=False):
        V, w = (self.audit_V, self.audit_w) if check else (self.b.V, self.b.w)
        u = apply(V, U)
        return np.column_stack((0.5 * (u * u) @ w, abs(u[:, None, :] - k[None, :, None]) @ w))

    def protect(self, U, B, faces, c):
        k = self.train
        high = 0.5 * (faces[0][2] + faces[1][2])
        q = 0.5 * (self.Q(faces[0], k) + self.Q(faces[1], k))
        l, r = self.traces(np.column_stack((U[:, 0], np.zeros((self.n, self.b.p)))))
        low = l, r, self.H(l, r)
        q0 = self.Q(low, k)
        old = self.E(U, k)
        allowance = self.relax * c * self.span / self.n**2
        old[:, 1:] += allowance
        mix = np.zeros(len(l))
        for iteration in range(self.n + 8):
            m = U[:, 0] - c * self.diff(high + mix * (low[2] - high))
            budget = old - c * self.diff(q + mix[:, None] * (q0 - q))
            bad = (0.5 * m * m > budget[:, 0] + 2e-13) | (
                abs(m[:, None] - k) > budget[:, 1:] + 2e-13
            ).any(1)
            if not bad.any() or self.entropy == "off":
                break
            if self.blend and iteration < 5:
                if iteration == 0:
                    lm = U[:, 0] - c * self.diff(low[2])
                    lb = old - c * self.diff(q0)

                # Convex interpolation of the two updated cell states.
                def slack(x, b):
                    return np.column_stack(
                        (
                            b[:, 0] - 0.5 * x * x,
                            b[:, 1:] - (x[:, None] - k),
                            b[:, 1:] + (x[:, None] - k),
                        )
                    )

                gap = np.maximum(-slack(m, budget), 0.0)
                ratio = (gap / np.maximum(gap + slack(lm, lb), 1e-30)).max(1)
                share = np.where(bad, np.minimum(1.0, ratio + 1e-10), 0.0)
            else:
                share = bad.astype(float)
            faceshare = (
                np.maximum(share, np.roll(share, -1))
                if self.periodic
                else np.maximum(np.r_[0.0, share], np.r_[share, 0.0])
            )
            new = mix + (1 - mix) * faceshare
            if not (new > mix).any():
                raise RuntimeError("infeasible low-order entropy budget")
            mix = new
        else:
            raise RuntimeError("face limiter did not terminate")
        self.fallback += float(mix.sum())
        if not self.periodic:
            boundary = high + mix * (low[2] - high)
            self.net_inflow += c * (boundary[0] - boundary[-1]) / self.n
        self.faces += len(mix)
        B[:, 0] = m
        if mix.any():
            B = self.limit(B)
        if self.entropy != "off":
            cap = np.maximum(2 * budget[:, 0] - m * m, 0.0)
            var = (B[:, 1:] ** 2).sum(1)
            theta = np.sqrt(np.minimum(1.0, cap / np.maximum(var, 1e-300)))
            if len(k):
                # For each threshold, the largest contributions to the absolute
                # moment are selected by prefixes of the sorted fluctuation.
                delta = apply(self.b.V[:, :, 1:], B[:, 1:])
                idx = np.argsort(-delta, axis=1)
                w = self.b.w[idx]
                S = np.cumsum(w * np.take_along_axis(delta, idx, axis=1), axis=1)[:, :-1]
                W = np.cumsum(w, axis=1)[:, :-1]
                rhs = budget[:, 1:, None] - (m[:, None, None] - k[None, :, None]) * (
                    2 * W[:, None, :] - 1
                )
                bound = rhs / np.maximum(2 * S[:, None, :], 1e-30)
                theta = np.minimum(theta, np.maximum(0.0, bound.min((1, 2))))
            B[:, 1:] *= theta[:, None]
        budget[:, 1:] -= allowance
        self.excess += np.maximum(self.E(B, k) - budget, 0.0).mean(0)
        hold = 0.5 * (self.Q(faces[0], self.hold) + self.Q(faces[1], self.hold))
        audit = hold + mix[:, None] * (self.Q(low, self.hold) - hold)
        defect = self.E(B, self.hold, True) - self.E(U, self.hold, True) + c * self.diff(audit)
        self.independent += np.maximum(defect, 0.0).mean(0)
        return B

    def solve(self, initial, T=0.2, cfl=0.1):
        if not (0 < cfl <= 0.18 and T > 0):
            raise ValueError("invalid time step")
        U = np.zeros((self.n, self.b.p + 1))
        U[:, 0] = initial((np.arange(self.n) + 0.5) / self.n)
        self.span = max(np.ptp(U[:, 0]), 1e-12)
        self.start = U[:, 0].copy()
        self.net_inflow = 0.0
        self.active = self.total = self.fallback = self.faces = self.steps = self.switches = 0
        self.excess = np.zeros(len(self.train) + 1)
        self.independent = np.zeros(len(self.hold) + 1)
        t = 0.0
        while t < T:
            if self.bank:
                self.orient(U)
            speed = 0.5 if self.linear else max(abs(U[:, 0]).max(), 1e-10)
            c = min(cfl / speed, (T - t) * self.n)
            rhs, first = self.rhs(U)
            A = self.limit(U + c * rhs)
            rhs2, second = self.rhs(A)
            B = self.limit(0.5 * (U + A + c * rhs2))
            U = self.protect(U, B, (first, second), c)
            if not np.isfinite(U).all() or t + c / self.n <= t:
                raise RuntimeError("unstable step")
            t += c / self.n
            self.steps += 1
        self.U = U
        return self

    def evaluate(self, x):
        y = x * self.n
        idx = np.minimum(y.astype(int), self.n - 1)
        raw = self.b.raw((2 * (y - idx) - 1)[:, None], idx)[0]
        return apply(raw @ self.b.C[idx], self.U[idx])[:, 0]

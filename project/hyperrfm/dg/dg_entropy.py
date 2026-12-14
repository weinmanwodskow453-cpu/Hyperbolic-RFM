"""Independent cell audit for one-dimensional Burgers, exact modal integrals."""

import torch


def abs_mean(dg, U, k):
    # Integral of |b+s phi|/2 on [-1,1]. Only the crossing case needs a root.
    b, s = (U[0] - k).abs(), U[1].abs()
    r = (b / s.clamp_min(1e-300)).clamp_max(1.0)
    if dg.width:
        a = dg.a[0]
        y = torch.atanh(r * a.tanh()) / a
        tail = (a.cosh().log() - (a * y).cosh().log()) / (a * a.tanh())
    else:
        y, tail = r, 0.5 * (1 - r.square())
    return torch.where(b >= s, b, b * y + s * tail)


def flux_difference(dg, U, k):
    a, b = U[0] + U[1], U[0] - U[1]

    def q(l, r):
        def h(x, y):
            return 0.25 * (x * x + y * y) - 0.5 * torch.maximum(x.abs(), y.abs()) * (y - x)

        return h(torch.maximum(l, k), torch.maximum(r, k)) - h(
            torch.minimum(l, k), torch.minimum(r, k)
        )

    right = q(a, b.roll(-1, 0))
    left = right.roll(1, 0)
    if not dg.periodic:
        left[0] = q(b[0], b[0])
        right[-1] = q(a[-1], a[-1])
    return right - left


class BurgersAudit:
    def __init__(self):
        self.k = torch.linspace(-1.0, 1.0, 17, dtype=torch.float64)
        self.excess = torch.zeros_like(self.k)

    def __call__(self, dg, U, A, B, dt):
        D = abs_mean(dg, B, self.k) - abs_mean(dg, U, self.k)
        D += 0.5 * dt * dg.n * (flux_difference(dg, U, self.k) + flux_difference(dg, A, self.k))
        self.excess += D.relu().mean(0)

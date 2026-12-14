"""Finite-volume lifting for discontinuous data, CPU float64, unit boxes."""

import torch

import pyrfm as rf


class InitialGate(rf.STRFMBase):
    """Value-only pyRFM features for the derivative-free weak assembler."""

    def features(self, *, xt):
        raw = super().features(xt=xt)
        t0, t1 = self.time_interval
        gate = (xt[:, -1:] - t0) / (t1 - t0)
        return type(raw)([gate * x for x in raw.flat_data], shape=raw.shape)


def minmod(a, b):
    return 0.5 * (a.sign() + b.sign()) * torch.minimum(a.abs(), b.abs())


class JumpLift:
    """MUSCL/Rusanov predictor. flux_speed(u,j) returns normal flux and speed bound."""

    @torch.no_grad()
    def __init__(self, d, n, T, initial, flux_speed, *, periodic=True, admissible=None, cfl=0.4):
        if d not in (1, 2) or n < 2 or T <= 0 or not 0 < cfl <= 0.5:
            raise ValueError("invalid grid or CFL")
        self.d, self.n, self.T = d, n, T
        self.periodic = periodic
        self.flux_speed = flux_speed
        self.admissible = admissible
        x = (torch.arange(n, dtype=torch.float64) + 0.5) / n
        points = torch.cartesian_prod(*([x] * d)).reshape(-1, d)
        u = initial(points).reshape(*([n] * d), -1)
        if not self.valid(u):
            raise ValueError("inadmissible initial state")
        self.frames = [u]
        times = [0.0]
        while times[-1] < T:
            rhs, speed = self.rhs(u)
            dt = min(T - times[-1], cfl / (n * max(speed, 1e-12)))
            for _ in range(20):
                a = u + dt * rhs
                if self.valid(a):
                    rhs2, speed2 = self.rhs(a)
                    b = 0.5 * (u + a + dt * rhs2)
                    if self.valid(b) and n * dt * speed2 <= cfl * (1 + 1e-10):
                        break
                dt *= 0.5
            else:
                raise RuntimeError("CFL or admissibility failed")
            if times[-1] + dt <= times[-1]:
                raise RuntimeError("time step underflow")
            u = b
            self.frames.append(b)
            times.append(times[-1] + dt)
        self.times = x.new_tensor(times)
        self.frames = torch.stack(self.frames)

    def valid(self, u):
        return bool(
            torch.isfinite(u).all() and (self.admissible is None or self.admissible(u).all())
        )

    def rhs(self, u):
        rhs = torch.zeros_like(u)
        speed = 0.0
        for j in range(self.d):
            back, front = u.roll(1, j), u.roll(-1, j)
            if not self.periodic:
                back.select(j, 0).copy_(u.select(j, 0))
                front.select(j, -1).copy_(u.select(j, -1))
            slope = minmod(u - back, front - u)
            l, r = u - 0.5 * slope, u + 0.5 * slope
            if self.admissible is not None:
                ok = self.admissible(l) & self.admissible(r)
                l, r = torch.where(ok, l, u), torch.where(ok, r, u)
            left, right = r, l.roll(-1, j)
            if not self.periodic:
                right.select(j, -1).copy_(left.select(j, -1))
            fl, al = self.flux_speed(left, j)
            fr, ar = self.flux_speed(right, j)
            alpha = torch.maximum(al, ar)
            face = 0.5 * (fl + fr - alpha * (right - left))
            prev = face.roll(1, j)
            if not self.periodic:
                f0, a0 = self.flux_speed(l.select(j, 0), j)
                prev.select(j, 0).copy_(f0)
                speed += max(float(a0.max()), float(alpha.max()))
            else:
                speed += float(alpha.max())
            rhs -= self.n * (face - prev)
        return rhs, speed

    def __call__(self, z):
        if (
            z.shape[1] != self.d + 1
            or (z < 0).any()
            or (z[:, :-1] > 1).any()
            or (z[:, -1] > self.T + 1e-12).any()
        ):
            raise ValueError("outside predictor grid")
        x = (z[:, :-1] * self.n).long()
        x = x % self.n if self.periodic else x.clamp_max(self.n - 1)
        t = z[:, -1].contiguous()
        k = torch.searchsorted(self.times, t).clamp(1, len(self.times) - 1)
        b = ((t - self.times[k - 1]) / (self.times[k] - self.times[k - 1]))[:, None]
        idx = tuple(x.unbind(1))
        return torch.lerp(self.frames[(k - 1, *idx)], self.frames[(k, *idx)], b)

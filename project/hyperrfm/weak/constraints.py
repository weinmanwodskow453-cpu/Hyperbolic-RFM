"""Sampled spatial variation and pointwise state constraints, time last."""

import torch


def spatial_tv(states, *, periodic=False, edges=None, weights=None):
    """Componentwise graph variation of (times, nodes, components) states."""
    if states.ndim != 3 or states.shape[1] < 2:
        raise ValueError("TV needs at least two spatial nodes per time")
    if edges is None:
        diff = states[:, 1:] - states[:, :-1]
        if periodic:
            diff = torch.cat((diff, states[:, :1] - states[:, -1:]), dim=1)
    else:
        if periodic:
            raise ValueError("explicit edges must include any periodic seam")
        diff = states[:, edges[:, 1]] - states[:, edges[:, 0]]
    jump = diff.abs()
    if weights is not None:
        jump = jump * weights.reshape(1, -1, 1)
    return jump.sum(dim=1)


class StateConstraints:
    """Fixed space-time samples. Bounds and margins use the full lifted state.

    points: (times, nodes, d+1); custom margin(points, states) >= 0
    returns (times, nodes, inequalities). TV bounds broadcast to (times,m).
    """

    def __init__(
        self,
        form,
        points,
        *,
        tv_limit=None,
        periodic=False,
        edges=None,
        edge_weights=None,
        lower=None,
        upper=None,
        margin=None,
    ):
        self.form = form

        def data(x):
            t = torch.as_tensor(x, dtype=form.xt.dtype, device=form.xt.device).detach().clone()
            if not torch.isfinite(t).all():
                raise ValueError("constraint data must be finite")
            return t

        z = self.points = data(points)
        if z.ndim != 3 or z.shape[2] != form.d + 1 or not z.numel():
            raise ValueError("expected (times, nodes, d+1) points")
        times, nodes, _ = z.shape
        self.periodic, self.margin = periodic, margin
        self.edges = self.edge_weights = self.tv_limit = None
        if tv_limit is not None:
            if nodes < 2 or not (z[:, :, -1] == z[:, :1, -1]).all():
                raise ValueError("TV requires spatial slices at fixed times")
            if edges is None:
                if form.d != 1 or not (z[:, 1:, 0] > z[:, :-1, 0]).all():
                    raise ValueError("use sorted 1-D points or explicit spatial edges")
                count = nodes - 1 + int(periodic)
            else:
                e = torch.as_tensor(edges, device=z.device)
                if (
                    periodic
                    or e.ndim != 2
                    or e.shape[1] != 2
                    or not len(e)
                    or e.dtype not in (torch.int32, torch.int64)
                    or e.min() < 0
                    or e.max() >= nodes
                    or (e[:, 0] == e[:, 1]).any()
                ):
                    raise ValueError("invalid explicit TV edges; include any periodic seam")
                self.edges = e.clone()
                count = len(e)
            if edge_weights is not None:
                a = data(edge_weights)
                if a.shape != (count,) or (a <= 0).any():
                    raise ValueError("one positive weight per edge required")
                self.edge_weights = a
            self.tv_limit = data(tv_limit).expand(times, form.m)
            if (self.tv_limit < 0).any():
                raise ValueError("TV limit cannot be negative")
        elif periodic or edges is not None or edge_weights is not None:
            raise ValueError("TV options require tv_limit")
        shape = (times, nodes, form.m)
        self.lower = None if lower is None else data(lower).expand(shape)
        self.upper = None if upper is None else data(upper).expand(shape)
        if self.lower is not None and self.upper is not None and (self.lower > self.upper).any():
            raise ValueError("inconsistent lower and upper bounds")
        if all(item is None for item in (margin, lower, upper, tv_limit)):
            raise ValueError("supply at least one constraint")
        flat = z.flatten(0, 1)
        self.P = form._features(flat)
        if form.trial_basis is not None:
            self.P = self.P @ form.trial_basis.transform
        self.offset = form._lifting(flat)

    def states(self, w):
        return (self.P @ self.form._coordinates(w) + self.offset).reshape(
            *self.points.shape[:2], self.form.m
        )

    def violations(self, w):
        u = self.states(w)
        parts = {}
        if self.tv_limit is not None:
            tv = spatial_tv(u, periodic=self.periodic, edges=self.edges, weights=self.edge_weights)
            parts["tv"] = torch.relu(tv - self.tv_limit)
        box = []
        if self.lower is not None:
            box.append(torch.relu(self.lower - u))
        if self.upper is not None:
            box.append(torch.relu(u - self.upper))
        if box:
            parts["bounds"] = torch.cat(box, dim=-1)
        if self.margin is not None:
            g = self.margin(self.points, u)
            if (
                g.ndim != 3
                or not g.numel()
                or g.shape[:2] != u.shape[:2]
                or g.dtype != u.dtype
                or g.device != u.device
            ):
                raise ValueError(
                    "margin must return (times,nodes,inequalities) matching state dtype/device"
                )
            # A positive infinity must not disappear under the one-sided penalty.
            parts["domain"] = torch.where(
                torch.isfinite(g), torch.relu(-g), torch.full_like(g, float("inf"))
            )
        return parts

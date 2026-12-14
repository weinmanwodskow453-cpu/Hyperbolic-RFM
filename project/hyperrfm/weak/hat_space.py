"""Nested continuous tensor hats for pyRFM, with time on the last axis."""

from itertools import product
from math import isfinite

import torch

from hyperrfm.weak.weak_form import compact_tests
from pyrfm import GaussQuad, QuadratureRule


class HatSpace:
    """Level zero contains all allowed nodes; higher levels add only new nodes.

    Spatial boundary modes are free, periodic, left_zero, right_zero or zero.
    Time always retains the initial trace and removes the terminal node.
    """

    def __init__(self, bounds, cells, *, level=0, boundary=None):
        self.bounds = tuple(tuple(map(float, ab)) for ab in bounds)
        cells = tuple(cells)
        dim = len(cells)
        if (
            dim < 2
            or len(self.bounds) != dim
            or any(not isfinite(a) or not isfinite(b) or a >= b for a, b in self.bounds)
        ):
            raise ValueError("provide increasing bounds for each spatial axis and time")
        if any(type(n) is not int or n < 1 for n in cells) or type(level) is not int or level < 0:
            raise ValueError("positive integer cell counts and nonnegative integer level required")
        modes = ("free",) * (dim - 1) if boundary is None else tuple(boundary)
        if len(modes) != dim - 1 or not set(modes) <= {
            "free",
            "periodic",
            "zero",
            "left_zero",
            "right_zero",
        }:
            raise ValueError("provide one valid boundary mode per spatial axis")
        self.boundary = modes
        modes += ("right_zero",)
        self.cells = tuple(n * 2**level for n in cells)
        centers, widths, levels = [], [], []
        for ell in range(level + 1):
            counts = [n * 2**ell for n in cells]
            axes = [
                range(int(mode in ("zero", "left_zero")), n + int(mode in ("free", "left_zero")))
                for n, mode in zip(counts, modes)
            ]
            step = [(b - a) / n for (a, b), n in zip(self.bounds, counts)]
            for idx in product(*axes):
                if ell and not any(i % 2 for i in idx):
                    continue
                centers.append([a + i * h for (a, _), i, h in zip(self.bounds, idx, step)])
                widths.append(step)
                levels.append(ell)
            if not levels:
                raise ValueError("coarse space is empty; increase cell counts")
        self.levels = tuple(levels)
        self._centers = torch.tensor(centers, dtype=torch.float64)
        self._periodic = tuple(i for i, mode in enumerate(modes) if mode == "periodic")
        # Identifying both endpoints of a single periodic cell gives the constant 1.
        for axis in self._periodic:
            if cells[axis] == 1:
                for step, ell in zip(widths, levels):
                    if ell == 0:
                        step[axis] = float("inf")
        self._widths = torch.tensor(widths, dtype=torch.float64)

    def __len__(self):
        return len(self.levels)

    def nodal(self):
        """Finest nonnegative nodal basis, including nodes shared with coarser grids."""
        return HatSpace(self.bounds, self.cells, boundary=self.boundary)

    def __call__(self, z):
        """Point or batch evaluation, differentiable away from mesh planes."""
        if not z.is_floating_point() or z.shape[-1] != len(self.bounds):
            raise ValueError("expected floating coordinates with time last")
        delta = z[..., None, :] - self._centers.to(z)
        if self._periodic:
            parts = list(delta.unbind(-1))
            for i in self._periodic:
                a, b = self.bounds[i]
                length = b - a
                parts[i] = (parts[i] + length / 2).remainder(length) - length / 2
            delta = torch.stack(parts, dim=-1)
        return (1 - delta.abs() / self._widths.to(z)).clamp_min(0).prod(dim=-1)

    def subset(self, indices):
        idx = torch.tensor(tuple(indices), dtype=torch.long)
        if not idx.numel() or idx.min() < 0 or idx.max() >= len(self):
            raise ValueError("invalid test indices")

        def selected(z):
            return self(z).index_select(-1, idx.to(z.device))

        return selected

    def quadrature(self, order=2):
        """Composite Gauss rule over the finest grid; never differentiate at knots."""
        nodes, weights = GaussQuad().rule(order)
        axes = []
        for (a, b), n in zip(self.bounds, self.cells):
            h = (b - a) / n
            axes.append(
                [(a + (i + x) * h, w * h) for i in range(n) for x, w in zip(nodes, weights)]
            )
        rule = QuadratureRule()
        for point in product(*axes):
            coords, factors = zip(*point)
            weight = 1.0
            for factor in factors:
                weight *= factor
            rule.eval_integrand(torch.tensor(coords, dtype=torch.float64), weight)
        return rule


__all__ = ["HatSpace", "compact_tests"]

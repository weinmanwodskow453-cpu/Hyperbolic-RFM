"""Weighted trial-space coordinates fitted once, before any test selection."""

from dataclasses import dataclass
from math import isfinite, sqrt

import torch
from torch import Tensor


def _weighted(P, weights):
    if P.ndim != 2 or not P.numel() or P.dtype not in (torch.float32, torch.float64):
        raise ValueError("expected nonempty float32 or float64 feature matrix")
    a = weights.reshape(-1).to(P)
    if a.numel() != len(P) or not torch.isfinite(a).all() or (a <= 0).any():
        raise ValueError("one finite positive quadrature weight per row required")
    X = a.sqrt()[:, None] * P
    if not torch.isfinite(X).all():
        raise ValueError("nonfinite weighted features")
    return X


@dataclass(frozen=True)
class TrialCheck:
    orthogonality_error: float
    discarded_norm: float
    relative_discarded: float


@dataclass(frozen=True, eq=False)
class TrialBasis:
    """Columns of transform map reduced coordinates to original feature weights."""

    transform: Tensor
    vectors: Tensor
    singular_values: Tensor
    cutoff: float
    model: object = None

    @property
    def rank(self):
        return self.transform.shape[1]

    @property
    def dropped(self):
        # Includes implicit null directions for wide matrices.
        return self.transform.shape[0] - self.rank

    @property
    def retained_condition(self):
        return float(self.singular_values[0] / self.singular_values[self.rank - 1])

    @classmethod
    @torch.no_grad()
    def fit(cls, P, weights, *, rtol=None, atol=0.0, model=None):
        X = _weighted(P, weights)
        eps = torch.finfo(P.dtype).eps
        if rtol is None:
            rtol = max(sqrt(eps), max(X.shape) * eps)
        if not isfinite(rtol) or not 0 <= rtol < 1 or not isfinite(atol) or atol < 0:
            raise ValueError("require 0 <= rtol < 1 and finite atol >= 0")
        _, s, vt = torch.linalg.svd(X, full_matrices=False)
        cutoff = max(atol, rtol * float(s[0]))
        rank = int((s > cutoff).sum())
        if not rank:
            raise ValueError("no retained trial directions; check features, coverage and cutoff")
        V = vt[:rank].T.contiguous()
        transform = V / s[:rank]
        if not torch.isfinite(transform).all():
            raise ValueError("unstable inverse scaling; increase the singular-value cutoff")
        return cls(transform, V, s, cutoff, model)

    def project(self, original):
        """Return reduced coordinates of the retained projection, one output per column."""
        if original.ndim != 2 or original.shape[0] != self.transform.shape[0]:
            raise ValueError("expected original pyRFM coefficient matrix")
        return self.singular_values[: self.rank, None] * (self.vectors.T @ original)

    @torch.no_grad()
    def check(self, P, weights):
        """Evaluate on ORIGINAL feature columns, without fitting another basis."""
        X = _weighted(P, weights)
        if P.shape[1] != self.transform.shape[0]:
            raise ValueError("feature count differs from fitted basis")
        Z = _weighted(P @ self.transform, weights)
        eye = torch.eye(self.rank, dtype=Z.dtype, device=Z.device)
        defect = torch.linalg.matrix_norm(Z.T @ Z - eye, ord=2)
        lost = X - (X @ self.vectors) @ self.vectors.T
        loss = float(torch.linalg.matrix_norm(lost, ord=2))
        scale = float(torch.linalg.matrix_norm(X, ord=2))
        if not scale or not all(map(isfinite, (scale, loss, float(defect)))):
            raise ValueError("degenerate trial check; verify sampling and feature scales")
        return TrialCheck(float(defect), loss, loss / scale)

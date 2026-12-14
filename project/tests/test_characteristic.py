"""Characteristic algebra, not a PDE benchmark."""

import unittest

import torch

import pyrfm as rf
from hyperrfm.weak.audit import audit
from hyperrfm.weak.characteristic import (
    CharacteristicSpace,
    flux_jacobians,
    graph_gram,
    left_modes,
)
from hyperrfm.weak.hat_space import HatSpace
from hyperrfm.weak.stability import adapt, form_grams
from hyperrfm.weak.weak_form import Face, WeakForm


class CharacteristicTests(unittest.TestCase):
    def setUp(self):
        self.c = torch.tensor([[0.5, 0.5]], dtype=torch.float64)
        self.A = self.c.new_tensor([[[1.0, 2.0], [0.0, -1.0]]])
        self.base = HatSpace([(0, 1)] * 2, (1, 1), level=1)
        self.space = CharacteristicSpace(self.base, self.c, 0.49, [[2.0]], 0.45, self.A)

    def test_modes_and_errors(self):
        A = self.A[0]
        speeds, L = left_modes(A)
        torch.testing.assert_close(A.T @ L, L * speeds)
        speeds, L = left_modes(torch.eye(3, dtype=A.dtype))
        torch.testing.assert_close(L.T @ L, torch.eye(3, dtype=A.dtype))
        for bad in ([[0.0, 1.0], [-1.0, 0.0]], [[1.0, 1.0], [0.0, 1.0]]):
            with self.assertRaises(ValueError):
                left_modes(A.new_tensor(bad))
        with self.assertRaisesRegex(ValueError, "parallel"):
            CharacteristicSpace(self.base, self.c, 0.4, [[1.0], [-1.0]], 0.45, self.A)
        with self.assertRaisesRegex(ValueError, "bounds"):
            CharacteristicSpace(self.base, self.c, 0.6, [[1.0]], 0.45, self.A)

    def test_frozen_flux_and_phase(self):
        def flux(z, u):
            return torch.stack((u**2, u.flip(-1) * z[:, :1]), dim=-1)

        c = self.c.new_tensor([[0.4, 0.5, 0.5], [0.6, 0.4, 0.6]])
        states = c[:, :2]
        A = flux_jacobians(flux, c, states)
        torch.testing.assert_close(A[:, 0], torch.diag_embed(2 * states))
        space = CharacteristicSpace(
            HatSpace([(0, 1)] * 3, (1, 1, 1)), c, 0.3, [[3.0, 4.0], [1.0, 0.0]], 0.3, A
        )
        z = c.new_tensor([0.46, 0.52, 0.55])

        def phases(x):
            return space(x)[space.base_count :].reshape(2, 2, 2) / space._envelope(x)[:, None, None]

        grad = torch.func.jacfwd(phases)(z)
        self.assertGreater(grad.norm().item(), 0.0)
        L = space.test_vectors[space.base_count :].reshape(2, 2, 2, 2)
        dx = torch.einsum("kdal,krsa,krsd->krsl", A, L, grad[..., :2])
        torch.testing.assert_close(dx + grad[..., 2, None] * L, torch.zeros_like(dx))
        self.assertFalse(space(c.new_tensor([0.5, 0.5, 1.0])).any())

    def test_vector_weak_chain(self):
        s = self.space
        model = rf.STRFMBase(
            dim=1,
            domain=rf.Line1D(x1=0, x2=1),
            n_hidden=2,
            time_interval=[0.0, 1.0],
            dtype=self.c.dtype,
        )

        def build(order, tests):
            rule = self.base.quadrature(order)
            return WeakForm(
                model,
                rule,
                tests,
                lambda z, u: (u @ self.A[0].T).unsqueeze(-1),
                components=2,
                initial=(rule, lambda z: z),
                faces=[Face(rule, lambda z, u: z + u)],
                source=lambda z, u: u.square(),
            )

        full = build(4, s)
        scalar = build(4, lambda z: s(z))
        w = self.c.new_tensor([[1.0], [2.0], [3.0], [4.0]])
        expected = (scalar.raw(w) * s.test_vectors).sum(1, keepdim=True)
        torch.testing.assert_close(full.raw(w), expected)
        G, _ = form_grams(full)
        scalar_g, _ = form_grams(scalar)
        torch.testing.assert_close(G, scalar_g * (s.test_vectors @ s.test_vectors.T))
        D = full.D
        dv = D[:, :, 1, None] * s.test_vectors + D[:, :, 0, None] * (s.test_vectors @ self.A[0])
        v = full.V[:, :, None] * s.test_vectors
        manual = sum(a * (y @ y.T + dy @ dy.T) for a, y, dy in zip(full.weights, v, dv))
        torch.testing.assert_close(graph_gram(full, self.A), manual)
        plain = build(4, self.base)
        torch.testing.assert_close(full.raw(w)[: s.base_count], plain.residual(w))
        fit = full.orthogonalize()
        selected, sel = adapt(fit, s, w, target=1e6, metric=manual)
        self.assertEqual(len(sel.indices), len(s))
        self.assertEqual(selected.jacobian(w).shape, (len(s), 4))
        verify = build(5, s).with_trial_basis(fit.trial_basis)
        report = audit(fit, verify, sel, w, metric=(manual, graph_gram(verify, self.A)))
        self.assertAlmostEqual(report.beta_fit, sel.stability.beta)
        self.assertAlmostEqual(report.missed_residual, 0.0)

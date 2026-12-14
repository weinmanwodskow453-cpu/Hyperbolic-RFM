"""Algebraic and quadrature checks, without a PDE benchmark."""

import unittest

import torch

import pyrfm as rf
from hyperrfm.weak.hat_space import HatSpace
from hyperrfm.weak.stability import adapt, enrich, gram, inf_sup
from hyperrfm.weak.weak_form import Face, WeakForm

DT = torch.float64


class Spaces(unittest.TestCase):
    def test_single_periodic_cell(self):
        space = HatSpace([(0, 1), (0, 1)], (1, 1), level=1, boundary=["periodic"])
        x = torch.tensor([[0.0, 0.2], [0.5, 0.2], [1.0, 0.2]], dtype=DT)
        torch.testing.assert_close(space(x)[:, 0], x.new_full((3,), 0.8))
        self.assertTrue(torch.isfinite(torch.vmap(torch.func.jacfwd(space))(x)).all())

    def test_repeated_kernel_forces_full_layer(self):
        I = torch.eye(4, dtype=DT)
        result = enrich(I, I, I, [0, 1, 1, 1], target=0.9, greedy_steps=1)
        self.assertEqual(result.history, ((1, 0.0), (2, 0.0), (4, 1.0)))
        self.assertTrue(result.reached)

    def test_nested_traces_and_integrals(self):
        domain = [(0.0, 2.0), (1.0, 4.0)]
        coarse = HatSpace(domain, (2, 1), boundary=["periodic"])
        fine = HatSpace(domain, (2, 1), boundary=["periodic"], level=1)
        self.assertEqual(len(fine), 8)
        self.assertEqual(fine.levels[:2], (0, 0))
        nodes = torch.tensor([[0, 1], [2, 1], [0.7, 4], [0.5, 2]], dtype=DT)
        v = fine(nodes)
        torch.testing.assert_close(v[:, :2], coarse(nodes))
        torch.testing.assert_close(v[0], v[1])
        self.assertFalse(v[2].any())
        self.assertTrue((v >= 0).all())
        rule = fine.quadrature()
        self.assertAlmostEqual(rule.weights().sum().item(), 6.0)
        x = rule.positions()
        values = fine(x)
        d = torch.vmap(torch.func.jacfwd(fine))(x)
        g = gram(values, rule.weights(), d, scales=(2.0, 0.5))
        self.assertGreater(torch.linalg.eigvalsh(g).min().item(), 0.0)
        self.assertAlmostEqual(g[0, 0].item(), 2 / 3 + 8 + 1 / 18)
        zero = HatSpace(domain, (2, 1), boundary=["zero"])
        self.assertFalse(zero(nodes[:2]).any())

    def test_whitening_and_kernel(self):
        B = torch.tensor([[2.0, 0.0], [0.0, 6.0]], dtype=DT)
        G = torch.diag(B.new_tensor([4.0, 9.0]))
        H = torch.diag(B.new_tensor([1.0, 16.0]))
        check = inf_sup(B, G, H)
        self.assertAlmostEqual(check.beta, 0.5)
        self.assertAlmostEqual((check.direction.T @ H @ check.direction).item(), 1.0)
        R = B.new_tensor([[3.0, 1.0], [-1.0, 2.0]])
        self.assertAlmostEqual(inf_sup(R @ B @ R.T, R @ G @ R.T, R @ H @ R.T).beta, 0.5)
        missing = inf_sup(B[:1], G[:1, :1], H)
        self.assertEqual(missing.beta, 0.0)
        self.assertAlmostEqual((B[:1] @ missing.direction).norm().item(), 0.0)
        with self.assertRaisesRegex(ValueError, "trial Gram"):
            inf_sup(B, G, H * 0)

    def test_greedy_projection_and_budget(self):
        B = torch.tensor([[1.0, 0.0], [0.0, 0.8], [2.0, 1.0]], dtype=DT)
        G = B.new_tensor([[1.0, 0.0, 2.0], [0.0, 1.0, 0.0], [2.0, 0.0, 8.0]])
        H = torch.eye(2, dtype=DT)
        # Last candidate has larger raw value but smaller normalized gain.
        result = enrich(B, G, H, [0, 1, 1], target=0.75)
        self.assertEqual(result.indices, (0, 1))
        self.assertTrue(result.reached)
        self.assertAlmostEqual(result.stability.beta, 0.8)
        self.assertEqual(enrich(B, G, H, [0, 1, 1], target=2, max_tests=1).reason, "budget")
        full = enrich(B, G, H, [0, 1, 1], target=2, greedy_steps=0)
        self.assertEqual(full.reason, "exhausted")
        self.assertEqual(len(full.indices), 3)
        self.assertGreaterEqual(full.stability.beta, result.stability.beta)

    def test_weak_form_restriction(self):
        space = HatSpace([(0, 1), (0, 1)], (1, 1), level=1)
        rule = space.quadrature()
        model = rf.STRFMBase(
            dim=1, domain=rf.Line1D(x1=0, x2=1), n_hidden=3, time_interval=[0.0, 1.0], dtype=DT
        )

        def assemble(tests, metric):
            return WeakForm(
                model,
                rule,
                tests,
                lambda z, u: u.flip(1).unsqueeze(-1),
                components=2,
                metric=metric,
                source=lambda z, u: u**2,
                initial=(rule, lambda z: z),
                faces=[Face(rule, lambda z, u: u + 2)],
            )

        form = assemble(space, "l2")
        w = form.xt.new_tensor([0.2, 0.3, 0.4, 0.1, 0.5, 0.7])[:, None]
        small, result = adapt(form, space, w, target=1.0e-9, chunk_size=3)
        self.assertTrue(result.reached)
        self.assertLess(small.n, form.n)
        direct = assemble(space.subset(result.indices), "h1")
        torch.testing.assert_close(small.residual(w), direct.residual(w))
        torch.testing.assert_close(small.jacobian(w), direct.jacobian(w))
        H = gram(form.P, form.weights)
        H = torch.block_diag(H, H)
        A = direct.jacobian(w)
        self.assertAlmostEqual(
            result.stability.beta, inf_sup(A, torch.eye(len(A), dtype=DT), H).beta, places=7
        )
        self.assertEqual(form.n, len(space))

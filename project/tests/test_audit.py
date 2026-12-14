import unittest

import torch

import pyrfm as rf
from hyperrfm.weak.audit import audit, stability_bound
from hyperrfm.weak.hat_space import HatSpace
from hyperrfm.weak.stability import adapt, enrich, inf_sup
from hyperrfm.weak.weak_form import WeakForm


class AuditTests(unittest.TestCase):
    def test_stable_selected_space_can_miss_load(self):
        # Algebraic counterexample in the report, no PDE or fitted trajectories.
        from types import SimpleNamespace

        B = torch.tensor([[1.0], [0.0]], dtype=torch.float64)
        G = torch.eye(2, dtype=B.dtype)
        model, tests = object(), object()

        def form(q, data):
            return SimpleNamespace(
                model=model,
                tests=tests,
                m=1,
                n=2,
                xt=B.new_zeros(q, 2),
                weights=B.new_full((q,), 1 / q),
                P=B.new_ones(q, 1),
                raw=lambda w: B @ w - B.new_tensor([[0.0], [data]]),
                restrict=lambda idx, _: SimpleNamespace(raw_jacobian=lambda w, chunk_size: B[idx]),
            )

        selected = enrich(B, G, G[:1, :1], [0, 1], target=0.5)
        for load, change in ((1.0, 0.0), (0.0, 1.0)):
            r = audit(form(2, load), form(4, 1.0), selected, B.new_zeros(1, 1), metric=(G, G))
            self.assertEqual(r.beta_check, 1.0)
            self.assertEqual(r.selected_residual, 0.0)
            self.assertEqual(r.missed_residual, 1.0)
            self.assertEqual(r.residual_change, change)

    def setUp(self):
        self.space = HatSpace([(0, 1), (0, 1)], (1, 1), level=1)
        self.model = rf.STRFMBase(
            dim=1,
            domain=rf.Line1D(x1=0, x2=1),
            n_hidden=2,
            time_interval=[0.0, 1.0],
            dtype=torch.float64,
        )

    def form(self, order):
        rule = self.space.quadrature(order)
        return WeakForm(
            self.model,
            rule,
            self.space,
            lambda z, u: u.flip(1).unsqueeze(-1),
            components=2,
            source=lambda z, u: z**6 + u.square(),
        )

    def test_independent_checks(self):
        fit, check = self.form(2), self.form(4)
        w = fit.xt.new_tensor([0.2, 0.1, -0.3, 0.4])[:, None]
        _, selected = adapt(fit, self.space, w, target=1e-10)
        self.assertLess(len(selected.indices), len(self.space))
        result = audit(fit, check, selected, w, chunk_size=2)
        self.assertAlmostEqual(result.beta_fit, selected.stability.beta)
        self.assertGreater(result.beta_check, 0)
        self.assertLessEqual(result.check_lower, result.beta_check + 1.0e-10)
        self.assertAlmostEqual(
            result.pool_residual**2, result.selected_residual**2 + result.missed_residual**2
        )
        self.assertGreater(result.residual_change, 0)
        self.assertEqual(
            result.flags(target=1e5, matrix_tol=0, residual_tol=0),
            ("quadrature", "stability", "test_space", "fit"),
        )
        with self.assertRaisesRegex(ValueError, "distinct"):
            audit(fit, fit, selected, w)
        with self.assertRaisesRegex(ValueError, "metric"):
            audit(fit, check, selected, w, metric="l2")

    def test_full_pool_zero_state(self):
        fit, check = self.form(2), self.form(3)
        w = fit.xt.new_zeros(4, 1)
        _, selected = adapt(fit, self.space, w, target=1.0e5, metric="l2")
        result = audit(fit, check, selected, w, metric="l2")
        self.assertAlmostEqual(result.missed_residual, 0.0)
        self.assertGreater(result.pool_residual, 0.0)
        self.assertGreater(result.beta_fit, 0.0)

    def test_bound_and_rank_loss(self):
        self.assertAlmostEqual(stability_bound(2, 0.25, 0.25, 0.1), 1.4)
        self.assertEqual(stability_bound(1, 2, 2, 0), 0)
        with self.assertRaises(ValueError):
            stability_bound(1, -1, 0, 0)
        eye = torch.eye(2, dtype=torch.float64)
        self.assertEqual(inf_sup(eye, eye, eye).beta, 1.0)
        self.assertEqual(inf_sup(eye * 0, eye, eye).beta, 0.0)
        self.assertEqual(stability_bound(1, 0, 0, 1), 0.0)

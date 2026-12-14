import unittest

import torch

import pyrfm as rf
from hyperrfm.weak.audit import audit
from hyperrfm.weak.hat_space import HatSpace
from hyperrfm.weak.stability import adapt
from hyperrfm.weak.trial_basis import TrialBasis
from hyperrfm.weak.weak_form import Face, WeakForm


class TrialTests(unittest.TestCase):
    def test_missed_column_with_perfect_retained_gram(self):
        P = torch.eye(2, dtype=torch.float64)
        basis = TrialBasis.fit(P[:1], P.new_ones(1))
        diagnostic = basis.check(P, P.new_ones(2))
        self.assertEqual(diagnostic.orthogonality_error, 0.0)
        self.assertEqual(diagnostic.relative_discarded, 1.0)

    def test_duplicate_and_implicit_null(self):
        p = torch.tensor([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0]], dtype=torch.float64)
        a = p.new_tensor([0.2, 0.8])
        basis = TrialBasis.fit(p, a)
        self.assertEqual((basis.rank, basis.dropped), (2, 2))
        d = basis.check(p, a)
        self.assertLess(d.orthogonality_error, 1e-12)
        self.assertLess(d.discarded_norm, 1e-12)
        original = p.T
        torch.testing.assert_close(p @ basis.transform @ basis.project(original), p @ original)
        other = p.clone()
        other[0, -1] = 3.0
        self.assertGreater(basis.check(other, a).relative_discarded, 0.5)

    def test_threshold(self):
        p = torch.diag(torch.tensor([1.0, 1e-10], dtype=torch.float64))
        a = p.new_ones(2)
        self.assertEqual(TrialBasis.fit(p, a).rank, 1)
        self.assertEqual(TrialBasis.fit(p, a, rtol=1e-12).rank, 2)
        for kwargs in ({"atol": 1.0}, {"rtol": -1.0}):
            with self.assertRaises(ValueError):
                TrialBasis.fit(p, a, **kwargs)
        with self.assertRaises(ValueError):
            TrialBasis.fit(p, a * 0)
        with self.assertRaises(ValueError):
            TrialBasis.fit(p * 0, a)

    def test_solver_chain(self):
        space = HatSpace([(0, 1), (0, 1)], (1, 1), level=1)
        model = rf.STRFMBase(
            dim=1,
            domain=rf.Line1D(x1=0, x2=1),
            time_interval=[0.0, 1.0],
            n_hidden=8,
            dtype=torch.float64,
        )

        def build(order):
            rule = space.quadrature(order)
            return WeakForm(
                model,
                rule,
                space,
                lambda z, u: u.flip(1).unsqueeze(-1),
                components=2,
                source=lambda z, u: u.square(),
                lift=lambda z: z,
                faces=[Face(rule, lambda z, u: u.flip(1) + z)],
            )

        original = build(2)
        fit = original.orthogonalize(rtol=0.15)
        basis = fit.trial_basis
        self.assertLess(fit.size, original.size)
        self.assertEqual(fit.size, 2 * basis.rank)
        w = torch.arange(1, fit.size + 1, dtype=fit.xt.dtype)[:, None] / 10
        C = fit.coefficients(w)
        flat = C.T.reshape(-1, 1)
        torch.testing.assert_close(fit.raw(w), original.raw(flat))
        torch.testing.assert_close(fit.evaluate(fit.xt, w), original.evaluate(fit.xt, flat))
        model.W = C
        torch.testing.assert_close(model.forward(xt=fit.xt) + fit.xt, fit.evaluate(fit.xt, w))
        A = torch.block_diag(basis.transform, basis.transform)
        torch.testing.assert_close(fit.jacobian(w), original.jacobian(flat) @ A)
        small, selected = adapt(fit, space, w, target=1e-6)
        torch.testing.assert_close(small.coefficients(w), C)
        check = build(3)
        with self.assertRaisesRegex(ValueError, "same trial basis"):
            audit(fit, check.orthogonalize(rtol=0.15), selected, w)
        report = audit(fit, check.with_trial_basis(basis), selected, w)
        self.assertAlmostEqual(report.beta_fit, selected.stability.beta)
        self.assertLess(report.orthogonality_fit, 1e-12)
        self.assertGreater(report.discarded_check, 0.0)
        self.assertIn("trial_truncation", report.flags(target=1e-6, matrix_tol=0, residual_tol=1.0))
        with self.assertRaises(ValueError):
            fit.orthogonalize()

"""Algebraic checks for constraint blocks and the adaptive controller."""

import unittest

import torch

import pyrfm as rf
from hyperrfm.weak.adaptive import hat_builder, least_squares, solve
from hyperrfm.weak.constraints import StateConstraints, spatial_tv
from hyperrfm.weak.entropy import Entropy, JointResidual
from hyperrfm.weak.hat_space import HatSpace
from hyperrfm.weak.weak_form import WeakForm


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.model = rf.STRFMBase(
            dim=1,
            domain=rf.Line1D(x1=0, x2=1),
            n_hidden=1,
            time_interval=[0.0, 1.0],
            dtype=torch.float64,
        )
        self.space = HatSpace([(0.0, 1.0)] * 2, (2, 1), boundary=["periodic"])
        self.z = torch.tensor(
            [[[0.0, 0.1], [0.25, 0.1], [0.5, 0.1]], [[0.0, 0.8], [0.25, 0.8], [0.5, 0.8]]],
            dtype=torch.float64,
        )
        self.initial = rf.QuadratureRule()
        for x in (0.25, 0.75):
            self.initial.eval_integrand(self.z.new_tensor([x, 0.0]), 0.5)

    def form(self, order=3, m=1, lift=None, space=None):
        space = space or self.space
        return WeakForm(
            self.model,
            space.quadrature(order),
            space,
            lambda z, u: u.unsqueeze(-1),
            components=m,
            lift=lift,
            initial=(self.initial, lambda z: z.new_zeros(len(z), m)),
        )

    def build(self, p):
        space = HatSpace([(0.0, 1.0)] * 2, (2, 1), level=p.tests, boundary=["periodic"])
        fit = self.form(3 + p.quadrature, space=space).orthogonalize()
        check = self.form(4 + p.quadrature, space=space).with_trial_basis(fit.trial_basis)
        return fit, check

    def test_tv_and_domain(self):
        f = self.form(m=2, lift=lambda z: z)
        c = StateConstraints(
            f,
            self.z,
            tv_limit=[0.6, 0.0],
            periodic=True,
            lower=[0.1, 0.0],
            upper=0.7,
            margin=lambda z, u: 0.1 - u.prod(-1, keepdim=True),
        )
        w = self.z.new_zeros(2, 1)
        v = c.violations(w)
        torch.testing.assert_close(v["tv"], self.z.new_tensor([[0.4, 0.0], [0.4, 0.0]]))
        self.assertAlmostEqual(float(v["domain"].max()), 0.3)
        self.assertAlmostEqual(float(v["bounds"].max()), 0.1)
        edge = StateConstraints(f, self.z, tv_limit=0, edges=[[0, 2]], edge_weights=[2.0])
        self.assertAlmostEqual(float(edge.violations(w)["tv"].max()), 1.0)
        with self.assertRaises(ValueError):
            StateConstraints(f, self.z.flip(1), tv_limit=1.0)
        with self.assertRaises(ValueError):
            StateConstraints(f, self.z, lower=1.0, upper=0.0)
        seq = self.z.new_tensor([[[0.0], [1.0], [0.0]]])
        self.assertEqual(float(spatial_tv(seq)), 2.0)

    def test_joint_and_decrease(self):
        f = self.form().orthogonalize()
        c = StateConstraints(
            f, self.z, tv_limit=0.0, lower=0.0, upper=0.0, margin=lambda z, u: -u.square()
        )
        e = Entropy(f, self.space, [-1.0, 0.0, 1.0])
        j = JointResidual(
            f, e, weight=2.0, constraints=c, penalties={"tv": 3.0, "bounds": 4.0, "domain": 5.0}
        )
        w = self.z.new_ones(1, 1)
        loss = f.residual(w).square().sum()
        for k, b in j.blocks(w).items():
            loss += j.weights[k] * b.square().mean()
        torch.testing.assert_close(loss, j.residual(w).square().sum())
        fd = (j.residual(w + 1e-6) - j.residual(w - 1e-6)) / 2e-6
        torch.testing.assert_close(fd, j.jacobian(w), rtol=1e-5, atol=1e-6)
        _, _, final = least_squares(j, w)
        self.assertLess(final, float(loss) * 1.0e-6)

    def test_accept_and_feedback(self):
        def constraints(form, p, check):
            z = self.z.clone()
            if check:
                z[..., 1] += 0.05
            return (
                Entropy(form, self.space, [-1.0, 0.0, 1.0]),
                StateConstraints(form, z, tv_limit=1.0, lower=-1.0, upper=1.0),
            )

        result = solve(
            self.build,
            target=1e-8,
            matrix_tol=0.05,
            residual_tol=1e-7,
            w0=self.z.new_ones(1, 1),
            constraints=constraints,
            weights=dict(entropy=1.0, tv=1.0, bounds=1.0),
            limits=dict(entropy=1e-7, tv=0.0, bounds=0.0),
        )
        self.assertTrue(result.accepted, result.history)
        self.assertEqual(result.history[-1].action, "accepted")
        check = solve(self.build, target=1e-8, matrix_tol=0, residual_tol=1e-7, rounds=2)
        self.assertFalse(check.accepted)
        self.assertEqual(check.history[1].plan.quadrature, 1)
        failed = solve(self.build, target=1e6, matrix_tol=0.1, residual_tol=1e-6, rounds=2)
        self.assertFalse(failed.accepted)
        self.assertEqual(failed.history[1].plan.tests, 1)

    def test_nonfinite_margin_is_rejected(self):
        f = self.form()
        c = StateConstraints(f, self.z, margin=lambda z, u: torch.full_like(u, float("inf")))
        j = JointResidual(f, constraints=c, penalties={"domain": 1.0})
        with self.assertRaisesRegex(ValueError, "nonfinite constraint"):
            j.maxima(self.z.new_zeros(f.size, 1))

    def test_transfer_between_models(self):
        from hyperrfm.weak.adaptive import _transfer

        old = self.form().orthogonalize()
        w = self.z.new_ones(old.size, 1)
        self.model = rf.STRFMBase(
            dim=1,
            domain=rf.Line1D(x1=0, x2=1),
            n_hidden=3,
            time_interval=[0.0, 1.0],
            dtype=torch.float64,
        )
        new = self.form(order=4).orthogonalize()
        v = _transfer(old, w, new)
        error = new.evaluate(new.xt, v) - old.evaluate(new.xt, w)
        # Weighted projection error must be orthogonal to every retained feature.
        normal = new.P.T @ (new.weights[:, None] * error)
        torch.testing.assert_close(normal, torch.zeros_like(normal), atol=1e-9, rtol=0.0)

    def test_validation_refines_samples(self):
        def options(space, q, p):
            return dict(
                flux=lambda z, u: u.unsqueeze(-1),
                initial=(self.initial, lambda z: z.new_zeros(len(z), 1)),
            )

        build = hat_builder(
            [(0.0, 1.0)] * 2, (2, 1), lambda i: self.model, options, boundary=["periodic"]
        )

        def constraints(form, p, check):
            z = self.z if check or p.samples else self.z[:1]
            return None, StateConstraints(form, z, margin=lambda z, u: 0.5 - z[..., 1:])

        result = solve(
            build,
            target=1e-8,
            matrix_tol=0.1,
            residual_tol=0.01,
            rounds=2,
            weights={"domain": 2.0},
            limits={"domain": 0.1},
            constraints=constraints,
        )
        self.assertEqual(result.history[0].action, "samples")
        self.assertEqual(result.history[1].plan.samples, 1)
        self.assertFalse(result.accepted)

    def test_impossible_constraint_does_not_pass(self):
        def constraints(form, p, check):
            return None, StateConstraints(form, self.z, margin=lambda z, u: u * 0 - 1)

        result = solve(
            self.build,
            target=1e-8,
            matrix_tol=0.1,
            residual_tol=0.01,
            rounds=2,
            weights={"domain": 2.0},
            limits={"domain": 0.1},
            constraints=constraints,
        )
        self.assertFalse(result.accepted)
        self.assertEqual(result.history[1].weights["domain"], 8.0)
        self.assertIn("domain", result.history[-1].flags)

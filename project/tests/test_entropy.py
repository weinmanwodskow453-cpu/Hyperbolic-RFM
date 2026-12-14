"""Algebraic tests for entropy signs, scaling and coordinate compatibility."""

import unittest

import torch

import pyrfm as rf
from hyperrfm.weak.entropy import Entropy, JointResidual
from hyperrfm.weak.hat_space import HatSpace
from hyperrfm.weak.weak_form import Face, WeakForm


class EntropyTests(unittest.TestCase):
    def setUp(self):
        self.space = HatSpace([(0, 1)] * 2, (1, 1), boundary=["periodic"], level=1)
        self.model = rf.STRFMBase(
            dim=1,
            domain=rf.Line1D(x1=0, x2=1),
            n_hidden=2,
            time_interval=[0.0, 1.0],
            dtype=torch.float64,
        )
        self.k = [-1.0, 0.0, 1.0]
        self.initial = rf.QuadratureRule()
        for x in [0.25, 0.75]:
            self.initial.eval_integrand(torch.tensor([x, 0.0], dtype=torch.float64), 0.5)

    def build(self, u0=0.0, *, m=1, order=3, **kwargs):
        return WeakForm(
            self.model,
            self.space.quadrature(order),
            self.space,
            lambda z, u: u.square().unsqueeze(-1),
            components=m,
            initial=(self.initial, lambda z: z.new_full((len(z), m), u0)),
            lift=lambda z: z.new_full((len(z), m), 0.4),
            **kwargs,
        )

    def test_sign_and_nodal_mass(self):
        form = self.build()
        e = Entropy(form, self.space, self.k)
        w = form.xt.new_zeros(form.size, 1)
        # Constant state: time and initial terms leave the entropy difference.
        x = self.initial.positions()
        expected = e.tests(x).T @ (0.5 * ((0.0 - e.k).abs() - (0.4 - e.k).abs()).expand(2, -1))
        torch.testing.assert_close(e.raw(w), expected)
        self.assertGreater(e.report(w).maximum, 0.0)
        self.assertAlmostEqual(e.violations(w)[:, -1].max().item(), 0.0)
        self.assertAlmostEqual(e.mass.sum().item(), 0.75)
        eq = Entropy(self.build(0.4), self.space, self.k)
        self.assertLess(eq.report(w).maximum, 1e-12)

    def test_joint_derivative_and_independent_check(self):
        fit = self.build().orthogonalize()
        small = fit.restrict([0, 2], "h1")
        # Give each active-set test a nonzero margin before differencing the hinge.
        w = fit.xt.new_tensor([[0.03], [-0.02]])
        e = Entropy(small, self.space, self.k)
        self.assertEqual(e.raw(w).shape, (4, 3))
        joint = JointResidual(small, e, weight=3.0)
        objective = small.residual(w).square().sum() + 3 * e.violations(w).square().mean()
        torch.testing.assert_close(joint.residual(w).square().sum(), objective)
        v = torch.ones_like(w)
        fd = (joint.residual(w + 1e-6 * v) - joint.residual(w - 1e-6 * v)) / 2e-6
        torch.testing.assert_close(joint.jacobian(w, chunk_size=2) @ v, fd, atol=1e-7, rtol=1e-6)
        check = self.build(order=5).with_trial_basis(fit.trial_basis)
        other = Entropy(check, self.space, [-1.0, -0.5, 0.0, 0.5, 1.0])
        zero = torch.zeros_like(w)
        self.assertAlmostEqual(other.report(zero).maximum, e.report(zero).maximum)
        # At zero entropy defect the squared hinge is differentiable, the hinge need not be.
        objective = lambda x: joint.residual(x).square().sum()
        fd0 = (objective(zero + 1e-6 * v) - objective(zero - 1e-6 * v)) / 2e-6
        torch.testing.assert_close(
            torch.func.grad(objective)(zero).flatten() @ v.flatten(), fd0, atol=1e-5, rtol=1e-5
        )

    def test_custom_system_source_and_outward_face(self):
        face = Face(self.initial, lambda z, u: u)
        form = self.build(0.4, m=2, source=lambda z, u: u, faces=[face])
        w = form.xt.new_zeros(form.size, 1)

        def pair(z, u, k):
            eta = u.sum(1, keepdim=True) * k
            return eta, eta.new_zeros(len(z), len(k), 1)

        with self.assertRaisesRegex(ValueError, "scalar"):
            Entropy(form, self.space, self.k)
        with self.assertRaisesRegex(ValueError, "one outward"):
            Entropy(form, self.space, self.k, pair=pair, entropy_source=lambda z, u, k: k)
        e = Entropy(
            form,
            self.space,
            self.k,
            pair=pair,
            entropy_source=lambda z, u, k: k.expand(len(z), -1),
            face_fluxes=[lambda z, u, k: 2 * k.expand(len(z), -1)],
        )
        torch.testing.assert_close(
            e.raw(w), e.mass * e.k - e.tests(self.initial.positions()).sum(0)[:, None] * e.k
        )

    def test_invalid_inputs(self):
        form = self.build()
        with self.assertRaises(ValueError):
            Entropy(form, self.space, [1.0, 1.0])
        with self.assertRaises(TypeError):
            Entropy(form, lambda z: z, self.k)
        with self.assertRaisesRegex(ValueError, "open entropy"):
            Entropy(form, HatSpace([(0, 1)] * 2, (2, 2)), self.k)
        fine = HatSpace([(0, 1)] * 2, (4, 2), boundary=["periodic"])
        with self.assertRaisesRegex(ValueError, "refine initial"):
            Entropy(form, fine, self.k)
        e = Entropy(form, self.space, self.k)
        with self.assertRaises(ValueError):
            JointResidual(form, e, weight=-1.0)
        w = form.xt.new_zeros(form.size, 1)
        torch.testing.assert_close(JointResidual(form, e, weight=0).residual(w), form.residual(w))

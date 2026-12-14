"""Assembly identities only. No PDE benchmark or training data."""

import unittest

import torch

import pyrfm as rf
from hyperrfm.weak.weak_form import Face, WeakForm, compact_tests


def rule(points, weights):
    return rf.QuadratureRule(
        [
            rf.QuadratureNode(torch.tensor(p, dtype=torch.float64), w)
            for p, w in zip(points, weights)
        ]
    )


def tests(z):
    return torch.stack((z[-1] + 1, z[0] - 0.3 * z[-1]))


class Assembly(unittest.TestCase):
    def setUp(self):
        self.vol = rule([[0.2, 0.1], [0.7, 0.4], [0.8, 0.6]], [0.2, 0.5, 0.3])
        self.st = rf.STRFMBase(
            dim=1,
            domain=rf.Line1D(x1=0, x2=1),
            time_interval=[0.0, 1.0],
            n_hidden=2,
            dtype=torch.float64,
        )

    def test_traces_and_signs(self):
        initial = rule([[0.4, 0.0]], [2.0])
        face = Face(rule([[0.9, 0.8]], [0.5]), lambda z, u: 3 + 0 * u)
        form = WeakForm(
            self.st,
            self.vol,
            tests,
            lambda z, u: (u + 2).unsqueeze(-1),
            source=lambda z, u: u + 4,
            initial=(initial, lambda z: z[:, :1] + 1),
            faces=[face],
        )
        z = form.xt
        w = z.new_tensor([[0.4], [0.5]])
        u = (form.P @ w).flatten()
        dt, dx = z.new_tensor([1.0, -0.3]), z.new_tensor([0.0, 1.0])
        expected = sum(
            a * (v * dt + (v + 2) * dx + (v + 4) * tests(p)) for a, v, p in zip(form.weights, u, z)
        )
        expected += 2 * 1.4 * tests(initial.positions()[0]) - 1.5 * tests(face.rule.positions()[0])
        torch.testing.assert_close(form.raw(w)[:, 0], expected)
        A, b = form.linear_system(chunk_size=1)
        torch.testing.assert_close(A @ w - b, form.residual(w))
        self.st.W = form.coefficients(w)
        torch.testing.assert_close(self.st.forward(xt=z), form.P @ self.st.W)

    def test_system_derivative_and_dual_norm(self):
        model = rf.RFMBase(
            dim=3,
            domain=rf.Cube3D(center=[0.0, 0.0, 0.0], half=[1.0, 1.0, 1.0]),
            n_hidden=3,
            dtype=torch.float64,
        )
        vol = rule([[0.2, 0.4, 0.3], [0.7, 0.2, 0.8]], [0.25, 0.75])

        def flux(z, u):
            return torch.stack([u.square(), u.flip(1)], dim=-1)

        face = Face(vol, lambda z, u: u.flip(1) * u)

        def assemble(v):
            return WeakForm(
                model,
                vol,
                v,
                flux,
                components=2,
                faces=[face],
                source=lambda z, u: u.sin(),
                metric="h1",
            )

        form = assemble(tests)
        w = torch.arange(6, dtype=form.xt.dtype)[:, None] / 5
        direction = w + 1
        h = 1e-6
        fd = (form.residual(w + h * direction) - form.residual(w - h * direction)) / (2 * h)
        torch.testing.assert_close(form.jacobian(w) @ direction, fd, atol=1e-8, rtol=1e-6)
        C = w.new_tensor([[2.0, 1.0], [0.0, 3.0]])
        other = assemble(lambda z: C @ tests(z))
        torch.testing.assert_close(form.residual(w).norm(), other.residual(w).norm())
        torch.testing.assert_close(form.coefficients(w), w.reshape(2, 3).T)

    def test_compact_and_rank(self):
        f = compact_tests(torch.tensor([[0.5, 0.5]], dtype=torch.float64), 0.5)
        form = WeakForm(self.st, self.vol, f, lambda z, u: u.unsqueeze(-1), metric="l2")
        self.assertTrue(torch.isfinite(form.D).all())
        self.assertEqual(f(form.xt.new_tensor([0.0, 0.5])).item(), 0.0)
        with self.assertRaisesRegex(ValueError, "positive definite"):
            WeakForm(self.st, self.vol, lambda z: z * 0, form.flux, metric="h1")

    def test_lifting_and_optimizer_interface(self):
        def lift(z):
            return z[:, :1] + 0.3

        def flux(z, u):
            return u.unsqueeze(-1)

        face = Face(self.vol, lambda z, u: 0.2 * u)
        form = WeakForm(self.st, self.vol, tests, flux, faces=[face], lift=lift)
        w = form.xt.new_zeros(form.size, 1)
        torch.testing.assert_close(form.evaluate(form.xt, w), lift(form.xt))
        expected = sum(
            a * value * (z.new_tensor([1.0, 0.7]) - 0.2 * tests(z))
            for z, a, value in zip(form.xt, form.weights, lift(form.xt))
        )
        torch.testing.assert_close(form.raw(w)[:, 0], expected)
        A, b = form.linear_system()
        solution, status = rf.nonlinear_least_square(
            fcn=form.residual, jac=form.jacobian, x0=w, method="newton", maxfev=200
        )
        self.assertGreater(status, 0)
        torch.testing.assert_close(A @ solution, b, atol=1e-6, rtol=1e-6)

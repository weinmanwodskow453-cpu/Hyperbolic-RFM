import unittest

import numpy as np

from hyperrfm.dg.adaptive_modes import LocalModes, ScalarDG, apply
from validation.final_study import ref


class ModeTests(unittest.TestCase):
    def test_orthogonality(self):
        for p in (1, 2, 3):
            b = LocalModes(24, p, 100, 1.0, 8)
            self.assertLess(b.gram_error, 1e-12)
            np.testing.assert_allclose(b.V[:, :, 0], 1.0, atol=1e-13)
            self.assertLess(np.max(abs(b.V.transpose(0, 2, 1)[:, 1:] @ b.w)), 1e-13)
        with self.assertRaises(ValueError):
            LocalModes(4, 3, 100, 1.0, 4)

    def test_transfer(self):
        dg = ScalarDG(24, adaptive=True, bank=True)
        U = np.random.default_rng(3).normal(size=(24, 3))
        U[::2, 2] = 0.0
        dg.span, dg.switches = 1.0, 0
        old = apply(dg.audit_V, U)
        dg.orient(U)
        self.assertGreater(dg.switches, 0)
        np.testing.assert_allclose(old, apply(dg.audit_V, U), atol=1e-13)
        np.testing.assert_allclose(dg.b.values(dg.audit_x[None, :]), dg.audit_V, atol=1e-13)

    def test_constant(self):
        for linear in (False, True):
            dg = ScalarDG(12, p=3, linear=linear)
            dg.solve(lambda x: x * 0 + 0.4, T=0.05)
            np.testing.assert_allclose(dg.evaluate(np.linspace(0, 1, 100)), 0.4, atol=1e-13)

    def test_budget_and_balance(self):
        for case in ("fan1", "shock1", "burg1", "box1"):
            dg = ScalarDG(
                32,
                adaptive=True,
                bank=True,
                linear=case == "box1",
                periodic=case in ("burg1", "box1"),
            )
            dg.solve(lambda x: ref(case, x, 0.0))
            self.assertLess(abs((dg.U[:, 0] - dg.start).mean() - dg.net_inflow), 1e-12)
            if case == "shock1":
                self.assertLess(abs(dg.net_inflow - 0.1), 1e-12)
            self.assertLess(dg.excess.max(), 1e-11)
            self.assertEqual(len(np.intersect1d(dg.train, dg.hold)), 0)
            if case == "fan1":
                self.assertGreater(dg.fallback, 0)
                x = np.linspace(0.001, 0.999, 1000)
                self.assertLess(abs(dg.evaluate(x) - ref(case, x, 0.2)).mean(), 0.06)

    def test_discrete_absolute_moments(self):
        dg = ScalarDG(16, p=3)
        U = np.random.default_rng(9).normal(size=(16, 4))
        vals = apply(dg.b.V, U)
        order = np.argsort(-vals, axis=1)
        w = dg.b.w[order]
        s = np.cumsum(
            w[:, :, None] * (np.take_along_axis(vals, order, axis=1)[:, :, None] - dg.train), axis=1
        )
        envelopes = 2 * np.maximum(0.0, s.max(1)) - (U[:, :1] - dg.train)
        np.testing.assert_allclose(envelopes, dg.E(U, dg.train)[:, 1:], atol=1e-12)

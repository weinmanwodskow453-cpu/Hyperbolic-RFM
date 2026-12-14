import unittest

import torch

from hyperrfm.dg.dg_entropy import abs_mean
from hyperrfm.dg.dg_rfm import ModalDG
from validation.dg_study import experiment


def flux(u, j):
    return 0.5 * u.square(), u.abs()


class DGTests(unittest.TestCase):
    def test_constant_rhs(self):
        for d in (1, 2):
            dg = ModalDG(d, 8, flux)
            m = torch.ones(*[8] * d, 1, dtype=torch.float64)
            rhs, _, _ = dg.rhs([m] + [m * 0 for _ in range(d)])
            for r in rhs:
                self.assertLess(float(r.abs().max()), 1e-12)

    def test_periodic_mean(self):
        dg = ModalDG(2, 6, flux)
        rng = torch.Generator().manual_seed(3)
        U = [torch.randn(6, 6, 1, generator=rng, dtype=torch.float64) for _ in range(3)]
        rhs, _, _ = dg.rhs(U)
        self.assertLess(float(rhs[0].mean().abs()), 1e-13)

    def test_budget(self):
        dg = ModalDG(1, 8, flux)
        m = torch.full((8, 1), 0.5, dtype=torch.float64)
        B = dg.contract([m, m], 0.3 * m)
        torch.testing.assert_close(B[0], m)
        torch.testing.assert_close(dg.energy(B), 0.3 * m)
        self.assertTrue((dg.contract([m, m], 0 * m)[1] == 0).all())

    def test_abs_integral(self):
        for width in (0.0, 1.0):
            dg = ModalDG(1, 6, flux, width=width)
            m = torch.linspace(-1.0, 1.0, 6, dtype=torch.float64)[:, None]
            k = torch.tensor([-0.35, 0.0, 0.75], dtype=m.dtype)
            x = (torch.arange(4096, dtype=m.dtype) + 0.5) / 2048 - 1
            u = m - m * dg.mode(0, x)
            numeric = (u[:, :, None] - k).abs().mean(1)
            torch.testing.assert_close(abs_mean(dg, [m, -m], k), numeric, rtol=0.0, atol=1e-7)

    def test_transonic_fan(self):
        r = experiment("fan1", 32, "filtered")
        self.assertLess(r["L1"][0], 0.03)
        self.assertGreater(r["nonentropy_L1"], 0.18)
        self.assertLess(r["excess"], 1e-12)
        self.assertLess(abs(r["balance"][0]), 1e-12)

import unittest

import torch

from validation.benchmarks import exact, gas_flux, grid, primitive, run, star


class ReferenceTests(unittest.TestCase):
    def test_sod(self):
        p, v = star()
        self.assertAlmostEqual(p, 0.303130178, 8)
        self.assertAlmostEqual(v, 0.927452620, 8)
        z = grid(1, 10000, [0.0, 0.2])
        u, w = [exact("sod1", x) for x in z]
        flux = gas_flux(z[0], u)[:, :, 0]
        torch.testing.assert_close(
            (w - u).mean(0), 0.2 * (flux[0] - flux[-1]), atol=0.0002, rtol=0.0
        )

    def test_contact(self):
        z = grid(2, 7, [0.2])[0]
        r, v, p = primitive(exact("contact2", z))
        torch.testing.assert_close(p, torch.ones_like(p))
        torch.testing.assert_close(v, v.new_tensor([0.5, 0.25]).expand_as(v))

    def test_shock_speed(self):
        for d in (1, 2):
            z = torch.zeros(2, d + 1, dtype=torch.float64)
            z[:, -1] = 0.2
            z[:, 0] = d * 0.05 + z.new_tensor([-1e-6, 1e-6])
            l, r = exact("burg" + str(d), z)[:, 0]
            self.assertGreater(l, r)
            self.assertAlmostEqual(float(d * (l + r) / 2), d * 0.25)

    def test_smooth_pipeline(self):
        row, *_ = run("adv1", hybrid=True)
        self.assertTrue(row["accepted"])
        self.assertLess(row["L1"][0], 0.01)

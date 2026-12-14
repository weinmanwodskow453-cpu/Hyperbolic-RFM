import unittest

import torch

from hyperrfm.dg.jump_lift import JumpLift, minmod
from validation.benchmarks import run


class JumpTests(unittest.TestCase):
    def test_limiter(self):
        a = torch.tensor([1.0, -2.0, 3.0, 1.0])
        b = torch.tensor([2.0, -1.0, -1.0, 0.0])
        torch.testing.assert_close(minmod(a, b), torch.tensor([1.0, -1.0, 0.0, 0.0]))

    def test_periodic_mass_and_traces(self):
        for d in (1, 2):
            lift = JumpLift(
                d, 12, 0.2, lambda x: (x[:, :1] < 0.5).to(x), lambda u, j: (u, torch.ones_like(u))
            )
            means = lift.frames.flatten(1).mean(1)
            torch.testing.assert_close(means, 0.5 * torch.ones_like(means))
            self.assertGreaterEqual(float(lift.frames.min()), -1e-12)
            self.assertLessEqual(float(lift.frames.max()), 1 + 1e-12)
            z = torch.zeros(2, d + 1, dtype=torch.float64)
            z[1, 0] = 1.0
            torch.testing.assert_close(lift(z), torch.ones(2, 1, dtype=z.dtype))
            z[:, -1] = 0.2
            torch.testing.assert_close(lift(z)[0], lift(z)[1])

    def test_constant_exterior_and_guard(self):
        lift = JumpLift(
            1,
            10,
            0.1,
            lambda x: x * 0 + 3,
            lambda u, j: (u, u * 0 + 1),
            periodic=False,
            admissible=lambda u: u > 0,
        )
        torch.testing.assert_close(lift.frames, torch.full_like(lift.frames, 3.0))
        with self.assertRaises(ValueError):
            lift(torch.tensor([[0.5, -0.1]]))
        with self.assertRaises(ValueError):
            JumpLift(1, 10, 0.1, lambda x: -x, lambda u, j: (u, u), admissible=lambda u: u > 0)

    def test_weak_correction(self):
        row, *_ = run("box1", jump_n=256, ridge=0.1, refined=True)
        self.assertEqual(row["initial_L1"], [0.0])
        self.assertTrue(row["accepted"])
        self.assertLess(row["corrected_residual"], row["predictor_residual"])
        self.assertLess(row["L1"][0], 0.03)

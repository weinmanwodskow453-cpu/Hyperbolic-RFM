"""Run from project/ with python -m unittest -v tests.test_pyrfm."""

import unittest
from pathlib import Path

import torch

import pyrfm as rf


class ImportedModules(unittest.TestCase):
    def test_source_and_quadrature(self):
        self.assertEqual(
            Path(rf.__file__).resolve().parent, Path(__file__).resolve().parents[1] / "pyrfm"
        )
        self.assertAlmostEqual(float(rf.GaussQuad().integrate(lambda x: x**2, 3)), 1 / 3)
        for name in ("RK23", "RK45", "BatchQR", "Voronoi", "nonlinear_least_square"):
            self.assertTrue(callable(getattr(rf, name)))

    def test_local_features_and_qr(self):
        domain = rf.Line1D(x1=0, x2=1)
        model = rf.RFMBase(
            dim=1, domain=domain, n_hidden=3, n_subdomains=2, seed=100, dtype=torch.float64
        )
        x = domain.in_sample(51, with_boundary=False).double()
        features = model.features(x).cat(dim=1)
        self.assertEqual(features.shape, (len(x), 6))
        coeff = torch.arange(6, dtype=x.dtype).reshape(-1, 1)
        target = features @ coeff
        model.compute(features.clone(), verbose=False).solve(target, verbose=False)
        torch.testing.assert_close(model(x), target, atol=1e-9, rtol=1e-9)

    def test_space_time_features(self):
        xt = torch.tensor([[0.2, 0.3], [0.5, 0.7]], dtype=torch.float64)
        for mode in ("STC", "SOV"):
            model = rf.STRFMBase(
                dim=1,
                domain=rf.Line1D(x1=0, x2=1),
                time_interval=[0.0, 1.0],
                st_type=mode,
                n_hidden=4,
                dtype=xt.dtype,
            )
            for values in (model.features(xt=xt), model.features_derivative(xt=xt, axis=1)):
                a = values.cat(dim=1)
                self.assertEqual(a.shape, (2, 4))
                self.assertTrue(torch.isfinite(a).all())

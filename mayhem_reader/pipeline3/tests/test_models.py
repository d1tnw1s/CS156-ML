"""Checks of the forecasting helpers and the leave one out machinery."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import p3data  # noqa: E402
import p3models as pm  # noqa: E402
from hmm import GaussianHMM  # noqa: E402


class TestForecastHelpers(unittest.TestCase):
    def test_zero_rates_keep_the_lead(self):
        minutes = np.array([0, 1, 2, 3, 4, 4.5]); lead = np.array([0, 100, -200, 300, 500, 600.0])
        path = pm.forecast_path(np.zeros(2), minutes, lead, 3)
        np.testing.assert_allclose(path, [300, 300])

    def test_rates_turn_into_the_right_path(self):
        minutes = np.array([0, 1, 2, 3, 3.5]); lead = np.zeros(5)
        path = pm.forecast_path(np.array([1.0, 2.0]), minutes, lead, 2)  # +1k over 1 min, +2k/min over 0.5 min
        np.testing.assert_allclose(path, [1000, 2000])

    def test_ar_fit_recovers_coefficients(self):
        rng = np.random.default_rng(0)
        seqs = []
        for _ in range(400):
            x = [0.0, 0.0]
            for _ in range(40):
                x.append(-0.3 * x[-1] + 0.2 * x[-2] + rng.normal())
            seqs.append(np.array(x[2:]))
        coef, _, _ = pm.ar_fit(seqs, 2)
        np.testing.assert_allclose(coef, [-0.3, 0.2], atol=0.03)
        p, aic = pm.ar_order(seqs, 4)
        self.assertEqual(p, 2)

    def test_rates_drop_first_minute_and_short_last_step(self):
        minutes = np.array([0, 1, 2, 3, 3.1]); lead = np.array([0, 0, 1000, 500, 600.0])
        np.testing.assert_allclose(p3data.rates(minutes, lead), [1.0, -0.5])


class TestLeaveOneOut(unittest.TestCase):
    def test_versions_agree_when_mayhem_is_drawn_from_the_prior(self):
        prior = GaussianHMM(np.array([0.5, 0.5]), np.array([[0.8, 0.2], [0.3, 0.7]]),
                            np.array([-1.0, 1.0]), np.array([0.5, 0.5]))
        rng = np.random.default_rng(1)
        seqs = []
        for _ in range(12):
            z = [rng.choice(2, p=prior.pi)]
            for _ in range(14):
                z.append(rng.choice(2, p=prior.A[z[-1]]))
            seqs.append(rng.normal(prior.mu[z], np.sqrt(prior.var[z])))
        out, _ = pm.leave_one_out(seqs, prior)
        steps = np.array([len(s) for s in seqs])
        self.assertTrue(all(k in pm.KAPPAS for k in out["kappa"]))
        # the true model is the prior, so learning from 11 games shouldn't beat it by much
        self.assertLess((out["v2"].sum() - out["v1"].sum()) / steps.sum(), 0.05)


if __name__ == "__main__":
    unittest.main()

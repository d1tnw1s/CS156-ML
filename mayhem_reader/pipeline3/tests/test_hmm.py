"""Checks of hmm.py against brute force and the limits of MAP EM."""

import itertools
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hmm import GaussianHMM, fit_best, pad  # noqa: E402


def toy():
    return GaussianHMM(np.array([0.6, 0.4]), np.array([[0.9, 0.1], [0.3, 0.7]]),
                       np.array([-1.0, 2.0]), np.array([0.5, 1.5]))


def sample(m, T, rng):
    z = [rng.choice(m.K, p=m.pi)]
    for _ in range(T - 1):
        z.append(rng.choice(m.K, p=m.A[z[-1]]))
    z = np.array(z)
    return rng.normal(m.mu[z], np.sqrt(m.var[z])), z


def brute(m, x):
    total, best, best_p = 0.0, None, -1
    for path in itertools.product(range(m.K), repeat=len(x)):
        p = m.pi[path[0]]
        for t in range(1, len(x)):
            p *= m.A[path[t - 1], path[t]]
        for t, k in enumerate(path):
            p *= np.exp(-0.5 * (x[t] - m.mu[k]) ** 2 / m.var[k]) / np.sqrt(2 * np.pi * m.var[k])
        total += p
        if p > best_p:
            best, best_p = path, p
    return np.log(total), np.array(best)


class TestInference(unittest.TestCase):
    def test_forward_and_viterbi_match_brute_force(self):
        m, rng = toy(), np.random.default_rng(0)
        for T in (1, 3, 6):
            x, _ = sample(m, T, rng)
            ll, path = brute(m, x)
            self.assertAlmostEqual(m.loglik([x])[0], ll, places=9)
            np.testing.assert_array_equal(m.viterbi(x), path)

    def test_padding_changes_nothing(self):
        m, rng = toy(), np.random.default_rng(1)
        seqs = [sample(m, T, rng)[0] for T in (3, 9, 5)]
        together = m.loglik(seqs)
        alone = [m.loglik([s])[0] for s in seqs]
        np.testing.assert_allclose(together, alone)

    def test_posteriors_sum_to_one(self):
        m, rng = toy(), np.random.default_rng(2)
        X, M = pad([sample(m, T, rng)[0] for T in (4, 7)])
        g, xi, _ = m.posteriors(X, M)
        np.testing.assert_allclose(g.sum(-1)[M], 1.0)
        self.assertAlmostEqual(xi.sum(), M[:, 1:].sum(), places=8)


class TestLearning(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.truth = toy()
        self.seqs = [sample(self.truth, 30, rng)[0] for _ in range(80)]

    def test_em_recovers_parameters_and_never_decreases(self):
        m = fit_best(self.seqs, 2, n_starts=2)
        self.assertTrue(np.all(np.diff(m.history) > -1e-6))
        np.testing.assert_allclose(m.mu, self.truth.mu, atol=0.15)
        np.testing.assert_allclose(m.A, self.truth.A, atol=0.06)

    def test_map_em_never_decreases_the_log_posterior(self):
        prior = toy()
        prior.mu = prior.mu + 0.5
        m = fit_best(self.seqs[:5], 2, n_starts=1, prior=prior, kappa=20.0)
        self.assertTrue(np.all(np.diff(m.history) > -1e-6))

    def test_kappa_limits(self):
        prior = GaussianHMM(np.array([0.5, 0.5]), np.array([[0.6, 0.4], [0.4, 0.6]]),
                            np.array([-3.0, 4.0]), np.array([1.0, 1.0]))
        plain = fit_best(self.seqs, 2, n_starts=1)
        zero = fit_best(self.seqs, 2, n_starts=1, prior=prior, kappa=0.0)
        np.testing.assert_allclose(zero.mu, plain.mu)
        huge = fit_best(self.seqs, 2, n_starts=1, prior=prior, kappa=1e7)
        np.testing.assert_allclose(huge.mu, prior.mu, atol=1e-3)
        np.testing.assert_allclose(huge.A, prior.A, atol=1e-3)
        np.testing.assert_allclose(huge.var, prior.var, rtol=1e-3)

    def test_forecast_converges_to_stationary_mean(self):
        m = toy()
        f = m.forecast_means(np.array([2.0, 2.1, 1.9]), 300)
        self.assertAlmostEqual(f[-1], m.stationary() @ m.mu, places=6)


class TestCovariates(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.truth = toy()
        self.beta = np.array([0.4, -0.25])
        self.seqs, self.covs = [], []
        for _ in range(150):
            c = rng.normal(size=2)
            x, _ = sample(self.truth, 25, rng)
            self.seqs.append(x + c @ self.beta)
            self.covs.append(c)

    def test_recovers_beta_and_never_decreases(self):
        m = fit_best(self.seqs, 2, n_starts=2, covs=self.covs)
        self.assertTrue(np.all(np.diff(m.history) > -1e-6))
        np.testing.assert_allclose(m.beta, self.beta, atol=0.05)
        np.testing.assert_allclose(m.mu, self.truth.mu, atol=0.15)

    def test_zero_covariates_match_the_plain_model(self):
        zeros = [np.zeros(2)] * len(self.seqs)
        a = fit_best(self.seqs, 2, n_starts=1)
        b = fit_best(self.seqs, 2, n_starts=1, covs=zeros)
        np.testing.assert_allclose(a.mu, b.mu, atol=1e-8)
        np.testing.assert_allclose(b.beta, 0.0, atol=1e-12)

    def test_kappa_limits_for_beta(self):
        prior = toy()
        prior.beta = np.array([-1.0, 1.0])
        huge = prior.copy().fit(self.seqs[:20], prior=prior, kappa=1e7, covs=self.covs[:20])
        np.testing.assert_allclose(huge.beta, prior.beta, atol=1e-3)
        m = prior.copy().fit(self.seqs[:20], prior=prior, kappa=30.0, covs=self.covs[:20])
        self.assertTrue(np.all(np.diff(m.history) > -1e-6))

    def test_forecast_adds_the_drift(self):
        m = toy()
        m.beta = np.array([0.5, 0.0])
        x = np.array([0.1, 0.2])
        np.testing.assert_allclose(m.forecast_means(x, 3, cov=np.array([2.0, 7.0])) - 1.0,
                                   toy().forecast_means(x - 1.0, 3))


if __name__ == "__main__":
    unittest.main()

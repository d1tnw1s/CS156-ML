"""Unit tests for Pipeline 2. Run from pipeline2/ with: python -m unittest discover -s tests -v"""
import sys, unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import p2math as M
from photo_augment import photo_like


class CTC(unittest.TestCase):
    P = np.array([[0.2, 0.7, 0.1], [0.5, 0.3, 0.2], [0.1, 0.1, 0.8]])

    def test_forward_matches_brute_force(self):
        brute, paths = M.ctc_brute_force(self.P, [1, 2])
        a = M.ctc_alpha(np.log(self.P), [1, 2])
        self.assertAlmostEqual(brute, float(np.exp(np.logaddexp(a[-1, -1], a[-1, -2]))), places=12)
        self.assertEqual(len(paths), 5)

    def test_repeat_needs_a_blank(self):
        # "11" can't come from "111" or "11-" (they collapse to "1"); it needs 1 - 1
        brute, paths = M.ctc_brute_force(self.P, [1, 1])
        self.assertEqual([p for p, _ in paths], [(1, 0, 1)])
        self.assertAlmostEqual(brute, 0.7 * 0.5 * 0.1)
        self.assertAlmostEqual(np.exp(-M.ctc_loss(np.log(self.P), [1, 1])), brute)

    def test_alpha_beta_agree_at_every_time(self):
        rng = np.random.default_rng(0)
        z = rng.normal(size=(9, 5)); lp = z - np.logaddexp.reduce(z, axis=1, keepdims=True)
        a, b = M.ctc_alpha(lp, [2, 3, 3]), M.ctc_beta(lp, [2, 3, 3])
        ext = M.extend([2, 3, 3])
        for t in range(9):
            # sum_s alpha beta / y_t(l'_s) = p at every t
            tot = np.logaddexp.reduce([a[t, s] + b[t, s] - lp[t, ext[s]] for s in range(len(ext))])
            self.assertAlmostEqual(tot, -M.ctc_loss(lp, [2, 3, 3]), places=9)

    def test_gradient_finite_difference(self):
        rng = np.random.default_rng(1)
        z = rng.normal(size=(6, 4)); lab = [1, 3]
        def f(zz): return M.ctc_loss(zz - np.logaddexp.reduce(zz, axis=1, keepdims=True), lab)
        g = M.ctc_grad_logits(z, lab); eps = 1e-6
        num = np.zeros_like(z)
        for idx in np.ndindex(*z.shape):
            e = np.zeros_like(z); e[idx] = eps
            num[idx] = (f(z + e) - f(z - e)) / (2 * eps)
        self.assertLess(np.abs(num - g).max(), 1e-6)


class SoftmaxAndConvexity(unittest.TestCase):
    def test_grad_is_p_minus_y(self):
        z = np.array([1.0, -2.0, 0.5]); g = M.ce_grad(z, 2)
        self.assertAlmostEqual(g.sum(), 0.0)
        self.assertAlmostEqual(g[2], M.softmax(z)[2] - 1)

    def test_logistic_hessian_is_psd(self):
        rng = np.random.default_rng(2)
        H = M.logistic_hessian(rng.normal(size=(30, 3)), rng.normal(size=(3, 4)))
        self.assertGreater(np.linalg.eigvalsh(H).min(), -1e-10)


class VMF(unittest.TestCase):
    def test_kappa_mle_recovers_truth(self):
        rng = np.random.default_rng(3)
        corr = rng.uniform(-0.2, 0.9, size=(4000, 6)); true_k = 12.0
        p = M.vmf_posterior(corr, true_k)
        y = np.array([rng.choice(6, p=pi) for pi in p])
        self.assertAlmostEqual(M.vmf_kappa_mle(corr, y), true_k, delta=1.5)

    def test_masked_classes_get_zero(self):
        corr = np.array([[0.5, -np.inf, 0.2]])
        self.assertEqual(M.vmf_posterior(corr, 5.0)[0, 1], 0.0)


class Homography(unittest.TestCase):
    def test_dlt_recovers_a_known_homography(self):
        H = np.array([[1.1, 0.05, 30], [-0.03, 0.95, 12], [1e-4, -5e-5, 1]])
        src = np.random.default_rng(4).uniform(0, 2000, size=(20, 2))
        Hh = M.dlt_homography(src, M.project(H, src))
        self.assertLess(np.abs(Hh - H / H[2, 2]).max(), 1e-8)

    def test_ransac_ignores_outliers(self):
        rng = np.random.default_rng(5)
        H = np.array([[0.9, 0.1, 5], [0.0, 1.0, -3], [0, 0, 1]])
        src = rng.uniform(0, 1000, size=(200, 2)); dst = M.project(H, src)
        dst[:60] = rng.uniform(0, 1000, size=(60, 2))
        Hh, inl = M.ransac_homography(src, dst, thresh=2.0, draws=300)
        self.assertTrue(inl[60:].all())
        self.assertLess(np.abs(M.project(Hh, src[60:]) - dst[60:]).max(), 1e-6)

    def test_draws_formula(self):
        self.assertAlmostEqual(M.ransac_draws(0.5), np.log(0.01) / np.log(1 - 0.0625))


class Statistics(unittest.TestCase):
    def test_bootstrap_centers_on_accuracy(self):
        ok = np.r_[np.ones(70), np.zeros(30)]; photo = np.repeat(np.arange(10), 10)
        self.assertAlmostEqual(M.photo_bootstrap(ok, photo, B=3000).mean(), 0.7, delta=0.02)

    def test_power_grows_with_n(self):
        self.assertLess(M.power_formula(40, np.log(2)), M.power_formula(200, np.log(2)))


class Augment(unittest.TestCase):
    def test_shape_and_seed(self):
        img = (np.random.default_rng(6).random((46, 46, 3)) * 255).astype(np.uint8)
        a = photo_like(img, np.random.default_rng(7)); b = photo_like(img, np.random.default_rng(7))
        self.assertEqual(a.shape, img.shape); self.assertEqual(a.dtype, np.uint8)
        self.assertTrue((a == b).all())


class NumberReader(unittest.TestCase):
    def test_collapse_and_format(self):
        from train_crnn import cer, CHARS
        from score_numbers import FORMAT
        self.assertEqual(M.collapse([0, 2, 2, 0, 2, 3, 3, 0]), (2, 2, 3))
        self.assertEqual(cer("12/3/4", "12/3/4"), 0.0)
        self.assertAlmostEqual(cer("12/3/", "12/3/4"), 1 / 6)
        self.assertTrue(FORMAT["kda"].match("12/3/45")); self.assertFalse(FORMAT["kda"].match("12,/3/45"))
        self.assertTrue(FORMAT["gold"].match("16,535")); self.assertFalse(FORMAT["gold"].match("16,535,"))
        self.assertEqual(len(CHARS), 12)


if __name__ == "__main__":
    unittest.main()

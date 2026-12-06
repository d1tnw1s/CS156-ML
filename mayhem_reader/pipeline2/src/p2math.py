"""The math behind Pipeline 2, written out so every result can be checked in code.

1. CTC loss. Forward (alpha) and backward (beta) recursions over the label with blanks,
   the loss, and its gradient with respect to the logits.
2. Softmax cross entropy. Gradient p - y, and the Hessian of logistic regression on fixed
   features, which is positive semidefinite (convex). Fine tuning is not convex, and
   permutation_midpoint_loss shows it on the trained network.
3. von Mises Fisher view of pixel matching. Standardized pixel vectors live on a sphere.
   A vMF likelihood with one shared concentration kappa turns correlations into class
   probabilities, and kappa has a one dimensional maximum likelihood fit.
4. Homography by the direct linear transform (DLT), solved with the SVD, with Hartley
   normalization, plus a minimal RANSAC and the number of draws it needs.
5. Bootstrap by photo. Crops from one photo share its blur and glare, so the resampling
   unit is the photo, not the crop.
6. Power of a logistic regression win model, by simulation and by the normal formula.
"""
from __future__ import annotations
import numpy as np

# ---------------------------------------------------------------- 1. CTC

def extend(label: list[int], blank: int = 0) -> list[int]:
    """l' = blank, l1, blank, l2, ..., blank. Length 2L + 1."""
    out = [blank]
    for c in label:
        out += [c, blank]
    return out

def ctc_alpha(logp: np.ndarray, label: list[int], blank: int = 0) -> np.ndarray:
    """Forward variables in log space. logp is T x K log softmax. Returns T x (2L+1).

    alpha_t(s) = log of the total probability of every path prefix of length t+1 that
    collapses to the first s symbols of l'. The recursion
        alpha_t(s) = (alpha_{t-1}(s) + alpha_{t-1}(s-1) [+ alpha_{t-1}(s-2)]) * y_t(l'_s)
    where the s-2 jump is allowed only when l'_s is not blank and l'_s != l'_{s-2}
    (a repeated character needs a blank between its two copies).
    """
    lp = extend(label, blank); T, S = logp.shape[0], len(lp)
    a = np.full((T, S), -np.inf)
    a[0, 0] = logp[0, lp[0]]
    if S > 1:
        a[0, 1] = logp[0, lp[1]]
    for t in range(1, T):
        for s in range(S):
            terms = [a[t - 1, s]]
            if s >= 1: terms.append(a[t - 1, s - 1])
            if s >= 2 and lp[s] != blank and lp[s] != lp[s - 2]: terms.append(a[t - 1, s - 2])
            a[t, s] = np.logaddexp.reduce(terms) + logp[t, lp[s]]
    return a

def ctc_beta(logp: np.ndarray, label: list[int], blank: int = 0) -> np.ndarray:
    """Backward variables in log space, including y_t(l'_s) at time t (Graves' convention)."""
    lp = extend(label, blank); T, S = logp.shape[0], len(lp)
    b = np.full((T, S), -np.inf)
    b[T - 1, S - 1] = logp[T - 1, lp[S - 1]]
    if S > 1:
        b[T - 1, S - 2] = logp[T - 1, lp[S - 2]]
    for t in range(T - 2, -1, -1):
        for s in range(S):
            terms = [b[t + 1, s]]
            if s + 1 < S: terms.append(b[t + 1, s + 1])
            if s + 2 < S and lp[s] != blank and lp[s] != lp[s + 2]: terms.append(b[t + 1, s + 2])
            b[t, s] = np.logaddexp.reduce(terms) + logp[t, lp[s]]
    return b

def ctc_loss(logp: np.ndarray, label: list[int], blank: int = 0) -> float:
    """-ln p(label | x): the last two cells of alpha (end on the last symbol or a blank)."""
    a = ctc_alpha(logp, label, blank)
    return float(-np.logaddexp(a[-1, -1], a[-1, -2]) if a.shape[1] > 1 else -a[-1, -1])

def ctc_grad_logits(logits: np.ndarray, label: list[int], blank: int = 0) -> np.ndarray:
    """d(-ln p)/d logits_{t,k} = y_t(k) - (1 / (p y_t(k))) * sum_{s: l'_s = k} alpha_t(s) beta_t(s).

    alpha_t(s) beta_t(s) counts y_t(l'_s) twice, hence the division by y_t(k).
    """
    logp = logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)
    a, b = ctc_alpha(logp, label, blank), ctc_beta(logp, label, blank)
    lnp = -ctc_loss(logp, label, blank)
    lp = extend(label, blank)
    T, K = logp.shape
    g = np.exp(logp).copy()
    for k in set(lp):
        idx = [s for s, c in enumerate(lp) if c == k]
        ab = np.logaddexp.reduce(a[:, idx] + b[:, idx], axis=1)          # log sum_s alpha beta
        g[:, k] -= np.exp(ab - logp[:, k] - lnp)
    return g

def collapse(path, blank: int = 0) -> tuple:
    """CTC's many to one map B: merge repeats, then drop blanks."""
    out, prev = [], None
    for k in path:
        if k != prev and k != blank:
            out.append(k)
        prev = k
    return tuple(out)

def ctc_brute_force(probs: np.ndarray, label: list[int], blank: int = 0) -> tuple[float, list]:
    """Sum over all K^T paths. Only for tiny examples, to check the recursion."""
    import itertools
    T, K = probs.shape
    total, hits = 0.0, []
    for path in itertools.product(range(K), repeat=T):
        if collapse(path, blank) == tuple(label):
            p = float(np.prod([probs[t, k] for t, k in enumerate(path)]))
            total += p; hits.append((path, p))
    return total, hits

# ---------------------------------------------------------------- 2. softmax cross entropy

def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)

def ce_loss(z: np.ndarray, y: int) -> float:
    return float(-(z[y] - np.logaddexp.reduce(z)))

def ce_grad(z: np.ndarray, y: int) -> np.ndarray:
    """d/dz [-log softmax(z)_y] = p - e_y."""
    g = softmax(z); g[y] -= 1.0
    return g

def logistic_hessian(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Hessian of the mean multinomial logistic loss in vec(W), W is d x K.

    H = (1/n) sum_i (diag(p_i) - p_i p_i^T) kron (x_i x_i^T). Each factor is PSD, and a
    Kronecker product of PSD matrices is PSD, so the loss is convex in W.
    """
    n, d = X.shape; K = W.shape[1]
    P = softmax(X @ W)
    H = np.zeros((d * K, d * K))
    for x, p in zip(X, P):
        H += np.kron(np.diag(p) - np.outer(p, p), np.outer(x, x))
    return H / n

# ---------------------------------------------------------------- 3. von Mises Fisher

def vmf_posterior(corr: np.ndarray, kappa: float) -> np.ndarray:
    """p(c | x) = exp(kappa mu_c^T x) / sum_c' exp(kappa mu_c'^T x), uniform prior, shared kappa.

    corr holds mu_c^T x (masked classes as -inf). The normalizer C_d(kappa) cancels
    because every class shares kappa.
    """
    z = kappa * corr
    z = z - np.nanmax(np.where(np.isfinite(z), z, np.nan), axis=1, keepdims=True)
    e = np.where(np.isfinite(z), np.exp(z), 0.0)
    return e / e.sum(axis=1, keepdims=True)

def vmf_kappa_mle(corr: np.ndarray, y: np.ndarray, lo=1.0, hi=500.0, iters=60) -> float:
    """Maximum likelihood kappa for p(y | x) above.

    d/dkappa sum_i log p(y_i | x_i) = sum_i (mu_{y_i}^T x_i - E_{p(c|x_i)}[mu_c^T x_i]).
    The second derivative is minus a variance, so the log likelihood is concave in kappa
    and the root of the first derivative (moment matching) is the maximum. Bisection.
    """
    def score(k):
        P = vmf_posterior(corr, k)
        c = np.where(np.isfinite(corr), corr, 0.0)
        return float((c[np.arange(len(y)), y] - (P * c).sum(1)).sum())
    for _ in range(iters):
        mid = np.sqrt(lo * hi)
        if score(mid) > 0: lo = mid
        else: hi = mid
    return float(np.sqrt(lo * hi))

# ---------------------------------------------------------------- 4. homography

def _normalize(pts: np.ndarray):
    """Hartley normalization: centroid to the origin, mean distance sqrt(2)."""
    c = pts.mean(0); d = np.sqrt(((pts - c) ** 2).sum(1)).mean()
    s = np.sqrt(2) / d
    T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
    return (np.c_[pts, np.ones(len(pts))] @ T.T)[:, :2], T

def dlt_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """H with dst ~ H src, from n >= 4 correspondences.

    Each pair (x, y) -> (u, v) gives two linear equations in the 9 entries h of H:
        [-x, -y, -1, 0, 0, 0, u x, u y, u] h = 0
        [0, 0, 0, -x, -y, -1, v x, v y, v] h = 0
    Stack them into A h = 0. With ||h|| = 1 the least squares solution minimizes ||A h||,
    which is the right singular vector of A with the smallest singular value.
    """
    s, Ts = _normalize(src); d, Td = _normalize(dst)
    A = []
    for (x, y), (u, v) in zip(s, d):
        A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, Vt = np.linalg.svd(np.asarray(A))
    Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts
    return H / H[2, 2]

def project(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    q = np.c_[pts, np.ones(len(pts))] @ H.T
    return q[:, :2] / q[:, 2:3]

def ransac_draws(inlier_ratio: float, sample: int = 4, confidence: float = 0.99) -> float:
    """Draws N so that P(at least one all inlier sample) >= confidence.

    One sample of 4 is all inliers with probability w^4, so N failures in a row happen
    with probability (1 - w^4)^N. Setting that to 1 - confidence gives
    N = log(1 - confidence) / log(1 - w^4).
    """
    return float(np.log(1 - confidence) / np.log(1 - inlier_ratio ** sample))

def ransac_homography(src, dst, thresh=4.0, draws=2000, seed=0):
    rng = np.random.default_rng(seed); best = (None, np.zeros(len(src), bool))
    for _ in range(draws):
        i = rng.choice(len(src), 4, replace=False)
        try:
            H = dlt_homography(src[i], dst[i])
        except np.linalg.LinAlgError:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):   # degenerate samples send points to infinity
            err = np.linalg.norm(project(H, src) - dst, axis=1)
        inl = np.nan_to_num(err, nan=np.inf) < thresh
        if inl.sum() > best[1].sum():
            best = (H, inl)
    H = dlt_homography(src[best[1]], dst[best[1]])     # refit on every inlier
    return H, best[1]

# ---------------------------------------------------------------- 5. bootstrap by photo

def photo_bootstrap(correct: np.ndarray, photo: np.ndarray, B: int = 2000, seed: int = 0) -> np.ndarray:
    """Accuracy under B resamples of whole photos (the cluster bootstrap)."""
    rng = np.random.default_rng(seed)
    ids, inv = np.unique(photo, return_inverse=True)
    k = np.bincount(inv, weights=correct.astype(float)); n = np.bincount(inv)
    out = np.empty(B)
    for b in range(B):
        draw = rng.integers(0, len(ids), len(ids))
        out[b] = k[draw].sum() / n[draw].sum()
    return out

def design_effect(correct: np.ndarray, photo: np.ndarray) -> tuple[float, float]:
    """Intraclass correlation rho (one way ANOVA estimator) and 1 + (m - 1) rho."""
    ids, inv = np.unique(photo, return_inverse=True)
    y = correct.astype(float); g = len(ids); n = len(y); m = n / g
    means = np.bincount(inv, weights=y) / np.bincount(inv)
    msb = (np.bincount(inv) * (means - y.mean()) ** 2).sum() / (g - 1)
    msw = ((y - means[inv]) ** 2).sum() / (n - g)
    rho = (msb - msw) / (msb + (m - 1) * msw)
    return float(rho), float(1 + (m - 1) * rho)

# ---------------------------------------------------------------- 6. power

def power_formula(n: int, beta: float, p: float = 0.5, alpha: float = 0.05) -> float:
    """Wald test power for one standardized predictor in logistic regression.

    Fisher information for beta near 0 is n p (1 - p), so se = 1 / sqrt(n p (1 - p)) and
    power = Phi(|beta| / se - z_{1 - alpha/2}).
    """
    from scipy.stats import norm
    se = 1 / np.sqrt(n * p * (1 - p))
    return float(norm.cdf(abs(beta) / se - norm.ppf(1 - alpha / 2)))

def power_sim(n: int, beta: float, k_noise: int = 0, sims: int = 400, seed: int = 0) -> float:
    """Share of simulated studies where the Wald test finds the effect (one real predictor
    plus k_noise useless ones)."""
    import statsmodels.api as sm
    rng = np.random.default_rng(seed); hits = 0
    for _ in range(sims):
        X = rng.normal(size=(n, 1 + k_noise))
        y = rng.random(n) < 1 / (1 + np.exp(-beta * X[:, 0]))
        try:
            r = sm.Logit(y.astype(float), sm.add_constant(X)).fit(disp=0)
            hits += r.pvalues[1] < 0.05
        except Exception:
            pass
    return hits / sims

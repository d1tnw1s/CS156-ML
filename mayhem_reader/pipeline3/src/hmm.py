"""A one dimensional Gaussian hidden Markov model, fitted by EM or MAP EM.

Model. Hidden states z_t in {1..K}, observations x_t in R.
    z_1 ~ pi,  z_t | z_{t-1} = i ~ A[i, :],  x_t | z_t = k ~ N(mu_k, var_k)

Fitting. EM with the forward backward algorithm. Sequences of different
lengths are padded and run together, so each EM step is a handful of numpy
operations whatever the number of games.

MAP EM. A prior fit (pi0, A0, mu0, var0), here the ARAM model, enters as
conjugate priors with one strength kappa:
    pi    ~ Dirichlet(kappa * pi0 + 1)
    A[i]  ~ Dirichlet(kappa * A0[i] + 1)
    mu_k | var_k ~ N(mu0_k, var_k / kappa)
    var_k ~ InvGamma(a, b),  a = (kappa - 3) / 2,  b = kappa * var0_k / 2
With these choices the M step reads like kappa extra observations per state
drawn from the prior model:
    A[i, j] = (xi_ij + kappa A0_ij) / (sum_j xi_ij + kappa)
    mu_k    = (sum_t g_tk x_t + kappa mu0_k) / (n_k + kappa)
    var_k   = (sum_t g_tk (x_t - mu_k)^2 + kappa (var0_k + (mu_k - mu0_k)^2)) / (n_k + kappa)
kappa = 0 gives plain EM. As kappa grows the fit tends to the prior model.

Covariates. Each sequence n can carry a vector c_n (here blue's class counts
minus red's). The emission mean becomes mu_k + beta . c_n, a drift that holds
in every state. Given the posteriors, mu and beta solve one weighted least
squares problem with weights g_tk / var_k. The prior on beta is
    beta ~ N(beta0, s0^2 / kappa),  s0^2 = mean of the prior variances,
so it too reads as kappa pretend minutes. Updating (mu, beta) and then var
given the new means is an ECM step, which still never lowers the objective.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

LOG2PI = np.log(2 * np.pi)


def pad(seqs: list[np.ndarray]):
    """Stack sequences into an (N, T) array with a mask of real entries."""
    T = max(len(s) for s in seqs)
    X = np.zeros((len(seqs), T))
    M = np.zeros((len(seqs), T), bool)
    for n, s in enumerate(seqs):
        X[n, : len(s)] = s
        M[n, : len(s)] = True
    return X, M


def logsumexp(a, axis):
    m = a.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True))).squeeze(axis)


@dataclass
class GaussianHMM:
    pi: np.ndarray
    A: np.ndarray
    mu: np.ndarray
    var: np.ndarray
    beta: np.ndarray | None = None
    history: list = field(default_factory=list)

    @property
    def K(self) -> int:
        return len(self.mu)

    def copy(self) -> "GaussianHMM":
        return GaussianHMM(self.pi.copy(), self.A.copy(), self.mu.copy(), self.var.copy(),
                           None if self.beta is None else self.beta.copy())

    def offsets(self, covs, n: int) -> np.ndarray:
        """beta . c_n for each sequence (zeros without covariates)."""
        if self.beta is None or covs is None:
            return np.zeros(n)
        return np.asarray(covs, float) @ self.beta

    def residuals(self, seqs, covs=None):
        X, M = pad(seqs)
        return X - self.offsets(covs, len(seqs))[:, None], M

    # ---------- inference ----------
    def log_b(self, X):
        """log N(x | mu_k, var_k) for every entry, shape (N, T, K)."""
        return -0.5 * (LOG2PI + np.log(self.var) + (X[..., None] - self.mu) ** 2 / self.var)

    def forward(self, X, M):
        """log alpha (N, T, K) and log p(x_1:T) per sequence (N,)."""
        N, T = X.shape
        lb, lA = self.log_b(X), np.log(self.A)
        la = np.empty((N, T, self.K))
        la[:, 0] = np.log(self.pi) + lb[:, 0]
        for t in range(1, T):
            step = logsumexp(la[:, t - 1, :, None] + lA, axis=1) + lb[:, t]
            la[:, t] = np.where(M[:, t, None], step, la[:, t - 1])  # padding carries alpha forward
        return la, logsumexp(la[:, -1], axis=1)

    def backward(self, X, M):
        N, T = X.shape
        lb, lA = self.log_b(X), np.log(self.A)
        lbeta = np.zeros((N, T, self.K))
        for t in range(T - 2, -1, -1):
            step = logsumexp(lA + lb[:, t + 1, None, :] + lbeta[:, t + 1, None, :], axis=2)
            lbeta[:, t] = np.where(M[:, t + 1, None], step, 0.0)
        return lbeta

    def loglik(self, seqs, covs=None) -> np.ndarray:
        R, M = self.residuals(seqs, covs)
        return self.forward(R, M)[1]

    def posteriors(self, X, M):
        la, ll = self.forward(X, M)
        lbeta = self.backward(X, M)
        g = np.exp(la + lbeta - ll[:, None, None]) * M[..., None]
        lb, lA = self.log_b(X), np.log(self.A)
        lxi = (la[:, :-1, :, None] + lA + lb[:, 1:, None, :] + lbeta[:, 1:, None, :] - ll[:, None, None, None])
        xi = (np.exp(lxi) * M[:, 1:, None, None]).sum(axis=(0, 1))
        return g, xi, ll

    def viterbi(self, x: np.ndarray, cov=None) -> np.ndarray:
        x = x - (0.0 if cov is None or self.beta is None else float(np.dot(cov, self.beta)))
        lb = self.log_b(x[None])[0]
        lA = np.log(self.A)
        T = len(x)
        d = np.log(self.pi) + lb[0]
        back = np.zeros((T, self.K), int)
        for t in range(1, T):
            s = d[:, None] + lA
            back[t] = s.argmax(0)
            d = s.max(0) + lb[t]
        path = [int(d.argmax())]
        for t in range(T - 1, 0, -1):
            path.append(int(back[t, path[-1]]))
        return np.array(path[::-1])

    def filter_last(self, x: np.ndarray, cov=None) -> np.ndarray:
        """p(z_T | x_1:T) for one sequence."""
        off = 0.0 if cov is None or self.beta is None else float(np.dot(cov, self.beta))
        la, ll = self.forward((x - off)[None], np.ones((1, len(x)), bool))
        return np.exp(la[0, -1] - ll[0])

    def forecast_means(self, x: np.ndarray, steps: int, cov=None) -> np.ndarray:
        """E[x_{T+h} | x_1:T] for h = 1..steps."""
        off = 0.0 if cov is None or self.beta is None else float(np.dot(cov, self.beta))
        p = self.filter_last(x, cov)
        out = []
        for _ in range(steps):
            p = p @ self.A
            out.append(p @ self.mu + off)
        return np.array(out)

    # ---------- learning ----------
    def log_prior(self, prior: "GaussianHMM | None", kappa: float) -> float:
        """Log prior density up to a constant (0 when kappa = 0)."""
        if prior is None or kappa == 0:
            return 0.0
        lp = (kappa * prior.pi * np.log(self.pi)).sum() + (kappa * prior.A * np.log(self.A)).sum()
        a, b = (kappa - 3) / 2, kappa * prior.var / 2
        lp += (-0.5 * np.log(self.var) - kappa * (self.mu - prior.mu) ** 2 / (2 * self.var)
               - (a + 1) * np.log(self.var) - b / self.var).sum()
        if self.beta is not None and prior.beta is not None:
            lp -= kappa * ((self.beta - prior.beta) ** 2).sum() / (2 * prior.var.mean())
        return float(lp)

    def fit(self, seqs, prior: "GaussianHMM | None" = None, kappa: float = 0.0, covs=None,
            n_iter: int = 200, tol: float = 1e-6, min_var: float = 1e-4) -> "GaussianHMM":
        X, M = pad(seqs)
        C = None
        if covs is not None:
            C = np.asarray(covs, float)
            if self.beta is None:
                self.beta = np.zeros(C.shape[1]) if prior is None or prior.beta is None else prior.beta.copy()
        k0 = kappa if prior is not None else 0.0
        p0 = prior if prior is not None else self
        b0 = None
        if C is not None:
            b0 = prior.beta if (prior is not None and prior.beta is not None) else np.zeros(C.shape[1])
        self.history = []
        for _ in range(n_iter):
            R = X - (0.0 if C is None else (C @ self.beta)[:, None])
            g, xi, ll = self.posteriors(R, M)
            self.history.append(float(ll.sum()) + self.log_prior(prior, kappa))
            self.pi = (g[:, 0].sum(0) + k0 * p0.pi) / (g[:, 0].sum() + k0)
            self.A = (xi + k0 * p0.A) / (xi.sum(1, keepdims=True) + k0)
            if C is None:
                n = g.sum(axis=(0, 1))
                sx = (g * X[..., None]).sum(axis=(0, 1))
                self.mu = (sx + k0 * p0.mu) / (n + k0)
                resid = X[..., None] - self.mu
            else:
                self.mu, self.beta = self._solve_mean(X, C, g, k0, p0, b0)
                resid = X[..., None] - self.mu - (C @ self.beta)[:, None, None]
            ss = (g * resid ** 2).sum(axis=(0, 1))
            n = g.sum(axis=(0, 1))
            self.var = (ss + k0 * (p0.var + (self.mu - p0.mu) ** 2)) / (n + k0)
            self.var = np.maximum(self.var, min_var)
            self.pi = np.maximum(self.pi, 1e-12); self.pi /= self.pi.sum()
            self.A = np.maximum(self.A, 1e-12); self.A /= self.A.sum(1, keepdims=True)
            if len(self.history) > 1 and abs(self.history[-1] - self.history[-2]) < tol * abs(self.history[-2]):
                break
        self.sort()
        return self

    def _solve_mean(self, X, C, g, k0, p0, b0):
        """Joint weighted least squares for mu (K) and beta (P), with the prior terms."""
        K, P = self.K, C.shape[1]
        w = g / self.var                                  # (N, T, K), zero on padding
        wk = w.sum(axis=1)                                # (N, K)
        A = np.zeros((K + P, K + P))
        rhs = np.zeros(K + P)
        A[:K, :K] = np.diag(wk.sum(0) + k0 / self.var)
        A[:K, K:] = wk.T @ C
        A[K:, :K] = A[:K, K:].T
        s0 = p0.var.mean()
        A[K:, K:] = (C * wk.sum(1)[:, None]).T @ C + (k0 / s0) * np.eye(P)
        wx = (w * X[..., None]).sum(axis=1)               # (N, K)
        rhs[:K] = wx.sum(0) + k0 * p0.mu / self.var
        rhs[K:] = C.T @ wx.sum(1) + (k0 / s0) * b0
        sol = np.linalg.lstsq(A, rhs, rcond=None)[0]  # minimum norm if a covariate never varies
        return sol[:K], sol[K:]

    def sort(self) -> None:
        """Order states by mean so state labels are comparable across fits."""
        o = np.argsort(self.mu)
        self.pi, self.mu, self.var = self.pi[o], self.mu[o], self.var[o]
        self.A = self.A[np.ix_(o, o)]

    def n_params(self) -> int:
        K = self.K
        return (K - 1) + K * (K - 1) + 2 * K + (0 if self.beta is None else len(self.beta))

    def stationary(self) -> np.ndarray:
        w, v = np.linalg.eig(self.A.T)
        p = np.real(v[:, np.argmin(np.abs(w - 1))])
        return p / p.sum()

    def dwell_minutes(self) -> np.ndarray:
        """Expected stay in each state, 1 / (1 - A_kk) steps."""
        return 1 / (1 - np.diag(self.A))


def init_quantiles(seqs, K: int, rng: np.random.Generator, jitter: float = 0.0) -> GaussianHMM:
    """Start means at quantiles of the data, a sticky A and the overall variance."""
    x = np.concatenate(seqs)
    q = np.quantile(x, (np.arange(K) + 0.5) / K)
    mu = q + jitter * x.std() * rng.standard_normal(K)
    A = np.full((K, K), 0.2 / max(K - 1, 1))
    np.fill_diagonal(A, 0.8)
    if K == 1:
        A = np.ones((1, 1))
    return GaussianHMM(np.full(K, 1 / K), A, np.sort(mu), np.full(K, x.var() / K))


def fit_best(seqs, K: int, n_starts: int = 5, seed: int = 156, **kw) -> GaussianHMM:
    """Best of several EM starts (quantile means, then jittered). kw goes to fit()."""
    rng = np.random.default_rng(seed)
    best = None
    for s in range(n_starts):
        m = init_quantiles(seqs, K, rng, jitter=0.0 if s == 0 else 0.3).fit(seqs, **kw)
        if best is None or m.history[-1] > best.history[-1]:
            best = m
    return best

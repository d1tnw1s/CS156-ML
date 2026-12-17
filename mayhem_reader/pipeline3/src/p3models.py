"""The three HMM versions and the forecasting comparison.

Version 1, ARAM only: the HMM fitted on 3,000 regular ARAM games, unchanged.
Version 2, Mayhem only: plain EM on the Mayhem training games.
Version 3, ARAM prior + Mayhem update: MAP EM with the ARAM fit as the prior
and strength kappa, chosen by cross validation inside the training games.

Each version comes with and without champion classes. With classes, every
game carries c = blue's class counts minus red's, and the emission mean is
mu_k + beta . c.

All Mayhem scores are leave one game out: each game is scored by models that
never saw it.
"""

from __future__ import annotations

import numpy as np

from hmm import GaussianHMM, fit_best, pad
from p3data import both_sides, both_sides_covs

KAPPAS = [0, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 3000, 1e4, 1e5]


def _sides(seqs, covs):
    return both_sides(seqs), (None if covs is None else both_sides_covs(np.asarray(covs)))


def fit_aram(seqs, K: int, n_starts: int = 4, covs=None, start: GaussianHMM | None = None) -> GaussianHMM:
    """ARAM fit. With covs and a no-class start model, the class model starts from it."""
    S, C = _sides(seqs, covs)
    if start is not None:
        return start.copy().fit(S, covs=C)
    return fit_best(S, K, n_starts=n_starts, covs=C)


def fit_mayhem(train, prior: GaussianHMM, kappa: float, covs=None) -> GaussianHMM:
    """EM (kappa = 0) or MAP EM from the ARAM fit, started at the ARAM fit."""
    S, C = _sides(train, covs)
    return prior.copy().fit(S, prior=prior, kappa=kappa, covs=C)


def _take(covs, idx):
    return None if covs is None else np.asarray(covs)[list(idx)]


def choose_kappa(train, prior: GaussianHMM, folds: int = 5, seed: int = 0, covs=None) -> tuple[float, np.ndarray]:
    """kappa with the best held out log likelihood over inner folds of the training games."""
    idx = np.random.default_rng(seed).permutation(len(train))
    parts = np.array_split(idx, folds)
    scores = np.zeros(len(KAPPAS))
    for part in parts:
        rest_idx = [i for i in idx if i not in set(part)]
        held, rest = [train[i] for i in part], [train[i] for i in rest_idx]
        for j, k in enumerate(KAPPAS):
            m = fit_mayhem(rest, prior, k, _take(covs, rest_idx))
            scores[j] += m.loglik(held, _take(covs, part)).sum()
    return KAPPAS[int(np.argmax(scores))], scores


def leave_one_out(seqs, prior: GaussianHMM, covs=None):
    """Held out log likelihood of each Mayhem game under the three versions."""
    n = len(seqs)
    out = {"v1": np.zeros(n), "v2": np.zeros(n), "v3": np.zeros(n), "kappa": np.zeros(n)}
    models = []
    for i in range(n):
        tr_idx = [j for j in range(n) if j != i]
        train, ctr, cte = [seqs[j] for j in tr_idx], _take(covs, tr_idx), _take(covs, [i])
        v2 = fit_mayhem(train, prior, 0.0, ctr)
        kappa, _ = choose_kappa(train, prior, seed=i, covs=ctr)
        v3 = fit_mayhem(train, prior, kappa, ctr)
        out["v1"][i] = prior.loglik([seqs[i]], cte)[0]
        out["v2"][i] = v2.loglik([seqs[i]], cte)[0]
        out["v3"][i] = v3.loglik([seqs[i]], cte)[0]
        out["kappa"][i] = kappa
        models.append({"v1": prior, "v2": v2, "v3": v3})
    return out, models


def kappa_curve(seqs, prior: GaussianHMM, covs=None) -> np.ndarray:
    """Leave one out log likelihood for every kappa on the grid (for the plot, not for choosing)."""
    curve = np.zeros(len(KAPPAS))
    n = len(seqs)
    for i in range(n):
        tr_idx = [j for j in range(n) if j != i]
        for j, k in enumerate(KAPPAS):
            m = fit_mayhem([seqs[t] for t in tr_idx], prior, k, _take(covs, tr_idx))
            curve[j] += m.loglik([seqs[i]], _take(covs, [i]))[0]
    return curve


def class_effect_bootstrap(model: GaussianHMM, seqs, covs, B: int = 1000, seed: int = 156) -> np.ndarray:
    """Bootstrap beta over whole games, holding the state posteriors fixed.

    Each draw resamples games (a game's two orientations stay together) and
    redoes the M step's least squares for (mu, beta). Within game correlation
    is kept, the uncertainty in the posteriors is not.
    """
    S, C = _sides(seqs, covs)
    X, M = pad(S)
    R = X - (C @ model.beta)[:, None]
    g, _, _ = model.posteriors(R, M)
    n = len(seqs)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        idx = np.r_[idx, idx + n]
        _, b = model._solve_mean(X[idx], C[idx], g[idx], 0.0, model, np.zeros(C.shape[1]))
        draws.append(b)
    return np.array(draws)


def bootstrap_diff(a: np.ndarray, b: np.ndarray, steps: np.ndarray, n: int = 10000, seed: int = 156):
    """Per minute log likelihood difference a - b with a 95% interval, resampling whole games."""
    rng = np.random.default_rng(seed)
    point = (a.sum() - b.sum()) / steps.sum()
    draws = rng.integers(0, len(a), size=(n, len(a)))
    boot = (a[draws].sum(1) - b[draws].sum(1)) / steps[draws].sum(1)
    return point, np.quantile(boot, [0.025, 0.975]), float((boot <= 0).mean())


# ---------- forecasting ----------

def cut_index(n_points: int) -> int:
    """Index of the last known curve point: two thirds of the way through."""
    return int(round(2 * (n_points - 1) / 3))


def forecast_path(rate_forecast: np.ndarray, minutes: np.ndarray, lead: np.ndarray, c: int) -> np.ndarray:
    """Turn forecast rates for steps c+1.. into a lead path, using the known time grid."""
    dt = np.diff(minutes)[c:]
    r = np.zeros(len(dt))
    r[: min(len(rate_forecast), len(dt))] = rate_forecast[: len(dt)]
    if len(rate_forecast) < len(dt):  # a dropped short last step continues at the last forecast rate
        r[len(rate_forecast):] = rate_forecast[-1] if len(rate_forecast) else 0.0
    return lead[c] + 1000 * np.cumsum(r * dt)


def ar_fit(seqs, p: int, start: int | None = None):
    """Pooled least squares AR(p) on per minute changes, no intercept: ARIMA(p,1,0) on the lead.

    start fixes the first target index so different orders are fitted on the
    same rows, which AIC needs to be comparable."""
    start = p if start is None else start
    rows, ys = [], []
    for s in seqs:
        for t in range(start, len(s)):
            rows.append(s[t - p:t][::-1])
            ys.append(s[t])
    Xd, y = np.array(rows), np.array(ys)
    coef, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    resid = y - Xd @ coef
    return coef, float(resid.var()), len(y)


def ar_order(seqs, max_p: int = 6):
    """AIC for p = 1..max_p, every order scored on the same rows."""
    aic = {}
    for p in range(1, max_p + 1):
        _, var, n = ar_fit(seqs, p, start=max_p)
        aic[p] = n * np.log(var) + 2 * p
    return min(aic, key=aic.get), aic


def ar_forecast(coef: np.ndarray, history: np.ndarray, steps: int) -> np.ndarray:
    h = list(np.r_[np.zeros(len(coef)), history])
    out = []
    for _ in range(steps):
        nxt = float(np.dot(coef, h[::-1][: len(coef)]))
        out.append(nxt)
        h.append(nxt)
    return np.array(out)

"""A small LSTM that forecasts the next per minute change in gold lead.

One LSTM layer (32 units) reads the changes so far plus the minute number,
and a linear head predicts the next change. Trained with squared error on
ARAM games from both sides, then used recursively: each forecast is fed back
in as the next input. Written in plain JAX with optax.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax

from hmm import pad

H = 32


def init(key, n_in: int = 2, h: int = H):
    k1, k2 = jax.random.split(key)
    s = 1 / np.sqrt(h)
    return {"W": jax.random.uniform(k1, (n_in + h, 4 * h), minval=-s, maxval=s),
            "b": jnp.zeros(4 * h).at[h:2 * h].set(1.0),  # forget gate starts open
            "Wo": jax.random.uniform(k2, (h, 1), minval=-s, maxval=s), "bo": jnp.zeros(1)}


def cell(p, carry, x):
    h, c = carry
    z = jnp.concatenate([x, h], -1) @ p["W"] + p["b"]
    i, f, g, o = jnp.split(z, 4, -1)
    c = jax.nn.sigmoid(f) * c + jax.nn.sigmoid(i) * jnp.tanh(g)
    h = jax.nn.sigmoid(o) * jnp.tanh(c)
    return (h, c), h


def features(X):
    """(N, T) changes -> (N, T, 2) inputs: change and minute / 30 (minute 2 is index 0)."""
    t = (jnp.arange(X.shape[1]) + 2) / 30.0
    return jnp.stack([X, jnp.broadcast_to(t, X.shape)], -1)


def predict_next(p, X):
    """Prediction of x_{t+1} after reading x_1..x_t, shape (N, T)."""
    N = X.shape[0]
    h0 = (jnp.zeros((N, H)), jnp.zeros((N, H)))
    _, hs = jax.lax.scan(lambda c, x: cell(p, c, x), h0, jnp.swapaxes(features(X), 0, 1))
    return (jnp.swapaxes(hs, 0, 1) @ p["Wo"] + p["bo"])[..., 0]


def loss(p, X, M):
    pred = predict_next(p, X)[:, :-1]
    m = M[:, 1:]
    return ((pred - X[:, 1:]) ** 2 * m).sum() / m.sum()


def train(seqs, epochs: int = 25, batch: int = 256, lr: float = 3e-3, seed: int = 156, verbose=False):
    X, M = pad(seqs)
    X, M = jnp.asarray(X), jnp.asarray(M, dtype=jnp.float32)
    p = init(jax.random.PRNGKey(seed))
    opt = optax.adam(lr)
    state = opt.init(p)

    @jax.jit
    def step(p, state, xb, mb):
        l, g = jax.value_and_grad(loss)(p, xb, mb)
        upd, state = opt.update(g, state)
        return optax.apply_updates(p, upd), state, l

    rng = np.random.default_rng(seed)
    hist = []
    for ep in range(epochs):
        order = rng.permutation(len(seqs))
        ls = []
        for k in range(0, len(order) - batch + 1, batch):
            b = order[k:k + batch]
            p, state, l = step(p, state, X[b], M[b])
            ls.append(float(l))
        hist.append(float(np.mean(ls)))
        if verbose:
            print(ep, round(hist[-1], 4))
    return p, hist


def forecast(p, history: np.ndarray, steps: int) -> np.ndarray:
    """Feed the history, then feed back each forecast."""
    h = list(history)
    out = []
    for _ in range(steps):
        nxt = float(predict_next(p, jnp.asarray([h]))[0, -1])
        out.append(nxt)
        h.append(nxt)
    return np.array(out)

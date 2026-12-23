"""MLP classifier from scratch in NumPy (no scikit-learn / torch)."""
from __future__ import annotations
import numpy as np


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class MLPClassifier:
    """Standardise -> 64 -> 32 ReLU (dropout in training) -> sigmoid.
    Adam optimiser, class-weighted binary cross-entropy, L2 decay."""

    def __init__(self, hidden=(64, 32), lr=3e-3, epochs=140, batch=64,
                 l2=1e-4, dropout=0.10, seed=7):
        self.hidden, self.lr, self.epochs = hidden, lr, epochs
        self.batch, self.l2, self.dropout, self.seed = batch, l2, dropout, seed
        self.history = []

    def _init(self, d):
        rng = np.random.default_rng(self.seed)
        dims = [d, *self.hidden, 1]
        self.W = [rng.normal(0, np.sqrt(2 / dims[i]), (dims[i], dims[i + 1]))
                  for i in range(len(dims) - 1)]
        self.b = [np.zeros(dims[i + 1]) for i in range(len(dims) - 1)]
        self.rng = rng

    def _forward(self, X, train=False):
        a, acts, masks = X, [X], []
        for i in range(len(self.W) - 1):
            a = np.maximum(0, a @ self.W[i] + self.b[i])
            if train and self.dropout:
                m = (self.rng.random(a.shape) >= self.dropout) / (1 - self.dropout)
                a = a * m; masks.append(m)
            else:
                masks.append(None)
            acts.append(a)
        p = _sigmoid(a @ self.W[-1] + self.b[-1]).ravel()
        return p, acts, masks

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-9
        Xs = (X - self.mu_) / self.sd_
        self._init(X.shape[1])
        pos = max(y.sum(), 1); neg = max(len(y) - y.sum(), 1)
        w = np.where(y == 1, len(y) / (2 * pos), len(y) / (2 * neg))
        mW = [np.zeros_like(v) for v in self.W]; vW = [np.zeros_like(v) for v in self.W]
        mb = [np.zeros_like(v) for v in self.b]; vb = [np.zeros_like(v) for v in self.b]
        step = 0
        for epoch in range(self.epochs):
            idx = self.rng.permutation(len(y))
            for s in range(0, len(y), self.batch):
                bidx = idx[s:s + self.batch]
                xb, yb, wb = Xs[bidx], y[bidx], w[bidx]
                p, acts, masks = self._forward(xb, train=True)
                dz = ((p - yb) * wb / wb.sum())[:, None]
                grads_W, grads_b = [None] * len(self.W), [None] * len(self.b)
                for i in reversed(range(len(self.W))):
                    grads_W[i] = acts[i].T @ dz + self.l2 * self.W[i]
                    grads_b[i] = dz.sum(0)
                    if i > 0:
                        da = dz @ self.W[i].T
                        if masks[i - 1] is not None:
                            da = da * masks[i - 1]
                        dz = da * (acts[i] > 0)
                step += 1
                for i in range(len(self.W)):
                    for params, grads, m, v in ((self.W, grads_W, mW, vW),
                                                (self.b, grads_b, mb, vb)):
                        m[i] = 0.9 * m[i] + 0.1 * grads[i]
                        v[i] = 0.999 * v[i] + 0.001 * grads[i] ** 2
                        mh = m[i] / (1 - 0.9 ** step); vh = v[i] / (1 - 0.999 ** step)
                        params[i] -= self.lr * mh / (np.sqrt(vh) + 1e-8)
            if epoch % 20 == 0 or epoch == self.epochs - 1:
                p = self.predict_proba(X)
                eps = 1e-9
                loss = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
                self.history.append({"epoch": epoch, "train_bce": float(loss)})
        return self

    def predict_proba(self, X):
        Xs = (np.asarray(X, float) - self.mu_) / self.sd_
        return self._forward(Xs)[0]

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


def threshold_rule_scores(sessions):
    """Baseline: alarm score from median inter-key interval alone.
    Score = -log(median IKI); a fixed 50 ms rule is score >= -log(50)."""
    out = []
    for s in sessions:
        iki = s.iki_ms[1:] if len(s.iki_ms) > 1 else s.iki_ms
        out.append(-np.log(np.median(iki) + 1.0))
    return np.array(out)

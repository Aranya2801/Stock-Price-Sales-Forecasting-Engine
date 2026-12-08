"""Forecast combination.

Each method sets weights at origin i using only forecasts whose targets were
already realised at i (target <= i). For h = 21 that means the most recent
error a combiner can learn from is three weeks old, which matters more than I
expected (see the README).

Errors are measured relative to each series' volatility scale, so a weight is
about relative skill, not about which stock happens to be more volatile.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import nnls

METHODS = ["mean", "median", "best", "top3", "inv_mse", "hedge", "stack"]


def _weights(
    method: str, F: np.ndarray, y: np.ndarray, base: np.ndarray, eta: float, decay: float
) -> np.ndarray:
    """Weights from a window of past forecasts F (n x k) and outcomes y (n,)."""
    k = F.shape[1]
    e2 = (F - y[:, None]) ** 2
    if method == "best":
        w = np.zeros(k)
        w[np.argmin(e2.mean(0))] = 1.0
        return w
    if method == "top3":
        # forecast pooling: average the three models with the lowest recent error
        w = np.zeros(k)
        w[np.argsort(e2.mean(0))[:3]] = 1.0 / min(3, k)
        return w
    if method == "inv_mse":
        w = 1.0 / np.maximum(e2.mean(0), 1e-12)
        return w / w.sum()
    if method == "hedge":
        # exponentially weighted average forecaster with discounted cumulative loss
        disc = decay ** np.arange(len(y))[::-1]
        L = (disc[:, None] * e2).sum(0)
        L = L - L.min()
        w = np.exp(-eta * L)
        return w / w.sum()
    if method == "stack":
        # non-negative least squares on the predicted move (forecast minus origin level)
        w, _ = nnls(F - base[:, None], y - base)
        return w / w.sum() if w.sum() > 1e-8 else np.full(k, 1.0 / k)
    raise ValueError(method)


def combine(
    W: pd.DataFrame,
    models: list[str],
    methods=METHODS,
    window: int = 52,
    min_hist: int = 8,
    eta: float = 1.0,
    decay: float = 0.97,
):
    """Add one column per combination method to the wide forecast table.

    Returns the table and the weights (long format, for plotting).
    """
    W = W.dropna(subset=models).sort_values(["series", "h", "origin"]).reset_index(drop=True)
    out = {m: np.full(len(W), np.nan) for m in methods}
    weight_rows = []
    for (s, h), g in W.groupby(["series", "h"], sort=False):
        idx = g.index.to_numpy()
        F = g[models].to_numpy()
        yy, base, sc = g["y"].to_numpy(), g["y0"].to_numpy(), g["scale"].to_numpy()
        o, tgt = g["origin"].to_numpy(), g["target"].to_numpy()
        # normalise so every row has unit scale
        Fn = (F - base[:, None]) / sc[:, None]
        yn = (yy - base) / sc
        known = np.isfinite(yn)
        for r in range(len(g)):
            # rows whose outcome is known at this origin: target <= origin (a prefix, since both are sorted)
            avail = np.nonzero(known[:r] & (tgt[:r] <= o[r]))[0][-window:]
            row_mean = F[r].mean()
            if "mean" in methods:
                out["mean"][idx[r]] = row_mean
            if "median" in methods:
                out["median"][idx[r]] = np.median(F[r])
            for m in methods:
                if m in ("mean", "median"):
                    continue
                if len(avail) < min_hist:
                    out[m][idx[r]] = row_mean
                    continue
                w = _weights(m, Fn[avail], yn[avail], np.zeros(len(avail)), eta, decay)
                out[m][idx[r]] = F[r] @ w
                if m in ("inv_mse", "hedge", "stack") and h in (1, 5, 21, 4, 8):
                    weight_rows.append((s, h, o[r], m, *w))
    for m in methods:
        W[m] = out[m]
    cols = ["series", "h", "origin", "method", *models]
    return W, pd.DataFrame(weight_rows, columns=cols)

"""Accuracy metrics and the two significance tests used in the write-up.

All point metrics are computed on log levels, so an error of 0.02 is roughly 2%.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

# --------------------------------------------------------------------------- point metrics


def point_table(W: pd.DataFrame, cols: list[str], baseline: str) -> pd.DataFrame:
    """Per horizon: RMSE, MAE, scaled MSE relative to the baseline, direction hit rate."""
    W = W[np.isfinite(W["y"])]
    rows = []
    for h, g in W.groupby("h"):
        y, y0, sc = g["y"].to_numpy(), g["y0"].to_numpy(), g["scale"].to_numpy()
        base_mse = np.mean(((g[baseline].to_numpy() - y) / sc) ** 2)
        for c in cols:
            f = g[c].to_numpy()
            e = f - y
            move, pred_move = y - y0, f - y0
            hit = (
                np.mean(np.sign(move[pred_move != 0]) == np.sign(pred_move[pred_move != 0]))
                if np.any(pred_move != 0)
                else np.nan
            )
            lev = np.exp(y)
            rows.append(
                {
                    "h": h,
                    "method": c,
                    "rmse": np.sqrt(np.mean(e**2)),
                    "mae": np.mean(np.abs(e)),
                    "rel_mse": np.mean((e / sc) ** 2) / base_mse,
                    "wape": np.sum(np.abs(np.exp(f) - lev)) / np.sum(lev),
                    "direction": hit,
                    # share of targets above the origin; "always predict up" scores this
                    "up_rate": np.mean(move > 0),
                    "n": len(g),
                }
            )
    return pd.DataFrame(rows)


def origin_losses(W: pd.DataFrame, cols: list[str], h: int) -> pd.DataFrame:
    """Scaled squared error averaged over series at each origin (origins x methods)."""
    g = W[(W["h"] == h) & np.isfinite(W["y"])]
    L = pd.DataFrame({c: ((g[c] - g["y"]) / g["scale"]) ** 2 for c in cols})
    L["origin"] = g["origin"].to_numpy()
    return L.groupby("origin").mean()


# --------------------------------------------------------------------------- Diebold-Mariano


def _nw_var(d: np.ndarray, lags: int) -> float:
    d = d - d.mean()
    n = len(d)
    v = d @ d / n
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * (d[k:] @ d[:-k]) / n
    return v


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, lags: int) -> tuple[float, float]:
    """DM test with the Harvey-Leybourne-Newbold small-sample correction.

    Negative statistic means model a has lower loss. Two-sided p-value from a t distribution.
    """
    d = np.asarray(loss_a) - np.asarray(loss_b)
    d = d[np.isfinite(d)]
    n = len(d)
    v = _nw_var(d, lags)
    if v <= 0:
        return np.nan, np.nan
    dm = d.mean() / np.sqrt(v / n)
    hh = lags + 1
    corr = np.sqrt((n + 1 - 2 * hh + hh * (hh - 1) / n) / n)
    stat = dm * corr
    return float(stat), float(2 * stats.t.sf(abs(stat), df=n - 1))


# --------------------------------------------------------------------------- Model Confidence Set


def _stationary_bootstrap_idx(n: int, block: float, rng: np.random.Generator) -> np.ndarray:
    idx = np.empty(n, dtype=int)
    idx[0] = rng.integers(n)
    p = 1.0 / block
    for t in range(1, n):
        idx[t] = rng.integers(n) if rng.random() < p else (idx[t - 1] + 1) % n
    return idx


def model_confidence_set(
    L: pd.DataFrame, alpha: float = 0.1, B: int = 1000, block: float = 5.0, seed: int = 0
) -> pd.DataFrame:
    """Hansen, Lunde & Nason (2011) MCS with the T_max statistic.

    L: losses, rows = time, columns = models. Returns each model's MCS p-value;
    models with p >= alpha are in the set.
    """
    rng = np.random.default_rng(seed)
    X = L.to_numpy()
    n, k = X.shape
    boot = [_stationary_bootstrap_idx(n, block, rng) for _ in range(B)]
    Xb_means = np.stack([X[b].mean(0) for b in boot])  # B x k

    alive = list(range(k))
    pvals = np.zeros(k)
    running = 0.0
    while len(alive) > 1:
        Xa = X[:, alive]
        mbar = Xa.mean(0)
        d = mbar - mbar.mean()  # loss relative to the average model
        db = Xb_means[:, alive] - Xb_means[:, alive].mean(1, keepdims=True)
        var = ((db - d) ** 2).mean(0)
        t = d / np.sqrt(np.maximum(var, 1e-20))
        tb = (db - d) / np.sqrt(np.maximum(var, 1e-20))
        T_max = t.max()
        p = float(np.mean(tb.max(1) >= T_max))
        running = max(running, p)
        worst = alive[int(np.argmax(t))]
        pvals[worst] = running
        alive.remove(worst)
    pvals[alive[0]] = 1.0
    return pd.DataFrame({"method": L.columns, "mcs_pvalue": pvals, "in_mcs": pvals >= alpha})

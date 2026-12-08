"""When does estimating combination weights beat a plain average?

A small Monte Carlo to go with the two real datasets. Six forecasters make
errors that are correlated with each other (rho = 0.7, roughly what the stock
models show) and differ in size by a "skill spread" s: forecaster i has error
standard deviation exp(s * i / 5). With s = 0 they are equally good, with
s = 1.5 the worst one is about 4.5x as noisy as the best.

Each weighting rule only sees the last `window` errors, like in the backtest.
Output: MSE of inverse-MSE weights and of "pick the recent best" divided by the
MSE of the equal-weight average.

    python scripts/simulate_combination.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
K, RHO, T, REPS = 6, 0.7, 3000, 20
SPREADS = [0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5]
WINDOWS = [10, 25, 50, 100, 250]


def errors(spread: float, rng: np.random.Generator) -> np.ndarray:
    sig = np.exp(spread * np.arange(K) / (K - 1))
    cov = RHO * np.outer(sig, sig) + (1 - RHO) * np.diag(sig**2)
    return rng.multivariate_normal(np.zeros(K), cov, size=T)


def run_one(E: np.ndarray, window: int) -> dict:
    e2 = E**2
    c = np.vstack([np.zeros(K), np.cumsum(e2, axis=0)])
    t = np.arange(window, T)
    mse_win = (c[t] - c[t - window]) / window  # mean squared error over the previous `window` steps
    Et = E[t]
    w_inv = 1 / mse_win
    w_inv /= w_inv.sum(1, keepdims=True)
    best = np.argmin(mse_win, axis=1)
    return {
        "mean": np.mean(Et.mean(1) ** 2),
        "inv_mse": np.mean((Et * w_inv).sum(1) ** 2),
        "best": np.mean(Et[np.arange(len(t)), best] ** 2),
        "oracle": np.mean((Et @ _oracle(E)) ** 2),
    }


def _oracle(E):
    # optimal weights if the true covariance were known (for reference only)
    S = np.cov(E.T)
    w = np.linalg.solve(S, np.ones(K))
    return w / w.sum()


def main():
    rng = np.random.default_rng(42)
    rows = []
    for s in SPREADS:
        for r in range(REPS):
            E = errors(s, rng)
            for w in WINDOWS:
                res = run_one(E, w)
                rows.append(
                    {
                        "spread": s,
                        "window": w,
                        "rep": r,
                        **{k: v / res["mean"] for k, v in res.items() if k != "mean"},
                    }
                )
    df = pd.DataFrame(rows)
    out = df.groupby(["spread", "window"])[["inv_mse", "best", "oracle"]].mean().reset_index()
    path = ROOT / "results" / "simulation" / "combination_sim.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(out.pivot(index="spread", columns="window", values="inv_mse").round(3))
    print(out.pivot(index="spread", columns="window", values="best").round(3))


if __name__ == "__main__":
    sys.exit(main())

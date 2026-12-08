"""Features for the global (pooled across series) models.

Two kinds:

* ``origin_features``: known at the forecast origin t (past returns, volatility,
  VIX, last year's sales ...).
* ``target_features``: depend on the horizon h and describe the target period
  t+h. Only calendar facts and values that are already in the past at t go
  here, e.g. the holiday flag of week t+h or sales in week t+h-52.

Every array is T x N (rows of Y by series) so training sets can be cut with
plain indexing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .panel import Domain


def _bcast(col: np.ndarray, n: int) -> np.ndarray:
    return np.repeat(col[:, None], n, axis=1)


def origin_features(dom: Domain) -> dict[str, np.ndarray]:
    Y = dom.Y
    d = Y.diff()
    n = Y.shape[1]
    sc = dom.scale()
    f: dict[str, pd.DataFrame | np.ndarray] = {}

    if dom.name == "stocks":
        for w in (1, 5, 21, 63, 252):
            # past returns in units of current daily vol, so they mean the same thing for TSLA and ACN
            f[f"ret_{w}"] = (Y - Y.shift(w)) / (sc * np.sqrt(w))
        f["vol_21"] = d.rolling(21).std() / sc
        f["log_vol_63"] = np.log(sc)
        f["ma50_gap"] = (Y - Y.rolling(50).mean()) / sc
        f["ma200_gap"] = (Y - Y.rolling(200).mean()) / sc
        f["drawdown_252"] = (Y - Y.rolling(252, min_periods=60).max()) / sc
        # cross-sectional rank of the 1-month return (0 = worst, 1 = best)
        f["xs_rank_21"] = (Y - Y.shift(21)).rank(axis=1, pct=True)
        vix = dom.exog["vix"].to_numpy()
        f["vix"] = _bcast(vix, n)
        f["vix_chg_5"] = _bcast(vix - np.roll(vix, 5), n)
        f["vix_chg_5"][:5] = np.nan
    else:
        for w in (1, 2, 4, 13):
            f[f"chg_{w}"] = (Y - Y.shift(w)) / sc
        f["dev_13"] = (Y - Y.rolling(13).mean()) / sc
        f["dev_52"] = (Y - Y.rolling(52, min_periods=26).mean()) / sc
        f["log_scale"] = np.log(sc)
        # store size, so the tree can tell big stores from small ones
        f["level"] = Y.rolling(13, min_periods=4).mean()
        f["holiday_now"] = _bcast(dom.exog["holiday"].to_numpy(), n)

    return {k: np.asarray(v, dtype=float) for k, v in f.items()}


def target_features(dom: Domain, h: int) -> dict[str, np.ndarray]:
    if dom.name != "sales":
        return {}
    T, n = dom.Y.shape
    y = dom.values
    sc = dom.scale().to_numpy()
    pos = np.arange(T) + h
    out = {
        "holiday_target": _bcast(dom.exog_at(pos, "holiday"), n),
        "week_target": _bcast(dom.exog_at(pos, "week"), n),
    }
    # same week last year relative to now: y[t+h-52] - y[t]
    lag = 52 - h
    seas = np.full((T, n), np.nan)
    if lag >= 0:
        seas[lag:] = (y[: T - lag] - y[lag:]) / sc[lag:]
    out["seasonal_gap"] = seas
    # and the change from last year's equivalent of "now" to last year's target week
    seas2 = np.full((T, n), np.nan)
    if lag >= 0:
        prev_now = np.full((T, n), np.nan)
        prev_now[52:] = y[:-52]
        prev_tgt = np.full((T, n), np.nan)
        prev_tgt[lag:] = y[: T - lag]
        seas2 = (prev_tgt - prev_now) / sc
    out["last_year_move"] = seas2
    out["base_gap"] = (base_forecast(dom, h) - y) / sc
    return out


def base_forecast(dom: Domain, h: int) -> np.ndarray:
    """The forecast the global models learn to correct (T x N).

    Stocks: today's price (random walk). Sales: the level-adjusted seasonal naive,
    y[t+h-52] + (mean of last 4 weeks - mean of the same 4 weeks a year earlier).
    Learning a correction to a strong baseline worked much better for Walmart than
    learning the raw change: with barely two years of data a tree model never sees
    enough Christmases to learn the spike from scratch.
    """
    y = dom.values
    if dom.season is None:
        return y.copy()
    m, T = dom.season, len(y)
    out = np.full_like(y, np.nan)
    lag = m - h
    if lag < 0:
        return out
    seas = np.full_like(y, np.nan)
    seas[lag:] = y[: T - lag]
    recent = pd.DataFrame(y).rolling(4).mean().to_numpy()
    year_ago = np.full_like(y, np.nan)
    year_ago[m:] = recent[: T - m]
    return seas + (recent - year_ago)

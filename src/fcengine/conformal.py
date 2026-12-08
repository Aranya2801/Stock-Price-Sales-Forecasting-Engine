"""Prediction intervals around any point forecast column.

Four ways to get a (1 - alpha) interval, from least to most adaptive:

* ``normal``      yhat +/- z * RMS of recent errors (the usual textbook band)
* ``split_raw``   rolling split conformal on |error|, pooled over series
* ``split``       same, but on |error| / scale, so the band widens with each
                  series' own recent volatility
* ``aci``         adaptive conformal inference (Gibbs & Candes, 2021) on top of
                  ``split``: each series nudges its own alpha after every miss
* ``mondrian``    ``split`` calibrated separately inside each regime (high VIX
                  vs normal, holiday week vs normal week). Regimes are known at
                  the origin, so this stays a valid conformal method.

Calibration only uses errors realised by the origin date (target <= origin),
pooled across series because one stock alone gives too few points.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

INTERVALS = ["normal", "split_raw", "split", "aci", "mondrian"]


def _conformal_q(scores: np.ndarray, level: float) -> float:
    n = len(scores)
    k = min(1.0, max(0.0, np.ceil((n + 1) * level) / n))
    return float(np.quantile(scores, k, method="higher"))


def intervals(
    W: pd.DataFrame,
    col: str,
    alpha: float = 0.1,
    calib_origins: int = 100,
    gamma: float = 0.005,
    min_calib: int = 50,
    group: str | None = None,
    min_group: int = 30,
) -> pd.DataFrame:
    """Return a frame with lo/hi for each interval method, aligned with W.

    ``group`` names a 0/1 column of W used by the Mondrian variant.
    """
    W = W.sort_values(["h", "origin", "series"])
    res = []
    for _h, g in W.groupby("h", sort=False):
        yhat, y, sc = g[col].to_numpy(), g["y"].to_numpy(), g["scale"].to_numpy()
        o, tgt, s = g["origin"].to_numpy(), g["target"].to_numpy(), g["series"].to_numpy()
        grp = g[group].to_numpy().astype(int) if group else np.zeros(len(g), dtype=int)
        err = y - yhat
        score_raw, score = np.abs(err), np.abs(err) / sc
        origins = np.unique(o)
        lo = {m: np.full(len(g), np.nan) for m in INTERVALS}
        hi = {m: np.full(len(g), np.nan) for m in INTERVALS}

        # ACI state per series: current alpha and the set of rows already fed back
        a_t: dict[int, float] = {}
        fed = np.zeros(len(g), dtype=bool)
        pos_by_origin = {v: np.nonzero(o == v)[0] for v in origins}

        for v in origins:
            rows = pos_by_origin[v]
            past_origins = origins[origins < v]
            # calibration pool: rows already realised at v, from the last `calib_origins` origins
            if len(past_origins):
                cutoff = past_origins[-calib_origins:][0]
                cal = np.nonzero((o >= cutoff) & (tgt <= v) & np.isfinite(err))[0]
            else:
                cal = np.array([], dtype=int)

            # feed back newly realised misses to ACI before forming today's interval
            new = np.nonzero(~fed & (tgt <= v) & np.isfinite(err) & np.isfinite(lo["aci"]))[0]
            for r in new:
                miss = float(not (lo["aci"][r] <= y[r] <= hi["aci"][r]))
                a = a_t.get(s[r], alpha)
                a_t[s[r]] = a + gamma * (alpha - miss)
                fed[r] = True

            if len(cal) < min_calib:
                continue
            rms = np.sqrt(np.mean(err[cal] ** 2))
            q_raw = _conformal_q(score_raw[cal], 1 - alpha)
            q = _conformal_q(score[cal], 1 - alpha)
            z = norm.ppf(1 - alpha / 2)
            q_grp = {}
            for gv in np.unique(grp[rows]):
                same = cal[grp[cal] == gv]
                if len(same) < min_group:
                    # rare regime: fall back to every past row of that regime, then to the pool
                    same = np.nonzero((grp == gv) & (tgt <= v) & np.isfinite(err))[0]
                q_grp[gv] = _conformal_q(score[same], 1 - alpha) if len(same) >= min_group else q
            for r in rows:
                qm = q_grp[grp[r]]
                lo["mondrian"][r], hi["mondrian"][r] = yhat[r] - qm * sc[r], yhat[r] + qm * sc[r]
                lo["normal"][r], hi["normal"][r] = yhat[r] - z * rms, yhat[r] + z * rms
                lo["split_raw"][r], hi["split_raw"][r] = yhat[r] - q_raw, yhat[r] + q_raw
                lo["split"][r], hi["split"][r] = yhat[r] - q * sc[r], yhat[r] + q * sc[r]
                a = a_t.get(s[r], alpha)
                if a <= 0:  # alpha pushed below zero means "always cover": use the widest score seen
                    qa = score[cal].max() * 1.5
                elif a >= 1:
                    qa = 0.0
                else:
                    qa = _conformal_q(score[cal], 1 - a)
                lo["aci"][r], hi["aci"][r] = yhat[r] - qa * sc[r], yhat[r] + qa * sc[r]

        part = g[["series", "origin", "h"]].copy()
        for m in INTERVALS:
            part[f"{m}_lo"], part[f"{m}_hi"] = lo[m], hi[m]
        res.append(part)
    return pd.concat(res)


def interval_scores(y, lo, hi, alpha=0.1):
    """Winkler / interval score (Gneiting & Raftery 2007). Lower is better."""
    width = hi - lo
    below = (lo - y) * (y < lo)
    above = (y - hi) * (y > hi)
    return width + (2 / alpha) * (below + above)

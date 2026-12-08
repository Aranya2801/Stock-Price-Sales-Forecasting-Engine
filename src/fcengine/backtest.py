"""Rolling-origin (walk-forward) backtest.

At every origin i a model may only use rows 0..i. Global models are refitted
every ``refit_every`` origins on rows whose targets are already known at i,
so nothing from the future leaks into training. The output is a long table
with one row per (model, series, origin, horizon).

Origins at the very end of the data have no realised target yet; they are kept
with y = NaN and serve as the live forecast.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .panel import Domain


def origin_positions(dom: Domain, start: str, step: int, live: bool = True) -> np.ndarray:
    idx = dom.Y.index
    first = int(idx.searchsorted(pd.Timestamp(start)))
    pos = np.arange(first, len(idx), step)
    if live and pos[-1] != len(idx) - 1:
        pos = np.append(pos, len(idx) - 1)
    return pos


def _local_series(model, y: np.ndarray, origins: np.ndarray, H: int, season, horizons):
    rows = []
    for i in origins:
        hist = y[max(0, i - model.window + 1) : i + 1]
        hist = hist[np.isfinite(hist)]
        if len(hist) < 30 or not np.isfinite(y[i]):
            continue
        p = model.path(hist, H, season)
        for h in horizons:
            rows.append((i, h, p[h - 1]))
    return rows


def run_local(model, dom: Domain, origins: np.ndarray, n_jobs: int = 2) -> pd.DataFrame:
    y = dom.values
    jobs = Parallel(n_jobs=n_jobs)(
        delayed(_local_series)(model, y[:, j], origins, dom.H, dom.season, dom.horizons)
        for j in range(y.shape[1])
    )
    frames = []
    for j, rows in enumerate(jobs):
        if rows:
            a = np.array(rows, dtype=float)
            frames.append(
                pd.DataFrame(
                    {"series": j, "origin": a[:, 0].astype(int), "h": a[:, 1].astype(int), "yhat": a[:, 2]}
                )
            )
    return pd.concat(frames, ignore_index=True)


def run_global(model, dom: Domain, origins: np.ndarray, verbose: bool = True) -> pd.DataFrame:
    model.prepare(dom)
    frames, last_fit, n_fits = [], None, 0
    t0 = time.time()
    for k, i in enumerate(origins):
        if last_fit is None or k - last_fit >= model.refit_every:
            model.fit(i)
            last_fit, n_fits = k, n_fits + 1
        for h, yhat in model.predict(i).items():
            frames.append(pd.DataFrame({"series": np.arange(len(yhat)), "origin": i, "h": h, "yhat": yhat}))
    if verbose:
        print(f"  {model.name}: {n_fits} fits, {time.time() - t0:.0f}s")
    out = pd.concat(frames, ignore_index=True)
    return out[np.isfinite(out["yhat"])]


def run(dom: Domain, models: list, origins: np.ndarray, n_jobs: int = 2, verbose=True) -> pd.DataFrame:
    parts = []
    for m in models:
        t0 = time.time()
        df = run_local(m, dom, origins, n_jobs) if m.kind == "local" else run_global(m, dom, origins, verbose)
        if verbose and m.kind == "local":
            print(f"  {m.name}: {time.time() - t0:.0f}s")
        df["model"] = m.name
        parts.append(df)
    fc = pd.concat(parts, ignore_index=True)
    return attach_truth(dom, fc)


def attach_truth(dom: Domain, fc: pd.DataFrame) -> pd.DataFrame:
    """Add the realised value, the origin level and the scale used for normalising."""
    y = dom.values
    sc = dom.scale().to_numpy()
    T = len(y)
    s, o, h = fc["series"].to_numpy(), fc["origin"].to_numpy(), fc["h"].to_numpy()
    tgt = o + h
    y_true = np.full(len(fc), np.nan)
    ok = tgt < T
    y_true[ok] = y[tgt[ok], s[ok]]
    fc = fc.assign(
        target=tgt,
        y=y_true,
        y0=y[o, s],
        scale=sc[o, s] * np.sqrt(h),
    )
    fc["origin_date"] = dom.Y.index[fc["origin"].to_numpy()]
    fc["series_name"] = np.asarray(dom.Y.columns)[s]
    return fc


def wide(fc: pd.DataFrame) -> pd.DataFrame:
    """One row per (series, origin, h), one column per model."""
    keys = ["series", "origin", "h"]
    W = fc.pivot_table(index=keys, columns="model", values="yhat", aggfunc="first")
    meta = fc.drop_duplicates(keys).set_index(keys)[
        ["target", "y", "y0", "scale", "origin_date", "series_name"]
    ]
    return (
        meta.join(W, how="inner").reset_index().sort_values(["series", "h", "origin"]).reset_index(drop=True)
    )

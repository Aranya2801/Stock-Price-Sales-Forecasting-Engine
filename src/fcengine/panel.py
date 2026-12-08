"""The two forecasting problems, described in one common format.

A ``Domain`` holds the wide frame of log levels plus whatever the models are
allowed to know about the future (only the calendar: holiday weeks for Walmart).
Everything else in the package works with integer positions into ``Y.index``;
it made the look-ahead checks much easier to reason about than dates did.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import data


@dataclass
class Domain:
    name: str
    Y: pd.DataFrame  # log levels, periods x series
    horizons: list[int]
    season: int | None  # seasonal period in rows, if any
    scale_window: int  # rows used for the volatility scale
    exog: pd.DataFrame = field(default_factory=pd.DataFrame)  # aligned to Y.index
    future_exog: pd.DataFrame = field(default_factory=pd.DataFrame)  # rows past the end of Y

    @property
    def H(self) -> int:
        return max(self.horizons)

    @property
    def values(self) -> np.ndarray:
        return self.Y.to_numpy(dtype=float)

    def scale(self) -> pd.DataFrame:
        """One-step volatility of each series, known at each row.

        Used to put errors from different series (and different eras) on the
        same footing: NVDA in 2008 and RMD in 2017 should not get the same
        weight in a pooled loss.
        """
        d = self.Y.diff()
        s = d.rolling(self.scale_window, min_periods=self.scale_window // 2).std()
        # floor at a small fraction of the median so a flat stretch can't blow up ratios
        floor = np.nanmedian(s.to_numpy()) * 0.1
        return s.clip(lower=floor)

    def exog_at(self, pos: np.ndarray, col: str) -> np.ndarray:
        """Exogenous value at row positions that may run past the data."""
        full = self.exog[col].to_numpy(dtype=float)
        if not self.future_exog.empty:
            full = np.concatenate([full, self.future_exog[col].to_numpy(dtype=float)])
        pos = np.asarray(pos)
        out = np.full(pos.shape, np.nan)
        ok = (pos >= 0) & (pos < len(full))
        out[ok] = full[pos[ok]]
        return out


def stock_domain(start="2008-01-01", end=None, tickers=None) -> Domain:
    Y = data.load_stock_panel(tickers=tickers, start=start, end=end)
    vix = data.load_vix(Y.index)
    exog = pd.DataFrame({"vix": np.log(vix)}, index=Y.index)
    return Domain("stocks", Y, horizons=[1, 5, 21], season=None, scale_window=63, exog=exog)


def sales_domain() -> Domain:
    Y, holiday = data.load_walmart()
    week = pd.Series(Y.index.isocalendar().week.to_numpy(dtype=float), index=Y.index)
    exog = pd.DataFrame({"holiday": holiday, "week": week}, index=Y.index)
    # Holidays and week numbers are calendar facts, so they are known ahead.
    # Past the end of the data I copy the flag from the same week a year earlier.
    H = 8
    future_idx = pd.date_range(Y.index[-1] + pd.Timedelta(weeks=1), periods=H, freq="7D")
    fut_week = future_idx.isocalendar().week.to_numpy(dtype=float)
    fut_hol = exog["holiday"].to_numpy()[-52:][:H] if len(Y) >= 52 else np.zeros(H)
    future = pd.DataFrame({"holiday": fut_hol, "week": fut_week}, index=future_idx)
    return Domain(
        "sales",
        Y,
        horizons=list(range(1, 9)),
        season=52,
        scale_window=26,
        exog=exog,
        future_exog=future,
    )


def get_domain(name: str, **kw) -> Domain:
    if name == "stocks":
        return stock_domain(**kw)
    if name == "sales":
        return sales_domain()
    raise ValueError(name)

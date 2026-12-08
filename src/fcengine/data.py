"""Loading the two datasets into the same shape.

Both domains end up as a wide frame of log levels: one row per period
(trading day or week), one column per series (ticker or store). Missing values
mean the series did not exist yet (UBER before 2019, for example).
"""

from __future__ import annotations

import io
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

TICKERS = [
    "AAPL",
    "MSFT",
    "NVDA",
    "GOOG",
    "META",
    "TSLA",
    "NFLX",
    "ADBE",
    "CRM",
    "INTU",
    "ACN",
    "QCOM",
    "LRCX",
    "TSM",
    "SAP",
    "RMD",
    "DELL",
    "UBER",
]

PUBMARKS_URL = (
    "https://raw.githubusercontent.com/Pubmarks/datasets/main/data/stocks/{ticker}/{year}/ohlcv.csv"
)
VIX_URL = "https://raw.githubusercontent.com/datasets/finance-vix/main/data/vix-daily.csv"
# Same file as the Kaggle "Walmart Dataset" (45 stores, Feb 2010 - Oct 2012).
WALMART_URL = (
    "https://raw.githubusercontent.com/Manish-785/sales-demand-forecasting/HEAD/data/raw/Walmart.csv"
)


# --------------------------------------------------------------------------- download


def _get(url: str) -> str | None:
    try:
        with urllib.request.urlopen(url, timeout=30) as resp:
            return resp.read().decode()
    except Exception:
        return None


def download_stock(ticker: str, start_year: int = 2005, end_year: int = 2026) -> pd.DataFrame:
    frames = []
    for year in range(start_year, end_year + 1):
        text = _get(PUBMARKS_URL.format(ticker=ticker, year=year))
        if text and text.startswith("date"):
            frames.append(pd.read_csv(io.StringIO(text)))
    if not frames:
        # fall back to yfinance if it is installed
        try:
            import yfinance as yf
        except ImportError as err:
            raise RuntimeError(f"could not download {ticker}") from err
        df = yf.download(ticker, start=f"{start_year}-01-01", progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.rename(columns=str.lower).reset_index().rename(columns={"Date": "date"})
        return df[["date", "open", "high", "low", "close", "volume"]]
    df = pd.concat(frames, ignore_index=True)
    return df.drop_duplicates("date").sort_values("date")


def download_all(force: bool = False) -> None:
    (RAW / "stocks").mkdir(parents=True, exist_ok=True)
    (RAW / "sales").mkdir(parents=True, exist_ok=True)
    for t in TICKERS:
        path = RAW / "stocks" / f"{t}.csv"
        if force or not path.exists():
            download_stock(t).to_csv(path, index=False)
            print("saved", path)
    for url, path in [(VIX_URL, RAW / "vix.csv"), (WALMART_URL, RAW / "sales" / "walmart.csv")]:
        if force or not path.exists():
            text = _get(url)
            if text is None:
                raise RuntimeError(f"download failed: {url}")
            path.write_text(text)
            print("saved", path)


# --------------------------------------------------------------------------- loading


def load_stock_panel(tickers=None, start="2008-01-01", end=None) -> pd.DataFrame:
    """Log close prices, dates x tickers."""
    tickers = tickers or TICKERS
    cols = {}
    for t in tickers:
        df = pd.read_csv(RAW / "stocks" / f"{t}.csv", parse_dates=["date"]).set_index("date")
        close = df["close"].astype(float)
        cols[t] = np.log(close[close > 0])
    Y = pd.DataFrame(cols).sort_index()
    Y = Y.loc[start:end]
    # drop days where nobody traded (shouldn't happen, but cheap to check)
    return Y.dropna(how="all")


def load_vix(index: pd.DatetimeIndex) -> pd.Series:
    vix = pd.read_csv(RAW / "vix.csv", parse_dates=["DATE"]).set_index("DATE")["CLOSE"]
    vix = vix.sort_index()
    return vix.reindex(index, method="ffill")


def load_walmart() -> tuple[pd.DataFrame, pd.Series]:
    """Log weekly sales (weeks x stores) and the holiday flag per week."""
    df = pd.read_csv(RAW / "sales" / "walmart.csv")
    df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y")
    Y = np.log(df.pivot(index="Date", columns="Store", values="Weekly_Sales")).sort_index()
    Y.columns = [f"store_{c:02d}" for c in Y.columns]
    holiday = df.groupby("Date")["Holiday_Flag"].max().reindex(Y.index).astype(float)
    return Y, holiday

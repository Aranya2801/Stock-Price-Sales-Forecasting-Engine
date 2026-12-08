"""Run the full walk-forward experiment for one domain and write the result tables.

    python scripts/run_experiment.py --domain stocks
    python scripts/run_experiment.py --domain sales
    python scripts/run_experiment.py --domain stocks --quick   # 3 tickers, 2 years, for checking

Outputs go to results/<domain>/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fcengine import backtest, combine, conformal, evaluate, models, panel  # noqa: E402
from fcengine.data import ROOT  # noqa: E402

SETTINGS = {
    "stocks": dict(start="2012-01-03", step=5, baseline="naive", window=52, calib=52),
    "sales": dict(start="2011-05-13", step=1, baseline="snaive", window=26, calib=100),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=["stocks", "sales"], required=True)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument(
        "--reuse", action="store_true", help="skip the backtest, reuse model forecasts from the last run"
    )
    args = ap.parse_args()
    cfg = SETTINGS[args.domain]

    out = ROOT / "results" / args.domain
    if args.quick:
        out = ROOT / "results" / "_quick" / args.domain
    (out / "tables").mkdir(parents=True, exist_ok=True)

    if args.domain == "stocks" and args.quick:
        dom = panel.stock_domain(start="2016-01-01", tickers=["AAPL", "MSFT", "TSLA"])
        start = "2020-01-02"
    else:
        dom = panel.get_domain(args.domain)
        start = cfg["start"]
    origins = backtest.origin_positions(dom, start, cfg["step"])
    print(f"{args.domain}: {dom.Y.shape[1]} series, {len(origins)} origins, horizons {dom.horizons}")

    t0 = time.time()
    model_list = models.default_models(args.domain)
    names = [m.name for m in model_list]
    raw_path = out / "model_forecasts.parquet"
    if args.reuse and raw_path.exists():
        fc = pd.read_parquet(raw_path)
    else:
        fc = backtest.run(dom, model_list, origins, n_jobs=args.jobs)
        fc.to_parquet(raw_path, index=False)
    print(f"backtest done in {time.time() - t0:.0f}s, {len(fc):,} forecasts")

    W = backtest.wide(fc)
    W, weights = combine.combine(W, names, window=cfg["window"])
    methods = names + combine.METHODS
    base = cfg["baseline"]

    # ---- point accuracy
    pt = evaluate.point_table(W, methods, base)
    pt.to_csv(out / "tables" / "point_accuracy.csv", index=False)

    # ---- significance: DM against the baseline and against the plain average, MCS per horizon
    dm_rows, mcs_rows = [], []
    for h in dom.horizons:
        L = evaluate.origin_losses(W, methods, h)
        lags = int(np.ceil(h / cfg["step"])) - 1
        for m in methods:
            for ref in (base, "mean"):
                if m == ref:
                    continue
                stat, p = evaluate.diebold_mariano(L[m].to_numpy(), L[ref].to_numpy(), lags)
                dm_rows.append(
                    {
                        "h": h,
                        "method": m,
                        "vs": ref,
                        "dm_stat": stat,
                        "p_value": p,
                        "loss_ratio": L[m].mean() / L[ref].mean(),
                    }
                )
        mcs = evaluate.model_confidence_set(L[methods], alpha=0.1, B=1000, block=max(2.0, lags + 1))
        mcs["h"] = h
        mcs_rows.append(mcs)
    pd.DataFrame(dm_rows).to_csv(out / "tables" / "diebold_mariano.csv", index=False)
    pd.concat(mcs_rows).to_csv(out / "tables" / "model_confidence_set.csv", index=False)

    # ---- accuracy by year (is any edge stable?)
    W["year"] = pd.to_datetime(W["origin_date"]).dt.year
    by_year = []
    for (yr, h), g in W[np.isfinite(W["y"])].groupby(["year", "h"]):
        bm = np.mean(((g[base] - g["y"]) / g["scale"]) ** 2)
        for m in methods:
            by_year.append(
                {
                    "year": yr,
                    "h": h,
                    "method": m,
                    "rel_mse": np.mean(((g[m] - g["y"]) / g["scale"]) ** 2) / bm,
                }
            )
    pd.DataFrame(by_year).to_csv(out / "tables" / "rel_mse_by_year.csv", index=False)

    # ---- intervals
    interval_cols = [base, "lgbm", "mean", "stack"]
    iv_all, cov_rows = [], []
    W["stress"] = _stress_flag(dom, W)
    for col in interval_cols:
        iv = conformal.intervals(W, col, alpha=0.1, calib_origins=cfg["calib"], group="stress")
        iv = iv.merge(W[["series", "origin", "h", "y", "stress", col]], on=["series", "origin", "h"])
        iv["point"] = col
        for m in conformal.INTERVALS:
            ok = np.isfinite(iv["y"]) & np.isfinite(iv[f"{m}_lo"])
            g = iv[ok]
            for regime, gg in [("all", g), ("stress", g[g["stress"]]), ("calm", g[~g["stress"]])]:
                for h, ggg in gg.groupby("h"):
                    lo, hi, y = ggg[f"{m}_lo"], ggg[f"{m}_hi"], ggg["y"]
                    cov_rows.append(
                        {
                            "point": col,
                            "interval": m,
                            "regime": regime,
                            "h": h,
                            "coverage": float(np.mean((y >= lo) & (y <= hi))),
                            "width": float(np.mean(hi - lo)),
                            "interval_score": float(np.mean(conformal.interval_scores(y, lo, hi, 0.1))),
                            "n": len(ggg),
                        }
                    )
        iv_all.append(iv)
    pd.DataFrame(cov_rows).to_csv(out / "tables" / "interval_coverage.csv", index=False)

    # ---- save the forecasts themselves (the app and the figure script read these)
    keep = [
        "series",
        "series_name",
        "origin",
        "origin_date",
        "h",
        "target",
        "y",
        "y0",
        "scale",
        "stress",
        *methods,
    ]
    _f32(W[keep]).to_parquet(out / "forecasts.parquet", index=False)
    iv_cols = ["series", "origin", "h", "point"] + [
        f"{m}_{e}" for m in conformal.INTERVALS for e in ("lo", "hi")
    ]
    _f32(pd.concat(iv_all)[iv_cols]).to_parquet(out / "intervals.parquet", index=False)
    weights.to_parquet(out / "weights.parquet", index=False)
    meta = {
        "domain": args.domain,
        "series": list(dom.Y.columns),
        "n_origins": int(len(origins)),
        "first_origin": str(dom.Y.index[origins[0]].date()),
        "last_origin": str(dom.Y.index[origins[-1]].date()),
        "horizons": dom.horizons,
        "models": names,
        "combiners": combine.METHODS,
        "baseline": base,
        "target_dates": [str(d.date()) for d in dom.Y.index[-1:]],
        "runtime_s": round(time.time() - t0),
    }
    (out / "run_info.json").write_text(json.dumps(meta, indent=2))
    print(pt[pt["h"].isin(dom.horizons[:1] + dom.horizons[-1:])].round(4).to_string(index=False))
    print(f"total {time.time() - t0:.0f}s -> {out}")


def _f32(df: pd.DataFrame) -> pd.DataFrame:
    # float32 is plenty for log prices and halves the files that go into git
    cols = df.select_dtypes("float64").columns
    return df.astype({c: "float32" for c in cols})


def _stress_flag(dom, W) -> np.ndarray:
    """Stocks: VIX above 30 at the origin. Sales: the target week is a holiday week.

    Both are known when the forecast is made.
    """
    if dom.name == "stocks":
        vix = np.exp(dom.exog["vix"].to_numpy())
        return vix[W["origin"].to_numpy()] > 30
    return dom.exog_at(W["target"].to_numpy(), "holiday") > 0


if __name__ == "__main__":
    main()

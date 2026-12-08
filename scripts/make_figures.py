"""Figures for the README. Run after both experiments and the simulation.

python scripts/make_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# fixed colour order, same meaning in every figure
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.edgecolor": "#bbbbbb",
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "text.color": INK,
        "lines.linewidth": 2,
    }
)

DOMAINS = {
    "stocks": dict(
        base="naive", hs=[1, 5, 21], hlabel="trading days", title="18 large-cap stocks, 2012-2026"
    ),
    "sales": dict(base="snaive", hs=[1, 4, 8], hlabel="weeks", title="45 Walmart stores, 2011-2012"),
}
LABEL = {
    "naive": "random walk",
    "snaive": "seasonal naive",
    "drift": "drift",
    "ets": "ETS (damped)",
    "theta": "Theta",
    "ridge": "ridge (global)",
    "lgbm": "LightGBM (global)",
    "mlp": "MLP (global)",
    "mean": "avg: equal",
    "median": "avg: median",
    "best": "avg: pick best",
    "top3": "avg: top-3",
    "inv_mse": "avg: inverse MSE",
    "hedge": "avg: hedge",
    "stack": "avg: NNLS stack",
}


def load(domain, name):
    return pd.read_csv(RES / domain / "tables" / name)


# --------------------------------------------------------------------------- 1. skill vs baseline


def fig_skill():
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.2), sharey=False)
    for ax, (dom, cfg) in zip(axes, DOMAINS.items()):
        pt = load(dom, "point_accuracy.csv")
        mcs = load(dom, "model_confidence_set.csv")
        avg = pt[pt.h.isin(cfg["hs"])].groupby("method")["rel_mse"].mean().drop(cfg["base"])
        off = avg[avg > 2.5]  # far off the scale; named in a note instead of squashing the axis
        order = avg.drop(off.index).sort_values(ascending=False).index.tolist()
        for c, h in zip([BLUE, ORANGE, AQUA], cfg["hs"]):
            g = pt[(pt.h == h) & pt.method.isin(order)].set_index("method")
            inset = mcs[mcs.h == h].set_index("method")["in_mcs"]
            x = g["rel_mse"].reindex(order).to_numpy()
            y = np.arange(len(order)) + {0: -0.2, 1: 0, 2: 0.2}[cfg["hs"].index(h)]
            filled = inset.reindex(order).to_numpy().astype(bool)
            unit = cfg["hlabel"] if h > 1 else cfg["hlabel"].replace("days", "day").replace("weeks", "week")
            ax.scatter(
                x[filled],
                y[filled],
                s=36,
                color=c,
                zorder=3,
                label=f"h = {h} {unit}",
                edgecolor="white",
                linewidth=0.8,
            )
            ax.scatter(x[~filled], y[~filled], s=36, facecolor="white", edgecolor=c, linewidth=1.5, zorder=3)
        ax.axvline(1, color=INK2, lw=1, ls="--", zorder=1)
        ax.set_yticks(range(len(order)), [LABEL[m] for m in order])
        ax.set_xlabel(f"MSE relative to {LABEL[cfg['base']]}  (below 1 = better)")
        ax.set_title(cfg["title"])
        if dom == "stocks":
            ax.set_xlim(0.97, 1.08)
        else:
            ax.set_xlim(0.75, 2.3)
        if len(off):
            note = ", ".join(f"{LABEL[m]} {v:.1f}x" for m, v in off.sort_values().items())
            ax.text(
                0.99,
                0.02,
                f"off the chart (average): {note}",
                transform=ax.transAxes,
                ha="right",
                fontsize=7.5,
                color=INK2,
            )
        ax.legend(loc="upper right", fontsize=8)
    fig.text(
        0.01,
        -0.02,
        "Filled marker: inside the 90% Model Confidence Set at that horizon. Hollow: excluded.",
        color=INK2,
        fontsize=8,
    )
    fig.tight_layout()
    fig.savefig(FIG / "skill_vs_baseline.png")
    plt.close(fig)


# --------------------------------------------------------------------------- 2. when does weighting pay


def empirical_points():
    pts = []
    for dom, cfg in DOMAINS.items():
        pt = load(dom, "point_accuracy.csv")
        models = [m for m in pd.read_json(RES / dom / "run_info.json", typ="series")["models"]]
        for h in cfg["hs"]:
            g = pt[pt.h == h].set_index("method")["rel_mse"]
            spread = 0.5 * np.log(g[models].max() / g[models].min())
            pts.append(
                {
                    "domain": dom,
                    "h": h,
                    "spread": spread,
                    "inv_mse": g["inv_mse"] / g["mean"],
                    "best": g["best"] / g["mean"],
                }
            )
    return pd.DataFrame(pts)


def fig_combination():
    sim = pd.read_csv(RES / "simulation" / "combination_sim.csv")
    s50 = sim[sim.window == 50]
    emp = empirical_points()
    emp.to_csv(RES / "simulation" / "empirical_spread.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(s50.spread, s50.inv_mse, color=BLUE, label="inverse-MSE weights (simulated)")
    ax.plot(s50.spread, s50.best, color=ORANGE, label="pick the recent best (simulated)")
    ax.axhline(1, color=INK2, lw=1, ls="--")
    for _, r in emp.iterrows():
        mk = "o" if r.domain == "stocks" else "s"
        ax.scatter(r.spread, r.inv_mse, marker=mk, s=40, color=BLUE, edgecolor="white", zorder=3)
        ax.scatter(r.spread, r.best, marker=mk, s=40, color=ORANGE, edgecolor="white", zorder=3)
    ax.scatter([], [], marker="o", color=INK2, label="stocks, measured (h = 1, 5, 21)")
    ax.scatter([], [], marker="s", color=INK2, label="sales, measured (h = 1, 4, 8)")
    ax.set_xlabel("skill spread between models: log(error sd of worst / best)")
    ax.set_ylabel("MSE relative to the equal-weight average")
    ax.set_title("Estimated weights only pay off when the models differ a lot")
    ax.legend(fontsize=8, loc="lower left")
    ax.set_ylim(0.2, 1.45)
    fig.tight_layout()
    fig.savefig(FIG / "combination_vs_spread.png")
    plt.close(fig)


# --------------------------------------------------------------------------- 3. coverage in stress periods


def fig_coverage():
    names = {
        "normal": "Gaussian",
        "split_raw": "conformal\n(raw)",
        "split": "conformal\n(vol-scaled)",
        "aci": "adaptive\nconformal",
        "mondrian": "Mondrian\nconformal",
    }
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True)
    titles = {
        "stocks": "Stocks, h = 1 day: VIX above 30 vs the rest",
        "sales": "Sales, h = 1 week: holiday weeks vs the rest",
    }
    for ax, (dom, cfg) in zip(axes, DOMAINS.items()):
        c = load(dom, "interval_coverage.csv")
        c = c[(c.point == cfg["base"]) & (c.h == cfg["hs"][0])]
        x = np.arange(len(names))
        for k, (reg, col, lab) in enumerate(
            [("calm", BLUE, "normal periods"), ("stress", ORANGE, "stress periods")]
        ):
            v = c[c.regime == reg].set_index("interval")["coverage"].reindex(list(names)).to_numpy()
            ax.bar(x + (k - 0.5) * 0.36, v, width=0.34, color=col, label=lab, zorder=2)
            for xi, vi in zip(x + (k - 0.5) * 0.36, v):
                ax.text(xi, vi + 0.006, f"{vi:.0%}", ha="center", fontsize=7.5, color=INK2)
        ax.axhline(0.9, color=INK, lw=1, ls="--", zorder=3)
        ax.set_xticks(x, list(names.values()), fontsize=8)
        ax.set_ylim(0.6, 1.0)
        ax.set_title(titles[dom])
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("share of outcomes inside the 90% interval")
    axes[0].legend(loc="upper left", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "coverage_stress.png")
    plt.close(fig)


# --------------------------------------------------------------------------- 4. rolling coverage through 2020


def fig_rolling_coverage():
    iv = pd.read_parquet(RES / "stocks" / "intervals.parquet")
    W = pd.read_parquet(
        RES / "stocks" / "forecasts.parquet", columns=["series", "origin", "h", "origin_date", "y"]
    )
    iv = iv[(iv.point == "naive") & (iv.h == 1)].merge(W, on=["series", "origin", "h"])
    iv = iv[iv.y.notna()]
    iv = iv[iv.split_lo.notna()]
    rows = []
    for m in ["split_raw", "split", "aci"]:
        hit = ((iv.y >= iv[f"{m}_lo"]) & (iv.y <= iv[f"{m}_hi"])).astype(float)
        s = hit.groupby(iv.origin_date).mean().rolling(8, min_periods=4).mean()
        rows.append((m, s))
    fig, ax = plt.subplots(figsize=(10.5, 3.6))
    for (_m, s), c, lab in zip(
        rows,
        [ORANGE, BLUE, AQUA],
        ["conformal, raw errors", "conformal, vol-scaled", "adaptive conformal (ACI)"],
    ):
        ax.plot(s.index, s.values, color=c, lw=1.2, label=lab, alpha=0.9)
    ax.axhline(0.9, color=INK, lw=1, ls="--")
    ax.set_ylim(0.3, 1.02)
    ax.set_ylabel("coverage, 8-week rolling")
    ax.set_title("Coverage of 90% next-day intervals over time (random-walk point forecast)", pad=22)
    for d, txt in [
        ("2015-08-24", "Aug 2015"),
        ("2018-02-05", "Feb 2018"),
        ("2020-03-16", "Mar 2020"),
        ("2022-06-13", "2022"),
        ("2025-04-07", "Apr 2025"),
    ]:
        ax.annotate(txt, (pd.Timestamp(d), 0.33), fontsize=7.5, color=INK2, ha="center")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8, ncol=3)
    fig.tight_layout()
    fig.savefig(FIG / "rolling_coverage.png")
    plt.close(fig)


# --------------------------------------------------------------------------- 5. stability over time


def fig_by_year():
    by = load("stocks", "rel_mse_by_year.csv")
    by = by[by.h == 21]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for m, c in [("mean", BLUE), ("lgbm", ORANGE), ("best", AQUA)]:
        g = by[by.method == m]
        ax.plot(g.year, g.rel_mse, marker="o", ms=4, color=c, label=LABEL[m])
    ax.axhline(1, color=INK2, lw=1, ls="--")
    ax.set_ylabel("MSE relative to random walk")
    ax.set_title("Stocks, 21-day horizon, by year of the forecast origin")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "stocks_by_year.png")
    plt.close(fig)


# --------------------------------------------------------------------------- 6. weights


def fig_weights():
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    for ax, (dom, _cfg), h in zip(axes, DOMAINS.items(), [21, 1]):
        w = pd.read_parquet(RES / dom / "weights.parquet")
        models = [c for c in w.columns if c not in ("series", "h", "origin", "method")]
        g = w[(w.method == "inv_mse") & (w.h == h)][models].mean().sort_values()
        ax.barh(range(len(g)), g.values, color=BLUE, height=0.6, zorder=2)
        ax.axvline(1 / len(models), color=INK2, ls="--", lw=1)
        for i, v in enumerate(g.values):
            ax.text(v + 0.004, i, f"{v:.2f}", va="center", fontsize=7.5, color=INK2)
        ax.set_yticks(range(len(g)), [LABEL[m] for m in g.index])
        ax.set_title(f"{dom.capitalize()}, h = {h}: average inverse-MSE weight")
        ax.grid(axis="y", visible=False)
    axes[0].set_xlabel("weight (dashed line = equal weight)")
    axes[1].set_xlabel("weight (dashed line = equal weight)")
    fig.tight_layout()
    fig.savefig(FIG / "combination_weights.png")
    plt.close(fig)


# --------------------------------------------------------------------------- 7. examples


def fig_examples():
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.4))
    # a store, one week ahead, LightGBM with Mondrian intervals
    iv = pd.read_parquet(RES / "sales" / "intervals.parquet")
    W = pd.read_parquet(
        RES / "sales" / "forecasts.parquet",
        columns=["series", "series_name", "origin", "h", "target", "origin_date", "lgbm"],
    )
    Y = pd.read_csv(ROOT / "data" / "raw" / "sales" / "walmart.csv")
    Y["Date"] = pd.to_datetime(Y["Date"], format="%d-%m-%Y")
    store = 20
    y = Y[Y.Store == store].set_index("Date")["Weekly_Sales"] / 1e6
    g = iv[(iv.point == "lgbm") & (iv.h == 1)].merge(W, on=["series", "origin", "h"])
    g = g[g.series_name == f"store_{store:02d}"].copy()
    g["date"] = g.origin_date + pd.Timedelta(weeks=1)
    ax = axes[0]
    ax.plot(y.index, y.values, color=INK2, lw=1.4, label="actual")
    ax.fill_between(
        g.date,
        np.exp(g.mondrian_lo) / 1e6,
        np.exp(g.mondrian_hi) / 1e6,
        color=BLUE,
        alpha=0.18,
        lw=0,
        label="90% interval (Mondrian conformal)",
    )
    ax.plot(g.date, np.exp(g.lgbm) / 1e6, color=BLUE, lw=1.6, label="LightGBM, 1 week ahead")
    ax.set_ylabel("weekly sales, $M")
    ax.set_title(f"Walmart store {store}")
    ax.legend(fontsize=8, loc="upper left", ncol=3)

    iv = pd.read_parquet(RES / "stocks" / "intervals.parquet")
    W = pd.read_parquet(
        RES / "stocks" / "forecasts.parquet",
        columns=["series", "series_name", "origin", "h", "origin_date", "mean"],
    )
    g = iv[(iv.point == "mean") & (iv.h == 21)].merge(W, on=["series", "origin", "h"])
    g = g[(g.series_name == "AAPL")].sort_values("origin")
    px = pd.read_csv(ROOT / "data" / "raw" / "stocks" / "AAPL.csv", parse_dates=["date"]).set_index("date")[
        "close"
    ]
    g["date"] = g.origin_date + pd.offsets.BDay(21)
    lo, hi = "2019-06-01", "2023-06-30"
    g = g[(g.date >= lo) & (g.date <= hi)]
    ax = axes[1]
    ax.plot(px[lo:hi].index, px[lo:hi].values, color=INK2, lw=1.2, label="actual close")
    ax.fill_between(
        g.date,
        np.exp(g.split_lo),
        np.exp(g.split_hi),
        color=ORANGE,
        alpha=0.18,
        lw=0,
        label="90% interval (vol-scaled conformal)",
    )
    ax.plot(g.date, np.exp(g["mean"]), color=ORANGE, lw=1.4, label="equal-weight average, 21 days ahead")
    ax.set_ylabel("price, $")
    ax.set_title("AAPL, plotted at the date each forecast was for")
    ax.legend(fontsize=8, loc="upper left", ncol=3)
    fig.tight_layout()
    fig.savefig(FIG / "examples.png")
    plt.close(fig)


if __name__ == "__main__":
    for f in [
        fig_skill,
        fig_combination,
        fig_coverage,
        fig_rolling_coverage,
        fig_by_year,
        fig_weights,
        fig_examples,
    ]:
        f()
        print("ok", f.__name__)

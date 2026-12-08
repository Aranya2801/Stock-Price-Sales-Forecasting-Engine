"""Browse the backtest: pick a series, a method and an interval type.

    streamlit run app/streamlit_app.py

Reads results/<domain>/forecasts.parquet and intervals.parquet, so run the
experiments first (or use the files committed in the repo).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

BASE = {"stocks": "naive", "sales": "snaive"}
INTERVAL_NAMES = {
    "mondrian": "Mondrian conformal",
    "aci": "adaptive conformal (ACI)",
    "split": "conformal, vol-scaled",
    "split_raw": "conformal, raw errors",
    "normal": "Gaussian",
}

st.set_page_config(page_title="Forecasting engine: backtest browser", layout="wide")


@st.cache_data
def load(domain: str):
    W = pd.read_parquet(RES / domain / "forecasts.parquet")
    iv = pd.read_parquet(RES / domain / "intervals.parquet")
    pt = pd.read_csv(RES / domain / "tables" / "point_accuracy.csv")
    cov = pd.read_csv(RES / domain / "tables" / "interval_coverage.csv")
    return W, iv, pt, cov


domain = st.sidebar.radio(
    "Dataset",
    ["stocks", "sales"],
    format_func=lambda d: "Stocks (18 large caps)" if d == "stocks" else "Walmart sales (45 stores)",
)
W, iv, pt, cov = load(domain)
methods = [
    c
    for c in W.columns
    if c
    not in ("series", "series_name", "origin", "origin_date", "h", "target", "y", "y0", "scale", "stress")
]
iv_points = sorted(iv["point"].unique())

series = st.sidebar.selectbox("Series", sorted(W["series_name"].unique()))
h = st.sidebar.selectbox(
    "Horizon",
    sorted(W["h"].unique()),
    format_func=lambda x: f"{x} {'trading days' if domain == 'stocks' else 'weeks'}",
)
point = st.sidebar.selectbox(
    "Point forecast", iv_points, index=iv_points.index("mean") if "mean" in iv_points else 0
)
interval = st.sidebar.selectbox("Interval", list(INTERVAL_NAMES), format_func=INTERVAL_NAMES.get)

st.title("Stock price & sales forecasting: walk-forward results")
st.caption(
    "Every number here is out of sample: each forecast was made using only data up to its origin date."
)

g = (
    W[(W.series_name == series) & (W.h == h)]
    .merge(iv[(iv.point == point)], on=["series", "origin", "h"], how="left")
    .sort_values("origin")
)
if domain == "stocks":
    g["date"] = g.origin_date + pd.offsets.BDay(int(h))
else:
    g["date"] = g.origin_date + pd.Timedelta(weeks=int(h))

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=g.date, y=np.exp(g[f"{interval}_hi"]), line=dict(width=0), showlegend=False, hoverinfo="skip"
    )
)
fig.add_trace(
    go.Scatter(
        x=g.date,
        y=np.exp(g[f"{interval}_lo"]),
        fill="tonexty",
        line=dict(width=0),
        fillcolor="rgba(37,125,224,0.18)",
        name="90% interval",
    )
)
fig.add_trace(go.Scatter(x=g.date, y=np.exp(g["y"]), line=dict(color="#666666", width=1.5), name="actual"))
fig.add_trace(go.Scatter(x=g.date, y=np.exp(g[point]), line=dict(color="#257de0", width=2), name=point))
fig.update_layout(
    height=430,
    margin=dict(l=10, r=10, t=30, b=10),
    hovermode="x unified",
    yaxis_title="price ($)" if domain == "stocks" else "weekly sales ($)",
)
st.plotly_chart(fig, width="stretch")

live = g[g.y.isna()].tail(1)
if len(live):
    r = live.iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Forecast for {r.date.date()}", f"{np.exp(r[point]):,.2f}")
    c2.metric("90% interval, low", f"{np.exp(r[f'{interval}_lo']):,.2f}")
    c3.metric("90% interval, high", f"{np.exp(r[f'{interval}_hi']):,.2f}")

done = g[g.y.notna() & g[f"{interval}_lo"].notna()]
if len(done):
    inside = ((done.y >= done[f"{interval}_lo"]) & (done.y <= done[f"{interval}_hi"])).mean()
    err = done[point] - done.y
    base_err = done[BASE[domain]] - done.y
    st.write(
        f"**{series}, h = {h}:** RMSE {np.sqrt(np.mean(err**2)):.4f} (log units) vs "
        f"{np.sqrt(np.mean(base_err**2)):.4f} for the {BASE[domain]} baseline. "
        f"Interval coverage {inside:.1%} over {len(done)} forecasts."
    )

st.subheader("All series: accuracy by method")
t = pt[pt.h == h][["method", "rmse", "mae", "rel_mse", "wape", "direction", "up_rate"]].sort_values("rel_mse")
st.dataframe(
    t.style.format(
        {c: "{:.4f}" for c in ["rmse", "mae", "rel_mse", "wape"]}
        | {"direction": "{:.1%}", "up_rate": "{:.1%}"}
    ),
    hide_index=True,
    width="stretch",
)

st.subheader("All series: interval coverage (target 90%)")
c = cov[(cov.h == h) & (cov.point == point)].pivot_table(
    index="interval", columns="regime", values="coverage"
)
st.dataframe(c.style.format("{:.1%}"), width="stretch")

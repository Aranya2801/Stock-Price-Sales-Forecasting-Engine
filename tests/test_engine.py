"""Tests for the parts where a silent bug would make the results look better than they are."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fcengine import backtest, combine, conformal, evaluate, features, models
from fcengine.panel import Domain


def toy_domain(T=400, N=4, seasonal=False, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2015-01-02", periods=T, freq="7D" if seasonal else "B")
    y = np.cumsum(rng.normal(0, 0.01, (T, N)), axis=0) + 5
    if seasonal:
        y += 0.2 * np.sin(2 * np.pi * np.arange(T) / 52)[:, None]
    Y = pd.DataFrame(y, index=idx, columns=[f"s{i}" for i in range(N)])
    if seasonal:
        week = pd.Series(idx.isocalendar().week.to_numpy(dtype=float), index=idx)
        exog = pd.DataFrame({"holiday": (week == 47).astype(float), "week": week})
        return Domain("sales", Y, horizons=[1, 4, 8], season=52, scale_window=26, exog=exog)
    exog = pd.DataFrame({"vix": np.log(15 + rng.random(T))}, index=idx)
    return Domain("stocks", Y, horizons=[1, 5], season=None, scale_window=63, exog=exog)


# --------------------------------------------------------------------------- look-ahead


def test_global_training_never_sees_future_targets():
    dom = toy_domain()
    m = models.RidgeGlobal()
    m.prepare(dom)
    i = 300
    for h in dom.horizons:
        last_row = i - h
        X, z = m.training_set(h, i)
        # changing data after the origin must not change the training set
        dom2 = toy_domain()
        dom2.Y.iloc[i + 1 :] += 10.0
        m2 = models.RidgeGlobal()
        m2.prepare(dom2)
        X2, z2 = m2.training_set(h, i)
        np.testing.assert_allclose(X, X2)
        np.testing.assert_allclose(z, z2)
        assert last_row + h == i


def test_global_forecast_unchanged_by_future_data():
    dom = toy_domain()
    origins = np.arange(200, 300, 5)
    a = backtest.run(dom, [models.LGBMGlobal(n_estimators=30)], origins, verbose=False)
    dom.Y.iloc[300:] *= 1.5
    b = backtest.run(dom, [models.LGBMGlobal(n_estimators=30)], origins, verbose=False)
    pd.testing.assert_series_equal(a["yhat"], b["yhat"])


def test_combination_weights_ignore_unrealised_outcomes():
    dom = toy_domain(T=300)
    origins = np.arange(100, 300, 5)
    fc = backtest.run(dom, [models.Naive(), models.Drift(), models.Theta()], origins, verbose=False)
    W = backtest.wide(fc)
    names = ["naive", "drift", "theta"]
    C1, _ = combine.combine(W.copy(), names, window=20, min_hist=3)

    # corrupt every outcome whose target lies after a chosen origin; forecasts made at or
    # before that origin must not move
    cut = 200
    W2 = W.copy()
    W2.loc[W2["target"] > cut, "y"] += 5.0
    C2, _ = combine.combine(W2, names, window=20, min_hist=3)
    early = C1["origin"] <= cut
    for m in combine.METHODS:
        np.testing.assert_allclose(C1.loc[early, m].to_numpy(), C2.loc[early, m].to_numpy())


def test_conformal_intervals_ignore_unrealised_outcomes():
    W = _iid_table(n_origins=150)
    a = conformal.intervals(W, "f", calib_origins=50)
    W2 = W.copy()
    W2.loc[W2["target"] > 100, "y"] += 3.0
    b = conformal.intervals(W2, "f", calib_origins=50)
    keep = a["origin"] <= 100
    for m in conformal.INTERVALS:
        np.testing.assert_allclose(a.loc[keep, f"{m}_lo"], b.loc[keep, f"{m}_lo"])


# --------------------------------------------------------------------------- models


def test_seasonal_naive_uses_same_week_last_year():
    y = np.arange(120, dtype=float)  # pure trend, so level shift = 52
    p = models.SeasonalNaive().path(y, 3, 52)
    # y[t+h-52] + (mean last 4 - mean same 4 a year ago) = y[t+h]
    np.testing.assert_allclose(p, [120, 121, 122])


def test_base_forecast_matches_seasonal_naive_model():
    dom = toy_domain(T=160, seasonal=True)
    t = 150
    for h in dom.horizons:
        base = features.base_forecast(dom, h)[t]
        for j in range(dom.Y.shape[1]):
            p = models.SeasonalNaive().path(dom.values[: t + 1, j], h, 52)
            assert base[j] == pytest.approx(p[h - 1])


def test_naive_and_drift():
    y = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(models.Naive().path(y, 2, None), [3, 3])
    np.testing.assert_allclose(models.Drift().path(y, 2, None), [4, 5])


# --------------------------------------------------------------------------- combination and intervals


def test_inverse_mse_prefers_the_accurate_model():
    rng = np.random.default_rng(1)
    y = rng.normal(size=200)
    F = np.stack([y + rng.normal(0, 0.1, 200), y + rng.normal(0, 1.0, 200)], axis=1)
    w = combine._weights("inv_mse", F, y, np.zeros(200), 1.0, 0.97)
    assert w[0] > 0.95 and w.sum() == pytest.approx(1)
    w = combine._weights("stack", F, y, np.zeros(200), 1.0, 0.97)
    assert w[0] > 0.9


def _iid_table(n_origins=300, n_series=10, seed=0):
    rng = np.random.default_rng(seed)
    o = np.repeat(np.arange(n_origins), n_series)
    s = np.tile(np.arange(n_series), n_origins)
    y = rng.normal(size=len(o))
    return pd.DataFrame(
        {
            "series": s,
            "origin": o,
            "h": 1,
            "target": o + 1,
            "y": y,
            "f": np.zeros(len(o)),
            "scale": np.ones(len(o)),
            "y0": 0.0,
        }
    )


def test_split_conformal_covers_iid_errors():
    W = _iid_table()
    iv = conformal.intervals(W, "f", alpha=0.1, calib_origins=100).merge(W, on=["series", "origin", "h"])
    iv = iv[iv["split_lo"].notna()]
    cov = np.mean((iv.y >= iv.split_lo) & (iv.y <= iv.split_hi))
    assert 0.87 < cov < 0.93


def test_aci_recovers_after_a_volatility_jump():
    W = _iid_table(n_origins=600)
    W.loc[W.origin >= 300, "y"] *= 3  # volatility triples, scale column does not know
    iv = conformal.intervals(W, "f", alpha=0.1, calib_origins=200, gamma=0.02).merge(
        W, on=["series", "origin", "h"]
    )
    late = iv[iv.origin >= 450]
    split = np.mean((late.y >= late.split_lo) & (late.y <= late.split_hi))
    aci = np.mean((late.y >= late.aci_lo) & (late.y <= late.aci_hi))
    assert aci > split - 0.01


def test_interval_score():
    y = np.array([0.0, 2.0])
    s = conformal.interval_scores(y, np.array([-1.0, -1.0]), np.array([1.0, 1.0]), alpha=0.1)
    np.testing.assert_allclose(s, [2.0, 2.0 + 20 * 1.0])


# --------------------------------------------------------------------------- tests of the tests


def test_dm_detects_a_real_difference_and_not_a_fake_one():
    rng = np.random.default_rng(3)
    a = rng.normal(size=500) ** 2
    _, p_same = evaluate.diebold_mariano(a, a + rng.normal(0, 0.01, 500), lags=0)
    _, p_diff = evaluate.diebold_mariano(a, a * 1.5, lags=0)
    assert p_same > 0.05 and p_diff < 0.001


def test_mcs_drops_a_clearly_worse_model():
    rng = np.random.default_rng(4)
    e = rng.normal(size=(400, 3)) ** 2
    L = pd.DataFrame({"good": e[:, 0], "also_good": e[:, 1], "bad": e[:, 2] * 2.0})
    res = evaluate.model_confidence_set(L, B=300).set_index("method")
    assert not res.loc["bad", "in_mcs"]
    assert res.loc["good", "in_mcs"] and res.loc["also_good", "in_mcs"]

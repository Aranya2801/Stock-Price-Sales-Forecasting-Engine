"""The forecasting models.

Local models see one series at a time and return a path of levels for steps
1..H. Global models are trained on all series pooled together and forecast the
move from the origin, measured in units of the series' own volatility.
"""

from __future__ import annotations

import warnings

import numpy as np

from .features import base_forecast, origin_features, target_features
from .panel import Domain

# --------------------------------------------------------------------------- local


class LocalModel:
    kind = "local"
    name = "local"
    window = 504  # rows of history handed to the model

    def path(self, y: np.ndarray, H: int, season: int | None) -> np.ndarray:
        raise NotImplementedError


class Naive(LocalModel):
    """Random walk: tomorrow looks like today. The baseline everything is scored against."""

    name = "naive"

    def path(self, y, H, season):
        return np.full(H, y[-1])


class Drift(LocalModel):
    name = "drift"
    window = 252

    def path(self, y, H, season):
        slope = (y[-1] - y[0]) / (len(y) - 1)
        return y[-1] + slope * np.arange(1, H + 1)


class SeasonalNaive(LocalModel):
    """Same week last year, shifted to the current level.

    Plain seasonal naive ignores that a store can grow 5% in a year. Adding the
    gap between the last 4 weeks and the same 4 weeks a year earlier fixes most
    of that and is still a one-liner.
    """

    name = "snaive"
    window = 60

    def path(self, y, H, season):
        m = season
        if m is None or len(y) < m + 4:
            return np.full(H, y[-1])
        base = y[len(y) - m + np.arange(H)]  # y[t+h-m] for h = 1..H
        shift = y[-4:].mean() - y[-m - 4 : -m].mean()
        return base + shift


class ETS(LocalModel):
    """Holt's linear trend with damping (additive errors, no season)."""

    name = "ets"

    def path(self, y, H, season):
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                fit = ExponentialSmoothing(y, trend="add", damped_trend=True).fit(
                    optimized=True, use_brute=False
                )
                out = np.asarray(fit.forecast(H))
            except Exception:
                return np.full(H, y[-1])
        if not np.all(np.isfinite(out)):
            return np.full(H, y[-1])
        return out


class Theta(LocalModel):
    """Standard Theta method (Assimakopoulos & Nikolopoulos 2000), the M3 winner."""

    name = "theta"

    def path(self, y, H, season):
        from statsmodels.tsa.forecasting.theta import ThetaModel

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                fit = ThetaModel(y, period=1, deseasonalize=False).fit()
                out = np.asarray(fit.forecast(H))
            except Exception:
                return np.full(H, y[-1])
        return out if np.all(np.isfinite(out)) else np.full(H, y[-1])


# --------------------------------------------------------------------------- global


class GlobalModel:
    kind = "global"
    name = "global"
    refit_every = 63
    max_train_rows = 2520  # rows of history per series used for training

    def __init__(self):
        self._cache: dict = {}

    # features are computed once per domain and reused for every refit
    def prepare(self, dom: Domain) -> None:
        self.dom = dom
        self.y = dom.values
        self.sc = dom.scale().to_numpy()
        self.of = origin_features(dom)
        self.tf = {h: target_features(dom, h) for h in dom.horizons}
        self.base = {h: base_forecast(dom, h) for h in dom.horizons}

    def _design(self, h: int, rows: np.ndarray) -> np.ndarray:
        cols = [v[rows] for v in self.of.values()] + [v[rows] for v in self.tf[h].values()]
        return np.stack(cols, axis=-1)  # rows x N x F

    def _target(self, h: int, rows: np.ndarray) -> np.ndarray:
        y, sc = self.y, self.sc
        return (y[rows + h] - self.base[h][rows]) / (sc[rows] * np.sqrt(h))

    def training_set(self, h: int, i: int):
        """Rows whose target t+h is already observed at origin i."""
        last = i - h
        first = max(0, last - self.max_train_rows)
        rows = np.arange(first, last + 1)
        X = self._design(h, rows).reshape(-1, len(self.of) + len(self.tf[h]))
        z = self._target(h, rows).reshape(-1)
        ok = np.isfinite(z) & np.all(np.isfinite(X), axis=1)
        return X[ok], z[ok]

    def fit(self, i: int) -> None:
        raise NotImplementedError

    def predict(self, i: int) -> dict[int, np.ndarray]:
        """Level forecasts for every series at origin i, one array per horizon."""
        out = {}
        for h in self.dom.horizons:
            X = self._design(h, np.array([i]))[0]  # N x F
            ok = np.all(np.isfinite(X), axis=1) & np.isfinite(self.base[h][i])
            z = np.full(X.shape[0], np.nan)
            if ok.any() and h in self._models:
                z[ok] = self._models[h].predict(X[ok])
            out[h] = self.base[h][i] + z * self.sc[i] * np.sqrt(h)
        return out


class RidgeGlobal(GlobalModel):
    name = "ridge"

    def fit(self, i):
        from sklearn.linear_model import RidgeCV
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        self._models = {}
        for h in self.dom.horizons:
            X, z = self.training_set(h, i)
            if len(z) < 200:
                continue
            m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 12)))
            self._models[h] = m.fit(X, np.clip(z, -6, 6))


class LGBMGlobal(GlobalModel):
    name = "lgbm"

    def __init__(self, **params):
        super().__init__()
        self.params = dict(
            n_estimators=300,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=100,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            verbose=-1,
            n_jobs=2,
            random_state=7,
        )
        self.params.update(params)

    def fit(self, i):
        import lightgbm as lgb

        self._models = {}
        for h in self.dom.horizons:
            X, z = self.training_set(h, i)
            if len(z) < 200:
                continue
            # huber loss: a handful of earnings days shouldn't decide the splits
            m = lgb.LGBMRegressor(objective="huber", alpha=1.5, **self.params)
            self._models[h] = m.fit(X, np.clip(z, -6, 6))


class MLPGlobal(GlobalModel):
    """Small feed-forward net on the last L scaled changes plus the tabular features.

    One network predicts every horizon at once. I tried a GRU first; on these
    sizes it was slower and not better, so the MLP stayed.
    """

    name = "mlp"
    refit_every = 126
    lookback = 60

    def __init__(self, hidden=64, epochs=40, seed=0):
        super().__init__()
        self.hidden, self.epochs, self.seed = hidden, epochs, seed

    def prepare(self, dom):
        super().prepare(dom)
        if dom.name == "sales":
            self.lookback = 26
            self.refit_every = 8
        d = np.diff(self.y, axis=0, prepend=np.nan) / self.sc
        self.zdiff = np.clip(d, -8, 8)

    def _inputs(self, rows: np.ndarray) -> np.ndarray:
        L = self.lookback
        lags = np.stack([self.zdiff[rows - k] for k in range(L)], axis=-1)  # R x N x L
        tab = [v[rows] for v in self.of.values()]
        for h in self.dom.horizons:
            tab += [v[rows] for v in self.tf[h].values()]
        return np.concatenate([lags, np.stack(tab, axis=-1)], axis=-1)

    def fit(self, i):
        import torch
        from torch import nn

        H = self.dom.horizons
        last = i - max(H)
        first = max(self.lookback, last - self.max_train_rows)
        rows = np.arange(first, last + 1)
        X = self._inputs(rows).reshape(-1, self._inputs(rows[:1]).shape[-1])
        Z = np.stack([self._target(h, rows).reshape(-1) for h in H], axis=1)
        ok = np.all(np.isfinite(X), axis=1) & np.all(np.isfinite(Z), axis=1)
        X, Z = X[ok], np.clip(Z[ok], -6, 6)
        self._ok = len(X) >= 200
        if not self._ok:
            return
        # a column can be constant in early training windows (no holiday seen yet);
        # dividing by a ~0 std then turns the first holiday into a 1e6 input
        sd = X.std(0)
        self.mu, self.sd = X.mean(0), np.where(sd < 1e-3, 1.0, sd)
        X = np.clip((X - self.mu) / self.sd, -10, 10)

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        n_val = max(1, len(X) // 10)  # last 10% (chronologically) for early stopping
        Xt, Zt = torch.tensor(X[:-n_val], dtype=torch.float32), torch.tensor(Z[:-n_val], dtype=torch.float32)
        Xv, Zv = torch.tensor(X[-n_val:], dtype=torch.float32), torch.tensor(Z[-n_val:], dtype=torch.float32)
        net = nn.Sequential(
            nn.Linear(X.shape[1], self.hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(self.hidden, self.hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(self.hidden, len(H)),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
        loss_fn = nn.HuberLoss(delta=1.5)
        best, best_state, bad = np.inf, None, 0
        for _ in range(self.epochs):
            net.train()
            perm = rng.permutation(len(Xt))
            for b in range(0, len(perm), 512):
                idx = perm[b : b + 512]
                opt.zero_grad()
                loss_fn(net(Xt[idx]), Zt[idx]).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                v = loss_fn(net(Xv), Zv).item()
            if v < best - 1e-4:
                best, bad = v, 0
                best_state = {k: t.clone() for k, t in net.state_dict().items()}
            else:
                bad += 1
                if bad >= 5:
                    break
        net.load_state_dict(best_state)
        self.net = net.eval()

    def predict(self, i):
        import torch

        X = self._inputs(np.array([i]))[0]
        ok = np.all(np.isfinite(X), axis=1) & np.isfinite(self.y[i])
        Zhat = np.full((X.shape[0], len(self.dom.horizons)), np.nan)
        if ok.any() and getattr(self, "_ok", False):
            with torch.no_grad():
                xin = np.clip((X[ok] - self.mu) / self.sd, -10, 10)
                xin = torch.tensor(xin, dtype=torch.float32)
                Zhat[ok] = self.net(xin).numpy()
        return {
            h: self.base[h][i] + Zhat[:, k] * self.sc[i] * np.sqrt(h) for k, h in enumerate(self.dom.horizons)
        }


def default_models(domain: str) -> list:
    if domain == "stocks":
        return [Naive(), Drift(), ETS(), Theta(), RidgeGlobal(), LGBMGlobal(), MLPGlobal()]
    sales_models = [Naive(), SeasonalNaive(), ETS(), Theta(), RidgeGlobal(), LGBMGlobal(), MLPGlobal()]
    for m in sales_models:
        if m.kind == "global":
            m.refit_every = 4 if m.name != "mlp" else 8
        if m.name in ("ets", "theta"):
            m.window = 104
    return sales_models

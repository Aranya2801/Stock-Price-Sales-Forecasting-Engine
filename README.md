# Stock price and sales forecasting engine

Most forecasting projects train several models and then pick or blend them by
their recent accuracy ("adaptive ensembles"). The forecasting literature has a
well-known awkward result here: a plain average of the models is very hard to
beat, and weighting by past performance often makes things worse. This is
called the forecast combination puzzle.

I wanted to see when the puzzle holds and when it doesn't, so this repo runs
the same pipeline on two very different problems:

- daily prices of 18 large-cap stocks, 2012 to December 2026 (hard to forecast at all)
- weekly sales of 45 Walmart stores, 2011 to 2012 (strong seasonality, easy to beat a naive guess)

Each problem gets seven models, seven ways of combining them, and five ways
of putting a 90% interval around the forecast. All of it is a walk-forward
backtest: every forecast uses only data available on the day it was made.

What came out of it:

1. For the stocks, no model beats the random walk (tomorrow's price = today's) by a
   margin a Diebold-Mariano test can detect. The equal-weight average comes
   closest, with 1.5% lower MSE at 21 days (p = 0.16). LightGBM and "pick the
   model that did best recently" are significantly *worse* than the average.
2. For sales, a global LightGBM that learns corrections to a seasonal naive
   forecast cuts the scaled MSE by 5 to 13% at 1 to 4 weeks. Here
   inverse-MSE weighting beats the equal average by 14 to 33%, because the
   pool contains three models that are three to six times worse than the rest.
3. Both results fit one picture. A Monte Carlo
   ([scripts/simulate_combination.py](scripts/simulate_combination.py)) shows
   that estimated weights only pay off once the models differ a lot in skill,
   and the measured skill spread of the two datasets lands on the
   predicted side of that line.
4. Gaussian bands and plain conformal bands look fine on
   average (90 to 92% coverage) but miss badly in stress periods: 71 to 76%
   coverage on days when the VIX is above 30, 74 to 78% in holiday weeks.
   Calibrating separately inside each regime (Mondrian conformal) brings
   that back to 87 to 92% at no cost in normal periods.

![Skill of every model and combination against the naive baseline](results/figures/skill_vs_baseline.png)

> A note on history: an earlier version of this README described a much
> bigger platform (FastAPI backend, Temporal Fusion Transformer, FinBERT, an
> LLM copilot, Docker/Grafana) with benchmark tables, but that code was never
> in the repository and the numbers did not come from any run. I removed all
> of it. Every number below is produced by the code here and can be
> regenerated with `make results`.

## Data

| | Stocks | Sales |
|---|---|---|
| Series | AAPL, MSFT, NVDA, GOOG, META, TSLA, NFLX, ADBE, CRM, INTU, ACN, QCOM, LRCX, TSM, SAP, RMD, DELL, UBER | 45 Walmart stores |
| Frequency | trading days | weeks |
| History | 2008 to 2026-12-04 (later for META, TSLA, DELL, UBER) | 2010-02-05 to 2012-10-26 |
| Forecast origins | every 5th trading day from 2012-01-03: 752 origins | every week from 2011-05-13: 77 origins |
| Horizons | 1, 5, 21 days | 1 to 8 weeks |
| Extra inputs | VIX (log level and 5-day change) | holiday flag and week of year of the target week |
| Source | [Pubmarks datasets](https://github.com/Pubmarks/datasets) (split-adjusted), yfinance as fallback; VIX from [datasets/finance-vix](https://github.com/datasets/finance-vix) | Kaggle "Walmart Dataset" (the same file is mirrored on GitHub; see `src/fcengine/data.py`) |

Everything is modelled in logs, so an error of 0.02 is roughly 2%. The raw
CSVs are in `data/raw/` so the results can be reproduced without a network.

## Method

### Models

| Name | Type | What it does |
|---|---|---|
| `naive` | local | random walk: last observed value |
| `snaive` | local, sales only | same week last year, shifted by the change in level over the last 4 weeks |
| `drift` | local, stocks only | random walk plus the average daily change of the past year |
| `ets` | local | Holt's linear trend with damping (statsmodels) |
| `theta` | local | Theta method (Assimakopoulos & Nikolopoulos, 2000) |
| `ridge` | global | ridge regression on pooled features from all series |
| `lgbm` | global | LightGBM with Huber loss, same features |
| `mlp` | global | two-layer MLP on the last 60 (stocks) or 26 (sales) scaled changes plus the same features; one network predicts all horizons |

"Global" means one model is trained on all series together. The global models
predict a correction to a base forecast, in units of the series' recent
volatility: the random walk for stocks, the seasonal naive for sales. My first
version predicted the raw change instead. For Walmart that was a disaster
(LightGBM ended up 3x worse than seasonal naive), because with barely two
years of data the model never sees enough Christmases to learn the spike from
scratch. Learning the correction fixed it.

Global models are refitted every 63 trading days (stocks) or every 4 weeks
(sales, 8 for the MLP), using only rows whose target date is on or before the
origin.

### Combinations

All of them use the same model pool and only errors that were already
observed at the origin. For a 21-day forecast that means the newest error a
combiner can learn from is three weeks old.

| Name | Weights |
|---|---|
| `mean`, `median` | equal |
| `best` | all weight on the model with the lowest MSE over the last 52 origins (26 for sales) |
| `top3` | equal weights on the three best recent models (forecast pooling, Kourentzes et al., 2019) |
| `inv_mse` | proportional to 1 / recent MSE (Bates & Granger, 1969) |
| `hedge` | exponential weights on discounted cumulative squared error |
| `stack` | non-negative least squares on the recent window, rescaled to sum to 1 |

### Intervals (90%)

| Name | How |
|---|---|
| `normal` | forecast ± 1.645 × RMS of recent errors |
| `split_raw` | rolling split conformal on absolute errors, pooled across series |
| `split` | the same on absolute error divided by the series' trailing volatility |
| `aci` | adaptive conformal inference (Gibbs & Candès, 2021) on top of `split`, one alpha per series |
| `mondrian` | `split`, calibrated separately for "stress" and normal rows |

"Stress" means VIX above 30 at the origin for stocks, and a holiday target
week for sales. Both are known when the forecast is made, which is what
keeps the Mondrian version valid.

### Evaluation

- Point accuracy: RMSE and MAE in log units, WAPE in levels, and MSE of
  volatility-scaled errors relative to the baseline (`rel_mse`, below 1 is better).
- Diebold-Mariano test with the Harvey-Leybourne-Newbold correction, on losses
  averaged across series at each origin, with Newey-West lags for overlapping horizons.
- Model Confidence Set (Hansen, Lunde & Nason, 2011), T-max statistic,
  stationary bootstrap, 90% level.
- Intervals: coverage, average width and interval score (Gneiting & Raftery, 2007),
  overall and split by regime.

## Results

### Stocks

Scaled MSE relative to the random walk (12,672 to 12,744 forecasts per horizon):

| Method | h = 1 | h = 5 | h = 21 |
|---|---|---|---|
| avg: equal | 0.994 | 0.996 | **0.985** |
| avg: inverse MSE | 0.994 | 0.996 | 0.986 |
| Theta | 1.000 | 0.999 | 0.993 |
| ridge | 0.996 | 1.002 | 1.006 |
| MLP | 0.999 | 1.008 | 1.004 |
| avg: hedge | 0.996 | 1.001 | 1.015 |
| avg: pick best | 1.001 | 1.011 | 1.026 |
| drift | 1.001 | 1.009 | 1.032 |
| LightGBM | 0.997 | 1.017 | 1.061 |

None of the improvements over the random walk is significant at 5% (the
equal average gets p = 0.07, 0.30 and 0.16 at the three horizons). The
random walk is inside the Model Confidence Set at every horizon. The two
things that are significant point the other way: LightGBM at 21 days is 6%
worse than the random walk (p = 0.002), and "pick best", hedge, top-3, stacking and
LightGBM are all significantly worse than the plain average at 21 days
(p ≤ 0.001). "Pick best" and LightGBM are the only methods dropped from the
confidence set.

Direction accuracy is easy to misread. The equal average calls the sign of
the 21-day move right 58.2% of the time, which sounds good until you notice
that these stocks went up over 60.0% of 21-day windows in the sample.
"Always predict up" would have done better.

![Relative MSE by year](results/figures/stocks_by_year.png)

Year by year, the average stays close to 1 while LightGBM swings between
0.88 (2023) and 1.38 (2022). An ML model that only looks good in some years
is what you would expect if it is fitting noise.

### Sales

Scaled MSE relative to the level-adjusted seasonal naive (2,745 to 3,060 forecasts per horizon):

| Method | h = 1 | h = 4 | h = 8 |
|---|---|---|---|
| LightGBM | 0.953 | 0.866 | **0.928** |
| ridge | 0.930 | 0.871 | 1.227 |
| avg: median | **0.928** | 0.874 | 1.247 |
| avg: inverse MSE | 0.950 | **0.805** | 1.395 |
| MLP | 0.991 | 0.975 | 1.190 |
| avg: equal | 1.195 | 1.200 | 1.619 |
| Theta | 3.26 | 4.10 | 5.67 |
| ETS | 3.28 | 4.12 | 5.67 |
| random walk | 4.07 | 4.29 | 6.44 |

LightGBM is the most consistent model, and the only one that is not worse
than seasonal naive at 8 weeks. Its gain is significant at 4 weeks (p = 0.014)
and not at 1 or 8 weeks. With only 77 origins the tests have little power,
and at 8 weeks seasonal naive still has the lowest WAPE (4.73% against 4.83%).
So for this data, a well-built seasonal naive is a strong baseline and the ML
models add a modest improvement on top.

ETS and Theta have no seasonal component here (two years of weekly data are
not enough to fit one), so they serve as the "ignores the calendar" reference.

### When does weighting help?

![Simulation vs measured](results/figures/combination_vs_spread.png)

In the simulation, six forecasters with correlated errors (ρ = 0.7) differ
in skill by a spread *s* (the log of the worst model's error sd over the
best's). When *s* is near zero, inverse-MSE weights are as good as the equal
average, while picking the recent best is about 33% worse because it chases
noise. From about *s* = 0.4 on, both estimated schemes win, and the gap
grows quickly.

The measured spread is 0.004 to 0.03 for the stocks and 0.74 to 0.97 for
Walmart. The sales points sit close to the simulated curve: inverse-MSE
weights reach 0.80, 0.67 and 0.86 of the equal average's MSE at 1, 4 and 8
weeks, against 0.65 to 0.79 in the simulation at the same spread. The 8-week
point does worse than simulated, probably because the newest error the weights
can see is eight weeks old.

![Average inverse-MSE weights](results/figures/combination_weights.png)

The weights show the same thing directly. For stocks they never move far
from 1/7. For sales they put about 0.2 each on seasonal naive, ridge,
LightGBM and the MLP and push the three non-seasonal models down to 0.06 to 0.07.

My practical takeaway: inverse-MSE weighting was never clearly worse than
equal weights in either dataset or in the simulation, while "pick the best"
and stacking were often worse. If you have to choose one combiner without
knowing the data, inverse-MSE seems the safer default.

### Intervals

![Coverage in stress periods](results/figures/coverage_stress.png)

At 1-step horizons (point forecast = the baseline):

| Interval | Stocks, all | Stocks, VIX > 30 | Sales, all | Sales, holiday weeks |
|---|---|---|---|---|
| Gaussian | 92.3% | 75.5% | 91.1% | 77.8% |
| conformal, raw | 89.5% | 70.5% | 88.4% | 73.8% |
| conformal, vol-scaled | 90.0% | 80.6% | 90.6% | 80.4% |
| adaptive conformal | 90.0% | 81.4% | 90.7% | 81.3% |
| Mondrian conformal | 89.8% | 87.5% | 90.4% | 90.2% |

The stress rows are a small slice (526 stock forecasts per horizon, 225
store-weeks at h = 1), but the pattern is the same in both domains and at
longer horizons. Scaling by recent volatility fixes part of the problem.
ACI barely improves on that, because a single miss only moves alpha a little
and a sell-off is over within a few weeks. Calibrating inside the regime
fixes most of it. The VIX does not tell you which way prices will go, but it
does tell you how wide the band should be.

![Rolling coverage](results/figures/rolling_coverage.png)

For stocks the vol-scaled band also has the lowest interval score (0.103
against 0.112 for the Gaussian band at h = 1). For sales it goes the other
way: the raw and Gaussian bands have the better interval score at every
horizon (0.30 against 0.39 at 8 weeks, where the scaled bands over-cover at
95%). Store sales volatility is dominated by the holiday spikes, so a
trailing volatility estimate is a noisy scale for them. If I only cared about
sales I would use raw conformal with a separate holiday calibration.

![Example forecasts](results/figures/examples.png)

## Limitations

- The stock universe is 18 large tech and tech-adjacent names. Survivorship
  bias doesn't matter much for the question here (relative accuracy of
  methods), but the drift and direction numbers would look different on a
  broad index.
- Prices are split-adjusted and not dividend-adjusted.
- The Walmart data covers only 143 weeks, so the sales tests have far less
  power than the stock tests. A longer dataset (M5, Favorita) would be the
  obvious next step.
- No hyperparameter search. Every setting is fixed in the code. That
  keeps the walk-forward honest, but some models could probably do a bit better.
- The MLP results depend somewhat on the random seed. I only report seed 0.

## Running it

```bash
pip install -e ".[app,dev]"   # or: pip install -r requirements.txt

make test                     # 13 tests, including look-ahead checks
make stocks                   # ~4 min on 2 cores
make sales                    # ~1 min
make sim figures              # simulation + all figures
make app                      # Streamlit browser for the backtest
```

`python scripts/run_experiment.py --domain stocks --quick` runs a 3-ticker
version in about 30 seconds. `make data` downloads fresh data instead of
using `data/raw/`.

The Streamlit app reads the committed result files. It lets you pick a
series, horizon, point forecast and interval method, plots the out-of-sample
forecasts with their bands, and shows the latest live forecast (the last
origin has no realised value yet).

## Layout

```
src/fcengine/
  data.py        downloading and loading the CSVs
  panel.py       both problems in one format (wide frame of log levels + calendar)
  features.py    features for the global models, and the base forecast they correct
  models.py      the seven models
  backtest.py    walk-forward loop
  combine.py     combination methods
  conformal.py   interval methods and interval score
  evaluate.py    metrics, Diebold-Mariano, Model Confidence Set
scripts/         run_experiment.py, simulate_combination.py, make_figures.py
app/             Streamlit app
tests/           unit tests (look-ahead, intervals, the statistical tests)
results/         tables (csv), forecasts and intervals (parquet), figures
```

The tests worth reading are the look-ahead ones in `tests/test_engine.py`. They
change data after an origin and check that nothing produced at or before
that origin changes: model forecasts, combination weights and intervals.

## References

- Assimakopoulos, V. & Nikolopoulos, K. (2000). The theta model: a decomposition approach to forecasting. *International Journal of Forecasting*, 16(4).
- Bates, J. M. & Granger, C. W. J. (1969). The combination of forecasts. *Operational Research Quarterly*, 20(4).
- Claeskens, G., Magnus, J. R., Vasnev, A. L. & Wang, W. (2016). The forecast combination puzzle: a simple theoretical explanation. *International Journal of Forecasting*, 32(3).
- Diebold, F. X. & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3).
- Gibbs, I. & Candès, E. (2021). Adaptive conformal inference under distribution shift. *NeurIPS 2021*.
- Gneiting, T. & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *Journal of the American Statistical Association*, 102(477).
- Hansen, P. R., Lunde, A. & Nason, J. M. (2011). The model confidence set. *Econometrica*, 79(2).
- Harvey, D., Leybourne, S. & Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting*, 13(2).
- Kourentzes, N., Barrow, D. & Petropoulos, F. (2019). Another look at forecast selection and combination: evidence from forecast pooling. *International Journal of Production Economics*, 209.
- Politis, D. N. & Romano, J. P. (1994). The stationary bootstrap. *Journal of the American Statistical Association*, 89(428).
- Smith, J. & Wallis, K. F. (2009). A simple explanation of the forecast combination puzzle. *Oxford Bulletin of Economics and Statistics*, 71(3).
- Vovk, V., Gammerman, A. & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.

## License

MIT

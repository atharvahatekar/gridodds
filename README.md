# GridOdds ⚡

Probabilistic day-ahead electricity demand forecasts for seven US grid operators, scored
against the operators' own forecasts.

**[Open the live app](https://gridodds.streamlit.app)**

[![CI](https://github.com/atharvahatekar/gridodds/actions/workflows/ci.yml/badge.svg)](https://github.com/atharvahatekar/gridodds/actions/workflows/ci.yml)

[![Forecast page of the GridOdds app](docs/screenshot.png)](https://gridodds.streamlit.app)

A [GitHub Actions job](.github/workflows/daily.yml) refits the model every day, forecasts tomorrow
and scores the forecasts whose outcome is known.

## Results

365-day rolling backtest, 30 December 2025 to 29 December 2026: 2,476 region-days, with every
model scored on the same days.

| Model | Pinball loss (% of demand) | MAPE | 90% interval coverage | 90% interval width (% of demand) |
|---|---|---|---|---|
| Seasonal naive (same day last week) | 2.64 | 7.52% | 90.0% | 32.9% |
| LightGBM quantile regression | 1.08 | 3.09% | 84.4% | 11.8% |
| **Bayesian, partial pooling (PyMC)** | **1.02** | **2.94%** | **89.1%** | **12.1%** |
| Bayesian, separate regions (PyMC) | 1.02 | 2.95% | 89.5% | 12.1% |
| Grid operator's forecast, offset-corrected | 0.66 | 1.88% | 88.8% | 7.6% |

Lower pinball loss is better. Coverage should be close to 90%.

- **Against LightGBM**, the Bayesian model's loss is 5.7% lower (95% bootstrap interval 0.6% to
  10.4%, resampling two-week blocks), and its intervals are better calibrated.
- **The operators win** in five of seven regions. They can issue later, with fresher demand and
  weather. The Bayesian model does better in California and Southwest Power Pool, but the latter is
  not evidence of skill: the operator's forecast there runs about 10% above EIA's reported demand
  by an amount that drifts, which suggests that the two series cover different loads.

### When partial pooling helps

With almost three years of data in every region, pooling changes nothing measurable. It is useful
when a region is new. In `experiments/short_history.py`, each region in turn keeps only its last 90
days (July to October 2025) and is then forecast for 84 days, into a winter its own data has never
seen:

| Model | Pinball loss | MAPE | 90% interval width |
|---|---|---|---|
| Separate regions | 1.56 | 4.37% | 24.7% |
| Partial pooling | **0.99** | **2.82%** | **14.1%** |

Pooling won in six of the seven regions. California was slightly worse (1.09 against 1.05).

## The model

Demand is modelled on the log scale, relative to the latest known week:

```
y[r,t] ~ StudentT(nu, alpha[r] + x[r,t] @ beta[r] + phi[r] * residual[r,t-2], sigma[r])
beta[r,k] ~ Normal(mu[k], tau[k])
```

`x` holds heating and cooling needs, holidays and weekdays, each minus its average over that same
week, because last week's weather is already in last week's demand.

Early pooled versions had up to 151 divergences. Heating, cooling and weekend effects are well
measured in each region and need a centred parameterisation; holiday and weekday effects are not
and need a non-centred one. Using each where it fits solved it. Over all 13 refits of the backtest,
the pooled model has a maximum R-hat of 1.016, a minimum bulk ESS of 449 and 1 divergence.

## Live record

The backtest is reconstructed after the fact. The live record is not:

- Each day's forecasts are added to
  [`artifacts/live_forecasts.csv`](artifacts/live_forecasts.csv) before the day begins. Existing
  rows are never changed, and the file's commit history shows when each was made.
- Once EIA publishes the actual demand, `artifacts/live_results.csv` scores them. The operators'
  forecasts are added at that point, because EIA does not reliably publish them a day ahead.
- Nothing is published if the sampler fails its convergence checks.

## How leakage is avoided

A forecast for day *t* is issued during day *t-1*, when demand is known through day *t-2*.

- Temperatures are archived *forecasts* made about 48 hours ahead, not observations.
- Features, error distributions and training sets stop at day *t-2*. Tests change later demand
  and check that the forecasts stay the same.
- LightGBM and the Bayesian models are refitted every 28 days.
- The Bayesian model was designed on July to December 2025 and then run once on the test year.
  Its lead over LightGBM shrank from 15% there to 6%, so the smaller number is the one to quote.

One limit: the backtest uses EIA's current, revised demand figures, not the first published ones.

## Data

- **Demand and operator forecasts:** [EIA-930](https://www.eia.gov/electricity/gridmonitor/)
- **Weather:** [Open-Meteo Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api),
  free for non-commercial use

Implausible values are removed. So are days when Southwest Power Pool's feed froze and repeated a
constant value.

## Run it

Needs [uv](https://docs.astral.sh/uv/). Register for a free
[EIA API key](https://www.eia.gov/opendata/register.php), copy `.env.example` to `.env`, and put
the key there. Without one, the shared demo key works for about one download an hour.

```
uv sync
uv run gridodds update     # download data
uv run gridodds publish    # score past forecasts, then fit and forecast tomorrow
uv run gridodds backtest   # refit everything over the past year; about 25 minutes on a laptop
uv run pytest
```

The app only reads the small files in `artifacts/`, so it has its own light environment without
PyMC:

```
uv venv .venv-app
uv pip install --python .venv-app -r app/requirements.txt
.venv-app/Scripts/python -m streamlit run app/streamlit_app.py
```

(On macOS and Linux, use `.venv-app/bin/python`.)

## Layout

| Path | Purpose |
|---|---|
| `src/gridodds/eia.py`, `weather.py` | Download and clean each source |
| `src/gridodds/pipeline.py` | Cache and join into one panel |
| `src/gridodds/features.py` | Features known at issue time |
| `src/gridodds/baselines.py` | Baseline models |
| `src/gridodds/bayes.py` | PyMC models, sampling and prediction |
| `src/gridodds/backtest.py` | Rolling backtest and scores |
| `src/gridodds/live.py` | Log of live forecasts and their scores |
| `src/gridodds/publish.py` | Tomorrow's forecast and the files for the app |
| `app/` | Streamlit app |
| `experiments/` | One-off studies |

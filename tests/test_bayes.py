import numpy as np
import pandas as pd

from gridodds import bayes


def frame(temp, demand_lag=0.0):
    """One region with the columns that `design` and `model_data` need."""
    dates = pd.date_range("2025-01-01", periods=len(temp))
    temp = pd.Series(temp, dtype=float)
    return pd.DataFrame(
        {
            "region": "ERCO", "date": dates, "dow": dates.day_of_week, "level": 1e6,
            "temp_mean": temp, "temp_mean_prev": temp.shift(1),
            "holiday": 0, "major_holiday": 0, "near_holiday": 0, "log_lag2": demand_lag,
        }
    )  # fmt: skip


def test_design_measures_change_from_the_known_week():
    x, x_lag = bayes.design(frame([28.0] * 20 + [18.0]))
    # Steady heat is already in `level`, so it has no effect until the weather changes.
    assert x.loc[19, "cool"] == 0
    np.testing.assert_allclose(x.loc[20, "cool"], -1.0)
    assert x_lag.loc[20, "cool"] == 0
    # A full week holds each weekday once, so day effects are relative to 1/7.
    row = x.loc[20, bayes.DAYS]
    assert set(np.round(row.astype(float), 6)) <= {round(-1 / 7, 6), round(6 / 7, 6)}


def test_missing_lag_drops_the_residual_term():
    df = frame(np.linspace(0, 30, 21))
    df.loc[20, "log_lag2"] = np.nan
    data = bayes.model_data(bayes.prepare(df))
    assert data["lag"][-1] == 0 and (data["x_lag"][-1] == 0).all()
    assert (data["x_lag"][-2] != 0).any()


def test_pooled_model_recovers_planted_effects():
    rng = np.random.default_rng(1)
    n = 400
    parts = []
    for i, region in enumerate(bayes.REGION_CODES):
        temp = 15 + 14 * np.sin(np.arange(n) / 58) + rng.normal(0, 3, n)
        part = frame(temp, rng.normal(0, 0.05, n)).assign(region=region)
        part = bayes.prepare(part)
        beta = np.zeros(len(bayes.EFFECTS))
        beta[bayes.EFFECTS.index("cool")] = 0.2 + 0.02 * i
        beta[bayes.EFFECTS.index("sun")] = -0.08
        x, x_lag = part[bayes.X_COLUMNS].to_numpy(), part[bayes.X_LAG_COLUMNS].to_numpy()
        known = part[bayes.X_LAG_COLUMNS].notna().all(axis=1).to_numpy()
        residual = np.where(known, part["log_lag2"] - np.nan_to_num(x_lag) @ beta, 0)
        parts.append(part.assign(target=x @ beta + 0.4 * residual + rng.normal(0, 0.02, len(part))))
    # Shuffled rows check that `fit` sorts regions into the order the model assumes.
    df = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=0)
    trace = bayes.fit(df, pooled=True, draws=300, tune=500)

    means = trace.posterior.mean(("chain", "draw"))
    cool = means["beta"].sel(effect="cool", region=bayes.REGION_CODES).to_numpy()
    np.testing.assert_allclose(cool, 0.2 + 0.02 * np.arange(7), atol=0.03)
    np.testing.assert_allclose(means["beta"].sel(effect="sun"), -0.08, atol=0.01)
    np.testing.assert_allclose(means["phi"], 0.4, atol=0.07)

    q = bayes.predict(trace, df)
    actual = df["level"] * np.exp(df["target"])
    assert 0.86 < actual.between(q[0.05], q[0.95]).mean() < 0.94

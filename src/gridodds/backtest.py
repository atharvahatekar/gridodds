"""Rolling-origin backtest and scores."""

import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from gridodds.baselines import empirical_quantiles, lightgbm_quantiles
from gridodds.config import DEMAND_LAG, QUANTILES
from gridodds.features import add_features


def _lightgbm_fold(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    train = df[df["date"] <= start - pd.Timedelta(days=DEMAND_LAG)]
    test = df[(df["date"] >= start) & (df["date"] < end)]
    return lightgbm_quantiles(train, test)


def _bayes_fold(
    ready: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, model: str
) -> tuple[pd.DataFrame, dict]:
    from gridodds import bayes  # Imported here because PyMC is slow to load.

    train = ready[ready["date"] <= start - pd.Timedelta(days=DEMAND_LAG)]
    test = ready[(ready["date"] >= start) & (ready["date"] < end)]
    trace = bayes.fit(train, pooled=model == "pymc_pooled")
    checks = {"model": model, "fold_start": start, **bayes.diagnostics(trace)}
    return bayes.predict(trace, test), checks


def _bayes_forecasts(df: pd.DataFrame, folds: list[tuple], models: tuple[str, ...]):
    """Run fits in a few processes. Each compiles a model once and uses one core per chain."""
    from gridodds import bayes

    ready = bayes.prepare(df)
    tasks = [(model, start, end) for model in models for start, end in folds]
    jobs = min(3, len(tasks), max(1, (os.cpu_count() or 4) // 4))
    results = Parallel(n_jobs=jobs)(delayed(_bayes_fold)(ready, s, e, m) for m, s, e in tasks)
    forecasts = {
        model: pd.concat([r[0] for r, t in zip(results, tasks, strict=True) if t[0] == model])
        for model in models
    }
    return forecasts, pd.DataFrame([r[1] for r in results])


def run(
    panel: pd.DataFrame,
    test_days: int = 365,
    step: int = 28,
    bayes_models: tuple[str, ...] = ("pymc_separate", "pymc_pooled"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Forecast each of the last `test_days` days, refitting models every `step` days.

    Only days that every model could forecast are kept, so all are scored on the same days.
    Returns the forecasts and the MCMC diagnostics of each Bayesian fit.
    """
    df = add_features(panel)
    stop = df.loc[df["demand"].notna(), "date"].max() + pd.Timedelta(days=1)
    first = stop - pd.Timedelta(days=test_days)
    starts = pd.date_range(first, stop - pd.Timedelta(days=1), freq=f"{step}D")
    folds = [(s, min(s + pd.Timedelta(days=step), stop)) for s in starts]
    jobs = min(len(folds), max(1, (os.cpu_count() or 2) // 2))
    lightgbm = Parallel(n_jobs=jobs)(delayed(_lightgbm_fold)(df, s, e) for s, e in folds)
    forecasts = {
        "seasonal_naive": empirical_quantiles(df, "seasonal_naive"),
        "lightgbm": pd.concat(lightgbm),
        "operator": empirical_quantiles(df, "operator_forecast"),
    }
    checks = pd.DataFrame()
    if bayes_models:
        bayes_forecasts, checks = _bayes_forecasts(df, folds, bayes_models)
        forecasts.update(bayes_forecasts)

    in_test = df["date"].between(first, stop, inclusive="left") & df["scorable"]
    keep = df.index[in_test]
    for quantiles in forecasts.values():
        keep = keep.intersection(quantiles.dropna().index)
    parts = []
    for model, quantiles in forecasts.items():
        part = df.loc[keep, ["region", "date", "demand"]].assign(model=model)
        parts.append(part.join(quantiles.loc[keep].rename(columns=lambda q: f"q{q}")))
    return pd.concat(parts, ignore_index=True), checks


def pinball(actual: np.ndarray, forecast: np.ndarray, quantiles=QUANTILES) -> np.ndarray:
    """Mean pinball loss per row. `forecast` has one column per quantile. Lower is better."""
    error = np.asarray(actual)[:, None] - np.asarray(forecast)
    q = np.asarray(quantiles)
    return np.maximum(q * error, (q - 1) * error).mean(axis=1)


def score(results: pd.DataFrame, by: tuple[str, ...] = ("model",)) -> pd.DataFrame:
    """Scores in percent of actual demand, so that large regions do not dominate."""
    df = results.copy()
    columns = [f"q{q}" for q in QUANTILES]
    df["pinball_pct"] = 100 * pinball(df["demand"], df[columns]) / df["demand"]
    df["mape"] = 100 * (df["q0.5"] - df["demand"]).abs() / df["demand"]
    df["coverage_90"] = 100 * df["demand"].between(df["q0.05"], df["q0.95"])
    df["width_90_pct"] = 100 * (df["q0.95"] - df["q0.05"]) / df["demand"]
    metrics = ["pinball_pct", "mape", "coverage_90", "width_90_pct"]
    table = df.groupby(list(by))[metrics].mean()
    return table.assign(forecasts=df.groupby(list(by)).size())

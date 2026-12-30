"""Baseline probabilistic forecasts. Each returns one column per quantile, in MWh."""

import lightgbm as lgb
import numpy as np
import pandas as pd

from gridodds.config import DEMAND_LAG, QUANTILES
from gridodds.features import FEATURES

# Fixed in advance rather than tuned, so the backtest stays an honest test.
LGBM_PARAMS = {
    "objective": "quantile",
    "learning_rate": 0.05,
    "num_leaves": 15,
    "min_child_samples": 30,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "n_estimators": 300,
    "random_state": 0,
    "verbose": -1,
}


def empirical_quantiles(df: pd.DataFrame, point: str, window: int = 365) -> pd.DataFrame:
    """Spread a point forecast using its own past relative errors, known at issue time.

    The median error also corrects constant offsets. EIA's demand and some operators'
    forecasts cover slightly different loads, so raw operator errors would be unfair.
    """
    error = (df["demand"].where(df["scorable"]) / df[point]).groupby(df["region"])
    columns = {
        q: error.transform(
            lambda s, q=q: s.shift(DEMAND_LAG).rolling(window, min_periods=60).quantile(q)
        )
        for q in QUANTILES
    }
    return pd.DataFrame(columns).mul(df[point], axis=0)


def lightgbm_quantiles(train: pd.DataFrame, test: pd.DataFrame, n_jobs: int = 1) -> pd.DataFrame:
    train = train.dropna(subset=["target"])
    columns = {}
    for q in QUANTILES:
        model = lgb.LGBMRegressor(**LGBM_PARAMS, alpha=q, n_jobs=n_jobs)
        model.fit(train[FEATURES], train["target"], categorical_feature=["region_code", "dow"])
        columns[q] = model.predict(test[FEATURES])
    # Quantiles are fitted separately and can cross; sorting restores their order.
    ordered = np.sort(pd.DataFrame(columns).to_numpy(), axis=1)
    out = pd.DataFrame(ordered, index=test.index, columns=list(QUANTILES))
    return np.exp(out).mul(test["level"], axis=0)

"""The live record: forecasts logged before the fact, then scored when demand is known.

The log is a text file in git, so the commit history shows when each forecast was made.
Entries are only ever added. A forecast that already exists is never replaced.
"""

from pathlib import Path

import pandas as pd

from gridodds.baselines import empirical_quantiles, lightgbm_quantiles
from gridodds.config import DEMAND_LAG, QUANTILES

COLUMNS = [f"q{q}" for q in QUANTILES]
KEY = ["date", "region", "model"]


def read_log(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path, parse_dates=["date"])
    return pd.DataFrame(columns=[*KEY, "issued_at", *COLUMNS]).astype({"date": "datetime64[ns]"})


def baseline_rows(df: pd.DataFrame, target: pd.Timestamp) -> pd.DataFrame:
    """The baselines' forecasts for `target`, made from the same data as the Bayesian one."""
    rows = df[(df["date"] == target) & df["level"].notna()]
    train = df[df["date"] <= target - pd.Timedelta(days=DEMAND_LAG)]
    forecasts = {
        "lightgbm": lightgbm_quantiles(train, rows, n_jobs=2),
        "seasonal_naive": empirical_quantiles(df, "seasonal_naive").loc[rows.index],
    }
    return pd.concat([to_rows(rows, q, model) for model, q in forecasts.items()])


def to_rows(rows: pd.DataFrame, quantiles: pd.DataFrame, model: str) -> pd.DataFrame:
    named = quantiles[list(QUANTILES)].rename(columns=lambda q: f"q{q}")
    return rows[["date", "region"]].assign(model=model).join(named).dropna()


def append(path: Path, new: pd.DataFrame, issued_at: pd.Timestamp) -> int:
    """Add forecasts that are not in the log yet. Returns how many were added."""
    log = read_log(path)
    seen = pd.MultiIndex.from_frame(log[KEY])
    new = new[~pd.MultiIndex.from_frame(new[KEY]).isin(seen)]
    if new.empty:
        return 0
    new = new.assign(issued_at=f"{issued_at:%Y-%m-%dT%H:%MZ}").sort_values(KEY)
    new[COLUMNS] = new[COLUMNS].round(0).astype("int64")
    new["date"] = new["date"].dt.strftime("%Y-%m-%d")
    new = new[[*KEY, "issued_at", *COLUMNS]]
    new.to_csv(path, mode="a", header=not path.exists(), index=False, lineterminator="\n")
    return len(new)


def score_log(df: pd.DataFrame, log: pd.DataFrame) -> pd.DataFrame:
    """Join logged forecasts with actual demand, in the same layout as the backtest.

    The operators' forecasts are only available afterwards, so they are added here. Their spread
    still comes only from errors known at issue time. Demand uses EIA's latest revision.
    """
    actual = df.loc[df["scorable"], ["date", "region", "demand"]]
    logged = log.drop(columns="issued_at").merge(actual, on=["date", "region"])
    days = pd.MultiIndex.from_frame(logged[["date", "region"]].drop_duplicates())
    rows = df[pd.MultiIndex.from_frame(df[["date", "region"]]).isin(days)]
    quantiles = empirical_quantiles(df, "operator_forecast").loc[rows.index]
    operator = to_rows(rows, quantiles, "operator").merge(actual, on=["date", "region"])
    out = pd.concat([logged, operator]) if len(operator) else logged
    return out[["region", "date", "demand", "model", *COLUMNS]].sort_values(KEY)

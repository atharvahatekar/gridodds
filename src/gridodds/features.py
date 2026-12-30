"""Features for target day t, using only what is known when issuing on day t-1."""

import holidays
import numpy as np
import pandas as pd

from gridodds.config import DEMAND_LAG

FEATURES = [
    "region_code", "dow", "holiday", "near_holiday", "sin_year", "cos_year",
    "temp_mean", "temp_min", "temp_max", "temp_mean_prev", "temp_vs_recent",
    "log_lag2", "log_lag7", "log_lag8", "log_lag14",
]  # fmt: skip


MAJOR_HOLIDAYS = (
    "New Year", "Memorial", "Independence", "Labor", "Thanksgiving", "Christmas",
)  # fmt: skip


def add_features(panel: pd.DataFrame) -> pd.DataFrame:
    df = panel.sort_values(["region", "date"]).reset_index(drop=True)
    by_region = df["region"]
    demand = df.groupby(by_region)["demand"]
    temp = df.groupby(by_region)["temp_mean"]

    # The latest complete week of demand sets the level; models predict the ratio to it.
    df["level"] = demand.transform(lambda s: s.shift(DEMAND_LAG).rolling(7, min_periods=5).mean())
    for lag in (2, 7, 8, 14):
        df[f"log_lag{lag}"] = np.log(demand.shift(lag) / df["level"])
    df["target"] = np.log(df["demand"] / df["level"]).where(df["scorable"])
    df["seasonal_naive"] = demand.shift(7)

    df["temp_mean_prev"] = temp.shift(1)
    df["temp_vs_recent"] = df["temp_mean"] - temp.transform(
        lambda s: s.shift(DEMAND_LAG).rolling(7, min_periods=5).mean()
    )

    date = df["date"]
    years = range(date.dt.year.min() - 1, date.dt.year.max() + 2)
    calendar = holidays.country_holidays("US", years=years)
    us = pd.DatetimeIndex(list(calendar))
    df["holiday"] = date.isin(us).astype(int)
    major = [day for day, name in calendar.items() if any(m in name for m in MAJOR_HOLIDAYS)]
    df["major_holiday"] = date.isin(pd.DatetimeIndex(major)).astype(int)
    df["near_holiday"] = (
        date.isin(us + pd.Timedelta(days=1)) | date.isin(us - pd.Timedelta(days=1))
    ).astype(int)
    df["dow"] = date.dt.day_of_week
    angle = 2 * np.pi * date.dt.day_of_year / 365.25
    df["sin_year"], df["cos_year"] = np.sin(angle), np.cos(angle)
    df["region_code"] = by_region.astype("category").cat.codes
    return df

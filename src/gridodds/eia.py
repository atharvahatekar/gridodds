"""Daily demand and the operators' own day-ahead forecasts, from EIA-930."""

import logging
import os

import pandas as pd

from gridodds.config import REGIONS
from gridodds.http import get_json

URL = "https://api.eia.gov/v2/electricity/rto/daily-region-data/data/"
PAGE_SIZE = 5000
log = logging.getLogger(__name__)


def api_key() -> str:
    key = os.environ.get("EIA_API_KEY", "").strip()
    if not key:
        log.warning("EIA_API_KEY is not set; using the rate-limited public DEMO_KEY")
    return key or "DEMO_KEY"


def fetch_demand(region: str, start: str, end: str) -> pd.DataFrame:
    """Return region, date, demand and operator_forecast, both in MWh per local day."""
    key = api_key()
    params = [
        ("api_key", key),
        ("frequency", "daily"),
        ("data[0]", "value"),
        ("facets[respondent][]", region),
        ("facets[timezone][]", REGIONS[region].eia_timezone),
        ("facets[type][]", "D"),
        ("facets[type][]", "DF"),
        ("start", start),
        ("end", end),
        ("sort[0][column]", "period"),
        ("sort[0][direction]", "asc"),
        ("sort[1][column]", "type"),
        ("sort[1][direction]", "asc"),
        ("length", PAGE_SIZE),
    ]
    source = "EIA (DEMO_KEY; set EIA_API_KEY for a higher limit)" if key == "DEMO_KEY" else "EIA"
    rows: list[dict] = []
    while True:
        # EIA limits requests per hour, so waiting a minute would not help.
        body = get_json(URL, [*params, ("offset", len(rows))], source, wait_on_429=False)
        body = body["response"]
        rows += body["data"]
        if not body["data"] or len(rows) >= int(body["total"]):
            break
    return parse_demand(rows, region)


def parse_demand(rows: list[dict], region: str) -> pd.DataFrame:
    if not rows:
        raise RuntimeError(f"EIA returned no rows for {region}")
    raw = pd.DataFrame(rows)
    raw["value"] = pd.to_numeric(raw["value"], errors="coerce")
    wide = raw.pivot(index="period", columns="type", values="value").reindex(columns=["D", "DF"])
    return pd.DataFrame(
        {
            "region": region,
            "date": pd.to_datetime(wide.index),
            "demand": wide["D"].to_numpy(),
            "operator_forecast": wide["DF"].to_numpy(),
        }
    )


def mask_bad_values(df: pd.DataFrame) -> pd.DataFrame:
    """Blank out reporting errors: values under half or over double the recent median.

    The median uses only earlier days, so the rule behaves the same live and in a backtest.
    """
    df = df.sort_values(["region", "date"]).copy()
    typical = df.groupby("region")["demand"].transform(
        lambda s: s.shift(1).rolling(28, min_periods=7).median()
    )
    for column in ("demand", "operator_forecast"):
        ratio = df[column] / typical
        bad = (df[column] <= 0) | (ratio < 0.5) | (ratio > 2)
        if bad.any():
            log.info("Masked %d implausible %s values", bad.sum(), column)
        df.loc[bad, column] = float("nan")
    return mask_stuck_values(df)


def mask_stuck_values(df: pd.DataFrame) -> pd.DataFrame:
    """Blank out days whose average hourly demand exactly repeats the day before.

    Southwest Power Pool's feed sometimes freezes and is filled with one constant for days.
    The first day of a freeze can only be recognised a day later, so it stays in `demand`,
    as it would live, but `scorable` marks it as unfit for training targets and scoring.
    """
    df = df.copy()
    df["scorable"] = df["demand"].notna()
    for region, rows in df.groupby("region"):
        # Clock changes make some days 23 or 25 hours long.
        midnight = rows["date"].dt.tz_localize(REGIONS[region].timezone)
        next_day = (rows["date"] + pd.Timedelta(days=1)).dt.tz_localize(REGIONS[region].timezone)
        hourly = rows["demand"] / ((next_day - midnight) / pd.Timedelta(hours=1))
        repeat = (hourly - hourly.shift(1)).abs() < 0.1
        starts_freeze = repeat.shift(-1, fill_value=False)
        df.loc[rows.index[repeat], "demand"] = float("nan")
        df.loc[rows.index[repeat | starts_freeze], "scorable"] = False
        if repeat.any():
            log.info("Masked %d stuck demand values in %s", repeat.sum(), region)
    return df

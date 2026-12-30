"""Temperature forecasts as they stood two days ahead, from Open-Meteo's archive.

`temperature_2m_previous_day2` is the forecast made about 48 hours before each hour. For
target day t that run dates from day t-2, so it always exists when we issue on day t-1.
Observed temperatures would leak the future into the backtest.
"""

import pandas as pd

from gridodds.config import REGIONS
from gridodds.http import get_json

URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
VARIABLE = "temperature_2m_previous_day2"


def fetch_weather(region: str, start: str, end: str) -> pd.DataFrame:
    spec = REGIONS[region]
    params = {
        "latitude": ",".join(str(c[0]) for c in spec.cities),
        "longitude": ",".join(str(c[1]) for c in spec.cities),
        "hourly": VARIABLE,
        "timezone": spec.timezone,
        "start_date": start,
        "end_date": end,
    }
    payload = get_json(URL, params, "Open-Meteo")
    return parse_weather(payload, region)


def parse_weather(payload: list[dict], region: str) -> pd.DataFrame:
    """Weight cities into one hourly series, then summarise each local day."""
    weights = [c[2] for c in REGIONS[region].cities]
    hourly = sum(
        w * pd.Series(p["hourly"][VARIABLE], index=pd.to_datetime(p["hourly"]["time"]), dtype=float)
        for w, p in zip(weights, payload, strict=True)
    )
    grouped = hourly.groupby(hourly.index.normalize())
    daily = grouped.agg(["mean", "min", "max"]).add_prefix("temp_")
    daily = daily[grouped.count() >= 20]
    return daily.rename_axis("date").reset_index().assign(region=region)

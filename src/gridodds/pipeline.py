"""Download, cache and combine demand and weather into one region-by-day panel."""

import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from gridodds.config import DATA_DIR, REGIONS, START_DATE
from gridodds.eia import fetch_demand, mask_bad_values
from gridodds.weather import fetch_weather

REFRESH_DAYS = 30  # EIA revises recent values, so always download these again.
log = logging.getLogger(__name__)


def _cached(name: str, fetch, region: str, end: pd.Timestamp, data_dir: Path) -> pd.DataFrame:
    path = data_dir / "raw" / f"{name}_{region}.parquet"
    old = pd.read_parquet(path) if path.exists() else None
    start = pd.Timestamp(START_DATE)
    if old is not None and len(old):
        start = max(start, old["date"].max() - pd.Timedelta(days=REFRESH_DAYS))
    new = fetch(region, f"{start:%Y-%m-%d}", f"{end:%Y-%m-%d}")
    if old is not None:
        new = pd.concat([old[old["date"] < start], new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_parquet(path, index=False)
    log.info("%s %s: %d days", name, region, len(new))
    return new


def date_limits(now: pd.Timestamp, timezone: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Last complete demand day in the region, and the forecast day shared by all regions.

    Just after midnight in New York it is still yesterday in California. Its last complete day
    is then one day older, but it must get a forecast for the same date as everyone else.
    """
    local = now.tz_convert(timezone).tz_localize(None).normalize()
    eastern = now.tz_convert("America/New_York").tz_localize(None).normalize()
    return local - pd.Timedelta(days=1), eastern + pd.Timedelta(days=1)


def _load_region(region: str, data_dir: Path) -> pd.DataFrame:
    yesterday, tomorrow = date_limits(pd.Timestamp.now("UTC"), REGIONS[region].timezone)
    demand = _cached("demand", fetch_demand, region, yesterday, data_dir)
    weather = _cached("weather", fetch_weather, region, tomorrow, data_dir)
    return combine(demand, weather, tomorrow)


def combine(demand: pd.DataFrame, weather: pd.DataFrame, end: pd.Timestamp) -> pd.DataFrame:
    """Join on a gap-free calendar, so that a shift by n rows is always n days."""
    days = pd.DataFrame({"date": pd.date_range(START_DATE, end)})
    region = demand["region"].iloc[0]
    out = days.merge(demand.drop(columns="region"), how="left", on="date")
    out = out.merge(weather.drop(columns="region"), how="left", on="date")
    return out.assign(region=region)


def update(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    with ThreadPoolExecutor(max_workers=4) as pool:
        parts = list(pool.map(lambda r: _load_region(r, data_dir), REGIONS))
    panel = mask_bad_values(pd.concat(parts, ignore_index=True)).reset_index(drop=True)
    panel.to_parquet(data_dir / "panel.parquet", index=False)
    return panel

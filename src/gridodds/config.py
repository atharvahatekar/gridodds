"""Regions, dates and shared constants."""

from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path("data")  # Raw downloads, not in git.
ARTIFACTS_DIR = Path("artifacts")  # Small result files that the app reads.
# Open-Meteo's archive of past forecasts starts in early 2024 for most models.
START_DATE = "2024-02-01"

# A forecast for day t is issued during day t-1, when demand is complete through day t-2.
DEMAND_LAG = 2

QUANTILES = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)


@dataclass(frozen=True)
class Region:
    name: str
    eia_timezone: str
    timezone: str
    # (latitude, longitude, weight): large load centres with rough population weights.
    cities: tuple[tuple[float, float, float], ...]


REGIONS = {
    "ERCO": Region(
        "ERCOT (Texas)",
        "Central",
        "America/Chicago",
        ((32.78, -96.80, 0.5), (29.76, -95.37, 0.5)),
    ),
    "CISO": Region(
        "California ISO",
        "Pacific",
        "America/Los_Angeles",
        ((34.05, -118.24, 0.6), (37.34, -121.89, 0.4)),
    ),
    "PJM": Region(
        "PJM (Mid-Atlantic)",
        "Eastern",
        "America/New_York",
        ((39.95, -75.17, 0.4), (38.91, -77.04, 0.3), (39.96, -83.00, 0.3)),
    ),
    "MISO": Region(
        "MISO (Midwest)",
        "Central",
        "America/Chicago",
        ((42.33, -83.05, 0.4), (44.98, -93.27, 0.3), (29.95, -90.07, 0.3)),
    ),
    "SWPP": Region(
        "Southwest Power Pool",
        "Central",
        "America/Chicago",
        ((39.10, -94.58, 0.5), (35.47, -97.52, 0.5)),
    ),
    "NYIS": Region(
        "New York ISO",
        "Eastern",
        "America/New_York",
        ((40.71, -74.01, 0.7), (42.89, -78.88, 0.3)),
    ),
    "ISNE": Region(
        "ISO New England",
        "Eastern",
        "America/New_York",
        ((42.36, -71.06, 0.7), (41.77, -72.67, 0.3)),
    ),
}

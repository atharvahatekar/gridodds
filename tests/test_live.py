import numpy as np
import pandas as pd
import pytest

from gridodds import live
from gridodds.config import QUANTILES
from gridodds.features import add_features
from gridodds.publish import FINE_QUANTILES, check_sampling

TARGET = pd.Timestamp("2025-02-14")


@pytest.fixture
def panel():
    """Two regions with demand known through two days before the target."""
    dates = pd.date_range("2024-02-01", TARGET)
    rng = np.random.default_rng(0)
    parts = []
    for region in ("ERCO", "PJM"):
        demand = 1e6 * rng.normal(1, 0.03, len(dates))
        demand[dates > TARGET - pd.Timedelta(days=2)] = np.nan
        parts.append(
            pd.DataFrame(
                {
                    "region": region, "date": dates, "demand": demand,
                    "operator_forecast": demand * 1.01, "scorable": ~np.isnan(demand),
                    "temp_mean": 10.0, "temp_min": 5.0, "temp_max": 15.0,
                }
            )
        )  # fmt: skip
    return pd.concat(parts, ignore_index=True)


def test_log_never_changes_an_existing_forecast(panel, tmp_path):
    path = tmp_path / "log.csv"
    rows = live.baseline_rows(add_features(panel), TARGET)
    assert live.append(path, rows, pd.Timestamp("2025-02-13 14:00")) == 4
    first = path.read_text()

    changed = rows.assign(**{c: rows[c] * 2 for c in live.COLUMNS})
    assert live.append(path, changed, pd.Timestamp("2025-02-13 18:00")) == 0
    assert path.read_text() == first

    late = changed.assign(model="late_model")
    assert live.append(path, late, pd.Timestamp("2025-02-13 18:00")) == 4
    assert path.read_text().startswith(first)


def test_forecasts_are_scored_only_once_demand_is_known(panel, tmp_path):
    path = tmp_path / "log.csv"
    assert live.score_log(add_features(panel), live.read_log(path)).empty
    rows = live.baseline_rows(add_features(panel), TARGET)
    live.append(path, rows, pd.Timestamp("2025-02-13 14:00"))
    log = live.read_log(path)
    assert live.score_log(add_features(panel), log).empty

    day = panel["date"] == TARGET
    panel.loc[day, ["demand", "operator_forecast"]] = [1.1e6, 1.05e6]
    panel.loc[day & (panel["region"] == "ERCO"), "scorable"] = True
    results = live.score_log(add_features(panel), log)
    assert set(results["region"]) == {"ERCO"}  # PJM's demand is marked as unreliable.
    assert set(results["model"]) == {"lightgbm", "seasonal_naive", "operator"}
    assert (results["demand"] == 1.1e6).all()
    logged = log[(log["region"] == "ERCO") & (log["model"] == "lightgbm")]
    scored = results[results["model"] == "lightgbm"]
    assert (logged[live.COLUMNS].to_numpy() == scored[live.COLUMNS].to_numpy()).all()


def test_logged_levels_are_among_the_published_ones():
    assert set(QUANTILES) <= set(FINE_QUANTILES)


def test_bad_sampling_blocks_publishing():
    check_sampling({"max_rhat": 1.01, "divergences": 2})
    with pytest.raises(RuntimeError, match="did not converge"):
        check_sampling({"max_rhat": 1.2, "divergences": 0})

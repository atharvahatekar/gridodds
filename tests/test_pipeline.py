import numpy as np
import pandas as pd
import pytest

from gridodds import backtest
from gridodds.config import QUANTILES
from gridodds.eia import mask_bad_values, mask_stuck_values, parse_demand
from gridodds.features import FEATURES, add_features
from gridodds.pipeline import date_limits
from gridodds.weather import VARIABLE, parse_weather


@pytest.fixture
def panel():
    dates = pd.date_range("2024-02-01", periods=300)
    rng = np.random.default_rng(0)
    parts = []
    for i, region in enumerate(["ERCO", "PJM"]):
        temp = 15 + 10 * np.sin(np.arange(300) / 58) + rng.normal(0, 2, 300)
        demand = 1e6 * (i + 1) * (1 + 0.01 * np.abs(temp - 18)) * rng.normal(1, 0.02, 300)
        parts.append(
            pd.DataFrame(
                {
                    "region": region, "date": dates, "demand": demand,
                    "operator_forecast": demand * rng.normal(1, 0.02, 300),
                    "scorable": True,
                    "temp_mean": temp, "temp_min": temp - 5, "temp_max": temp + 5,
                }
            )
        )  # fmt: skip
    return pd.concat(parts, ignore_index=True)


def test_features_ignore_demand_unknown_at_issue_time(panel):
    target = panel["date"].max() - pd.Timedelta(days=10)
    changed = panel.copy()
    changed.loc[changed["date"] >= target - pd.Timedelta(days=1), "demand"] *= 1.7
    before, after = add_features(panel), add_features(changed)
    columns = [*FEATURES, "level", "seasonal_naive"]
    day = before["date"] == target
    pd.testing.assert_frame_equal(before.loc[day, columns], after.loc[day, columns])


def test_backtest_forecasts_ignore_unknown_demand(panel):
    """The first test day may only depend on demand up to two days earlier."""
    first = panel["date"].max() - pd.Timedelta(days=13)
    changed = panel.copy()
    late = changed["date"] >= first - pd.Timedelta(days=1)
    changed.loc[late, "demand"] *= 1.3
    a, _ = backtest.run(panel, test_days=14, step=14, bayes_models=("pymc_separate",))
    b, _ = backtest.run(changed, test_days=14, step=14, bayes_models=("pymc_separate",))
    columns = ["region", "model", *[f"q{q}" for q in QUANTILES]]
    a, b = (r.loc[r["date"] == first, columns].reset_index(drop=True) for r in (a, b))
    assert len(a) == 8
    pd.testing.assert_frame_equal(a, b)


def test_backtest_scores_all_models_on_the_same_days(panel):
    panel.loc[panel["date"] == panel["date"].max(), "operator_forecast"] = np.nan
    results, _ = backtest.run(panel, test_days=14, step=14, bayes_models=())
    assert (backtest.score(results)["forecasts"] == 26).all()
    q = results[[f"q{q}" for q in QUANTILES]].to_numpy()
    assert (np.diff(q, axis=1) >= 0).all()


def test_pinball_known_values():
    loss = backtest.pinball(np.array([10.0, 10.0]), np.array([[8.0], [12.0]]), (0.9,))
    np.testing.assert_allclose(loss, [1.8, 0.2])


def test_mask_bad_values(panel):
    panel.loc[100, "demand"] = panel.loc[100, "demand"] * 10
    panel.loc[120, "operator_forecast"] = 0
    out = mask_bad_values(panel)
    assert np.isnan(out.loc[100, "demand"]) and np.isnan(out.loc[120, "operator_forecast"])
    assert out[["demand", "operator_forecast"]].isna().sum().sum() == 2


def test_stuck_values_are_masked_across_a_clock_change():
    dates = pd.date_range("2026-03-06", periods=5)  # 8 March has 23 hours
    demand = [800.0, 720.0, 690.0, 720.0, 750.0]
    out = mask_stuck_values(pd.DataFrame({"region": "SWPP", "date": dates, "demand": demand}))
    assert out["demand"].isna().tolist() == [False, False, True, True, False]
    assert out["scorable"].tolist() == [True, False, False, False, True]


def test_regions_share_a_target_day_when_their_local_dates_differ():
    now = pd.Timestamp("2026-12-30 07:30", tz="UTC")  # 02:30 in New York, 23:30 in Los Angeles
    east, west = (date_limits(now, tz) for tz in ("America/New_York", "America/Los_Angeles"))
    assert east == (pd.Timestamp("2026-12-29"), pd.Timestamp("2026-12-31"))
    assert west == (pd.Timestamp("2026-12-28"), pd.Timestamp("2026-12-31"))


def test_parse_demand_handles_strings_and_missing_types():
    rows = [
        {"period": "2024-02-01", "type": "D", "value": "100"},
        {"period": "2024-02-01", "type": "DF", "value": "90"},
        {"period": "2024-02-02", "type": "D", "value": None},
    ]
    out = parse_demand(rows, "ERCO")
    assert out["demand"].iloc[0] == 100 and out["operator_forecast"].iloc[0] == 90
    assert out.loc[1, ["demand", "operator_forecast"]].isna().all()


def test_parse_weather_weights_cities_and_drops_partial_days():
    times = [f"{t:%Y-%m-%dT%H:%M}" for t in pd.date_range("2024-02-01", periods=30, freq="h")]
    payload = [{"hourly": {"time": times, VARIABLE: [v] * 30}} for v in (10.0, 20.0)]
    out = parse_weather(payload, "ERCO")
    assert len(out) == 1 and out["temp_mean"].iloc[0] == 15

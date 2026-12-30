"""Fit on all data, forecast tomorrow, and save the small files that the app reads."""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from gridodds import bayes, live
from gridodds.config import ARTIFACTS_DIR, REGIONS
from gridodds.features import add_features

# Plain floats, so that the backtest's levels can be looked up among them.
FINE_QUANTILES = tuple(i / 100 for i in range(1, 100))
logger = logging.getLogger(__name__)


def temperature_response(trace) -> pd.DataFrame:
    """Percent change in demand at each temperature, relative to a mild 17 C day.

    Assumes that the day before was equally warm, so both days' effects are included.
    """
    temps = pd.Series(np.arange(-15.0, 36.0))
    today = bayes.temperature_effects(temps)
    effects = np.zeros((len(temps), len(bayes.EFFECTS)))
    for name, values in today.items():
        effects[:, bayes.EFFECTS.index(name)] = values
    effects[:, bayes.EFFECTS.index("heat_prev")] = today["heat"]
    effects[:, bayes.EFFECTS.index("cool_prev")] = today["cool"]
    beta = trace.posterior["beta"].stack(sample=("chain", "draw"))
    beta = beta.transpose("sample", "region", "effect").to_numpy()
    percent = 100 * np.expm1(np.einsum("srk,tk->srt", beta, effects))
    low, mid, high = np.quantile(percent, [0.05, 0.5, 0.95], axis=0)
    return pd.concat(
        pd.DataFrame({"region": r, "temp": temps, "low": low[i], "mid": mid[i], "high": high[i]})
        for i, r in enumerate(bayes.REGION_CODES)
    )


def check_sampling(diagnostics: dict) -> None:
    """Stop before publishing a forecast from a fit that did not converge."""
    if diagnostics["max_rhat"] > 1.05 or diagnostics["divergences"] > 40:
        raise RuntimeError(f"The sampler did not converge, so nothing was published: {diagnostics}")


def publish(panel: pd.DataFrame, out: Path = ARTIFACTS_DIR) -> pd.DataFrame | None:
    """Score past forecasts, then forecast tomorrow unless that is already done.

    Returns the new forecast, or None if every possible region already had one.
    """
    out.mkdir(exist_ok=True)
    log_path = out / "live_forecasts.csv"
    df = add_features(panel)
    log = live.read_log(log_path)
    live.score_log(df, log).to_csv(
        out / "live_results.csv", index=False, date_format="%Y-%m-%d", lineterminator="\n"
    )
    recent = df[df["date"] >= panel["date"].max() - pd.Timedelta(days=45)]
    recent = recent[recent["scorable"]]
    recent[["region", "date", "demand"]].to_parquet(out / "recent.parquet", index=False)

    ready = bayes.prepare(df)
    target = panel["date"].max()  # The pipeline ends the panel at tomorrow.
    rows = ready[ready["date"] == target]
    if rows.empty:
        raise RuntimeError(f"No region can be forecast for {target:%Y-%m-%d}: inputs are missing")
    missing = sorted(set(REGIONS) - set(rows["region"]))
    if missing:
        logger.warning("No forecast for %s: inputs are missing", ", ".join(missing))
    done = log[(log["date"] == target) & (log["model"] == "pymc_pooled")]
    if set(rows["region"]) <= set(done["region"]):
        return None

    issued_at = pd.Timestamp.now("UTC")
    trace = bayes.fit(ready[ready["date"] < target], pooled=True)
    diagnostics = bayes.diagnostics(trace)
    check_sampling(diagnostics)
    quantiles = bayes.predict(trace, rows, FINE_QUANTILES)
    new = pd.concat([live.to_rows(rows, quantiles, "pymc_pooled"), live.baseline_rows(df, target)])
    live.append(log_path, new, issued_at)

    forecast = rows[["region", "date", "temp_mean"]].join(
        quantiles.rename(columns=lambda q: f"q{q:.2f}")
    )
    forecast.to_parquet(out / "forecast.parquet", index=False)
    temperature_response(trace).to_parquet(out / "temperature.parquet", index=False)
    meta = {
        "target_date": f"{target:%Y-%m-%d}",
        "created_at": f"{issued_at:%Y-%m-%d %H:%M} UTC",
        "demand_through": f"{recent['date'].max():%Y-%m-%d}",
        "training_rows": int(ready["target"].notna().sum()),
        "regions": {code: region.name for code, region in REGIONS.items()},
        "diagnostics": diagnostics,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return forecast

"""Fit on all data, forecast tomorrow, and save the small files that the app reads."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from gridodds import bayes
from gridodds.config import ARTIFACTS_DIR, REGIONS
from gridodds.features import add_features

FINE_QUANTILES = tuple(np.round(np.arange(0.01, 1.0, 0.01), 2))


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


def publish(panel: pd.DataFrame, out: Path = ARTIFACTS_DIR) -> pd.DataFrame:
    out.mkdir(exist_ok=True)
    df = add_features(panel)
    ready = bayes.prepare(df)
    target = panel["date"].max()  # The pipeline ends the panel at tomorrow.
    rows = ready[ready["date"] == target]
    missing = set(REGIONS) - set(rows["region"])
    if missing:
        raise RuntimeError(f"No forecast possible for {sorted(missing)}: inputs are missing")
    trace = bayes.fit(ready[ready["date"] < target], pooled=True)
    quantiles = bayes.predict(trace, rows, FINE_QUANTILES)
    forecast = rows[["region", "date", "temp_mean"]].join(
        quantiles.rename(columns=lambda q: f"q{q:.2f}")
    )
    forecast.to_parquet(out / "forecast.parquet", index=False)

    recent = df[df["date"] >= target - pd.Timedelta(days=45)]
    recent = recent[recent["scorable"]]
    recent[["region", "date", "demand"]].to_parquet(out / "recent.parquet", index=False)
    temperature_response(trace).to_parquet(out / "temperature.parquet", index=False)
    meta = {
        "target_date": f"{target:%Y-%m-%d}",
        "created_at": f"{pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC",
        "demand_through": f"{recent['date'].max():%Y-%m-%d}",
        "training_rows": int(ready["target"].notna().sum()),
        "regions": {code: region.name for code, region in REGIONS.items()},
        "diagnostics": bayes.diagnostics(trace),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return forecast

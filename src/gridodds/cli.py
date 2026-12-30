"""Command line: `gridodds update`, `gridodds backtest` and `gridodds publish`."""

import argparse
import logging

import pandas as pd
from dotenv import load_dotenv

from gridodds import pipeline
from gridodds.config import ARTIFACTS_DIR, DATA_DIR


def main() -> None:
    parser = argparse.ArgumentParser(prog="gridodds")
    parser.add_argument(
        "command",
        choices=["update", "backtest", "publish"],
        help="update: download data; backtest: score all models; publish: forecast for the app",
    )
    command = parser.parse_args().command
    load_dotenv(".env")
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if command == "update":
        panel = pipeline.update()
        print(panel.groupby("region")[["demand", "operator_forecast", "temp_mean"]].count())
        return
    path = DATA_DIR / "panel.parquet"
    if not path.exists():
        raise SystemExit("No data yet. Run `gridodds update` first.")
    panel = pd.read_parquet(path)
    ARTIFACTS_DIR.mkdir(exist_ok=True)

    if command == "publish":
        from gridodds.publish import publish  # Imported here because PyMC is slow to load.

        forecast = publish(panel)
        if forecast is None:
            print("Tomorrow is already forecast. Scores are up to date.")
            return
        print(forecast[["region", "date", "q0.05", "q0.50", "q0.95"]].round(0).to_string())
        return

    from gridodds import backtest

    results, checks = backtest.run(panel)
    results.to_parquet(ARTIFACTS_DIR / "backtest.parquet", index=False)
    checks.to_parquet(ARTIFACTS_DIR / "backtest_checks.parquet", index=False)
    print(backtest.score(results).round(2).to_string())
    print("\nPinball loss by region (% of demand)")
    by_region = backtest.score(results, ("region", "model"))["pinball_pct"].unstack()
    print(by_region.round(2).to_string())
    print("\nWorst MCMC diagnostics over all refits")
    print(
        checks.groupby("model")
        .agg(
            {"max_rhat": "max", "min_ess_bulk": "min", "min_ess_tail": "min", "divergences": "sum"}
        )
        .round(3)
        .to_string()
    )

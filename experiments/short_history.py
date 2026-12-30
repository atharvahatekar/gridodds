"""When does partial pooling help? Forecast each region as if its history had just begun.

One region at a time keeps only its last 90 days of training data (July to October), while the
others keep everything. Both models then forecast the next 84 days, into a winter that the
region's own data has never seen. Uses 2025 data, before the main backtest's test year.
"""

import pandas as pd
from joblib import Parallel, delayed

from gridodds import backtest, bayes
from gridodds.config import DATA_DIR, DEMAND_LAG, QUANTILES, REGIONS
from gridodds.features import add_features

START = pd.Timestamp("2025-10-06")
HISTORY, HORIZON = 90, 84


def run(ready: pd.DataFrame, region: str | None) -> pd.DataFrame:
    """Pooled model for one shortened region, or the separate model (None) for all at once."""
    cutoff = START - pd.Timedelta(days=DEMAND_LAG)
    short = ready["date"] > cutoff - pd.Timedelta(days=HISTORY)
    shortened = ready["region"].isin([region] if region else list(REGIONS))
    train = ready[(ready["date"] <= cutoff) & (short | ~shortened)]
    in_horizon = ready["date"].between(START, START + pd.Timedelta(days=HORIZON - 1))
    test = ready[in_horizon & shortened & ready["scorable"]]
    quantiles = bayes.predict(bayes.fit(train, pooled=region is not None), test)
    out = test[["region", "date", "demand"]].assign(model="pooled" if region else "separate")
    return out.join(quantiles.rename(columns=lambda q: f"q{q}"))


if __name__ == "__main__":
    panel = pd.read_parquet(DATA_DIR / "panel.parquet")
    ready = bayes.prepare(add_features(panel[panel["date"] < "2025-12-30"]))
    parts = Parallel(n_jobs=3)(delayed(run)(ready, region) for region in [None, *REGIONS])
    results = pd.concat(parts)
    assert results[[f"q{q}" for q in QUANTILES]].notna().all().all()
    print(backtest.score(results).round(2).to_string())
    print(backtest.score(results, ("region", "model"))["pinball_pct"].unstack().round(2))

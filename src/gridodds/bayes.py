"""Bayesian dynamic regression in PyMC, with or without pooling across regions.

The target is log demand relative to the latest known week (`level`):

    target[t] = alpha + x[t] @ beta + phi * residual[t-2] + Student-t noise

`x[t]` holds the effects of day t minus their average over the days behind `level`. If last
week was hot, that heat is already in `level`, so only the change in heat should count.
`residual[t-2]` is what the same effects failed to explain on the latest known day.
"""

import os
from functools import lru_cache

os.environ.setdefault("PYTENSOR_FLAGS", "cxx=")  # We compile with numba, so skip the g++ check.

import arviz as az  # noqa: E402
import numpy as np  # noqa: E402
import nutpie  # noqa: E402
import pandas as pd  # noqa: E402
import pymc as pm  # noqa: E402
import pytensor.tensor as pt  # noqa: E402

from gridodds.config import DEMAND_LAG, QUANTILES, REGIONS  # noqa: E402

DAYS = ["mon", "tue", "thu", "fri", "sat", "sun"]  # Wednesday is the reference day.
WEATHER = ["heat", "deep_cold", "cool", "extreme_heat", "heat_prev", "cool_prev"]
EFFECTS = [*WEATHER, "holiday", "major_holiday", "near_holiday", *DAYS]
# Effects that each region's own data measures well. See the note in `build_model`.
STRONG = ["heat", "cool", "cool_prev", "sat", "sun"]
WEAK = [name for name in EFFECTS if name not in STRONG]
X_COLUMNS = [f"x_{name}" for name in EFFECTS]
X_LAG_COLUMNS = [f"xlag_{name}" for name in EFFECTS]
REGION_CODES = list(REGIONS)


def temperature_effects(temp: pd.Series) -> dict[str, pd.Series]:
    """Piecewise-linear heating and cooling, in units of 10 degrees C."""
    return {
        "heat": (16 - temp).clip(lower=0) / 10,
        "deep_cold": (3 - temp).clip(lower=0) / 10,
        "cool": (temp - 18).clip(lower=0) / 10,
        "extreme_heat": (temp - 25).clip(lower=0) / 10,
    }


def design(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Effects on day t and on the latest known day, both relative to the `level` week.

    `df` is the output of `add_features`: sorted, with one row per region and calendar day.
    """
    raw = pd.DataFrame(temperature_effects(df["temp_mean"]))
    previous = temperature_effects(df["temp_mean_prev"])
    raw["heat_prev"], raw["cool_prev"] = previous["heat"], previous["cool"]
    for name in ("holiday", "major_holiday", "near_holiday"):
        raw[name] = df[name].astype(float)
    for name, number in zip(DAYS, (0, 1, 3, 4, 5, 6), strict=True):
        raw[name] = (df["dow"] == number).astype(float)
    raw = raw[EFFECTS]
    grouped = raw.groupby(df["region"])
    week = grouped.transform(lambda s: s.shift(DEMAND_LAG).rolling(7, min_periods=5).mean())
    return raw - week, grouped.shift(DEMAND_LAG) - week


def model_data(df: pd.DataFrame) -> dict[str, np.ndarray]:
    x, x_lag, lag = df[X_COLUMNS], df[X_LAG_COLUMNS], df["log_lag2"]
    known = lag.notna() & x_lag.notna().all(axis=1)  # Without a lag, drop the residual term.
    return {
        "x": x.to_numpy(float),
        "x_lag": x_lag.where(known, 0.0).to_numpy(float),
        "lag": lag.where(known, 0.0).to_numpy(float),
        "region_idx": df["region"].map(REGION_CODES.index).to_numpy("int64"),
    }


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Attach the effect columns and drop rows that cannot be forecast."""
    x, x_lag = design(df)
    out = df.join(x.add_prefix("x_")).join(x_lag.add_prefix("xlag_"))
    return out.dropna(subset=[*X_COLUMNS, "level"])


def build_model(pooled: bool, data: dict[str, np.ndarray], y: np.ndarray) -> pm.Model:
    coords = {"region": REGION_CODES, "effect": EFFECTS, "strong": STRONG, "weak": WEAK}
    scale = np.where(np.isin(EFFECTS, WEATHER), 0.2, 0.1)
    with pm.Model(coords=coords) as model:
        x, x_lag = pm.Data("x", data["x"]), pm.Data("x_lag", data["x_lag"])
        lag, idx = pm.Data("lag", data["lag"]), pm.Data("region_idx", data["region_idx"])
        observed = pm.Data("y", y)
        if pooled:
            # NUTS needs the centred form for effects the data measures well and the
            # non-centred form for the rest. Using one form for all of them caused divergences.
            beta_mu = pm.Normal("beta_mu", 0, scale, dims="effect")
            beta_sd = pm.Gamma("beta_sd", 2, 4 / scale, dims="effect")
            strong = [EFFECTS.index(name) for name in STRONG]
            weak = [EFFECTS.index(name) for name in WEAK]
            beta_strong = pm.Normal(
                "beta_strong", beta_mu[strong], beta_sd[strong], dims=("region", "strong")
            )
            beta_z = pm.Normal("beta_z", 0, 1, dims=("region", "weak"))
            beta_weak = beta_mu[weak] + beta_sd[weak] * beta_z
            order = np.argsort(strong + weak)
            beta = pm.Deterministic(
                "beta",
                pt.concatenate([beta_strong, beta_weak], axis=1)[:, order],
                dims=("region", "effect"),
            )
            phi_mu, phi_sd = pm.Normal("phi_mu", 0.5, 0.25), pm.Gamma("phi_sd", 2, 20)
            phi = pm.Normal("phi", phi_mu, phi_sd, dims="region")
            log_sigma_mu = pm.Normal("log_sigma_mu", np.log(0.03), 0.5)
            log_sigma_sd = pm.Gamma("log_sigma_sd", 2, 6)
            sigma = pm.LogNormal("sigma", log_sigma_mu, log_sigma_sd, dims="region")
        else:
            beta = pm.Normal("beta", 0, scale, dims=("region", "effect"))
            phi = pm.Normal("phi", 0.5, 0.25, dims="region")
            sigma = pm.LogNormal("sigma", np.log(0.03), 0.5, dims="region")
        alpha = pm.Normal("alpha", 0, 0.02, dims="region")
        nu = pm.Gamma("nu", 2, 0.1)
        # Rows are sorted by region. One matrix product per region is much faster than
        # indexing `beta` by row, which would copy a full-size array at every step.
        ends = pt.extra_ops.cumsum(pt.stack([pt.eq(idx, i).sum() for i in range(len(REGIONS))]))
        blocks = []
        for i in range(len(REGIONS)):
            rows = slice(ends[i - 1] if i else 0, ends[i])
            residual = lag[rows] - x_lag[rows] @ beta[i]
            blocks.append(alpha[i] + x[rows] @ beta[i] + phi[i] * residual)
        mu = pt.concatenate(blocks)
        pm.StudentT("obs", nu=nu, mu=mu, sigma=sigma[idx], observed=observed)
    return model


@lru_cache(maxsize=2)
def _compiled(pooled: bool):
    """Compile once per process; each refit then only swaps in new data."""
    rows, k = 2, len(EFFECTS)
    dummy = {
        "x": np.zeros((rows, k)), "x_lag": np.zeros((rows, k)),
        "lag": np.zeros(rows), "region_idx": np.zeros(rows, "int64"),
    }  # fmt: skip
    return nutpie.compile_pymc_model(build_model(pooled, dummy, np.zeros(rows)), backend="numba")


def fit(train: pd.DataFrame, pooled: bool, draws: int | None = None, tune: int | None = None):
    """Sample with NUTS. Pooling makes the posterior harder to explore, so it gets longer runs."""
    train = train[train["target"].notna()]
    train = train.sort_values("region", key=lambda s: s.map(REGION_CODES.index), kind="stable")
    model = _compiled(pooled).with_data(**model_data(train), y=train["target"].to_numpy(float))
    default = 1000 if pooled else 600
    return nutpie.sample(
        model, draws=draws or default, tune=tune or default, chains=4, cores=4, seed=0,
        target_accept=0.95 if pooled else 0.9, progress_bar=False, save_warmup=False,
    )  # fmt: skip


def predict(trace, rows: pd.DataFrame, quantiles=QUANTILES, seed: int = 0) -> pd.DataFrame:
    """Posterior predictive quantiles in MWh."""
    posterior = trace.posterior.stack(sample=("chain", "draw"))
    data = model_data(rows)
    idx = data["region_idx"]
    beta = posterior["beta"].transpose("sample", "region", "effect").to_numpy()
    alpha, phi, sigma = (
        posterior[name].transpose("sample", "region").to_numpy()[:, idx]
        for name in ("alpha", "phi", "sigma")
    )
    today = np.einsum("srk,rk->sr", beta[:, idx], data["x"])
    lagged = np.einsum("srk,rk->sr", beta[:, idx], data["x_lag"])
    # Rows without a known lag have lag = x_lag = 0, so their residual is zero.
    mu = alpha + today + phi * (data["lag"] - lagged)
    noise = np.random.default_rng(seed).standard_t(posterior["nu"].to_numpy()[:, None], mu.shape)
    values = np.quantile(mu + sigma * noise, quantiles, axis=0).T
    return np.exp(pd.DataFrame(values, rows.index, list(quantiles))).mul(rows["level"], axis=0)


def diagnostics(trace) -> dict[str, float]:
    summary = az.summary(trace, kind="diagnostics", round_to="none")
    return {
        "max_rhat": float(summary["r_hat"].max()),
        "min_ess_bulk": float(summary["ess_bulk"].min()),
        "min_ess_tail": float(summary["ess_tail"].min()),
        "divergences": int(trace.sample_stats["diverging"].sum()),
    }

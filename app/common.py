"""Data loading, scoring and chart styling shared by the app's pages."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, BAND = "#257de0", "rgba(37,125,224,0.16)"

# A model keeps its color on every page.
MODELS = {
    "pymc_pooled": ("Bayesian (this project)", BLUE),
    "lightgbm": ("LightGBM", "#f47230"),
    "operator": ("Grid operator", "#00b894"),
    "seasonal_naive": ("Same day last week", "#f2a600"),
}
LEVELS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
COLUMNS = [f"q{q}" for q in LEVELS]
HOURS = 24  # Daily MWh to average MW.


@st.cache_data(ttl=600)
def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(ARTIFACTS / f"{name}.parquet")


@st.cache_data(ttl=600)
def load_live() -> pd.DataFrame:
    """Forecasts made before the fact and scored since. Empty until the first day is over."""
    path = ARTIFACTS / "live_results.csv"
    return pd.read_csv(path, parse_dates=["date"]) if path.exists() else pd.DataFrame()


@st.cache_data(ttl=600)
def load_meta() -> dict:
    return json.loads((ARTIFACTS / "meta.json").read_text(encoding="utf-8"))


def region_picker(key: str) -> str:
    names = load_meta()["regions"]
    return st.selectbox("Region", list(names), format_func=names.get, key=key)


def gw(mwh: float) -> str:
    return f"{mwh / HOURS / 1000:,.1f} GW"


def scores(df: pd.DataFrame) -> pd.DataFrame:
    """Score table by model. Matches `gridodds.backtest.score`."""
    actual = df["demand"].to_numpy()
    q, levels = df[COLUMNS].to_numpy(), np.array(LEVELS)
    error = actual[:, None] - q
    out = pd.DataFrame(
        {
            "model": df["model"].to_numpy(),
            "pinball": 100 * np.maximum(levels * error, (levels - 1) * error).mean(1) / actual,
            "mape": 100 * np.abs(q[:, LEVELS.index(0.5)] - actual) / actual,
            "coverage": 100.0 * ((actual >= q[:, 0]) & (actual <= q[:, -1])),
            "width": 100 * (q[:, -1] - q[:, 0]) / actual,
        }
    )
    return out.groupby("model").mean()


def style(fig: go.Figure, y_title: str, x_title: str = "", height: int = 380) -> go.Figure:
    fig.update_layout(
        height=height,
        margin={"l": 70, "r": 20, "t": 40, "b": 60},
        paper_bgcolor="white",
        plot_bgcolor="white",
        font={"color": MUTED, "size": 13},
        hovermode="x unified",
        hoverlabel={"font_color": INK},
        legend={"orientation": "h", "y": 1.08, "x": 0, "font_color": INK},
        xaxis={"title": x_title, "showgrid": False, "linecolor": GRID, "zeroline": False},
        yaxis={"title": y_title, "gridcolor": GRID, "zeroline": False},
    )
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


def band(fig: go.Figure, x, low, high, name: str) -> None:
    """Shaded interval drawn as two invisible lines with a fill between them."""
    line = {"width": 0, "color": BLUE}
    fig.add_scatter(x=x, y=high, line=line, mode="lines", showlegend=False, hoverinfo="skip")
    fig.add_scatter(
        x=x, y=low, line=line, mode="lines", fill="tonexty", fillcolor=BAND,
        name=name, customdata=high, hovertemplate="%{y:,.1f} to %{customdata:,.1f}",
    )  # fmt: skip

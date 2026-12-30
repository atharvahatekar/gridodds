import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from common import (
    BLUE,
    HOURS,
    INK,
    band,
    gw,
    load,
    load_live,
    load_meta,
    region_picker,
    scores,
    show,
    style,
)

meta = load_meta()
target = pd.Timestamp(meta["target_date"])
st.title(f"Electricity demand on {target:%A, %d %B %Y}")
st.write("Day-ahead forecasts for seven US grid regions, with honest uncertainty.")
if target < pd.Timestamp.now("America/New_York").tz_localize(None).normalize():
    st.warning(f"This forecast is out of date. It was made on {meta['created_at']}.", icon="⚠️")

region = region_picker("forecast_region")
name = meta["regions"][region]
forecasts = load("forecast").set_index("region")
if region not in forecasts.index:
    st.info(f"There is no forecast for {name} today, because its source data is incomplete.")
    st.stop()
row = forecasts.loc[region]
backtest = load("backtest")
table = scores(backtest[backtest["region"] == region])

left, middle, right = st.columns(3)
left.metric("Expected demand (daily average)", gw(row["q0.50"]))
middle.metric("90% range", f"{row['q0.05'] / HOURS / 1000:,.1f} to {gw(row['q0.95'])}")
right.metric(
    "Typical error in the past year",
    f"{table.loc['pymc_pooled', 'mape']:.1f}%",
    help=f"Mean absolute error of the median forecast in the backtest, {name}.",
)

recent = load("recent").query("region == @region")
past = pd.concat([backtest, load_live()])
past = past[(past["region"] == region) & (past["model"] == "pymc_pooled")].sort_values("date")
past = past[past["date"] >= recent["date"].min()]
scale = HOURS * 1000
dates = [*past["date"], target]
fig = go.Figure()
band(
    fig, dates,
    pd.Series([*past["q0.05"], row["q0.05"]]) / scale,
    pd.Series([*past["q0.95"], row["q0.95"]]) / scale,
    "90% range",
)  # fmt: skip
fig.add_scatter(
    x=dates, y=pd.Series([*past["q0.5"], row["q0.50"]]) / scale, name="Forecast",
    line={"color": BLUE, "width": 2}, hovertemplate="%{y:,.1f}",
)  # fmt: skip
fig.add_scatter(
    x=recent["date"], y=recent["demand"] / scale, name="Actual", mode="markers",
    marker={"color": INK, "size": 6}, hovertemplate="%{y:,.1f}",
)  # fmt: skip
fig.add_scatter(
    x=[target], y=[row["q0.50"] / scale], showlegend=False, hoverinfo="skip", mode="markers",
    marker={"color": BLUE, "size": 11, "line": {"color": "white", "width": 2}},
)  # fmt: skip
st.subheader(f"{name}: last six weeks and the next forecast")
show(style(fig, "Average demand (GW)"))
st.caption(
    "The last point is the new forecast. Earlier ones used only what was known at the time: up to "
    f"{backtest['date'].max():%d %B %Y} they come from the backtest, later ones were made live. "
    f"Demand data runs through {meta['demand_through']}."
)

with st.expander("All regions as a table"):
    forecast = load("forecast")
    st.dataframe(
        pd.DataFrame(
            {
                "Region": forecast["region"].map(meta["regions"]),
                "Temperature forecast (°C)": forecast["temp_mean"].round(1),
                "Low, 5% (GW)": (forecast["q0.05"] / scale).round(1),
                "Expected (GW)": (forecast["q0.50"] / scale).round(1),
                "High, 95% (GW)": (forecast["q0.95"] / scale).round(1),
            }
        ),
        hide_index=True,
        width="stretch",
    )

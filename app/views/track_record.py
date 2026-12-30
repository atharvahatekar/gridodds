import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from common import BLUE, INK, MODELS, MUTED, band, load, load_live, load_meta, scores, show, style

meta = load_meta()
backtest = load("backtest")
first, last = backtest["date"].min(), backtest["date"].max()
st.title("Track record")

names = {**{m: label for m, (label, _) in MODELS.items()}, "pymc_separate": "Bayesian, no pooling"}
HEADINGS = ["Pinball loss (%)", "MAPE (%)", "90% coverage (%)", "90% width (%)"]


def score_table(df: pd.DataFrame) -> None:
    table = scores(df).sort_values("pinball")
    table.index = table.index.map(names).rename("Model")
    table.columns = HEADINGS
    st.dataframe(table.style.format("{:.2f}"), width="stretch")


st.header("Live")
live = load_live()
if len(live):
    # Score every model on the same region-days.
    live = live[live.groupby(["date", "region"])["model"].transform("nunique") == len(MODELS)]
if len(live):
    days = live["date"].nunique()
    st.write(
        f"Forecasts made before the day began, scored since: {days} day{'s' * (days != 1)} and "
        f"{len(live) // len(MODELS)} regional forecasts so far."
    )
    score_table(live)
    if days < 60:
        st.caption("With so few days, these numbers are still mostly luck. See the backtest below.")
else:
    st.info(
        "Live forecasting has just started. Scores appear here once actual demand is published, "
        "about two days after each forecast."
    )
st.caption(
    "Every forecast is logged in a [public file](https://github.com/atharvahatekar/gridodds/blob/"
    "main/artifacts/live_forecasts.csv) that is only ever added to, so its history shows when "
    "each one was made."
)

st.header("Backtest")
st.write(
    f"{first:%d %B %Y} to {last:%d %B %Y}, using only what was known when each forecast would "
    "have been made. All models are scored on the same days."
)
options = {"ALL": "All regions", **meta["regions"]}
region = st.selectbox("Region", list(options), format_func=options.get)
view = backtest if region == "ALL" else backtest[backtest["region"] == region]
table = scores(view)

pymc = table.loc["pymc_pooled"]
one, two, three = st.columns(3)
one.metric("Average error (MAPE)", f"{pymc['mape']:.2f}%")
two.metric("Days inside the 90% range", f"{pymc['coverage']:.1f}%", help="Should be close to 90%.")
gain = 100 * (1 - pymc["pinball"] / table.loc["seasonal_naive", "pinball"])
three.metric("Improvement on same day last week", f"{gain:.0f}%", help="In pinball loss.")

st.subheader("Scores")
score_table(view)
st.caption(
    "All but coverage are percentages of actual demand. Pinball loss scores the whole range of "
    "outcomes, not just the middle: lower is better. The operator publishes one number, so its "
    "range comes from its own past errors, which also corrects any constant offset."
)

st.subheader("Do the ranges mean what they say?")
pairs = [(0.4, 0.6), (0.3, 0.7), (0.2, 0.8), (0.1, 0.9), (0.05, 0.95)]
nominal = [round(100 * (high - low)) for low, high in pairs]
fig = go.Figure()
fig.add_scatter(
    x=[20, 90], y=[20, 90], name="Ideal", hoverinfo="skip",
    line={"color": MUTED, "width": 1.5, "dash": "dash"},
)  # fmt: skip
for model, (label, color) in MODELS.items():
    part = view[view["model"] == model]
    actual = [100 * part["demand"].between(part[f"q{a}"], part[f"q{b}"]).mean() for a, b in pairs]
    fig.add_scatter(
        x=nominal, y=actual, name=label, mode="lines+markers",
        line={"color": color, "width": 2}, marker={"size": 8}, hovertemplate="%{y:.0f}%",
    )  # fmt: skip
show(style(fig, "Days actually inside (%)", "Stated range (%)", 420))
st.caption("Below the dashed line, a model is overconfident: its ranges are too narrow.")

st.subheader("Average error by month")
monthly = view.assign(
    error=100 * (view["q0.5"] - view["demand"]).abs() / view["demand"],
    month=view["date"].dt.to_period("M").dt.to_timestamp(),
)
# Leave out months with only a few days.
days = monthly.groupby("month")["date"].nunique()
monthly = monthly[monthly["month"].isin(days[days >= 15].index)]
monthly = monthly.groupby(["month", "model"])["error"].mean().unstack()
fig = go.Figure()
for model, (label, color) in MODELS.items():
    fig.add_scatter(
        x=monthly.index, y=monthly[model], name=label, mode="lines",
        line={"color": color, "width": 2}, hovertemplate="%{y:.1f}%",
    )  # fmt: skip
show(style(fig, "MAPE (%)", height=420))
st.caption("Lower is better.")

if region != "ALL":
    st.subheader("Every forecast against what happened")
    part = view[view["model"] == "pymc_pooled"].sort_values("date")
    scale = 24_000
    fig = go.Figure()
    band(fig, part["date"], part["q0.05"] / scale, part["q0.95"] / scale, "90% range")
    fig.add_scatter(
        x=part["date"], y=part["q0.5"] / scale, name="Forecast",
        line={"color": BLUE, "width": 2}, hovertemplate="%{y:,.1f}",
    )  # fmt: skip
    fig.add_scatter(
        x=part["date"], y=part["demand"] / scale, name="Actual", mode="markers",
        marker={"color": INK, "size": 4}, hovertemplate="%{y:,.1f}",
    )  # fmt: skip
    show(style(fig, "Average demand (GW)"))

with st.expander("Pinball loss by region"):
    by_region = pd.DataFrame(
        {meta["regions"][r]: scores(g)["pinball"] for r, g in backtest.groupby("region")}
    ).T.rename(columns=names)
    st.dataframe(by_region.style.format("{:.2f}"), width="stretch")

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from common import (
    BLUE,
    COLUMNS,
    HOURS,
    INK,
    LEVELS,
    MODELS,
    MUTED,
    load,
    load_meta,
    region_picker,
    show,
    style,
)

meta = load_meta()
st.title("How much power should you schedule?")
st.write(
    "Running short usually costs more than having too much. Set both costs, and the forecast's "
    "uncertainty tells you how much of a safety margin is worth paying for."
)
a, b, c = st.columns(3)
with a:
    region = region_picker("simulator_region")
short = b.slider("Cost of being short ($ per MWh)", 10, 200, 90, 5)
surplus = c.slider("Cost of a surplus ($ per MWh)", 10, 200, 30, 5)

# The cheapest schedule on average is this quantile of demand (the newsvendor rule).
best = short / (short + surplus)


def cost(schedule, demand):
    return short * np.maximum(demand - schedule, 0) + surplus * np.maximum(schedule - demand, 0)


forecasts = load("forecast").set_index("region")
if region not in forecasts.index:
    st.info("There is no forecast for this region today, because its source data is incomplete.")
    st.stop()
row = forecasts.loc[region]
levels = np.arange(1, 100) / 100
quantiles = row[[f"q{q:.2f}" for q in levels]].to_numpy(float)
schedule, median = np.interp(best, levels, quantiles), quantiles[49]
expected = cost(schedule, quantiles).mean()
saving = cost(median, quantiles).mean() - expected

one, two, three = st.columns(3)
one.metric("Schedule", f"{schedule / HOURS:,.0f} MW")
two.metric("Margin over the expected demand", f"{(schedule - median) / HOURS:+,.0f} MW")
three.metric("Expected saving from the margin", f"${saving / 1000:,.0f}k per day")

grid = np.linspace(quantiles[0], quantiles[-1], 120)
fig = go.Figure()
fig.add_scatter(
    x=grid / HOURS, y=[cost(g, quantiles).mean() / 1e6 for g in grid],
    line={"color": BLUE, "width": 2}, name="Expected cost", showlegend=False,
    hovertemplate="$%{y:,.2f}M per day<extra></extra>",
)  # fmt: skip
for value, label, side in ((median, "Expected demand", "left"), (schedule, "Cheapest", "right")):
    if schedule < median:
        side = "right" if side == "left" else "left"
    fig.add_vline(
        x=value / HOURS, line={"color": MUTED, "width": 1.5, "dash": "dash"},
        annotation={"text": f"{label}: {value / HOURS:,.0f} MW", "font_color": INK},
        annotation_position=f"top {side}",
    )  # fmt: skip
st.subheader(f"Expected cost on {pd.Timestamp(meta['target_date']):%d %B}")
show(style(fig, "Expected cost ($ million per day)", "Scheduled power (MW)", 340))
st.caption(f"With these costs, the cheapest plan covers demand {best:.0%} of the time.")

st.subheader("Would this rule have worked over the past year?")
history = load("backtest").query("region == @region")
inside = float(np.clip(best, LEVELS[0], LEVELS[-1]))
q = history[COLUMNS].to_numpy()
rule = np.array([np.interp(inside, LEVELS, values) for values in q])
history = history.assign(
    rule=cost(rule, history["demand"]), plain=cost(history["q0.5"], history["demand"])
)
average = history.groupby("model")[["rule", "plain"]].mean() / 1e6
order = [m for m in MODELS if m in average.index][::-1]
bars = go.Figure(
    go.Bar(
        x=average.loc[order, "rule"], y=[MODELS[m][0] for m in order], orientation="h", width=0.5,
        marker={"color": [MODELS[m][1] for m in order], "cornerradius": 4},
        text=[f"${v:,.2f}M" for v in average.loc[order, "rule"]], textposition="outside",
        textfont={"color": INK}, cliponaxis=False,
        hovertemplate="$%{x:,.2f}M per day<extra></extra>",
    )
)  # fmt: skip
style(bars, "", "Average cost ($ million per day, lower is better)", 280)
bars.update_layout(hovermode="closest", margin_r=70, margin_l=190, yaxis_showgrid=False)
bars.update_yaxes(tickfont_color=INK)
show(bars)
pymc = average.loc["pymc_pooled"]
change = 100 * (1 - pymc["rule"] / pymc["plain"])
st.write(
    f"Following the rule with the Bayesian forecast would have cost **\\${pymc['rule']:,.2f}M per "
    f"day**, against \\${pymc['plain']:,.2f}M for always scheduling the expected demand "
    f"(**{abs(change):.0f}% {'less' if change >= 0 else 'more'}**)."
)
note = " The backtest stores the 5% to 95% range, so it uses the nearest end here."
st.caption(
    "Costs are illustrative and treat the whole day as one decision. Real markets settle hourly."
    + (note if inside != best else "")
)

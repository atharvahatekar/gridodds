import plotly.graph_objects as go
import streamlit as st
from common import BLUE, band, load, load_meta, region_picker, show, style

meta = load_meta()
st.title("How it works")
st.markdown(
    """
Each morning's question: how much electricity will a region use tomorrow, and how sure can we be?

1. **Data.** Daily demand comes from the US Energy Information Administration. Temperatures are
   *forecasts* made two days ahead, as archived by Open-Meteo. Using the weather that actually
   happened would make the backtest look better than real life.
2. **Model.** Demand is predicted relative to the latest known week, from changes in heating and
   cooling needs, the day of the week, holidays, and the
   model's error on the last known day.
3. **Partial pooling.** Every region gets its own effects, but they are drawn towards a shared
   average. Regions with weak evidence, say on a rare holiday, borrow strength from the others.
4. **Uncertainty.** The model gives thousands of plausible outcomes, not one number. The ranges
   and the decision simulator come from those.
"""
)
with st.expander("The model in symbols"):
    st.latex(r"y_{r,t} = \log(\text{demand}_{r,t} / \text{level}_{r,t})")
    st.latex(
        r"y_{r,t} \sim \text{StudentT}\big(\nu,\ \alpha_r + x_{r,t}^\top\beta_r"
        r" + \phi_r\,(y_{r,t-2} - x_{r,t-2}^\top\beta_r),\ \sigma_r\big)"
    )
    st.latex(r"\beta_{r,k} \sim \text{Normal}(\mu_k, \tau_k)")
    st.write(
        "Level is the average demand over the latest known week, and x holds each effect minus its "
        "average over that same week. In the lagged term, y is also measured against today's level."
    )

st.subheader("What the model learned about temperature")
region = region_picker("method_region")
curve = load("temperature").query("region == @region")
fig = go.Figure()
band(fig, curve["temp"], curve["low"], curve["high"], "90% credible range")
fig.add_scatter(
    x=curve["temp"], y=curve["mid"], name="Estimate",
    line={"color": BLUE, "width": 2}, hovertemplate="%{y:+.1f}%",
)  # fmt: skip
show(style(fig, "Change in demand (%)", "Average temperature of the day (°C)"))
st.caption(
    "Compared with a mild 17 °C day. The curve extends past the temperatures some regions see, "
    "and the range widens there."
)

st.subheader("When does pooling help?")
st.write(
    "With almost three years of data per region, it barely matters: both versions score 1.02 in "
    "the backtest. It matters for a region that is new. When each region in turn kept only its "
    "last 90 days and then had to be forecast into a winter it had never seen, pooling cut the "
    "pinball loss from 1.56 to 0.99."
)

st.subheader("Can the sampler be trusted?")
checks = meta["diagnostics"]
one, two, three = st.columns(3)
one.metric("Largest R-hat", f"{checks['max_rhat']:.3f}", help="Should be close to 1.")
two.metric("Smallest effective sample size", f"{checks['min_ess_bulk']:,.0f}", help="400 or more.")
three.metric(
    "Divergences",
    checks["divergences"],
    help="Should be 0, or very few among thousands of samples.",
)
st.caption(
    f"From the current model: 4 chains, {meta['training_rows']:,} region-days, "
    f"fitted {meta['created_at']}."
)
with st.expander("The same checks for every refit in the backtest"):
    st.dataframe(load("backtest_checks").round(3), hide_index=True, width="stretch")

st.subheader("Known limits")
st.markdown(
    """
- The backtest uses EIA's current, revised demand figures, not the first published ones.
- Grid operators can use fresher demand and weather than this model does.
- In Southwest Power Pool, the operator's forecast and EIA's demand appear to cover different
  loads, so comparisons there say little about skill.
- Weather uncertainty is only captured indirectly, through past errors.
"""
)

"""Entry point. Run with: streamlit run app/streamlit_app.py"""

import streamlit as st

st.set_page_config(page_title="GridOdds", page_icon="⚡", layout="wide")
st.navigation(
    [
        st.Page("views/forecast.py", title="Tomorrow's forecast", icon="⚡", default=True),
        st.Page("views/simulator.py", title="Decision simulator", icon="⚖️"),
        st.Page("views/track_record.py", title="Track record", icon="🎯"),
        st.Page("views/method.py", title="How it works", icon="📖"),
    ]
).run()

"""Dashboard. Run with: streamlit run app.py"""
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

import download_data
from data import DATA_DIR, RUL_CAP, load_test, load_test_answers
from features import build_features
from train import final, predict, prepare

MODEL_PATH = Path(__file__).parent / "model.joblib"
TEAL, ORANGE, GREY = "#4fc3bd", "#f08a4b", "#5f7579"

st.set_page_config(page_title="Engine failure predictor", page_icon="✈️", layout="wide")
st.html("""
<style>
.block-container {padding-top: 4.75rem; max-width: 1240px;}
.hero {background: #12363a; color: #fff; border-radius: 10px; padding: 26px 30px;
       display: flex; flex-wrap: wrap; gap: 12px 32px; align-items: flex-end;
       justify-content: space-between;}
.hero h1 {color: #fff; font-size: 2.1rem; line-height: 1.15; margin: 0; padding: 0;}
.hero p {color: #b5cfcd; margin: 6px 0 0; font-size: 1rem;}
.hero .by {color: #fff; font-weight: 600; white-space: nowrap;
           border-left: 3px solid #f08a4b; padding-left: 12px;}
.status {border-radius: 6px; padding: 12px 16px; font-size: 1.05rem;}
.status.bad {background: #43241a; color: #ffc9ab;}
.status.ok {background: #15383a; color: #b4e6e2;}
</style>
<div class="hero">
  <div><h1>Engine failure predictor</h1>
  <p>Which engines should be repaired first?</p></div>
  <div class="by">Created by FD</div>
</div>
""")

if not MODEL_PATH.exists():
    # First run, for example on a hosting service: get the data and train.
    with st.spinner("First run: downloading data and training the model..."):
        if not (DATA_DIR / "train_FD001.txt").exists():
            download_data.main()
        final(*prepare())


@st.cache_data
def get_predictions(model_saved_at):
    """model_saved_at makes Streamlit refresh after you retrain."""
    saved = joblib.load(MODEL_PATH)
    test = load_test()
    test["predicted"] = predict(saved["model"], build_features(test, saved["sensors"]))
    return test, saved["sensors"]


def flights_left(value):
    return f"{value:.0f}" if value < RUL_CAP - 5 else f"{RUL_CAP} or more"


test, sensors = get_predictions(MODEL_PATH.stat().st_mtime)
latest = test.groupby("engine").tail(1).set_index("engine")

warn_at = st.slider("Warn me when an engine has this many flights left, or fewer", 10, 100, 30)
flagged = latest[latest["predicted"] <= warn_at].sort_values("predicted")

a, b, c = st.columns(3)
a.metric("Engines monitored", len(latest), border=True)
b.metric("Need attention", len(flagged), border=True)
c.metric("Most urgent", f"Engine {flagged.index[0]}" if len(flagged) else "None", border=True)

left, right = st.columns([2, 3], gap="large")
with left:
    st.subheader("Repair list")
    st.caption("Most urgent first")
    table = flagged[["cycle", "predicted"]].round(0).astype(int).reset_index()
    st.dataframe(
        table,
        hide_index=True,
        height=560,
        column_config={
            "engine": st.column_config.NumberColumn("Engine", width="small"),
            "cycle": st.column_config.NumberColumn("Flown", width="small"),
            "predicted": st.column_config.ProgressColumn(
                "Flights left", min_value=0, max_value=RUL_CAP, format="%d", color=ORANGE
            ),
        },
    )

with right:
    st.subheader("Look at one engine")
    order = flagged.index.tolist() + [e for e in latest.index if e not in flagged.index]
    engine = st.selectbox("Engine", order, format_func=lambda e: f"Engine {e}")
    history = test[test["engine"] == engine]
    predicted = latest.loc[engine, "predicted"]

    if predicted <= warn_at:
        st.html(f'<div class="status bad"><b>Repair soon.</b> About {flights_left(predicted)} flights left.</div>')
    else:
        st.html(f'<div class="status ok"><b>No action needed yet.</b> About {flights_left(predicted)} flights left.</div>')

    a, b, c = st.columns(3)
    a.metric("Flown so far", int(latest.loc[engine, "cycle"]))
    b.metric("Predicted left", flights_left(predicted))
    c.metric("Actually left", int(load_test_answers()[engine]),
             help="Known only because this is test data. A real engine has no such number.")

    st.markdown("**Predicted flights left**")
    x = alt.X("cycle", title="Flight number")
    line = alt.Chart(history).mark_line(color=TEAL, strokeWidth=2.5).encode(
        x=x,
        y=alt.Y("predicted", title="Flights left", scale=alt.Scale(domain=[0, 130])),
        tooltip=[alt.Tooltip("cycle", title="Flight"),
                 alt.Tooltip("predicted", title="Flights left", format=".0f")],
    )
    limit = pd.DataFrame({"y": [warn_at], "label": ["Warning level"]})
    rule = alt.Chart(limit).mark_rule(color=ORANGE, strokeDash=[6, 4], strokeWidth=1.5).encode(y="y")
    text = alt.Chart(limit).mark_text(color=ORANGE, align="left", dx=4, dy=-8, fontSize=12).encode(
        x=alt.value(0), y="y", text="label")
    st.altair_chart((line + rule + text).properties(height=230))

    sensor = st.selectbox("Sensor", sensors, index=sensors.index("sensor_11"),
                          format_func=lambda s: s.replace("_", " ").capitalize())
    names = ["Each reading", "Last 10 flights, averaged", "This engine's own normal"]
    lines = pd.DataFrame({
        "cycle": history["cycle"],
        names[0]: history[sensor],
        names[1]: history[sensor].rolling(10, min_periods=1).mean(),
        names[2]: history[sensor].expanding().mean(),
    }).melt("cycle", var_name="line", value_name="value")
    colour = alt.Color("line", title=None, sort=names,
                       scale=alt.Scale(domain=names, range=[GREY, ORANGE, TEAL]),
                       legend=alt.Legend(orient="top", labelLimit=260))
    st.altair_chart(
        alt.Chart(lines).mark_line().encode(
            x=x,
            # Sensor changes are small, so don't force the axis to start at zero.
            y=alt.Y("value", title="Reading", scale=alt.Scale(zero=False)),
            color=colour,
            strokeWidth=alt.condition(alt.datum.line == names[0], alt.value(1), alt.value(2.5)),
            tooltip=[alt.Tooltip("cycle", title="Flight"), alt.Tooltip("line", title="Line"),
                     alt.Tooltip("value", title="Reading", format=".2f")],
        ).properties(height=250)
    )
    st.caption("The wider the gap between the last two lines, the further this engine "
               "has moved from its own normal.")

st.divider()
st.caption("Created by FD. Data: NASA C-MAPSS FD001, simulated engines, not real aircraft.")

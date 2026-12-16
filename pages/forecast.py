import streamlit as st
import pandas as pd
import hashlib
import plotly.graph_objects as go
from forecasting import MODELS, observed_grid, training_segment, forecast_model
from utils import load_css, render_sidebar, page_header, require_data

st.set_page_config(page_title="Forecast",page_icon="🔮",layout="wide")
load_css()
render_sidebar()
df=require_data()
page_header("🔮","Temperature Forecast","Generate future predictions using a regular training window.")
station=st.selectbox("Weather station",sorted(df.station.unique()))
model=st.selectbox("Model", MODELS,index=3)
horizon=st.slider("Forecast horizon (hours)",1,48,24)
days=st.selectbox("Maximum training window (days)",[7,14,30],index=1)
try:
    grid = observed_grid(df, station)
except ValueError as exc:
    st.error(str(exc))
    st.stop()
signature = (station,model,horizon,days,hashlib.sha256(pd.util.hash_pandas_object(grid).values.tobytes()).hexdigest())
@st.cache_data(show_spinner=False)
def cached_forecast(train, model, horizon):
    return forecast_model(train,model,horizon)
if st.button("Generate forecast",type="primary"):
    st.session_state["forecast_signature"] = signature
if st.session_state.get("forecast_signature") != signature:
    st.stop()
try:
    train=training_segment(grid.tail(days*48))
    with st.spinner("Fitting model…"):
        out=cached_forecast(train,model,horizon*2)
except (ValueError,RuntimeError) as exc:
    st.error(str(exc))
    st.stop()
st.caption(f"{out.specification} · {len(train):,} training values · origin {train.index[-1]}")
fig=go.Figure()
history=train.tail(7*48)
fig.add_scatter(x=history.index,y=history,mode="lines",name="Prepared history")
if out.lower is not None:
    fig.add_scatter(x=out.lower.index,y=out.lower,mode="lines",line=dict(width=0),showlegend=False)
    fig.add_scatter(x=out.upper.index,y=out.upper,mode="lines",line=dict(width=0),fill="tonexty",fillcolor="rgba(220,154,60,.23)",name="95% prediction interval")
fig.add_scatter(x=out.mean.index,y=out.mean,mode="lines",name="Forecast")
fig.update_layout(xaxis_title="Time",yaxis_title="Temperature (°C)",height=500)
st.plotly_chart(fig,use_container_width=True)
st.caption("Statistical intervals are conditional on model assumptions. Baselines do not provide intervals.")
result=out.mean.rename("forecast").to_frame()
if out.lower is not None:
    result["lower_95"]=out.lower
    result["upper_95"]=out.upper
st.download_button("Download forecast",result.to_csv().encode(),file_name="forecast.csv",mime="text/csv")

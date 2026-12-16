import streamlit as st
import pandas as pd
import hashlib
import plotly.express as px
from utils import load_css, render_sidebar, page_header, require_data
from forecasting import observed_grid, backtest, score_predictions

st.set_page_config(page_title="Model Evaluation",page_icon="📊",layout="wide")
load_css()
render_sidebar()
df=require_data()
page_header("📊","Model Evaluation","Compare forecasts on unseen observations using rolling-origin backtesting.")
station=st.selectbox("Weather station",sorted(df.station.unique()))
a,b,c=st.columns(3)
horizon_hours=a.selectbox("Forecast horizon (hours)",[6,12,24,48],index=2)
folds=b.slider("Number of test windows",2,5,3)
train_days=c.selectbox("Maximum training window (days)",[7,14,30],index=1)
@st.cache_data(show_spinner=False)
def evaluate(grid,horizon,folds,train_days):
    return backtest(grid,horizon,folds,train_days)
try:
    grid = observed_grid(df, station)
except ValueError as exc:
    st.error(str(exc))
    st.stop()
signature = (station, horizon_hours, folds, train_days,
             hashlib.sha256(pd.util.hash_pandas_object(grid).values.tobytes()).hexdigest())
if st.button("Run backtesting",type="primary"):
    st.session_state["evaluation_signature"] = signature
if st.session_state.get("evaluation_signature") != signature:
    st.info("Each model predicts a held-out time window using only earlier observations. Missing test targets are not interpolated.")
    st.stop()
try:
    with st.spinner("Fitting four models for each chronological test window…"):
        predictions,logs=evaluate(grid,horizon_hours*2,folds,train_days)
except ValueError as exc:
    st.error(str(exc))
    st.stop()
st.dataframe(logs,use_container_width=True,hide_index=True)
if predictions.empty:
    st.error("No common successful folds. Reduce the horizon or choose another station.")
    st.stop()
scores=score_predictions(predictions)
completed=logs.status.eq("OK").sum()
if completed<folds:
    st.warning(f"Only {completed}/{folds} windows succeeded for all models; comparison uses these common windows.")
st.markdown("### Out-of-sample performance")
st.caption(f"{completed}/{folds} common test windows. MAE and RMSE in °C; lower is better. These are exploratory backtest results, not a final independent model-selection test.")
st.dataframe(scores.style.format({"MAE":"{:.3f}","RMSE":"{:.3f}"}),hide_index=True,use_container_width=True)
st.plotly_chart(px.bar(scores.melt(id_vars="model",value_vars=["MAE","RMSE"],var_name="metric",value_name="error"),x="model",y="error",color="metric",barmode="group",labels={"error":"Error (°C)"}),use_container_width=True)
st.markdown("### Forecasts on held-out observations")
for fold in sorted(predictions.fold.unique()):
    sub=predictions[predictions.fold.eq(fold)]
    wide=sub.pivot(index="time",columns="model",values="prediction")
    wide["Actual"]=sub.drop_duplicates("time").set_index("time").actual
    st.plotly_chart(px.line(wide.reset_index(),x="time",y=list(wide.columns),title=f"Test window {fold}",labels={"value":"Temperature (°C)","variable":"Series"}),use_container_width=True)
with st.expander("Per-window results and model orders"):
    st.dataframe(score_predictions(predictions,by_fold=True),hide_index=True)
    st.dataframe(predictions[["fold","model","specification"]].drop_duplicates(),hide_index=True)
st.download_button("Download predictions",predictions.to_csv(index=False).encode(),file_name="backtest_predictions.csv",mime="text/csv")
st.download_button("Download metrics",scores.to_csv(index=False).encode(),file_name="backtest_metrics.csv",mime="text/csv")

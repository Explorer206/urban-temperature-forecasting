import streamlit as st
import plotly.graph_objects as go

from forecasting import observed_grid, training_segment, fit_arma, select_arma
from statsmodels.stats.diagnostic import acorr_ljungbox

from utils import (
    load_css,
    render_sidebar,
    page_header,
    metric_card,
    require_data
)


st.set_page_config(
    page_title="ARMA Model",
    page_icon="⚙️",
    layout="wide"
)

load_css()
render_sidebar()

df = require_data()

page_header(
    "⚙",
    "ARMA Model Fitting",
    "Fit an ARMA model and inspect fitted values and residuals."
)

control_col, chart_col = st.columns([1, 2])

with control_col:
    station = st.selectbox(
        "Select station",
        sorted(df["station"].unique())
    )

    p = st.number_input(
        "AR Order (p)",
        min_value=0,
        max_value=10,
        value=2
    )

    q = st.number_input(
        "MA Order (q)",
        min_value=0,
        max_value=10,
        value=1
    )

    auto = st.checkbox("Choose order by training AIC", value=True)
    days = st.selectbox("Training days", [7,14,30], index=1)
    fit_button = st.button("Fit ARMA Model")

if not fit_button:
    with chart_col:
        st.info("Select parameters and click 'Fit ARMA Model'.")
    st.stop()

try:
    series_short = training_segment(observed_grid(df, station).tail(days*48))
    if auto:
        (p, q), result = select_arma(series_short)
    else:
        result = fit_arma(series_short, (int(p), int(q)))
    st.caption(f"ARMA({p},{q}) · {len(series_short)} training observations")
    fitted = result.fittedvalues
    residuals = result.resid

except Exception as e:
    st.error(f"Could not fit ARMA model: {e}")
    st.stop()

with chart_col:
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=series_short.index,
            y=series_short.values,
            mode="lines",
            name="Observed"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=fitted.index,
            y=fitted.values,
            mode="lines",
            name="Fitted"
        )
    )

    fig.update_layout(
        height=420,
        title="Observed vs Fitted Values",
        xaxis_title="Time",
        yaxis_title="Temperature (°C)",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=50, b=20)
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

metric1, metric2, metric3 = st.columns(3)

with metric1:
    metric_card(
        "📄",
        "AIC",
        f"{result.aic:.1f}",
        "model quality"
    )

with metric2:
    metric_card(
        "📄",
        "BIC",
        f"{result.bic:.1f}",
        "model quality"
    )

with metric3:
    metric_card(
        "📊",
        "Observations",
        len(series_short),
        "used for fitting"
    )

fig_res = go.Figure()

fig_res.add_trace(
    go.Scatter(
        x=residuals.index,
        y=residuals.values,
        mode="lines",
        name="Residuals"
    )
)

fig_res.update_layout(
    height=320,
    title="Residuals",
    xaxis_title="Time",
    yaxis_title="Residual",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=20, r=20, t=50, b=20)
)

st.plotly_chart(
    fig_res,
    use_container_width=True
)

st.markdown(
    """
    <div class="insight-box">
        <b>Why residuals?</b><br>
        Residuals show the difference between observed and fitted temperature values.
        If residuals still contain strong patterns, the model has not captured all
        structure in the time series.
    </div>
    """,
    unsafe_allow_html=True
)
st.markdown("### Residual autocorrelation — Ljung–Box")
lag = 48
lb = acorr_ljungbox(residuals, lags=[lag], model_df=int(p)+int(q), return_df=True)
st.dataframe(lb)
st.caption("Null hypothesis: no residual autocorrelation through lag 48. A small p-value suggests remaining temporal structure. AIC/BIC compare in-sample fits, not forecast accuracy.")

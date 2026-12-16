import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

from time_series import DAILY_PERIOD, prepare_station_series, adf_summary, decompose_daily
from utils import load_css, render_sidebar, page_header, require_data

st.set_page_config(page_title="Time Series Diagnostics", page_icon="📊", layout="wide")
load_css()
render_sidebar()
df = require_data()
page_header("∿", "Time Series Diagnostics", "Regularize station data, inspect seasonality, stationarity and lag structure.")

station = st.selectbox("Select station", sorted(df["station"].unique()))
max_gap = st.slider("Maximum gap to interpolate (30-minute steps)", 0, 8, 4)
try:
    prepared = prepare_station_series(df, station, max_gap)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

series = prepared.analysis
cols = st.columns(4)
for col, label, value in zip(cols,
    ["Expected timestamps", "Missing before", "Interpolated", "Remaining missing"],
    [len(prepared.regular), prepared.observed.isna().sum(),
     prepared.imputed.sum(), prepared.regular.isna().sum()]):
    col.metric(label, f"{value:,}")
st.caption(f"Analysis segment: {series.index[0]:%d %b %Y %H:%M} – {series.index[-1]:%d %b %Y %H:%M} · {len(series):,} consecutive observations.")
if prepared.regular.isna().any():
    st.warning("Long or unbounded gaps remain unfilled. Diagnostics use the longest complete segment; gaps are never compressed.")
st.caption("Linear interpolation uses neighboring observations on both sides. This is exploratory preprocessing, not a held-out forecast evaluation. Suspected spikes remain in the data.")
with st.expander("Inspect reconstructed timestamps"):
    reconstructed = pd.DataFrame({"observed": prepared.observed,
                                  "regular": prepared.regular,
                                  "interpolated": prepared.imputed})
    st.dataframe(reconstructed[reconstructed["observed"].isna()],
                 use_container_width=True)
    st.download_button("Download regularized station series",
                       reconstructed.to_csv().encode("utf-8"),
                       file_name="regularized_station.csv", mime="text/csv")

if len(series) < 20 or series.nunique() < 2:
    st.warning("Not enough consecutive nonconstant observations for diagnostics.")
    st.stop()

@st.cache_data(show_spinner=False)
def cached_adf(s):
    return adf_summary(s)

@st.cache_data(show_spinner=False)
def cached_stl(s):
    return decompose_daily(s)

st.markdown("### Stationarity — Augmented Dickey–Fuller test")
st.caption("Null hypothesis: a unit root is present. A p-value below 0.05 rejects that null; it does not prove that the series is fully stationary.")
transforms = {"Original": series, "First difference": series.diff().dropna()}
if len(series) >= 2 * DAILY_PERIOD:
    transforms["Daily difference (lag 48)"] = series.diff(DAILY_PERIOD).dropna()
adf_rows = []
for name, transformed in transforms.items():
    try:
        row = cached_adf(transformed)
        adf_rows.append({"Series": name, "ADF statistic": row["statistic"],
                         "p-value": row["p_value"], "Lags": row["lags"],
                         "5% critical value": row["critical_5pct"],
                         "Decision (5%)": "Reject unit root" if row["p_value"] < .05 else "Fail to reject"})
    except (ValueError, RuntimeError) as exc:
        st.info(f"{name}: {exc}")
if adf_rows:
    st.dataframe(pd.DataFrame(adf_rows).style.format({"ADF statistic": "{:.3f}",
        "p-value": "{:.4g}", "5% critical value": "{:.3f}"}), hide_index=True, use_container_width=True)

st.markdown("### Daily seasonal decomposition (STL)")
if len(series) >= 2 * DAILY_PERIOD:
    components = cached_stl(series)
    fig, axes = plt.subplots(4, 1, figsize=(12, 8), sharex=True, constrained_layout=True)
    for ax, name in zip(axes, components.columns):
        ax.plot(components.index, components[name], linewidth=.8)
        ax.set_ylabel(name + " (°C)")
        ax.grid(alpha=.2)
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Robust STL separates observed temperatures into trend, a repeating daily seasonal component and residual variation. Period = 48 half-hour measurements.")
else:
    st.info("STL needs at least 96 consecutive observations (two days).")

st.markdown("### ACF & PACF")
selected = st.selectbox("Series for correlation analysis", list(transforms))
s = transforms[selected]
max_lags = min(200, len(s) // 2 - 1)
if max_lags < 1 or s.nunique() < 2:
    st.info("Not enough variation for correlation analysis.")
    st.stop()
lags = st.slider("Number of lags (30 minutes each)", 1, max_lags, min(96, max_lags)) if max_lags > 1 else 1
left, right = st.columns(2)
for col, plot, title in [(left, plot_acf, "ACF"), (right, plot_pacf, "PACF")]:
    with col:
        fig, ax = plt.subplots(figsize=(7, 4))
        kwargs = {"method": "ywm"} if title == "PACF" else {}
        plot(s, lags=lags, ax=ax, **kwargs)
        ax.set_title(title + " — " + selected)
        ax.set_xlabel("Lag (30-minute steps)")
        if lags >= DAILY_PERIOD:
            ax.axvline(DAILY_PERIOD, color="orange", linestyle="--", alpha=.8)
        st.pyplot(fig)
        plt.close(fig)
st.caption("Lag 48 corresponds to 24 hours. Inspect the transformed series before choosing nonseasonal and seasonal model orders.")

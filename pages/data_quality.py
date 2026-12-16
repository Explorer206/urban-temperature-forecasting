import streamlit as st
import plotly.express as px

from utils import load_css, render_sidebar, page_header

st.set_page_config(page_title="Data Quality", page_icon="✅", layout="wide")
load_css()
render_sidebar()
page_header("✅", "Data Quality", "Audit station records before analysis and forecasting.")

if "quality_summary" not in st.session_state:
    st.info("Upload a CSV on the Overview page to generate its quality report.")
    st.stop()

s = st.session_state["quality_summary"]
report = st.session_state["station_report"]
flagged = st.session_state["flagged"]
st.caption(f"Dataset: {st.session_state['source_name']} • Expected interval: 30 minutes")
cols = st.columns(4)
for col, label, key in zip(cols, ["Raw rows", "Clean rows", "Duplicate keys", "Missing intervals"],
                            ["raw_rows", "clean_rows", "duplicates", "missing_intervals"]):
    col.metric(label, f"{s[key]:,}")
cols = st.columns(4)
for col, label, key in zip(cols, ["Missing temperature", "Invalid temperature",
                                  "Suspected spikes", "Off-grid timestamps"],
                           ["missing_temperature", "invalid_temperature", "suspected_spike", "off_grid"]):
    col.metric(label, f"{s[key]:,}")
st.caption(f"Invalid station/time keys: {s['invalid_keys']} • Invalid humidity: {s['invalid_humidity']} • Invalid coordinates: {s['invalid_coordinates']}")
st.markdown("### Issues by station")
issues = ["missing_intervals", "off_grid", "missing_temperature", "invalid_temperature",
          "invalid_humidity", "invalid_coordinates", "suspected_spike"]
long = report.melt(id_vars="station", value_vars=issues, var_name="issue", value_name="count")
st.plotly_chart(px.bar(long, x="station", y="count", color="issue", barmode="stack"),
                use_container_width=True)
st.dataframe(report, use_container_width=True, hide_index=True)
st.markdown("### Flagged observations")
st.dataframe(flagged, use_container_width=True, hide_index=True)
st.download_button("Download quality report", report.to_csv(index=False).encode("utf-8"),
                   file_name="station_quality_report.csv", mime="text/csv")
st.markdown("### Cleaning policy")
st.write("Invalid station/time keys, duplicate station/time pairs, missing or out-of-range temperature, invalid humidity and coordinates are excluded. Suspected isolated spikes are flagged for review, not removed automatically. Missing timestamps are counted within each station's observed span. No values are interpolated.")
st.warning("Missing or rejected observations can make time series irregular. Regularization and leakage-safe forecasting will be added in the next modeling step.")

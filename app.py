from pathlib import Path
import streamlit as st
import pandas as pd
import plotly.express as px
from preprocessing import audit_and_clean

from utils import (
    load_css,
    render_sidebar,
    metric_card,
    page_header,
    apply_plotly_style
)


st.set_page_config(
    page_title="Heat Analysis Dashboard",
    page_icon="🌡",
    layout="wide"
)

load_css()
render_sidebar()


def read_csv_with_encoding(uploaded_file):
    encodings = ["utf-8", "cp1252", "latin1"]

    for enc in encodings:
        try:
            uploaded_file.seek(0)

            df = pd.read_csv(
                uploaded_file,
                sep=";",
                encoding=enc
            )

            return df, enc

        except UnicodeDecodeError:
            continue

    raise ValueError(
        "Could not read the file with utf-8, cp1252, or latin1 encoding."
    )


left_header, right_header = st.columns([1.4, 1])

with left_header:
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-title">
                Heat Analysis<br>
                Dashboard
            </div>
            <div class="hero-subtitle">
                Analyze urban temperature data, explore spatial heat patterns,
                inspect time-series structure, fit ARMA models, and generate forecasts.
            </div>
            <div class="upload-info">
                <b>Required CSV columns:</b><br>
                <span class="pill">time</span>
                <span class="pill">station</span>
                <span class="pill">ta</span>
                <span class="pill">lat</span>
                <span class="pill">lon</span>
                <span class="pill">lcz</span>
                <span class="pill">humidity</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with right_header:
    page_header(
        "☁",
        "Upload Data",
        "Start by uploading a temperature CSV file."
    )

    source = st.radio("Data source", ["Synthetic demo", "Synthetic quality demo", "Upload CSV"])
    if source == "Upload CSV":
        uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
    else:
        demo_name = "synthetic_weather.csv" if source == "Synthetic demo" else "synthetic_weather_quality.csv"
        uploaded_file = Path(__file__).parent / "data" / demo_name


if uploaded_file is None:
    for key in ("data", "quality_summary", "station_report", "flagged", "source_name"):
        st.session_state.pop(key, None)
    st.info("Upload a CSV file to start the dashboard.")
    st.stop()


try:
    if isinstance(uploaded_file, Path):
        with uploaded_file.open("rb") as f:
            raw_df, used_encoding = read_csv_with_encoding(f)
    else:
        raw_df, used_encoding = read_csv_with_encoding(uploaded_file)
    df, quality_summary, station_report, flagged = audit_and_clean(raw_df)
    if df.empty:
        raise ValueError("No valid observations remain after cleaning.")

except Exception as e:
    for key in ("data", "quality_summary", "station_report", "flagged", "source_name"):
        st.session_state.pop(key, None)
    st.error(f"Could not load CSV file: {e}")
    st.stop()


st.session_state["data"] = df
st.session_state["quality_summary"] = quality_summary
st.session_state["station_report"] = station_report
st.session_state["flagged"] = flagged
st.session_state["source_name"] = uploaded_file.name

st.success(
    f"File loaded successfully. Encoding: {used_encoding}. "
    f"Rows: {len(df):,}. Stations: {df['station'].nunique()}."
)


if df["station"].str.startswith("Synthetic ").all():
    st.caption("Synthetic demonstration data; stations and measurements are simulated.")

st.markdown("## Dashboard Overview")

kpi1, kpi2, kpi3, kpi4 = st.columns(4)

with kpi1:
    metric_card(
        "📊",
        "Records",
        f"{len(df):,}",
        "measurements"
    )

with kpi2:
    metric_card(
        "📍",
        "Stations",
        f"{df['station'].nunique()}",
        "weather stations"
    )

with kpi3:
    metric_card(
        "🌡",
        "Temperature Range",
        f"{df['ta'].min():.1f} – {df['ta'].max():.1f} °C",
        "minimum to maximum"
    )

with kpi4:
    metric_card(
        "🕒",
        "Time Span",
        f"{df['time'].min().date()} → {df['time'].max().date()}",
        "dataset period"
    )


row1_left, row1_right = st.columns([1.2, 1])

with row1_left:
    page_header(
        "📈",
        "Temperature Overview",
        "Temperature time series for selected stations."
    )

    selected_stations = st.multiselect(
        "Select stations for overview",
        sorted(df["station"].unique()),
        default=list(sorted(df["station"].unique()))[:3]
    )

    if selected_stations:
        temp_df = df[df["station"].isin(selected_stations)]
    else:
        temp_df = df

    fig_temp = px.line(
        temp_df,
        x="time",
        y="ta",
        color="station",
        title="Temperature Time Series"
    )

    fig_temp.update_layout(
        xaxis_title="Time",
        yaxis_title="Temperature (°C)",
        legend_title_text="Station"
    )

    st.plotly_chart(
        apply_plotly_style(fig_temp, height=420),
        use_container_width=True
    )

with row1_right:
    page_header(
        "🗺",
        "Heat Map Preview",
        "Latest temperature values placed by latitude and longitude."
    )

    map_df = (
        df.sort_values("time")
        .groupby("station")
        .tail(1)
        .copy()
    )

    fig_map = px.scatter_map(
        map_df,
        lat="lat",
        lon="lon",
        color="ta",
        hover_name="station",
        hover_data={
            "ta": True,
            "humidity": True,
            "lcz": True,
            "lat": False,
            "lon": False
        },
        color_continuous_scale="Turbo",
        zoom=11,
        height=420
    )

    fig_map.update_layout(
        map_style="open-street-map",
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)"
    )

    st.plotly_chart(
        fig_map,
        use_container_width=True
    )


row2_left, row2_right = st.columns([1, 1])

with row2_left:
    page_header(
        "📊",
        "Temperature Distribution",
        "Distribution of measured air temperature values."
    )

    fig_hist = px.histogram(
        df,
        x="ta",
        nbins=40,
        title="Temperature Distribution"
    )

    fig_hist.update_layout(
        xaxis_title="Temperature (°C)",
        yaxis_title="Count"
    )

    st.plotly_chart(
        apply_plotly_style(fig_hist, height=360),
        use_container_width=True
    )

with row2_right:
    page_header(
        "📄",
        "Dataset Preview",
        "First rows of the uploaded dataset."
    )

    st.dataframe(
        df.head(15),
        use_container_width=True
    )


st.markdown(
    """
    <div class="insight-box">
        <b>Prototype workflow:</b>
        upload CSV → visualize temperature series → inspect spatial heat patterns →
        analyze ACF/PACF → fit ARMA model → generate forecast.
    </div>
    """,
    unsafe_allow_html=True
)
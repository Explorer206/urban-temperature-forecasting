import streamlit as st
import plotly.express as px

from utils import (
    load_css,
    render_sidebar,
    page_header,
    require_data,
    apply_plotly_style
)


st.set_page_config(
    page_title="Temperature Visualization",
    page_icon="📈",
    layout="wide"
)

load_css()
render_sidebar()

df = require_data()

page_header(
    "📈",
    "Temperature Visualization",
    "Explore temperature time series for selected weather stations."
)

selected_stations = st.multiselect(
    "Select stations",
    options=sorted(df["station"].unique()),
    default=list(sorted(df["station"].unique()))[:3]
)

if selected_stations:
    filtered = df[df["station"].isin(selected_stations)]
else:
    filtered = df

fig = px.line(
    filtered,
    x="time",
    y="ta",
    color="station",
    title="Temperature Time Series"
)

fig.update_layout(
    xaxis_title="Time",
    yaxis_title="Temperature (°C)",
    legend_title_text="Station"
)

st.plotly_chart(
    apply_plotly_style(fig, height=560),
    use_container_width=True
)

col1, col2 = st.columns([1, 1])

with col1:
    page_header(
        "📊",
        "Temperature Distribution",
        "Distribution of temperature values for selected stations."
    )

    fig_hist = px.histogram(
        filtered,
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

with col2:
    page_header(
        "📄",
        "Selected Data Preview",
        "First rows for the selected stations."
    )

    st.dataframe(
        filtered.head(20),
        use_container_width=True
    )
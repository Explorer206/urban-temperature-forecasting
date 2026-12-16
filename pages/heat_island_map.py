import streamlit as st
import plotly.express as px

from utils import (
    load_css,
    render_sidebar,
    page_header,
    metric_card,
    require_data
)


st.set_page_config(
    page_title="Heat Map",
    page_icon="🗺",
    layout="wide"
)

load_css()
render_sidebar()

df = require_data()

page_header(
    "🗺",
    "Heat Map",
    "Explore spatial temperature distribution across Bamberg."
)

timestamps = sorted(df["time"].dropna().unique())

left, right = st.columns([3, 1])

with right:
    selected_time = st.selectbox(
        "Select timestamp",
        timestamps
    )

snapshot = df[df["time"] == selected_time].copy()

with left:
    fig = px.scatter_map(
        snapshot,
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
        zoom=11,
        height=650,
        color_continuous_scale="Turbo"
    )

    fig.update_layout(
        map_style="open-street-map",
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

with right:
    metric_card(
        "📍",
        "Stations",
        snapshot["station"].nunique(),
        "visible at selected timestamp"
    )

    metric_card(
        "🌡",
        "Mean Temperature",
        f"{snapshot['ta'].mean():.1f} °C",
        "selected timestamp"
    )

    metric_card(
        "🔥",
        "Maximum Temperature",
        f"{snapshot['ta'].max():.1f} °C",
        "warmest station"
    )

    metric_card(
        "❄️",
        "Minimum Temperature",
        f"{snapshot['ta'].min():.1f} °C",
        "coolest station"
    )

st.markdown(
    """
    <div class="insight-box">
        <b>Map explanation:</b>
        Temperature points are placed on an OpenStreetMap base map using latitude
        and longitude from the dataset. Marker color represents air temperature.
    </div>
    """,
    unsafe_allow_html=True
)
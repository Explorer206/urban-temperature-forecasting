from pathlib import Path
import streamlit as st


BASE_DIR = Path(__file__).parent
CSS_PATH = BASE_DIR / "assets" / "styles.css"


def load_css():
    if CSS_PATH.exists():
        with open(CSS_PATH, encoding="utf-8") as f:
            st.markdown(
                f"<style>{f.read()}</style>",
                unsafe_allow_html=True
            )
    else:
        st.warning(f"CSS file not found: {CSS_PATH}")


def render_sidebar():
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-logo">
                <div class="sidebar-logo-icon">🏙️</div>
                <div class="sidebar-logo-title">BAMBERG</div>
                <div class="sidebar-logo-subtitle">Heat Analysis Lab</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("---")

        st.markdown("### Navigation")
        st.markdown("🏠 Overview")
        st.page_link("pages/data_quality.py", label="Data Quality", icon="✅")
        st.markdown("📈 Visualization")
        st.markdown("🗺 Heat Map")
        st.page_link("pages/acf_pacf.py", label="Time Series Diagnostics", icon="📊")
        st.markdown("⚙️ ARMA Model")
        st.page_link("pages/forecast.py", label="Forecast", icon="🔮")
        st.page_link("pages/model_evaluation.py", label="Model Evaluation", icon="📊")

        st.markdown(
            """
            <div class="sidebar-card">
                <b>Heat Analysis Dashboard</b><br><br>
                Interactive prototype for temperature analysis,
                spatial heat exploration, statistical analysis,
                modeling, and forecasting.
            </div>
            """,
            unsafe_allow_html=True
        )


def page_header(icon, title, subtitle):
    st.markdown(
        f"""
        <div class="section-card">
            <div class="section-header">
                <div class="section-icon">{icon}</div>
                <div>
                    <div class="section-title">{title}</div>
                    <div class="section-subtitle">{subtitle}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


def metric_card(icon, label, value, caption=""):
    st.markdown(
        f"""
        <div class="metric-grid-card">
            <div class="metric-icon">{icon}</div>
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-caption">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def require_data():
    if "data" not in st.session_state:
        st.warning("Please upload a CSV file on the Overview page first.")
        st.stop()

    return st.session_state["data"]


def apply_plotly_style(fig, height=420):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=50, b=20)
    )
    return fig
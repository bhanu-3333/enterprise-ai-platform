# -*- coding: utf-8 -*-
"""Home page UI redesign for LUMIX AI Dashboard.

Provides a premium landing experience with hero section, status strip, module cards,
intelligence flow diagram, dataset status, auto‑scrolling ticker and bottom CTA.
All backend logic, datasets, and navigation remain untouched.
"""

import streamlit as st
from config import logger, DATASETS
from utils.helper import (
    render_kpi_card,
    render_section_title,
    render_status_badge,
    render_dataset_status_card,
    get_chart_layout,
)

# ---------------------------------------------------------------------------
# Helper functions for UI components
# ---------------------------------------------------------------------------

def _hero_section() -> None:
    """Render the top hero with title, subtitle, CTA buttons and illustration."""
    col_left, col_right = st.columns([1.2, 1], gap="large")
    with col_left:
        st.markdown(
            """
            <h1 style='font-size:48px; font-weight:700; color:#1A1A2E; margin-bottom:0.3rem;'>
                Turn Business Data Into<br>Intelligent Decisions.
            </h1>
            <p style='font-size:18px; color:#4A4A5A; line-height:1.4;'>
                One intelligent platform for customer insights, sentiment intelligence, fraud detection, segmentation, data engineering and sales forecasting.
            </p>
            """,
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns([1, 1])
        with c1:
            if st.button("Explore Analytics", key="hero_explore"):
                # Switch to the first analytics module (e.g., Conversion)
                try:
                    st.switch_page("dashboard/conversion.py")
                except Exception:
                    logger.warning("st.switch_page unavailable; fallback to page link.")
        with c2:
            if st.button("View AI Modules", key="hero_modules"):
                try:
                    st.switch_page("dashboard/overview.py")
                except Exception:
                    logger.warning("st.switch_page unavailable.")
    with col_right:
        # Simple placeholder illustration – a small Plotly scatter representing AI engines
        import plotly.express as px
        import pandas as pd
        df = pd.DataFrame({
            "Engine": ["A", "B", "C", "D", "E", "F"],
            "Value": [1, 2, 3, 4, 5, 6],
        })
        fig = px.scatter(
            df,
            x="Engine",
            y="Value",
            size=[30] * 6,
            color="Engine",
            title="AI Engines",
        )
        fig.update_layout(
            get_chart_layout(),
            showlegend=False,
            margin=dict(l=0, r=0, t=30, b=0),
        )
        st.plotly_chart(fig, use_container_width=True)


def _status_strip() -> None:
    """Horizontal status badge strip below hero."""
    st.markdown("<hr>", unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            f"{render_status_badge('6 AI Engines', 'info')} <span style='margin-left:4px;'>● Active</span>",
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"{render_status_badge('4 Datasets', 'info')} <span style='margin-left:4px;'>● Connected</span>",
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f"{render_status_badge('Streamlit', 'info')} <span style='margin-left:4px;'>● Running</span>",
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            f"{render_status_badge('Analytics', 'info')} <span style='margin-left:4px;'>● Ready</span>",
            unsafe_allow_html=True,
        )
    st.markdown("<hr>", unsafe_allow_html=True)


def _module_cards() -> None:
    """Render the 6 AI module cards in a 3‑column layout."""
    st.markdown("## Explore Intelligence Modules")
    titles = [
        ("01", "Customer Conversion", "Neural Networks & predictive customer analytics"),
        ("02", "Sentiment Intelligence", "NLP, sentiment, entities & text insights"),
        ("03", "Risk Detection", "Fraud detection, LSTM, GRU & anomaly intelligence"),
        ("04", "Customer Segmentation", "K‑Means, DBSCAN & customer clustering"),
        ("05", "Feature Engineering", "Data cleaning, transformation & SMOTE pipelines"),
        ("06", "Sales Forecasting", "ARIMA, Prophet & future demand intelligence"),
    ]
    cols = st.columns(3)
    for idx, (num, title, desc) in enumerate(titles):
        with cols[idx % 3]:
            st.markdown(
                f"""
                <div class='dash-card' style='border-left:4px solid #E8364F; border-radius:16px; padding:20px; min-height:150px;'>
                    <div style='font-size:28px; font-weight:600; color:#E8364F;'>{num}</div>
                    <h3 style='margin:8px 0 4px 0; font-size:20px; color:#1A1A2E;'>{title}</h3>
                    <p style='font-size:13px; color:#4A4A5A;'>{desc}</p>
                    <div style='margin-top:8px;'>
                        <a href="" style='color:#E8364F; text-decoration:none;'>View &rarr;</a>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _intelligence_flow() -> None:
    """Simple horizontal flow diagram showing data → engineering → AI → insights → decisions."""
    st.markdown("## Intelligence Flow")
    flow_html = """
    <div style='display:flex; align-items:center; justify-content:center; gap:12px; flex-wrap:wrap;'>
        <div style='padding:12px 16px; background:#FFFFFF; border:1px solid #EEEEE8; border-radius:12px;'>REAL BUSINESS DATA</div>
        <div style='font-size:24px; color:#E8364F;'>&darr;</div>
        <div style='padding:12px 16px; background:#FFFFFF; border:1px solid #EEEEE8; border-radius:12px;'>DATA ENGINEERING</div>
        <div style='font-size:24px; color:#E8364F;'>&darr;</div>
        <div style='padding:12px 16px; background:#FFFFFF; border:1px solid #EEEEE8; border-radius:12px;'>AI / ML ENGINES</div>
        <div style='font-size:24px; color:#E8364F;'>&darr;</div>
        <div style='padding:12px 16px; background:#FFFFFF; border:1px solid #EEEEE8; border-radius:12px;'>BUSINESS INSIGHTS</div>
        <div style='font-size:24px; color:#E8364F;'>&darr;</div>
        <div style='padding:12px 16px; background:#FFFFFF; border:1px solid #EEEEE8; border-radius:12px;'>SMART DECISIONS</div>
    </div>
    """
    st.markdown(flow_html, unsafe_allow_html=True)


def _dataset_status() -> None:
    """Compact cards for the four default datasets."""
    st.markdown("## Connected Data Sources")
    ds_names = [
        ("Mall Customer Segmentation", "Customer Intelligence"),
        ("Amazon Reviews", "NLP Intelligence"),
        ("Credit Card Fraud Detection", "Risk Intelligence"),
        ("Superstore Sales", "Sales Intelligence"),
    ]
    cols = st.columns(4)
    for i, (name, label) in enumerate(ds_names):
        # Locate dataset info from DATASETS dict
        info = next((v for k, v in DATASETS.items() if v["name"] == name), None)
        status = "loaded" if info and (info["path"].exists()) else "missing"
        with cols[i % 4]:
            render_dataset_status_card(
                name=name,
                status=status,
                description=label,
                filename=info["filename"] if info else "",
            )


def _ticker_marquee() -> None:
    """Auto‑scrolling infinite ticker near the bottom of the page."""
    marquee_css = """
    <style>
    .marquee {
        width: 100%;
        overflow: hidden;
        background: #F23855; /* LUMIX red */
        color: #FFFFFF;
        height: 70px;
        display: flex;
        align-items: center;
        font-weight: 600;
        font-size: 16px;
        position: relative;
    }
    .marquee-track {
        display: flex;
        width: max-content;
        animation: marquee-scroll 25s linear infinite;
        will-change: transform;
    }
    .marquee-content {
        display: flex;
        flex-shrink: 0;
        align-items: center;
        white-space: nowrap;
        padding: 0 2rem;
    }
    .marquee-content span {
        margin: 0 1rem;
    }
    @keyframes marquee-scroll {
        from { transform: translateX(0); }
        to { transform: translateX(-50%); }
    }
    .marquee:hover .marquee-track { animation-play-state: paused; }
    </style>
    """
    st.markdown(marquee_css, unsafe_allow_html=True)
    items = [
        "CUSTOMER INTELLIGENCE",
        "SENTIMENT ANALYSIS",
        "FRAUD DETECTION",
        "CUSTOMER SEGMENTATION",
        "FEATURE ENGINEERING",
        "SALES FORECASTING",
        "NEURAL NETWORKS",
        "NLP",
        "LSTM + GRU",
        "ARIMA + PROPHET",
    ]
    content = " ✦ ".join(items) + " ✦"
    html = f"""
    <div class='marquee'>
        <div class='marquee-track'>
            <div class='marquee-content'><span>{content}</span></div>
            <div class='marquee-content' aria-hidden='true'><span>{content}</span></div>
        </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)





def _bottom_cta() -> None:
    """Final call‑to‑action section."""
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align:center; padding:24px 0;'>
            <h2 style='font-size:32px; color:#1A1A2E; margin-bottom:8px;'>From Raw Data to Real Decisions.</h2>
            <p style='font-size:16px; color:#4A4A5A; margin-bottom:16px;'>Explore six integrated AI engines built to transform enterprise data into actionable intelligence.</p>
            <a href='#' style='background:#E8364F; color:#FFFFFF; padding:12px 24px; border-radius:8px; text-decoration:none; font-weight:600;'>Start Exploring →</a>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render() -> None:
    """Main entry point for the Home page UI."""
    try:
        logger.info("Rendering redesigned Home dashboard.")
        # Inject any additional CSS needed for the ticker (already done in helper via st.markdown)
        _hero_section()
        _status_strip()
        _module_cards()
        _intelligence_flow()
        _dataset_status()
        _ticker_marquee()
        _bottom_cta()
    except Exception as e:
        logger.error(f"Error rendering home page: {str(e)}")
        st.error(f"Failed to load Home dashboard: {str(e)}")

import streamlit as st
from config import PAGES
from utils.helper import inject_premium_css

# Configure the Streamlit Page
st.set_page_config(
    page_title="Enterprise AI Business Intelligence Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject Global Premium Theme Styling
inject_premium_css()

# ===== SIDEBAR =====

# Brand / Logo Section
st.sidebar.markdown(
    """
    <div style="display: flex; align-items: center; gap: 12px; padding: 8px 0 20px 0;">
        <div style="width: 40px; height: 40px; border-radius: 50%; background: linear-gradient(135deg, #E8364F, #FF6B81); display: flex; align-items: center; justify-content: center; flex-shrink: 0;">
            <span style="color: white; font-weight: 700; font-size: 16px;">L</span>
        </div>
        <div>
            <div style="font-size: 16px; font-weight: 700; color: #1A1A2E; line-height: 1.2;">LUMIX AI</div>
            <div style="font-size: 11px; color: #8A8A9A; font-weight: 400;">BI & Analytics Platform</div>
        </div>
        <span style="color: #B0B0BA; font-size: 12px; margin-left: auto;">▾</span>
    </div>
    """,
    unsafe_allow_html=True
)

# Starred / Recent labels
st.sidebar.markdown(
    """
    <div style="display: flex; gap: 16px; margin-bottom: 16px; padding: 0 4px;">
        <span style="font-size: 12px; color: #B0B0BA; font-weight: 500;">☆ Starred</span>
        <span style="font-size: 12px; color: #B0B0BA; font-weight: 500;">⏱ Recent</span>
    </div>
    <div style="font-size: 11px; font-weight: 600; color: #B0B0BA; text-transform: uppercase; letter-spacing: 1.2px; margin-bottom: 8px; padding: 0 4px;">Main</div>
    """,
    unsafe_allow_html=True
)

# Sidebar Menu Options — icons prepended for clean navigation look
navigation_options = [
    "Home",
    "Customer Analytics",
    "NLP Analysis",
    "Risk Detection",
    "Customer Segmentation",
    "Feature Engineering",
    "Sales Forecasting"
]

# Navigation icons mapped to each option
nav_icons = {
    "Home": "⌂",
    "Customer Analytics": "◎",
    "NLP Analysis": "✎",
    "Risk Detection": "⚑",
    "Customer Segmentation": "◈",
    "Feature Engineering": "⚙",
    "Sales Forecasting": "◔"
}

# Display format with icons
nav_display = [f"{nav_icons.get(opt, '•')}  {opt}" for opt in navigation_options]

selected_display = st.sidebar.radio(
    "Navigation",
    nav_display,
    label_visibility="collapsed"
)

# Map display string back to page name
selected_page = navigation_options[nav_display.index(selected_display)]

# Platform version info at bottom
st.sidebar.markdown(
    """
    <div style="margin-top: 40px; padding-top: 16px; border-top: 1px solid #EEEEE8;">
        <div style="font-size: 11px; color: #B0B0BA; line-height: 1.8;">
            <span style="font-weight: 600; color: #8A8A9A;">Platform</span> v1.0.0<br/>
            <span style="font-weight: 600; color: #8A8A9A;">Stack</span> Python · Streamlit · PyTorch · Scikit-learn
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# Routing Logic
if selected_page == "Home":
    import dashboard.home as home
    home.render()
elif selected_page == "Customer Analytics":
    import dashboard.analytics as analytics
    analytics.render()
elif selected_page == "NLP Analysis":
    import dashboard.nlp as nlp
    nlp.render()
elif selected_page == "Risk Detection":
    import dashboard.risk as risk
    risk.render()
elif selected_page == "Customer Segmentation":
    import dashboard.segmentation as segmentation
    segmentation.render()
elif selected_page == "Feature Engineering":
    import dashboard.feature as feature
    feature.render()
elif selected_page == "Sales Forecasting":
    import dashboard.forecasting as forecasting
    forecasting.render()

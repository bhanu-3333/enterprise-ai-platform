import streamlit as st
from config import logger

# ---------------------------------------------------------------------------
# Premium SaaS Dashboard — Design System & Reusable UI Components
# ---------------------------------------------------------------------------

def inject_premium_css() -> None:
    """
    Injects custom CSS to give the Streamlit dashboard a premium, modern SaaS
    design inspired by the Codename.com reference: warm off-white background,
    white rounded cards, rose accent, Inter typography.
    """
    try:
        css_content = """
        <style>
        /* ===== TYPOGRAPHY ===== */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

        html, body, [class*="css"], .stMarkdown, .stText, p, span, label, h1, h2, h3, h4, h5, h6 {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
        }

        /* ===== GLOBAL PAGE ===== */
        .stApp {
            background-color: #FAF9F7 !important;
        }

        /* Reduce default Streamlit padding */
        .block-container {
            padding-top: 2rem !important;
            padding-bottom: 2rem !important;
            max-width: 1280px !important;
        }

        /* ===== HIDE STREAMLIT CHROME ===== */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header[data-testid="stHeader"] {
            background-color: transparent !important;
            border-bottom: none !important;
            height: 0 !important;
            min-height: 0 !important;
            padding: 0 !important;
            overflow: hidden !important;
        }
        /* Hide the Deploy button */
        .stDeployButton,
        button[data-testid="stBaseButton-header"],
        [data-testid="stToolbar"] {
            display: none !important;
            visibility: hidden !important;
        }
        /* Hide running/status widget at top-right */
        [data-testid="stStatusWidget"] {
            display: none !important;
        }

        /* ===== SIDEBAR ===== */
        section[data-testid="stSidebar"] {
            background-color: #FFFFFF !important;
            border-right: 1px solid #EEEEE8 !important;
            width: 280px !important;
            min-width: 280px !important;
        }

        section[data-testid="stSidebar"] .stMarkdown,
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] label {
            color: #4A4A5A !important;
        }

        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3 {
            color: #1A1A2E !important;
        }

        /* Hide radio button circles for sidebar navigation */
        section[data-testid="stSidebar"] div[role="radiogroup"] {
            gap: 2px !important;
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] label {
            background-color: transparent !important;
            border: none !important;
            border-radius: 10px !important;
            padding: 9px 16px !important;
            margin: 1px 0 !important;
            cursor: pointer !important;
            transition: all 0.2s ease !important;
            font-size: 14px !important;
            font-weight: 500 !important;
            color: #5A5A6A !important;
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
            background-color: #FFF0F1 !important;
            color: #E8364F !important;
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"],
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
            background-color: #FFF0F1 !important;
            color: #E8364F !important;
            font-weight: 600 !important;
        }

        /* Hide radio dot indicators */
        section[data-testid="stSidebar"] div[role="radiogroup"] label div[data-testid="stMarkdownContainer"] {
            padding-left: 0 !important;
        }

        section[data-testid="stSidebar"] .stRadio > div > div > label > div:first-child {
            display: none !important;
        }

        /* ===== KPI CARDS ===== */
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #EEEEE8;
            border-radius: 16px;
            padding: 22px 24px;
            margin: 6px 0;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04);
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }

        .kpi-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.06);
        }

        .kpi-value {
            font-size: 28px;
            font-weight: 700;
            color: #1A1A2E;
            margin-bottom: 2px;
            line-height: 1.2;
        }

        .kpi-label {
            font-size: 12px;
            color: #8A8A9A;
            font-weight: 500;
            text-transform: uppercase;
            letter-spacing: 0.8px;
            margin-bottom: 6px;
        }

        .kpi-delta {
            font-size: 12px;
            margin-top: 8px;
            font-weight: 600;
            display: inline-block;
            padding: 2px 10px;
            border-radius: 20px;
        }

        .delta-up {
            color: #27AE60;
            background-color: #EAFAF1;
        }

        .delta-down {
            color: #E8364F;
            background-color: #FFF0F1;
        }

        /* ===== PAGE HEADER ===== */
        .page-header {
            margin-bottom: 28px;
        }

        .page-header .page-title {
            font-size: 28px;
            font-weight: 700;
            color: #1A1A2E;
            margin: 0 0 4px 0;
            line-height: 1.3;
        }

        .page-header .page-subtitle {
            font-size: 14px;
            color: #8A8A9A;
            font-weight: 400;
            margin: 0;
        }

        .page-header .page-dataset-badge {
            display: inline-block;
            background-color: #F5F5F0;
            color: #5A5A6A;
            font-size: 12px;
            font-weight: 500;
            padding: 4px 12px;
            border-radius: 20px;
            margin-top: 8px;
            border: 1px solid #EEEEE8;
        }

        /* ===== DASHBOARD CARDS ===== */
        .dash-card {
            background: #FFFFFF;
            border: 1px solid #EEEEE8;
            border-radius: 16px;
            padding: 24px;
            margin-bottom: 16px;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04);
        }

        .dash-card-title {
            font-size: 15px;
            font-weight: 600;
            color: #1A1A2E;
            margin: 0 0 4px 0;
        }

        .dash-card-subtitle {
            font-size: 12px;
            color: #8A8A9A;
            font-weight: 400;
            margin: 0 0 16px 0;
        }

        /* ===== SECTION TITLES ===== */
        .section-title {
            font-size: 18px;
            font-weight: 600;
            color: #1A1A2E;
            margin: 24px 0 12px 0;
            padding-bottom: 8px;
            border-bottom: 2px solid #FAF0F0;
        }

        /* ===== STATUS BADGES ===== */
        .status-badge {
            display: inline-block;
            padding: 4px 12px;
            border-radius: 20px;
            font-size: 12px;
            font-weight: 600;
            margin: 2px 4px;
        }

        .status-success {
            background-color: #EAFAF1;
            color: #27AE60;
        }

        .status-warning {
            background-color: #FFF8E6;
            color: #D4A017;
        }

        .status-error {
            background-color: #FFF0F1;
            color: #E8364F;
        }

        .status-info {
            background-color: #EBF5FB;
            color: #2E86C1;
        }

        /* ===== DATASET STATUS CARD ===== */
        .dataset-status-card {
            background: #FFFFFF;
            border: 1px solid #EEEEE8;
            border-radius: 16px;
            padding: 24px;
            margin: 12px 0;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04);
        }

        .dataset-status-card.missing {
            border-left: 4px solid #D4A017;
        }

        .dataset-status-card.loaded {
            border-left: 4px solid #27AE60;
        }

        .dataset-status-card .ds-name {
            font-size: 16px;
            font-weight: 600;
            color: #1A1A2E;
            margin-bottom: 4px;
        }

        .dataset-status-card .ds-desc {
            font-size: 13px;
            color: #8A8A9A;
            margin-bottom: 12px;
        }

        .dataset-status-card .ds-file {
            font-size: 12px;
            color: #5A5A6A;
            font-family: 'SF Mono', 'Fira Code', monospace;
            background: #F5F5F0;
            padding: 3px 10px;
            border-radius: 6px;
            display: inline-block;
        }

        /* ===== CUSTOM BUTTONS ===== */
        div.stButton > button {
            background-color: #E8364F !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
            border: none !important;
            padding: 10px 24px !important;
            border-radius: 10px !important;
            box-shadow: 0 2px 8px rgba(232, 54, 79, 0.15) !important;
            transition: all 0.2s ease !important;
            font-size: 14px !important;
        }

        div.stButton > button:hover {
            background-color: #D42D45 !important;
            transform: translateY(-1px) !important;
            box-shadow: 0 4px 14px rgba(232, 54, 79, 0.25) !important;
        }

        div.stButton > button:active {
            transform: translateY(0px) !important;
        }

        /* ===== CUSTOM TABS ===== */
        button[data-baseweb="tab"] {
            font-weight: 500 !important;
            color: #8A8A9A !important;
            border-bottom: 2px solid transparent !important;
            transition: all 0.2s ease !important;
            font-size: 14px !important;
            padding: 10px 20px !important;
        }

        button[data-baseweb="tab"]:hover {
            color: #E8364F !important;
        }

        button[aria-selected="true"] {
            color: #E8364F !important;
            border-bottom-color: #E8364F !important;
            font-weight: 600 !important;
        }

        /* Tab panel highlight bar */
        div[data-baseweb="tab-highlight"] {
            background-color: #E8364F !important;
        }

        /* ===== EXPANDER ===== */
        details[data-testid="stExpander"] {
            background-color: #FFFFFF !important;
            border: 1px solid #EEEEE8 !important;
            border-radius: 12px !important;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04) !important;
            margin-bottom: 12px !important;
        }

        details[data-testid="stExpander"] summary {
            font-weight: 600 !important;
            color: #1A1A2E !important;
        }

        /* ===== SELECTBOX / SLIDER ===== */
        div[data-baseweb="select"] > div {
            background-color: #FFFFFF !important;
            border: 1px solid #EEEEE8 !important;
            border-radius: 10px !important;
        }

        div[data-baseweb="select"] > div:focus-within {
            border-color: #E8364F !important;
            box-shadow: 0 0 0 1px #E8364F !important;
        }

        /* ===== FILE UPLOADER ===== */
        section[data-testid="stFileUploader"] {
            background-color: #FFFFFF !important;
            border: 2px dashed #E0E0D8 !important;
            border-radius: 12px !important;
            padding: 16px !important;
        }

        section[data-testid="stFileUploader"]:hover {
            border-color: #E8364F !important;
        }

        /* ===== ALERTS / INFO / WARNING ===== */
        .stAlert {
            border-radius: 12px !important;
            border: 1px solid #EEEEE8 !important;
        }

        /* ===== DATAFRAME ===== */
        .stDataFrame {
            border-radius: 12px !important;
            overflow: hidden !important;
        }

        /* ===== HR / DIVIDERS ===== */
        hr {
            border: none !important;
            height: 1px !important;
            background-color: #EEEEE8 !important;
            margin: 24px 0 !important;
        }

        /* ===== PROGRESS BAR ===== */
        div[data-testid="stProgress"] > div > div {
            background-color: #E8364F !important;
        }

        /* ===== METRIC ===== */
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #EEEEE8;
            border-radius: 12px;
            padding: 16px;
        }

        div[data-testid="stMetric"] label {
            color: #8A8A9A !important;
        }

        div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
            color: #1A1A2E !important;
        }

        /* ===== CHECKBOX ===== */
        .stCheckbox label span {
            color: #4A4A5A !important;
        }

        /* ===== SLIDER ===== */
        div[data-testid="stSlider"] div[role="slider"] {
            background-color: #E8364F !important;
        }

        /* ===== TEXT INPUT ===== */
        .stTextInput input, .stTextArea textarea {
            border: 1px solid #EEEEE8 !important;
            border-radius: 10px !important;
            background-color: #FFFFFF !important;
            color: #1A1A2E !important;
        }

        .stTextInput input:focus, .stTextArea textarea:focus {
            border-color: #E8364F !important;
            box-shadow: 0 0 0 1px #E8364F !important;
        }

        /* ===== SUCCESS / INFO / WARNING OVERRIDES ===== */
        div[data-testid="stNotification"] {
            border-radius: 10px !important;
        }

        /* ===== RESPONSIVE ===== */
        @media (max-width: 768px) {
            .block-container {
                padding-left: 1rem !important;
                padding-right: 1rem !important;
            }

            .kpi-card {
                padding: 16px 18px;
            }

            .kpi-value {
                font-size: 22px;
            }

            .page-header .page-title {
                font-size: 22px;
            }
        }
        </style>
        """
        st.markdown(css_content, unsafe_allow_html=True)
    except Exception as e:
        logger.error(f"Failed to inject premium CSS: {str(e)}")


def render_kpi_card(label: str, value: str, delta: str = None, delta_type: str = "up") -> None:
    """
    Renders a premium white KPI card with dark text and optional rose/green badge.

    Args:
        label: Card description
        value: Major metric display string
        delta: Sub-metric or change display string (optional)
        delta_type: Change direction, either 'up' (green) or 'down' (red)
    """
    try:
        delta_html = ""
        if delta:
            css_class = "delta-up" if delta_type == "up" else "delta-down"
            arrow = "▲" if delta_type == "up" else "▼"
            delta_html = f'<div class="kpi-delta {css_class}">{arrow} {delta}</div>'

        card_html = f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {delta_html}
        </div>
        """
        st.markdown(card_html, unsafe_allow_html=True)
    except Exception as e:
        logger.error(f"Failed to render KPI card for {label}: {str(e)}")
        st.metric(label=label, value=value, delta=delta)


def render_header(title: str) -> None:
    """
    Renders a clean, bold page header (kept for backward compatibility).

    Args:
        title: Main header title string
    """
    try:
        st.markdown(
            f'<div class="page-header"><h1 class="page-title">{title}</h1></div>',
            unsafe_allow_html=True
        )
    except Exception as e:
        logger.error(f"Failed to render header: {str(e)}")
        st.title(title)


def render_page_header(title: str, subtitle: str = "", dataset_name: str = "") -> None:
    """
    Renders a full page header with title, subtitle, and optional dataset badge.

    Args:
        title: Large bold page title
        subtitle: Muted description below the title
        dataset_name: Optional dataset identifier shown as a pill/badge
    """
    try:
        badge_html = ""
        if dataset_name:
            badge_html = f'<div class="page-dataset-badge">📊 {dataset_name}</div>'

        header_html = f"""
        <div class="page-header">
            <h1 class="page-title">{title}</h1>
            <p class="page-subtitle">{subtitle}</p>
            {badge_html}
        </div>
        """
        st.markdown(header_html, unsafe_allow_html=True)
    except Exception as e:
        logger.error(f"Failed to render page header: {str(e)}")
        st.title(title)
        if subtitle:
            st.caption(subtitle)


def render_section_title(title: str) -> None:
    """
    Renders a medium/semi-bold section heading with a subtle bottom border.

    Args:
        title: Section heading text
    """
    try:
        st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    except Exception as e:
        logger.error(f"Failed to render section title: {str(e)}")
        st.subheader(title)


def render_status_badge(text: str, status: str = "info") -> str:
    """
    Returns HTML for a small colored status badge.

    Args:
        text: Badge text
        status: One of 'success', 'warning', 'error', 'info'

    Returns:
        HTML string for the badge
    """
    return f'<span class="status-badge status-{status}">{text}</span>'


def render_dashboard_card_start(title: str = "", subtitle: str = "") -> None:
    """
    Renders the opening of a dashboard card container.

    Args:
        title: Optional card title
        subtitle: Optional card subtitle
    """
    title_html = f'<div class="dash-card-title">{title}</div>' if title else ""
    subtitle_html = f'<div class="dash-card-subtitle">{subtitle}</div>' if subtitle else ""
    st.markdown(f'<div class="dash-card">{title_html}{subtitle_html}', unsafe_allow_html=True)


def render_dashboard_card_end() -> None:
    """Closes a dashboard card container."""
    st.markdown('</div>', unsafe_allow_html=True)


def render_dataset_status_card(name: str, status: str, description: str, filename: str) -> None:
    """
    Renders a compact dataset status card.

    Args:
        name: Dataset display name
        status: 'loaded' or 'missing'
        description: Dataset purpose/description
        filename: Required filename
    """
    try:
        status_class = "loaded" if status == "loaded" else "missing"
        badge = render_status_badge("✓ Loaded", "success") if status == "loaded" else render_status_badge("Missing", "warning")

        card_html = f"""
        <div class="dataset-status-card {status_class}">
            <div class="ds-name">{name} {badge}</div>
            <div class="ds-desc">{description}</div>
            <div class="ds-file">{filename}</div>
        </div>
        """
        st.markdown(card_html, unsafe_allow_html=True)
    except Exception as e:
        logger.error(f"Failed to render dataset status card: {str(e)}")
        st.write(f"**{name}** ({filename}): {status}")


def get_chart_layout() -> dict:
    """
    Returns a standard Plotly layout dict for the light dashboard theme.
    Ensures consistent chart appearance across all pages.

    Returns:
        Dictionary of Plotly layout properties
    """
    return dict(
        paper_bgcolor='#FFFFFF',
        plot_bgcolor='#FAFAFA',
        font=dict(family='Inter, sans-serif', color='#1A1A2E', size=12),
        margin=dict(l=20, r=20, t=35, b=20),
        xaxis=dict(gridcolor='#F0F0EA', showgrid=True, zeroline=False),
        yaxis=dict(gridcolor='#F0F0EA', showgrid=True, zeroline=False),
        legend=dict(
            bgcolor='rgba(255,255,255,0.9)',
            bordercolor='#EEEEE8',
            borderwidth=1,
            font=dict(size=11)
        ),
        colorway=['#E8364F', '#2E86C1', '#27AE60', '#F39C12', '#8E44AD', '#1ABC9C', '#E74C3C', '#3498DB']
    )


# Primary chart accent color for single-series charts
CHART_ACCENT = "#E8364F"
CHART_SECONDARY = "#2E86C1"

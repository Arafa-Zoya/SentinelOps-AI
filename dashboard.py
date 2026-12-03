
import html
import math
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Make the src package available when running dashboard.py from the project root.
sys.path.insert(0, str(Path(__file__).parent / "src"))

from sentinelops.data_generator import generate_events
from sentinelops.detector import RANDOM_STATE, detect_anomalies
from sentinelops.evaluation import (
    BENCHMARK_NOTE,
    CLASS_NAMES,
    TEST_SEED,
    TRAIN_SEED,
    run_evaluation,
)
from sentinelops.incident_engine import investigate_events, score_event
from sentinelops.response_engine import SIMULATION_LABEL, ResponseEngine, ResponseEngineError


st.set_page_config(
    page_title="SentinelOps AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

DEFAULT_SEED = 42

PAGES = [
    "Overview",
    "Threat Analytics",
    "Incident Center",
    "AI Investigation Workflow",
    "Model Evaluation",
]
PAGE_ICONS = {
    "Overview": "◎",
    "Threat Analytics": "▤",
    "Incident Center": "⚑",
    "AI Investigation Workflow": "⛓",
    "Model Evaluation": "✓",
}

SEVERITY_ORDER = ["Critical", "High", "Medium", "Low"]
STATUS_ORDER = ["Pending Approval", "Approved (Simulated)", "Rejected", "Resolved"]
SEVERITY_COLORS = {
    "Critical": "#ff4d6d",
    "High": "#ff9f43",
    "Medium": "#ffd54a",
    "Low": "#4ade80",
}
STATUS_COLORS = {
    "Pending Approval": "#22e5ff",
    "Approved (Simulated)": "#9b6bff",
    "Rejected": "#ff4d6d",
    "Resolved": "#4ade80",
}
PALETTE = ["#22e5ff", "#9b6bff", "#3b82f6", "#4ade80", "#ff9f43", "#ff4d6d"]
GRANULARITY_HOURS = {"Hourly": 1, "6-hour": 6, "Daily": 24}

TEXT = "#e8f0ff"
MUTED = "#a9bbe6"
PANEL = "#0b1634"
BORDER = "#263653"
CYAN = "#22e5ff"
VIOLET = "#9b6bff"


# --------------------------------------------------------------------------- #
# Theme (CSS)
# --------------------------------------------------------------------------- #

BASE_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;600;700&display=swap');

:root {
    --bg: #050b1f;
    --panel: #0b1634;
    --panel-2: #10182b;
    --border: #263653;
    --text: #e8f0ff;
    --muted: #a9bbe6;
    --cyan: #22e5ff;
    --violet: #9b6bff;
}

/* ---------- Base app ---------- */
.stApp {
    background:
        radial-gradient(700px 420px at 90% -5%, rgba(155, 107, 255, 0.18), transparent),
        radial-gradient(700px 480px at -5% 105%, rgba(34, 229, 255, 0.13), transparent),
        linear-gradient(rgba(34, 229, 255, 0.045) 1px, transparent 1px),
        linear-gradient(90deg, rgba(34, 229, 255, 0.045) 1px, transparent 1px),
        var(--bg);
    background-size: auto, auto, 44px 44px, 44px 44px, auto;
    color: var(--text);
    font-family: 'Sora', system-ui, -apple-system, 'Segoe UI', sans-serif;
}
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1400px; }

/* ---------- Typography ---------- */
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {
    color: #ffffff;
    font-family: 'Sora', system-ui, sans-serif;
    letter-spacing: 0.2px;
}
.stApp h1 { text-shadow: 0 0 22px rgba(34, 229, 255, 0.35); }
.stApp p, .stApp li, .stApp label, .stApp span { color: var(--text); }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * { color: var(--muted) !important; }
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p, .stApp label p {
    color: var(--text) !important;
    font-weight: 600;
    font-size: 0.9rem;
}
hr { border-color: var(--border) !important; opacity: 0.8; }
a { color: var(--cyan) !important; }

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b1330 0%, #080e22 100%);
    border-right: 1px solid rgba(34, 229, 255, 0.25);
}
section[data-testid="stSidebar"] *,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: var(--text);
}
section[data-testid="stSidebar"] h1 { font-size: 1.35rem; text-shadow: 0 0 14px rgba(34, 229, 255, 0.4); }

/* ---------- Metric cards ---------- */
div[data-testid="stMetric"] {
    background: linear-gradient(145deg, rgba(16, 28, 58, 0.92), rgba(11, 22, 52, 0.92));
    border: 1px solid rgba(34, 229, 255, 0.28);
    border-radius: 14px;
    padding: 16px 18px;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.06), 0 8px 26px rgba(0, 0, 0, 0.45);
    transition: border-color 0.25s, box-shadow 0.25s, transform 0.25s;
}
div[data-testid="stMetric"]:hover {
    border-color: var(--cyan);
    box-shadow: 0 0 22px rgba(34, 229, 255, 0.22), 0 8px 26px rgba(0, 0, 0, 0.45);
    transform: translateY(-2px);
}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {
    color: var(--muted) !important;
    font-size: 0.85rem;
}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * {
    color: var(--cyan) !important;
    font-weight: 700;
    text-shadow: 0 0 16px rgba(34, 229, 255, 0.45);
}

/* ---------- Bordered containers (cards) ---------- */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(11, 22, 52, 0.72);
    border: 1px solid rgba(34, 229, 255, 0.2) !important;
    border-radius: 14px;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05), 0 10px 32px rgba(0, 0, 0, 0.4);
    backdrop-filter: blur(6px);
}

/* ---------- Select boxes and multiselects ---------- */
[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
[data-testid="stMultiSelect"] div[data-baseweb="select"] > div {
    background-color: #0b1634 !important;
    border: 1px solid #2f4a7d !important;
    border-radius: 10px;
    color: var(--text) !important;
}
[data-testid="stSelectbox"] div[data-baseweb="select"] > div:focus-within,
[data-testid="stMultiSelect"] div[data-baseweb="select"] > div:focus-within {
    border-color: var(--cyan) !important;
    box-shadow: 0 0 0 1px var(--cyan), 0 0 14px rgba(34, 229, 255, 0.25);
}
[data-testid="stSelectbox"] div[data-baseweb="select"] *,
[data-testid="stMultiSelect"] div[data-baseweb="select"] input {
    color: var(--text) !important;
    -webkit-text-fill-color: var(--text) !important;
}
[data-testid="stSelectbox"] div[data-baseweb="select"] svg,
[data-testid="stMultiSelect"] div[data-baseweb="select"] svg { fill: var(--cyan) !important; }

/* Selected multiselect chips: cyan/navy instead of the default red */
[data-testid="stMultiSelect"] span[data-baseweb="tag"] {
    background: rgba(34, 229, 255, 0.16) !important;
    background-color: rgba(34, 229, 255, 0.16) !important;
    border: 1px solid rgba(34, 229, 255, 0.65) !important;
    border-radius: 8px;
    color: #ffffff !important;
}
[data-testid="stMultiSelect"] span[data-baseweb="tag"] span {
    background: transparent !important;
    color: #ffffff !important;
}
[data-testid="stMultiSelect"] span[data-baseweb="tag"] svg { fill: #cfe9ff !important; }

/* Dropdown menus (rendered in a popover outside the widget) */
div[data-baseweb="popover"] ul[role="listbox"],
div[data-baseweb="popover"] div[data-baseweb="menu"] {
    background-color: #0b1634 !important;
    border: 1px solid var(--border);
}
div[data-baseweb="popover"] ul[role="listbox"] li {
    color: var(--text) !important;
    background: transparent !important;
}
div[data-baseweb="popover"] ul[role="listbox"] li:hover,
div[data-baseweb="popover"] ul[role="listbox"] li[aria-selected="true"] {
    background: rgba(34, 229, 255, 0.16) !important;
}

/* ---------- Text inputs ---------- */
[data-testid="stTextInput"] div[data-baseweb="input"],
[data-testid="stTextInput"] div[data-baseweb="base-input"],
[data-testid="stTextInputRootElement"] {
    background-color: #0b1634 !important;
    border: 1px solid #2f4a7d !important;
    border-radius: 10px;
}
[data-testid="stTextInput"] input {
    background-color: #0b1634 !important;
    color: var(--text) !important;
    -webkit-text-fill-color: var(--text) !important;
    caret-color: var(--cyan);
}
[data-testid="stTextInput"] input::placeholder { color: #7f93c4 !important; -webkit-text-fill-color: #7f93c4 !important; }
[data-testid="stTextInput"] div[data-baseweb="input"]:focus-within,
[data-testid="stTextInputRootElement"]:focus-within {
    border-color: var(--cyan) !important;
    box-shadow: 0 0 0 1px var(--cyan), 0 0 14px rgba(34, 229, 255, 0.25);
}

/* ---------- Buttons ---------- */
.stButton > button, div[data-testid="stButton"] button {
    background: rgba(155, 107, 255, 0.16);
    color: #f1eaff;
    border: 1px solid var(--violet);
    border-radius: 10px;
    font-weight: 600;
    transition: all 0.2s;
}
.stButton > button:hover, div[data-testid="stButton"] button:hover {
    background: rgba(34, 229, 255, 0.2);
    border-color: var(--cyan);
    color: #ffffff;
    box-shadow: 0 0 16px rgba(34, 229, 255, 0.3);
}
.stButton > button:disabled, div[data-testid="stButton"] button:disabled {
    background: rgba(255, 255, 255, 0.04);
    color: #8da0cc;
    border-color: var(--border);
    opacity: 0.75;
}

/* ---------- Streamlit alerts (e.g. success messages) ---------- */
div[data-testid="stAlert"],
div[data-testid="stAlertContainer"] {
    background: #0b1634 !important;
    border: 1px solid rgba(155, 107, 255, 0.5);
    border-radius: 12px;
}
div[data-testid="stAlert"] *, div[data-testid="stAlertContainer"] * { color: #ece4ff !important; }

/* ---------- Custom dark messages ---------- */
.so-banner, .so-msg {
    display: flex; align-items: flex-start; gap: 10px;
    padding: 12px 16px; margin: 8px 0 14px 0;
    border-radius: 12px; line-height: 1.45; font-size: 0.92rem;
}
.so-banner {
    background: #2b1d05; border: 1px solid #f5a524;
    box-shadow: 0 0 18px rgba(245, 165, 36, 0.18);
    color: #ffe9b8; font-weight: 600;
}
.so-msg {
    background: #0b1634; border: 1px solid rgba(34, 229, 255, 0.4);
    border-left: 4px solid var(--cyan); color: #e8f0ff;
}
.so-banner b, .so-msg b { color: #ffffff; }

/* ---------- Tables ---------- */
div[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
    --gdg-bg-cell: #0b1634;
    --gdg-bg-cell-medium: #0e1a3c;
    --gdg-bg-header: #10182b;
    --gdg-bg-header-has-focus: #16224a;
    --gdg-bg-header-hovered: #16224a;
    --gdg-text-dark: #e8f0ff;
    --gdg-text-medium: #a9bbe6;
    --gdg-text-header: #dbe6ff;
    --gdg-border-color: #263653;
    --gdg-accent-color: #22e5ff;
}

/* ---------- Status pills ---------- */
.so-pills { display: flex; flex-wrap: wrap; gap: 10px; margin: 6px 0 14px 0; }
.so-pill {
    display: inline-flex; align-items: center; gap: 8px;
    padding: 6px 14px; border-radius: 999px;
    border: 1px solid rgba(34, 229, 255, 0.4);
    background: rgba(34, 229, 255, 0.08);
    color: #e8f0ff; font-size: 0.82rem; font-weight: 600;
}
.so-pill.violet { border-color: rgba(155, 107, 255, 0.6); background: rgba(155, 107, 255, 0.12); }
.so-dot {
    width: 8px; height: 8px; border-radius: 50%;
    background: #4ade80; box-shadow: 0 0 8px #4ade80;
    animation: so-pulse 2s ease-in-out infinite;
}
.so-pill.violet .so-dot { background: #9b6bff; box-shadow: 0 0 8px #9b6bff; }
@keyframes so-pulse { 50% { opacity: 0.35; } }
@media (prefers-reduced-motion: reduce) { .so-dot { animation: none; } }

/* ---------- Responsive ---------- */
@media (max-width: 900px) {
    .block-container { padding: 1rem 0.8rem 2rem 0.8rem; }
    div[data-testid="stMetric"] { padding: 12px; }
}
"""

EXTRA_CSS = """
/* ---------- Animated grid background (slow, subtle) ---------- */
.stApp { animation: so-grid 30s linear infinite; }
@keyframes so-grid {
    from { background-position: 0 0, 0 0, 0 0, 0 0, 0 0; }
    to   { background-position: 0 0, 0 0, 0 44px, 44px 0, 0 0; }
}
@keyframes so-fade { from { opacity: 0; } to { opacity: 1; } }
@keyframes so-rise { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }
div[data-testid="stMetric"] { animation: so-rise 0.6s ease both; }
div[data-testid="stVerticalBlockBorderWrapper"] { animation: so-fade 0.5s ease both; }

/* ---------- Sidebar navigation ---------- */
section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] { gap: 8px; }
section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label {
    width: 100%;
    background: rgba(11, 22, 52, 0.7);
    border: 1px solid #263653;
    border-radius: 10px;
    padding: 10px 12px;
    transition: border-color 0.2s, background 0.2s, box-shadow 0.2s;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:hover {
    border-color: var(--cyan);
    background: rgba(34, 229, 255, 0.1);
}
section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) {
    border-color: var(--cyan);
    background: linear-gradient(90deg, rgba(34, 229, 255, 0.22), rgba(155, 107, 255, 0.22));
    box-shadow: 0 0 16px rgba(34, 229, 255, 0.22);
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label p { color: #ffffff !important; font-weight: 600; }

/* ---------- Number input ---------- */
[data-testid="stNumberInput"] div[data-baseweb="input"],
[data-testid="stNumberInput"] div[data-baseweb="base-input"] {
    background-color: #0b1634 !important;
    border: 1px solid #2f4a7d !important;
    border-radius: 10px;
}
[data-testid="stNumberInput"] input {
    background-color: #0b1634 !important;
    color: #e8f0ff !important;
    -webkit-text-fill-color: #e8f0ff !important;
}
[data-testid="stNumberInput"] button {
    background: #10182b !important;
    color: #e8f0ff !important;
    border-color: #2f4a7d !important;
}

/* ---------- Workflow cards ---------- */
.so-flow { display: flex; flex-wrap: wrap; gap: 10px; align-items: stretch; margin: 10px 0 18px 0; }
.so-step {
    flex: 1 1 150px; min-width: 150px; position: relative;
    background: rgba(11, 22, 52, 0.78);
    border: 1px solid rgba(34, 229, 255, 0.3);
    border-radius: 14px; padding: 14px;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05), 0 8px 24px rgba(0, 0, 0, 0.4);
}
.so-step .n { color: #22e5ff; font-weight: 700; font-size: 0.72rem; letter-spacing: 0.1em; }
.so-step .t { color: #ffffff; font-weight: 700; margin: 4px 0; }
.so-step .c { font-size: 1.5rem; font-weight: 700; color: #22e5ff; text-shadow: 0 0 14px rgba(34, 229, 255, 0.4); }
.so-step .d { color: #a9bbe6; font-size: 0.8rem; margin: 4px 0 10px 0; }
.so-arrow { align-self: center; color: #9b6bff; font-size: 1.3rem; }
.so-tag { display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 0.7rem; font-weight: 600; border: 1px solid; }
.so-tag.ok { color: #4ade80; border-color: #4ade80; background: rgba(74, 222, 128, 0.1); }
.so-tag.no { color: #ffb347; border-color: #ffb347; background: rgba(255, 179, 71, 0.1); }

/* ---------- Key-value rows and lists ---------- */
.so-row { display: flex; justify-content: space-between; gap: 12px; padding: 9px 0; border-bottom: 1px solid rgba(38, 54, 83, 0.8); font-size: 0.88rem; }
.so-row:last-child { border-bottom: 0; }
.so-row span:first-child { color: #a9bbe6; }
.so-row span:last-child { color: #ffffff; font-weight: 600; text-align: right; word-break: break-word; }
.so-list { margin: 0; padding-left: 1.1rem; }
.so-list li { margin: 5px 0; color: #e8f0ff; font-size: 0.9rem; }
.so-sev { display: inline-block; padding: 3px 12px; border-radius: 999px; font-weight: 700; font-size: 0.8rem; border: 1px solid; }

@media (prefers-reduced-motion: reduce) {
    .stApp, div[data-testid="stMetric"], div[data-testid="stVerticalBlockBorderWrapper"] { animation: none !important; }
}
@media (max-width: 900px) { .so-arrow { display: none; } }

"""


COMMAND_CSS = """
/* ======== Command-center look: deep navy, electric blue glow, violet accent ======== */
.stApp {
    background:
        radial-gradient(900px 520px at 50% 38%, rgba(24, 92, 255, 0.20), transparent),
        radial-gradient(700px 420px at 100% 0, rgba(139, 92, 246, 0.16), transparent),
        linear-gradient(rgba(47, 139, 255, 0.06) 1px, transparent 1px),
        linear-gradient(90deg, rgba(47, 139, 255, 0.06) 1px, transparent 1px),
        #030817;
    background-size: auto, auto, 44px 44px, 44px 44px, auto;
}
.block-container { padding: 1rem 1.4rem 2rem 1.4rem; max-width: 1760px; }
footer { visibility: hidden; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {
    font-family: 'Rajdhani', 'Sora', system-ui, sans-serif;
    text-transform: uppercase; letter-spacing: 0.07em;
}

/* Glass panels */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(180deg, rgba(9, 22, 56, 0.88), rgba(4, 11, 30, 0.92)) !important;
    border: 1px solid rgba(47, 139, 255, 0.38) !important;
    border-radius: 14px;
    box-shadow: inset 0 0 28px rgba(30, 100, 255, 0.10), 0 0 22px rgba(30, 100, 255, 0.16), 0 12px 36px rgba(0, 0, 0, 0.5);
}
.so-ph { border-bottom: 1px solid rgba(47, 139, 255, 0.22); padding-bottom: 8px; margin-bottom: 10px; }
.so-pt { font-family: 'Rajdhani', sans-serif; font-weight: 700; font-size: 1.1rem; letter-spacing: 0.08em; color: #ffffff; text-transform: uppercase; }
.so-ps { color: #8fb0e8; font-size: 0.78rem; }

/* Top bar: brand, tabs, synthetic window */
.so-brand { display: flex; align-items: center; gap: 12px; }
.so-brand .nm { font-family: 'Rajdhani', sans-serif; font-weight: 700; font-size: 1.7rem; color: #ffffff; line-height: 1; letter-spacing: 0.03em; text-shadow: 0 0 16px rgba(47, 139, 255, 0.6); }
.so-brand .tg { color: #6fb3ff; font-size: 0.74rem; }
.so-clock { text-align: right; font-family: 'Rajdhani', sans-serif; }
.so-clock .a { font-size: 1.15rem; font-weight: 700; color: #ffffff; }
.so-clock .b { color: #a9bbe6; font-size: 0.82rem; }

[data-testid="stRadio"] div[role="radiogroup"] {
    display: flex; flex-wrap: wrap; gap: 4px; justify-content: center;
    background: rgba(8, 20, 52, 0.8); border: 1px solid rgba(47, 139, 255, 0.3);
    border-radius: 12px; padding: 5px;
}
[data-testid="stRadio"] div[role="radiogroup"] > label {
    margin: 0; padding: 9px 18px; border-radius: 9px; border: 1px solid transparent;
    cursor: pointer; transition: background 0.2s, box-shadow 0.2s, border-color 0.2s;
}
[data-testid="stRadio"] div[role="radiogroup"] > label > div:first-child:not(:has(p)) { display: none; }
[data-testid="stRadio"] div[role="radiogroup"] > label p {
    font-family: 'Rajdhani', sans-serif; font-weight: 600; letter-spacing: 0.08em;
    text-transform: uppercase; color: #cfe0ff !important; margin: 0;
}
[data-testid="stRadio"] div[role="radiogroup"] > label:hover { background: rgba(47, 139, 255, 0.14); }
[data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) {
    background: linear-gradient(180deg, rgba(47, 139, 255, 0.38), rgba(20, 70, 170, 0.45));
    border-color: rgba(80, 160, 255, 0.8); box-shadow: 0 0 18px rgba(47, 139, 255, 0.45);
}
[data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) p { color: #ffffff !important; }

/* Threat overview stats */
.so-stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; text-align: center; margin-top: 6px; }
.so-stat .l { color: #8fb0e8; font-size: 0.68rem; letter-spacing: 0.08em; text-transform: uppercase; }
.so-stat .v { font-family: 'Rajdhani', sans-serif; font-weight: 700; font-size: 1.9rem; color: #ffffff; text-shadow: 0 0 14px rgba(47, 139, 255, 0.55); }
.so-stat .d { font-size: 0.72rem; font-weight: 600; }

/* Severity legend */
.so-leg { display: flex; flex-direction: column; gap: 14px; justify-content: center; padding-top: 18px; }
.so-leg div { display: flex; justify-content: space-between; align-items: center; gap: 10px; font-size: 0.92rem; }
.so-leg i { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 8px; }
.so-leg b { color: #ffffff; }

/* Activity feed */
.so-fi { display: grid; grid-template-columns: 74px 1fr auto; gap: 10px; align-items: center; padding: 9px 0; border-bottom: 1px solid rgba(47, 139, 255, 0.14); }
.so-fi:last-child { border-bottom: 0; }
.so-chip { padding: 4px 0; text-align: center; border-radius: 6px; font-size: 0.66rem; font-weight: 700; letter-spacing: 0.06em; }
.so-fi .t { color: #ffffff; font-weight: 600; font-size: 0.86rem; }
.so-fi .s { color: #8fb0e8; font-size: 0.74rem; }
.so-fi .tm { color: #8fb0e8; font-size: 0.74rem; white-space: nowrap; }

/* Radar hero */
.so-hero { width: 100%; height: auto; display: block; }
.so-sweep { transform-origin: 320px 250px; animation: so-spin 9s linear infinite; }
@keyframes so-spin { to { transform: rotate(360deg); } }
.so-glow { filter: drop-shadow(0 0 6px rgba(34, 229, 255, 0.85)); }
.so-mk { animation: so-pulse 2.6s ease-in-out infinite; }
.so-protect { margin: -4px auto 4px auto; max-width: 380px; text-align: center; padding: 10px 14px; border: 1px solid rgba(74, 222, 128, 0.55); border-radius: 12px; background: rgba(10, 40, 30, 0.55); box-shadow: 0 0 22px rgba(74, 222, 128, 0.2); }
.so-protect .a { font-family: 'Rajdhani', sans-serif; font-weight: 700; color: #4ade80; letter-spacing: 0.1em; font-size: 1.15rem; }
.so-protect .b { color: #9be8b8; font-size: 0.72rem; letter-spacing: 0.08em; }

/* Entity tiles */
.so-tile .big { font-family: 'Rajdhani', sans-serif; font-size: 1.9rem; font-weight: 700; color: #ffffff; text-shadow: 0 0 14px rgba(47, 139, 255, 0.5); }
.so-tile .lab { color: #6fb3ff; font-size: 0.8rem; font-weight: 600; }
.so-tile .risk { color: #ff4d6d; font-family: 'Rajdhani', sans-serif; font-weight: 700; font-size: 1.35rem; }
.so-tile .sub { color: #8fb0e8; font-size: 0.74rem; }

/* Attack vectors */
.so-vec { display: grid; grid-template-columns: 120px 1fr 54px; gap: 10px; align-items: center; padding: 7px 0; font-size: 0.86rem; }
.so-vec .bar { height: 8px; border-radius: 6px; background: rgba(255, 255, 255, 0.07); overflow: hidden; }
.so-vec .bar i { display: block; height: 100%; border-radius: 6px; }
.so-vec .p { text-align: right; color: #ffffff; font-weight: 600; }

/* Detection engine */
.so-eng { display: flex; gap: 12px; align-items: center; padding: 9px 0; border-bottom: 1px solid rgba(47, 139, 255, 0.14); }
.so-eng .ic { width: 34px; height: 34px; border-radius: 50%; border: 1px solid rgba(80, 160, 255, 0.7); display: flex; align-items: center; justify-content: center; color: #6fb3ff; box-shadow: 0 0 12px rgba(47, 139, 255, 0.35); flex-shrink: 0; }
.so-eng .t { color: #ffffff; font-weight: 600; font-size: 0.88rem; }
.so-eng .s { color: #8fb0e8; font-size: 0.74rem; }
.so-prog { margin-top: 12px; }
.so-prog .top { display: flex; justify-content: space-between; color: #cfe0ff; font-size: 0.82rem; }
.so-prog .bar { height: 8px; border-radius: 6px; background: rgba(255, 255, 255, 0.08); margin-top: 6px; overflow: hidden; }
.so-prog .bar i { display: block; height: 100%; background: linear-gradient(90deg, #1f6fd1, #22e5ff); box-shadow: 0 0 12px rgba(34, 229, 255, 0.6); }

/* Workflow rings */
.so-rings { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; text-align: center; margin-top: 4px; }
.so-ring { --p: 0; --c: #22e5ff; width: 64px; height: 64px; border-radius: 50%; margin: 0 auto; display: flex; align-items: center; justify-content: center; background: conic-gradient(var(--c) calc(var(--p) * 1%), rgba(255, 255, 255, 0.08) 0); position: relative; box-shadow: 0 0 14px rgba(47, 139, 255, 0.25); }
.so-ring::before { content: ""; position: absolute; inset: 6px; border-radius: 50%; background: #071230; }
.so-ring span { position: relative; color: #ffffff; font-weight: 700; font-size: 0.8rem; }
.so-rings .n { color: #ffffff; font-size: 0.74rem; margin-top: 6px; }
.so-rings .c { font-size: 0.72rem; color: #8fb0e8; }

@media (max-width: 900px) {
    .so-stats { grid-template-columns: repeat(2, 1fr); }
    .so-vec { grid-template-columns: 90px 1fr 48px; }
}
"""


INTERACT_CSS = """
/* ---------- Button navigation (scoped to the header row only) ---------- */
div[data-testid="stHorizontalBlock"]:has(.so-nav-marker) {
    align-items: center; gap: 0.5rem;
    background: rgba(8, 20, 52, 0.6); border: 1px solid rgba(47, 139, 255, 0.25);
    border-radius: 14px; padding: 6px 12px;
}
div[data-testid="stHorizontalBlock"]:has(.so-nav-marker) div[data-testid="stButton"] button {
    width: 100%; background: transparent; border: 1px solid transparent; box-shadow: none;
    border-radius: 10px; padding: 0.5rem 0.4rem; transition: all 0.2s ease;
}
div[data-testid="stHorizontalBlock"]:has(.so-nav-marker) div[data-testid="stButton"] button p {
    font-family: 'Rajdhani', sans-serif; font-weight: 700; letter-spacing: 0.08em;
    text-transform: uppercase; color: #cfe0ff !important; margin: 0; font-size: 0.95rem;
}
div[data-testid="stHorizontalBlock"]:has(.so-nav-marker) div[data-testid="stButton"] button:hover {
    background: rgba(47, 139, 255, 0.16); border-color: rgba(47, 139, 255, 0.55);
    transform: translateY(-1px);
}
div[data-testid="stHorizontalBlock"]:has(.so-nav-marker) div[data-testid="stButton"] button[kind="primary"],
div[data-testid="stHorizontalBlock"]:has(.so-nav-marker) div[data-testid="stButton"] button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(180deg, rgba(47, 139, 255, 0.42), rgba(20, 70, 170, 0.5));
    border-color: rgba(80, 160, 255, 0.9); box-shadow: 0 0 18px rgba(47, 139, 255, 0.5);
}
div[data-testid="stHorizontalBlock"]:has(.so-nav-marker) div[data-testid="stButton"] button[kind="primary"] p,
div[data-testid="stHorizontalBlock"]:has(.so-nav-marker) div[data-testid="stButton"] button[data-testid="stBaseButton-primary"] p {
    color: #ffffff !important;
}

/* ---------- Expander, checkbox and hover polish ---------- */
div[data-testid="stExpander"] {
    background: rgba(8, 20, 52, 0.6); border: 1px solid rgba(47, 139, 255, 0.3); border-radius: 12px;
}
div[data-testid="stExpander"] summary, div[data-testid="stExpander"] summary * { color: #e8f0ff !important; }
[data-testid="stCheckbox"] label p { color: #e8f0ff !important; font-weight: 500; }
div[data-testid="stVerticalBlockBorderWrapper"] { transition: border-color 0.25s ease, box-shadow 0.25s ease; }
div[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: rgba(80, 160, 255, 0.65) !important;
    box-shadow: inset 0 0 28px rgba(30, 100, 255, 0.12), 0 0 28px rgba(30, 100, 255, 0.25), 0 12px 36px rgba(0, 0, 0, 0.5);
}
.so-step { transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease; }
.so-step:hover { transform: translateY(-2px); border-color: rgba(34, 229, 255, 0.8); }
.so-step.sel { border-color: #22e5ff; box-shadow: 0 0 26px rgba(34, 229, 255, 0.45), inset 0 0 18px rgba(34, 229, 255, 0.12); }
@media (prefers-reduced-motion: reduce) { .so-step, div[data-testid="stVerticalBlockBorderWrapper"] { transition: none; } }
"""


def inject_css():
    fonts = "@import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@500;600;700&display=swap');"
    st.markdown(f"<style>{fonts}{BASE_CSS}{EXTRA_CSS}{COMMAND_CSS}{INTERACT_CSS}</style>", unsafe_allow_html=True)


STATUS_PILLS_HTML = (
    '<div class="so-pills">'
    '<span class="so-pill"><span class="so-dot"></span>Synthetic data only</span>'
    '<span class="so-pill violet"><span class="so-dot"></span>Simulated response actions</span>'
    "</div>"
)


# --------------------------------------------------------------------------- #
# Small UI helpers
# --------------------------------------------------------------------------- #

def banner(text):
    """Dark amber warning banner."""
    st.markdown(
        f'<div class="so-banner" role="alert">⚠️ <span>{html.escape(text)}</span></div>',
        unsafe_allow_html=True,
    )


def message(text):
    """Dark navy status message with a cyan accent."""
    st.markdown(
        f'<div class="so-msg" role="status">ℹ️ <span>{html.escape(text)}</span></div>',
        unsafe_allow_html=True,
    )


def kv_rows(pairs):
    """Render (label, value) pairs as aligned rows."""
    rows = "".join(
        f'<div class="so-row"><span>{html.escape(str(k))}</span><span>{html.escape(str(v))}</span></div>'
        for k, v in pairs
    )
    st.markdown(rows, unsafe_allow_html=True)


def severity_badge(severity):
    color = SEVERITY_COLORS.get(severity, CYAN)
    return (
        f'<span class="so-sev" style="color:{color};border-color:{color};'
        f'background:{color}22">{html.escape(str(severity))}</span>'
    )


def section_header(title, subtitle=None):
    st.subheader(title)
    if subtitle:
        st.caption(subtitle)


def style_figure(fig, height=None):
    """Apply a transparent dark theme to a Plotly figure (no white panels)."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Sora, system-ui, sans-serif", "color": TEXT, "size": 13},
        title={"font": {"color": "#ffffff", "size": 16}},
        legend={
            "bgcolor": "rgba(0,0,0,0)",
            "bordercolor": "rgba(0,0,0,0)",
            "font": {"color": TEXT},
            "title": {"font": {"color": MUTED}},
        },
        hoverlabel={"bgcolor": "#050b1f", "bordercolor": CYAN, "font": {"color": TEXT}},
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
    )
    axis_style = {
        "gridcolor": "rgba(120, 150, 220, 0.18)",
        "zerolinecolor": "rgba(120, 150, 220, 0.3)",
        "linecolor": BORDER,
        "tickfont": {"color": MUTED},
        "title": {"font": {"color": TEXT}},
    }
    fig.update_xaxes(**axis_style)
    fig.update_yaxes(**axis_style)
    if height:
        fig.update_layout(height=height)
    return fig


def show_chart(fig, key):
    st.plotly_chart(fig, width="stretch", theme=None, key=key)


def dark_table(df):
    """Return a dark-styled dataframe for st.dataframe (plain df on failure)."""
    try:
        return df.style.set_properties(
            **{"background-color": PANEL, "color": TEXT, "border-color": BORDER}
        )
    except Exception:
        return df


# --------------------------------------------------------------------------- #
# Data loading and response engine
# --------------------------------------------------------------------------- #

@st.cache_data
def load_data(seed):
    events = generate_events(n_events=1000, seed=seed)
    incidents = investigate_events(events)
    return events, incidents


@st.cache_data
def load_scored_events(seed):
    """Anomaly scores for every event (same deterministic detector as the incidents)."""
    events = generate_events(n_events=1000, seed=seed)
    scored = detect_anomalies(events)
    return scored[["event_type", "host", "username", "anomaly_score", "anomaly_prediction"]]


@st.cache_data(show_spinner="Running synthetic benchmark...")
def load_evaluation():
    """Run the existing evaluation module and keep only simple, cacheable values."""
    result = run_evaluation()
    return {
        "accuracy": float(result["accuracy"]),
        "precision": float(result["precision"]),
        "recall": float(result["recall"]),
        "f1": float(result["f1"]),
        "confusion_matrix": [[int(v) for v in row] for row in result["confusion_matrix"]],
        "n_train": int(result["n_train"]),
        "n_test": int(result["n_test"]),
    }


def get_engine(incidents, seed):
    """Keep one ResponseEngine (decisions + audit log) across Streamlit reruns."""
    needs_new = (
        "response_engine" not in st.session_state
        or st.session_state.get("engine_seed", DEFAULT_SEED) != seed
    )
    if needs_new:
        engine = ResponseEngine()
        for _, incident in incidents.iterrows():
            engine.register_incident(incident)
        st.session_state.response_engine = engine
        st.session_state.engine_seed = seed
    return st.session_state.response_engine


def with_status(incidents, engine):
    """Return the incident table with the live response status."""
    view = incidents.copy()
    view["response_status"] = view["incident_id"].apply(engine.get_status)
    return view


# --------------------------------------------------------------------------- #
# Chart builders
# --------------------------------------------------------------------------- #

def severity_figure(df, title="Risk Distribution"):
    counts = df["severity"].value_counts().reindex(SEVERITY_ORDER, fill_value=0)
    fig = px.bar(
        x=counts.index,
        y=counts.values,
        color=counts.index,
        color_discrete_map=SEVERITY_COLORS,
        labels={"x": "Severity", "y": "Incidents", "color": "Severity"},
        title=title,
    )
    fig.update_traces(marker_line_width=0)
    fig.update_layout(showlegend=False)
    return style_figure(fig, 330)


def status_figure(df):
    counts = df["response_status"].value_counts()
    fig = px.pie(
        names=counts.index,
        values=counts.values,
        title="Analyst Workflow",
        hole=0.45,
        color=counts.index,
        color_discrete_map=STATUS_COLORS,
    )
    fig.update_traces(
        marker={"line": {"color": "#050b1f", "width": 2}},
        textfont={"color": "#050b1f", "size": 13},
    )
    return style_figure(fig, 330)


def event_type_donut(df):
    counts = df["event_type"].value_counts()
    fig = px.pie(
        names=counts.index,
        values=counts.values,
        title="Incidents by Event Type",
        hole=0.45,
        color_discrete_sequence=PALETTE,
    )
    fig.update_traces(
        marker={"line": {"color": "#050b1f", "width": 2}},
        textfont={"color": "#050b1f", "size": 12},
    )
    return style_figure(fig, 330)


def activity_figure(df, hours, title="Incident Activity Over Time"):
    """Stacked bars of incidents per time bucket (hours wide), split by severity."""
    start = df["timestamp"].dt.normalize().min()
    elapsed_hours = (df["timestamp"] - start).dt.total_seconds() // 3600
    bucket = start + pd.to_timedelta((elapsed_hours // hours) * hours, unit="h")
    data = (
        df.assign(bucket=bucket)
        .groupby(["bucket", "severity"])
        .size()
        .rename("incidents")
        .reset_index()
    )
    fig = px.bar(
        data,
        x="bucket",
        y="incidents",
        color="severity",
        color_discrete_map=SEVERITY_COLORS,
        category_orders={"severity": SEVERITY_ORDER},
        labels={"bucket": "Time (synthetic)", "incidents": "Incidents", "severity": "Severity"},
        title=title,
    )
    fig.update_traces(marker_line_width=0)
    return style_figure(fig, 340)


def event_type_comparison_figure(events, incidents, event_types):
    all_counts = events["event_type"].value_counts().reindex(event_types, fill_value=0)
    flagged = incidents["event_type"].value_counts().reindex(event_types, fill_value=0)
    fig = go.Figure()
    fig.add_trace(go.Bar(name="All events", x=list(all_counts.index), y=list(all_counts.values), marker_color="#3b82f6"))
    fig.add_trace(go.Bar(name="Flagged incidents", x=list(flagged.index), y=list(flagged.values), marker_color=VIOLET))
    fig.update_layout(barmode="group", title="Event Type Distribution", yaxis_title="Events")
    return style_figure(fig, 330)


def anomaly_histogram(scored):
    data = scored.assign(Result=scored["anomaly_prediction"].map({1: "Flagged", 0: "Normal"}))
    fig = px.histogram(
        data,
        x="anomaly_score",
        color="Result",
        nbins=40,
        barmode="overlay",
        opacity=0.75,
        color_discrete_map={"Flagged": "#ff4d6d", "Normal": CYAN},
        labels={"anomaly_score": "Anomaly score (higher = more anomalous)"},
        title="Anomaly Score Distribution",
    )
    return style_figure(fig, 330)


def top_entities_figure(df, column, title, color):
    grouped = (
        df.groupby(column)
        .agg(incidents=("incident_id", "count"), avg_risk=("risk_score", "mean"))
        .reset_index()
    )
    grouped["avg_risk"] = grouped["avg_risk"].round(1)
    grouped = grouped.sort_values("incidents", ascending=False).head(8).sort_values("incidents")
    fig = px.bar(
        grouped,
        x="incidents",
        y=column,
        orientation="h",
        hover_data=["avg_risk"],
        color_discrete_sequence=[color],
        labels={"incidents": "Incidents", column: ""},
        title=title,
    )
    fig.update_traces(marker_line_width=0)
    return style_figure(fig, 340)


def risk_gauge(score, severity):
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=float(score),
            number={"font": {"color": "#ffffff", "size": 42}},
            title={"text": "Risk score", "font": {"color": MUTED, "size": 14}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": MUTED, "tickfont": {"color": MUTED}},
                "bar": {"color": SEVERITY_COLORS.get(severity, CYAN)},
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 1,
                "bordercolor": BORDER,
                "steps": [
                    {"range": [0, 35], "color": "rgba(74,222,128,0.12)"},
                    {"range": [35, 55], "color": "rgba(255,213,74,0.12)"},
                    {"range": [55, 75], "color": "rgba(255,159,67,0.12)"},
                    {"range": [75, 100], "color": "rgba(255,77,109,0.15)"},
                ],
            },
        )
    )
    style_figure(fig)
    fig.update_layout(height=270, margin={"l": 30, "r": 30, "t": 50, "b": 10})
    return fig


def confusion_figure(cm):
    fig = go.Figure(
        go.Heatmap(
            z=cm,
            x=[f"Predicted {name}" for name in CLASS_NAMES],
            y=[f"Actual {name}" for name in CLASS_NAMES],
            text=cm,
            texttemplate="%{text}",
            textfont={"size": 26, "color": "#ffffff"},
            colorscale=[[0, "#0b1634"], [1, "#1f6fd1"]],
            showscale=False,
            hovertemplate="%{y}<br>%{x}<br>Events: %{z}<extra></extra>",
        )
    )
    fig.update_layout(title="Confusion Matrix (Test Set)", yaxis={"autorange": "reversed"})
    return style_figure(fig, 380)


def metrics_figure(metrics):
    names = ["Accuracy", "Precision", "Recall", "F1-score"]
    values = [metrics["accuracy"], metrics["precision"], metrics["recall"], metrics["f1"]]
    fig = px.bar(
        x=names,
        y=values,
        color=names,
        color_discrete_sequence=PALETTE,
        labels={"x": "", "y": "Score"},
        title="Synthetic Benchmark Metrics",
    )
    fig.update_traces(marker_line_width=0)
    fig.update_layout(showlegend=False, yaxis={"range": [0, 1]})
    return style_figure(fig, 380)


# --------------------------------------------------------------------------- #
# Command-center building blocks
# --------------------------------------------------------------------------- #

def panel_header(title, subtitle=""):
    sub = f'<div class="so-ps">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f'<div class="so-ph"><div class="so-pt">{html.escape(title)}</div>{sub}</div>',
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
# Session state helpers: filters and selections survive page switches
# --------------------------------------------------------------------------- #
# Streamlit drops the value of a widget that is not drawn on a run. To keep
# filters and the selected incident when you switch pages, each control saves
# its value to a "pref_<name>" key (which is not a widget) and is rebuilt from
# that saved value the next time its page is shown.

def _pref(name, default):
    return st.session_state.setdefault(f"pref_{name}", default)


def _remember(widget_key, name):
    st.session_state[f"pref_{name}"] = st.session_state[widget_key]


def pref_multiselect(label, options, name):
    options = list(options)
    saved = [value for value in _pref(name, list(options)) if value in options]
    return st.multiselect(
        label, options, default=saved, key=f"w_{name}",
        on_change=_remember, args=(f"w_{name}", name),
    )


def pref_selectbox(label, options, name, default=None, **kwargs):
    options = list(options)
    saved = _pref(name, default if default is not None else options[0])
    index = options.index(saved) if saved in options else 0
    return st.selectbox(
        label, options, index=index, key=f"w_{name}",
        on_change=_remember, args=(f"w_{name}", name), **kwargs,
    )


def pref_text(label, name, default="", **kwargs):
    return st.text_input(
        label, value=str(_pref(name, default)), key=f"w_{name}",
        on_change=_remember, args=(f"w_{name}", name), **kwargs,
    )


def reset_prefs(names):
    """Button callback: forget saved filter values so they return to defaults."""
    for name in names:
        st.session_state.pop(f"pref_{name}", None)
        st.session_state.pop(f"w_{name}", None)


def go_to(page_name):
    """Button callback: switch page. Runs before the script reruns."""
    st.session_state.page = page_name


def set_filters_and_go(page_name, **prefs):
    """Button callback: preset saved filters, then switch page."""
    for name, value in prefs.items():
        st.session_state[f"pref_{name}"] = value
        st.session_state.pop(f"w_{name}", None)
    st.session_state.page = page_name


def decide(incident_id, decision):
    """Button callback for approve / reject / resolve.

    Callbacks run exactly once per click, and the response engine refuses a
    decision that is not valid for the incident's current status, so a rerun
    or a double click can never record the same action twice.
    """
    engine = st.session_state.get("response_engine")
    if engine is None:
        return
    analyst = st.session_state.get("w_analyst") or st.session_state.get("pref_analyst") or "analyst.demo"
    note = st.session_state.get("w_note", st.session_state.get("pref_note", ""))
    try:
        engine.apply_decision(incident_id, decision, analyst=analyst, note=note)
    except ResponseEngineError as error:
        st.session_state.flash = ("error", f"Decision not applied: {error}")
        return
    texts = {
        "approve": "Simulated response approved. No real action was taken.",
        "reject": "Incident rejected and recorded.",
        "resolve": "Incident resolved in simulation.",
    }
    st.session_state.flash = ("success", f"{incident_id}: {texts[decision]}")
    st.session_state.pref_note = ""
    st.session_state.pop("w_note", None)


def regenerate(seed_key, confirm_key):
    """Button callback: new synthetic data. Resets decisions and the audit log."""
    if not st.session_state.get(confirm_key):
        st.session_state.flash = ("error", "Tick the confirmation box before regenerating.")
        return
    st.session_state.seed = int(st.session_state[seed_key])
    st.session_state.pop("response_engine", None)
    for key in [k for k in st.session_state.keys() if k.startswith(("pref_", "w_"))]:
        del st.session_state[key]
    st.session_state[confirm_key] = False
    st.session_state.flash = (
        "success",
        f"Synthetic data regenerated with seed {st.session_state.seed}. "
        "Analyst decisions, the audit log and saved filters were reset.",
    )


def regenerate_controls(prefix, seed, ui=st):
    """Seed input plus a confirmed, clearly warned regenerate button."""
    ui.markdown("**Synthetic data**")
    ui.number_input("Random seed", min_value=0, max_value=99999, value=int(seed), step=1, key=f"{prefix}_seed")
    ui.caption(
        "Warning: regenerating creates new incidents and permanently clears "
        "all analyst decisions and the audit log."
    )
    confirmed = ui.checkbox("I understand this resets decisions and the audit log", key=f"{prefix}_confirm")
    ui.button(
        "Regenerate synthetic data",
        key=f"{prefix}_regen",
        disabled=not confirmed,
        on_click=regenerate,
        args=(f"{prefix}_seed", f"{prefix}_confirm"),
    )


def time_buckets(df, hours, weight=None):
    """Incident counts (or the sum of a column) per time bucket, with empty buckets as 0."""
    if df.empty:
        return pd.Series(dtype=float)
    start = df["timestamp"].dt.normalize().min()
    elapsed = (df["timestamp"] - start).dt.total_seconds() // 3600
    bucket = start + pd.to_timedelta((elapsed // hours) * hours, unit="h")
    grouped = df[weight].groupby(bucket).sum() if weight else df.groupby(bucket).size()
    first = grouped.index.min()
    steps = int((grouped.index.max() - first) / pd.Timedelta(hours=hours)) + 1
    index = [first + pd.Timedelta(hours=hours * i) for i in range(steps)]
    return grouped.reindex(index, fill_value=0)


def spark_figure(series, color, fill, height=130):
    """Small axis-free area chart."""
    fig = go.Figure(
        go.Scatter(
            x=list(series.index),
            y=list(series.values),
            mode="lines",
            line={"color": color, "width": 2},
            fill="tozeroy",
            fillcolor=fill,
            hovertemplate="%{x|%b %d %H:%M}<br>%{y}<extra></extra>",
        )
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 0, "r": 0, "t": 4, "b": 0},
        height=height,
        showlegend=False,
        xaxis={"visible": False},
        yaxis={"visible": False},
        hoverlabel={"bgcolor": "#050b1f", "bordercolor": CYAN, "font": {"color": TEXT}},
    )
    return fig


def severity_donut(view):
    counts = view["severity"].value_counts().reindex(SEVERITY_ORDER, fill_value=0)
    fig = go.Figure(
        go.Pie(
            labels=list(counts.index),
            values=[int(v) for v in counts.values],
            hole=0.72,
            sort=False,
            textinfo="none",
            hoverinfo="label+percent",
            pull=0,
            marker={
                "colors": [SEVERITY_COLORS[name] for name in counts.index],
                "line": {"color": "#030817", "width": 3},
            },
        )
    )
    style_figure(fig)
    fig.update_layout(
        showlegend=False,
        height=145,
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        annotations=[
            {
                "text": f"<b>{len(view):,}</b><br><span style='font-size:11px'>TOTAL</span>",
                "showarrow": False,
                "font": {"size": 26, "color": "#ffffff"},
            }
        ],
    )
    return fig


def radar_svg(df):
    """Radar of real incidents: angle = hour of day, distance from core = lower risk."""
    cx, cy = 320, 250
    out = [
        '<svg class="so-hero" viewBox="0 0 640 500" xmlns="http://www.w3.org/2000/svg" '
        'role="img" aria-label="Incident radar by hour of day and risk score">',
        '<defs><radialGradient id="soCore" cx="50%" cy="50%" r="50%">'
        '<stop offset="0%" stop-color="#1f6fd1" stop-opacity="0.55"/>'
        '<stop offset="100%" stop-color="#1f6fd1" stop-opacity="0"/></radialGradient></defs>',
        f'<circle cx="{cx}" cy="{cy}" r="235" fill="url(#soCore)"/>',
    ]
    # Decorative circuit lines (no data meaning).
    for sign in (-1, 1):
        for dy, step in ((0, 0), (-34, 1), (34, 1), (-68, 2), (68, 2)):
            x0 = cx + sign * 250
            pts = [(x0, cy + dy), (cx + sign * (190 - step * 30), cy + dy)]
            if dy:
                pts.append((cx + sign * (150 - step * 20), cy + dy * 0.45))
            out.append(
                '<polyline class="so-glow" fill="none" stroke="rgba(47,139,255,0.7)" stroke-width="1.5" points="'
                + " ".join(f"{x:.0f},{y:.0f}" for x, y in pts) + '"/>'
            )
    for radius in (110, 150, 190, 230):
        out.append(
            f'<circle cx="{cx}" cy="{cy}" r="{radius}" fill="none" stroke="rgba(47,139,255,0.35)" stroke-width="1"/>'
        )
    out.append(f'<line x1="{cx}" y1="{cy - 235}" x2="{cx}" y2="{cy + 235}" stroke="rgba(47,139,255,0.2)"/>')
    out.append(f'<line x1="{cx - 235}" y1="{cy}" x2="{cx + 235}" y2="{cy}" stroke="rgba(47,139,255,0.2)"/>')
    for label, (lx, ly) in {"00:00": (cx, 14), "06:00": (cx + 247, cy + 4), "12:00": (cx, 494), "18:00": (cx - 247, cy + 4)}.items():
        out.append(f'<text x="{lx}" y="{ly}" text-anchor="middle" font-size="11" fill="#8fb0e8">{label}</text>')
    out.append(
        f'<g class="so-sweep"><path d="M{cx} {cy} L{cx} {cy - 230} A230 230 0 0 1 {cx + 150} {cy - 175} Z" '
        'fill="rgba(34,229,255,0.13)"/><line x1="320" y1="250" x2="320" y2="20" stroke="#22e5ff" stroke-width="1.5"/></g>'
    )
    # Incident markers from real data.
    for _, row in df.iterrows():
        stamp = pd.Timestamp(row["timestamp"])
        angle = (stamp.hour + stamp.minute / 60) / 24 * 2 * math.pi - math.pi / 2
        risk = min(max(float(row["risk_score"]), 0.0), 100.0)
        radius = 100 + (100 - risk) * 1.2
        x, y = cx + radius * math.cos(angle), cy + radius * math.sin(angle)
        color = SEVERITY_COLORS.get(row["severity"], CYAN)
        size = 6 if row["severity"] == "Critical" else 4
        tip = html.escape(
            f"{row['incident_id']} | {row['severity']} | risk {risk:.1f} | {row['host']} | {row['event_type']}"
        )
        out.append(
            f'<circle class="so-mk" cx="{x:.1f}" cy="{y:.1f}" r="{size}" fill="{color}" '
            f'style="filter:drop-shadow(0 0 5px {color})"><title>{tip}</title></circle>'
        )
    # Core shield emblem.
    out.append(
        f'<circle class="so-glow" cx="{cx}" cy="{cy}" r="82" fill="rgba(8,24,70,0.85)" stroke="#2f8bff" stroke-width="3"/>'
        f'<circle cx="{cx}" cy="{cy}" r="70" fill="none" stroke="rgba(120,200,255,0.5)" stroke-width="1"/>'
        '<path class="so-glow" d="M320 195 L368 212 V256 C368 284 347 303 320 314 C293 303 272 284 272 256 V212 Z" '
        'fill="rgba(31,111,209,0.35)" stroke="#7cc4ff" stroke-width="3"/>'
        '<rect x="304" y="246" width="32" height="28" rx="4" fill="#d6ecff"/>'
        '<path d="M310 246 V237 A10 10 0 0 1 330 237 V246" fill="none" stroke="#d6ecff" stroke-width="5"/>'
        '</svg>'
    )
    return "".join(out)


def render_header(events, seed):
    """Top bar: brand, button navigation and the synthetic data window. Returns the page."""
    brand, *nav_columns, clock = st.columns(
        [2.2, 1.0, 1.25, 1.1, 1.85, 1.25, 1.7], vertical_alignment="center"
    )
    with brand:
        st.markdown(
            '<div class="so-brand"><span class="so-nav-marker"></span>'
            '<svg width="46" height="46" viewBox="0 0 46 46" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
            '<path d="M23 3 L40 9 V23 C40 33 33 40 23 43 C13 40 6 33 6 23 V9 Z" fill="rgba(20,60,150,0.5)" '
            'stroke="#4db8ff" stroke-width="2.5" style="filter:drop-shadow(0 0 6px #2f8bff)"/>'
            '<text x="23" y="29" text-anchor="middle" font-size="15" font-weight="700" fill="#ffffff">AI</text></svg>'
            '<div><div class="nm">SentinelOps AI</div><div class="tg">Synthetic Incident Investigation</div></div></div>',
            unsafe_allow_html=True,
        )
    # The callbacks in go_to run before this point, so page is already up to date.
    current = st.session_state.page
    for column, name in zip(nav_columns, PAGES):
        with column:
            st.button(
                name,
                key=f"nav_{name}",
                type="primary" if name == current else "secondary",
                on_click=go_to,
                args=(name,),
            )
    with clock:
        first, last = events["timestamp"].min(), events["timestamp"].max()
        st.markdown(
            '<div class="so-clock">'
            f'<div class="a">{first:%b %d} - {last:%b %d, %Y}</div>'
            f'<div class="b">Synthetic window · seed {seed}</div></div>',
            unsafe_allow_html=True,
        )
    return current


# --------------------------------------------------------------------------- #
# Sidebar (synthetic data controls; page navigation lives in the top bar)
# --------------------------------------------------------------------------- #

def render_sidebar(engine, view, seed):
    """Draw the sidebar controls for synthetic data."""
    st.sidebar.title("🛡️ SentinelOps")
    st.sidebar.caption("SOC Control Center")
    st.sidebar.markdown(STATUS_PILLS_HTML, unsafe_allow_html=True)
    st.sidebar.divider()
    regenerate_controls("sb", seed, ui=st.sidebar)
    st.sidebar.caption("All events, hosts, users and IP addresses are synthetic.")


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #

def share(count, total):
    return f"{count / total:.1%}" if total else "0.0%"


def page_overview(events, view, engine, seed):
    """Three-column command-center overview built only from real app data."""
    total = len(view)
    counts = view["severity"].value_counts()
    crit_high = int(counts.get("Critical", 0) + counts.get("High", 0))
    medium = int(counts.get("Medium", 0))
    low = int(counts.get("Low", 0))
    status_counts = view["response_status"].value_counts()
    decided = int(total - status_counts.get("Pending Approval", 0))

    # Interactive KPI cards: original design preserved
    all_sev, all_status = list(SEVERITY_ORDER), list(STATUS_ORDER)
    kpis = [
        ("Events Analyzed", f"{len(events):,}", "Analyze", "Threat Analytics", {}),
        ("Incidents Detected", f"{total:,}", "Open all", "Incident Center",
         {"ic_sev": all_sev, "ic_status": all_status, "ic_search": ""}),
        ("Critical Incidents", int(counts.get("Critical", 0)), "Review critical", "Incident Center",
         {"ic_sev": ["Critical"], "ic_status": all_status, "ic_search": ""}),
        ("Pending Approval", int(status_counts.get("Pending Approval", 0)), "Review pending", "Incident Center",
         {"ic_sev": all_sev, "ic_status": ["Pending Approval"], "ic_search": ""}),
    ]

    for column, (label, value, link, target, prefs) in zip(st.columns(4), kpis):
        with column:
            card_key = label.lower().replace(" ", "_")

            with st.container(key=f"kpi_card_{card_key}"):
                st.metric(label, value)

                st.button(
                    f"Open {label}",
                    key=f"kpi_click_{card_key}",
                    help=f"Open {link}",
                    on_click=set_filters_and_go,
                    args=(target,),
                    kwargs=prefs,
                    use_container_width=True,
                )

    left, center, right = st.columns([1, 1.9, 1.05])
    timeline_col = st.container()

    # ------------------------------ left column ------------------------------ #
    with left:
        with st.container(border=True):
            panel_header("Threat Overview", "Incident summary (synthetic)")
            show_chart(
                spark_figure(time_buckets(view, 6), "#ff4d6d", "rgba(255,77,109,0.22)", 140),
                "ov_spark",
            )
            stats = [
                ("Total incidents", total, f"{share(total, len(events))} of events", "#ff6b6b"),
                ("Critical + High", crit_high, f"{share(crit_high, total)} of incidents", "#ff9f43"),
                ("Medium", medium, f"{share(medium, total)} of incidents", "#ffd54a"),
                ("Low", low, f"{share(low, total)} of incidents", "#4ade80"),
            ]
            st.markdown(
                '<div class="so-stats">'
                + "".join(
                    f'<div class="so-stat"><div class="l">{label}</div><div class="v">{value:,}</div>'
                    f'<div class="d" style="color:{color}">{note}</div></div>'
                    for label, value, note, color in stats
                )
                + "</div>",
                unsafe_allow_html=True,
            )

                # Threat Activity Feed directly below Active Threats
        with st.container(border=True):
            panel_header("Threat Activity Feed", "Latest synthetic incidents")

            latest = view.sort_values("timestamp", ascending=False).head(5)
            rows = []

            for _, row in latest.iterrows():
                color = SEVERITY_COLORS.get(row["severity"], CYAN)
                text_color = "#1a1200" if row["severity"] == "Medium" else "#ffffff"

                title = html.escape(
                    str(row["event_type"]).replace("_", " ").title() + " flagged"
                )
                sub = html.escape(
                    f"Host: {row['host']} · User: {row['username']}"
                )
                stamp = pd.Timestamp(row["timestamp"]).strftime("%b %d %H:%M")

                rows.append(
                    f'<div class="so-fi"><div class="so-chip" '
                    f'style="background:{color};color:{text_color}">'
                    f'{html.escape(str(row["severity"]).upper())}</div>'
                    f'<div><div class="t">{title}</div>'
                    f'<div class="s">{sub}</div></div>'
                    f'<div class="tm">{stamp}</div></div>'
                )

            if rows:
                st.markdown(
                    '<div style="max-height:180px;overflow-y:auto;padding-right:6px">'
                    + "".join(rows)
                    + "</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.info("No incidents match the current filters.")

        
        with st.container(border=True):
            panel_header("Active Threats", "Incident distribution by severity")

            counts = view["severity"].value_counts().reindex(
                SEVERITY_ORDER, fill_value=0
            )

            donut_version = st.session_state.get("ov_donut_version", 0)

            donut_event = st.plotly_chart(
                severity_donut(view),
                width="stretch",
                theme=None,
                key=f"ov_donut_{donut_version}",
                on_select="rerun",
                selection_mode="points",
            )

            if donut_event and donut_event.selection.points:
                point_index = donut_event.selection.points[0]["point_index"]
                selected_severity = SEVERITY_ORDER[point_index]

                st.session_state["pref_ic_sev"] = [selected_severity]
                st.session_state["pref_ic_status"] = list(STATUS_ORDER)
                st.session_state.pop("w_ic_sev", None)
                st.session_state.pop("w_ic_status", None)

                st.session_state["page"] = "Incident Center"
                st.session_state["ov_donut_version"] = donut_version + 1
                st.rerun()

            legend_items = "".join(
                f'<div style="display:flex;align-items:center;'
                f'justify-content:space-between;padding:7px 5px;'
                f'border-top:1px solid rgba(120,160,220,0.12);">'
                f'<span style="display:flex;align-items:center;gap:8px;'
                f'color:#cbd5e1;font-size:13px;">'
                f'<i style="display:inline-block;width:9px;height:9px;'
                f'border-radius:50%;background:{SEVERITY_COLORS[name]};"></i>'
                f'{name}</span>'
                f'<b style="color:#ffffff;font-size:13px;">'
                f'{int(counts.get(name, 0)):,}</b></div>'
                for name in SEVERITY_ORDER
            )

            st.markdown(
                '<div style="display:grid;grid-template-columns:1fr 1fr;'
                'column-gap:14px;margin-top:-4px;">'
                + legend_items +
                '</div>',
                unsafe_allow_html=True,
            )

    # ------------------------------ center column ---------------------------- #
    with center:
        with st.container(border=True):
            head, pick = st.columns([3, 1.3])
            with head:
                panel_header("Threat Radar", "Angle = hour of day · closer to the core = higher risk")
            with pick:
                choice = pref_selectbox(
                    "Severity filter",
                    ["All severities", *SEVERITY_ORDER],
                    "radar_sev",
                    label_visibility="collapsed",
                )
            shown = view if choice == "All severities" else view[view["severity"] == choice]
            st.markdown("<div>" + radar_svg(shown) + "</div>", unsafe_allow_html=True)
            st.markdown(
                '<div class="so-protect"><div class="a">SYNTHETIC MONITORING ACTIVE</div>'
                '<div class="b">SIMULATION ONLY · NO REAL ACTIONS</div></div>',
                unsafe_allow_html=True,
            )
            st.caption(f"{len(shown):,} incidents plotted. Hover a marker for details.")

        severe = view[view["severity"].isin(["Critical", "High"])]
        tiles = [
            ("Hosts", events["host"].nunique(), severe["host"].nunique(),
             time_buckets(view, 6), CYAN, "rgba(34,229,255,0.18)", "Incidents over time", "ov_tile_hosts"),
            ("Accounts", events["username"].nunique(), severe["username"].nunique(),
             time_buckets(view, 6, weight="failed_login_count"), VIOLET, "rgba(155,107,255,0.18)",
             "Failed logins in incidents", "ov_tile_users"),
            ("Sources", events["source_ip"].nunique(),
             severe[severe["is_external_ip"] == 1]["source_ip"].nunique(),
             time_buckets(view[view["is_external_ip"] == 1], 6), "#3b82f6", "rgba(59,130,246,0.2)",
             "External-IP incidents", "ov_tile_sources"),
        ]
        for column, (name, monitored, at_risk, series, color, fill, caption, key) in zip(st.columns(3), tiles):
            with column:
                with st.container(border=True):
                    panel_header(name, "Synthetic inventory")
                    st.markdown(
                        f'<div class="so-tile"><div class="lab">Monitored</div><div class="big">{monitored:,}</div>'
                        f'<div class="sub">At risk (Critical/High)</div><div class="risk">{at_risk:,}</div></div>',
                        unsafe_allow_html=True,
                    )
                    show_chart(spark_figure(series, color, fill, 90), key)
                    st.caption(caption)

    # ------------------------------ right column ----------------------------- #
    with right:
        with st.container(border=True):
            panel_header("Detection Engine", "Implemented pipeline stages")
            stages = [
                ("◉", "Isolation Forest", f"{total:,} of {len(events):,} events flagged"),
                ("⚙", "Risk Scoring", "Deterministic 0-100 score"),
                ("✎", "Investigation", "Template-based summaries"),
                ("✔", "Analyst Review", f"{decided:,} of {total:,} decided"),
            ]
            st.markdown(
                "".join(
                    f'<div class="so-eng"><div class="ic">{icon}</div>'
                    f'<div><div class="t">{name}</div><div class="s">{detail}</div></div></div>'
                    for icon, name, detail in stages
                ),
                unsafe_allow_html=True,
            )
            percent = (decided / total * 100) if total else 0.0
            st.markdown(
                f'<div class="so-prog"><div class="top"><span>Analyst review progress</span>'
                f'<span>{percent:.0f}%</span></div><div class="bar"><i style="width:{percent:.1f}%"></i></div></div>',
                unsafe_allow_html=True,
            )

        with st.container(border=True):
            panel_header("Top Attack Vectors", "Share of incidents by event type")
            type_counts = view["event_type"].value_counts()
            bar_colors = [
                "linear-gradient(90deg,#b91c1c,#ff4d4d)",
                "linear-gradient(90deg,#c2410c,#ff7a45)",
                "linear-gradient(90deg,#d97706,#ffb347)",
                "linear-gradient(90deg,#ca8a04,#ffd54a)",
                "linear-gradient(90deg,#15803d,#4ade80)",
                "linear-gradient(90deg,#1d4ed8,#60a5fa)",
            ]
            st.markdown(
                "".join(
                    f'<div class="so-vec"><span>{html.escape(str(name).replace("_", " ").title())}</span>'
                    f'<div class="bar"><i style="width:{count / total * 100:.1f}%;background:{bar_colors[i % len(bar_colors)]}"></i></div>'
                    f'<span class="p">{count / total:.1%}</span></div>'
                    for i, (name, count) in enumerate(type_counts.items())
                ),
                unsafe_allow_html=True,
            )

        with st.container(border=True):
            panel_header("Response Workflow", "Analyst decisions (simulation only)")
            ring_colors = {
                "Pending Approval": "#22e5ff",
                "Approved (Simulated)": "#9b6bff",
                "Rejected": "#ff4d6d",
                "Resolved": "#4ade80",
            }
            short = {
                "Pending Approval": "Pending",
                "Approved (Simulated)": "Approved",
                "Rejected": "Rejected",
                "Resolved": "Resolved",
            }
            rings = []
            for status in STATUS_ORDER:
                n = int(status_counts.get(status, 0))
                pct = (n / total * 100) if total else 0
                rings.append(
                    f'<div><div class="so-ring" style="--p:{pct:.1f};--c:{ring_colors[status]}">'
                    f'<span>{pct:.0f}%</span></div><div class="n">{short[status]}</div>'
                    f'<div class="c">{n:,}</div></div>'
                )
            st.markdown('<div class="so-rings">' + "".join(rings) + "</div>", unsafe_allow_html=True)
            st.button(
                "Open Incident Center",
                on_click=go_to,
                args=("Incident Center",),
                key="ov_open_incident_center",
            )

    

    with st.container():
        with st.container(border=True):
            head, gran = st.columns([3, 1])

            with head:
                panel_header(
                    "Incident Activity Timeline",
                    "Incidents per time bucket, split by severity",
                )

            with gran:
                granularity = pref_selectbox(
                    "Granularity",
                    list(GRANULARITY_HOURS),
                    "ov_gran",
                    default="6-hour",
                    label_visibility="collapsed",
                )

            show_chart(
                activity_figure(
                    view,
                    GRANULARITY_HOURS[granularity],
                    "Incident Activity",
                ),
                "ov_timeline",
            )

    with st.expander("Regenerate synthetic data (resets decisions and audit log)"):
        regenerate_controls("ov", seed)



def risk_histogram(view):
    fig = px.histogram(
        view,
        x="risk_score",
        color="severity",
        nbins=25,
        barmode="stack",
        color_discrete_map=SEVERITY_COLORS,
        category_orders={"severity": SEVERITY_ORDER},
        labels={"risk_score": "Risk score (0-100)", "severity": "Severity"},
        title="Risk Score Distribution",
    )
    return style_figure(fig, 330)


def page_analytics(events, view, seed):
    section_header(
        "Threat Analytics",
        "Every filter below updates every chart on this page. Data is synthetic.",
    )
    event_types = sorted(events["event_type"].unique())
    hosts = sorted(events["host"].unique())
    users = sorted(events["username"].unique())
    filter_names = ["an_sev", "an_types", "an_gran", "an_hosts", "an_users"]

    with st.container(border=True):
        f1, f2, f3 = st.columns(3)
        with f1:
            severities = pref_multiselect("Severity", SEVERITY_ORDER, "an_sev")
        with f2:
            types = pref_multiselect("Event type", event_types, "an_types")
        with f3:
            granularity = pref_selectbox(
                "Time granularity", list(GRANULARITY_HOURS), "an_gran", default="6-hour"
            )
        g1, g2, g3 = st.columns(3)
        with g1:
            sel_hosts = pref_multiselect("Host", hosts, "an_hosts")
        with g2:
            sel_users = pref_multiselect("Username", users, "an_users")
        with g3:
            st.write("")
            st.button("Reset filters", key="an_reset", on_click=reset_prefs, args=(filter_names,))

    filtered = view[
        view["severity"].isin(severities)
        & view["event_type"].isin(types)
        & view["host"].isin(sel_hosts)
        & view["username"].isin(sel_users)
    ]
    if filtered.empty:
        message("No incidents match the selected filters. Widen a filter or use Reset filters.")
        return

    scoped_events = events[
        events["event_type"].isin(types)
        & events["host"].isin(sel_hosts)
        & events["username"].isin(sel_users)
    ]

    k1, k2, k3 = st.columns(3)
    k1.metric("Filtered incidents", f"{len(filtered):,}")
    k2.metric("Average risk score", f"{filtered['risk_score'].mean():.1f}")
    k3.metric("Highest risk score", f"{filtered['risk_score'].max():.1f}")

    a, b = st.columns(2)
    with a:
        with st.container(border=True):
            show_chart(severity_figure(filtered, "Severity Distribution"), "an_severity")
    with b:
        with st.container(border=True):
            show_chart(event_type_comparison_figure(scoped_events, filtered, types), "an_event_types")

    c, d = st.columns(2)
    with c:
        with st.container(border=True):
            scored = load_scored_events(seed)
            scored = scored[
                scored["event_type"].isin(types)
                & scored["host"].isin(sel_hosts)
                & scored["username"].isin(sel_users)
            ]
            if scored.empty:
                message("No events match these filters.")
            else:
                show_chart(anomaly_histogram(scored), "an_scores")
            st.caption("Covers all matching events; the severity filter applies to incidents only.")
    with d:
        with st.container(border=True):
            show_chart(activity_figure(filtered, GRANULARITY_HOURS[granularity]), "an_activity")

    e, f = st.columns(2)
    with e:
        with st.container(border=True):
            show_chart(top_entities_figure(filtered, "host", "Top Affected Hosts (synthetic)", CYAN), "an_hosts_chart")
    with f:
        with st.container(border=True):
            show_chart(top_entities_figure(filtered, "username", "Top Affected Users (synthetic)", VIOLET), "an_users_chart")


def page_incident_center(view, engine):
    section_header(
        "🚨 Incident Center",
        "Search, filter and investigate incidents. All response actions are simulated.",
    )

    with st.container(border=True):
        s1, s2, s3, s4 = st.columns([2, 1.3, 1.3, 1.2])
        with s1:
            query = pref_text("Search", "ic_search", placeholder="Incident ID, username or host")
        with s2:
            severities = pref_multiselect("Severity", SEVERITY_ORDER, "ic_sev")
        with s3:
            statuses = pref_multiselect("Response status", STATUS_ORDER, "ic_status")
        with s4:
            sort_choice = pref_selectbox(
                "Sort by risk score", ["Highest first", "Lowest first"], "ic_sort"
            )

    filtered = view[view["severity"].isin(severities) & view["response_status"].isin(statuses)]
    text = query.strip().lower()
    if text:
        match = filtered[["incident_id", "username", "host"]].astype(str).apply(
            lambda column: column.str.lower().str.contains(text, regex=False)
        ).any(axis=1)
        filtered = filtered[match]
    filtered = filtered.sort_values(
        ["risk_score", "incident_id"], ascending=[sort_choice == "Lowest first", True]
    )

    display_columns = [
        "incident_id", "severity", "risk_score", "event_type",
        "username", "host", "response_status",
    ]
    available = [column for column in display_columns if column in filtered.columns]
    st.caption(f"{len(filtered):,} of {len(view):,} incidents shown")
    st.dataframe(dark_table(filtered[available]), width="stretch", hide_index=True)

    section_header("Incident Investigation & Response")
    incident_ids = filtered["incident_id"].tolist()
    if not incident_ids:
        message("No incidents match the selected filters.")
    else:
        labels = {
            row["incident_id"]: f"{row['incident_id']} · {row['severity']} · risk {row['risk_score']:.1f}"
            for _, row in filtered.iterrows()
        }
        selected_id = pref_selectbox(
            "Select an incident", incident_ids, "sel_incident",
            format_func=lambda value: labels[value],
        )
        # Keep the saved selection equal to what is actually displayed.
        st.session_state.pref_sel_incident = selected_id
        selected = view[view["incident_id"] == selected_id].iloc[0]
        render_incident_detail(selected, selected_id, engine)

    st.divider()
    st.subheader("📋 Analyst Audit Log")
    audit_df = engine.audit_log_dataframe()
    if not audit_df.empty:
        st.dataframe(dark_table(audit_df), width="stretch", hide_index=True)
    else:
        message("No analyst decisions recorded yet.")


def render_incident_detail(selected, selected_id, engine):
    """Evidence, risk factors, gauge and the simulated response controls."""
    severity = selected["severity"]
    current_status = engine.get_status(selected_id)

    with st.container(border=True):
        st.markdown(f"### {severity} — {selected_id}")
        left, right = st.columns([1, 2])

        with left:
            show_chart(risk_gauge(selected["risk_score"], severity), f"gauge_{selected_id}")
            st.markdown(severity_badge(severity), unsafe_allow_html=True)

        with right:
            st.markdown("**Investigation summary**")
            st.write(
                selected.get(
                    "investigation_summary",
                    selected.get("summary", "No investigation summary available."),
                )
            )
            st.markdown("**Recommended action**")
            st.write(selected.get("recommended_action", "No recommendation available."))

        ev_col, rf_col = st.columns(2)
        with ev_col:
            st.markdown("**Evidence (from the synthetic event)**")
            kv_rows(
                [
                    ("Timestamp", selected["timestamp"]),
                    ("Event type", selected["event_type"]),
                    ("Username", selected["username"]),
                    ("Host", selected["host"]),
                    ("Source IP (documentation range)", selected["source_ip"]),
                    ("Failed login count", int(selected["failed_login_count"])),
                    ("External IP", "Yes" if int(selected["is_external_ip"]) == 1 else "No"),
                    ("Anomaly score", f"{selected['anomaly_score']:.3f}"),
                ]
            )
        with rf_col:
            st.markdown("**Risk factors**")
            try:
                _, factors = score_event(selected)
            except Exception:
                factors = ["Risk factors are listed in the investigation summary."]
            items = "".join(f"<li>{html.escape(factor)}</li>" for factor in factors)
            st.markdown(f'<ul class="so-list">{items}</ul>', unsafe_allow_html=True)

        st.divider()
        message(f"Current status: {current_status}")

        pref_text("Analyst name", "analyst", "analyst.demo")
        pref_text("Decision note", "note", "")

        action_col1, action_col2, action_col3 = st.columns(3)
        with action_col1:
            st.button(
                "Approve (Simulated)",
                key=f"approve_{selected_id}",
                disabled=current_status != "Pending Approval",
                on_click=decide,
                args=(selected_id, "approve"),
            )
        with action_col2:
            st.button(
                "Reject",
                key=f"reject_{selected_id}",
                disabled=current_status != "Pending Approval",
                on_click=decide,
                args=(selected_id, "reject"),
            )
        with action_col3:
            st.button(
                "Resolve",
                key=f"resolve_{selected_id}",
                disabled=current_status != "Approved (Simulated)",
                on_click=decide,
                args=(selected_id, "resolve"),
            )

        st.markdown("**Audit history for this incident**")
        audit_df = engine.audit_log_dataframe()
        history = audit_df[audit_df["incident_id"] == selected_id] if not audit_df.empty else audit_df
        if history.empty:
            message("No decisions recorded for this incident yet.")
        else:
            st.dataframe(dark_table(history), width="stretch", hide_index=True)


STAGE_NAMES = [
    "Synthetic Event",
    "Anomaly Detection",
    "Risk Scoring",
    "Investigation",
    "Human Approval",
    "Simulated Response",
]


def stage_card(number, title, count, description, selected=False):
    return (
        f'<div class="so-step{" sel" if selected else ""}">'
        f'<div class="n">STEP {number}</div>'
        f'<div class="t">{html.escape(title)}</div>'
        f'<div class="c">{html.escape(str(count))}</div>'
        f'<div class="d">{html.escape(description)}</div>'
        '<span class="so-tag ok">Implemented</span></div>'
    )


def stage_detail(stage, events, view, engine, seed):
    """Real data behind the stage chosen in the workflow page."""
    if stage == "Synthetic Event":
        columns = ["timestamp", "event_id", "source_ip", "username", "host",
                   "event_type", "failed_login_count", "is_external_ip"]
        st.markdown("**First synthetic events** (ground-truth labels are hidden from the pipeline)")
        st.dataframe(dark_table(events[columns].head(8)), width="stretch", hide_index=True)
    elif stage == "Anomaly Detection":
        scored = load_scored_events(seed)
        flagged = int(scored["anomaly_prediction"].sum())
        kv_rows([
            ("Events scored", f"{len(scored):,}"),
            ("Flagged as anomalies", f"{flagged:,}"),
            ("Flag rate", share(flagged, len(scored))),
            ("Model", f"Isolation Forest (random_state {RANDOM_STATE})"),
        ])
        show_chart(anomaly_histogram(scored), "wf_scores")
    elif stage == "Risk Scoring":
        show_chart(risk_histogram(view), "wf_risk")
        st.caption("Risk score = weighted sum of anomaly score, failed logins, external IP, event type, privileged account and off-hours activity.")
    elif stage == "Investigation":
        top = view.sort_values("risk_score", ascending=False).iloc[0]
        st.markdown(f"**Example: {top['incident_id']} ({top['severity']})**")
        st.write(top["investigation_summary"])
        st.write(top["recommended_action"])
        st.caption("Summaries are generated from fixed templates and event fields. No LLM is used.")
    elif stage == "Human Approval":
        status_counts = view["response_status"].value_counts()
        kv_rows([(status, int(status_counts.get(status, 0))) for status in STATUS_ORDER])
        st.caption("Decisions are made on the Incident Center page.")
    else:
        audit_df = engine.audit_log_dataframe()
        if audit_df.empty:
            message("No simulated actions yet. Approve an incident in the Incident Center.")
        else:
            by_action = audit_df.groupby("action").size().rename("entries").reset_index()
            st.dataframe(dark_table(by_action), width="stretch", hide_index=True)
        st.caption("Every action is simulated: no host, account or network is touched.")


def page_workflow(events, view, engine, seed):
    section_header(
        "AI Investigation Workflow",
        "How a synthetic event becomes an investigated incident. Counts come from the running app.",
    )
    status_counts = view["response_status"].value_counts()
    pending = int(status_counts.get("Pending Approval", 0))
    approved = int(status_counts.get("Approved (Simulated)", 0))
    rejected = int(status_counts.get("Rejected", 0))
    resolved = int(status_counts.get("Resolved", 0))
    severity_counts = view["severity"].value_counts()
    severity_text = ", ".join(f"{level} {int(severity_counts.get(level, 0))}" for level in SEVERITY_ORDER)

    chosen = pref_selectbox("Inspect a pipeline stage", STAGE_NAMES, "wf_stage")

    details = [
        (f"{len(events):,}", f"Generated by data_generator (seed {seed})."),
        (f"{len(view):,}", "Isolation Forest flags unusual events."),
        (f"{len(view):,}", f"Deterministic 0-100 score. {severity_text}."),
        (f"{len(view):,}", "Template-based summaries and recommendations (no LLM)."),
        (f"{pending} pending", f"{approved + rejected + resolved} analyst decisions recorded."),
        (f"{approved + resolved}", f"Simulated only. {len(engine.audit_log())} audit entries."),
    ]
    steps = [
        stage_card(i + 1, name, count, desc, selected=(name == chosen))
        for i, (name, (count, desc)) in enumerate(zip(STAGE_NAMES, details))
    ]
    st.markdown(
        '<div class="so-flow">' + '<div class="so-arrow">➜</div>'.join(steps) + "</div>",
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        panel_header(chosen, "Real data behind this stage")
        stage_detail(chosen, events, view, engine, seed)

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            fig = go.Figure(
                go.Funnel(
                    y=["Events analyzed", "Incidents flagged", "Analyst decision recorded", "Resolved"],
                    x=[len(events), len(view), approved + rejected + resolved, resolved],
                    textinfo="value+percent initial",
                    marker={"color": ["#3b82f6", CYAN, VIOLET, "#4ade80"]},
                )
            )
            fig.update_layout(title="Pipeline Funnel (live counts)")
            show_chart(style_figure(fig, 360), "wf_funnel")
    with right:
        with st.container(border=True):
            st.markdown("**Response status breakdown**")
            kv_rows([(status, int(status_counts.get(status, 0))) for status in STATUS_ORDER])
            st.caption("Statuses update immediately when you approve, reject or resolve an incident.")

    impl, planned = st.columns(2)
    with impl:
        with st.container(border=True):
            st.markdown('**Implemented** <span class="so-tag ok">in this prototype</span>', unsafe_allow_html=True)
            st.markdown(
                '<ul class="so-list">'
                "<li>Synthetic event generation (data_generator)</li>"
                "<li>Unsupervised anomaly detection with Isolation Forest (detector)</li>"
                "<li>Deterministic, explainable risk scoring and severity (incident_engine)</li>"
                "<li>Template-based investigation summaries and defensive recommendations</li>"
                "<li>Human approve / reject / resolve workflow with audit log (response_engine)</li>"
                "<li>Held-out synthetic benchmark (evaluation)</li>"
                "</ul>",
                unsafe_allow_html=True,
            )
    with planned:
        with st.container(border=True):
            st.markdown('**Not implemented** <span class="so-tag no">future work only</span>', unsafe_allow_html=True)
            st.markdown(
                '<ul class="so-list">'
                "<li>Autonomous AI agents or LLM-generated reasoning</li>"
                "<li>Real log, SIEM or threat-intelligence integrations</li>"
                "<li>Any real response execution (intentionally excluded: simulation only)</li>"
                "</ul>",
                unsafe_allow_html=True,
            )


def page_evaluation():
    section_header(
        "Model Evaluation",
        "Results come from the existing evaluation module: train on seed "
        f"{TRAIN_SEED}, test on a separate seed {TEST_SEED}.",
    )
    banner(BENCHMARK_NOTE)

    try:
        metrics = load_evaluation()
    except Exception as error:
        message(f"The evaluation could not be run: {error}")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{metrics['accuracy']:.3f}")
    m2.metric("Precision", f"{metrics['precision']:.3f}")
    m3.metric("Recall", f"{metrics['recall']:.3f}")
    m4.metric("F1-score", f"{metrics['f1']:.3f}")

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            show_chart(confusion_figure(metrics["confusion_matrix"]), "ev_confusion")
    with right:
        with st.container(border=True):
            show_chart(metrics_figure(metrics), "ev_metrics")

    (tn, fp), (fn, tp) = metrics["confusion_matrix"]
    with st.container(border=True):
        st.markdown("**Benchmark details**")
        kv_rows(
            [
                ("Training events", f"{metrics['n_train']:,} (seed {TRAIN_SEED})"),
                ("Test events", f"{metrics['n_test']:,} (seed {TEST_SEED})"),
                ("True negatives / false positives", f"{tn} / {fp}"),
                ("False negatives / true positives", f"{fn} / {tp}"),
                ("Classes", ", ".join(CLASS_NAMES)),
            ]
        )
        st.caption(
            "Synthetic benchmark only. These numbers do not describe real-world "
            "cybersecurity detection performance. The evaluation uses fixed seeds, "
            "so regenerating the dashboard data does not change it."
        )


# --------------------------------------------------------------------------- #
# App entry point
# --------------------------------------------------------------------------- #

inject_css()

st.session_state.setdefault("page", PAGES[0])
if st.session_state.page not in PAGES:
    st.session_state.page = PAGES[0]

seed = int(st.session_state.get("seed", DEFAULT_SEED))
events, incidents = load_data(seed)
engine = get_engine(incidents, seed)
incidents_view = with_status(incidents, engine)

page = render_header(events, seed)
render_sidebar(engine, incidents_view, seed)

st.markdown(STATUS_PILLS_HTML, unsafe_allow_html=True)
banner(SIMULATION_LABEL)

flash = st.session_state.pop("flash", None)
if flash:
    kind, text = flash if isinstance(flash, tuple) else ("success", flash)
    (st.error if kind == "error" else st.success)(text)

# Every navigation item has a renderer. The assertion fails loudly if one is missing.
PAGE_RENDERERS = {
    "Overview": lambda: page_overview(events, incidents_view, engine, seed),
    "Threat Analytics": lambda: page_analytics(events, incidents_view, seed),
    "Incident Center": lambda: page_incident_center(incidents_view, engine),
    "AI Investigation Workflow": lambda: page_workflow(events, incidents_view, engine, seed),
    "Model Evaluation": page_evaluation,
}
assert set(PAGE_RENDERERS) == set(PAGES), "Every page needs a renderer"

if incidents_view.empty:
    message("No incidents were detected in this synthetic dataset. Try a different seed.")
else:
    PAGE_RENDERERS[page]()

st.caption(
    "SentinelOps AI | Synthetic cybersecurity events | "
    "All response actions are simulated"
)
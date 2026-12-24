"""Light / dark themes for the on-the-fly evaluator (midnight-amber palette).

Palette: #0B132B · #1C2541 · #3A506B · #5BC0DE · #F4D6B0 · #D97706

The page is styled through CSS custom properties (``--otf-*``). ``apply_theme``
injects the full stylesheet once per run; ``render_theme_footer`` renders the
light/dark toggle inside an ``st.fragment`` so that switching only re-emits the
variable block and does **not** rerun the whole script (a full rerun on
Screen 3 would start a new evaluation).
"""

from __future__ import annotations

from typing import Dict, List

import streamlit as st

THEME_KEY = "theme_dark"

THEMES: Dict[str, Dict[str, str]] = {
    "light": {
        "bg": "#F3F6FA",
        "glow": "rgba(91,192,222,0.20)",
        "surface": "#FFFFFF",
        "inner": "#F3F6FA",
        "border": "#D3DCE7",
        "text": "#1C2541",
        "heading": "#0B132B",
        "muted": "#52657F",
        "accent": "#1A7FA6",
        "accent_fill": "#5BC0DE",
        "accent_soft": "rgba(91,192,222,0.14)",
        "amber": "#D97706",
        "amber_text": "#B45309",
        "amber_soft": "rgba(244,214,176,0.55)",
        "danger_soft": "rgba(217,119,6,0.10)",
        "code_bg": "#E8EEF5",
        "grid": "#D3DCE7",
        "shadow": "0 1px 2px rgba(11,19,43,0.04), 0 6px 20px rgba(11,19,43,0.05)",
        "on_primary": "#0B132B",
        "df_filter": "none",
        "df_tint": "transparent",
        "df_border": "#D3DCE7",
    },
    "dark": {
        "bg": "#0B132B",
        "glow": "rgba(58,80,107,0.55)",
        "surface": "#1C2541",
        "inner": "#0B132B",
        "border": "#3A506B",
        "text": "#E6EAF2",
        "heading": "#F4D6B0",
        "muted": "#9DB0C8",
        "accent": "#5BC0DE",
        "accent_fill": "#5BC0DE",
        "accent_soft": "rgba(91,192,222,0.10)",
        "amber": "#D97706",
        "amber_text": "#E9A15A",
        "amber_soft": "rgba(217,119,6,0.14)",
        "danger_soft": "rgba(217,119,6,0.12)",
        "code_bg": "#1C2541",
        "grid": "#3A506B",
        "shadow": "none",
        "on_primary": "#0B132B",
        # Inverted grid, darkened with the inverse of #1C2541 → navy surface.
        "df_filter": "invert(1)",
        "df_tint": "#E3DABE",
        "df_border": "#C5AF94",
    },
}

# Line colours for the latency series: question generation, agent response, evaluation.
LATENCY_SERIES: Dict[str, List[str]] = {
    "light": ["#1A7FA6", "#1C2541", "#D97706", "#C9A26E"],
    "dark": ["#5BC0DE", "#F4D6B0", "#D97706", "#A9B8CC"],
}

# Categorical colours (question types in the per-type scatter). Mid-tones of the
# palette that read on both backgrounds, so a figure drawn in one theme stays
# legible after the toggle switches to the other.
_COLORWAY = ["#5BC0DE", "#D97706", "#8FA6C4", "#E9A15A",
             "#2E8FB0", "#C9A26E", "#6E86A6", "#B5651D"]
COLORWAY: Dict[str, List[str]] = {"light": _COLORWAY, "dark": _COLORWAY}


def theme_name() -> str:
    """Current theme: light by default, dark when the footer toggle is on."""
    return "dark" if st.session_state.get(THEME_KEY, False) else "light"


def palette() -> Dict[str, str]:
    return THEMES[theme_name()]


def latency_colors() -> List[str]:
    return LATENCY_SERIES[theme_name()]


def colorway() -> List[str]:
    return COLORWAY[theme_name()]


def plotly_layout() -> Dict:
    """Layout kwargs that make a Plotly figure follow the current theme."""
    p = palette()
    axis = dict(
        gridcolor=p["grid"],
        zerolinecolor=p["grid"],
        linecolor=p["border"],
        tickfont=dict(color=p["muted"]),
        title=dict(font=dict(color=p["muted"])),
    )
    return dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Source Sans 3, Source Sans Pro, sans-serif", color=p["text"]),
        title=dict(font=dict(color=p["heading"])),
        legend=dict(font=dict(color=p["text"]), bgcolor="rgba(0,0,0,0)"),
        colorway=COLORWAY[theme_name()],
        xaxis=axis,
        yaxis=axis,
    )


def style_fig(fig):
    """Apply the current theme to a Plotly figure (returns the figure)."""
    fig.update_layout(**plotly_layout())
    fig.update_xaxes(gridcolor=palette()["grid"], zerolinecolor=palette()["grid"])
    fig.update_yaxes(gridcolor=palette()["grid"], zerolinecolor=palette()["grid"])
    return fig


def _vars_css(name: str) -> str:
    p = dict(THEMES[name])
    p.update({f"series_{i + 1}": c for i, c in enumerate(LATENCY_SERIES[name])})
    body = ";".join(f"--otf-{k.replace('_', '-')}:{v}" for k, v in p.items())
    return f"<style>:root{{{body};color-scheme:{name}}}</style>"


_BASE_CSS = """
<style>
@import url("https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;600;700&family=JetBrains+Mono:wght@400;500&display=swap");
@import url("https://cdnjs.cloudflare.com/ajax/libs/font-awesome/7.3.1/css/fontawesome.min.css");
@import url("https://cdnjs.cloudflare.com/ajax/libs/font-awesome/7.3.1/css/solid.min.css");
/* ---------- page ---------- */
.stApp{
  background:radial-gradient(1200px 500px at 50% -120px,var(--otf-glow),transparent 70%),var(--otf-bg);
  color:var(--otf-text);
  font-family:'Source Sans 3','Source Sans Pro',system-ui,sans-serif;
}
[data-testid="stHeader"]{background:transparent}
[data-testid="stSidebar"]{background:var(--otf-surface);border-right:1px solid var(--otf-border)}
.stApp p,.stApp li,.stApp label,.stApp span,[data-testid="stMarkdownContainer"]{color:inherit}
.stApp h1,.stApp h2,.stApp h3,.stApp h4{color:var(--otf-heading)}
[data-testid="stCaptionContainer"],.stApp small{color:var(--otf-muted)!important}
.stApp code{font-family:'JetBrains Mono',monospace;background:var(--otf-code-bg);color:var(--otf-heading);border-radius:6px}
.main .block-container,[data-testid="stMainBlockContainer"]{padding-bottom:7rem}

.main-header{font-size:2.0rem;font-weight:700;color:var(--otf-heading);letter-spacing:-0.01em}
.sub-header{font-size:1.0rem;color:var(--otf-muted);margin-bottom:1rem}

/* ---------- metric cards ---------- */
[data-testid="stMetric"]{background:var(--otf-inner);border:1px solid var(--otf-border);
  border-radius:14px;padding:14px 18px}
[data-testid="stMetricLabel"],[data-testid="stMetricLabel"] *{color:var(--otf-muted)!important}
[data-testid="stMetricValue"],[data-testid="stMetricValue"] p{color:var(--otf-text)!important;font-variant-numeric:tabular-nums}

/* ---------- charts & tables as cards ---------- */
[data-testid="stPlotlyChart"]{background:var(--otf-surface);border:1px solid var(--otf-border);
  border-radius:18px;overflow:hidden;box-shadow:var(--otf-shadow)}
.js-plotly-plot .main-svg .xtick text,.js-plotly-plot .main-svg .ytick text,
.js-plotly-plot .main-svg .y2tick text,.js-plotly-plot .main-svg .g-y2title text,
.js-plotly-plot .main-svg .g-xtitle text,.js-plotly-plot .main-svg .g-ytitle text{fill:var(--otf-muted)!important}
.js-plotly-plot .main-svg .gtitle,.js-plotly-plot .main-svg .legendtext,
.js-plotly-plot .main-svg .legendtitletext{fill:var(--otf-text)!important}
.js-plotly-plot .main-svg text.bartext{fill:var(--otf-text)!important}
.js-plotly-plot .main-svg .gridlayer path,.js-plotly-plot .main-svg .zerolinelayer path{stroke:var(--otf-grid)!important}
/* latency lines follow the toggle without a redraw */
[class*="_lat_line"] .scatterlayer .trace:nth-child(1) .js-line,[class*="_lat_line"] .legend .traces:nth-child(1) .js-line{stroke:var(--otf-series-1)!important}
[class*="_lat_line"] .scatterlayer .trace:nth-child(1) .points path,[class*="_lat_line"] .legend .traces:nth-child(1) .legendpoints path{fill:var(--otf-series-1)!important;stroke:var(--otf-series-1)!important}
[class*="_lat_line"] .scatterlayer .trace:nth-child(2) .js-line,[class*="_lat_line"] .legend .traces:nth-child(2) .js-line{stroke:var(--otf-series-2)!important}
[class*="_lat_line"] .scatterlayer .trace:nth-child(2) .points path,[class*="_lat_line"] .legend .traces:nth-child(2) .legendpoints path{fill:var(--otf-series-2)!important;stroke:var(--otf-series-2)!important}
[class*="_lat_line"] .scatterlayer .trace:nth-child(3) .js-line,[class*="_lat_line"] .legend .traces:nth-child(3) .js-line{stroke:var(--otf-series-3)!important}
[class*="_lat_line"] .scatterlayer .trace:nth-child(3) .points path,[class*="_lat_line"] .legend .traces:nth-child(3) .legendpoints path{fill:var(--otf-series-3)!important;stroke:var(--otf-series-3)!important}
[class*="_lat_line"] .scatterlayer .trace:nth-child(4) .js-line,[class*="_lat_line"] .legend .traces:nth-child(4) .js-line{stroke:var(--otf-series-4)!important}
[class*="_lat_line"] .scatterlayer .trace:nth-child(4) .points path,[class*="_lat_line"] .legend .traces:nth-child(4) .legendpoints path{fill:var(--otf-series-4)!important;stroke:var(--otf-series-4)!important}
/* evaluation is the only trace on the right-hand axis, so it is the first child there */
[class*="_lat_line"] .xy2 .scatterlayer .trace:nth-child(1) .js-line{stroke:var(--otf-series-3)!important}
[class*="_lat_line"] .xy2 .scatterlayer .trace:nth-child(1) .points path{fill:var(--otf-series-3)!important;stroke:var(--otf-series-3)!important}
[data-testid="stDataFrame"],[data-testid="stTable"]{border:1px solid var(--otf-df-border);border-radius:12px;overflow:hidden}

/* ---------- multiselect ---------- */
[data-testid="stMultiSelect"] [data-rac]{background:var(--otf-surface)!important;border-color:var(--otf-border)!important}
[data-testid="stMultiSelect"] [data-tag]{background:var(--otf-amber-soft)!important;border:1px solid var(--otf-amber);color:var(--otf-text)!important}

/* ---------- progress ---------- */
[data-testid="stProgressBarTrack"]{background:var(--otf-surface)!important;border:1px solid var(--otf-border);border-radius:999px}
[data-testid="stProgressBarTrack"]>div{background:var(--otf-accent-fill)!important;border-radius:999px}
[data-testid="stProgress"] p{color:var(--otf-text)!important;font-variant-numeric:tabular-nums}
/* ---------- alerts ---------- */
[data-testid="stAlertContainer"]{background:var(--otf-accent-soft)!important;border:1px solid var(--otf-accent);border-radius:14px}
[data-testid="stAlertContainer"] p,[data-testid="stAlertContainer"] strong{color:var(--otf-text)!important}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]),
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]){background:var(--otf-danger-soft)!important;border-color:var(--otf-amber)}
/* ---------- tabs ---------- */
[role="tablist"]{border-bottom:1px solid var(--otf-border)}
[data-testid="stTab"] p{color:var(--otf-muted)!important}
[data-testid="stTab"][aria-selected="true"] p{color:var(--otf-heading)!important;font-weight:600}
[data-testid="stTab"][aria-selected="true"]>div:not([data-testid]){background:var(--otf-amber)!important}
/* ---------- post-run tab icons (Font Awesome Free, solid) ---------- */
.st-key-otf_post_tabs [data-testid="stTab"] p::before{font-family:"Font Awesome 7 Free";font-weight:900;
  color:var(--otf-accent);margin-right:.45em}
.st-key-otf_post_tabs [data-testid="stTab"]:nth-of-type(1) p::before{content:"\\f200"} /* chart-pie */
.st-key-otf_post_tabs [data-testid="stTab"]:nth-of-type(2) p::before{content:"\\f002"} /* magnifying-glass */
.st-key-otf_post_tabs [data-testid="stTab"]:nth-of-type(3) p::before{content:"\\f304"} /* pen */
.st-key-otf_post_tabs [data-testid="stTab"]:nth-of-type(4) p::before{content:"\\f12e"} /* puzzle-piece */
.st-key-otf_post_tabs [data-testid="stTab"]:nth-of-type(5) p::before{content:"\\f2f2"} /* stopwatch */
.st-key-otf_post_tabs [data-testid="stTab"]:nth-of-type(6) p::before{content:"\\f0f1"} /* stethoscope */
.st-key-otf_post_tabs [data-testid="stTab"]:nth-of-type(7) p::before{content:"\\f610"} /* microscope */
/* ---------- buttons ---------- */
[data-testid="stBaseButton-secondary"]{background:var(--otf-surface)!important;border:1px solid var(--otf-border)!important;
  border-radius:12px;min-height:44px}
[data-testid="stBaseButton-secondary"] p{color:var(--otf-heading)!important}
[data-testid="stBaseButton-secondary"]:hover{border-color:var(--otf-accent)!important}
[data-testid="stBaseButton-primary"]{background:var(--otf-amber)!important;border-color:var(--otf-amber)!important;border-radius:12px;min-height:44px}
[data-testid="stBaseButton-primary"]:hover{filter:brightness(1.08)}
[data-testid="stBaseButton-primary"] p{color:#FFFFFF!important}
/* ---------- inputs ---------- */
[data-testid="stWidgetLabel"] p{color:var(--otf-text)!important}
[data-testid="stTextInputRootElement"],[data-testid="stNumberInputContainer"],[data-testid="stTextAreaRootElement"]{
  background:var(--otf-surface)!important;border-color:var(--otf-border)!important;border-radius:10px}
[data-testid="stTextInputField"],[data-testid="stNumberInputField"],textarea{background:transparent!important;
  color:var(--otf-text)!important;-webkit-text-fill-color:var(--otf-text)}
[data-testid="stNumberInputStepDown"],[data-testid="stNumberInputStepUp"]{background:var(--otf-inner)!important;color:var(--otf-text)!important}
[data-testid="stCheckbox"] p,[data-testid="stRadioOption"] p{color:var(--otf-text)!important}
[data-testid="stCheckbox"] label>div:first-of-type,[data-testid="stRadioOption"]>div>div:first-child{
  background:var(--otf-surface)!important;border-color:var(--otf-border)!important}
[data-testid="stCheckbox"][data-selected="true"] label>div:first-of-type,
[data-testid="stRadioOption"][data-selected="true"]>div>div:first-child{background:var(--otf-amber)!important;border-color:var(--otf-amber)!important}
/* ---------- dataframes (canvas-rendered: recoloured with a filter in dark mode) ---------- */
[data-testid="stDataFrame"]{filter:var(--otf-df-filter);position:relative}
[data-testid="stDataFrame"]::after{content:"";position:absolute;inset:0;pointer-events:none;
  background:var(--otf-df-tint);mix-blend-mode:darken}
/* ---------- footer with theme toggle ---------- */
.st-key-otf_footer{position:fixed;left:0;right:0;bottom:0;z-index:999;
  background:var(--otf-surface);border-top:1px solid var(--otf-border);
  padding:8px 24px;box-shadow:0 -4px 16px rgba(11,19,43,0.06)}
.st-key-otf_footer [data-testid="stHorizontalBlock"]{align-items:center}
.st-key-otf_footer p{color:var(--otf-muted)!important;font-size:0.85rem;margin:0}
.st-key-otf_footer [data-testid="stCheckbox"] label{justify-content:flex-end}
.st-key-otf_footer [data-testid="stCheckbox"] label>div:first-of-type{background:var(--otf-border)!important}
.st-key-otf_footer [data-testid="stCheckbox"][data-selected="true"] label>div:first-of-type{background:var(--otf-amber)!important}
.st-key-otf_footer [data-testid="stCheckbox"] label>div:first-of-type>div{background:#FFFFFF!important}
</style>
"""


def _compact(html: str) -> str:
    # Blank lines would end the raw-HTML block and leak CSS as Markdown text.
    return "\n".join(line for line in html.splitlines() if line.strip())


def apply_theme() -> None:
    """Inject the stylesheet plus the variables of the current theme."""
    st.html(_compact(_BASE_CSS) + _vars_css(theme_name()))


@st.fragment
def render_theme_footer() -> None:
    """Fixed footer with the light/dark toggle.

    Runs as a fragment: toggling re-renders only this footer, whose ``<style>``
    block (later in the page) overrides the theme variables set by
    ``apply_theme``. Plotly figures pick up new trace colours the next time
    they are drawn; axes, gridlines and backgrounds switch immediately via CSS.
    """
    with st.container(key="otf_footer"):
        left, right = st.columns([4, 1])
        with left:
            st.markdown("minimal RAG tester v1.0")
        with right:
            st.toggle("Dark theme", key=THEME_KEY)
        st.html(_vars_css(theme_name()))

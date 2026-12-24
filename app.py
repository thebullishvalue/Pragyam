"""
PRAGYAM — Portfolio Intelligence (Streamlit App)
══════════════════════════════════════════════════════════════════════════════

Portfolio curation in four weighting styles, over ETF, index, commodity,
currency, crypto or uploaded universes.

Architecture:
  nco.py            → Equal Weight / ERC / HRP / Trend Reversal curation
  regime.py         → MarketRegimeDetector (fixed 8-factor) — context only
  backdata.py       → generate_historical_data(), compute_volume_profile()
  analytics.py      → portfolio-vs-benchmark performance metrics
  charts.py         → Plotly chart builders
  universe.py       → universe resolution

What this system does NOT do, and why
─────────────────────────────────────
It carries no conviction score, no strategy library and no weight calibration.
All three were removed after measurement, not preference:

  · the conviction blend had no cross-sectional predictive power on this
    universe (IC ~0.00-0.04, sign unstable across horizons);
  · the 95-strategy library was 97.2% self-correlated — an effective count of
    1.03 independent strategies out of 92, because long-only baskets of assets
    that are themselves 52% correlated cannot decorrelate;
  · per-regime weight calibration could not clear its own significance gate.

Grinold's Fundamental Law bounds excess return from FORECASTING at
IR = IC x sqrt(BR) x TC — roughly 1%/yr here, since 30 ETFs at rho 0.517 are
only ~1.9 effective independent bets. Equal Weight, ERC and HRP forecast
nothing: Equal Weight reads nothing, and ERC and HRP allocate from the
covariance structure, which is estimable where expected returns are not. ERC
and HRP target RISK, and do not claim excess return: measured across
two disjoint periods, HRP gives up ~1%/yr against equal weight and buys a ~20%
cut in volatility and drawdown. Trend Reversal is the one style that ranks names:
the long-run reversal of Anumaan's trend tape after market-wide washouts, which
beat all three on NSE stocks and did not on the ETF universe (nco.py).

Pipeline:
  Phase 1: Data fetching + regime detection (context)
  Phase 2: Curation — Equal Weight (reads nothing), ERC or HRP (the return
           covariance), or Trend Reversal (Anumaan's trend tape)

Result tabs: Portfolio (holdings + risk profile + cluster structure) ·
Analytics (book vs benchmark vs equal-weight shadow vs the other styles'
books from the same run) · Regime ·
Broker Sync (curated units → broker JSONs) · System.

Author: @thebullishvalue
"""

import streamlit as st
import pandas as pd
import numpy as np
import warnings
from datetime import datetime, date, timedelta, timezone
from typing import List, Dict, Tuple, Optional, Any

# Suppress warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

import html as html_module

# ── Imports ────────────────────────────────────────────────────────────────────
from logger_config import get_console
log = get_console()

from metrics import get_metrics
from ui.theme import inject_css, VERSION, PRODUCT_NAME, COMPANY, progress_bar
from ui.shared import (NCO_STYLES, REGIME_FACTOR_ORDER, STYLE_LABELS, num, style_spec,
                       unfunded_symbols)
from ui.tabs import (
    render_analytics_tab,
    render_broker_sync_tab,
    render_portfolio_tab,
    render_regime_tab,
    render_system_tab,
)
from ui.components import (
    panel,
    render_control_hint,
    render_empty_state,
    render_header,
    render_kpi_strip,
    render_nav_brand,
    render_outcome_grid,
    render_system_grid,
    render_notice_rail,
    render_section_header,
    render_ticker,
    render_top_bar,
    render_warning_box,
)
import streamlit.components.v1 as components
from regime import (
    MarketRegimeDetector,
    REGIME_COLORS,
    FACTOR_WEIGHTS,
    get_regime_history_series,
)
from backdata import (
    generate_historical_data,
    get_default_universe,
    MAX_INDICATOR_PERIOD,
)
from universe import (
    resolve_universe,
    render_universe_selector,
)
from nco import (compute_nco_portfolio, METHOD_SPECS, METHOD_ORDER, method_spec, MIN_OBS,
                 MIN_COVERAGE, MOMENTUM_LOOKBACK, MOMENTUM_SKIP)

try:
    from charts import (
        COLORS,
        create_risk_allocation_heatmap,
        create_risk_contribution_chart,
        create_cluster_correlation_heatmap,
        create_regime_history_chart,
    )
    CHARTS_AVAILABLE = True
except ImportError:
    CHARTS_AVAILABLE = False
    COLORS = {
        "primary": "#FFC300",
        "success": "#10b981",
        "danger": "#ef4444",
        "warning": "#f59e0b",
        "info": "#06b6d4",
        "muted": "#888888",
        "card": "#1A1A1A",
        "border": "#2A2A2A",
        "text": "#EAEAEA",
    }


# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

# VERSION / PRODUCT_NAME / COMPANY are imported from ui.theme above — that is
# the single source of truth. They were previously redefined here, so the
# version could drift between the footer and the System tab.
st.set_page_config(
    page_title="PRAGYAM | Portfolio Intelligence",
    page_icon="data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCI+PGNpcmNsZSBjeD0iMTIiIGN5PSIxMiIgcj0iMTAiIGZpbGw9Im5vbmUiIHN0cm9rZT0iIzNENkZFOCIgc3Ryb2tlLXdpZHRoPSIyIi8+PHBhdGggZD0iTTggMTRsMy01IDIgMyAzLTQiIGZpbGw9Im5vbmUiIHN0cm9rZT0iIzNENkZFOCIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiLz48L3N2Zz4=",
    layout="wide",
    # Start EXPANDED: the landing page explicitly instructs "Configure via
    # the Sidebar", so a first-time visitor should see the sidebar controls
    # immediately rather than discover they're collapsed (see
    # AUDIT_DIRECTIVES.md C5.5).
    initial_sidebar_state="expanded",
)

#: The two appearances. Both are reading surfaces — Paper is the light one you
#: read a result on and print from, Slate the dark one you work on.
#:
#: PAPER LEADS, and the order is the default: `theme_choice()` falls back to
#: APPEARANCES[0] for any unset or unrecognised value, so first-in-tuple IS
#: first-run. Kept as one fact rather than a separate DEFAULT_ constant, so the
#: toggle's left-to-right order and the default can never disagree.
#:
#: Two other places track this and must be flipped with it — both are asserted
#: by the audit in theme.py's docstring rather than left to memory:
#:   * `.streamlit/config.toml` sets the colour of the FIRST PAINT, before this
#:     app's stylesheet arrives. Pointing it at the other ramp ships a flash of
#:     the wrong theme on every cold load.
#:   * `ui.theme._active_theme()` falls back for callers that reach the palette
#:     without a session (the headless render tests), and a fallback that
#:     disagrees with the product default is a second default.
APPEARANCES = ("Paper", "Slate")
_THEME_CHOICE = "theme_choice"


def theme_choice() -> str:
    """The appearance the user last chose, always one of ``APPEARANCES``.

    A value that is not in the list is treated as unset. That matters across a
    rename: a session opened before this list changed still holds the old
    string in the durable key, and handing an unknown option to the segmented
    control as its default is an error rather than a fallback.
    """
    choice = st.session_state.get(_THEME_CHOICE)
    return choice if choice in APPEARANCES else APPEARANCES[0]


# Resolve the theme BEFORE anything is styled, and read the DURABLE choice
# rather than the widget key — the widget's state is discarded by Streamlit on
# any run that does not reach it. Deriving it here, first, makes the whole
# script agree on one value for the whole run: chrome, charts and tables all
# resolve their palette from st.session_state["theme"], and a page whose CSS
# and whose plots disagree about the theme is exactly what "some elements show
# up, some do not" looks like.
st.session_state["theme"] = "light" if theme_choice() == "Paper" else "dark"
inject_css(theme=st.session_state["theme"])
# The terminal's masthead, once per process; library output joins the run trace.
from logger_config import capture_library_output
capture_library_output()
log.banner(PRODUCT_NAME, VERSION, "Portfolio Curation · Live NSE Data")


# ══════════════════════════════════════════════════════════════════════════════
# SESSION STATE
# ══════════════════════════════════════════════════════════════════════════════

def _init_session_state():
    """Initialize session state with defaults."""
    defaults = {
        "portfolio": None,
        "current_df": None,
        "selected_date": None,
        "regime_result_dict": None,
        "training_data_window": None,
        "regime_history_series": None,
        "min_pos_pct": 0.01,
        "max_pos_pct": 0.10,
        # Effective bounds actually applied by the last curation run (may
        # differ from the nominal min/max_pos_pct above when num_positions
        "min_pos_pct_eff": 0.01,
        "max_pos_pct_eff": 0.10,
        "selected_universe": None,
        "selected_index": None,
        # Frozen (universe, index, regime, mode, anchor_date) the CURRENT
        # portfolio was curated under — see _intel_context()'s docstring.
        "run_context": None,
        "debug_info": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# Every session key _run_analysis writes. A run that does not complete puts
# these back as they were (see main()), so the pages never mix two runs.
_RUN_STATE_KEYS = (
    "portfolio", "run_context", "current_df", "regime_result_dict", "suggested_mix",
    "training_data_window", "regime_history_series", "min_pos_pct_eff",
    "max_pos_pct_eff", "debug_info",
)


def _run_label(date_value, style, universe, index) -> str:
    """'01 Jun 2026 · Equal Weight · Index · NIFTY 50' — how a run is named in a notice."""
    _d = (date_value.strftime("%d %b %Y") if isinstance(date_value, (date, datetime))
          else str(date_value or "—"))
    _u = f"{universe} · {index}" if index else str(universe or "—")
    return f"{_d} · {style or '—'} · {_u}"


# ══════════════════════════════════════════════════════════════════════════════
# CACHED DATA FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

# Counts how many times the cached fetch below actually EXECUTED. Streamlit
# exposes no hit/miss signal, and inferring one from elapsed time is a guess; a
# caller that reads this counter either side of the call knows for certain
# whether it paid for a download or reused a cached panel. That distinction
# is the difference between a 12-second step and a 12-millisecond one, and the
# terminal should say which happened rather than leave it to be inferred.
_PANEL_FETCHES = {"n": 0}


def _panel_fetch_count() -> int:
    """How many historical-panel downloads this script run has made.

    The counter is module state, so it restarts with every script run; the
    cache it watches does not — st.cache_data entries live for the hour and are
    shared across sessions in this process.
    """
    return _PANEL_FETCHES["n"]


def _log_recovery(step, previous) -> None:
    """Report a re-fetch on the step that triggered it.

    `metrics.data_recovery` holds the LAST report, and a run fetches two panels
    (regime and estimation), so identity against the report seen before the call
    is what says whether THIS step re-fetched anything.
    """
    report = getattr(get_metrics(), "data_recovery", None) or {}
    if report is previous or not report.get("missing"):
        return
    step.item("Missing from batch", ", ".join(report["missing"]))
    if report.get("recovered"):
        step.item("Recovered on re-fetch", ", ".join(report["recovered"]))
    if report.get("failed"):
        step.note(f"{len(report['failed'])} symbol(s) still unavailable and dropped "
                  f"from the universe: {', '.join(report['failed'])}")
    if report.get("skipped_reason"):
        step.note(f"second pass skipped ({report['skipped_reason']})")


def _symbols_from_key(symbols_key: str) -> List[str]:
    """The symbols a cache key names: ``UNIVERSE:<name>|<index>``, else the default universe.

    Raises when the key resolves to nothing; the caller decides what that
    costs. A Custom List key carries a third part, ``|sha1:<digest>`` of its
    symbols (_custom_list_digest): it exists only to key the cache, and is
    ignored here.
    """
    if symbols_key.startswith("UNIVERSE:"):
        universe_name, index = (symbols_key.replace("UNIVERSE:", "", 1).split("|") + ["None"])[:2]
        index = index if index != "None" else None
        symbols_list, _ = resolve_universe(universe_name, index)
    else:
        symbols_list = get_default_universe()
    if not symbols_list:
        raise ValueError("No symbols found in the selected universe.")
    return list(symbols_list)


@st.cache_data(ttl=3600, show_spinner=False)
def _load_historical_data(end_date: datetime, lookback_files: int, symbols_key: str) -> List[Tuple[datetime, pd.DataFrame]]:
    """Fetch and cache historical indicator snapshots from yfinance.

    Snapshots carry the indicator columns of backdata.COLUMN_ORDER. This
    docstring is part of the cache key — st.cache_data hashes the function's
    source — so editing it retires any panel cached before a schema change
    rather than serving it for the rest of the TTL.
    """
    _PANEL_FETCHES["n"] += 1
    # Announced here rather than by the caller: reaching this line IS the cache
    # miss, and saying so before the download starts puts the explanation above
    # the work instead of after it.
    log.detail(f"cache MISS — fetching the {lookback_files}-day panel from yfinance")
    try:
        symbols_list = _symbols_from_key(symbols_key)
    except Exception as e:
        log.error(f"Universe resolution failed inside the panel fetch: {e}")
        st.error(f"Error resolving universe: {e}")
        return []
    
    try:
        return generate_historical_data(
            symbols_to_process=symbols_list,
            start_date=end_date - timedelta(days=int((lookback_files + MAX_INDICATOR_PERIOD) * 1.5) + 30),
            end_date=end_date,
        )
    except Exception as e:
        # Logged as well as surfaced: the browser message disappears on the next
        # rerun, and this is the failure a terminal trace most needs to retain.
        log.error(f"Data fetch failed ({type(e).__name__}): {e}")
        st.error(f"Data fetch failed: {e}")
        return []


def _custom_list_digest(symbols: List[str]) -> str:
    """A stable digest of an uploaded symbol list, for the cache keys.

    ``UNIVERSE:Custom List|<index>`` names no symbols — resolve_universe reads
    them from session state — so two uploads could share a key and the cached
    panel of the first be served for the second. The sha1 of the sorted
    symbols makes the key the list itself.
    """
    import hashlib
    return hashlib.sha1(",".join(sorted(str(x) for x in symbols)).encode()).hexdigest()[:16]


# Single LOOKBACK used by both the regime detection cache and the main-flow
# fetch — so the regime card, the Phase 2 curation, and the Regime Score
# History chart all reason about the same historical panel.
_REGIME_LOOKBACK_FILES = 100

# Estimation panel used ONLY by Phase 1.5 calibration — sized from the
# statistics, not from the display. The paired beats-default gate needs
# MIN_PAIRED_VAL_DATES (=8) non-overlapping validation dates at horizon 10
# under a 50/50 split, i.e. >= intelligence.min_calibration_dates() = 142
# usable dates INSIDE the target regime family. The regime family typically
# covers only a fraction of any trailing window, so the window must be a
# multiple of that: at a ~40% family share, 142 / 0.4 + horizon ≈ 365 → 375.
# The download window that sets (with the indicator warm-up) returns ~400
# sessions (~19 months) of snapshots. The 100-day _REGIME_LOOKBACK_FILES panel was
# structurally incapable of EVER calibrating: 90 harvest dates → 45
# validation dates → at most 5 non-overlapping paired dates < 8, so every
# run failed the gate before a single Optuna trial ran. Kept separate from
# _REGIME_LOOKBACK_FILES so the regime card / chart / curation stay on the
# fast 100-day panel; this longer panel is fetched (and cached for the hour,
# shared across sessions) only when a run actually needs it.
_CALIBRATION_LOOKBACK_FILES = 375

# The earliest analysis date the rail offers. Wide on purpose: the Dow and the
# older NSE listings carry yfinance history from before it, and a date earlier
# than a universe's own history fails its run with a message rather than
# building anything. The estimation panel reaches ~19 months before the date.
_EARLIEST_ANALYSIS_DATE = date(2000, 1, 1)

# Portfolio styles, derived from nco.METHOD_SPECS rather than hardcoded here.
# Every style travels the identical pipeline — same eligibility filter, same
# clustering diagnostics, same risk decomposition — so any difference on screen
# is the allocator and nothing else.
#
# Built from the registry so adding or retiring a style is a one-line change in
# nco.py. The previous hardcoded dict had to be kept in sync with six other
# `curation == "EQUAL"` checks scattered through this file; those are now all
# registry lookups.
NCO_STYLES = {str(METHOD_SPECS[k]["label"]): k for k in METHOD_ORDER}
STYLE_LABELS = list(NCO_STYLES.keys())

# The eight regime factors, in the order they are read: registry key, display
# name, and the key holding that factor's own verdict ("STRONG_UPTREND",
# "EXPANSION", …). Shared by the Regime tab and the run log so the terminal
# trace and the screen cannot drift into naming or ordering the same eight
# factors differently.
REGIME_FACTOR_ORDER = [
    ("momentum", "Momentum", "strength"),
    ("trend", "Trend", "quality"),
    ("breadth", "Breadth", "quality"),
    ("velocity", "Velocity", "acceleration"),
    ("extremes", "Extremes", "type"),
    ("volatility", "Volatility", "regime"),
    ("acceptance", "Acceptance", "state"),
    ("correlation", "Correlation", "regime"),
]


def num(value) -> Optional[float]:
    """A finite float, or None — NaN and non-numeric both read as 'no value'.

    The allocator now emits NaN wherever a figure is genuinely undefined (a
    holding with no covariance estimate, a book with no estimable covariance at
    all). Formatting those straight into an f-string prints "nan%", which reads
    as a broken number rather than an absent one, so every display path funnels
    through here and renders an em dash instead.
    """
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def style_spec(ctx_or_method) -> dict:
    """Registry record for a run context, a method code, or a style label."""
    if isinstance(ctx_or_method, dict):
        key = ctx_or_method.get("curation", "EQUAL")
    else:
        key = ctx_or_method
    key = NCO_STYLES.get(str(key), str(key))
    return method_spec(key)


@st.cache_data(ttl=3600, show_spinner=False)
def _detect_regime_cached(end_date: datetime, symbols_key: str) -> Dict:
    """Detect market regime from the SAME cached panel the main flow uses.

    Reads `_load_historical_data(end_date, _REGIME_LOOKBACK_FILES, symbols_key)`
    so the trailing 10 days the detector consumes are identical to the trailing
    10 days the Regime Score History chart's last bucket consumes. This makes
    the sidebar card, the result page's regime banner, and the chart's last
    bar three views of the SAME computation on the SAME data.
    """
    try:
        hist = _load_historical_data(end_date, _REGIME_LOOKBACK_FILES, symbols_key)
    except Exception as e:
        return {
            "regime": "UNKNOWN",
            "mix_name": "Chop/Consolidate Mix",
            "confidence": 0.30,
            "composite_score": 0.0,
            "explanation": f"Data fetch error: {e}",
            "color": "#6b7280",
            "icon": "help-circle",
            "description": "",
        }

    if not hist or len(hist) < 5:
        return {
            "regime": "UNKNOWN",
            "mix_name": "Chop/Consolidate Mix",
            "confidence": 0.30,
            "composite_score": 0.0,
            "explanation": "Insufficient data for regime classification.",
            "color": REGIME_COLORS["UNKNOWN"],
            "icon": "help-circle",
            "description": "",
        }

    try:
        result = MarketRegimeDetector().detect(hist, analysis_date=end_date)
        return result.to_dict()
    except Exception as e:
        return {
            "regime": "UNKNOWN",
            "mix_name": "Chop/Consolidate Mix",
            "confidence": 0.30,
            "composite_score": 0.0,
            "explanation": f"Regime detection error: {e}",
            "color": "#6b7280",
            "icon": "help-circle",
            "description": "",
        }




# ══════════════════════════════════════════════════════════════════════════════
# TAB RENDERERS
# ══════════════════════════════════════════════════════════════════════════════













def _render_header() -> None:
    """Render the main masthead header."""
    # The style list is read from the registry, so the masthead names every
    # selectable style and cannot fall behind METHOD_ORDER.
    render_header(
        title=f"{PRODUCT_NAME}",
        tagline="Portfolio Curation · "
                + " · ".join(str(METHOD_SPECS[k]["label" if k == "EQUAL" else "short"])
                             for k in METHOD_ORDER)
                + " · Live NSE Data"
    )


#: The landing page's three segments, as data: Engines, Inputs & Scope, Run Outputs, in the
#: order Arthagati reads them. Plain words first; a method's name only where it helps.
_ENGINES = (
    ("Portfolio", "The allocator · four styles",
     "Builds the book in one of four ways: equal weights, an equal share of the risk for "
     "every holding, risk balanced across groups of holdings that move together, or the "
     "holdings trending least. The first three predict nothing and spread risk; Trend "
     "Reversal ranks names, on the long-run rebound of the weakest trends.",
     (("Weighting", "Equal · equal risk · grouped · reversal"),
      ("Groups", "Holdings that move together"),
      ("Aim", "Spread risk · one style ranks"))),
    ("Regime", "The market · context",
     "Scores the market on eight measured factors, from momentum and trend to breadth and "
     "volatility, and tracks how that reading has shifted over recent weeks. It is context "
     "for reading the book: it never changes a weight.",
     (("Factors", "Eight, fixed weights"),
      ("Reads", "Market regime and confidence"),
      ("History", "How it has shifted"))),
    ("Risk Structure", "The book · from the inside",
     "Shows the book from the inside: the groups of holdings that move together, and each "
     "holding's share of the risk set against its share of the money, so a holding that "
     "carries far more risk than capital stands out.",
     (("Groups", "Found from how prices move"),
      ("Per holding", "Risk share against capital"),
      ("Compared with", "The equal-weight book"))),
)

_OUTPUTS = (
    ("A curated book", "Holdings, units and value, with the rule that set each weight and the "
                       "cap that limited it."),
    ("Its risk structure", "Each holding's share of the risk beside its share of the money, and "
                           "the groups the allocator worked with."),
    ("A fair comparison", "The same holdings at equal weights, so the effect of the weighting "
                          "choice can be seen on its own."),
    ("Every constraint named", "What was left out, what could not be estimated, and which limit "
                               "actually bound the book, on the page rather than in a log."),
)


def _render_landing_page() -> None:
    """Cold start: the claim, then Engines, Inputs & Scope and Run Outputs (Arthagati's three).

    The claim says what the product does: it measures how the holdings move together and puts
    each holding's share of risk next to its share of capital. The non-forecasting thesis is
    the Portfolio panel's, not the opening line's.
    """
    st.markdown(
        """<div class="lede">
  <div class="lede-claim">The system curates a book by measuring how its holdings move
    together, then shows what each one contributes to risk against what it costs
    in capital.</div>
  <div class="lede-cta">Pick a date, a universe and a style in the rail, then
    <strong>Run Analysis</strong>.</div>
</div>""",
        unsafe_allow_html=True,
    )
    render_section_header(
        "Engines",
        "How a book is built, the market it is built in, and what the allocation looks like "
        "from the inside.",
        icon="cpu",
    )
    render_system_grid(_ENGINES)
    render_section_header(
        "Inputs & Scope",
        "The limits every run works within, set before anything is computed.",
        icon="database",
    )
    render_kpi_strip(
        [
            {"label": "Portfolio Styles", "value": str(len(STYLE_LABELS)),
             "subtext": "Equal weight, equal risk contribution, hierarchical risk parity and "
                        "trend reversal, each built through the same steps"},
            {"label": "History Used", "value": f"{_CALIBRATION_LOOKBACK_FILES}d",
             "subtext": "Days of prices behind the risk estimates; a holding needs "
                        f"{MIN_COVERAGE:.0%} of them to be estimated"},
            {"label": "Position Cap", "value": "10%",
             "subtext": "The most any one holding may take, relaxed only when the book could "
                        "not otherwise be fully invested"},
        ],
        max_cols=3,
        key="landing-coverage",   # key is CSS-visible (st-key-kpi-*); name is not
    )
    render_section_header(
        "Run Outputs",
        "Four things land on screen when a run finishes, each with what bounded it.",
        icon="target",
    )
    render_outcome_grid(_OUTPUTS)


def _book_notices(portfolio: pd.DataFrame, ctx: dict) -> "list[dict]":
    """Data-quality notices for the rail under the command bar.

    Everything the reader would otherwise have to infer from a blank cell or a
    short table. These used to be scattered as captions inside whichever tab
    happened to show the affected number, which meant a book built on 28 of 30
    names looked complete until you reached the System tab.
    """
    at = portfolio.attrs if hasattr(portfolio, "attrs") else {}
    spec = style_spec(ctx)
    out: "list[dict]" = []

    # WHICH BOOK THIS IS. Every page reads the last run that completed, never
    # the rail, so the rail can say one thing while the page shows another — a
    # book curated today, with a past date in the rail, reads on Performance as
    # "no forward history". Said first, because every figure below depends on it.
    _book_label = html_module.escape(_run_label(
        ctx.get("anchor_date"), ctx.get("investment_style"),
        ctx.get("universe"), ctx.get("selected_index")))
    _failed = st.session_state.get("run_incomplete")
    if _failed:
        out.append({
            "kind": "warning",
            "title": "The last run did not complete",
            "body": (f"{html_module.escape(_run_label(_failed.get('anchor_date'), _failed.get('investment_style'), _failed.get('universe'), _failed.get('selected_index')))}"
                     " stopped before it built a book; its error was shown when it ran. "
                     f"Every page still shows the previous book — {_book_label}."),
        })
    else:
        _rail = {
            "Date": (ctx.get("anchor_date"), st.session_state.get("selected_date")),
            "Style": (ctx.get("investment_style"), st.session_state.get("selected_style")),
            "Universe": ((ctx.get("universe"), ctx.get("selected_index")),
                         (st.session_state.get("selected_universe"),
                          st.session_state.get("selected_index"))),
            "Capital": (num(ctx.get("capital")), num(st.session_state.get("capital"))),
            "Positions": (ctx.get("num_positions"), st.session_state.get("selected_positions")),
        }
        # A rail value that is not set (a session from before these keys) is not a change.
        _changed = [k for k, (was, now) in _rail.items()
                    if now not in (None, (None, None)) and was is not None and was != now]
        if _changed:
            def _show(key, value):
                if key == "Date" and isinstance(value, (date, datetime)):
                    return value.strftime("%d %b %Y")
                if key == "Universe":
                    return " · ".join(str(x) for x in value if x)
                if key == "Capital":
                    return f"₹{value:,.0f}"
                return str(value)
            out.append({
                "kind": "warning",
                "title": "The rail has changed since this book was curated",
                "body": (f"This book is {_book_label}. The rail now differs in "
                         + "; ".join(f"{k.lower()} ({html_module.escape(_show(k, _rail[k][0]))} → "
                                     f"{html_module.escape(_show(k, _rail[k][1]))})"
                                     for k in _changed)
                         + ". Press Run Analysis to curate that one — until then every page "
                           "shows this book."),
            })

    cov_req = num(at.get("nco_coverage_required")) or 0.8
    uncovered = int(at.get("nco_positions_uncovered", 0) or 0)
    if uncovered:
        rc_cov = num(at.get("nco_rc_coverage"))
        out.append({
            "kind": "info",
            "title": f"{uncovered} holding(s) carry no covariance estimate",
            "body": f"Held at their full weight — {spec['label']} needs no estimate to size "
                    f"them — but every risk figure on this page is computed without them"
                    + (f", over {rc_cov:.0%} of book weight." if rc_cov is not None else "."),
        })
    excluded = at.get("nco_universe_excluded") or {}
    if excluded:
        out.append({
            "kind": "info",
            "title": f"{len(excluded)} symbol(s) excluded from the book",
            "body": f"Below {cov_req:.0%} of the estimation window, so this style has no "
                    f"weight to give them: {', '.join(sorted(excluded))}.",
        })
    degenerate = at.get("nco_degenerate") or {}
    if degenerate:
        out.append({
            "kind": "info",
            "title": f"{len(degenerate)} symbol(s) with a frozen or near-riskless return series",
            "body": ("At least half their returns are exactly zero, or their variance is under 1% of "
                     "the universe's median (frozen data, or a cash-like asset an inverse-variance "
                     "allocator would pile into), so no covariance is estimated for them" + (" and this style has no weight to give "
                     "them" if at.get("nco_needs_covariance", True) else "; they are held, without risk "
                     "figures") + f": {', '.join(sorted(degenerate))}."),
        })
    if not at.get("nco_cov_estimable", True):
        out.append({
            "kind": "warning",
            "title": "No covariance was estimable for this window",
            "body": "The book is unaffected — this style reads no covariance — but the "
                    "cluster, risk and correlation diagnostics are unavailable.",
        })
    # Rows whose weight buys less than one share at this capital: held at 0 units.
    # Any style can produce them, and the book reads complete until you look at
    # the Units column, so they are named here.
    _unf = unfunded_symbols(at)
    if _unf:
        _cap = num(ctx.get("capital"))
        out.append({
            "kind": "warning",
            "title": f"{len(_unf)} holding(s) below one share at this capital",
            "body": (", ".join(_unf)
                     + (" — its weight buys" if len(_unf) == 1 else " — each weight buys")
                     + " less than one share"
                     + (f" at ₹{_cap:,.0f}" if _cap is not None else "")
                     + (", so it holds 0 units: Broker Sync writes no quantity for it, and "
                        "any quantity already in the template is left as it was."
                        if len(_unf) == 1 else
                        ", so they hold 0 units: Broker Sync writes no quantity for them, and "
                        "any quantity already in the template is left as it was.")
                     + " Raise capital or lower positions."),
        })
    # ONE EVENT, ONE NOTICE.
    #
    # A symbol the data source cannot deliver is dropped from the universe
    # before the allocator ever sees it, so a failed re-fetch and a book that
    # came up short are frequently the SAME event reported twice. The rail was
    # stacking "the eligible universe ran out" directly above "1 symbol(s)
    # unavailable from the data source" and leaving the reader to infer a
    # causal link the code already knows — two warnings for one problem, which
    # reads as two problems. Where they coincide, the shortfall notice names
    # the cause and the second notice stands down.
    recovery = getattr(get_metrics(), "data_recovery", None) or {}
    failed = [str(s) for s in (recovery.get("failed") or [])]
    short = int(at.get("nco_positions_short", 0) or 0)
    short_from_universe = at.get("nco_short_cause") == "universe"
    caused_by_fetch = bool(short and short_from_universe and failed)

    if short:
        if caused_by_fetch:
            # Say "matches exactly" only when it does. A universe short by five
            # with one failed fetch is a contribution, not the whole story, and
            # claiming otherwise would be a worse error than the split notice.
            _lead = ("The eligible universe ran out, and the shortfall is exactly the "
                     "symbol(s) the data source could not deliver"
                     if len(failed) == short else
                     "The eligible universe ran out, and the data source contributed to it")
            _body = (f"{_lead}: {', '.join(sorted(failed))} — dropped before allocation "
                     f"after a dedicated re-fetch also failed.")
        elif short_from_universe:
            _body = "The eligible universe ran out."
        elif at.get("nco_short_cause") == "trend_side":
            _body = ("Trend Reversal holds only the names trending below the universe's average, "
                     "and fewer than the positions asked for are below it.")
        else:
            _body = "The allocator zeroed the remaining names."
        out.append({
            "kind": "warning",
            "title": f"{short} position(s) short of the request",
            "body": _body,
        })
    cap_eff = num(at.get("max_pos_pct_eff"))
    cap_nom = num(st.session_state.get("max_pos_pct"))
    if cap_eff is not None and cap_nom is not None and abs(cap_eff - cap_nom) > 1e-9:
        out.append({
            "kind": "info",
            "title": f"Position cap relaxed to {cap_eff:.0%}",
            "body": f"A {cap_nom:.0%} cap and full allocation are not simultaneously "
                    f"satisfiable at this position count.",
        })
    if failed and not caused_by_fetch:
        # Reached when the drop did not cause the shortfall — either the book is
        # complete, or it is short for an unrelated reason the notice above
        # already names. Only the first of those may claim a full position
        # count, so the closing sentence is gated on the count and not on the
        # branch: a book short because the allocator zeroed names is still short
        # while this fires.
        out.append({
            "kind": "info" if not short else "warning",
            "title": f"{len(failed)} symbol(s) unavailable from the data source",
            "body": f"Dropped from the universe after a dedicated re-fetch: "
                    f"{', '.join(sorted(failed))}."
                    + (" The book still reached its full position count, so nothing "
                       "was lost but the choice." if not short else
                       " The universe was that much smaller before the allocator "
                       "ran, though it is not what the book came up short on."),
        })
    return out


#: Every page: (group, title, icon, url path). One table for both navigations: the app
#: registers its pages on every run, hidden before a book exists, so the same addresses always
#: resolve. Grouped by what a reader is asking (see _render_results).
PAGES = (
    ("The Book", "Holdings", ":material/inventory_2:", "_page_holdings"),
    ("The Book", "Performance", ":material/show_chart:", "_page_performance"),
    ("Context", "Regime", ":material/explore:", "_page_regime"),
    ("System", "Broker Sync", ":material/sync_alt:", "_page_broker"),
    ("System", "Configuration", ":material/tune:", "_page_system"),
)


def _hidden_pages(render) -> None:
    """Register every page, hidden, each drawing ``render`` (the landing page).

    Before a run there is nothing for the pages to show, and the app used to draw the landing
    page without registering them at all. A session that starts on a page's address, or
    restarts under an open one (Streamlit Cloud reboots the app on every push to main, and
    wakes a sleeping one the same way), then held links to pages it had never registered: the
    landing page showed, and every link in the rail did nothing until the next run. Registered
    and hidden, every address resolves, the stale links go, and the page the reader was on
    comes back after a run.
    """
    def page() -> None:
        render()
        _render_footer()

    st.navigation([st.Page(page, title=title, icon=icon, url_path=path, default=(i == 0))
                   for i, (_, title, icon, path) in enumerate(PAGES)], position="hidden").run()


def _render_results(display_capital: float):
    """Render results page with portfolio, regime, and system tabs."""
    portfolio = st.session_state.portfolio
    if portfolio.empty or "value" not in portfolio.columns:
        render_empty_state(
            "No holdings in the curated book",
            "The allocator returned a frame with no priced rows. Adjust the universe, "
            "the date or the position count and run again.",
            action_label="Run Analysis in the rail",
        )
        return

    current_df = st.session_state.current_df
    regime_d = st.session_state.regime_result_dict or {}
    training_window = st.session_state.get("training_data_window", [])
    _ctx = st.session_state.get("run_context") or {}
    _at: Dict[Any, Any] = portfolio.attrs if hasattr(portfolio, "attrs") else {}
    _spec = style_spec(_ctx)
    _vol = num(_at.get("nco_port_vol_ann"))

    total_value = portfolio["value"].sum()
    cash_remaining = display_capital - total_value

    def _chrome() -> None:
        """The chrome every page opens with: tape, command bar, notices, KPIs.

        Reading order is identity → value → trust: what was curated, what it is
        worth, and whether the data behind that is current. The tape sits above
        it because a tape is the one thing on screen that is about the market
        rather than about this book, and the notice rail hangs below so a
        data-quality caveat is never further than one page from the number it
        qualifies.

        The KPI strip closes the block and is part of it, not part of any one
        page. These five numbers describe the BOOK, and the book does not
        change when you move between its holdings, its performance and the
        regime it was curated into — so a reader should not have to navigate
        back to a particular page to see them. They were on Holdings alone,
        which made that page the only one that could answer "how much is
        deployed" and left every other page describing a book whose size was
        off-screen.
        """
        render_ticker(current_df)
        render_top_bar(
            target=f"{_ctx.get('universe', '—')}"
                   + (f" · {_ctx['selected_index']}" if _ctx.get("selected_index") else ""),
            price=float(total_value),
            change_pct=None,
            status_label=_spec["short"],
            status_tone="accent",
            meta_items=[
                ("Anchor", str(_ctx.get("anchor_date", "—"))),
                ("Regime", str(regime_d.get("regime", "—")).replace("_", " ")),
                ("Holdings", str(len(portfolio))),
            ],
        )
        render_notice_rail(_book_notices(portfolio, _ctx))
        render_kpi_strip(_kpis, max_cols=5, key="book-kpi")

    # Cash health, read in the direction the system actually works in: this is a
    # capital-DEPLOYMENT engine, so leftover cash is the defect and a fully
    # invested book is the goal. The thresholds were previously inverted
    # (<5% = danger), which painted the correct outcome red on every single run
    # — integer-lot flooring in the curation leaves ~0.5-2%
    # residual by construction, so "danger" was unreachable-by-design to avoid
    # and "success" required leaving >=15% of the book uninvested.
    cash_pct = (cash_remaining / display_capital * 100) if display_capital > 0 else 0
    cash_color = "success" if cash_pct < 5 else ("info" if cash_pct < 15 else ("warning" if cash_pct < 30 else "danger"))

    # Risk concentration: the share of portfolio variance carried by the single
    # heaviest contributor, against the 1/N share it would carry if risk were
    # perfectly balanced. This is the headline number for a risk-based book —
    # it says in one figure whether the allocator actually spread the risk or
    # merely spread the capital.
    _rc = pd.to_numeric(portfolio.get("risk_contribution", pd.Series(dtype=float)),
                        errors="coerce").dropna()
    _n_pos = max(len(portfolio), 1)
    _eq_rc = 1.0 / _n_pos
    _top_rc = float(_rc.max()) if len(_rc) else float("nan")
    _rc_ratio = (_top_rc / _eq_rc) if (len(_rc) and _eq_rc > 0) else float("nan")
    # 1.0x is perfect balance; below ~1.5x is well spread, above ~3x means one
    # holding dominates the book's variance.
    _rc_color = ("info" if not np.isfinite(_rc_ratio) else
                 "success" if _rc_ratio < 1.5 else
                 "warning" if _rc_ratio < 3.0 else "danger")

    _kpis = [
        {"label": "Deployed", "value": f"₹{total_value:,.0f}",
         "subtext": f"{total_value / display_capital * 100:.0f}% of capital",
         "color_class": "info"},
        {"label": "Cash", "value": f"₹{cash_remaining:,.0f}",
         "subtext": f"{cash_pct:.1f}% remaining", "color_class": cash_color},
        {"label": "Positions", "value": str(len(portfolio)),
         "subtext": f"of {_at.get('nco_positions_requested', len(portfolio))} requested",
         "color_class": "warning" if _at.get("nco_positions_short") else "neutral"},
        {"label": "Ex-ante Volatility",
         "value": f"{_vol:.2%}" if _vol is not None else "—",
         "subtext": "Annualised, from the covariance",
         "color_class": "neutral",
         "tooltip": "The volatility the covariance implies for this book. "
                    "It is what the allocator targets — not a return forecast."},
        {"label": "Risk Concentration",
         "value": f"{_rc_ratio:.2f}x" if np.isfinite(_rc_ratio) else "—",
         "subtext": "Top holding vs equal risk share", "color_class": _rc_color,
         "tooltip": "1.00x is perfect balance. Above 3x, one holding carries "
                    "the book's variance whatever the capital says."},
    ]

    # ── Error boundary ────────────────────────────────────────────────────
    # One page failing must not take the shell down with it: the command bar,
    # the rail and every other page stay reachable, and the failure is stated
    # where the content would have been.
    def _safe_render(name: str, render_fn) -> None:
        try:
            render_fn()
        except Exception as e:                              # noqa: BLE001
            render_warning_box(
                title=f"Error in {name}",
                content=f"{type(e).__name__}: {e}",
            )

    # ── App shell — one real page per analytical surface ──────────────────
    # Every page below is a THIN wrapper: none recompute anything, they only
    # call the same render functions with the same arguments the tab bar used
    # to call. This is a presentation-layer restructure, not a change to what
    # gets computed or when.
    def _page_holdings() -> None:
        """Holdings — scan first, then read, then the book itself.

        There is no separate overview page. One existed and it was a landing
        strip in front of the only thing it described: five numbers about a
        book you then had to click through to see. Those numbers are now part
        of the chrome on every page, and this one opens straight onto the book.
        """
        _chrome()
        _safe_render("Holdings", lambda: render_portfolio_tab(
            portfolio, current_df, display_capital))

    def _page_performance() -> None:
        _chrome()
        _safe_render("Performance", lambda: render_analytics_tab(portfolio))

    def _page_regime() -> None:
        _chrome()
        _safe_render("Regime", lambda: render_regime_tab(
            regime_d, st.session_state.get("regime_history_series", []), training_window))

    def _page_broker() -> None:
        _chrome()
        _safe_render("Broker Sync", lambda: render_broker_sync_tab(portfolio))

    def _page_system() -> None:
        _chrome()
        _safe_render("Configuration", lambda: render_system_tab(training_window))

    # Grouped by what a reader is asking. THE BOOK is what was curated; CONTEXT
    # is the market it was curated into, which nothing downstream depends on;
    # SYSTEM is how it was produced and what to do with it next.
    render_page = {"Holdings": _page_holdings, "Performance": _page_performance, "Regime": _page_regime,
                   "Broker Sync": _page_broker, "Configuration": _page_system}
    pages: dict = {}
    for i, (group, title, icon, path) in enumerate(PAGES):
        pages.setdefault(group, []).append(
            st.Page(render_page[title], title=title, icon=icon, url_path=path, default=(i == 0)))
    st.navigation(pages, position="sidebar").run()
    _render_footer()


def _run_analysis(
    selected_date: datetime,
    investment_style: str,
    capital: float,
    num_positions: int,
    selected_date_display: date,
    symbols_key: str,
    universe: str,
    index: str,
) -> bool:
    """Execute the 2-phase analysis pipeline.

    True only when a book was curated. A failed step reports itself and ends the
    script run with st.stop(), which raises past the caller; an unexpected error
    is reported here and returns False. main() treats both alike.
    """
    metrics = get_metrics()
    metrics.phases, metrics.errors, metrics.warnings = {}, [], []
    # Cleared with the rest of the per-run state, or a cache-hit run would
    # re-report the previous run's re-fetch as its own.
    metrics.data_recovery = {}
    # Reset the run clock: the tracker is per-SESSION (see metrics.get_metrics),
    # so without this the summary's "Total Duration" reports time since the
    # session's first run, not this run's wall time.
    import time as _time
    metrics.start_time, metrics.end_time = _time.time(), 0.0
    st.session_state.debug_info = []
    st.session_state.regime_history_series = None

    # The header states the REQUEST. Everything after it is the WORK, as a
    # numbered sequence of steps — so the terminal reads as "this was asked for,
    # and here is each thing that was done to answer it, in order, with what it
    # produced and what it cost". Symbol count is deliberately NOT in the header:
    # at this point nothing has been resolved, and the universe step reports it.
    from logger_config import generate_run_id
    current_run_id = generate_run_id()  # Fresh ID for each analysis
    _universe_label = f"{universe} · {index}" if index else universe
    log.header(f"{PRODUCT_NAME} · Portfolio curation", VERSION, run_id=current_run_id)
    log.main_header("Request", {
        "Analysis Date": selected_date_display,
        "Universe": _universe_label,
        "Investment Style": investment_style,
        "Capital": f"₹{capital:,.0f}",
        "Positions Requested": num_positions,
        "Position Cap": f"{st.session_state.max_pos_pct*100:.0f}% per holding",
    })

    log.section("Data & Regime", phase="Phase 1/2")

    # Resolve the universe to get symbols
    #
    # Failure is reported on the step and acted on AFTER it closes: st.stop()
    # unwinds by raising, so calling it inside the block would end the step
    # without ever printing its outcome.
    _resolve_err: Optional[Exception] = None
    with log.task("Resolve universe", _universe_label) as _t:
        try:
            symbols_list, status_msg = resolve_universe(universe, index)
        except Exception as e:
            symbols_list, status_msg, _resolve_err = [], str(e), e
        if _resolve_err is not None:
            _t.fail(f"{type(_resolve_err).__name__}: {_resolve_err}")
        elif not symbols_list:
            _t.fail(status_msg or "no symbols returned")
        else:
            if status_msg:
                _t.item("Source", status_msg)
            _t.item("Members", ", ".join(symbols_list[:8])
                    + (f" … (+{len(symbols_list) - 8})" if len(symbols_list) > 8 else ""))
            _t.ok(f"{len(symbols_list)} symbols")
    if _resolve_err is not None:
        st.error(f"Error resolving universe: {_resolve_err}")
        st.stop()
    if not symbols_list:
        st.error(f"Could not load {index or universe}: {status_msg}")
        st.stop()

    try:
        # Custom styled progress container (matches Nishkarsh)
        progress_container = st.empty()

        # PHASE 1: DATA FETCHING
        #
        # Single progress bar contract: `progress_container` is the ONE
        # progress surface for the whole run. Every milestone below renders
        # into it with a STRICTLY NON-DECREASING percentage — the bands are
        # Phase 1 (Data & Regime) 0-20, Phase 1.5 (Intelligence) 20-35,
        # Phase 2 (Strategies & Curation) 35-100 — so the bar can never move
        # backwards regardless of which Phase 1.5 branch executes. Labels are
        # Title Case; subs carry the load-bearing datum for that milestone.
        progress_bar(progress_container, 2, "Fetching Market Data", f"yfinance · {len(symbols_list)} symbols · daily")
        metrics.start_phase("total_execution")
        # Must match _REGIME_LOOKBACK_FILES so the regime card / regime banner /
        # regime history chart / Phase 2 curation all share one cached panel.
        LOOKBACK_FILES = _REGIME_LOOKBACK_FILES

        metrics.start_phase("data_fetching")

        # Everything the fetch was ASKED for goes in before it runs, so a hung or
        # failed download still leaves the request on the record.
        _panel_start = selected_date - timedelta(
            days=int((LOOKBACK_FILES + MAX_INDICATOR_PERIOD) * 1.5) + 30)
        with log.task("Historical panel",
                      f"{LOOKBACK_FILES}-day lookback · {len(symbols_list)} symbols") as _t:
            _t.item("Anchor", selected_date.strftime("%Y-%m-%d"))
            _t.item("Download window",
                    f"{_panel_start:%Y-%m-%d} → {selected_date:%Y-%m-%d} · snapshots after "
                    f"{MAX_INDICATOR_PERIOD} warmup bars")
            _fetches_before = _panel_fetch_count()
            _rec_before = getattr(metrics, "data_recovery", None)
            all_hist = _load_historical_data(selected_date, LOOKBACK_FILES, symbols_key)
            if _panel_fetch_count() == _fetches_before:
                _t.detail("cache HIT — panel reused (cached for the hour, shared across sessions)")
            _log_recovery(_t, _rec_before)
            if not all_hist:
                _t.fail("no snapshots returned")
            else:
                _last_syms = {str(s) for s in all_hist[-1][1].get("symbol", [])}
                _t.item("Panel span",
                        f"{all_hist[0][0]:%Y-%m-%d} → {all_hist[-1][0]:%Y-%m-%d}")
                _t.item("Latest snapshot",
                        f"{len(_last_syms)} of {len(symbols_list)} symbols priced")
                if len(_last_syms) < len(symbols_list):
                    _t.note(f"{len(symbols_list) - len(_last_syms)} symbol(s) absent from the "
                            "latest snapshot — they cannot be sized or held")
                _t.ok(f"{len(all_hist)} trading days · {len(_last_syms)} symbols")
        if not all_hist:
            log.error("No historical data loaded — check the universe selection and date range.")
            st.error("No historical data loaded. Check universe selection and date range.")
            st.stop()

        metrics.end_phase("data_fetching", success=True, items=len(all_hist))
        metrics.days_count = len(all_hist)

        progress_bar(progress_container, 14, "Data Loaded", f"{len(all_hist)} days · {len(symbols_list)} symbols")

        # Regime detection — pass intelligence context so the 8 factor weights are
        # the learned ones (Intelligence mode) or the shared defaults (Standard).
        progress_bar(progress_container, 16, "Detecting Market Regime", "8-factor composite scoring")
        # Every factor is printed with the weight it carries into the composite,
        # so the headline regime can be checked against its own inputs instead of
        # being taken on trust.
        with log.task("Market regime", "8-factor fixed-weight composite") as _t:
            regime_result = _detect_regime_cached(selected_date, symbols_key)
            regime_name = regime_result.get("regime", "UNKNOWN")
            confidence = regime_result.get("confidence", 0.0)
            _factors = regime_result.get("factors") or {}
            for _fkey, _flabel, _fdesc_key in REGIME_FACTOR_ORDER:
                _fd = _factors.get(_fkey) or {}
                _t.item(f"{_flabel} ({FACTOR_WEIGHTS.get(_fkey, 0.0)*100:.0f}%)",
                        f"{float(_fd.get('score', 0.0)):+.2f}  "
                        f"{str(_fd.get(_fdesc_key, '—')).replace('_', ' ').lower()}")
            _t.item("Composite", f"{float(regime_result.get('composite_score', 0.0)):+.3f}")
            _t.item("Suggested mix", regime_result.get("mix_name", "—"))
            if regime_name == "UNKNOWN":
                _t.warn(f"UNKNOWN — {regime_result.get('explanation', 'no explanation given')}")
            else:
                _t.ok(f"{regime_name.replace('_', ' ')} · {confidence:.0%} confidence")

        st.session_state.regime_result_dict = regime_result
        st.session_state.suggested_mix = regime_result.get("mix_name", "Chop/Consolidate Mix")
        st.session_state.training_data_window = all_hist

        if len(all_hist) < 10:
            log.error(f"Insufficient training data: {len(all_hist)} trading days, 10 required. "
                      "Pick an earlier anchor date or a longer-listed universe.")
            st.error(f"Insufficient training data: {len(all_hist)} days (need ≥10).")
            metrics.end_phase("data_fetching", success=False, error_msg=f"Insufficient data: {len(all_hist)} days")
            st.stop()

        if not st.session_state.suggested_mix:
            log.error("Market regime could not be determined — no mix returned for this date.")
            st.error("Market regime could not be determined. Select a valid date.")
            metrics.end_phase("data_fetching", success=False, error_msg="Regime undetermined")
            st.stop()

        st.session_state.current_df = all_hist[-1][1] if all_hist else pd.DataFrame()

        progress_bar(
            progress_container, 20, "Phase 1 Complete",
            f"{regime_name.replace('_', ' ')} regime · {confidence:.0%} confidence",
        )

        # Regime history series — computed ONCE here (moved up from its old
        # position after Phase 2) so Phase 1.5 can condition calibration on
        # the regime actually in effect at each historical date (see
        # Cached in session_state so the Regime tab's chart reuses this exact
        # computation instead of recomputing it.
        with log.task("Regime history", "rolling 10-day windows, step 1") as _t:
            try:
                _regime_series_for_harvest = get_regime_history_series(all_hist, window_size=10, step=1)
            except Exception as _e:
                _regime_series_for_harvest = []
                _t.fail(f"{type(_e).__name__}: {_e}")
            else:
                _seq = [getattr(r, "regime", None) for r in _regime_series_for_harvest]
                _transitions = sum(1 for a, b in zip(_seq, _seq[1:]) if a != b)
                if not _seq:
                    _t.warn("no readings — the history chart will be empty")
                else:
                    _t.item("Span", f"{str(_seq[0]).replace('_', ' ')} → "
                                    f"{str(_seq[-1]).replace('_', ' ')}")
                    _t.ok(f"{len(_seq)} readings · {_transitions} regime transitions")
        st.session_state.regime_history_series = _regime_series_for_harvest

        # PHASE 2: CURATION
        #
        # Four styles, one pipeline. Equal Weight reads nothing; ERC and HRP
        # weight from the return covariance; Trend Reversal from Anumaan's trend tape. There is no conviction score, no
        # regime passport and no
        # strategy layer — all three were removed after measurement showed the
        # conviction blend had no cross-sectional predictive power on this
        # universe (IC ~0.00-0.04, sign unstable) and the 95-strategy library
        # was 97.2% self-correlated, an effective count of 1.03 independent
        # strategies out of 92.
        #
        # Grinold's Fundamental Law bounds excess return from FORECASTING at
        # IR = IC x sqrt(BR) x TC — about 1%/yr here (rho 0.517, ~1.9 effective
        # bets). It does not constrain Equal Weight, ERC or HRP, which forecast
        # nothing. See nco.py for the measured results.
        metrics.start_phase("curation")
        if investment_style in NCO_STYLES:
            _method = NCO_STYLES[investment_style]
            _spec = method_spec(_method)
            # The 40% milestone names what this method is actually doing. The old
            # copy said "Clustering Risk Structure" for every style, which was
            # wrong for all but one: only HRP derives its weights from the
            # cluster tree. Clustering still RUNS for all of them (the correlation
            # diagnostic is shown regardless), it just isn't the allocation step.
            _stage40 = {
                "EQUAL":  ("Measuring Risk Structure", "1/N · clustering for diagnostics only"),
                "ERC":    ("Solving Equal Risk Contribution", "cyclical coordinate descent"),
                "HRP":    ("Clustering Risk Structure", "correlation-distance hierarchy"),
                "REVERSAL": ("Reading Trend Tapes", "Anumaan T · 63/126/252 sessions in σ"),
            }.get(_method, ("Measuring Risk Structure", _spec["formula"]))
            progress_bar(progress_container, 40, _stage40[0],
                         f"{_spec['short']} · {_stage40[1]}")

            log.section("Curation", phase="Phase 2/2")

            # Prices are the one input EVERY style needs — a name without one
            # cannot be sized whatever the allocator decides — so what survives
            # this filter is reported before any weighting happens.
            with log.task("Price snapshot", f"{selected_date:%Y-%m-%d} close") as _t:
                _cur = st.session_state.current_df
                _prices = {
                    str(r["symbol"]): float(r["price"])
                    for _, r in _cur.iterrows()
                    if pd.notna(r.get("price")) and float(r.get("price") or 0) > 0
                }
                _unpriced = len(_cur) - len(_prices)
                if _unpriced > 0:
                    _t.note(f"{_unpriced} row(s) in the snapshot carry no usable price")
                if not _prices:
                    _t.fail("no priced symbols")
                else:
                    _t.ok(f"{len(_prices)} priced symbols of {len(symbols_list)} in the universe")

            _book = pd.DataFrame()
            _curation_error = None
            try:
                # Needs a deeper panel than the 126-day run window: a sample
                # covariance over ~30 assets estimated from 126 observations is
                # too ill-conditioned to cluster on. Reuses the same cache key
                # as the calibration panel, so it is free whenever that has
                # already been fetched.
                with log.task("Estimation panel",
                              f"covariance window · {_CALIBRATION_LOOKBACK_FILES}-day lookback, "
                              "~400 sessions") as _t:
                    _fetches_before = _panel_fetch_count()
                    _rec_before = getattr(metrics, "data_recovery", None)
                    _nco_hist = _load_historical_data(
                        selected_date, _CALIBRATION_LOOKBACK_FILES, symbols_key
                    ) or all_hist
                    if _panel_fetch_count() == _fetches_before:
                        _t.detail("cache HIT — panel reused (cached for the hour, shared across sessions)")
                    _log_recovery(_t, _rec_before)
                    if _nco_hist is all_hist:
                        _t.note("deep panel unavailable — falling back to the "
                                f"{LOOKBACK_FILES}-day regime panel")
                    _t.item("Panel span",
                            f"{_nco_hist[0][0]:%Y-%m-%d} → {_nco_hist[-1][0]:%Y-%m-%d}")
                    _t.ok(f"{len(_nco_hist)} trading days")

                _stage60 = ("Bisecting by Cluster Variance" if _method == "HRP"
                            else "Weighting the Weakest Trends" if _method == "REVERSAL"
                            else "Allocating Across Clusters" if _spec["uses_clusters"]
                            else "Balancing Risk Contributions" if _spec["rc_target"] == "equal"
                            else "Sizing Positions")
                progress_bar(progress_container, 60, _stage60,
                             f"{len(_prices)} symbols · {_spec['short']}")

                with log.task("Allocate", f"{_spec['label']} · {_spec['formula']}") as _t:
                    _t.item("Eligibility", "names with a trend reading (≥253 closes)"
                            if _method == "REVERSAL"
                            else "every priced symbol (reads no covariance)"
                            if not _spec.get("needs_covariance", True)
                            else f"names with ≥{MIN_COVERAGE:.0%} of the estimation window")
                    _t.item("Requested", f"{num_positions} positions · "
                                         f"cap {st.session_state.max_pos_pct*100:.0f}%")
                    _book = compute_nco_portfolio(
                        _nco_hist, _prices, capital, num_positions,
                        method=_method, max_pos_pct=st.session_state.max_pos_pct,
                    )
                    if _book.empty:
                        _t.fail("no book — see the reason below")
                    else:
                        _ba = _book.attrs
                        if _spec.get("needs_covariance", True):
                            # What the covariance was estimated on: T rows over n names, so a
                            # book estimated near T/n = 1 is visibly noise-bound, and what the
                            # estimation builder unpriced or left out (nco.build_returns_matrix).
                            _t.item("Estimation", f"T {_ba.get('nco_obs', 0)} rows · "
                                    f"T/n {_ba.get('nco_obs_per_asset', float('nan')):.2f}")
                            if _ba.get("nco_dead_quotes"):
                                _t.detail("dead quotes unpriced (≥ 10 repeated closes): " + ", ".join(
                                    f"{c.replace('.NS', '')} {n}" for c, n in _ba["nco_dead_quotes"].items()))
                            if _ba.get("nco_degenerate"):
                                _t.note("left out — frozen (≥ 50% zero returns) or near-riskless "
                                        "(< 1% of the median variance): " + ", ".join(
                                    f"{c.replace('.NS', '')} ({r:.1e}× median)"
                                    for c, r in _ba["nco_degenerate"].items()))
                        _t.ok(f"{len(_book)} positions from "
                              f"{_book.attrs.get('nco_universe', 0)} eligible names")

                progress_bar(progress_container, 80, "Applying Position Cap",
                             f"max {st.session_state.max_pos_pct*100:.0f}% · "
                             f"{len(_book)} positions")
            except Exception as _e:
                _curation_error = _e
                log.error(f"{_spec['short']} curation failed: {type(_e).__name__}: {_e}")
                _book = pd.DataFrame()

            if _book.empty:
                # Equal Weight cannot fail on a covariance it never reads, so it
                # must not be told it did: without an exception, the only way it
                # comes back empty is that nothing in the universe had a usable
                # price. With one, the exception IS the cause, whatever the style
                # reads, and the message names it rather than guessing.
                _needs_cov = bool(_spec.get("needs_covariance", True))
                log.error(
                    f"{_spec['label']} produced no portfolio — "
                    + (f"{type(_curation_error).__name__}: {_curation_error}"
                       if _curation_error is not None else
                       "the return covariance was not estimable over this universe and date"
                       if _needs_cov else
                       "no symbol returned a usable price")
                )
                st.error(
                    f"{investment_style} could not build a portfolio — curation raised "
                    f"{type(_curation_error).__name__}: {_curation_error}. The run log "
                    "carries the step it failed on."
                    if _curation_error is not None else
                    (f"{investment_style} could not build a portfolio — fewer than two names "
                     f"({_book.attrs.get('nco_n_est', 0)}) carry {MIN_COVERAGE:.0%} of the "
                     "estimation window with a usable return series, and a covariance needs at "
                     "least two. A universe with more long-listed names, or Equal Weight "
                     "(which reads no covariance), will build."
                     if int(_book.attrs.get('nco_n_est', 0) or 0) < 2 else
                     f"{investment_style} could not build a portfolio — the return "
                     f"covariance was not estimable: {_book.attrs.get('nco_obs', 0)} overlapping "
                     f"daily returns for {_book.attrs.get('nco_n_est', 0)} names with enough "
                     f"history, and it needs at least {MIN_OBS} rows and one per name. A larger "
                     "universe makes this worse; a smaller one, or Equal Weight (which "
                     "reads no covariance), will build.")
                    if _needs_cov else
                    f"{investment_style} could not build a portfolio — only "
                    f"{_book.attrs.get('nco_trend_names', 0)} name(s) have a trend reading, which "
                    f"needs {_book.attrs.get('nco_trend_warm', 253)} closes of history, and the "
                    "ranking needs at least two. A universe of longer-listed names, or another "
                    "style, will build."
                    if _book.attrs.get("nco_trend_names") is not None else
                    f"{investment_style} could not build a portfolio — no symbol in this "
                    "universe returned a usable price for the selected date. Check the "
                    "universe selection, or try another date."
                )
                metrics.end_phase("curation", success=False,
                                  error_msg=(f"{type(_curation_error).__name__}: {_curation_error}"
                                             if _curation_error is not None else
                                             "Covariance not estimable" if _needs_cov
                                             else "No priced symbols"))
                st.stop()

            st.session_state.portfolio = _book
            st.session_state.min_pos_pct_eff = _book.attrs.get("min_pos_pct_eff", 0.0)
            st.session_state.max_pos_pct_eff = _book.attrs.get(
                "max_pos_pct_eff", st.session_state.max_pos_pct)
            st.session_state.run_context = {
                "universe": universe, "selected_index": index,
                "regime_name": regime_name,
                "anchor_date": selected_date_display,
                "investment_style": investment_style,
                "capital": capital,
                "curation": _method,
                # Requested, not held: a covariance style can fill fewer when
                # the eligible universe runs out, and the style comparison
                # must quote what every book was ASKED for.
                "num_positions": num_positions,
            }

            _at = _book.attrs
            _disp = num(_at.get("nco_rc_dispersion"))
            _conc = num(_at.get("nco_rc_concentration"))
            _pvol = num(_at.get("nco_port_vol_ann"))
            _pcov = num(_at.get("nco_rc_coverage"))

            # What the allocator SAW: the panel it estimated on, the structure it
            # found in it, and whether it hit the target it exists to hit.
            with log.task("Risk structure",
                          f"{_spec['short']} · {_spec['family']}") as _t:
                _t.item("Estimation", f"{_at.get('nco_obs', 0)} daily observations · "
                                      f"{_at.get('nco_estimation_universe', 0)} symbols")
                # Name every symbol the coverage rule touched. A book built on 28
                # of 30 ETFs is correct when two of them listed this year, but it
                # must never be left to the reader to work that out — and under
                # Equal Weight those two names are HELD with no risk numbers,
                # which is a different fact and has to read differently.
                _excl = _at.get("nco_diagnostic_excluded") or {}
                _excl_from_book = bool(_at.get("nco_universe_excluded"))
                _t.item("Universe", f"{_at.get('nco_universe', 0)} allocated · "
                                    f"{_at.get('nco_estimation_universe', 0)} with a "
                                    "covariance estimate"
                        + (f" · {len(_excl)} below "
                           f"{_at.get('nco_coverage_required', 0.8):.0%} history "
                           + ("(excluded from the book)" if _excl_from_book
                              else "(held, no risk diagnostics)") if _excl else ""))
                for _sym, _d in sorted(_excl.items(), key=lambda kv: kv[1]["coverage"]):
                    _t.detail(f"{'excluded' if _excl_from_book else 'unestimated'} {_sym} · "
                              f"{_d['obs']}/{_d['window']} obs ({_d['coverage']:.0%})")
                _t.item("Clustering",
                        (f"{_at.get('nco_clusters', 0)} clusters "
                         f"(silhouette {_at.get('nco_silhouette', 0):.3f})"
                         if _at.get("nco_cov_estimable", True)
                         else "not estimable for this window")
                        + ("" if _spec["uses_clusters"] else " · diagnostic only"))
                if _at.get("nco_trend_names") is not None:
                    _t.item("Trend tape",
                            f"{_at['nco_trend_names']} names with a reading; the book holds those "
                            "trending furthest below the average (these drive the weights)")
                # Dispersion is the coefficient of variation of the risk
                # contributions: 0.00 is perfect equal-risk. "—" rather than
                # "nan" — a book whose holdings have no covariance estimate has
                # no dispersion, which is not the same as a dispersion of zero.
                _t.item("Risk balance",
                        (f"dispersion {_disp:.3f} " if _disp is not None else "dispersion — ")
                        + ("(target 0.00)" if _spec["rc_target"] == "equal" else "(not targeted)")
                        + (f" · concentration {_conc:.2f}x equal share"
                           if _conc is not None else " · concentration —"))
                # The ERC + momentum tilt's window.
                if _spec["uses_momentum"]:
                    _t.item("Momentum tilt",
                            f"{_at.get('nco_momentum_names', 0)} names scored "
                            f"({MOMENTUM_LOOKBACK}-{MOMENTUM_SKIP} window) · "
                            f"lambda {_at.get('nco_momentum_lambda', 0):.2f}"
                            + ("" if _at.get("nco_momentum_applied") else " · NOT APPLIED"))
                if not _at.get("nco_cov_estimable", True):
                    _t.warn("no estimable covariance — book built without risk diagnostics")
                else:
                    _t.ok("ex-ante volatility "
                          + (f"{_pvol:.2%}" if _pvol is not None else "—")
                          + (f" (over {_pcov:.0%} of book weight)"
                             if _pvol is not None and _pcov is not None
                             and _pcov < 0.999 else ""))

            # What the holder GETS: the same book expressed as capital, which is
            # the only form of it that can be executed.
            with log.task("Size positions",
                          f"₹{capital:,.0f} · integer lots") as _t:
                _deployed = float(pd.to_numeric(_book["value"], errors="coerce").fillna(0).sum())
                _cash = capital - _deployed
                _w = pd.to_numeric(_book["weightage_pct"], errors="coerce")
                _cap_eff = num(_at.get("max_pos_pct_eff")) or st.session_state.max_pos_pct
                _t.item("Position cap",
                        f"{_cap_eff*100:.1f}%"
                        + (" (relaxed from "
                           f"{st.session_state.max_pos_pct*100:.0f}% — infeasible at this "
                           "position count)"
                           if abs(_cap_eff - st.session_state.max_pos_pct) > 1e-9 else ""))
                if _at.get("nco_flat_by_cap"):
                    _t.note(f"at {len(_book)} positions the {_cap_eff*100:.0f}% cap holds every name at "
                            "exactly 1/N — the style chose which names, not their weights")
                _t.item("Weights", f"min {_w.min():.2f}% · max {_w.max():.2f}% · "
                                   f"equal share {100.0/len(_book):.2f}%")
                _t.item("Deployed", f"₹{_deployed:,.0f} ({_deployed/capital:.1%}) · "
                                    f"cash ₹{_cash:,.0f} ({_cash/capital:.1%})")
                _t.item("Largest", " · ".join(
                    f"{r['symbol']} {r['weightage_pct']:.1f}%"
                    for _, r in _book.head(5).iterrows()))
                # A row whose weight buys less than one share holds 0 units: in the
                # book, unfunded. Any style can produce one (a small weight on an
                # expensive name); Broker Sync already skips a 0-unit row.
                _unf = unfunded_symbols(_at)
                if _unf:
                    _t.note(f"{len(_unf)} holding(s) below one share at this capital — "
                            + ", ".join(_unf[:12])
                            + (f" … (+{len(_unf) - 12})" if len(_unf) > 12 else "")
                            + " — 0 units, left out of Broker Sync; raise capital or lower "
                              "positions")
                if _at.get("nco_positions_short"):
                    _t.warn(f"{len(_book)} of {num_positions} requested — "
                            + ("the eligible universe ran out"
                               if _at.get("nco_short_cause") == "universe"
                               else "only these trend below the universe's average"
                               if _at.get("nco_short_cause") == "trend_side"
                               else "the allocator zeroed the remaining names"))
                else:
                    _t.ok(f"{len(_book)} positions · {int(_book['units'].sum()):,} units"
                          + (f" · {len(_unf)} below one share" if _unf else ""))

            # ── The other styles' books, for the Analytics comparison ─────────
            # Curated from THIS run's inputs — the same panel, date, prices,
            # position count, capital and cap — so the one thing that differs
            # between this book and each of them is the style. Built here rather
            # than in the Analytics tab because the tab never sees the panel,
            # and frozen into run_context so browsing the sidebar afterwards
            # cannot change what this book is compared against. A style that
            # cannot build a book here (ERC and HRP with no estimable
            # covariance) is recorded and left out; it never fails the run.
            _peer_codes = [k for k in METHOD_ORDER if k != _method]
            progress_bar(progress_container, 90, "Building Comparison Books",
                         " · ".join(METHOD_SPECS[k]["short"] for k in _peer_codes))
            _peers: Dict[str, pd.DataFrame] = {}
            _peer_notes: Dict[str, str] = {}
            with log.task("Comparison books",
                          "the other styles, from this run's inputs") as _t:
                for _pm in _peer_codes:
                    _pspec = method_spec(_pm)
                    try:
                        _pb = compute_nco_portfolio(
                            _nco_hist, _prices, capital, num_positions,
                            method=_pm, max_pos_pct=st.session_state.max_pos_pct,
                        )
                        _why = ("no estimable covariance for this universe and date"
                                if _pspec.get("needs_covariance", True)
                                else "no symbol had a usable price")
                    except Exception as _e:
                        _pb, _why = pd.DataFrame(), f"{type(_e).__name__}: {_e}"
                    if _pb.empty:
                        _peer_notes[_pm] = _why
                        _t.note(f"{_pspec['label']}: {_why}")
                        continue
                    # Only what the comparison reads, in a fresh frame: the
                    # book's attrs hold DataFrames, and pandas refuses to combine
                    # frames whose attrs it cannot compare.
                    _peers[_pm] = pd.DataFrame({
                        "symbol": _pb["symbol"].astype(str).to_numpy(),
                        "price": pd.to_numeric(_pb["price"], errors="coerce").to_numpy(),
                        "units": pd.to_numeric(_pb["units"], errors="coerce").to_numpy(),
                        "value": pd.to_numeric(_pb["value"], errors="coerce").to_numpy(),
                        "weightage_pct": pd.to_numeric(_pb["weightage_pct"],
                                                       errors="coerce").to_numpy(),
                    })
                    _t.item(_pspec["label"], f"{len(_pb)} positions")
                _t.ok(f"{len(_peers)} of {len(_peer_codes)} built")
            st.session_state.run_context["peers"] = _peers
            st.session_state.run_context["peer_notes"] = _peer_notes

            metrics.end_phase("curation", success=True)
            metrics.symbols_count = _book.attrs.get("nco_universe", len(_book))
            metrics.strategies_count = 0
            metrics.portfolios_generated = len(_book)
            metrics.end_phase("total_execution", success=True)
            progress_bar(progress_container, 100, "Analysis Complete",
                         f"{len(_book)} positions · {_spec['short']}")
            log.summary("Execution summary", {
                "Curation": f"{_spec['label']} ({_spec['family']})",
                "Weight Formula": _spec["formula"],
                "Clusters": _book.attrs.get("nco_clusters", 0),
                "Positions Selected": len(_book),
                "Risk Dispersion": f"{_disp:.3f}" if _disp is not None else "—",
                "Risk Concentration": f"{_conc:.2f}x" if _conc is not None else "—",
                "Ex-ante Vol": f"{_pvol:.2%}" if _pvol is not None else "—",
                **({"Below One Share": ", ".join(unfunded_symbols(_at))}
                   if unfunded_symbols(_at) else {}),
                "Status": "SUCCESS",
            })
            metrics.print_summary(log)
            log.end_run()
            progress_container.empty()
            st.toast("Analysis Complete!")
            return True
        else:
            # Defends against a stale style left in session state by an older
            # build — every live style maps into NCO_STYLES.
            log.error(f"Unknown portfolio style: {investment_style!r} — "
                      f"expected one of {', '.join(STYLE_LABELS)}")
            st.error(f"Unknown portfolio style: {investment_style}")
            metrics.end_phase("curation", success=False, error_msg="Unknown style")
            st.stop()

    except Exception as e:
        # The browser message is gone on the next rerun; the traceback is the
        # only thing that says WHERE a run died, so it goes to the terminal.
        import traceback as _tb
        log.failure("Run aborted", f"{type(e).__name__}: {e}")
        for _line in _tb.format_exc().rstrip().split("\n"):
            log.text(_line)
        log.end_run("FAILED")
        metrics.add_error(type(e).__name__, str(e), "_run_analysis")
        st.error(f"Initialization failed: {e}")
    return False


def _render_footer() -> None:
    """Render the app footer with copyright and version info."""
    utc_now = datetime.now(timezone.utc)
    ist_now = utc_now + timedelta(hours=5, minutes=30)
    st.markdown(
        f'<div class="app-footer">'
        f'<div class="content">'
        f'© {ist_now.year} <strong>{PRODUCT_NAME}</strong> &nbsp;·&nbsp; {COMPANY} &nbsp;·&nbsp; {VERSION} &nbsp;·&nbsp; {ist_now.strftime("%Y-%m-%d %H:%M:%S IST")}'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


# _render_footer (defined above) is the single source of truth for the app
# footer — the result-page footer previously duplicated the same markup
# inline with a slightly different timestamp construction (see
# AUDIT_DIRECTIVES.md C5.2); _render_results calls _render_footer() instead.


def _render_appearance_control() -> None:
    """The theme switch, pinned to the foot of the rail by CSS."""
    with st.container(key="appearance"):
        st.markdown('<div class="sidebar-title">Appearance</div>', unsafe_allow_html=True)
        _mode = st.segmented_control(
            "Appearance", list(APPEARANCES), key="theme_mode",
            default=theme_choice(), label_visibility="collapsed",
            help="Slate — dark, for working. Paper — light, for reading and print.",
        )
        # Mirror the widget into the DURABLE key and rerun, so the stylesheet
        # at the top of the script is re-injected with the new value. Without
        # the rerun the change lands half-way down the page and the run
        # renders as a mix of both themes.
        if _mode is not None and _mode != theme_choice():
            st.session_state[_THEME_CHOICE] = _mode
            st.rerun()


def main():
    """Main application entry point."""
    _init_session_state()
    # A run that did not complete left its snapshot of the previous run's state
    # (see the run dispatch below); put it back before anything reads it.
    _rollback = st.session_state.pop("run_rollback", None)
    if _rollback is not None:
        for _k, _v in _rollback.items():
            st.session_state[_k] = _v

    # ─── The control rail ──────────────────────────────────────────────────
    # Everything GLOBAL lives here — what to curate, over what, with how much,
    # and how the app looks. A control's position is the only reliable
    # statement of its scope, so nothing page-local is mixed in.
    #
    # Rail order is by frequency of use: Date and Universe (every run) →
    # Parameters (most runs) → Run (the button) → Appearance (almost never,
    # and pinned to the foot by CSS).
    with st.sidebar:
        # The mark, always at the very top of the rail. Emitted from Python and
        # lifted into place by CSS — `.nav-brand` is absolutely positioned
        # against the sidebar content box, which reserves room for it with a
        # padding-top.
        render_nav_brand()

        # 1. Date
        st.markdown('<div class="sidebar-title">Date</div>', unsafe_allow_html=True)
        selected_date = st.date_input(
            "Analysis date",
            value=datetime.now().date(),
            # Explicit, because Streamlit's default floor is ten years before
            # `value`, and it fails silently: an older date typed into the box
            # stays on screen with a red mark while the widget keeps returning
            # the last date it accepted — on a fresh session, today — so the
            # run was curated today and Performance had nothing to measure.
            min_value=_EARLIEST_ANALYSIS_DATE,
            max_value=datetime.now().date(),
            help=("The snapshot the book is curated as of — any day from "
                  f"{_EARLIEST_ANALYSIS_DATE:%d %b %Y} to today. A date before a "
                  "universe's history begins builds no book, and the run says so."),
            label_visibility="collapsed",
        )
        st.session_state.selected_date = selected_date
        selected_date_obj = datetime.combine(selected_date, datetime.min.time())

        # 2. Style
        st.markdown('<div class="sidebar-title">Style</div>', unsafe_allow_html=True)
        investment_style = st.selectbox(
            # Not "Investment Objective": no option here expresses an objective.
            # All are allocation methods over the same universe. Equal Weight, ERC
            # and HRP forecast nothing (Equal Weight reads nothing, ERC and HRP only
            # the covariance), and none of them states a goal. So the honest
            # question is HOW capital is split, not what the user is trying to
            # achieve.
            "Weighting method",
            options=STYLE_LABELS,
            index=0,                      # Equal Weight — nothing measured beat it reproducibly
            help=(
                "Equal Weight, ERC and HRP forecast nothing: ERC and HRP weight from the "
                "return covariance, and Equal Weight reads nothing at all. Trend Reversal "
                "is the one style that ranks names.\n\n"
                "**Equal Weight** (default) — 1/N. Across 36 candidate allocators on "
                "three universes, nothing produced a reproducible return improvement "
                "over it. Lowest turnover of any style.\n\n"
                "**Equal Risk Contribution** — every holding contributes the same share "
                "of portfolio variance. The preferred risk-reduction style on return: it "
                "beats HRP on the any-date hit rate in 6 of 6 cells across two stock "
                "universes at about 0.6x its turnover. It gives up ~0.5%/yr (Nifty "
                "50) to ~1.3%/yr (Dow 30) against Equal Weight for lower volatility.\n\n"
                "**Risk Parity (HRP)** — clusters by correlation, splits capital by "
                "recursive bisection. The deepest volatility and drawdown cut of the "
                "styles, at a larger return cost than ERC (~0.5%/yr Nifty 50, ~2.5%/yr "
                "Dow 30 against Equal Weight) and about 1.7x its turnover. Every "
                "figure holds every name; at 30 of 50 positions the book is the 30 "
                "lowest-variance names.\n\n"
                "**Trend Reversal** — holds the names whose Anumaan trend tape is furthest "
                "below the universe's average, weighted by how far: the long-run rebound of "
                "the weakest trends after market-wide selloffs. On NSE stocks (the 200 most "
                "liquid, 2017-26, bought on Vyapti breadth washouts and held) it beat Equal "
                "Weight, ERC and HRP: XIRR 15.3% against 10.3%, ahead on 69% of purchases, "
                "and 12.0% against 10.2% without its five largest winners. It did NOT beat "
                "the best style on the ETF universe, and over one year it was not ahead: a "
                "rule for stock universes, held for years. Only names trending below the "
                "average are held, so the book can be shorter than the positions asked for.\n\n"
                "Every other style returns exactly the number of positions you select. "
                "Max Diversification was evaluated and withdrawn: it is a corner-solution "
                "optimiser that zeroes names out, so it returned 10 holdings when 15 were "
                "requested.\n\n"
                "If you are maximising absolute return without leverage, Equal Weight "
                "remains the default: nothing tested beat it reproducibly."
            ),
            label_visibility="collapsed",
        )
        st.session_state.selected_style = investment_style

        # 3. Universe
        st.markdown('<div class="sidebar-title">Universe</div>', unsafe_allow_html=True)
        universe, selected_index = render_universe_selector()
        st.session_state.selected_universe = universe
        st.session_state.selected_index = selected_index
        # How many names the choice resolves to, under the control it describes (it was a row
        # of a Session readout below the run button; the family's rails hold controls only).
        try:
            _syms, _ = resolve_universe(universe, selected_index)
            _n = len(_syms) if _syms is not None else 0
            render_control_hint(f"{_n} symbols · yfinance" if _n else "No symbols resolved")
        except Exception:  # noqa: BLE001 — a hint, never a failure
            render_control_hint("Symbols unresolved")

        # The cache key every fetch is stored under (panel, regime).
        # A Custom List's name and index say nothing about which symbols were
        # uploaded — resolve_universe reads them from session state — so its key
        # also carries a digest of the list itself, or a second upload would be
        # served the first one's cached data.
        symbols_key = f"UNIVERSE:{universe}|{selected_index}"
        if universe == "Custom List":
            symbols_key += "|sha1:" + _custom_list_digest(
                st.session_state.get("custom_universe_symbols") or [])
        st.session_state.symbols_key = symbols_key

        # The regime is NOT shown here. It was a card in the rail that could only
        # ever be stale or absent: stale because it described the last run
        # rather than the controls above it, and absent because computing it
        # for a date/universe that has not been run means a blocking
        # multi-symbol download inside the sidebar's render path. The regime
        # belongs to a run, so it lives on the run's own page, where the
        # factors behind it are one click away.

        # 4. Parameters
        st.markdown('<div class="sidebar-title">Parameters</div>', unsafe_allow_html=True)
        capital = st.number_input(
            "Capital ₹",
            min_value=1000,
            max_value=100000000,
            value=2500000,
            step=1000,
            help="Total capital to allocate",
            label_visibility="visible"
        )
        st.session_state["capital"] = capital

        num_positions = st.slider(
            "Positions",
            min_value=5,
            max_value=100,
            value=30,
            step=5,
            help="Maximum portfolio positions"
        )
        st.session_state.selected_positions = num_positions
        st.session_state.min_pos_pct = 1.0 / 100
        st.session_state.max_pos_pct = 10.0 / 100

        # 5. Run
        run_clicked = st.button("Run Analysis", type="primary", use_container_width=True)

        if run_clicked:
            st.session_state["run_params"] = {
                "selected_date_obj": selected_date_obj,
                "investment_style": investment_style,
                "capital": capital,
                "num_positions": num_positions,
                "selected_date": selected_date,
                "symbols_key": symbols_key,
                "universe": universe,
                "index": selected_index,
            }
            st.session_state["run_analysis"] = True
            st.rerun()

        # ── Appearance ────────────────────────────────────────────────────
        # LAST control in the rail, deliberately: it is the least consequential
        # switch in the application and used to sit under the brand, which is
        # the most valuable position in it. Slate is the working theme; Paper
        # is for reading a result and for print.
        _render_appearance_control()


    # Main content area
    # ─── Show progress bar in main area (outside sidebar) when running analysis ───
    if st.session_state.get("run_analysis") and st.session_state.get("run_params"):
        # The request is consumed BEFORE it runs. A failed step ends the script
        # run with st.stop(), which raises past everything after the call, so
        # clearing the flag afterwards left it set: every later click replayed
        # the same failed run, and no page could be reached until the inputs
        # changed.
        params = st.session_state.pop("run_params")
        st.session_state.pop("run_analysis", None)
        # A run is all or nothing. Phase 1 replaces the regime, the snapshot and
        # the regime history before curation can fail, so a failed run must put
        # the previous run's state back — the pages then show one book, not the
        # old book beside the failed run's regime. Both the snapshot and the
        # "did not complete" marker are written BEFORE the run and cleared only
        # when it completes: Streamlit drops session writes made after st.stop(),
        # so nothing can be recorded on the way out of a failed one. The snapshot
        # is put back at the top of the next script run (main()).
        st.session_state["run_rollback"] = {k: st.session_state.get(k) for k in _RUN_STATE_KEYS}
        st.session_state["run_incomplete"] = {
            "anchor_date": params["selected_date"],
            "investment_style": params["investment_style"],
            "universe": params["universe"],
            "selected_index": params["index"],
        }
        if not _run_analysis(
            params["selected_date_obj"], params["investment_style"],
            params["capital"], params["num_positions"], params["selected_date"],
            params["symbols_key"], params["universe"], params["index"],
        ):
            # The run reported its own error on this page; rerunning would wipe it.
            st.stop()
        st.session_state.pop("run_rollback", None)
        st.session_state.pop("run_incomplete", None)
        # The sidebar painted BEFORE this run executed, so its regime card and
        # regime card still shows pre-run state ("Run Analysis to detect...")
        # — the freshly-computed regime sits in session_state but nothing
        # repaints the sidebar in this script run. Rerun once (the same idiom
        # Phase 1.5 uses after a successful calibration): the flags above are
        # already popped so this cannot loop, every panel the repaint touches
        # is now cached (regime/data/portfolio all in session_state or
        # st.cache_data), the sidebar repaints from fresh state, and the
        # result page renders via st.session_state.portfolio.
        st.rerun()

    if st.session_state.portfolio is None and not st.session_state.get("run_analysis"):
        _failed = st.session_state.get("run_incomplete")

        def _cold_start() -> None:
            _render_header()
            if _failed:
                # No earlier book to fall back to, so the failure is said here, or the
                # next click would return to this page with no trace of the run.
                render_warning_box(
                    "The last run did not complete",
                    _run_label(_failed.get("anchor_date"), _failed.get("investment_style"),
                               _failed.get("universe"), _failed.get("selected_index"))
                    + " stopped before it built a book; its error was shown when it ran.")
            _render_landing_page()

        _hidden_pages(_cold_start)
    elif st.session_state.portfolio is not None:
        # Capital comes from the FROZEN run_context — the amount this book was
        # actually sized against — not the live sidebar widget. Streamlit reruns
        # on any widget change, so reading the live value made nudging the
        # capital input repaint "Deployed / Cash" against a number the portfolio
        # was never built for (e.g. "Deployed 25% of capital") without
        # recurating a single position. Same stale-scope class as A12; falls
        # back to the live value only for a portfolio curated before
        # run_context carried capital.
        _rc = st.session_state.get("run_context") or {}
        display_capital = float(
            _rc.get("capital") or st.session_state.get("capital", 2500000)
        )
        _render_results(display_capital)


if __name__ == "__main__":
    main()

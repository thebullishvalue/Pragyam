"""
PRAGYAM — Eight-factor market regime, as context and never as an instruction.

Nothing downstream is conditioned on the regime. It is here so a reader can
see what kind of market the book was curated into, not so the book changes.

Author: @thebullishvalue
"""

from __future__ import annotations

import html as html_module
from typing import Dict, List, Optional

import streamlit as st

from ui.components import (
    panel,
    render_chart_panel,
    render_empty_state,
    render_kpi_strip,
    render_notice_rail,
    render_section_header,
)
from ui.shared import REGIME_FACTOR_ORDER, counted
from ui.theme import _zero_unsigned
import say
from regime import FACTOR_WEIGHTS, REGIME_BANDS, get_regime_history_series

# Charts are optional: a missing plotly must degrade this tab to its tables
# and readouts rather than take the whole app down on import.
try:
    from charts import (create_regime_history_chart)
    CHARTS_AVAILABLE = True
except ImportError:                                     # pragma: no cover
    CHARTS_AVAILABLE = False


def _name(regime: str) -> str:
    return regime.replace("_", " ").title()


def _band(regime: str) -> str:
    """The scores a regime's name covers."""
    lo, hi = REGIME_BANDS.get(regime, (None, None))
    if lo is None and hi is None:
        return "Too little data to read"
    if hi is None:
        return f"A score of {lo:.2f} or more"
    if lo is None:
        return f"A score below {hi:.2f}".replace("-", "−")
    return f"A score from {lo:.2f} to {hi:.2f}".replace("-", "−")


def _bands_text() -> str:
    """Every name with the score it starts at, best first."""
    steps = [f"{_name(k)} from {lo:.2f}".replace("-", "−") for k, (lo, _) in REGIME_BANDS.items() if lo is not None]
    return ", ".join(steps) + ", and Crisis below that"


def _render_regime_tab(regime_result: Dict, regime_series: List, training_data: Optional[List] = None):
    """Tab 2 — Market regime analysis."""
    if not regime_result:
        render_empty_state(
            "No regime reading",
            "The regime is read as part of a run. It is context for the book and never changes a weight.",
            action_label="Run Analysis in the rail",
        )
        return

    regime_name = regime_result.get("regime", "UNKNOWN")
    confidence = regime_result.get("confidence", 0.0)
    score = regime_result.get("composite_score", 0.0)
    icon_key = regime_result.get("icon", "help-circle")
    factors_raw = regime_result.get("factors", {})

    # Current Regime Banner
    render_section_header("Current Reading", "What the market was doing, from the last ten sessions", icon="eye")
    _blank = [name for key, name, word in REGIME_FACTOR_ORDER if FACTOR_WEIGHTS.get(key)
              and str((factors_raw.get(key) or {}).get(word, "UNKNOWN")).upper() == "UNKNOWN"]
    _read = sum(FACTOR_WEIGHTS[key] for key, name, _ in REGIME_FACTOR_ORDER if name not in _blank)
    if _blank and regime_name != "UNKNOWN":
        render_notice_rail([{
            "kind": "warning", "title": f"{counted(len(_blank), 'factor')} with no data",
            "body": f"{', '.join(_blank)}: usually because these names report no volume. Each counts as 0, which pulls the "
                    "score toward the middle of the scale, and the middle is called Weak Bear. Read this regime with care."}])

    # NOTE: the badge + factor scores are rendered as ONE self-contained HTML flex
    # row (not st.columns), so vertical centring is under our control — Streamlit's
    # column wrappers made the badge impossible to centre reliably. The flex row's
    # `align-items:center` centres the badge card against the factor list, period.

    # The regime detector uses FIXED factor weights (not calibrated); display them
    # so the percentages match what the composite actually used.
    _fw = FACTOR_WEIGHTS
    factor_order = REGIME_FACTOR_ORDER
    # Each factor score is a SIGNED value in [-2, +2] (bearish ↔ bullish), rendered
    # as a CENTER-ANCHORED diverging bar: a zero line in the middle, the fill
    # growing RIGHT (emerald) for a positive score or LEFT (rose) for a negative
    # one, with magnitude = |score| / 2. A 0→100% fill would misread a signed value.
    _rows = []
    for fkey, fbase, label_key in factor_order:
        fd = factors_raw.get(fkey, {})
        fs = float(fd.get("score", 0.0))
        fl = str(fd.get(label_key, "—")).replace("_", " ").lower()
        _wpct = _fw.get(fkey)
        fname = f"{fbase} ({_wpct*100:.0f}%)" if _wpct is not None else fbase
        # |score| / 2 of the half-track. A factor at the extreme fills its side
        # exactly, never past the zero rule.
        half = min(50.0, abs(fs) / 2.0 * 50.0)
        tone = "pos" if fs > 0.05 else "neg" if fs < -0.05 else "flat"
        fill = (f'<i class="{tone}" style="width:{half:.1f}%"></i>'
                if tone != "flat" else "")
        _rows.append(
            f'<div class="factor-row">'
            f'<div class="factor-head">'
            f'<span class="factor-name">{html_module.escape(fname)}</span>'
            f'<span class="factor-verdict">{html_module.escape(fl)}'
            f'<span class="factor-score {tone}">{_zero_unsigned(f"{fs:+.1f}")}</span></span>'
            f'</div>'
            f'<div class="factor-track">{fill}</div>'
            f'</div>'
        )
    _factors_html = "".join(_rows)

    # THE REGIME IN THE APP'S OWN GRAMMAR.
    #
    # This was a bespoke component — `render_regime_badge`, a tinted readout
    # with its own class family — for a reading the rest of the product would
    # have expressed as numbers in a KPI strip. It was the only place in the
    # app where four headline figures were drawn by a component that existed
    # nowhere else, which is precisely the thing this design system is for.
    #
    # Now: a KPI strip for the reading, a panel for its inputs, a note for what
    # it means. Identical anatomy to the Holdings page, the Performance page
    # and the landing — the regime stops being a special case and starts being
    # a page.
    _regime_tone = {
        "STRONG_BULL": "success", "BULL": "success", "WEAK_BULL": "success",
        "CHOP": "neutral", "UNKNOWN": "neutral",
        "WEAK_BEAR": "warning", "BEAR": "danger", "CRISIS": "danger",
    }.get(regime_name.upper().replace("-", "_"), "neutral")
    render_kpi_strip([
        {"label": "Regime", "value": regime_name.replace("_", " "),
         "subtext": _band(regime_name), "color_class": _regime_tone, "icon": icon_key},
        {"label": "Composite Score", "value": f"{float(score):+.2f}",
         "subtext": "Seven weighted factors · −2 to +2",
         "color_class": "neutral"},
        {"label": "Confidence", "value": f"{float(confidence):.0%}",
         "subtext": "Fixed for each regime · lower when breadth disagrees",
         "color_class": "info" if confidence >= 0.6 else "warning"},
        {"label": "Data Behind It", "value": f"{_read:.0%}",
         "subtext": f"No data: {', '.join(_blank)}" if _blank else "Every weighted factor has data",
         "color_class": "warning" if _blank else "neutral"},
    ], max_cols=4, key="regime-current")

    # The eight inputs, inside the same panel chrome every other data surface
    # in the app uses — header stating what it is, body carrying the data.
    with panel("regime-factors", context="Eight factors · fixed weights · −2 to +2",
               footer=say.glossary({
                   "Bars": "Each factor's own score: right and green is bullish, left and red bearish, and the length is how far.",
                   "Percentage": "The factor's weight in the composite score. The weights are fixed. Correlation is shown "
                                 "but carries none.",
                   "Unknown": "No data to read. It counts as 0.",
                   "Use": "Context for reading the book. No weight depends on it.",
               })):
        st.markdown(
            f'<div class="factor-block">'
            f'<div class="factor-scale">'
            f'<span>−2 Bearish</span><span>0 Neutral</span><span>+2 Bullish</span></div>'
            f'{_factors_html}'
            f'</div>',
            unsafe_allow_html=True,
        )

    # ── Full-width METHOD card (Obsidian Quant fidelity) — mirrors the
    #    Intelligence tab's method card: header + pill + lede + tile grid.
    method_html = (
        '<div class="intel-method-card">'
            '<div class="intel-method-header">'
                '<div class="intel-method-title">How the Regime Is Read</div>'
                '<div class="intel-method-pill">'
                'Seven weighted factors'
                '</div>'
            '</div>'
            '<div class="intel-method-lede">'
                'Seven factors are each scored between −2 and +2 and added up with fixed weights. The sum is given a '
                f'name: {_bands_text()}.'
            '</div>'
            '<div class="intel-method-grid">'

                '<div class="intel-method-tile">'
                    '<div class="tile-label">Momentum and Velocity</div>'
                    '<div class="tile-body">'
                        'Momentum is the average RSI of the names and its direction over ten sessions. Velocity is how '
                        'fast that average moved over the last five.'
                    '</div>'
                '</div>'

                '<div class="intel-method-tile">'
                    '<div class="tile-label">Trend</div>'
                    '<div class="tile-body">'
                        'The share of names above their 200-day average, and the share whose 90-day average is above the '
                        '200-day.'
                    '</div>'
                '</div>'

                '<div class="intel-method-tile">'
                    '<div class="tile-label">Breadth and Extremes</div>'
                    '<div class="tile-body">'
                        'Breadth is how many names have an RSI above 50 and a volume oscillator above zero. Extremes is '
                        'how many have that oscillator two standard deviations from its usual level.'
                    '</div>'
                '</div>'

                '<div class="intel-method-tile">'
                    '<div class="tile-label">Volatility and Acceptance</div>'
                    '<div class="tile-body">'
                        'Volatility ranks the width of the Bollinger bands within the ten sessions only, so &ldquo;panic&rdquo; '
                        'is the widest of ten and still widening. Acceptance is whether names trade below or above the '
                        'prices where most of their volume changed hands.'
                    '</div>'
                '</div>'

            '</div>'
        '</div>'
    )
    st.markdown(method_html, unsafe_allow_html=True)

    # Regime History
    regime_series_to_use = regime_series
    if regime_series_to_use is None and training_data and len(training_data) >= 10:
        with st.spinner("Computing regime history…"):
            regime_series_to_use = get_regime_history_series(training_data, window_size=10, step=1)
        st.session_state.regime_history_series = regime_series_to_use

    if regime_series_to_use and len(regime_series_to_use) > 0:
        render_section_header("Score History", "The composite score at each close of the last six months",
                              icon="activity", accent="emerald")
        regimes_seq = [r.regime for r in regime_series_to_use]
        transitions = sum(1 for i in range(1, len(regimes_seq)) if regimes_seq[i] != regimes_seq[i-1])
        _run = 1                                         # how long the latest regime has held
        while _run < len(regimes_seq) and regimes_seq[-1 - _run] == regimes_seq[-1]:
            _run += 1
        _earlier = regimes_seq[-1 - _run] if _run < len(regimes_seq) else None
        last_regime = regimes_seq[-1]

        if CHARTS_AVAILABLE:
            fig_rh = create_regime_history_chart(regime_series_to_use)
            render_chart_panel(fig_rh, "regime-history",
                               context=f"Composite score · {counted(len(regimes_seq), 'session')}",
                               footer=say.glossary({
                                   "Dotted lines": "At or above each line the reading takes the name beside it. Between Chop and "
                                                   "Bear, from −0.10, it is Weak Bear; below −0.50 it is Crisis.",
                                   "Shading": "The confidence: wider is more confident. It is not a range the score may fall in.",
                               }))

        # Map regime names to semantic metric card colors
        def regime_color(regime: str) -> str:
            r = regime.upper().replace("-", "_")
            if r in ("STRONG_BULL", "BULL", "WEAK_BULL"):
                return "success"
            elif r in ("BEAR", "CRISIS"):
                return "danger"
            elif r == "WEAK_BEAR":
                return "warning"
            elif r in ("CHOP", "UNKNOWN"):
                return "info"
            return "neutral"

        render_kpi_strip([
            {"label": "Changes of Regime", "value": str(transitions),
             "subtext": f"Over {counted(len(regimes_seq), 'session')}", "color_class": "neutral"},
            {"label": "Current Regime Held", "value": counted(_run, "session"),
             "subtext": f"{_name(last_regime)} · since {regime_series_to_use[-_run].date:%d %b %Y}",
             "color_class": regime_color(last_regime)},
            {"label": "Before It", "value": _earlier.replace("_", " ") if _earlier else "—",
             "subtext": "The regime it followed" if _earlier else "No other regime in this window",
             "color_class": regime_color(_earlier) if _earlier else "neutral"},
        ], max_cols=3, key="regime-history-kpi")

"""
PRAGYAM — Shared CSS, chart theming, and colour constants for the UI layer.
प्रज्ञम् (Pragyam) — "Discernment / Wisdom"

UI — Institutional research terminal design language.

Aesthetic: "Graphite" — near-achromatic ground, semantic colour only
--------------------------------------------------------------------
- Display/UI:  Inter (prose, headings, labels)
- Body/Data:   JetBrains Mono (tabular numerals — every figure in the app)
- Ground:      Graphite (#0D1015 -> #30363E), deliberately neutral. The
               previous ramp was a saturated navy, which tinted every panel
               and forced the semantic hues to shout over a coloured field.
- Semantic:    Blue #9DBDF9 (interactive, information), Green #5CDDBB (long),
               Red #F4A39C (short), Amber #F0C766 (caution ONLY). Four and no
               more; each clears 7:1 on every surface it is used on.
- Surfaces:    Flat, told apart by a hairline border and one step of tone.
               No blur, no stacked shadows — a shadow is spent on overlays.
- Themes:      Slate (dark, canonical) and Paper (light, for reading and
               print). The light theme is a token swap, not a second
               stylesheet — see LIGHT_TOKENS below.

Ported from TATTVA, the sibling terminal, so the two apps share one grammar.

Author: @thebullishvalue
"""

from __future__ import annotations

import re
import html
from functools import lru_cache
from datetime import date as _date, datetime
from pathlib import Path

import streamlit as st

VERSION = "v14.10.0"
PRODUCT_NAME = "Pragyam"
COMPANY = "@thebullishvalue"

# ── Chart palette (dark ground) ─────────────────────────────────────────────
# The single source for every colour a chart draws with. Tabs must reach it
# through `chart_color()` / `chart_rgba()` rather than importing a COLOR_*
# constant, because those are bound at import time and cannot follow a theme
# switch — see the note on _palette() below.
_PALETTE_RGB: dict[str, tuple[int, int, int]] = {
    "emerald": (92, 221, 187),
    "rose":    (244, 163, 156),
    "accent":  (157, 189, 249),
    "cyan":    (157, 189, 249),
    "amber":   (240, 199, 102),
    "violet":  (189, 178, 238),
    "slate":   (176, 185, 198),
}


def _palette_hex(name: str) -> str:
    r, g, b = _PALETTE_RGB[name]
    return f"#{r:02X}{g:02X}{b:02X}"


def rgba(name: str, alpha) -> str:
    """Semantic chart colour -> ``rgba()`` string.

    The ONE way inline Plotly fills/markers should reference the palette (never
    a raw numeric triple), so the chart palette stays single-sourced.
    """
    r, g, b = _PALETTE_RGB[name]
    return f"rgba({r},{g},{b},{alpha})"


COLOR_GREEN = _palette_hex("emerald")
COLOR_RED = _palette_hex("rose")
COLOR_GOLD = _palette_hex("amber")
COLOR_CYAN = _palette_hex("cyan")
COLOR_AMBER = _palette_hex("amber")
COLOR_ACCENT = _palette_hex("accent")
COLOR_PURPLE = _palette_hex("violet")
COLOR_MUTED = rgba("slate", 0.4)

# Path to external CSS file
CSS_PATH = Path(__file__).parent / "theme.css"

# ── Light theme — token overrides only ──────────────────────────────────────
# theme.css defines the canonical dark :root token block; every component
# rule in it reads var(--token) with nothing hardcoded outside that block.
# Light mode is therefore just a second, smaller :root that redefines the
# same custom properties — injected AFTER the base stylesheet so it wins on
# source order, no runtime DOM attribute toggling required. Hues are
# deepened versions of the dark palette (not the same RGB) so text clears
# WCAG AA on a near-white surface.
LIGHT_TOKENS = """
:root {
    /* Counterpart to the dark block's declaration — see the note there. This
       is what keeps Paper light on a device whose system theme is dark; the
       two together mean the OS preference is never consulted in either
       direction. */
    color-scheme: light;

    /* Paper — the reporting/print theme. Not "dark inverted": a near-white
       ground reflects far more light than a graphite one, so the semantic
       hues are DEEPENED rather than reused. Every value below clears 7:1 on the
       white of a card and on the canvas, where the ratios are given. The canvas
       is grey enough to show a card's edge and no greyer: brightness is what makes
       this the easier theme to read. Red is crimson, which keeps it from amber. */
    --bg:            #EBEEF1;
    --surface-1:     #FFFFFF;
    --well:          var(--surface-1);   /* a field's fill: white (theme.css, ONE INPUT SET) */
    --surface-2:     #F3F5F8;
    --surface-3:     #E2E7EE;

    --ink:           #141920;   /* 15.2:1 */
    --ink-secondary: #2C3643;   /* 10.5:1 */
    --ink-tertiary:  #444E5B;   /*  7.3:1 */
    --spike: rgba(68, 78, 91, 0.45);

    --accent:        #114C8C; --accent-solid: #114C8C; --accent-ink: #114C8C;   /* 7.4:1 */
    --long:          #07594A;   /* 7.1:1 */
    --short:         #8A1F3B;   /* 7.7:1 */
    --caution:       #664A00;   /* 7.1:1 */

    --accent-fill:  rgba(17, 76, 140, 0.07);
    --long-fill:    rgba(7, 89, 74, 0.07);
    --short-fill:   rgba(138, 31, 59, 0.07);
    --caution-fill: rgba(102, 74, 0, 0.07);
    --system-fill:  rgba(17, 76, 140, 0.07);
    --accent-edge:  rgba(17, 76, 140, 0.32);
    --long-edge:    rgba(7, 89, 74, 0.32);
    --short-edge:   rgba(138, 31, 59, 0.32);
    --caution-edge: rgba(102, 74, 0, 0.32);
    --system-edge:  rgba(17, 76, 140, 0.32);

    --line:          rgba(15, 23, 42, 0.18);
    --line-strong:   rgba(15, 23, 42, 0.28);
    --line-faint:    rgba(15, 23, 42, 0.08);

    --violet:        #4F35A0;   /* 7.7:1 */
    --violet-fill:   rgba(79, 53, 160, 0.07);
    --violet-edge:   rgba(79, 53, 160, 0.32);

    --shadow-sm:     0 1px 2px rgba(15, 23, 42, 0.06);
    --shadow-pop:    0 10px 24px rgba(15, 23, 42, 0.12);
}

/* ── What can NOT be a token swap ────────────────────────────────────────
   Everything else Streamlit paints natively — nav links, button faces, input
   text and placeholders, the portalled menus and tooltips — is claimed in
   theme.css §16, in TOKENS, so one block serves both appearances. Those rules
   used to live here, which quietly made `.streamlit/config.toml` load-bearing:
   they were only needed because Streamlit's dark base happened to be right for
   Slate, so the day that base changed to match a Paper default, Slate lost all
   thirty-five of them at once. A rule that belongs to both themes belongs in
   the file both themes load.

   These two remain because they are genuinely light-only, not a swap:
   on paper the primary button's hover needs a DARKER accent (the dark theme's
   is lighter), and the rail reads better as the tinted surface with the
   content area white — the reverse of the dark theme's arrangement. */
[data-testid="stBaseButton-primary"]:hover { background: #0D3D72 !important; border-color: #0D3D72 !important; }
[data-testid="stSidebar"] { background: var(--surface-2); }

/* ── Elevation inverts on paper ──────────────────────────────────────────
   theme.css builds elevation by stepping UP the surface ramp: on graphite a
   raised thing is lighter, so a menu sits on --surface-2 and a button hover
   on --surface-3. On paper the ramp runs the other way — --surface-1 IS the
   white and every step above it is a deeper grey — so the same "raised"
   reading needs the ramp stepped DOWN. This is the second thing a token swap
   cannot express: what changes is the DIRECTION, not the value, and no single
   token name means "one step toward the light" in both. */
[data-baseweb="popover"] > div,
[data-baseweb="popover"] ul,
[data-baseweb="popover"] [data-baseweb="menu"] { background: var(--surface-1) !important; }
/* `:not(...)` on both, because `^=` is a PREFIX match — without it these two
   also claim stBaseButton-primary, and being appended after theme.css they
   beat its accent fill at equal specificity. That is what painted Run Analysis
   white-on-white in Paper. */
[data-testid^="stBaseButton"]:not([data-testid="stBaseButton-primary"]) { background: var(--surface-1) !important; }
[data-testid^="stBaseButton"]:not([data-testid="stBaseButton-primary"]):hover { background: var(--surface-2) !important; }
/* Fields read as wells in both, but by opposite means: darker than the panel
   on graphite (--bg), and white against a rail tinted --surface-2 on paper. */
.stSelectbox [data-baseweb="select"] > div,
.stTextInput input, .stTextArea textarea,
[data-testid="stNumberInputContainer"],
.stDateInput [data-baseweb="input"] { background: var(--surface-1) !important; }
"""

# Chart-theming constants below are read by Plotly, which cannot see CSS
# custom properties — each theme needs its own literal hex set. Keyed the
# same way `inject_css(theme=...)` is, so a single `theme` argument threaded
# through `chart_layout`/`style_axes` flips chrome and charts together.
_CHART_THEME = {
    "dark": dict(
        font_color="#B0B9C6",          # --ink-tertiary
        hover_bg="rgba(38, 43, 50, 0.97)",   # --surface-2
        hover_border="rgba(255,255,255,0.24)",
        hover_text="#E1E7F0",
        grid="rgba(255,255,255,0.07)",
        grid_zero="rgba(255,255,255,0.18)",
        axis_line="rgba(255,255,255,0.14)",
        tick="#B0B9C6",
        spike="rgba(176, 185, 198,0.5)",
    ),
    "light": dict(
        font_color="#444E5B",
        hover_bg="rgba(255,255,255,0.97)",
        hover_border="rgba(15,23,42,0.28)",
        hover_text="#141920",
        grid="rgba(15,23,42,0.08)",
        grid_zero="rgba(15,23,42,0.22)",
        axis_line="rgba(15,23,42,0.18)",
        tick="#444E5B",
        spike="rgba(68, 78, 91,0.45)",
    ),
}


def _active_theme() -> str:
    """The active theme name — the product default unless a session says otherwise.

    app.py writes ``st.session_state["theme"]`` on every run before anything is
    styled, so the fallback is reached only by callers with no session at all
    (the headless render tests, a REPL). It still has to agree with
    ``APPEARANCES[0]`` in app.py: a fallback that disagrees with the product
    default is a second default, and the first thing it would do is hand a
    chart the wrong palette.
    """
    return str(st.session_state.get("theme", "dark"))


def _chart_theme() -> dict:
    return _CHART_THEME.get(_active_theme(), _CHART_THEME["dark"])


# ── Theme-aware CHART palette ───────────────────────────────────────────────
# `_PALETTE_RGB` above is a single palette tuned for the dark ground, and the
# tab files imported its COLOR_* constants BY VALUE at module load. That is
# why Paper mode only half-worked: the chrome flipped to a white ground while
# every line, bar and marker kept the colour it had been given for graphite —
# a #5CDDBB green that clears 8.5:1 on #262B32 manages 1.7:1 on white, so
# roughly half the ink on a chart faded out while the other half (the axis and
# grid, which DO read the theme) went dark. "Some elements show up, some do
# not" is exactly what a half-themed palette looks like.
#
# The light values below are the SAME hexes LIGHT_TOKENS gives the chrome, so a
# green line equals the green value beside it in either theme, and each clears
# WCAG AA on its own ground.
_PALETTE_LIGHT: dict[str, tuple[int, int, int]] = {
    "emerald": (7, 89, 74),    # #07594A
    "rose":    (138, 31, 59),    # #8A1F3B
    "accent":  (17, 76, 140),    # #114C8C
    "cyan":    (17, 76, 140),    # #114C8C
    "amber":   (102, 74, 0),    # #664A00
    "violet":  (79, 53, 160),    # #4F35A0
    "slate":   (68, 78, 91),    # #444E5B
}


def _palette() -> dict:
    return _PALETTE_LIGHT if _active_theme() == "light" else _PALETTE_RGB


def chart_color(name: str) -> str:
    """A semantic chart colour for the ACTIVE theme, as ``#RRGGBB``.

    The one way a tab names a colour. Use it in place of the ``COLOR_*``
    constants, which are bound at import time and therefore cannot flip.
    """
    r, g, b = _palette()[name]
    return f"#{r:02X}{g:02X}{b:02X}"


def chart_rgba(name: str, alpha) -> str:
    """A semantic chart colour for the active theme, as ``rgba(...)``.

    Signature-compatible with the module-level ``rgba`` so call sites only change
    which module they import from.
    """
    r, g, b = _palette()[name]
    return f"rgba({r},{g},{b},{alpha})"


def panel_bg() -> str:
    """The panel surface a chart is drawn on, as a solid hex.

    For marker outlines, whose job is to separate overlapping points by
    painting a sliver of the BACKGROUND between them. One tab hardcoded
    ``rgba(10,14,23,0.8)`` for this — the previous theme's background, which
    on Paper draws a near-black halo around every marker on a white panel.
    """
    return "#FFFFFF" if _active_theme() == "light" else "#1C2025"


def diverging_scale(low: str = "emerald", high: str = "rose") -> list:
    """The app's one diverging colourscale, resolved for the ACTIVE theme.

    Every heatmap in the app reads this rather than composing its own ramp, and
    the two rules it encodes are the whole reason it exists.

    THE MIDPOINT IS THE PANEL, not a colour. A cell at zero is a cell with
    nothing to say, and the honest way to draw nothing is to let the panel show
    through — so zero disappears and only the cells carrying a claim have ink.
    The correlation matrix had a hardcoded ``rgba(20,20,24,0.85)`` midpoint:
    near-black in BOTH appearances, so on Paper a matrix of mild correlations
    rendered as a dark slab in the middle of a white page, and the one value
    that means "no relationship" was the most visually assertive thing on it.

    NO ALPHA IN THE RAMP. The risk heatmap used ``slate_dim`` (45% grey) as its
    midpoint, which Plotly composites over the plot ground — the ramp then
    changes character with the surface behind it instead of being one scale.
    Both stops are opaque semantic colours; the panel supplies the middle.
    """
    return [[0.0, chart_color(low)], [0.5, panel_bg()], [1.0, chart_color(high)]]


def text_scale(low: str = "rose", high: str = "emerald") -> list:
    """A diverging scale for cells that print their figure: a tint of each hue laid on the panel.

    At full strength the page's ink cannot be read on the hue in either theme; at these strengths it
    clears 6:1 everywhere. The stops are opaque, so the scale does not change with what is behind it.
    """
    light = _active_theme() == "light"
    a, ground = (0.45, (255, 255, 255)) if light else (0.30, (28, 32, 37))

    def stop(name: str) -> str:
        h = chart_color(name).lstrip("#")
        rgb = (int(h[i:i + 2], 16) for i in (0, 2, 4))
        return "rgb(" + ",".join(str(round(a * c + (1 - a) * g)) for c, g in zip(rgb, ground)) + ")"

    return [[0.0, stop(low)], [0.5, panel_bg()], [1.0, stop(high)]]


def grid_rgba(alpha: float = 1.0) -> str:
    """A hairline colour that works on BOTH grounds.

    Tab code drew in-plot rules with literal ``rgba(255,255,255,0.06)`` — white
    on white in Paper mode, i.e. invisible. This returns white-alpha on the
    dark ground and slate-alpha on the light one, scaled by ``alpha`` against
    the theme's own base grid opacity.
    """
    if _active_theme() == "light":
        return f"rgba(15,23,42,{min(0.9, alpha * 1.6):.3f})"
    return f"rgba(255,255,255,{alpha:.3f})"


# ── Shared Plotly layout config ─────────────────────────────────────────────
# Eliminates massive duplication across all tab files. chart_layout() and
# style_axes() read the theme-aware _chart_theme(), so every chart in the app
# flips with the appearance toggle without the six tab files needing to change
# a single call site.

# (PLOTLY_FONT and PLOTLY_HOVERLABEL lived here as "dark-theme defaults for
# any external/legacy caller". Nothing in the app, the tabs or the research
# suite imported either, and both still carried the PREVIOUS palette's
# literals — #94A3B8 ink on a rgba(4,7,13) navy — so the only thing they could
# have done, had a caller appeared, is reintroduce the old theme. The
# theme-aware _chart_theme() is the single source; these are removed.)

#: Legend. Two things were wrong with it.
#: (1) Anchored at y=1.02, top-right — exactly where Plotly puts the modebar,
#:     so the toolbar sat on top of the series names on every hover.
#: (2) Its font dict named a size and family but NO colour, which makes Plotly
#:     fall back to its own default ink rather than inheriting the layout font
#:     — invisible on Paper. The colour is now supplied per theme in
#:     chart_layout(), which is the only place that knows which theme is on.
#: It now sits BELOW the plot, right-aligned: clear of the toolbar, clear of
#: the y-axis, and reading as a caption to the chart rather than a header.
#: It stands on the figure's bottom edge (``yref="container"``), not at a
#: distance under the axis: Plotly then keeps room for the legend as it is drawn
#: at that width, so a legend that wraps to two or three rows on a phone takes
#: its rows from the plot instead of being pushed up over it (see chart_layout).
PLOTLY_LEGEND = dict(
    orientation="h",
    yref="container",
    yanchor="bottom",
    y=0,
    xanchor="right",
    x=1,
    font=dict(size=12, family="JetBrains Mono, monospace"),
    bgcolor="rgba(0,0,0,0)",
    itemsizing="constant",
)
#: Plot margins. `t` is set per-figure by ``chart_layout`` — a legend anchored
#: at y=1.02 needs room ABOVE the plot area to sit in, and the single fixed
#: t=20 this used to be clipped every legended chart in the app while wasting
#: the same 20px on every chart without one.
PLOTLY_MARGIN = dict(t=28, l=60, r=24, b=38)
#: Axis to legend, in px: the bottom margin of a legended chart. Plotly adds the
#: legend's own drawn height under it, whatever the width wraps it to.
LEGEND_GAP = 30

# ── The one Plotly config, passed to EVERY st.plotly_chart in the app ────────
# This existed as PLOTLY_MODEBAR and was never wired to a single call site, so
# all twenty charts rendered Plotly's stock toolbar — including the Plotly
# logo, a link out to plotly.com, and buttons for lasso/box-select that do
# nothing in a read-only research view. It was the one element in the app that
# visibly belonged to another product.
#
# What survives is what a research reader actually uses: zoom, pan, reset, and
# a PNG export named after the chart. Everything else is removed, the logo with
# it. `displayModeBar="hover"` keeps the toolbar out of the composition until
# the pointer is inside the panel.
PLOTLY_CONFIG = dict(
    displaylogo=False,
    # 1,30,485, not 130,485: an axis and a hover group as the figures beside them do.
    locale="en-IN",
    locales={"en-IN": {"format": {"grouping": [3, 2, 2, 2, 2]}}},
    displayModeBar="hover",
    modeBarButtonsToRemove=[
        "lasso2d", "select2d", "autoScale2d", "toggleSpikelines",
        "hoverClosestCartesian", "hoverCompareCartesian", "zoom3d", "pan3d",
        "orbitRotation", "tableRotation", "resetCameraDefault3d",
        "resetCameraLastSave3d", "hoverClosest3d",
    ],
    toImageButtonOptions=dict(format="png", scale=2, filename="tattva-chart"),
    scrollZoom=False,
    doubleClick="reset",
    responsive=True,
)

#: Back-compat alias. Anything still importing the old name gets the new
#: config rather than a second, divergent one.
PLOTLY_MODEBAR = PLOTLY_CONFIG


def chart_layout(
    height: int = 360,
    show_legend: bool = True,
    margin: dict | None = None,
    responsive: bool = False,
) -> dict:
    """Return a base Plotly layout dict for the Obsidian Quant theme.

    Args:
        height: Fixed pixel height for the chart.
        show_legend: Whether to show the legend.
        margin: Custom margin dict.
        responsive: If True, adds CSS-based responsive sizing via autosize.
    """
    ct = _chart_theme()
    # Legended charts need headroom for the legend anchored above the plot
    # area; unlegended ones should not pay for it.
    _margin = dict(PLOTLY_MARGIN)
    if show_legend:
        # The legend stands on the figure's bottom edge and Plotly adds its drawn
        # height to this margin, so `b` is only the strip between the axis and
        # the legend: the dates, then the legend's first row, as before.
        # It used to be placed under the axis in a fixed 58px gutter, which
        # holds one row. A legend that wrapped (a phone, or a turn to landscape)
        # did not fit; Plotly pulled it back inside the figure, over the lowest
        # pane and its dates, and after a turn kept the margin of the old width.
        _margin["b"] = LEGEND_GAP
    else:
        _margin["t"] = 12
    base = dict(
        height=height,
        showlegend=show_legend,
        legend=({**PLOTLY_LEGEND,
                 "font": {**PLOTLY_LEGEND["font"], "color": ct["font_color"]}}
                if show_legend else None),
        # PAINT THE CANVAS, never leave it transparent.
        #
        # These were rgba(0,0,0,0). A transparent Plotly canvas renders nothing
        # of its own and shows whatever sits behind it, so the chart ground was
        # never actually chosen by this app — it was inherited. On a device
        # whose SYSTEM theme is light, any light bleed from the browser or from
        # a Streamlit surface that has not been overridden lands inside the plot
        # area, and Slate renders with pale patches behind dark-theme ink.
        #
        # Painting it with `panel_bg()` makes the ground explicit AND keeps it
        # appearance-aware, which is the part a blanket "force dark" would get
        # wrong: panel_bg() is #1C2025 under Slate and #FFFFFF under Paper, so
        # Paper stays light on a dark-mode device by exactly the same mechanism
        # that keeps Slate dark on a light-mode one. The device preference stops
        # being consulted in either direction.
        paper_bgcolor=panel_bg(),
        plot_bgcolor=panel_bg(),
        font=dict(family="JetBrains Mono, monospace", color=ct["font_color"], size=12),
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor=ct["hover_bg"],
            font=dict(family="JetBrains Mono, monospace", size=14, color=ct["hover_text"]),
            bordercolor=ct["hover_border"],
            align="left",
        ),
        margin=margin or _margin,
        spikedistance=-1,
        # Colourway: any trace that does not name a colour draws from the app's
        # own semantic ramp instead of Plotly's default D3 category-10 (the
        # orange/purple/brown sequence that reads as a different product).
        # Resolved per render, not from the import-time COLOR_* constants, so
        # an unnamed trace follows the active theme like every named one.
        colorway=[chart_color(n) for n in
                  ("accent", "violet", "slate", "amber", "emerald", "rose")],
    )
    if responsive:
        base["autosize"] = True
    return base


#: Axis type. One family, one size, one colour across every plot — the same
#: mono the tables and cards use, at the app's --fs-3xs (12px) tick / --fs-2xs
#: (12px) title tiers, so a chart's axis labels are visibly the same kind of
#: text as a table's column headers rather than Plotly's default sans.
_AXIS_TICK_FONT = dict(size=12, family="JetBrains Mono, monospace")
_AXIS_TITLE_FONT = dict(size=12, family="JetBrains Mono, monospace")


def style_axes(fig, y_title: str = "", x_title: str = "", y_range=None, row=None, col=None) -> None:
    """Apply the app's one axis grammar to a Plotly figure.

    Ticks and axis titles share the data face at the app's own micro sizes;
    titles are a step dimmer than the ticks they label, because the number is
    the reading and the unit is the caption. The crosshair is a hairline in
    the theme's spike colour, and — critically — it now reads from the theme,
    so on Paper it is a dark hairline rather than the white one that was
    invisible against a white panel.
    """
    kw = {}
    if row is not None:
        kw["row"] = row
    if col is not None:
        kw["col"] = col

    ct = _chart_theme()
    fig.update_xaxes(
        showgrid=True,
        gridcolor=ct["grid"],
        gridwidth=0.5,
        zeroline=False,
        linecolor=ct["axis_line"],
        title_text=x_title or None,     # none, not "": Plotly keeps ~40px under the axis for any
                                        # title but its own default, an empty one too
        title_font=dict(**_AXIS_TITLE_FONT, color=ct["tick"]),
        tickfont=dict(**_AXIS_TICK_FONT, color=ct["tick"]),
        # Crosshair. It was rendering as a hard white rule across the plot,
        # which is the loudest mark on the panel and belongs to no part of the
        # design system. A crosshair is a pointer, not a series: sub-pixel
        # weight, dotted, and at the theme's own low-alpha spike colour.
        showspikes=True,
        spikemode="across",
        spikesnap="cursor",
        spikethickness=1,
        spikedash="dash",
        spikecolor=ct["spike"],
        **kw,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=ct["grid"],
        gridwidth=0.5,
        zeroline=True,
        zerolinecolor=ct["grid_zero"],
        zerolinewidth=1,
        linecolor=ct["axis_line"],
        title_text=y_title,
        title_font=dict(**_AXIS_TITLE_FONT, color=ct["tick"]),
        range=y_range,
        tickfont=dict(**_AXIS_TICK_FONT, color=ct["tick"]),
        hoverformat=".2f",
        # NO horizontal spike. A second crosshair arm doubles the ink for a
        # reading the gridlines already give, and in `x unified` hover mode
        # Plotly draws it as a hard opaque rule regardless of the alpha asked
        # for — the solid white line across the plot. One dashed vertical
        # crosshair is the whole crosshair now.
        showspikes=False,
        # (6) A FIXED standoff between the axis title and its tick labels.
        # Plotly otherwise sets it from each subplot's widest tick label, so a
        # stacked figure whose rows carry different magnitudes ("0.5" vs
        # "-100") puts each row's y-title at a different x — the small
        # misalignment down the left edge of the convergence chart.
        title_standoff=14,
        **kw,
    )
    # ── Crosshair, enforced on EVERY x-axis ──────────────────────────────
    # This is why the white line survived three attempts to style it. The
    # spike settings above are applied with `row=`/`col=`, which addresses one
    # subplot's axis. On a stacked figure with `shared_xaxes=True` the visible
    # spike is drawn from a DIFFERENT axis object than the ones being updated,
    # so it kept Plotly's default — an opaque white rule — no matter what the
    # per-row call said. A row-less update writes every x-axis in the figure.
    fig.update_xaxes(
        showspikes=True, spikemode="across", spikesnap="cursor",
        spikethickness=1, spikedash="dot", spikecolor=ct["spike"],
    )
    fig.update_yaxes(showspikes=False)

    # Backfill a 2-decimal hover on every visible trace. style_axes runs after
    # all traces are added and right before st.plotly_chart on every chart, so
    # this is the one place that fixes hover precision for ALL plots at once.
    apply_default_hover(fig)


def apply_default_hover(fig, precision: int = 2) -> None:
    """Give every visible trace a 2-decimal hover, robustly.

    We do NOT rely on a d3 number format inside the hovertemplate
    (``%{y:.2f}``): under ``hovermode="x unified"`` Plotly leaves that format
    UNAPPLIED and the hover leaks full float precision (e.g.
    "Consensus (50/50): -0.3687992004699925"). Instead the values are
    pre-formatted to strings in Python and stashed in ``customdata``, then the
    template just inserts the finished string (``%{customdata[0]}``) — no
    client-side number formatting involved, so it cannot be ignored.

    Idempotent-ish: skips ``hoverinfo="skip"`` fills. Traces that already carry
    a hover string via ``customdata`` (i.e. previously processed) are re-set
    safely. Keeps the marker ``text`` label (e.g. the hero "S. Buy"/"Hold") and
    the trace name when present.
    """
    for tr in fig.data:
        if getattr(tr, "hoverinfo", None) == "skip":
            continue
        # Preserve two kinds of intentional templates:
        #  • "%{x…}" — traces that show the X value on hover (e.g. the precedent
        #    Z-vs-forward scatter, "Z: %{x:.2f}"); those run in closest mode where
        #    d3 formats fine and the X is the point of the hover.
        #  • "%{customdata…}" — already pre-formatted (by us on a prior pass, so
        #    this stays idempotent across multi-row style_axes calls, or by a
        #    caller that wants a custom label with a clipped value).
        # Everything else (bare traces, and signal lines whose %{y:.2f} silently
        # fails under x-unified) we (re)format via customdata below.
        _ht = getattr(tr, "hovertemplate", None)
        if _ht and ("%{x" in _ht or "%{customdata" in _ht):
            continue
        # A bar lying down carries its figure on x and its name on y: the figure is x, and the hover names the bar
        # ("GOLDIETF: −0.28"). Formatting y gave "—", the name read as a missing number.
        lying = getattr(tr, "type", "") == "bar" and getattr(tr, "orientation", None) == "h"
        y = getattr(tr, "x" if lying else "y", None)
        if y is None:
            continue
        cd = []
        for v in y:
            try:
                if v is None or (isinstance(v, float) and v != v):
                    cd.append("—")
                else:
                    cd.append(_zero_unsigned(f"{float(v):,.{precision}f}".replace("-", "\u2212")))   # the typographic minus; 12,601.80 as the axis
            except (TypeError, ValueError):
                cd.append("—")           # non-numeric (category/text) → dash
        try:
            tr.customdata = [[s] for s in cd]
        except (ValueError, TypeError):
            continue
        has_text = getattr(tr, "text", None) is not None
        name = getattr(tr, "name", None)
        if lying:
            tr.hovertemplate = ("%{y} · %{text}<extra></extra>" if has_text
                                else "%{y}: %{customdata[0]}<extra></extra>")
        elif has_text:
            tr.hovertemplate = "%{customdata[0]} · %{text}<extra></extra>"
        elif name:
            tr.hovertemplate = "%{fullData.name}: %{customdata[0]}<extra></extra>"
        else:
            tr.hovertemplate = "%{customdata[0]}<extra></extra>"


# ── Sidebar pop-up guard ─────────────────────────────────────────────────────
# On a screen narrower than 768px Streamlit collapses the sidebar on any press
# outside it, so a tap dismisses the rail. A date picker's calendar is drawn in
# a pop-up layer outside the sidebar's DOM, so the first tap on a day or a month
# arrow counted as "outside" and the rail closed under the user's finger.
# Dropdown menus never had the problem: they stop their own presses before
# Streamlit's document-level listener sees them. This makes every pop-up do the
# same, and only below 768px, where that listener acts. The iframe only hands
# the listener to the page (so it outlives the iframe) and takes no space; the
# CSS rule for `.unseen` lifts it out of the layout.
_POPOVER_GUARD_JS = (  # no double quotes: it is embedded in one below
    "(function(){if(window.__sidebarPopoverGuard)return;window.__sidebarPopoverGuard=true;"
    "document.body.addEventListener('mousedown',function(e){var t=e.target;"
    "if(window.innerWidth<768&&t&&t.closest&&t.closest('[data-baseweb=popover]'))"
    "e.stopPropagation();});"
    # On a phone the open rail covers the page, so a run started from it closes it.
    "document.body.addEventListener('click',function(e){var t=e.target;"
    "if(window.innerWidth<768&&t&&t.closest&&t.closest('[data-testid=stSidebar] button[kind^=primary]'))setTimeout(function(){"
    "var b=document.querySelector('[data-testid=stSidebarCollapseButton] button');if(b)b.click();},150);});"
    # A new query string on the same page replaces its history entry, so Back leaves the page in one press.
    "var h=window.history,p=h.pushState;h.pushState=function(s,x,u){"
    "var n=new URL(u||'',window.location.href);"
    "return (n.pathname===window.location.pathname?h.replaceState:p).call(h,s,x,u);};"
    # Streamlit's file input carries no name for a screen reader; its visible zone does not count as one.
    "setInterval(function(){document.querySelectorAll('[data-testid=stFileUploaderDropzoneInput]:not([aria-label])')"
    ".forEach(function(e){e.setAttribute('aria-label','Choose files to upload');});},1000);})();"
)
_POPOVER_GUARD_HTML = (
    "<script>(function(){try{var d=window.parent.document;"
    "if(d.getElementById('sidebar-popover-guard'))return;"
    "var s=d.createElement('script');s.id='sidebar-popover-guard';"
    's.textContent="' + _POPOVER_GUARD_JS + '";'
    "d.head.appendChild(s);}catch(e){}})();</script>"
)


def unseen(script: str) -> None:
    """Run ``script`` in the page without taking room: the mark before it lifts both out of the layout."""
    from streamlit.components.v1 import html as _html

    st.markdown('<span class="unseen"></span>', unsafe_allow_html=True)
    _html(script, height=0)


def _guard_sidebar_popovers() -> None:
    """Keep the sidebar open while a pop-up drawn from it (a calendar) is used."""
    unseen(_POPOVER_GUARD_HTML)


# ── Turn guard ───────────────────────────────────────────────────────────────
# Chrome on an iPad can keep the page's old width after a turn (or after a turn made while its tab was in the background):
# the window is 1180 wide, the page is still laid out at 820 and the rest is blank. Asking it to measure again, which is
# all this did before, gets the old width again. So the window's own size (outerWidth) is compared with the page's: when the window
# has changed and the page has not, the page that frames this one is given the width in numbers and its frame the height, in one
# step so that the page is drawn once, and both are taken back at the turn back. The host's ground is the page's own
# colour meanwhile, not white. A width that does not take, or that shrinks the page, is put
# back and not tried again. Touch screens only; a pinch or a chosen text size changes neither side of the comparison.
# Add ?turncheck to an app's address for a box that shows what the device reports.
_TURN_GUARD_JS = (  # no double quotes or backslashes: it is embedded in a string below
    "(function(){if(window.__turnGuard)return;window.__turnGuard=true;"
    "if(!window.matchMedia('(pointer: coarse)').matches)return;"
    "var T=window,F=null;try{if(window.top!==window&&window.top.document&&window.top.document.documentElement){"
    "T=window.top;F=window.frameElement;}}catch(e){T=window;F=null;}"
    "var R=document.documentElement,said='',tried='',busy=false,was=null,good=null,base=0;"
    "function now(){return{W:T.outerWidth||0,H:T.outerHeight||0,w:R.clientWidth,h:R.clientHeight};}"
    "function near(a,b){return Math.abs(a-b)<40;}"
    "function meta(){return T.document.querySelector('meta[name=viewport]');}"
    "function put(c){var m=meta();if(m){if(was===null)was=m.content;m.content=c;}}"
    "function back(){var m=meta();if(m&&was!==null&&m.content!==was)m.content=was;"
    "if(F)F.style.maxHeight=F.style.maxWidth='';}"
    "function level(){var s=T.document.scrollingElement;if(s&&s.scrollLeft)s.scrollLeft=0;}"
    "function ground(){var a=document.querySelector('.stApp'),c=a&&getComputedStyle(a).backgroundColor;"
    "if(c&&T.document.documentElement.style.backgroundColor!==c){"
    "T.document.documentElement.style.backgroundColor=c;"
    "if(T.document.body)T.document.body.style.backgroundColor=c;}}"
    "function keep(){good=now();tried='';busy=false;}"
    "function look(){var n=now();ground();if(busy||!n.W||!n.w)return;if(!good){good=n;base=n.w;return;}"
    "var id=n.W+'x'+n.H;if(near(n.W,good.W)){if(F&&F.style.maxHeight&&!near(n.H,good.H)){"
    "F.style.maxHeight=(n.H-good.H+good.h)+'px';good=now();}else if(near(n.w,good.w)?near(n.H,"
    "good.H):tried!==id)good=n;return;}"
    "if(!near(n.w,good.w)){if(tried!==id)good=n;return;}"
    "if(tried===id)return;busy=true;setTimeout(function(){fix(n.W,n.H);},90);}"
    "function fix(W,H){var g=good,n=now();if(!near(n.W,W)){busy=false;return look();}if(!near(n.w,g.w)){"
    "said='turned by itself';return keep();}"
    "var want=Math.round(W*g.w/g.W),h=H-(g.H-g.h),t=Date.now();"
    "if(was!==null&&near(want,base)){back();level();wait(function(ok){if(ok){"
    "said='put back in '+(Date.now()-t)+' ms';return keep();}set();});}else set();"
    "function set(){put((was||meta()&&meta().content||'').replace(/width=[0-9a-z.-]+/,'width='+want));if(F){"
    "F.style.maxHeight=h>200?h+'px':'';F.style.maxWidth=want<g.w?want+'px':'';}level();"
    "wait(function(ok){var v=T.visualViewport;if(ok&&!(v&&v.scale<0.9)){"
    "said='set to '+want+' x '+h+' in '+(Date.now()-t)+' ms';keep();return setTimeout(function(){"
    "if(near(T.outerWidth,W)&&!near(now().w,want))no();},400);}"
    "no();});}"
    "function no(){said='could not set '+want+', put back';tried=W+'x'+H;back();good=g;busy=false;}"
    "function wait(done){var k=0;(function step(){if(near(now().w,want))return done(true);"
    "if(++k>12)return done(false);setTimeout(step,40);})();}}"
    "var soon=function(){look();[60,200,500,1300].forEach(function(t){setTimeout(look,t);});};"
    "['resize','orientationchange','pageshow','focus'].forEach(function(e){T.addEventListener(e,soon);"
    "if(T!==window)window.addEventListener(e,soon);});"
    "document.addEventListener('visibilitychange',soon);"
    "if(T.visualViewport)T.visualViewport.addEventListener('resize',soon);"
    "look();setInterval(look,1000);"
    "if((T.location.search+window.location.search).indexOf('turncheck')>=0){var b=document.createElement('pre');"
    "b.id='turn-check';"
    "b.style.cssText='position:fixed;left:8px;top:8px;z-index:999999;margin:0;padding:10px;background:#fff;"
    "color:#111;border:1px solid #111;font:13px/1.5 monospace';"
    "document.body.appendChild(b);setInterval(function(){var n=now(),v=T.visualViewport||{},m=meta();"
    "b.textContent=['window '+n.W+' x '+n.H,'page '+n.w+' x '+n.h,"
    "'host '+T.document.documentElement.clientWidth+' x '+T.document.documentElement.clientHeight,"
    "'seen '+Math.round(v.width)+' x '+Math.round(v.height)+' at '+(v.scale||1).toFixed(2),"
    "'screen '+screen.width+' x '+screen.height+' '+((screen.orientation||{}).type||''),"
    "'line '+(m?m.content.slice(0,40):'none'),'guard '+(said||'waiting')].join(String.fromCharCode(10));},500);}"
    "})();"
)


# ── What this browser last chose ─────────────────────────────────────────────
# A refresh starts a new session, which used to bring back Paper whatever had been chosen. The choice is a cookie of the
# app's own page. Nothing private goes in one: a name is kept as a short code (see the caller).
#: Not the "parivar_appearance" of before 30 Dec 2026: that one was written for everyone, chosen or not, and said Paper.
_KEPT_APPEARANCE = "parivar_look"


def kept_choice(name: str) -> str:
    """What this browser last kept under ``name``, or nothing."""
    try:
        return str(st.context.cookies.get(name, "") or "")
    except Exception:  # noqa: BLE001 — no browser (a test, a bare script)
        return ""


def keep_choice(name: str, value: str) -> None:
    """Keep ``value`` under ``name`` in this browser for a year. Letters, digits, - and _ only."""
    name, value = (re.sub(r"[^A-Za-z0-9_-]", "", str(x)) for x in (name, value))
    unseen("<script>try{window.parent.document.cookie="
          f"'{name}={value}; path=/; max-age=31536000; SameSite=Lax';}}catch(e){{}}</script>")


def kept_appearance(options: "tuple[str, ...]") -> str:
    """The appearance this browser last chose, or the first of ``options``."""
    kept = kept_choice(_KEPT_APPEARANCE)
    return kept if kept in options else options[0]


def keep_view(name: str, key: str, options, default) -> None:
    """Carry the choice held under session key ``key`` over a refresh. Call at the top of every run.

    The browser is read once, when the session starts: after that the session is right and the
    cookie it opened with is old. ``default`` is what the page shows when nothing is chosen.
    """
    ss, seen = st.session_state, f"_kept_{name}"
    if seen not in ss and key not in ss:
        code = kept_choice(name)
        back = [o for o in options if code and re.sub(r"[^A-Za-z0-9_-]", "", str(o)) == code]
        if back:
            ss[key] = back[0]
    ss[seen] = ss[key] if ss.get(key) in list(options) else default
    keep_choice(name, ss[seen])


def keep_day(name: str, key: str, today: _date, first: _date, default: "_date | None" = None) -> None:
    """Carry the date input ``key`` over a refresh, until the end of the day it was chosen on.

    A date kept for longer would open the app tomorrow on an old day, looking like today's
    reading. Call at the top of every run; the input itself takes no value, only ``key``. A date
    input that was off the page for a run gets its date back too.
    """
    ss, seen = st.session_state, f"_kept_{name}"
    if key not in ss:
        day, on = ss.get(seen) or (None, None)
        if seen not in ss:
            try:
                day, on = (datetime.strptime(x, "%Y%m%d").date() for x in kept_choice(name).split("-"))
            except ValueError:                                   # nothing kept, or not a pair of dates
                pass
        ss[key] = day if day and on == today and first <= day <= today else (default or today)
    if (ss.get(seen) or (None,))[0] != ss[key]:
        ss[seen] = (ss[key], today)
    if isinstance(ss[key], _date):
        keep_choice(name, f"{ss[key]:%Y%m%d}-{ss[seen][1]:%Y%m%d}")


def keep_pick(name: str, key: str, options, default) -> None:
    """Carry the select box ``key`` over a refresh. Call at the top of every run.

    Unlike ``keep_view`` it sets the box: the box itself takes no ``index``. A box that was off the
    page for a run (another mode, another universe) gets its choice back too.
    """
    ss, seen = st.session_state, f"_kept_{name}"
    options = list(options)
    if ss.get(key) not in options:
        last = ss.get(seen)
        if seen not in ss:
            code = kept_choice(name)
            last = next((o for o in options if code and re.sub(r"[^A-Za-z0-9_-]", "", str(o)) == code), None)
        ss[key] = last if last in options else default
    ss[seen] = ss[key]
    keep_choice(name, ss[seen])


# ── Touch guard ──────────────────────────────────────────────────────────────────
# A finger moved over a chart was taken for a zoom, and the page stood still. Now it moves the page, and a tap shows the
# chart's figures until the next touch (the browser says the mouse has left as the finger lifts, which took them away; so it
# is with the hint of a (?)). Zoom or Pan pressed in a chart's toolbar gives that chart to the finger, and pressed again gives
# the page back. A mouse is as it was. A page chosen from the rail closes it on a phone and on a small iPad, which calls
# itself a Mac. No button shows a mouse's hint under a finger: an iPhone may spend the first tap on it.
_TOUCH_GUARD_JS = (  # no double quotes: it is embedded in one below
    "(function(){if(window.__touchGuard)return;window.__touchGuard=true;"
    "var at=null,finger=false,held=null,HINT='[data-testid=stTooltipHoverTarget],.js-plotly-plot .nsewdrag';"
    "function near(e,q){return e.target&&e.target.closest?e.target.closest(q):null;}"
    "function chart(e){var d=near(e,'.js-plotly-plot .draglayer');return d&&!d.closest('.js-plotly-plot').__finger;}"
    "document.addEventListener('pointerdown',function(e){var h=held;at=e.target;finger=e.pointerType==='touch';held=null;"
    "if(h&&!h.contains(at))h.dispatchEvent(new MouseEvent('mouseout',{bubbles:true,relatedTarget:document.body}));},true);"
    "window.addEventListener('touchstart',function(e){if(chart(e))e.stopImmediatePropagation();},{capture:true,passive:true});"
    "window.addEventListener('mousedown',function(e){if(finger&&chart(e))e.stopImmediatePropagation();},true);"
    "window.addEventListener('mouseover',function(e){if(finger&&near(e,'button'))e.stopImmediatePropagation();},true);"
    "window.addEventListener('mouseout',function(e){var h=finger&&e.isTrusted&&near(e,HINT);"
    "if(h&&at&&h.contains(at)){held=h;e.stopImmediatePropagation();}},true);"
    "document.addEventListener('click',function(e){var b=near(e,'.js-plotly-plot .modebar-btn');"
    "if(b&&finger){var g=b.closest('.js-plotly-plot'),v=b.getAttribute('data-attr')==='dragmode'?b.getAttribute('data-val'):'';"
    "g.__finger=v&&g.__finger!==v?v:'';}"
    "if(window.innerWidth<768&&near(e,'[data-testid=stSidebarNavLink]'))setTimeout(function(){"
    "var c=document.querySelector('[data-testid=stSidebar][aria-expanded=true] [data-testid=stSidebarCollapseButton] button');"
    "if(c)c.click();},150);},true);"
    "})();"
)


# ── The band over the page ───────────────────────────────────────────────────────
# With the menu folded, its button has a band of its own, and the band was empty: scrolled down, nothing on the screen said which page
# this was, at what price, or how fresh. The band names the page. Once the bar at the head of the page has gone under it, it shows that
# bar's own figure, the fact or two the app marked for it, its status, and a way back up. It copies what is drawn, so it cannot say anything the page does not.
_BAND_JS = (  # no double quotes or backslashes: it is embedded in one below
    "(function(){if(window.__pageBand)return;window.__pageBand=true;var D=document,B=null,due=0;"
    "function q(s,e){return (e||D).querySelector(s);}"
    "function make(){B=D.createElement('div');B.className='page-band';"
    "B.innerHTML=`<span class='pb-page'></span><span class='pb-now'></span><button type='button' class='pb-up'>"
    "<svg viewBox='0 0 24 24' aria-hidden='true'><path d='M12 19V5M5.5 11.5 12 5l6.5 6.5'/></svg></button>`;"
    "q('.pb-up',B).setAttribute('aria-label','Back to the top');"
    "q('.pb-up',B).addEventListener('click',function(){var m=q('[data-testid=stMain]'),"
    "s=window.matchMedia('(prefers-reduced-motion: reduce)').matches;if(m)m.scrollTo({top:0,behavior:s?'auto':'smooth'});});"
    "D.body.appendChild(B);}"
    "function page(){var a=q('[data-testid=stSidebarNavLink][aria-current=page]'),s=a&&a.querySelectorAll('span,p'),i;"
    "for(i=s?s.length-1:-1;i>=0;i--)if(!s[i].closest('[data-testid=stIconMaterial]')&&s[i].textContent.trim())"
    "return s[i].textContent.trim();var m=q('.nav-brand .mark');return m&&q('[data-testid=stMain] .command-bar')?m.textContent.trim():'';}"
    "function draw(){due=0;if(!B||!B.isConnected)make();var on=!!q('[data-testid=stExpandSidebarButton]')&&!q('.st-key-head,.st-key-gate'),"
    "c=q('[data-testid=stMain] .command-bar'),h=q('[data-testid=stHeader]'),n=page(),t=q('.pb-page',B),w=q('.pb-now',B),x='',i,e;"
    "B.classList.toggle('alone',!q('[data-testid=stSidebarNavLink]'));B.classList.toggle('on',on&&!!n);if(!on)return;if(t.textContent!==n)t.textContent=n;"
    "var past=!!c&&c.getBoundingClientRect().bottom<=h.getBoundingClientRect().bottom+1,m=q('[data-testid=stMain]');"
    "if(c){var K=c.querySelectorAll('.cb-meta'),Q=q('.cb-quote',c),F='';if(Q)x=Q.outerHTML;for(i=0;i<K.length;i++){"
    "var k=q('.k',K[i]),v=q('.v',K[i]),z=q('.cb-short',K[i]),y=q('.cb-brief',K[i]);if(!k||!v)continue;"
    "if(K[i].classList.contains('lead'))F+='<span class=pb-fact><span class=pb-k>'+(z||k).innerHTML+'</span>'+(y?'<span class=pb-full>'+v.innerHTML+'</span><span class=pb-brief>'+y.innerHTML+'</span>':v.innerHTML)+'</span>';"
    "else if(!Q&&!x&&/^(as of|date)$/i.test(k.textContent))x='<span class=pb-date>'+v.innerHTML+'</span>';}"
    "x+=F;e=q('.cb-status .chip',c);if(e)x+=e.outerHTML;"
    "e=q('.cb-instrument .sym',c);if(e)x='<span class=pb-sym>'+e.innerHTML+'</span>'+x;"
    "B.classList.toggle('keep',c.classList.contains('keep'));}"
    "w.classList.toggle('two',x.split('pb-fact').length>2);if(w.__x!==x){w.__x=x;w.innerHTML=x;}"
    "B.classList.toggle('past',past);B.classList.toggle('down',past||(!c&&!!m&&m.scrollTop>400));}"
    "function soon(){if(!due)due=setTimeout(draw,60);}"
    "D.addEventListener('scroll',soon,{capture:true,passive:true});window.addEventListener('resize',soon);"
    "new MutationObserver(function(l){for(var i=0;i<l.length;i++)if(!B||!B.contains(l[i].target)){soon();return;}})"
    ".observe(D.body,{childList:true,subtree:true,characterData:true,attributes:true,attributeFilter:['aria-current','aria-expanded']});"
    "draw();})();"
)


# A page is changed in one cut. Streamlit wipes the old page the moment the new one starts, so every change went through an empty screen,
# with the footer thrown up it and the parts of the new page arriving one by one. The browser holds its last picture (a view
# transition with no animation) until the new page fills the screen; the menu's mark moves at the press. The same for the appearance.
# The typefaces are kept in the head: the stylesheet is sent again at each change, and they went with it for a moment.
_HOLD_JS = (  # no double quotes or backslashes: it is embedded in one below
    "(function(){if(window.__pageHold)return;window.__pageHold=true;var D=document,H=null;"
    "function q(s,e){return (e||D).querySelector(s);}function all(s,e){return [].slice.call((e||D).querySelectorAll(s));}"
    "function tape(){all('.tt-track').forEach(function(t){t.getAnimations().forEach(function(a){if(a.playState==='running')a.startTime=0;});});}"
    "function fonts(){if(q('[data-kept]'))return;var f='',l;all('style').forEach(function(s){var c=s.textContent;"
    "(c.match(/@import url[(]'[^']+'[)]/g)||[]).forEach(function(u){l=D.createElement('link');l.rel='stylesheet';l.setAttribute('data-kept','');l.href=u.slice(13,-2);D.head.appendChild(l);});"
    "f+=(c.match(/@font-face *[{][^}]+[}]/g)||[]).join('');});if(f){l=D.createElement('style');l.setAttribute('data-kept','');l.textContent=f;D.head.appendChild(l);}}fonts();"
    "D.addEventListener('animationstart',function(e){if(e.target.classList&&e.target.classList.contains('tt-track'))tape();},true);"
    "function drawn(){var m=q('[data-testid=stMain]'),h=window.innerHeight,low=0,ok=true,old=false;if(!m)return false;"
    "all('[data-testid=stElementContainer]',m).forEach(function(e){if(q('.app-footer',e))return;var r=e.getBoundingClientRect();"
    "if(r.height>1&&r.bottom>low)low=r.bottom;if(r.top<h&&r.bottom>0){if(e.getAttribute('data-stale')==='true')old=true;"
    "if(q('[data-testid=stPlotlyChart]',e)){var g=q('.main-svg',e);if(!g)ok=false;else if(H&&H.inks&&H.inks.get(g)&&H.inks.get(g)===g.style.background)old=true;}}});"
    "if(q('[data-testid=stMain] [data-testid=stSkeleton]'))ok=false;return {ok:ok,full:low>=h,old:old};}"
    # The appearance can take two runs, with a pause between them: it is changed when its colours are in and nothing in sight is of the old one.
    "function paper(){return getComputedStyle(D.documentElement).getPropertyValue('--bg');}"
    "function tick(){var h=H;if(!h)return;var t=performance.now()-h.t,a=q('[data-testid=stApp]'),s=a?a.getAttribute('data-test-script-state'):'';"
    "if(s==='running')h.ran=true;if(h.bar&&h.bar!==q('[data-testid=stMain] .command-bar'))h.gone=true;"
    "if(h.to)h.gone=h.ran&&!!q(h.to);if(s==='running')h.calm=0;else if(!h.calm)h.calm=t;"
    "var over=h.ran&&s!=='running'&&(h.page?!h.to||h.gone:t-h.calm>400),d=(h.gone||over||(!h.page&&paper()!==h.bg))?drawn():null,go=t>2500||(t>h.max&&(!h.page||(h.gone&&q('[data-testid=stMain] .command-bar'+(h.to?','+h.to:'')))))||(d&&d.ok&&(over||(h.page?h.gone&&d.full&&!(h.to&&d.old):!d.old)));"
    "if(go){H=null;tape();D.documentElement.classList.remove('held');h.done();}else setTimeout(tick,16);}"
    "function note(h){h.calm=0;h.bg=paper();h.inks=new Map();if(!h.page)all('[data-testid=stMain] .main-svg').forEach(function(g){h.inks.set(g,g.style.background);});}"
    "function hold(page,max,to){if(H){H.to=to;H.t=performance.now();H.page=page;H.ran=H.gone=false;H.bar=q('[data-testid=stMain] .command-bar');note(H);return;}"
    "if(!D.startViewTransition||D.visibilityState!=='visible')return;D.documentElement.classList.add('held');"
    "var h={page:page,max:max,to:to,t:performance.now(),bar:q('[data-testid=stMain] .command-bar'),done:function(){}};note(h);H=h;"
    "var v=D.startViewTransition(function(){return new Promise(function(ok){h.done=ok;tick();});}),no=function(){};"
    "v.ready.catch(no);v.finished.catch(no);v.updateCallbackDone.catch(no);}"
    "D.addEventListener('click',function(e){if(e.button||e.metaKey||e.ctrlKey||e.shiftKey||!e.target.closest)return;"
    "var a=e.target.closest('[data-testid=stSidebarNavLink]'),b=e.target.closest('[class*=st-key-][class*=appearance] button,[class*=st-key-][class*=theme] button,.st-key-my_look button'),r=e.target.closest('[class*=st-key-rail_] button');"
    "if(r){if(!r.closest('[class*=st-key-rail-][class*=-on]'))hold(true,1000,'.st-key-page-'+(r.closest('[class*=st-key-rail_]').className.match(/st-key-rail_([a-z]+)/)||[])[1]);return;}"
    "if(a){if(a.getAttribute('aria-current')==='page')return;all('[data-testid=stSidebarNavLink][aria-current]').forEach(function(o){o.removeAttribute('aria-current');});"
    "a.setAttribute('aria-current','page');hold(true,1000);}"
    "else if(b&&!/Active$/.test(b.getAttribute('data-testid')||''))hold(false,2500);},true);})();"
)


def one_stays(key: str, start, then=None):
    """For a segmented control, as its ``on_change`` and in place of its ``default``: the lit segment pressed again stays lit.
    Streamlit gives None for that press, so none was marked and the page fell back to the first choice. With a ``default``
    as well Streamlit prints a developer's warning on the page, so the first choice is put in the session here."""
    ss = st.session_state
    if ss.get(key) is None:
        ss[key] = start
    ss[f"_one_{key}"] = ss[key]

    def put() -> None:
        if ss.get(key) is None:
            ss[key] = ss[f"_one_{key}"]
        if then:
            then()
    return put


def _page_guards(theme: str) -> None:
    """What every page carries: the sidebar pop-up guard, the turn guard and the kept appearance."""
    _guard_sidebar_popovers()
    unseen(
        "<script>(function(){try{var d=window.parent.document;"
        "if(d.getElementById('turn-guard'))return;var s=d.createElement('script');s.id='turn-guard';"
        's.textContent="' + _TURN_GUARD_JS + _TOUCH_GUARD_JS + _BAND_JS + _HOLD_JS + '";d.head.appendChild(s);}catch(e){}})();</script>')
    keep_choice(_KEPT_APPEARANCE, "Paper" if theme == "light" else "Slate")


@lru_cache(maxsize=4)
def _lean(css: str) -> str:
    """The stylesheet without its notes, which were near half of it: the browser reads it again at each page."""
    return re.sub(r"\s*\n\s*", "\n", re.sub(r"/\*.*?\*/", "", css, flags=re.S))


def inject_css(theme: str = "dark") -> None:
    """Inject the Obsidian Quant Terminal CSS into the Streamlit app.

    Loads from external theme.css file for maintainability. theme.css defines
    the canonical DARK token block; when ``theme == "light"`` a second, small
    ``:root { ... }`` override (``LIGHT_TOKENS``) is appended after it — later
    source wins on identical specificity, so this repaints every component
    without touching a single component rule or the DOM. No runtime
    ``document.documentElement`` attribute toggling involved.

    Injects on every render — Streamlit deduplicates identical <style> blocks.
    """
    if CSS_PATH.exists():
        # Explicit UTF-8: theme.css embeds a Devanagari string (प्रज्ञम्) in a
        # content: "..." rule. Path.read_text() with no encoding= falls back to
        # the OS locale encoding, which on many Windows machines is cp1252 (not
        # UTF-8) — that raises UnicodeDecodeError on the non-ASCII bytes and
        # crashes the app on startup before anything else can render.
        css = CSS_PATH.read_text(encoding="utf-8")
    else:
        css = "/* theme.css not found */"

    if theme == "light":
        css += LIGHT_TOKENS

    st.markdown(f"<style>{_lean(css)}</style>", unsafe_allow_html=True)
    _page_guards(theme)


# ── The run's two phases, and the percentage band each one owns ─────────────
# One table, read by the progress bar and matching the phase headings the
# console prints (`log.section(..., phase="PHASE 1")` in app.py). Without it
# the bar showed a percentage and a free-text label with no way to tell which
# phase of the run you were in, while the terminal beside it printed
# "PHASE 2: Curation" — the same run described two different ways.
#
# The bands are closed intervals and must not overlap, because the phase is
# DERIVED from the percentage: that keeps every call site free of a phase
# argument it would have to keep in sync by hand, but it means a call site's
# number decides which phase it is reported under. Phase 1 therefore ends at
# 20 (its "Phase 1 Complete" milestone) and Phase 2 opens at 21.
RUN_PHASES = (
    (1, 0, 20, "Data & Regime"),
    (2, 21, 100, "Curation"),
)


def _phase_of(pct: int) -> "tuple[int, int, str]":
    """Which phase a percentage falls in, as ``(n, total, name)``."""
    for n, lo, hi, name in RUN_PHASES:
        if lo <= pct <= hi:
            return n, len(RUN_PHASES), name
    return len(RUN_PHASES), len(RUN_PHASES), RUN_PHASES[-1][3]


def progress_bar(slot, pct: int, label: str, sub: str = "") -> None:
    """Render the pipeline's progress card into an ``st.empty()`` slot.

    The markup here and the rules in theme.css had drifted apart: the
    stylesheet targeted ``.progress-track > i`` while this emitted a ``<div>``,
    so the fill's width transition never applied and its colour had to be
    inlined. The inline style also carried ``box-shadow: 0 0 10px <colour>`` —
    a glow, on the one element every user watches for a minute on every run,
    in a design system whose stated rule is that nothing glows.

    Now: an ``<i>`` the stylesheet can actually reach, state carried by a
    class rather than an inlined colour, and width the only inline value
    (it is the datum).
    """
    is_complete = pct >= 100
    state = " complete" if is_complete else ""
    n, total, phase = _phase_of(pct)
    slot.markdown(
        f'<div class="progress-card{state}">'
        f'<div class="progress-phase">Phase {n} of {total}'
        f'<span class="pp-name">{html.escape(phase)}</span></div>'
        f'<div class="progress-label">'
        f'<span class="pulse-dot"></span>{html.escape(label)}'
        f'<span class="progress-pct">{int(pct)}%</span>'
        f'</div>'
        + (f'<div class="progress-sub">{html.escape(sub)}</div>' if sub else "")
        + f'<div class="progress-track"><i style="width:{int(pct)}%"></i></div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def apply_chart_theme(fig) -> None:
    """Apply the Obsidian Quant Terminal theme to a Plotly figure (mutates in place)."""
    fig.update_layout(**chart_layout())
    style_axes(fig)


# ── Hover numbers Plotly would print raw ─────────────────────────────────────
# Plotly.js 3.1 (bundled by Streamlit 1.51 and 1.52) rejects a d3 number format
# that pairs the sign flag with a fixed precision — `%{y:+.2f}`, `%{x:+,.2f}`,
# `%{customdata:+.0f}` — and prints the raw float in its place, in every hover
# mode: a tooltip read "Consensus : 0.2295574715461816 · NEUTRAL". Plain formats
# (`.2f`, `,.2f`, `.1%`) are applied. So every signed field is formatted HERE, in
# Python (which reads the same spec), and the template points at the finished
# string in customdata. A numeric x axis with no hover format gets one, so the
# header of a unified hover is "3.755", not "3.754925".
# Called by render_chart_panel on every figure, after all traces are added.
_TPL_FIELD = re.compile(r"%\{([A-Za-z_.]+(?:\[\d+\])?)(?::([^}]*))?\}")
_D3_SPEC = re.compile(r"(?:(.)?([<>=^]))?([+\- ])?([$#])?(0)?(\d+)?(,)?(?:\.(\d+))?(~)?([efgd%])?")


def _fmt_d3(v, spec: str):
    """`v` formatted as d3-format `spec` would, or None when the spec has no Python twin."""
    m = _D3_SPEC.fullmatch(spec)
    if m is None:
        return None
    fill, align, sign, sym, zero, width, comma, prec, trim, typ = m.groups()
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "—" if v is None else str(v)
    if f != f:
        return "—"
    if typ is None:                       # d3's default type: shortest, trailing zeros trimmed
        typ, trim, prec = "g", "~", prec or "12"
    if typ == "d":
        typ, prec = "f", "0"
    py = (f"{fill or '' if align else ''}{align or ''}{sign or ''}{'#' if sym == '#' else ''}"
          f"{zero or ''}{width or ''}{comma or ''}{'.' + prec if prec else ''}{typ}")
    try:
        s = format(f, py)
    except ValueError:
        return None
    if trim:
        tail = ""
        if s.endswith("%"):
            s, tail = s[:-1], "%"
        elif "e" in s:
            s, e = s.split("e", 1)
            tail = "e" + e
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        s += tail
    if sym == "$":
        s = s[0] + "$" + s[1:] if s[:1] in "+- " else "$" + s
    return _zero_unsigned(s.replace("-", "\u2212"))       # the typographic minus, as every family number


def _zero_unsigned(s: str) -> str:
    """A figure that rounds to zero carries no sign, as in the family's tables: "−0.00" is "0.00", "+0.0%" is
    "0.0%". A hover printed "−0.000" for an IC of −0.0004 (Vaaydo's Health chart)."""
    if s[:1] in ("+", "-", "\u2212") and not re.search(r"[1-9]", s.split("e")[0]):
        return s[1:]
    return s


def _is_2d(vals) -> bool:
    try:
        first = vals[0]
    except (TypeError, IndexError, KeyError):
        return False
    return hasattr(first, "__len__") and not isinstance(first, str)


def _field_values(tr, name: str):
    """The per-point values a template field reads, or None."""
    if name.startswith("customdata"):
        cd = getattr(tr, "customdata", None)
        if cd is None:
            return None
        m = re.fullmatch(r"customdata\[(\d+)\]", name)
        if m:
            k = int(m.group(1))
            return [row[k] if _is_2d([row]) and len(row) > k else None for row in cd]
        return list(cd)
    obj = tr
    for part in name.split("."):
        obj = getattr(obj, part, None) if obj is not None else None
    if obj is None or isinstance(obj, (str, int, float)):
        return None
    return list(obj)


def _numeric_floats(vals) -> bool:
    """Do these axis values include a non-integer number (not a date, not a category)?"""
    import numbers
    seen = False
    for v in vals[:500]:
        if isinstance(v, bool) or not isinstance(v, numbers.Real):
            return False
        if float(v) != float(v):
            continue
        if float(v) != round(float(v)):
            seen = True
    return seen


def _has_negative(vals) -> bool:
    """Does a field's per-point data hold a negative number (flat or one level deep)?"""
    import numbers
    for v in (vals or [])[:5000]:
        for x in (v if _is_2d([v]) else [v]):
            if isinstance(x, numbers.Real) and not isinstance(x, bool) and x < 0:
                return True
    return False


def fix_hover_formats(fig) -> None:
    """Pre-format every number a hover or text template would print raw or with a hyphen.

    A signed spec (``+.2f``) Plotly rejects outright. A plain one (``.1f``) it applies, but
    with the ASCII hyphen-minus; where the field can be negative it is formatted here too,
    so the hover carries the typographic minus every family number does."""
    _minus_chart_text(fig)
    for tr in fig.data:
        tpls = {a: getattr(tr, a, None) for a in ("hovertemplate", "texttemplate")}
        tpls = {a: t for a, t in tpls.items() if isinstance(t, str)}
        fields = []
        for a, t in tpls.items():
            for m in _TPL_FIELD.finditer(t):
                if (m.group(2) and m.group(0) not in [f[0] for f in fields]
                        and ("+" in m.group(2) or _has_negative(_field_values(tr, m.group(1))))):
                    fields.append((m.group(0), m.group(1), m.group(2)))
        if not fields:
            continue
        values = {ph: _field_values(tr, name) for ph, name, _ in fields}
        new = dict(tpls)
        twod = [f for f in fields if values[f[0]] is not None and _is_2d(values[f[0]])
                and not f[1].startswith("customdata")]
        if twod:                                         # heatmap-like: z / text are grids
            cd_free = getattr(tr, "customdata", None) is None
            for ph, name, spec in twod:
                grid = [[_fmt_d3(v, spec) for v in row] for row in values[ph]]
                if any(s is None for row in grid for s in row):
                    continue
                if name == "text":
                    tr.text = grid
                    target = "%{text}"
                elif cd_free:
                    tr.customdata = grid
                    cd_free = False
                    target = "%{customdata}"
                else:
                    continue
                new = {a: t.replace(ph, target) for a, t in new.items()}
            for a, t in new.items():
                setattr(tr, a, t)
            continue
        base = getattr(tr, "customdata", None)
        one_d = False
        if base is None:
            n = next((len(v) for v in values.values() if v is not None), 0)
            rows = [[] for _ in range(n)]
        else:
            lst = list(base)
            if lst and _is_2d(lst):
                rows = [list(r) for r in lst]
            else:
                rows, one_d = [[v] for v in lst], True
        if not rows or len({len(r) for r in rows}) != 1:
            continue
        for ph, name, spec in fields:
            vals = values[ph]
            if vals is None or len(vals) != len(rows):
                continue
            strs = [_fmt_d3(v, spec) for v in vals]
            if any(s is None for s in strs):
                continue
            k = len(rows[0])
            for r, s in zip(rows, strs):
                r.append(s)
            new = {a: t.replace(ph, f"%{{customdata[{k}]}}") for a, t in new.items()}
        if one_d:                                        # customdata became 2-D: column 0 is the old one
            new = {a: re.sub(r"%\{customdata(?=[:}])", "%{customdata[0]", t) for a, t in new.items()}
        tr.customdata = rows
        for a, t in new.items():
            setattr(tr, a, t)
    # A series named in <extra> reads "Read: −20" in a shared hover, as every other line of it does; Plotly
    # writes that name with a space before the colon, "Read : −20" (Nishkarsh's Read, Tattva's Consensus).
    if getattr(fig.layout, "hovermode", None) in ("x unified", "y unified"):
        for tr in fig.data:
            t = getattr(tr, "hovertemplate", None)
            m = re.fullmatch(r"(.*)<extra>([^<]+)</extra>", t, re.S) if isinstance(t, str) else None
            if m:
                tr.hovertemplate = f"{m.group(2)}: {m.group(1)}<extra></extra>"
    # A chart of horizontal bars hovers one bar: a shared x hover is headed by the x value, which on a bar
    # lying down is its own length, "7.237" over "Agriculture: 7.2%" (Tattva's drivers, Samhita's contributions).
    hm0 = getattr(fig.layout, "hovermode", None)
    if hm0 in ("x", "x unified") and fig.data and all(
            getattr(tr, "type", "") == "bar" and getattr(tr, "orientation", None) == "h"
            for tr in fig.data if getattr(tr, "hoverinfo", None) != "skip"):
        fig.layout.hovermode = "closest"
    # A date in a hover reads as the family writes dates: "09 Dec 2026", or "Mar 2026" for a monthly series.
    # Plotly's own reads "Aug 11, 2026" (Vaaydo's Health chart). An axis that names its own format keeps it.
    for letter_ in ("x", "y"):
        refs_ = {getattr(tr, f"{letter_}axis", None) or letter_ for tr in fig.data if hasattr(tr, f"{letter_}axis")}
        for ref in sorted(refs_):
            ax = fig.layout[f"{letter_}axis{ref[1:]}"]
            if ax.hoverformat or ax.type not in (None, "-", "date"):
                continue
            vals = []
            for tr in fig.data:
                if hasattr(tr, f"{letter_}axis") and (getattr(tr, f"{letter_}axis", None) or letter_) == ref:
                    v = getattr(tr, letter_, None)
                    if v is not None and not isinstance(v, str):
                        vals.extend(list(v)[:400])
            fmt = _date_hover_format(vals) if (vals or ax.type == "date") else None
            if fmt:
                ax.hoverformat = fmt
    # A unified hover's header is the axis value, formatted by the axis.
    hm = getattr(fig.layout, "hovermode", None)
    letter = "x" if hm in ("x", "x unified") else "y" if hm in ("y", "y unified") else None
    if not letter:
        return
    refs = {getattr(tr, f"{letter}axis", None) or letter for tr in fig.data if hasattr(tr, f"{letter}axis")}
    for ref in sorted(refs):
        ax = fig.layout[f"{letter}axis{ref[1:]}"]
        if ax.hoverformat or ax.tickformat or ax.type not in (None, "-", "linear"):
            continue
        vals = []
        for tr in fig.data:
            if hasattr(tr, f"{letter}axis") and (getattr(tr, f"{letter}axis", None) or letter) == ref:
                v = getattr(tr, letter, None)
                if v is not None and not isinstance(v, str):
                    vals.extend(list(v)[:200])
        if vals and _numeric_floats(vals):
            ax.hoverformat = ",.3~f"

def _date_hover_format(vals) -> "str | None":
    """The hover format for an axis of dates, or None if its values are not dates."""
    import datetime as _dt
    ts = []
    for v in vals:
        if v is None:
            continue
        if isinstance(v, str):
            if not _re_iso_date.match(v):
                return None
            ts.append(_dt.datetime.fromisoformat(v[:19].replace(" ", "T")))
        elif hasattr(v, "year") and hasattr(v, "month") and hasattr(v, "day"):
            ts.append(v if isinstance(v, _dt.datetime) else _dt.datetime(v.year, v.month, v.day))
        elif type(v).__name__ == "datetime64":
            ts.append(_dt.datetime.fromisoformat(str(v)[:19]))
        else:
            return None
    if not ts:
        return None
    if any(getattr(t, "hour", 0) or getattr(t, "minute", 0) for t in ts):
        return "%d %b %Y %H:%M"
    days = sorted({(t.year, t.month, t.day) for t in ts})
    if len(days) > 1 and all(d[2] == 1 for d in days):
        return "%b %Y"
    return "%d %b %Y"


_re_iso_date = re.compile(r"^\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2}(:\d{2})?)?$")


# ── The typographic minus, at the render layer ───────────────────────────────
# Every family number is signed with U+2212, never the hyphen-minus: −0.97, not
# -0.97. Formatting at each source cannot hold that across hundreds of f-strings,
# and a sentence whose number is only sometimes negative passes every test on the
# day it is positive. So the two layers every number reaches the screen through
# apply it: Streamlit's markdown (st.markdown, st.write, columns, the rail), and
# the chart panel's text (fix_hover_formats, below render_chart_panel).
# HTML-aware: only text and title="…" tooltips change; <style> and <script> are
# left alone, and so is a hyphen after a word character or a dot (2026-12-04,
# T-2, NIFTY-50, a-1). The family pins Streamlit exactly, which is what makes
# wrapping DeltaGenerator.markdown safe; a Streamlit upgrade re-checks it.
import re as _mre

_SIGN_RX = _mre.compile(r"(?<![\w.\-])-(?=\d)")
_TAG_RX = _mre.compile(r"(<[^<>]*>)")
_TITLE_RX = _mre.compile(r'(\btitle=")([^"]*)(")')
_RAW_RX = _mre.compile(r"<(style|script)\b", _mre.I)


def typographic_minus(text: str) -> str:
    """``text`` (markdown or HTML) with every hyphen-minus that signs a number made U+2212."""
    if "-" not in text:
        return text
    out, raw = [], None
    for part in _TAG_RX.split(text):
        if part.startswith("<") and part.endswith(">"):
            if raw is None:
                m = _RAW_RX.match(part)
                if m and not part.endswith("/>"):
                    raw = m.group(1).lower()
                elif 'title="' in part:
                    part = _TITLE_RX.sub(lambda t: t.group(1) + _SIGN_RX.sub("−", t.group(2)) + t.group(3), part)
            elif part.lower().startswith(f"</{raw}"):
                raw = None
            out.append(part)
        else:
            out.append(part if raw else _SIGN_RX.sub("−", part))
    return "".join(out)


def _install_typographic_minus() -> None:
    """Route every markdown call through typographic_minus (once per process)."""
    from streamlit.delta_generator import DeltaGenerator
    md = DeltaGenerator.markdown
    if getattr(md, "_typographic_minus", False):
        return

    def markdown(self, body, *args, **kwargs):
        return md(self, typographic_minus(body) if isinstance(body, str) else body, *args, **kwargs)

    markdown.__doc__, markdown.__name__ = md.__doc__, md.__name__
    markdown._typographic_minus = True
    DeltaGenerator.markdown = markdown
    st.markdown = st._main.markdown          # the module-level alias is a bound method: rebind it


def _minus_chart_text(fig) -> None:
    """Trace text labels and annotations carry the typographic minus too."""
    def conv(v):
        if isinstance(v, str):
            return typographic_minus(v)
        if isinstance(v, (list, tuple)):                 # a heatmap's text is a grid
            return [conv(x) for x in v]
        return v

    for tr in fig.data:
        if isinstance(getattr(tr, "name", None), str) and "-" in tr.name:
            tr.name = typographic_minus(tr.name)        # the legend reads the trace's name
        txt = getattr(tr, "text", None)
        if isinstance(txt, str):
            tr.text = typographic_minus(txt)
        elif txt is not None:
            try:
                vals = [list(v) if hasattr(v, "__len__") and not isinstance(v, str) else v for v in txt]
            except TypeError:
                continue
            new = conv(vals)
            if new != vals:
                tr.text = new
    for ann in (fig.layout.annotations or ()):
        if isinstance(ann.text, str) and "-" in ann.text:
            ann.text = typographic_minus(ann.text)


_install_typographic_minus()

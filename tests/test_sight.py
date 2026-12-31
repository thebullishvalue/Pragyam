"""The look's promises, held by arithmetic: every colour text is set in clears 7:1 on every ground it stands on, in
both themes; charts and tables use the page's own values; nothing is set under 12px; the tape can be stopped."""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ui import components, theme  # noqa: E402

CSS = (ROOT / "ui" / "theme.css").read_text(encoding="utf-8")
TEXT = ("ink", "ink-secondary", "ink-tertiary", "accent", "long", "short", "caution", "violet")


def _tokens(css: str) -> dict:
    return dict(re.findall(r"--([a-z0-9-]+):\s*(#[0-9A-Fa-f]{6})", css))


SLATE = _tokens(CSS)
PAPER = {**SLATE, **_tokens(theme.LIGHT_TOKENS)}


def _lum(h: str) -> float:
    v = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in v)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def ratio(a: str, b: str) -> float:
    hi, lo = sorted((_lum(a), _lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


@pytest.mark.parametrize("name,t", [("Slate", SLATE), ("Paper", PAPER)])
def test_text_clears_seven_to_one(name, t):
    low = {(k, g): round(ratio(t[k], t[g]), 2) for k in TEXT for g in ("bg", "surface-1", "surface-2")
           if ratio(t[k], t[g]) < 7.0}
    assert not low, f"{name}: {low}"
    assert ratio("#FFFFFF", t["accent-solid"]) >= 7.0


@pytest.mark.parametrize("t", [SLATE, PAPER])
def test_a_card_stands_off_the_canvas(t):
    assert ratio(t["bg"], t["surface-1"]) >= 1.15


@pytest.mark.parametrize("palette,table,t", [
    (theme._PALETTE_RGB, components._TABLE_TOKENS_DARK, SLATE),
    (theme._PALETTE_LIGHT, components._TABLE_TOKENS_LIGHT, PAPER)])
def test_charts_and_tables_use_the_pages_colours(palette, table, t):
    drawn = {k: "#" + "".join(f"{c:02X}" for c in v) for k, v in palette.items()}
    for chart, token in (("emerald", "long"), ("rose", "short"), ("accent", "accent"), ("amber", "caution"),
                         ("violet", "violet"), ("slate", "ink-tertiary")):
        assert drawn[chart] == t[token].upper()
    for cell, token in (("ink_primary", "ink"), ("ink_tertiary", "ink-tertiary"), ("accent", "accent"),
                        ("emerald", "long"), ("rose", "short"), ("surface_a", "surface-1"), ("header_a", "surface-2")):
        assert table[cell] == t[token]


def test_nothing_is_set_under_twelve_pixels():
    sizes = {k: float(v) * 16 for k, v in re.findall(r"--(fs-[a-z0-9]+):\s*([\d.]+)rem", CSS)}
    assert min(sizes.values()) >= 12
    for f in [*ROOT.glob("ui/*.py"), *ROOT.glob("ui/tabs/*.py"), *ROOT.glob("ui/pages/*.py"), *ROOT.glob("*.py")]:
        small = re.findall(r"font=dict\([^)]*size=(\d+)|_FONT = dict\(size=(\d+)", f.read_text(encoding="utf-8"))
        assert all(int(a or b) >= 12 for a, b in small), f.name


def test_the_tape_has_a_pause(monkeypatch):
    import pandas as pd
    said = []
    monkeypatch.setattr(components.st, "markdown", lambda html, **_: said.append(html))
    components.render_ticker(pd.DataFrame({"symbol": ["TCS"], "price": [101.0], "% change": [1.0]}))
    assert '<details class="tt-hold"><summary aria-label="Pause the tape"' in said[0]
    assert said[0].count('aria-hidden="true"') == 1          # the second run is a copy: heard once
    assert ".tt-hold[open] ~ .tt-track { animation-play-state: paused; }" in CSS


def test_a_long_table_ends_half_way_down_a_row(monkeypatch):
    import pandas as pd
    seen = []
    monkeypatch.setattr(components, "_components_html", lambda html, height, **_: seen.append(height))
    frame = pd.DataFrame({"Name": [f"n{i}" for i in range(40)], "Value": range(40)})
    for cap in (260, 380, 560):
        components.render_data_table(frame, max_height=cap, label_col="Name")
        assert seen[-1] <= cap and (seen[-1] - 33) % 33 in (16, 17)      # 33: a header, and a row
    components.render_data_table(frame.head(3), max_height=380, label_col="Name")
    assert seen[-1] == 33 + 3 * 33 + 2


def test_the_header_is_two_bands_with_a_place_for_each_part(monkeypatch):
    said = []
    monkeypatch.setattr(components.st, "markdown", lambda html, **_: said.append(html))
    components.render_top_bar(target="A · B", price=1234.5, change_pct=-0.5, status_label="T-2",
                              meta_items=[("Mood", "+1"), ("Prices", ""), ("As of", "24 Dec 2026")])
    head, facts = re.split(r'<div class="cb-facts of\d+">', said[0])
    order = [head.index(f'class="{c}"') for c in ("cb-brand", "cb-instrument", "cb-quote", "cb-status")]
    assert order == sorted(order) and '<span class="phrase">A\u00a0·</span> <span class="phrase">B</span>' in head
    assert facts.count('class="cb-meta"') == 2                     # a fact with nothing to say takes no cell
    components.render_top_bar(target="LEDGER", eyebrow="Private")
    assert "cb-facts" not in said[1] and "cb-status" not in said[1] and "Private" in said[1]


def test_a_panel_head_keeps_its_status_in_the_corner():
    row = CSS.split('[class*="st-key-panelrow-"] { flex-wrap: wrap')[1].split("The rail's tagline")[0]
    assert "margin-left: auto" not in row
    assert '[class*="st-key-panelrow-"] [data-testid="stButtonGroup"] { width: fit-content; }' not in CSS


def test_a_list_shows_its_focus_once():
    # the brand's line is the only one
    assert not re.search(r'\n\[data-testid="stSidebarNav"\] \{[^}]*border-top', CSS)
    assert '[data-baseweb="select"] input:is(:focus, :focus-visible) { outline: none !important; }' in CSS


def test_the_rail_closes_on_a_phone_once_run_is_pressed():
    """It covers the page there, so the result of the run was out of sight behind it."""
    from ui import theme
    js = theme._POPOVER_GUARD_JS
    assert "[data-testid=stSidebar] button[kind^=primary]" in js and "window.innerWidth<768" in js
    assert '"' not in js          # it is written inside a double-quoted string


def test_a_greek_letter_keeps_its_case_in_a_heading():
    # headings are set in capitals, where a sigma reads as a sum
    keep = '<span style="text-transform:none;position:relative">{}</span>'.format
    assert components._prettify_header("Oscillator σ") == "Oscillator σ"          # its capital is Σ
    assert components._own_case("Oscillator σ") == "Oscillator " + keep("σ")
    # a hat stands over its letter: the mono face drew it beside
    assert components._own_case("κ\u0302") == keep('κ<span style="position:absolute;left:0">ˆ</span>')
    assert keep("κ") in components._phrases("price · κ") and components._phrases("a < b") == "a &lt; b"


def test_a_figure_is_never_cut_in_two():
    """At 1280px the last digit of a portfolio's value stood on a line of its own."""
    assert components._figure("₹25,93,005.97") == '<h2 class="n13" data-n="13"><span>₹25,93,005.97</span></h2>'
    assert components._figure("NIFTY TOTAL MARKET").startswith('<h2 class="n6" data-n="6">') and 'data-n="0"' in components._figure("")
    assert ".metric-card h2[data-n] { container-type: inline-size; }" in CSS


def test_a_cell_is_never_blank_and_a_row_over_is_shown():
    import pandas as pd
    assert [components._fmt_cell(v, 2) for v in (None, "", "  ", "x")] == ["—", "—", "—", "x"]
    seen = []
    keep, components._components_html = components._components_html, lambda html, height, **_: seen.append(height)
    try:
        frame = pd.DataFrame({"Name": [f"n{i}" for i in range(11)], "Value": range(11)})
        components.render_data_table(frame, max_height=33 + 33 * 10, label_col="Name")
        assert seen[-1] >= 33 + 33 * 11
    finally:
        components._components_html = keep


def test_a_panel_is_the_only_frame():
    assert '[class*="st-key-panel-"] .empty-state { border: none;' in CSS
    assert '[class*="st-key-panel-"] [data-testid="stMarkdownContainer"][data-testid]:has(> .panel-hdr) { margin-bottom: 0 !important; }' in CSS


def test_a_separator_never_starts_a_line_nor_a_sign_ends_one():
    """At 390px "· v2.4.0" opened a line and "-" was left at the end of one, its rupees below."""
    from ui.components import _glue
    assert _glue("a \u00b7 b") == "a\u00a0\u00b7 b"
    assert _glue("\u2212\u20b9446.20") == "\u2212\u2060\u20b9446.20"


def test_no_message_has_a_coloured_edge():
    for rule in re.findall(r"[^{}]*stAlertContent[^{}]*\{[^{}]*\}", CSS):
        assert not re.search(r"border-left-color:\s*var\(--(short|caution|system|long|accent)", rule), rule


def test_a_chart_groups_as_the_page_does():
    from ui.theme import PLOTLY_CONFIG
    assert PLOTLY_CONFIG["locales"][PLOTLY_CONFIG["locale"]]["format"]["grouping"][:2] == [3, 2]


def test_every_weight_is_loaded_and_every_sign_has_a_face():
    """650 was asked for and 400, 500, 600 and 700 loaded, so headings came out as 700. And neither face's usual files
    hold ₹, ▲ or ≈: each device drew them in whatever it had, on the page and again in each table's frame."""
    asked = {int(w) for w in re.findall(r"font(?:-weight)?: *([1-9]\d\d)\b(?! \d)", CSS)}
    for face in ("Inter", "JetBrains Mono"):
        ranges = re.findall(rf"family={face.replace(' ', '[+]')}:wght@(\d+)\.\.(\d+)", CSS)
        ranges += re.findall(rf"font-family: '{face}'; font-weight: (\d+) (\d+)", CSS)
        assert any(int(a) <= min(asked) and max(asked) <= int(b) for a, b in ranges), (face, sorted(asked))
    signs = re.search(r"/\* SIGNS.*?\*/(.*?)/\* end of SIGNS", CSS, re.S)[1]
    # The same weights as the main face, or it is chosen for every letter and has none.
    rupee = re.search(r"font-weight: ([0-9 ]+);[^}]*U[+]20B9", signs)[1]
    assert rupee == "100 800" if "jetbrains-mono-latin" in CSS else rupee == "400 700" and "Mono:wght@400..700" in CSS
    assert "U+20B9" in signs and ("%E2%96%B2" in signs or "U+25B2" in signs) and "Devanagari" in signs
    assert "Mono:wght@400..700" in components._TABLE_FONTS
    assert components._TABLE_SIGNS == signs
    assert "{_TABLE_SIGNS}" in (ROOT / "ui" / "components.py").read_text(encoding="utf-8")


def test_the_turn_guard_compares_the_page_with_the_window():
    """It goes by the window's own size, right in Chrome on an iPad after a turn, and fits in a quoted string."""
    js = theme._TURN_GUARD_JS
    assert "outerWidth" in js and "visibilitychange" in js and "innerWidth" not in js
    assert not set('"\\\n') & set(js)


def test_a_finger_moves_the_page_and_the_lit_segment_stays_lit():
    """Standards §19: a chart leaves the page to the finger; fields are 16px; None never reaches a control."""
    js = theme._TOUCH_GUARD_JS
    assert "touchstart" in js and "mouseout" in js    # together: the first alone hides a tap's figures
    assert not set('"\\\n') & set(js)
    css = Path(theme.__file__).with_name("theme.css").read_text(encoding="utf8")
    assert "pointer: coarse" in css and "font-size: 16px !important" in css

    class Session(dict):
        pass
    was, theme.st.session_state = theme.st.session_state, Session()
    try:
        put = theme.one_stays("k", "A")
        assert theme.st.session_state["k"] == "A"
        theme.st.session_state["k"] = "B"
        put = theme.one_stays("k", "A")
        theme.st.session_state["k"] = None
        put()
        assert theme.st.session_state["k"] == "B"
    finally:
        theme.st.session_state = was


def test_the_open_page_is_blue_with_no_bar_and_a_row_is_as_wide_as_the_fields():
    css = Path(theme.__file__).with_name("theme.css").read_text(encoding="utf8")
    row = css[css.index('[data-testid="stSidebarNavLink"] {'):]
    row = row[:row.index("}")]
    here = css[css.index('[data-testid="stSidebarNavLink"][aria-current="page"] {'):]
    here = here[:here.index("}")]
    assert "border-left" not in row + here and "--accent)" in here
    assert '[data-testid="stSidebarNavLinkContainer"] { margin: 1px 0; }' in css
    # a later rule paints every page name again: it kept the open one black
    text = css
    paper = re.search(r'aria-current="page"\] :is\(span, p\) \{ color: ([^;]*)', text)
    assert paper and "--accent" in paper[1]

def test_the_name_over_the_rail_is_two_lines_that_never_break():
    """The name, then one line under it. In spaced capitals that line broke in two and ran up to the « button."""
    line = re.search(r'\n\[data-testid="stSidebar"\] \.nav-brand \.tagline \{([^}]*)\}', CSS)[1]
    assert "white-space: nowrap" in line and "text-transform: none" in line
    assert "container-type: inline-size" in CSS and ".nav-brand .tagline .what { display: none; }" in CSS
    sheets = "".join(p.read_text(encoding="utf-8") for p in (ROOT / "ui").glob("*.css"))
    assert len(re.findall(r'\[data-testid="stSidebar"\] \.nav-brand \.tagline \{', sheets)) == 1  # one rule
    made = (ROOT / "ui" / "components.py").read_text(encoding="utf-8")
    assert '<span class="what"> · {' in made                  # what the narrow rail leaves out, its dot with it

def test_the_band_over_the_page_copies_the_page():
    """With the menu folded the band names the page; scrolled, it shows the bar's own figure and status."""
    from ui import theme
    js = theme._BAND_JS
    assert '"' not in js and "\\" not in js           # it is written inside a double-quoted string
    src = (ROOT / "ui" / "theme.py").read_text(encoding="utf-8")
    assert "_GUARD_JS + _BAND_JS + _HOLD_JS + '" in src
    bar = (ROOT / "ui" / "components.py").read_text(encoding="utf-8")
    for part in ("command-bar", "cb-quote", "cb-status", "cb-instrument", "cb-meta", "cb-short", "cb-brief",
                 "lead", "keep"):  # it must be drawn
        assert part in js and part in bar, part
    assert "\n.page-band, .cb-short, .cb-brief, .page-band .pb-brief { display: none; }" in CSS
    assert "@media screen {\n    .page-band.on {" in CSS  # never on paper
    assert not re.search(r',\n/\*[^*]*\*/\n(?=[^\n]*\{)', CSS), "a rule was put inside another's selector"


def test_the_foot_of_a_short_page_rests_at_the_bottom():
    """The footer stood wherever the content ended, so it moved from page to page. The page box must not shrink either:
    it did when first given a least height, and a long page lost the space under its footer."""
    foot = CSS[CSS.index("THE FOOT OF THE PAGE"):]
    assert "flex-shrink: 0; min-height: 100%;" in foot and "margin-top: auto;" in foot


def test_the_band_takes_the_facts_the_app_marks(monkeypatch):
    from ui import components
    drawn = []
    monkeypatch.setattr(components.st, "markdown", lambda html, **_: drawn.append(html))
    components.render_top_bar(target="X", meta_items=[("Long name", "A · B"), ("Other", "1"), ("Gone", "")],
                              band={"Long name": ("Short", "<A>"), "Gone": ""}, band_keep=True)
    components.render_top_bar(target="X", meta_items=[("Other", "1")])
    assert drawn[0].count('cb-meta lead"') == 1 and "command-bar keep" in drawn[0]
    assert '<span class="cb-short">Short</span><span class="cb-brief">&lt;A&gt;</span>' in drawn[0]
    assert "lead" not in drawn[1] and "keep" not in drawn[1] and "cb-short" not in drawn[1]

def _looked_up() -> list[str]:
    """What stands inside every :has() of the app's stylesheets."""
    out = []
    for sheet in (ROOT / "ui").glob("*.css"):
        css = re.sub(r"/\*.*?\*/", "", sheet.read_text(encoding="utf-8"), flags=re.S)
        for found in re.finditer(r":has\(", css):
            depth, end = 1, found.end()
            while depth:
                depth += {"(": 1, ")": -1}.get(css[end], 0)
                end += 1
            out.append(css[found.end():end - 1])
    return out


def test_no_lookup_makes_every_chart_label_dear():
    """An [attribute], a *, a place in a row or a neighbour inside :has() made the browser re-read the page for each
    label a chart draws: 15ms a label, seconds for a page of charts. Streamlit's elements
    carry their names as classes too."""
    bad = [x for x in _looked_up() if re.search(r"\[|\*|:(nth|first|last|only|empty)|[+~]", x)]
    assert not bad, bad
    assert _looked_up()
    sheets = "".join(p.read_text(encoding="utf-8") for p in (ROOT / "ui").glob("*.css"))
    assert '[data-testid="stMainBlockContainer"]:has(' not in sheets    # the whole page hangs under it


def test_the_stylesheet_is_sent_without_its_notes():
    from ui import theme
    lean = theme._lean(CSS)
    assert "/*" not in lean and len(lean) < len(CSS) * 0.75
    assert lean.count("{") == re.sub(r"/\*.*?\*/", "", CSS, flags=re.S).count("{")    # every rule is still there


def test_what_is_on_the_page_is_not_washed_out_while_it_works():
    assert '.stApp [data-stale="true"] { opacity: 1 !important; }' in CSS
    assert '.stApp[data-test-script-state="running"]::after' in CSS


def test_the_built_in_theme_is_the_default_one():
    """The first picture is Streamlit's own theme: the other look there flashes before the page."""
    config = (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert 'base="dark"' in config.replace(" ", "") and "enableWebsocketCompression = true" in config
    assert config.count("[server]") == 1 and config.count("[theme]") == 1


def test_a_page_is_changed_in_one_cut():
    """The old page stays until the new one fills the screen: no empty screen between, and no fade."""
    from ui import theme
    js = theme._HOLD_JS
    assert '"' not in js and "\\" not in js           # it is written inside a double-quoted string
    assert "startViewTransition" in js and "hold(true,1000)" in js and "hold(false,2500)" in js   # it always lets go
    held = CSS[CSS.index("::view-transition"):]
    assert "animation: none" in held and "html.held * { transition: none !important; }" in CSS
    assert 'html.held [data-testid="stSidebarNavLink"]:not([aria-current]) { background' in held   # one mark

def test_the_appearance_is_changed_before_the_page_is_drawn():
    """Stored after the switch was read, near the page's end, it had the whole page drawn twice for one press."""
    entry = "".join(p.read_text(encoding="utf-8") for p in ROOT.glob("*.py"))
    assert 'on_change=one_stays("theme_mode", theme_choice(), _choose_appearance)' in entry

def test_slate_is_the_default_and_an_old_kept_paper_does_not_hide_it():
    """The browser had Paper written down for everyone, chosen or not: a new default would have reached nobody."""
    from ui import theme
    entry = (ROOT / "app.py").read_text(encoding="utf-8")
    assert 'APPEARANCES = ("Slate", "Paper")' in entry
    assert theme._KEPT_APPEARANCE == "parivar_look" and theme.kept_appearance(("Slate", "Paper")) == "Slate"


def test_an_empty_calendar_square_has_no_ring():
    """The days outside the month were each drawn in a blue box: only a cell that is a day has a label."""
    assert '[role="gridcell"][aria-label]::after { border-color' in CSS and '[role="gridcell"]::after { border-color' not in CSS

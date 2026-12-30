"""14.6.0: every line stands in a box, and the page says what the code does."""
from __future__ import annotations

import ast
import inspect
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import charts  # noqa: E402
import nco  # noqa: E402
import regime  # noqa: E402
import say  # noqa: E402
from ui.tabs import tab_analytics, tab_broker, tab_regime  # noqa: E402

TABS = sorted((ROOT / "ui" / "tabs").glob("tab_*.py"))
PAGES = TABS + [ROOT / n for n in ("app.py", "universe.py", "charts.py", "export.py", "nco.py")]
BANNED = re.compile(r"EW Shadow|[Ee]x-ante|Risk Concentration|Grinold|in-repo|harness|since v\d|\bIndep\b|"
                    r"[Aa]nnuali[sz]ed\b|Non-destructive|NO MATCH|DATA UNAVAILABLE|[Ee]ight-factor|8.factor|[Ee]ight measured|"
                    r"Consolidate Mix|EIGHT|eligible universe|allocator zeroed|template order|vs EW")


def said(path: Path) -> list[str]:
    """Every string in the code but docstrings and what goes to the log; an f-string's fixed parts included."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    skip = {id(n.body[0].value) for n in ast.walk(tree)
            if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body
            and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    for n in ast.walk(tree):
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and getattr(n.func.value, "id", "") in {"_t", "log", "metrics", "warnings"}):
            skip |= {id(c) for c in ast.walk(n)}
        if isinstance(n, ast.Raise):
            if getattr(getattr(n.exc, "func", None), "id", "") != "RunFailed":
                skip |= {id(c) for c in ast.walk(n)}
    return [n.value for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in skip]


def calls(path: Path) -> list[tuple[str, ast.Call]]:
    return [(getattr(n.func, "attr", getattr(n.func, "id", "")), n)
            for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))) if isinstance(n, ast.Call)]


@pytest.mark.parametrize("path", PAGES, ids=lambda p: p.stem)
def test_no_code_or_short_form_reaches_the_page(path):
    assert not [s for s in said(path) if BANNED.search(s)]


def test_the_scan_can_fail(tmp_path):
    bad = tmp_path / "x.py"
    bad.write_text('"""EW Shadow in a docstring is not shown."""\nx = 3\ny = f"EW Shadow {x}"\nlog.info("EW Shadow")\n',
                   encoding="utf-8")
    assert [s for s in said(bad) if BANNED.search(s)] == ["EW Shadow "]


@pytest.mark.parametrize("path", TABS + [ROOT / "app.py", ROOT / "universe.py"], ids=lambda p: p.stem)
def test_no_note_on_the_bare_page_and_every_input_explains_itself(path):
    loose = {"render_note", "caption", "render_interpretation_card"} | ({"warning", "info", "success"} if path.stem == "universe" else set())
    found = calls(path)
    assert not [n.lineno for name, n in found if name in loose]
    asked = [n for name, n in found if name in {"selectbox", "date_input", "number_input", "slider", "file_uploader"}]
    assert not [n.lineno for n in asked if "help" not in {k.arg for k in n.keywords}]


def test_the_seven_factors_and_their_bands():
    weighted = [k for k, w in regime.FACTOR_WEIGHTS.items() if w]
    assert len(weighted) == 7 and regime.FACTOR_WEIGHTS["correlation"] == 0
    det = regime.MarketRegimeDetector()
    low = [lo for lo, _ in regime.REGIME_BANDS.values() if lo is not None]
    assert low == sorted(low, reverse=True) and list(regime.REGIME_BANDS)[-1] == "CRISIS"
    text = tab_regime._bands_text()
    guide = (ROOT / "docs" / "GUIDE.md").read_text(encoding="utf-8")
    for name, (lo, hi) in regime.REGIME_BANDS.items():
        inside = lo if lo is not None else hi - .01
        assert name == next(n for n, floor, _ in det._THRESHOLDS if inside >= floor)
        if lo is not None:
            shown = f"{lo:.2f}".replace("-", "−")
            assert f"{tab_regime._name(name)} from {shown}" in text and shown in guide
    assert tab_regime._band("CRISIS") == "A score below −0.50" and tab_regime._band("UNKNOWN") == "Too little data to read"


def test_the_guide_quotes_the_weights():
    guide = " ".join((ROOT / "docs" / "GUIDE.md").read_text(encoding="utf-8").split())
    for key, w in regime.FACTOR_WEIGHTS.items():
        assert not w or f"{key} {w:.0%}" in guide, key


def test_the_history_chart_marks_the_bands_floors():
    src = inspect.getsource(charts)
    for name in ("BULL", "CHOP", "BEAR"):
        assert re.search(rf"\({regime.REGIME_BANDS[name][0]:g}\b|\(\s*{regime.REGIME_BANDS[name][0]:.1f}\b", src), name


def test_the_estimate_window_is_the_one_the_landing_page_names():
    assert inspect.signature(nco.compute_nco_portfolio).parameters["lookback"].default == 252
    assert "252 sessions" in said(ROOT / "app.py")


def test_the_two_places_that_quote_a_styles_record_agree():
    for code in nco.METHOD_ORDER:
        spec = nco.METHOD_SPECS[code]
        figures = set(re.findall(r"\d+\.\d+", spec["long_run"]))
        assert figures <= set(re.findall(r"\d+\.\d+", spec["evidence"])), code


def test_a_gap_is_read_in_words():
    import numpy as np
    import pandas as pd
    a = pd.Series(np.random.default_rng(0).normal(0, .01, 60))
    assert tab_analytics._gap_read(a, a)[1] == "same book"
    assert tab_analytics._gap_read(a + .01 + a.shift(1).fillna(0) * .01, a)[1] == "a real gap"
    assert tab_analytics._gap_read(a[:10], a[:10] * .5)[1] == "under 20 sessions"


@pytest.mark.parametrize("raw, word", [("{", "not a JSON file"), ('{"a": 1}', "not a list of orders")])
def test_a_broken_order_file_is_told_plainly(raw, word):
    import json
    with pytest.raises(Exception) as err:
        tab_broker._sync_broker_json(json.loads(raw), {})
    assert word in tab_broker._why_not(err.value)


def test_a_file_name_cannot_carry_markup():
    out = tab_broker._sync_notices([("<b>x</b>.json", None, 0, 0, "it is not a JSON file")], {"A<i>": 2}, ["B<i>"], ["C<i>"])
    assert [n["kind"] for n in out] == ["danger", "warning", "warning", "warning"]
    assert not any("<" in n["body"] for n in out)


def test_a_glossary_is_escaped():
    assert "<b>" not in say.glossary({"<b>": "<b>"}) and say.glossary({}) == ""

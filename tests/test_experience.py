"""Tests for the v14 experience: addresses, failures, exports, amounts, one panel. Offline: python -m pytest tests"""
import io
import sys
from datetime import date, datetime
from pathlib import Path
from unittest import mock

import numpy as np
import openpyxl
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app                                                               # noqa: E402
import export                                                            # noqa: E402
import nco                                                               # noqa: E402
from ui import session                                               # noqa: E402
from ui.session import decode, encode                                    # noqa: E402
from ui.shared import counted, in_words, money                           # noqa: E402
from universe import UNIVERSE_OPTIONS, get_default_index                 # noqa: E402

TODAY = date(2026, 12, 26)
CTX = {"anchor_date": date(2026, 6, 1), "investment_style": "Equal Weight", "universe": "ETF Index",
       "selected_index": None, "capital": 2_500_000, "num_positions": 30, "curation": "EQUAL"}


# ── the address ──────────────────────────────────────────────────────────────
@pytest.mark.parametrize("universe", [u for u in UNIVERSE_OPTIONS if u != "Custom List"])
def test_an_address_gives_the_run_back(universe):
    index = get_default_index(universe) if universe in ("India Indexes", "US Indexes") else None
    got = decode(encode({**CTX, "universe": universe, "selected_index": index}), TODAY)
    assert got == {"date": date(2026, 6, 1), "style": "Equal Weight", "universe": universe,
                   "positions": 30, **({"index": index} if index else {})}


@pytest.mark.parametrize("bad", [
    {"date": "2026-12-27"}, {"date": "1999-12-31"}, {"date": "x"}, {"style": "nope"}, {"universe": "Custom List"},
    {"universe": "<script>"}, {"positions": "7"}, {"positions": "500"},
    {"universe": "India Indexes", "index": "Not an index"}])
def test_an_address_the_rail_would_refuse_is_ignored(bad):
    assert decode({**encode(CTX), **bad}, TODAY) is None


def test_the_capital_is_never_in_an_address():
    assert not any("2500000" in v or k == "capital" for k, v in encode(CTX).items())


@pytest.mark.parametrize("kept, want", [("750000", 750_000), ("", 2_500_000), ("999", 2_500_000), ("x", 2_500_000),
                                        ("9" * 40, 2_500_000)])
def test_the_capital_comes_back_from_the_browser_if_the_rail_would_take_it(monkeypatch, kept, want):
    jar = {"pragyam_capital": kept}
    monkeypatch.setattr(session, "kept_choice", lambda n: jar.get(n, ""))
    monkeypatch.setattr(session, "keep_choice", jar.__setitem__)
    monkeypatch.setattr(session.st, "session_state", {})
    session.keep_amounts()
    assert session.st.session_state["rail_capital"] == want and jar["pragyam_capital"] == str(want)
    assert session.st.session_state["rail_positions"] == 30


def test_a_custom_list_has_no_address():
    assert encode({**CTX, "universe": "Custom List"}) == {}
    assert decode({}, TODAY) is None


# ── amounts ──────────────────────────────────────────────────────────────────
def test_amounts_wear_their_own_currency():
    assert [money(v, CTX) for v in (0, 999, 1000, 99_999, 100_000, 2_500_000, 123_456_789, -250_000)] == [
        "₹0", "₹999", "₹1,000", "₹99,999", "₹1,00,000", "₹25,00,000", "₹12,34,56,789", "−₹2,50,000"]
    assert money(2_500_000, {"universe": "Crypto"}) == "$2,500,000"
    assert money(2_500_000, {"universe": "Commodities"}) == "2,500,000"
    assert money(float("nan"), CTX) == "—"
    assert (in_words(2_500_000), in_words(12_500_000), in_words(99_000)) == ("25 lakh", "1.25 crore", "")
    assert (counted(1, "holding"), counted(3, "holding")) == ("1 holding", "3 holdings")


# ── a run, offline ───────────────────────────────────────────────────────────
def snapshots(days=420, n=12, seed=1):
    rng = np.random.default_rng(seed)
    px = 100 * np.exp(np.cumsum(rng.normal(3e-4, 0.012, (days, n)), axis=0))
    dates = pd.bdate_range(end="2026-06-01", periods=days)
    out = []
    for i, d in enumerate(dates):
        ma = {f"ma{w} latest": px[max(0, i - w + 1):i + 1].mean(axis=0) for w in (20, 50, 90, 200)}
        out.append((d.to_pydatetime(), pd.DataFrame({
            "symbol": [f"S{j:02d}" for j in range(n)], "price": px[i],
            "rsi latest": 50 + 10 * np.sin(i / 9 + np.arange(n)), "zscore latest": np.cos(i / 9 + np.arange(n)),
            "dev20 latest": px[max(0, i - 19):i + 1].std(axis=0),
            "osc latest": 40 * np.sin(i / 7 + np.arange(n)), "% change": px[i] / px[max(0, i - 1)] * 100 - 100, **ma})))
    return out


def books(panel):
    last = dict(zip(panel[-1][1]["symbol"], panel[-1][1]["price"]))
    return {m: nco.compute_nco_portfolio(panel, last, 2.5e6, 10, method=m) for m in nco.METHOD_ORDER}


def test_the_regime_reads_the_end_of_the_one_panel():
    panel = snapshots()
    recent = app._regime_window(panel)
    assert recent[-1] is panel[-1] and 120 <= len(recent) <= 140
    whole = app._detect_regime(panel, datetime(2026, 6, 1))
    assert whole["regime"] != "UNKNOWN"
    assert app._detect_regime(recent, datetime(2026, 6, 1))["composite_score"] == whole["composite_score"]


def run_app(fetch, params=None):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    for k, v in (params or {}).items():
        at.query_params[k] = v
    app.st.cache_data.clear()
    with mock.patch("backdata.generate_historical_data", fetch), \
            mock.patch("universe.get_etf_universe", lambda *a, **k: ([f"S{j:02d}" for j in range(12)], "ok")):
        at.run()
        yield at
        while True:
            at.run()
            yield at


def text(at):
    return " ".join(m.value for m in at.markdown)


def test_an_address_builds_its_book_and_a_failed_run_keeps_it():
    state = {"ok": True}

    def fetch(**_):
        if not state["ok"]:
            raise ConnectionError("offline")
        return snapshots()
    session = run_app(fetch, encode(CTX))
    at = next(session)
    assert not at.exception, at.exception
    assert "Deployed" in text(at) and at.session_state["portfolio"] is not None
    before = at.session_state["portfolio"].copy()

    state["ok"] = False
    group = at.get("button_group")[0]          # AppTest reads this control's text value as a list of letters
    group.set_value([group.value] if isinstance(group.value, str) else group.value)
    at.date_input[0].set_value(date(2026, 5, 4))
    next(b for b in at.button if b.label == "Run Analysis").click()
    at = next(session)
    assert not at.exception, at.exception
    assert "did not build a book" in text(at) and "No prices came back" in text(at)
    pd.testing.assert_frame_equal(at.session_state["portfolio"], before)


def test_a_first_run_that_fails_offers_a_way_out():
    def fetch(**_):
        raise ConnectionError("offline")
    at = next(run_app(fetch, encode(CTX)))
    assert not at.exception, at.exception
    assert "did not build a book" in text(at)
    assert {"Run it again", "Use today's date"} <= {b.label for b in at.button}


def test_the_landing_page_has_no_run_buttons_of_its_own():
    at = next(run_app(lambda **_: []))
    assert not at.exception, at.exception
    assert [b.label for b in at.button] == ["Run Analysis"] and "in the rail, then" in text(at)


# ── the book as a file ───────────────────────────────────────────────────────
def test_the_workbook_matches_the_book_and_runs_no_formula():
    panel = snapshots()
    book = books(panel)["ERC"]
    book.loc[book.index[0], "symbol"] = "=HYPERLINK(1)"
    data = export.workbook(book, {**CTX, "peers": {"EQUAL": books(panel)["EQUAL"]}},
                           app._detect_regime(panel, datetime(2026, 6, 1)),
                           [{"title": "T", "body": "a <strong>b</strong> &amp; c"}], nco.METHOD_SPECS["ERC"], TODAY)
    wb = openpyxl.load_workbook(io.BytesIO(data))
    assert wb.sheetnames == ["Summary", "Holdings", "Notes", "Regime", "Other styles"]
    rows = list(wb["Holdings"].iter_rows(values_only=True))
    assert len(rows) == len(book) + 1
    assert sum(r[rows[0].index("Units")] for r in rows[1:]) == pytest.approx(book["units"].sum())
    assert not any(c.data_type == "f" for ws in wb for row in ws.iter_rows() for c in row)
    assert wb["Notes"]["B2"].value == "a b & c"
    assert export.holdings_csv(book).decode("utf-8-sig").count("\n") == len(book) + 1
    assert export.file_name({**CTX, "selected_index": "NIFTY 50", "curation": "ERC"}, "csv") == \
        "pragyam_2026-06-01_erc_nifty-50.csv"

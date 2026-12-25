"""The market comes back after a refresh, and after a mode that does not show its box."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ui import theme  # noqa: E402

OPTIONS = ("NIFTY 50", "S&P 500", "F&O Stocks", "Indices · NIFTY & BANKNIFTY")


@pytest.fixture
def page(monkeypatch):
    """``page()`` draws a run, ``page.refresh()`` starts a new session in the same browser."""
    jar = {}

    def run():
        theme.keep_pick("m", "box", OPTIONS, "NIFTY 50")
        return theme.st.session_state["box"]

    def refresh():
        opened = dict(jar)
        monkeypatch.setattr(theme.st, "session_state", {})
        monkeypatch.setattr(theme, "kept_choice", lambda n: opened.get(n, ""))

    clean = theme.re.compile(r"[^A-Za-z0-9_-]")
    monkeypatch.setattr(theme, "keep_choice", lambda n, v: jar.__setitem__(n, clean.sub("", str(v))))
    run.refresh, run.jar = refresh, jar
    refresh()
    return run


@pytest.mark.parametrize("market", OPTIONS)
def test_a_market_comes_back_after_a_refresh(page, market):
    assert page() == "NIFTY 50"
    theme.st.session_state["box"] = market
    page()
    page.refresh()
    assert page() == market


def test_a_box_off_the_page_for_a_run_gets_its_market_back(page):
    page()
    theme.st.session_state["box"] = "S&P 500"
    page()
    del theme.st.session_state["box"]          # what Streamlit does to a box that was not drawn
    assert page() == "S&P 500"


def test_a_market_no_longer_offered_gives_the_default(page):
    page.jar["m"] = "NIFTY9000"
    page.refresh()
    assert page() == "NIFTY 50"


def test_today_is_indias_while_the_server_is_still_on_yesterday(monkeypatch):
    from datetime import date, datetime, timezone

    import clock as clock

    class At(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 25, 18, 45, tzinfo=timezone.utc).astimezone(tz)     # 00:15 in India

    monkeypatch.setattr(clock, "datetime", At)
    assert clock.today_ist() == date(2026, 12, 26)

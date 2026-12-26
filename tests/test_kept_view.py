"""The chart window and the dates come back after a refresh, and a date only until its day ends."""
import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ui import theme  # noqa: E402

FIRST, TODAY, PICKED = date(2024, 7, 8), date(2026, 12, 25), date(2026, 12, 1)


class Browser:
    """One browser: its cookies outlive a session, and a session sees them as they were when it opened."""

    def __init__(self, monkeypatch):
        self.jar, self.mp = {}, monkeypatch
        monkeypatch.setattr(theme, "keep_choice", lambda n, v: self.jar.__setitem__(n, str(v).replace(" ", "")))
        self.refresh()

    def refresh(self):
        opened = dict(self.jar)
        self.ss = {}
        self.mp.setattr(theme.st, "session_state", self.ss)
        self.mp.setattr(theme, "kept_choice", lambda n: opened.get(n, ""))

    def view(self):
        theme.keep_view("v", "k", ("6M", "1Y", "Historical Range"), "6M")
        return self.ss.get("k", "6M")

    def day(self, today=TODAY, default=None):
        theme.keep_day("d", "day", today, FIRST, default)
        return self.ss["day"]


@pytest.fixture
def browser(monkeypatch):
    return Browser(monkeypatch)


@pytest.mark.parametrize("pick", ["1Y", "Historical Range"])
def test_a_choice_comes_back_after_a_refresh(browser, pick):
    assert browser.view() == "6M"
    browser.ss["k"] = pick
    browser.view()
    browser.refresh()
    assert browser.view() == pick


def test_starting_over_does_not_bring_the_old_choice_back(browser):
    browser.jar["v"] = "1Y"
    browser.refresh()
    assert browser.view() == "1Y"
    del browser.ss["k"]
    assert browser.view() == "6M"
    browser.refresh()
    assert browser.view() == "6M"


def test_a_choice_no_longer_offered_is_left_out(browser):
    browser.jar["v"] = "5Y"
    browser.refresh()
    assert browser.view() == "6M"


def test_a_date_comes_back_today_and_not_tomorrow(browser):
    assert browser.day() == TODAY
    browser.ss["day"] = PICKED
    browser.day()
    browser.refresh()
    assert browser.day() == PICKED
    browser.refresh()
    assert browser.day(date(2026, 12, 26)) == date(2026, 12, 26)


def test_a_page_left_open_over_midnight_opens_on_the_new_day(browser):
    browser.day()
    browser.day(date(2026, 12, 26))            # the open page still shows the 25th
    browser.refresh()
    assert browser.day(date(2026, 12, 26)) == date(2026, 12, 26)


def test_a_date_input_off_the_page_for_a_run_gets_its_date_back(browser):
    browser.day()
    browser.ss["day"] = PICKED
    browser.day()
    del browser.ss["day"]                      # what Streamlit does to an input that was not drawn
    assert browser.day() == PICKED


@pytest.mark.parametrize("junk", ["", "x", "20261201", "20260101-20261225-1", "20200101-20261225", "20270101-20261225"])
def test_a_kept_date_that_cannot_be_used_gives_the_default(browser, junk):
    browser.jar["d"] = junk
    browser.refresh()
    assert browser.day(default=date(2025, 12, 25)) == date(2025, 12, 25)

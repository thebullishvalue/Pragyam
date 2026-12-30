"""The log's events: one line per thing done, in fixed columns, with nothing private and no failure without its place."""

import ast
import logging
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import logger_config as lc

ROOT = Path(__file__).resolve().parents[1]
LINE = re.compile(r"^  (\d\d:\d\d:\d\d)  (\S{4})  (.{12})  (\S+)\s+(\S+)\s+(\S+(?: \d+s)?)(?:  (.*))?$")
CODE = [f for f in ROOT.rglob("*.py")
        if not {".claude", "tests", "studies", "research", "scripts", "venv", ".venv"} & set(f.relative_to(ROOT).parts)]


@pytest.fixture
def log():
    lines: list[str] = []
    out = lc.ConsoleOutput(sink=lambda s: lines.append(s.rstrip("\n")), color=False)
    return out, lines


def test_an_event_reads_in_its_columns(log):
    out, lines = log
    out.event("source", "live", "panel", session="a86b", page="Start", took=38.2, series=93, to="24 Dec 2026", carried=None)
    out.event("save", "failed", "archive of reads", took=125, why="two\nlines")
    when, sid, page, name, result, took, facts = LINE.match(lines[0]).groups()
    assert (sid, page.strip(), name, result, took) == ("a86b", "Start", "source", "live", "38.2s")
    assert facts == "panel · series 93 · to 24 Dec 2026"                     # what is not known is left out
    assert LINE.match(lines[1]).group(6) == "2m 05s" and lines[1].endswith("why two lines")
    assert len(lines) == 2


def test_the_clock_is_indias_wherever_the_app_runs(log, monkeypatch):
    class Fixed(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 27, 20, 0, tzinfo=timezone.utc).astimezone(tz)
    monkeypatch.setattr(lc, "datetime", Fixed)
    out, lines = log
    out.event("page")
    out.header("Run")
    assert lines[0].startswith("  01:30:00") and any("2026-12-28 01:30:00 IST" in x for x in lines)


def test_no_link_reaches_the_log(log):
    out, lines = log
    out.event("source", "failed", "sheet", why="404 for url: https://docs.google.com/spreadsheets/d/SECRET/export?gid=7")
    out.error("Max retries exceeded with url: /spreadsheets/d/SECRET/export (Caused by timeout)")
    said = "\n".join(lines)
    assert "SECRET" not in said and "https://docs.google.com/…" in said and "timeout" in said


def test_once_drops_only_a_repeat_and_forgets_the_oldest(log):
    out, lines = log
    for page in ("Data", "Data", "System", "Data"):
        out.event("page", page=page, took=1, once="a86b|page")
    assert [x.split()[2] for x in lines] == ["Data", "System", "Data"]
    for i in range(3 * lc._ONCE_MAX):
        out.event("page", page="Data", once=str(i))
    assert len(out._said) == lc._ONCE_MAX


def test_a_quiet_rerun_still_says_its_events(log):
    out, lines = log
    out.drop()
    out.detail("a replayed line")
    out.event("export")
    assert len(lines) == 1 and " export " in lines[0]


def test_a_crash_says_what_and_where(log):
    out, lines = log
    lg = logging.getLogger("family-test-crash")
    h = lc.route_logging(out, names=(lg.name,))
    try:
        {}["missing"]
    except KeyError:
        lg.exception("Analysis failed")
    finally:
        lc.unroute_logging(h)
    said = "\n".join(lines)
    assert "Analysis failed" in said and "test_log.py" in said and "KeyError: 'missing'" in said


def test_an_update_does_not_double_the_lines(log):
    import importlib.util
    out, lines = log
    name = "family-test-reload"
    lc.route_logging(out, names=(name,))
    spec = importlib.util.spec_from_file_location("logger_config_again", lc.__file__)      # the file, read again
    new = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = new
    spec.loader.exec_module(new)
    said: list[str] = []
    h = new.route_logging(new.ConsoleOutput(sink=said.append, color=False), names=(name,))
    logging.getLogger(name).error("once")
    new.unroute_logging(h)
    sys.modules.pop(spec.name)
    assert not lines and len(said) == 1


def _events():
    for f in CODE:
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "event"
                    and getattr(n.func.value, "id", "") in ("console", "usage")):
                yield f"{f.name}:{n.lineno}", n


def test_the_vocabulary_is_kept():
    seen = 0
    for where, n in _events():
        words = [a.value for a in n.args[:2] if isinstance(a, ast.Constant)]
        if n.args and isinstance(n.args[0], ast.Constant):
            assert words[0] in lc.EVENTS, where
            seen += 1
        for w in words[1:]:
            assert w in lc.RESULTS, where
    assert seen > 3


def test_a_failure_says_why():
    for where, n in _events():
        if len(n.args) > 1 and isinstance(n.args[1], ast.Constant) and n.args[1].value in ("failed", "refused", "skipped"):
            assert "why" in {k.arg for k in n.keywords}, where


def _app():
    import time

    import streamlit as st

    from ui import usage
    since = time.perf_counter()
    usage.begin()
    page = st.radio("Page", ["Overview", "Data"])
    window = st.radio("Window", ["6M", "1Y"])
    st.button("Nothing")
    usage.page(page, since, target="Gold")
    usage.view(window=window if st.session_state.setdefault("seen", 0) else None)     # no window on the first page
    st.session_state["seen"] = 1
    if page == "Data":
        st.download_button("Get", "x", "x.csv", on_click=lambda: usage.event("export", "ok", "record as CSV", rows=3))


def test_a_file_is_said_when_it_is_taken(monkeypatch):
    from ui import usage
    said: list[tuple] = []
    monkeypatch.setattr(lc.console, "event", lambda *a, **k: said.append(a))
    text, made = usage.file("a table", "x"), usage.file("a book", lambda: b"y")
    assert not said
    assert (text(), made()) == ("x", b"y") and said == [("export", "ok", "a table"), ("export", "ok", "a book")]


def test_what_a_reader_does_is_said_once(monkeypatch):
    lines: list[str] = []
    monkeypatch.setattr(lc.console, "enabled", True)
    monkeypatch.setattr(lc.console, "_sink", lambda s: lines.append(s.rstrip("\n")))
    at = AppTest.from_function(_app).run()
    at.button[0].click().run()                               # a rerun in which nothing changed
    at.radio[1].set_value("1Y").run()
    at.button[0].click().run()
    at.radio[0].set_value("Data").run()
    assert not at.exception
    got = [LINE.match(x).groups() for x in lines if LINE.match(x)]
    assert [(g[3], g[2].strip(), g[6]) for g in got] == [
        ("session", "-", None), ("page", "Overview", "target Gold"), ("view", "Overview", "window 1Y"),
        ("page", "Data", "target Gold")]
    assert len({g[1] for g in got}) == 1 and got[0][1] != "----"


def _breaks():
    import streamlit as st

    from ui import usage
    usage.begin()
    st.button("Again")
    with usage.drawing("Overview"):
        try:
            {}["gone"]
        except KeyError as e:
            usage.broken("The chart", e)
    with usage.drawing("Data"):
        st.stop()


def test_a_page_that_breaks_says_where_once_and_a_stopped_one_is_said(monkeypatch):
    lines: list[str] = []
    monkeypatch.setattr(lc.console, "enabled", True)
    monkeypatch.setattr(lc.console, "_sink", lambda s: lines.append(s.rstrip("\n")))
    AppTest.from_function(_breaks).run().button[0].click().run()
    said = "\n".join(lines)
    assert said.count("The chart could not be drawn") == 1 and "KeyError: 'gone'" in said
    got = [LINE.match(x).groups() for x in lines if LINE.match(x)]
    assert ("page", "failed") in [(g[3], g[4]) for g in got] and ("page", "ok") in [(g[3], g[4]) for g in got]


_CHECKED = """
import sys
sys.path[:0] = [{root!r}, {here!r}]
import streamlit as st
from ui import usage
usage.begin()
usage.console.detail("a step of the run")
with usage.drawing("Overview"):
    usage.event("source", "cached", "prices")
    if open({flag!r}).read() == "broken":
        try:
            {{}}["gone"]
        except KeyError as e:
            usage.broken("The chart", e)
"""


def test_streamlits_own_check_is_said_once_and_again_when_its_answer_changes(tmp_path):
    """It runs the app every few minutes with no reader there: two lines each time buried the readers' own."""
    import os
    import socket
    import subprocess
    import time
    import urllib.request
    flag, app, out = tmp_path / "flag", tmp_path / "app.py", tmp_path / "log"
    flag.write_text("fine")
    app.write_text(_CHECKED.format(root=str(ROOT), here=str(Path(lc.__file__).parent), flag=str(flag)))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ask = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with out.open("w") as f:
        server = subprocess.Popen(
            [sys.executable, "-m", "streamlit", "run", str(app), "--server.port", str(port), "--server.address", "127.0.0.1",
             "--server.headless", "true", "--server.scriptHealthCheckEnabled", "true", "--browser.gatherUsageStats", "false"],
            stdout=f, stderr=subprocess.STDOUT, cwd=tmp_path, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    try:
        def check(n: int) -> None:
            for _ in range(n):
                ask.open(f"http://127.0.0.1:{port}/_stcore/script-health-check", timeout=30).read()
        for _ in range(150):
            try:
                check(1)
                break
            except OSError:
                time.sleep(0.2)
        check(2)
        flag.write_text("broken")
        check(3)
        flag.write_text("fine")
        check(2)
    finally:
        server.terminate()
        server.wait(20)
    said = re.sub(r"\x1b\[[0-9;]*m", "", out.read_text(encoding="utf-8"))
    got = [LINE.match(x).groups() for x in said.splitlines() if LINE.match(x)]
    assert [(g[3], g[4]) for g in got] == [
        ("session", "start"), ("source", "cached"), ("page", "ok"), ("page", "failed"), ("page", "ok")], said
    assert {g[1] for g in got} == {"self"} and said.count("The chart could not be drawn") == 1
    assert "KeyError: 'gone'" in said and "a step of the run" not in said

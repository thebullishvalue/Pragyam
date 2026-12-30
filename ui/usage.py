"""
What a reader did, said in the terminal: one ``console.event`` line per thing done (``core.logger_config``).

Streamlit runs the whole script on every click, so a line written where the page is drawn would repeat all
day. The calls here know the browser session: a page is said when it is opened, a view when it is changed.
The session is four random characters, new for each browser tab: it ties one visit's lines together and
says nothing of who it is. This file is the same in every app of the family, but for the line that brings the console.
"""
from __future__ import annotations

import logging
import secrets
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import streamlit as st

from logger_config import console, route_logging

_LOG = "parivar.usage"
_CHECK = "self"                             # the session of every check Streamlit makes of the app
_CHECK_CRASHES: dict[str, str] = {}         # what broke in those: each is a new session, and would say it again


def _nobody() -> bool:
    """Whether Streamlit runs the script by itself, to see that it works: no browser is connected to the session."""
    try:
        from streamlit import runtime
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return runtime.get_instance().get_client(get_script_run_ctx().session_id) is None
    except Exception:  # noqa: BLE001 - a bare script, or another Streamlit: taken for a reader
        return False


def begin() -> None:
    """Call on every run, after the banner. Says the session once."""
    if st.session_state.get("_usage_id", _CHECK) == _CHECK:              # new, or taken for a check: a tab closed at once
        if _nobody():
            st.session_state["_usage_id"] = _CHECK
            console.drop()          # its runs are not traced, only the events: the Terminal's took 45 lines each time
            event("session", "start", "Streamlit's own check", said="once, then when its answer changes")
            return
        st.session_state["_usage_id"] = secrets.token_hex(2)
        try:
            agent = str(st.context.headers.get("User-Agent") or "")
        except Exception:  # noqa: BLE001 - no browser (a test, a bare script)
            agent = ""
        # A tablet mostly asks for the computer's page, and is counted as one.
        event("session", "start", browser=("mobile" if "Mobi" in agent else "desktop") if agent else None)


def event(name: str, result: str = "ok", what: str = "", *, since: float | None = None, once: bool = False,
          **facts: Any) -> None:
    """An event of this session, on the page it has open. ``since`` is a ``time.perf_counter()`` reading."""
    sid = st.session_state.get("_usage_id", "")
    once = once or sid == _CHECK
    console.event(name, result, what, session=sid, page=st.session_state.get("_usage_page", ""),
                  took=None if since is None else time.perf_counter() - since,
                  once=f"{sid}|{name}|{what}" if once else "", **facts)


def file(what: str, data: Any, **facts: Any) -> Any:
    """``data`` for a ``download_button`` that keeps the page as it is (``on_click="ignore"``): a function that says the
    export when the button is pressed, and gives the bytes, or what makes them. Needs Streamlit 1.52."""
    sid, at = st.session_state.get("_usage_id", ""), st.session_state.get("_usage_page", "")      # held: it runs outside a run

    def made() -> Any:
        console.event("export", "ok", what, session=sid, page=at, **facts)
        return data() if callable(data) else data
    return made


def page(title: str, since: float, *, failed: str = "", **facts: Any) -> None:
    """The page just drawn: said when it, or what it shows, is not what this session saw last. A panel that
    ``broken`` told of makes it a failed one."""
    st.session_state["_usage_page"] = title
    _page(st.session_state.get("_usage_id", ""), _crashes(), title, since, failed, facts)


def _crashes() -> dict[str, str]:
    """What broke in this session, by name; under "" what broke on the page being drawn."""
    if st.session_state.get("_usage_id") == _CHECK:
        return _CHECK_CRASHES
    return st.session_state.setdefault("_usage_crashes", {})


def _page(sid: str, crashes: dict[str, str], title: str, since: float, failed: str, facts: dict[str, Any]) -> None:
    failed = crashes.pop("", "") or failed
    console.event("page", "failed" if failed else "ok", session=sid, page=title,
                  took=time.perf_counter() - since, once=f"{sid}|page", **facts, why=failed)


def broken(what: str, error: BaseException) -> None:
    """``what`` could not be drawn and the page goes on without it: the place in the code, once and not on every click."""
    why = f"{type(error).__name__}: {error}"
    seen = _crashes()
    if seen.get(what) != why:
        seen[what] = why
        route_logging(console, names=(_LOG,))
        if seen is _CHECK_CRASHES:
            console.resume()
        logging.getLogger(_LOG).error("%s could not be drawn", what, exc_info=error)
        if seen is _CHECK_CRASHES:
            console.drop()
    seen[""] = why


@contextmanager
def drawing(title: str, *, failed: str = "", **facts: Any) -> Iterator[None]:
    """Around the drawing of a page: says it when it is on the screen, also when it stopped early or broke.
    ``failed`` is for the page that stands in for what could not be made."""
    since, st.session_state["_usage_page"] = time.perf_counter(), title
    sid, crashes = st.session_state.get("_usage_id", ""), _crashes()     # held: a stopped run may not ask the session
    crashes.pop("", None)
    try:
        yield
    except Exception as e:
        _page(sid, crashes, title, since, f"{type(e).__name__}: {e}", facts)      # Streamlit logs where
        raise
    except BaseException as e:
        if type(e).__name__ == "StopException":                             # st.stop(): drawn as far as it goes
            _page(sid, crashes, title, since, failed, facts)
        raise                                                               # a rerun: nothing was shown yet
    _page(sid, crashes, title, since, failed, facts)


def view(**settings: Any) -> None:
    """The settings the page is drawn with: each is said when the reader changes it, not when first set."""
    before = st.session_state.get("_usage_view", {})
    settings = {k: v for k, v in settings.items() if v is not None}      # not set yet: nothing the reader changed
    for k, v in settings.items():
        if k in before and before[k] != v:
            event("view", "ok", **{k: v})
    st.session_state["_usage_view"] = {**before, **settings}

"""
PRAGYAM — The run's inputs: the rail's widgets, the address bar, and what to do when a run fails.

One set of inputs, three ways in: the rail, a button on a page ("test it from six months ago"), and an address
someone kept. All three set the same widget values and ask for a run, so there is one path from inputs to book.

The address holds the inputs, never the book. A refresh or a shared link rebuilds the same book from them, and the
prices are cached for the hour, so that is quick. A Custom List is a file, so it has no address.

Author: @thebullishvalue
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, Mapping, Optional

import streamlit as st

from ui.shared import NCO_STYLES, STYLE_LABELS
from universe import UNIVERSE_OPTIONS, get_default_index, get_index_options

#: The earliest analysis date the rail offers. Wide on purpose: a date before a universe's own history fails its run
#: with a message rather than building anything.
EARLIEST_DATE = date(2000, 1, 1)
CAPITAL_MIN, CAPITAL_MAX, CAPITAL_DEFAULT = 1000, 100_000_000, 2_500_000
POSITIONS_MIN, POSITIONS_MAX, POSITIONS_STEP, POSITIONS_DEFAULT = 5, 100, 5, 30

#: Widget keys, by input.
RAIL = {"date": "rail_date", "style": "rail_style", "universe": "rail_universe", "index": "rail_index",
        "capital": "rail_capital", "positions": "rail_positions"}
_REQUEST = "run_requested"
_INDEXED = ("India Indexes", "US Indexes")


class RunFailed(Exception):
    """A run that could not build a book: what happened, and what to do about it."""

    def __init__(self, message: str, hint: str = ""):
        super().__init__(message)
        self.message, self.hint = message, hint


def today_ist() -> date:
    """Today in India. The host's clock is UTC, a day behind India until 05:30 every morning."""
    return (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).date()


def init_rail() -> None:
    """Default values for the rail's widgets, set once, before any of them is drawn."""
    for name, value in (("date", today_ist()), ("style", STYLE_LABELS[0]), ("universe", UNIVERSE_OPTIONS[0]),
                        ("capital", CAPITAL_DEFAULT), ("positions", POSITIONS_DEFAULT)):
        st.session_state.setdefault(RAIL[name], value)


# ── The address ────────────────────────────────────────────────────────────

def encode(ctx: Mapping[str, Any]) -> Dict[str, str]:
    """The address of a finished run, or {} for one that has none (a Custom List)."""
    universe, when = str(ctx.get("universe") or ""), ctx.get("anchor_date")
    style = NCO_STYLES.get(str(ctx.get("investment_style")))
    if universe not in UNIVERSE_OPTIONS or universe == "Custom List" or not style or not isinstance(when, date):
        return {}
    out = {"date": when.strftime("%Y-%m-%d"), "style": style.lower(), "universe": universe}
    if ctx.get("selected_index"):
        out["index"] = str(ctx["selected_index"])
    out["capital"] = f"{float(ctx.get('capital') or CAPITAL_DEFAULT):.0f}"
    out["positions"] = str(int(ctx.get("num_positions") or POSITIONS_DEFAULT))
    return out


def decode(params: Mapping[str, str], today: Optional[date] = None) -> Optional[Dict[str, Any]]:
    """Inputs read from an address, or None when it holds no complete, valid run.

    The address is typed by anyone, so every value is checked against what the rail itself would accept.
    """
    today = today or today_ist()
    try:
        when = datetime.strptime(params["date"], "%Y-%m-%d").date()
        style = {code.lower(): label for label, code in NCO_STYLES.items()}[params["style"].lower()]
        universe = params["universe"]
        capital = int(params.get("capital", CAPITAL_DEFAULT))
        positions = int(params.get("positions", POSITIONS_DEFAULT))
    except (KeyError, ValueError):
        return None
    if (not EARLIEST_DATE <= when <= today or universe not in UNIVERSE_OPTIONS or universe == "Custom List"
            or not CAPITAL_MIN <= capital <= CAPITAL_MAX
            or positions not in range(POSITIONS_MIN, POSITIONS_MAX + 1, POSITIONS_STEP)):
        return None
    out: Dict[str, Any] = {"date": when, "style": style, "universe": universe, "capital": capital,
                           "positions": positions}
    if universe in _INDEXED:
        index = params.get("index") or get_default_index(universe)
        if index not in get_index_options(universe):
            return None
        out["index"] = index
    return out


def restore_from_address() -> None:
    """On a session's first pass, take the run named in the address: fill the rail with it and ask for it."""
    if st.session_state.get("address_read"):
        return
    st.session_state["address_read"] = True
    inputs = decode(st.query_params.to_dict())
    if inputs:
        request_run(**inputs)


def write_address(ctx: Mapping[str, Any], page: str) -> None:
    """Put the book on screen in the address bar, leaving parameters that are not ours alone.

    Called after st.navigation, and always on a page change: moving to another page clears the
    address in the browser while the server still reports the old one.
    """
    want = encode(ctx)
    have = st.query_params.to_dict()
    kept = {k: v for k, v in have.items() if k not in RAIL}
    if {**kept, **want} != have or st.session_state.get("address_page") != page:
        st.session_state["address_page"] = page
        st.query_params.from_dict({**kept, **want})


# ── Asking for a run ───────────────────────────────────────────────────────

def request_run(**inputs: Any) -> None:
    """Set the rail to these inputs, keep the rest, and run. Safe as a button's callback or before the rail is drawn."""
    for name, value in inputs.items():
        st.session_state[RAIL[name]] = value
    st.session_state[_REQUEST] = True


def take_request() -> bool:
    """True once for each request_run()."""
    return bool(st.session_state.pop(_REQUEST, False))


def months_back(months: int) -> date:
    """The same day this many months before today, held to the month's length."""
    today = today_ist()
    year, month = divmod(today.year * 12 + today.month - 1 - months, 12)
    for day in range(today.day, 27, -1):
        try:
            return date(year, month + 1, day)
        except ValueError:
            continue
    return date(year, month + 1, min(today.day, 28))


def render_past_date_buttons(key: str, *, lead: str = "") -> None:
    """Three one-click tests: the same settings, curated on a past date, so Performance has something to measure."""
    if lead:
        st.markdown(f'<div class="action-lead">{lead}</div>', unsafe_allow_html=True)
    with st.container(key=f"actions-{key}", horizontal=True):
        for label, months in (("3 months ago", 3), ("6 months ago", 6), ("1 year ago", 12)):
            st.button(label, key=f"{key}-{months}", on_click=request_run, kwargs={"date": months_back(months)})

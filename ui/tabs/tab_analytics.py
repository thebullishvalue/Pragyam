"""
PRAGYAM — The book against a benchmark, its own shadow, and the other styles.

Three comparisons, one question each. The benchmark answers "did it beat the
market?". The equal-weight shadow of the SAME holdings answers the narrower
and more actionable "with the names fixed, did the weights help?". The other
styles' books — each curated from this run's own inputs — answer "would a
different style have done better from this date?", with how far each book
overlaps this one and whether the gap clears the noise stated beside it.

Author: @thebullishvalue
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from ui.components import (
    render_chart_panel,
    render_empty_state,
    panel,
    render_kpi_strip,
    render_notice_rail,
    render_section_header,
    render_table_panel,
)
import say
from clock import today_ist
from ui.session import render_past_date_buttons
from ui.shared import counted, num, style_spec
from nco import METHOD_ORDER, METHOD_SPECS
import html as html_module
from datetime import date, datetime

from logger_config import get_console

# Charts are optional: a missing plotly must degrade this tab to its tables
# and readouts rather than take the whole app down on import.
try:
    from charts import (create_benchmark_comparison_chart)
    CHARTS_AVAILABLE = True
except ImportError:                                     # pragma: no cover
    CHARTS_AVAILABLE = False

log = get_console()

# The equal-weight shadow's name everywhere it appears. It must not read
# "Equal Weight": that is a STYLE, whose book can hold different names, and
# both now sit on the same chart.
SHADOW_LABEL = "Equal split"

# The dash each style's book is drawn with as a comparison line. Fixed per
# style rather than by position, so a style looks the same whichever one ran.
PEER_DASH = {"EQUAL": "solid", "ERC": "dashdot", "HRP": "longdash", "REVERSAL": "dot", "TWIN": "dash"}

# Below this many daily returns the gap between two books is not read for
# noise at all: a t-statistic over a couple of weeks is itself mostly noise.
NOISE_MIN_DAYS = 20
# |t| at or above this and the gap is called beyond noise.
NOISE_T = 2.0

PeerUnits = Tuple[Tuple[str, Tuple[str, ...], Tuple[float, ...]], ...]


@st.cache_data(ttl=1800, show_spinner=False)
def _analytics_series_cached(
    symbols: Tuple[str, ...], units: Tuple[float, ...],
    anchor_iso: str, days_back: int,
    bench_ticker: str, bench_name: str,
    alt_units: Optional[Tuple[float, ...]] = None,
    peer_units: Optional[PeerUnits] = None,
    tickers: Optional[Tuple[Tuple[str, str], ...]] = None,
):
    """Cached wrapper around analytics.build_return_series.

    Keyed on the exact (symbols, units, anchor, benchmark, alt_units,
    peer_units) tuple so the yfinance fetch runs ONCE per unique window and
    every subsequent render/tab-switch hits cache — no repeated downloads.
    Returns (port_value, port_returns, bench_returns, err, unpriced, alt_value,
    bench_value, peers, name_prices). Compute stays in analytics.py; caching lives here (the
    Streamlit boundary), mirroring _load_historical_data / _detect_regime_cached.

    `alt_units` is the equal-weight shadow book over the SAME symbols. It rides
    along on this one call (rather than a second cached call with a different
    unit vector) so the comparison costs zero extra downloads and both series
    are guaranteed to share one price panel and one start date.

    `peer_units` is ``((style code, symbols, units), ...)`` — the other styles'
    books from this run. Their names join the same download for the same
    reason. `tickers` maps stored symbols to Yahoo tickers for an uploaded list,
    whose market the symbol alone does not say.
    """
    from analytics import FETCH_FAILED, build_return_series
    _port = pd.DataFrame({"symbol": list(symbols), "units": list(units)})
    anchor_dt = datetime.fromisoformat(anchor_iso)
    _alt = dict(zip(symbols, alt_units)) if alt_units else None
    _peers = {code: dict(zip(syms, us)) for code, syms, us in (peer_units or ())}
    # Logged from INSIDE the cached body, so the terminal shows this step only
    # when it actually costs a download. A line on every rerun would say nothing
    # about the run and bury the lines that do.
    with log.task("Performance series",
                  f"{days_back}d · {len(symbols)} holdings · vs {bench_name}") as _t:
        _t.item("Anchor", anchor_dt.strftime("%Y-%m-%d"))
        if _alt:
            _t.detail("valuing the equal-weight shadow book on the same price panel")
        if _peers:
            _t.detail(f"valuing {counted(len(_peers), 'other style book')} on the same price panel")
        result = build_return_series(
            _port, days_back, bench_ticker, bench_name,
            anchor_date=anchor_dt, alt_quantities=_alt, peer_quantities=_peers,
            tickers=dict(tickers) if tickers else None,
        )
        _port_value, _, _bench_returns, _err, _unpriced, _, _, _peer_out, _ = result
        if _err:
            _t.fail(_err)
        else:
            for _code, _entry in _peer_out.items():
                if _entry.get("reason"):
                    _t.note(f"{METHOD_SPECS[_code]['label']} not compared — {_entry['reason']}")
            if _unpriced:
                # A dropped holding under-represents the book rather than
                # failing it, which is exactly the kind of quiet distortion that
                # has to be named.
                _t.note(f"{counted(len(_unpriced), 'holding')} could not be priced: "
                        + ", ".join(str(s) for s in _unpriced[:8])
                        + (" …" if len(_unpriced) > 8 else ""))
            if _bench_returns is None:
                _t.note(f"no {bench_name} series — the benchmark comparison will be empty")
            _n_points = len(_port_value) if _port_value is not None else 0
            _t.item("Window", f"{_port_value.index[0]:%Y-%m-%d} → {_port_value.index[-1]:%Y-%m-%d}"
                    if _n_points else "empty")
            _t.ok(f"{_n_points} daily points"
                  + (f" · book {float(_port_value.iloc[-1] / _port_value.iloc[0] - 1):+.2%}"
                     if _n_points > 1 and float(_port_value.iloc[0]) > 0 else ""))
    if _err == FETCH_FAILED:
        # Raised, not returned: st.cache_data keeps a return value for the TTL but
        # never an exception, so one rate-limited download is retried on the next
        # visit instead of being served as "unavailable" for half an hour.
        raise _SeriesFetchFailed(_err)
    return result


class _SeriesFetchFailed(RuntimeError):
    """The performance series' price download came back empty (analytics.FETCH_FAILED)."""


def _reads_covariance(method: str) -> bool:
    """Whether a style's weight formula reads the covariance (registry flag)."""
    return bool(style_spec(method).get("needs_covariance", True)) if method else False


def _book_weights(book: pd.DataFrame) -> Dict[str, float]:
    """Capital share per name as HELD at the anchor — units × price after
    integer-lot flooring, not the target weight the lots were cut from."""
    if "value" in book.columns:
        v = pd.to_numeric(book["value"], errors="coerce")
    else:
        v = (pd.to_numeric(book["units"], errors="coerce")
             * pd.to_numeric(book["price"], errors="coerce"))
    vals = v.fillna(0.0).to_numpy(dtype=float)
    total = float(vals.sum())
    if total <= 0:
        return {}
    return {str(s): float(x) / total for s, x in zip(book["symbol"], vals)}


def _gap_read(book_r: pd.Series, peer_r: pd.Series) -> Tuple[float, str]:
    """The t-statistic of the mean daily return gap (book minus peer), and
    how to read it.

    The gap is set against how far the two books drift apart day to day — the
    standard error of their mean daily difference — so two books that move
    together can clear the bar with a small gap, and two that wander apart
    cannot clear it with a large one. Identical books have no gap to test.
    """
    d = (book_r - peer_r).dropna()
    n = len(d)
    sd = float(d.std(ddof=1)) if n > 1 else float("nan")
    if np.isfinite(sd) and sd < 1e-10:
        return float("nan"), "same book"
    if n < NOISE_MIN_DAYS or not np.isfinite(sd):
        return float("nan"), f"under {NOISE_MIN_DAYS} sessions"
    t = float(d.mean()) / (sd / np.sqrt(n))
    return t, ("a real gap" if abs(t) >= NOISE_T else "could be chance")


def _render_style_comparison(
    *, portfolio: pd.DataFrame, style: str, method: str, m: Dict[str, Any],
    port_returns: pd.Series, bench_returns: Optional[pd.Series], rf: float,
    peer_books: Dict[str, pd.DataFrame], peer_out: Dict[str, Dict[str, Any]],
    peer_notes: Dict[str, str], has_shadow: bool,
    requested: int,
) -> None:
    """Style Comparison — this book against the book each OTHER style builds
    from the same run.

    The third question the tab answers, after the market and the shadow:
    "would a different style have done better from this date?". Each peer was
    curated at run time from this run's inputs, so the style is the one thing
    that differs; each is priced on this book's calendar from its first date.

    Two columns keep the table from crowning a winner it cannot support.
    OVERLAP is the capital two books hold in common: at a high overlap they
    cannot end far apart, whatever the style names suggest. The t column sets
    the gap against the two books' day-to-day drift apart, so a window of a
    few weeks reads as the noise it almost always is.
    """
    from analytics import compute_metrics

    if not peer_books and not peer_notes:
        return

    render_section_header("Style Comparison",
                          "The book each style would have built on the same day, held since",
                          icon="layers", accent="violet")

    w_book = _book_weights(portfolio)
    n_book = len(w_book)
    book_ret = float(m.get("total_return", 0.0))
    rows: List[Dict[str, Any]] = [{
        "Style": style,
        "Return": book_ret,
        "Volatility": m.get("volatility", np.nan),
        "Sharpe": m.get("sharpe", np.nan),
        "Worst Fall": m.get("max_drawdown", np.nan),
        "Book Edge": np.nan,
        "t": np.nan,
        "Read": "this book",
        "Overlap": 100.0,
        "Shared": f"{n_book}/{n_book}",
    }]
    left_out: List[str] = []
    partial: List[str] = []
    for code in METHOD_ORDER:
        if code == method:
            continue
        label = str(METHOD_SPECS[code]["label"])
        if code in peer_notes:
            left_out.append(f"{label} built no book ({peer_notes[code]})")
            continue
        if code not in peer_books:
            continue
        entry = peer_out.get(code) or {}
        v = entry.get("value")
        if v is None or len(v) < 2 or float(v.iloc[0]) == 0:
            left_out.append(f"{label} ({entry.get('reason') or 'no prices over these days'})")
            continue
        r = v.pct_change(fill_method=None).dropna()
        pm = compute_metrics(r, bench_returns, rf)
        ret = (float(v.iloc[-1]) / float(v.iloc[0]) - 1.0) * 100.0
        t, read = _gap_read(port_returns, r)
        w_peer = _book_weights(peer_books[code])
        rows.append({
            "Style": str(METHOD_SPECS[code]["label"]),
            "Return": ret,
            "Volatility": pm.get("volatility", np.nan),
            "Sharpe": pm.get("sharpe", np.nan),
            "Worst Fall": pm.get("max_drawdown", np.nan),
            "Book Edge": book_ret - ret,
            "t": t,
            "Read": read,
            "Overlap": sum(min(w_book.get(s, 0.0), w) for s, w in w_peer.items()) * 100.0,
            "Shared": f"{len(set(w_book) & set(w_peer))}/{len(w_peer)}",
        })
        if entry.get("unpriced"):
            partial.append(f"{label} without "
                           + ", ".join(entry["unpriced"][:6])
                           + (" …" if len(entry["unpriced"]) > 6 else ""))

    if len(rows) > 1:
        render_table_panel(
            pd.DataFrame(rows), "style-comparison",
            context=f"Same date, universe and capital · up to {requested} positions",
            meta=counted(len(port_returns), "session"),
            footer=_compare_foot(style, method, n_book, has_shadow, peer_books, w_book, partial, left_out),
            show_index=False,
            label_col="Style",
            precision=2,
            col_precision={"t": 1, "Overlap": 0},
            sign_color_cols={"Book Edge"},
            col_labels={"Return": "Return %", "Volatility": "Volatility %", "Worst Fall": "Worst fall %",
                        "Book Edge": "Ahead, pts", "Overlap": "Overlap %",
                        "Shared": "Shared", "Read": "Gap"},
            max_height=240,
        )

    elif left_out:
        render_empty_state("No other style to compare", "; ".join(left_out) + ".")
    _render_long_run()


def _compare_foot(style: str, method: str, n_book: int, has_shadow: bool, peer_books: Dict[str, pd.DataFrame],
                  w_book: Dict[str, float], partial: List[str], left_out: List[str]) -> str:
    """The Style Comparison's definitions, with what was left out and why."""
    defs = {
        "Ahead": f"This book's return less that style's, in percentage points. Green means {style} did better.",
        "t": f"The average daily gap between the two books against its usual swing. Below {NOISE_T:g} either way the gap "
             f"could be chance; it is not worked out on fewer than {NOISE_MIN_DAYS} sessions.",
        "Overlap": "The share of the money the two books hold in the same names. Books that overlap a lot cannot end far "
                   "apart.",
        "Shared": "Names both books hold, out of the names in that style's book.",
    }
    ew = set(_book_weights(peer_books["EQUAL"])) if "EQUAL" in peer_books else set()
    if has_shadow and ew and ew != set(w_book):
        why = (f"it can hold every name with a price, while {style} needs enough history to estimate risk"
               if ew > set(w_book) and _reads_covariance(method) else
               "it takes the first names in the universe's list, while this style chooses its own")
        defs["Equal Weight"] = (f"Not the same as {SHADOW_LABEL} above, which keeps this book's {n_book} names: {why}.")
    if partial:
        defs["Part priced"] = "; ".join(partial) + "."
    if left_out:
        defs["Not compared"] = "; ".join(left_out) + "."
    return say.glossary(defs)


def _render_long_run() -> None:
    """The record each style was kept on, beside a window that is a single draw."""
    specs = {str(METHOD_SPECS[c]["label"]): str(METHOD_SPECS[c]["long_run"])
             for c in METHOD_ORDER if METHOD_SPECS[c].get("long_run")}
    with panel("long-run", context="Over the long run · from past tests, not from this book"):
        st.markdown(say.glossary({**specs, "Why it is here":
                    "One stretch from one date cannot rank the styles. These tests cover many years."}),
                    unsafe_allow_html=True)


def _units_of(book: pd.DataFrame) -> Dict[str, float]:
    """{symbol: units} of a book frame (the curated book or a comparison book)."""
    return dict(zip(book["symbol"].astype(str),
                    pd.to_numeric(book["units"], errors="coerce").fillna(0.0).astype(float)))


def _render_style_attribution(
    *, portfolio: pd.DataFrame, style: str, method: str,
    peer_books: Dict[str, pd.DataFrame], peer_out: Dict[str, Dict[str, Any]],
    name_prices: pd.DataFrame, anchor_label: str,
) -> None:
    """Style Attribution — what each style's book held over the window, and what
    each name added to its return.

    The Style Comparison says how far apart the books ended; this says why. A
    name's return over the window is the same in every book, so the books differ
    only in how much of each they held: each pair of columns is one book's
    curated weight (as the Holdings page shows it) and the percentage points that
    name added to its return. The points come from the whole units held and sum
    exactly to each book's Return in the Style Comparison
    (analytics.holding_attribution), so the table is a decomposition of that gap,
    not an approximation of it. Rows follow the Holdings page's order. Only books
    the comparison could value appear.
    """
    from analytics import holding_attribution

    if name_prices is None or name_prices.empty:
        return
    books: List[Tuple[str, str]] = [(method, style)]
    units: Dict[str, Dict[str, float]] = {method: _units_of(portfolio)}
    for code in METHOD_ORDER:
        if code == method or code not in peer_books:
            continue
        v = (peer_out.get(code) or {}).get("value")
        if v is None or len(v) < 2 or float(v.iloc[0]) == 0:
            continue
        books.append((code, str(METHOD_SPECS[code]["label"])))
        units[code] = _units_of(peer_books[code])
    if len(books) < 2:
        return
    att = {code: holding_attribution(units[code], name_prices) for code, _ in books}
    if att[method].empty:
        return

    # The weight shown is each book's curated weight, as the Holdings page shows
    # it, so the two tabs read alike. The points still come from the whole units
    # held (above), which is what makes them add up to the book's return; held
    # and curated weight differ by a few hundredths of a point. A book stored
    # without its curated weight shows the held weight instead.
    def _shown_weight(code: str, book: pd.DataFrame) -> pd.Series:
        held = att[code]["weight"]
        if "weightage_pct" not in book.columns:
            return held
        w = pd.Series(pd.to_numeric(book["weightage_pct"], errors="coerce").to_numpy(),
                      index=book["symbol"].astype(str))
        return w[~w.index.duplicated()].reindex(held.index).fillna(held)

    shown = {code: _shown_weight(code, portfolio if code == method else peer_books[code])
             for code, _ in books}
    # Rows in the Holdings page's order (its own sort, so ties fall the same
    # way), then the names only the other styles held, by the largest weight
    # either gave them.
    names: List[str] = [s for s in portfolio.sort_values("weightage_pct", ascending=False)
                        ["symbol"].astype(str) if s in att[method].index]
    others = pd.concat([shown[code] for code, _ in books[1:]], axis=1).max(axis=1)
    others = others.drop(names, errors="ignore").sort_values(ascending=False, kind="stable")
    names.extend(others.index)
    px = name_prices.reindex(names)
    table = pd.DataFrame({"Name": names,
                          "Return": ((px["end"] / px["start"] - 1.0) * 100.0).to_numpy()})
    for code, _ in books:
        table[f"{code}_w"] = shown[code].reindex(names).to_numpy()
        table[f"{code}_c"] = att[code]["contrib"].reindex(names).to_numpy()

    short = {code: str(METHOD_SPECS.get(code, {}).get("short") or code) for code, _ in books}
    labels = {"Return": "Return %"}
    for code, _ in books:
        labels[f"{code}_w"] = f"{short[code]} %"
        labels[f"{code}_c"] = f"{short[code]} pts"
    totals = " · ".join(f"{short[code]} {float(att[code]['contrib'].sum()):+.2f}"
                        for code, _ in books)

    render_section_header("Style Attribution",
                          f"What each name added to each style's book since {anchor_label}",
                          icon="grid", accent="violet")
    render_table_panel(
        table, "style-attribution",
        context=f"{len(names)} names across {len(books)} books",
        meta=f"largest in {html_module.escape(short[method])} first",
        footer=say.glossary({
            "%": "The share each style gave the name. A dash means that book did not hold it.",
            "pts": "What the name added to that book's return, in percentage points: about its weight times its return, "
                      "worked out on the whole units held.",
            "Totals": f"Each book's points add up to its return: {totals}.",
        }),
        show_index=False,
        label_col="Name",
        precision=2,
        sign_color_cols={"Return"} | {f"{code}_c" for code, _ in books},
        col_labels=labels,
        max_height=420,
    )


def _render_analytics_tab(portfolio: pd.DataFrame):
    """Tab — Portfolio Analytics: track the curated book vs a universe-matched
    benchmark (adapted from the SWING Analysis engine, re-themed to Obsidian Quant).

    Anchored to the analysis date (metrics run anchor → today). Shows a normalized
    portfolio-vs-benchmark chart plus risk-adjusted, risk, and benchmark-comparison
    metric cards. Uses the LIVE curated portfolio (no upload); the yfinance fetch is
    cached (see _analytics_series_cached).

    The chart carries a THIRD line on every style but Equal Weight: the same
    selected names weighted 1/N (the EW Shadow). The benchmark measures the book
    against the market; the shadow measures the weighting decision alone, with
    selection held fixed. Omitted on Equal Weight runs, where it would duplicate
    the portfolio line.

    The other styles' books follow as legend-only lines and a Style Comparison
    table: each curated from this run's inputs at run time (run_context
    "peers"), valued off the same download and calendar as this book.
    """
    from analytics import (CAGR_MIN_DAYS, compute_metrics, is_price_index, resolve_benchmark,
                           resolve_risk_free_rate)
    from charts import create_benchmark_comparison_chart

    # Scope comes from the FROZEN run_context — the universe this book was
    # actually curated under. Browsing the sidebar after a run must not resolve
    # the benchmark against a different universe than the holdings came from.
    _ctx = st.session_state.get("run_context") or {}
    # The rail is read only when there is no context at all: an ETF book has no index, and
    # filling that from the rail measured it against whatever index was being browsed.
    _scope = _ctx if _ctx.get("universe") else {
        "universe": st.session_state.get("selected_universe") or "default",
        "selected_index": st.session_state.get("selected_index")}
    universe, selected_index = _scope["universe"], _scope.get("selected_index")
    bench_ticker, bench_name = resolve_benchmark(universe, selected_index, _ctx.get("custom_market"))
    RISK_FREE_RATE = resolve_risk_free_rate(bench_ticker)

    # Guard: needs a curated portfolio with priced units.
    if portfolio is None or portfolio.empty or "symbol" not in portfolio.columns or "units" not in portfolio.columns:
        render_empty_state("No book yet", "Run an analysis to build one. This page then follows it against the market.",
                           action_label="Run Analysis in the rail")
        return

    # ── ANCHOR = the analysis date THIS PORTFOLIO was curated under (frozen in
    #    run_context — see _intel_context's docstring), NOT the live sidebar
    #    date picker. Browsing the sidebar to a different date after a run must
    #    not silently re-anchor the already-curated book's performance window.
    #    Metrics run anchor -> today; the window is dictated by the anchor (no
    #    user timeframe picker). Handle edge cases. ──
    _run_ctx = st.session_state.get("run_context") or {}
    _sel = _run_ctx.get("anchor_date") or st.session_state.get("selected_date")
    # datetime first: it is a subclass of date, and left as one it cannot be
    # compared with `today` below.
    anchor_date = _sel.date() if isinstance(_sel, datetime) else (
        _sel if isinstance(_sel, date) else today_ist()
    )
    today = today_ist()

    # Edge: anchor is today or in the future → no forward history to measure.
    if anchor_date >= today:
        render_empty_state(
            "Nothing to measure yet",
            f"This book is dated {anchor_date.strftime('%d %b %Y')}, so no session has passed since. The page fills in as "
            "days pass. To see how the same settings would have done, build the book on a past date.")
        render_past_date_buttons("perf")
        return

    # The book was sized at the close of the day it was PRICED on. That is earlier than its own date
    # when the date is a weekend, a holiday, or a day whose close was not in yet; measured from the
    # date, the first move after the purchase was left out.
    _priced = _run_ctx.get("priced_on")
    if isinstance(_priced, date):
        anchor_date = min(anchor_date, _priced)
    _elapsed_days = (today - anchor_date).days
    # Fetch enough calendar days to cover the anchor window (+buffer for alignment);
    # build_return_series then clips precisely to anchor → today.
    days_back = _elapsed_days + 10
    anchor_dt = datetime.combine(anchor_date, datetime.min.time())

    # ── Fetch + compute (CACHED) ───────────────────────────────────────────────
    #  The heavy yfinance fetch is behind _analytics_series_cached, keyed on the
    #  (symbols, units, anchor, benchmark) tuple, so it runs at most ONCE per
    #  unique window and every tab-switch / cosmetic rerun hits cache. Metrics
    #  render immediately on opening the tab — a scoped spinner only shows during
    #  the genuine first (cache-miss) fetch.
    _symbols = tuple(str(s) for s in portfolio["symbol"].tolist())
    _units = tuple(float(u or 0) for u in portfolio["units"].tolist())

    # ── Equal-weight shadow book ───────────────────────────────────────────────
    # A third reference line. The benchmark answers "did the book beat the
    # market?"; this answers the narrower and more actionable question "did the
    # WEIGHTS earn their complexity?" — THIS book's holdings, same anchor, same
    # capital, split 1/N instead of by the style's own weights. Integer-lot
    # flooring included, so it is a real alternative book rather than an
    # idealized fractional one.
    #
    # It isolates the WEIGHTING, not the style: a genuine Equal Weight run is no
    # longer confined to the covariance-eligible names (see
    # nco.compute_nco_portfolio), so it can select a different set. Holding the
    # holdings fixed is what makes this a clean read on the weights.
    #
    # Suppressed on Equal Weight runs, where the trace would draw the portfolio
    # line twice.
    _style = _run_ctx.get("investment_style", "Equal Weight")
    _eq_capital = float(_run_ctx.get("capital") or st.session_state.get("capital") or 0.0)
    _alt_units: Optional[Tuple[float, ...]] = None
    # Drawn for every style EXCEPT equal weight itself, where the trace would
    # draw the portfolio line twice. Keyed off the registry code rather than the
    # display label so renaming a style cannot silently re-enable the duplicate.
    if _run_ctx.get("curation") != "EQUAL" and _eq_capital > 0 and "price" in portfolio.columns:
        _n = len(portfolio)
        _per_pos = _eq_capital / _n if _n else 0.0
        _prices = pd.to_numeric(portfolio["price"], errors="coerce")
        if _per_pos > 0 and _prices.notna().all() and (_prices > 0).all():
            _alt_units = tuple(float(np.floor(_per_pos / p)) for p in _prices)
            # An equal slice that can't buy a single share of even one name
            # makes the comparison meaningless rather than merely approximate.
            if not any(u > 0 for u in _alt_units):
                _alt_units = None

    # ── The other styles' books ────────────────────────────────────────────────
    # Curated at run time from this run's inputs and frozen in run_context
    # (see the "Comparison books" step in app.py). Registry order, so the table
    # reads the same way on every run.
    _peer_books: Dict[str, pd.DataFrame] = _run_ctx.get("peers") or {}
    _peer_units: Optional[PeerUnits] = tuple(
        (code,
         tuple(str(s) for s in _peer_books[code]["symbol"]),
         tuple(float(u or 0) for u in _peer_books[code]["units"]))
        for code in METHOD_ORDER if code in _peer_books
    ) or None

    try:
        with st.spinner(f"Loading performance history · {bench_name} benchmark…"):
            (port_value, port_returns, bench_returns, err, unpriced,
             alt_value, bench_value, peer_out, name_prices) = _analytics_series_cached(
                _symbols, _units, anchor_dt.isoformat(), days_back, bench_ticker, bench_name,
                alt_units=_alt_units, peer_units=_peer_units,
                tickers=tuple(sorted((_run_ctx.get("custom_tickers") or {}).items())) or None,
            )
    except _SeriesFetchFailed as _e:
        log.error(f"Performance series: {_e}")
        render_notice_rail([{"kind": "danger", "title": "Prices did not load",
                             "body": "Yahoo Finance sent nothing back, which usually passes in a minute. Open this page "
                                     "again to retry."}])
        return

    if err:
        log.error(f"Performance series: {err}")
        render_notice_rail([{"kind": "danger", "title": "This book could not be followed",
                             "body": "There are not enough prices for its holdings since it was built. Try a later or an "
                                     "earlier date."}])
        return

    # Surface any held symbols that couldn't be priced/matched — the metrics below
    # exclude them, so the reported performance is for the priced remainder only.
    if unpriced:
        _shown = ", ".join(html_module.escape(s) for s in unpriced[:12])
        _more = f" (+{len(unpriced) - 12} more)" if len(unpriced) > 12 else ""
        render_notice_rail([{"kind": "warning", "title": f"{counted(len(unpriced), 'holding')} without prices",
                             "body": f"{_shown}{_more}. Every figure on this page leaves them out."}])

    # Edge: too few trading days since the anchor to compute meaningful metrics.
    if len(port_returns) < 2:
        render_empty_state(
            "Too early to measure",
            f"Only {counted(len(port_returns), 'session')} of returns since {anchor_date.strftime('%d %b %Y')}, and the "
            "figures here need more. Come back in a few days, or build the book on an earlier date.")
        render_past_date_buttons("perf")
        return

    m = compute_metrics(port_returns, bench_returns, RISK_FREE_RATE)

    # ── The answer first: did it make money, did it beat the market, what did it cost in risk ──
    _ret = float(m.get("total_return", 0.0) or 0.0)
    _bench_ret = ((float(bench_value.iloc[-1]) / float(bench_value.iloc[0]) - 1.0) * 100.0
                  if bench_value is not None and len(bench_value) > 1 and float(bench_value.iloc[0]) else None)
    _gap = _ret - _bench_ret if _bench_ret is not None else None

    def _tone(v: Optional[float]) -> str:
        return "neutral" if v is None or round(v, 2) == 0 else "success" if v > 0 else "danger"

    render_kpi_strip([
        {"label": "Book Return", "value": f"{_ret:+.2f}%",
         "subtext": f"Since {anchor_date.strftime('%d %b %Y')}", "color_class": _tone(_ret)},
        {"label": f"{bench_name}", "value": f"{_bench_ret:+.2f}%" if _bench_ret is not None else "—",
         "subtext": "Same days, without dividends" if is_price_index(bench_ticker) else "Same days", "color_class": "neutral"},
        {"label": "Difference", "value": f"{_gap:+.2f} pts" if _gap is not None else "—",
         "subtext": "Book minus market", "color_class": _tone(_gap)},
        {"label": "Worst Fall", "value": f"{float(m.get('max_drawdown', 0.0) or 0.0):.2f}%",
         "subtext": "Largest drop from a high", "color_class": "neutral"},
        {"label": "Volatility", "value": f"{float(m.get('volatility', 0.0) or 0.0):.1f}%",
         "subtext": "A year's worth", "color_class": "neutral"},
    ], max_cols=5, key="perf-headline")
    # ── Relative performance: header → anchor-window chip → normalized chart ────
    _has_alt = alt_value is not None and len(alt_value) > 1 and float(alt_value.iloc[0]) != 0
    # The other styles' value series that could be priced over this window.
    _peer_lines = [
        (code, str(METHOD_SPECS[code]["label"]), peer_out[code]["value"])
        for code in METHOD_ORDER
        if code in peer_out and len(peer_out[code]["value"]) > 1
        and float(peer_out[code]["value"].iloc[0]) != 0
    ]
    _rel_sub = (
        f"This book against {bench_name}" + (" and an equal split of its own names" if _has_alt else "")
    )
    render_section_header("Relative Performance", _rel_sub, icon="activity", accent="accent")
    # Normalize the benchmark from its PRICE series on the portfolio's own
    # calendar. (1 + returns).cumprod() would start a bar late and rebase there,
    # under-reporting the benchmark and disagreeing with the cards below.
    _bench_series = bench_value if (bench_value is not None and len(bench_value) > 1) else None
    _lines = {}
    if _has_alt:
        _eq_ret = (float(alt_value.iloc[-1]) / float(alt_value.iloc[0]) - 1.0) * 100.0
        _edge = m.get("total_return", 0.0) - _eq_ret
        _lines[SHADOW_LABEL] = (
            f"The same {counted(len(portfolio), 'holding')} with equal money in each. {_style}'s weights "
            + ("made no difference to the return." if round(_edge, 2) == 0 else
               f"{'added' if _edge > 0 else 'cost'} {abs(_edge):.2f} points of return.")
            + (" They are chosen to spread risk, so they cost return as often as they add it."
               if style_spec(_run_ctx).get("rc_target") in ("equal", "cluster") else ""))
    if _bench_ret is not None and is_price_index(bench_ticker):
        _lines[bench_name] = ("The index's price, without dividends; the book's prices include them. That favours the book: "
                              "dividends added about 1.1% a year to the Nifty 50 and 1.9% to the S&P 500 from 2015 to 2026.")
    if _peer_lines:
        _lines["Other styles"] = "Pale in the legend. Press one to draw it."
    if CHARTS_AVAILABLE and len(port_value) > 0:
        fig = create_benchmark_comparison_chart(
            port_value, _bench_series, bench_name, m.get("total_return", 0.0),
            alt_series=alt_value if _has_alt else None,
            alt_label=SHADOW_LABEL,
            peer_series=[(label, series, PEER_DASH.get(code, "dot"))
                         for code, label, series in _peer_lines],
        )
        # The anchor window belongs in the PANEL HEADER, which is the app's
        # slot for "which instrument, which window" — not in a chip and a note
        # stacked between the section header and the chart. Those two lines
        # were three near-empty rows deep before the plot started, each holding
        # one short phrase across a 1900px measure, and the panel header was
        # already saying the same thing in fewer words one row further down.
        render_chart_panel(
            fig, "benchmark",
            context=f"{anchor_date.strftime('%d %b %Y')} → {port_value.index[-1]:%d %b %Y} · "
                    "every line starts at 100",
            meta=counted(len(port_returns), "session"),
            footer=say.glossary(_lines),
        )

    # ── Head-to-head comparison ───────────────────────────────────────────────
    # One table, three books, read horizontally. This replaced four stacked
    # 6-card rows: every number was present but answering "how does my book
    # compare?" meant scanning disconnected blocks and holding figures in
    # memory. Only statistics that exist for a single book go here; genuinely
    # pairwise ones (beta, capture, tracking error) follow below.
    _cagr_ok = m.get("cagr_meaningful", True)
    render_section_header(
        "Return and Risk",
        "The same days, side by side"
        + ("" if _cagr_ok else " · too few sessions for yearly returns"),
        icon="zap", accent="emerald",
    )

    _alt_m = None
    if _has_alt:
        _alt_r = alt_value.pct_change(fill_method=None).dropna()
        _alt_m = compute_metrics(_alt_r, bench_returns, RISK_FREE_RATE)
        _alt_total = (float(alt_value.iloc[-1]) / float(alt_value.iloc[0]) - 1.0) * 100.0
    _bench_m = None
    if bench_returns is not None and len(bench_returns) > 2:
        _bench_m = compute_metrics(bench_returns, bench_returns, RISK_FREE_RATE)

    def _col(metric, fmt="{:+.2f}%", src=None):
        vals = []
        for mm in (m, _alt_m, _bench_m):
            if mm is None:
                vals.append(None)
            else:
                vals.append(mm.get(metric))
        if src is not None:
            vals[1] = src
        return vals

    # (row label, metric key, format, higher_is_better, show?)
    rows_spec = [
        ("Return %",   "total_return",  "{:+.2f}%", True,  True),
        ("Return a year %",            "cagr",          "{:+.2f}%", True,  _cagr_ok),
        ("Volatility %",      "volatility",    "{:.2f}%",  False, True),
        ("Sharpe",          "sharpe",        "{:.2f}",   True,  True),
        ("Sortino",         "sortino",       "{:.2f}",   True,  True),
        ("Worst fall %",    "max_drawdown",  "{:.2f}%",  True,  True),
        ("Calmar",          "calmar",        "{:.2f}",   True,  _cagr_ok),
        ("Bad day %",       "var_95",        "{:.2f}%",  True,  True),
        ("Worst days %",      "cvar_95",       "{:.2f}%",  True,  True),
        ("Days up %",        "win_rate",      "{:.0f}%",  True,  True),
    ]

    # Built as a frame and handed to the one table primitive. This was 60
    # lines of hand-built <table> markup with its own <style> inside an
    # iframe — a second table system, in a second typeface, that no token
    # could reach. `best_in_row` keeps the one thing that markup did carry:
    # the winning cell per row, with the polarity stated per row because this
    # table mixes returns with drawdowns.
    # THE SHADOW COLUMN ONLY EXISTS WHEN THERE IS A SHADOW.
    #
    # It used to be emitted unconditionally, which broke this table on the
    # DEFAULT style. On an Equal Weight run the shadow is suppressed — it would
    # be the same book twice — so that column was all-NaN, and worse, its
    # header was the string "Equal Weight", which is also `_style`. Two columns
    # with one name makes `view[c]` return a DataFrame instead of a Series, so
    # every cell rendered as a stringified pandas object:
    # "Equal Weight 1.091768 Equal Weight NaN Name: 0, dtype: object", and the
    # per-row winner compared a frame against a float.
    #
    # Dropping the column when it carries nothing fixes both at once, and the
    # dedupe below means no future style name colliding with the benchmark's
    # can reintroduce it.
    _cols = [(_style, 0)]
    if _has_alt:
        _cols.append((SHADOW_LABEL, 1))
    if _bench_m is not None:
        _cols.append((bench_name, 2))
    _seen: dict[str, int] = {}
    heads = []
    for name, _ in _cols:
        _seen[name] = _seen.get(name, 0) + 1
        heads.append(name if _seen[name] == 1 else f"{name} ({_seen[name]})")

    hh_rows, hh_polarity, hh_precision = [], [], {}
    for label, key, fmt, hib, show in rows_spec:
        if not show:
            continue
        vals = _col(key)
        # Equal-weight period return comes from the shadow series directly, so
        # it matches the chart legend exactly rather than being recomputed.
        if key == "total_return" and _has_alt:
            vals[1] = _alt_total
        hh_rows.append([label] + [
            (vals[i] if (vals[i] is not None and np.isfinite(vals[i])) else np.nan)
            for _, i in _cols])
        hh_polarity.append(bool(hib))
        hh_precision[label] = 0 if fmt.endswith("{:.0f}%") else 2

    _defs = {"Green": "The best value in the row."}
    if _has_alt:
        _defs[SHADOW_LABEL] = f"The same {counted(len(portfolio), 'holding')} with equal money in each, so only the weights differ."
    _defs["Sharpe"] = f"Return above cash, taken as {RISK_FREE_RATE * 100:g}% a year, for each unit of volatility. Higher is better."
    _defs["Sortino"] = "The same, counting only the days that fell short of cash as risk."
    if _cagr_ok:
        _defs["Calmar"] = "Return a year divided by the worst fall."
    _defs["Bad day"] = "One day in twenty was worse than this (value at risk, 95%)."
    _defs["Worst days"] = "The average of those days (expected shortfall)."
    hh = pd.DataFrame(hh_rows, columns=["Metric"] + heads)
    render_table_panel(
        hh, "head-to-head",
        context=" · ".join(heads),
        show_index=False,
        label_col="Metric",
        precision=2,
        best_in_row=hh_polarity,
        max_height=560,
        footer=say.glossary(_defs),
    )
    _render_style_comparison(
        portfolio=portfolio, style=_style, method=str(_run_ctx.get("curation") or ""),
        m=m, port_returns=port_returns, bench_returns=bench_returns, rf=RISK_FREE_RATE,
        peer_books=_peer_books, peer_out=peer_out,
        peer_notes=_run_ctx.get("peer_notes") or {}, has_shadow=_has_alt,
        requested=int(_run_ctx.get("num_positions") or len(portfolio)),
    )
    _render_style_attribution(
        portfolio=portfolio, style=_style, method=str(_run_ctx.get("curation") or ""),
        peer_books=_peer_books, peer_out=peer_out, name_prices=name_prices,
        anchor_label=anchor_date.strftime("%d %b %Y"),
    )

    # ── Relationship to benchmark ─────────────────────────────────────────────
    # These have no meaning for a single book — every one is a statistic ABOUT
    # the pairing — so they cannot live in the table above.
    render_section_header("Against the Market", f"How the book moves with {bench_name}",
                          icon="compass", accent="cyan")
    # One strip, not six hand-placed columns: the strip owns the wrapping rule,
    # so this row reflows to two rows of three on a tablet instead of six
    # columns squeezed to 90px each.
    _b = m.get("beta", 1)
    # Alpha reports the ANNUALIZED CAPM residual once the window can carry one,
    # and the PERIOD residual before that. Both answer "did the book beat what
    # its beta entitled it to"; only the first also claims a per-annum rate,
    # which is the part a six-week window cannot support. The card previously
    # printed a dash and "Window too short" for the whole metric, which read as
    # a broken feature rather than a withheld annualization — the residual was
    # always computable and is the number a reader actually wants.
    # alpha_days is 0 only when the benchmark series never overlapped the book's
    # window — no pairing, so no residual. That is the one case with genuinely
    # nothing to print, and it is a different statement from a short window.
    _a_days = int(m.get("alpha_days", 0) or 0)
    _a_paired = _a_days > 0
    _a_annual = _a_paired and _cagr_ok and _a_days >= CAGR_MIN_DAYS
    _a = m.get("alpha", 0) if _a_annual else m.get("alpha_period", 0)
    # None when the window has no day the benchmark rose (or fell) on.
    _uc, _dc = num(m.get("up_capture")), num(m.get("down_capture"))
    render_kpi_strip([
        {"label": "Beta", "value": f"{_b:.2f}", "subtext": f"Moves {_b:.2f}% when the market moves 1%".replace("-", "−"),
         "color_class": "neutral"},
        {"label": "Alpha",
         "value": f"{_a:+.2f}%" if _a_paired else "—",
         "subtext": ("A year, beyond what beta explains" if _a_annual else
                     f"Over {counted(_a_days, 'session')}, beyond what beta explains") if _a_paired else
                    f"No days shared with {bench_name}",
         "color_class": ("success" if _a > 0 else "danger" if _a < 0 else "neutral")
                        if _a_paired else "neutral"},
        {"label": "Correlation", "value": f"{m.get('correlation', 0):.2f}",
         "subtext": f"The market explains {m.get('r_squared', 0):.0%} of its moves", "color_class": "neutral"},
        {"label": "Tracking Error", "value": f"{m.get('tracking_error', 0):.1f}%",
         "subtext": "How far it strays from the market in a year", "color_class": "neutral"},
        {"label": "Up Capture", "value": f"{_uc:.0f}%" if _uc is not None else "—", "subtext": "Of the market's gain on days it rose",
         "color_class": "neutral"},
        {"label": "Down Capture", "value": f"{_dc:.0f}%" if _dc is not None else "—", "subtext": "Of the market's loss on days it fell",
         "color_class": "neutral"},
    ], max_cols=3, key="benchmark-rel")

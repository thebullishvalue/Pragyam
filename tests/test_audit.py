"""Regression tests for the defects found by the v13.4 audit. Offline: python -m pytest tests"""
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import analytics as A                                                    # noqa: E402
import app                                                               # noqa: E402
import backdata                                                          # noqa: E402
import charts                                                            # noqa: E402
import nco                                                               # noqa: E402
import regime as R                                                       # noqa: E402
import universe as U                                                     # noqa: E402
from ui.tabs.tab_broker import _sync_broker_json, _sync_gaps, _sync_repeats  # noqa: E402


# ── allocator ────────────────────────────────────────────────────────────────
def panel(n=40, t=400, seed=3):
    rng = np.random.default_rng(seed)
    px = 100 * np.exp(np.cumsum(rng.normal(3e-4, 0.015, (t, n)) + rng.normal(0, 0.008, (t, 1)), axis=0))
    return pd.DataFrame(px, index=pd.bdate_range("2024-01-01", periods=t), columns=[f"S{i:02d}" for i in range(n)])


def book(px, method, n=15, capital=2.5e6):
    hist = [(d, pd.DataFrame({"symbol": r.dropna().index, "price": r.dropna().to_numpy()})) for d, r in px.iterrows()]
    return nco.compute_nco_portfolio(hist, px.iloc[-1].dropna().to_dict(), capital, n, method=method)


@pytest.mark.parametrize("method", nco.METHOD_ORDER)
def test_every_style_respects_capital_cap_and_count(method):
    b = book(panel(), method)
    assert 0 < len(b) <= 15 and not b["symbol"].duplicated().any()
    assert b["value"].sum() <= 2.5e6 + 1e-6
    assert b["weightage_pct"].sum() == pytest.approx(100)
    assert b["weightage_pct"].max() <= 10 + 1e-6


def test_reversal_reports_names_without_a_trend_reading():
    px = panel()
    px.iloc[:200, :10] = np.nan
    at = book(px, "REVERSAL").attrs
    assert at["nco_universe_requested"] == 40 and at["nco_universe"] == 30
    assert at["nco_trend_excluded"] == {f"S{i:02d}": 200 for i in range(10)}


def test_reversal_does_not_hold_a_frozen_quote_and_unprices_an_old_one():
    px = panel()
    px.iloc[:, 5] = 100 * np.exp(-0.004 * np.arange(400))
    px.iloc[-60:, 5] = px.iloc[-61, 5]
    b = book(px, "REVERSAL")
    assert "S05" in b.attrs["nco_trend_excluded"] and "S05" not in set(b["symbol"])
    old = panel()
    old.iloc[100:140, 7] = old.iloc[100, 7]
    assert "S07" not in book(old, "REVERSAL").attrs["nco_trend_excluded"]


def test_twin_engine_is_half_strong_and_apart_and_half_diversified():
    px = panel(seed=3)
    px["S00"] = 100 * np.exp(np.cumsum(np.random.default_rng(9).normal(4e-3, 0.012, len(px))))   # strong, on its own
    px["S01"] = px["S00"] * 1.0001                                                               # the same thing again
    b = book(px, "TWIN", n=40)
    w = b.set_index("symbol")["weightage_pct"]
    assert w["S00"] + w.get("S01", 0) > 5 and w.max() <= 10 + 1e-6
    assert 12 <= len(b) < 40 and b.attrs["nco_short_cause"] == "twin_mix"
    pd.testing.assert_frame_equal(b, book(px, "TWIN", n=40))


def test_twin_engine_takes_few_names_new_names_and_no_history():
    px = panel()
    assert len(book(px.iloc[:, :4], "TWIN", n=4)) == 4
    px.iloc[:300, 0] = np.nan
    assert "S00" not in set(book(px, "TWIN")["symbol"])
    assert not book(px.iloc[:, :8].tail(100), "TWIN").empty
    assert book(px.tail(30), "TWIN").empty


# ── metrics ──────────────────────────────────────────────────────────────────
def days(values, freq="B"):
    return pd.Series(values, index=pd.date_range("2026-01-01", periods=len(values), freq=freq), dtype=float)


def test_drawdown_counts_a_loss_on_the_first_day():
    assert A.compute_metrics(days([-0.10, 0.01, 0.01, 0.01]), None)["max_drawdown"] == pytest.approx(-10)


def test_sortino_is_downside_deviation():
    r = days(np.random.default_rng(0).normal(0, 0.01, 300))
    ex = r - 0.065 / 252
    want = ex.mean() / np.sqrt((np.minimum(ex, 0) ** 2).mean()) * np.sqrt(252)
    assert A.compute_metrics(r, None, 0.065)["sortino"] == pytest.approx(want)


def test_daily_calendar_annualises_on_365():
    assert A.periods_per_year(pd.date_range("2026-01-01", periods=60)) == 365
    assert A.periods_per_year(pd.bdate_range("2026-01-01", periods=60)) == 252


def test_usd_books_keep_their_tickers_and_rate():
    for universe in ("Commodities", "Crypto", "Currency", "US Indexes"):
        bench, _ = A.resolve_benchmark(universe)
        assert bench in A._USD_BENCHMARK_TICKERS
        assert A.resolve_risk_free_rate(bench) == A.US_RISK_FREE_RATE
    assert A.resolve_benchmark("Custom List", "ab12", "Global")[0] == "^GSPC"
    assert A.resolve_benchmark("Custom List", "ab12", "India")[0] == "^NSEI"
    assert A._to_yf_ticker("BAJAJ-AUTO") == "BAJAJ-AUTO.NS"


def fake_download(frames):
    def download(tickers, **_):
        names = [tickers] if isinstance(tickers, str) else list(tickers)
        cols = {(f, n): frames[n] for f in ("Close", "Open") for n in names if n in frames}
        return pd.DataFrame(cols)
    return download


def test_single_holding_and_unadjusted_demerger():
    idx = pd.bdate_range("2026-01-01", periods=30)
    px = pd.Series(100.0 + np.arange(30) * 0.1, index=idx)
    split = px.copy()
    split.iloc[15:] *= 0.6
    frames = {"^NSEI": px, "XYZ.NS": split}
    with mock.patch.object(A.yf, "download", fake_download(frames)):
        v, r, _, err, *_ = A.build_return_series(pd.DataFrame({"symbol": ["XYZ"], "units": [10.0]}), 40,
                                                 "^NSEI", "NIFTY 50", anchor_date=idx[0].to_pydatetime())
    assert err == "" and len(v) == 30
    assert r.min() > -0.01 and v.iloc[0] == pytest.approx(1000)


def test_uploaded_symbols_are_priced_under_their_own_tickers():
    idx = pd.bdate_range("2026-01-01", periods=10)
    frames = {"^GSPC": pd.Series(1.0, idx), "TCS.NS": pd.Series(5.0, idx), "AAPL": pd.Series(7.0, idx)}
    with mock.patch.object(A.yf, "download", fake_download(frames)):
        p, _ = A.fetch_analysis_data(["TCS", "AAPL"], 20, "^GSPC", "S&P 500", None, {"TCS": "TCS.NS"})
    assert p["TCS"].iloc[0] == 5 and p["AAPL"].iloc[0] == 7


# ── regime ───────────────────────────────────────────────────────────────────
def snapshot(n=40, rsi=60.0, osc=40.0, spread=0.0):
    e = np.linspace(-spread, spread, n)
    return pd.DataFrame({"symbol": [f"S{i}" for i in range(n)], "price": 110.0, "rsi latest": rsi + e,
                         "osc latest": osc + e, "zscore latest": 0.0, "ma20 latest": 105.0, "ma90 latest": 104.0,
                         "ma200 latest": 100.0, "dev20 latest": 1.0, "vap latest": 0.0})


def detect(df):
    return R.MarketRegimeDetector().detect([(datetime(2026, 1, i + 1), df) for i in range(10)]).factors


def test_a_name_without_a_200_day_average_is_not_below_it():
    df = snapshot()
    df.loc[:19, "ma200 latest"] = np.nan
    assert detect(df).trend["above_200dma"] == 1.0


def test_no_volume_is_unknown_breadth_not_divergent():
    df = snapshot()
    df["osc latest"] = pd.NA
    f = detect(df)
    assert f.breadth["quality"] == "UNKNOWN" and f.breadth["score"] == 0
    assert f.correlation["regime"] == "UNKNOWN"


def test_correlation_factor_can_read_high_and_low():
    assert detect(snapshot(rsi=30, osc=-60)).correlation["regime"] == "HIGH_CORRELATION"
    assert detect(snapshot(rsi=50, osc=0, spread=20)).correlation["regime"] == "LOW_CORRELATION"


# ── universes ────────────────────────────────────────────────────────────────
def test_fno_lots_reads_stocks_only():
    text = ("UNDERLYING,SYMBOL ,DEC-26\nNIFTY BANK ,BANKNIFTY ,30\nDerivatives on Individual Securities,Symbol ,\n"
            "360 ONE WAM ,360ONE ,500\nMahindra ,M&M ,200\n")
    assert U._parse_fno_lots(text) == ["360ONE", "M&M"]


def test_dow_has_thirty_distinct_members():
    assert len(U.DOW_JONES_TICKERS) == 30 == len(set(U.DOW_JONES_TICKERS))
    assert {"AXP", "GOOGL"} <= set(U.DOW_JONES_TICKERS) and not {"DOW", "VZ"} & set(U.DOW_JONES_TICKERS)


def test_list_is_never_fetched_unverified():
    assert "verify=False," not in Path(U.__file__).read_text()


# ── app shell ────────────────────────────────────────────────────────────────
def test_a_failed_fetch_is_not_cached():
    calls = []

    def fetch(**_):
        calls.append(1)
        if len(calls) == 1:
            raise ConnectionError("transient")
        return [(datetime(2026, 1, 1), None)] * 3
    app._fetch_historical_data.clear()
    with mock.patch.object(app, "generate_historical_data", fetch), \
            mock.patch.object(app, "_symbols_from_key", lambda k: ["A"]):
        assert app._load_historical_data(datetime(2026, 1, 1), "k") == []
        assert len(app._load_historical_data(datetime(2026, 1, 1), "k")) == 3
    app._fetch_historical_data.clear()


def test_reordered_list_is_another_universe():
    assert app._custom_list_digest(["A", "B"]) != app._custom_list_digest(["B", "A"])


def test_foreign_books_say_the_capital_is_not_converted():
    assert app._quote_currency_notice({"universe": "US Indexes"})
    assert app._quote_currency_notice({"universe": "Custom List", "custom_market": "Global"})
    assert app._quote_currency_notice({"universe": "Custom List", "custom_market": "India"}) is None
    assert app._quote_currency_notice({"universe": "ETF Index"}) is None


# ── broker ───────────────────────────────────────────────────────────────────
def order(symbol, quantity):
    return {"instrument": {"tradingsymbol": symbol}, "params": {"quantity": quantity}}


def test_broker_sync_names_what_it_did_not_write():
    held = {"A": 10, "B": 5, "C": 0}
    out, updated, skipped = _sync_broker_json([order("A", 1), order("Z", 7), order("C", 3), order("Y", 0)], held)
    assert (updated, skipped) == (1, 1) and out[0]["params"]["quantity"] == 10
    assert _sync_gaps([out], held) == (["C", "Z"], ["B"])
    with pytest.raises(ValueError):
        _sync_broker_json({"orders": []}, held)


def test_ex_ante_volatility_uses_the_panel_calendar():
    px = panel()
    week = book(px, "EQUAL").attrs["nco_port_vol_ann"]
    px.index = pd.date_range("2024-01-01", periods=len(px))
    assert book(px, "EQUAL").attrs["nco_port_vol_ann"] == pytest.approx(week * np.sqrt(365 / 252))


def test_a_sell_order_is_left_alone_and_a_repeated_buy_is_named():
    sell = {"instrument": {"tradingsymbol": "A"}, "params": {"quantity": 3, "transactionType": "SELL"}}
    out, updated, _ = _sync_broker_json([order("A", 1), sell, order("B", 1), order("B", 1)], {"A": 10, "B": 5})
    assert updated == 3 and out[1]["params"]["quantity"] == 3
    assert _sync_gaps([[sell]], {"A": 10}) == (["A"], ["A"])
    assert _sync_repeats([out[:3], out[3:]], {"A": 10, "B": 5}) == {"B": 2}


# ── v14.5: capture, the first and the last day, long books ───────────────────
@pytest.mark.parametrize("k", [0.0, 0.5, 1.0, 2.0])
def test_capture_is_the_books_share_of_the_benchmarks_moves(k):
    b = pd.Series(np.random.default_rng(1).normal(0, .01, 300), pd.bdate_range("2024-01-01", periods=300))
    m = A.compute_metrics(k * b, b)
    assert m["up_capture"] == pytest.approx(100 * k, abs=1.5) and m["down_capture"] == pytest.approx(100 * k, abs=1.5)
    rising = A.compute_metrics(b.abs(), b.abs())
    assert rising["up_capture"] == pytest.approx(100) and np.isnan(rising["down_capture"])


def feed(monkeypatch, closes, now):
    """yfinance answering with ``closes`` (a frame by ticker), read at the UTC time ``now``."""
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz) if tz else now.replace(tzinfo=None)

    def download(tickers, start=None, end=None, **_):
        names = [tickers] if isinstance(tickers, str) else list(tickers)
        px = closes[names].loc[start:pd.Timestamp(end) - pd.Timedelta(days=1)]
        return pd.concat({"Close": px, "Open": px}, axis=1)
    monkeypatch.setattr(backdata, "datetime", Clock)
    monkeypatch.setattr(A, "today_ist", lambda: (now + timedelta(hours=5, minutes=30)).date())
    monkeypatch.setattr(A.yf, "download", download)


def test_performance_starts_at_the_purchase_close_and_ends_at_the_last_finished_one(monkeypatch):
    days = pd.bdate_range("2026-06-01", "2026-06-12")
    closes = pd.DataFrame({"^NSEI": 100.0 + np.arange(10), "X.NS": 50.0 + np.arange(10)}, index=days)
    held = pd.DataFrame({"symbol": ["X"], "units": [2.0]})

    def value(anchor):
        return A.build_return_series(held, 30, "^NSEI", "N", anchor_date=anchor)[0]
    feed(monkeypatch, closes, datetime(2026, 6, 12, 10, 15, tzinfo=timezone.utc))       # 15:45 IST: not closed
    v = value(datetime(2026, 6, 7))                                                     # a Sunday
    assert (v.index[0], v.index[-1]) == (pd.Timestamp("2026-06-05"), pd.Timestamp("2026-06-11"))
    feed(monkeypatch, closes, datetime(2026, 6, 12, 10, 45, tzinfo=timezone.utc))
    assert value(datetime(2026, 6, 8)).index[[0, -1]].tolist() == [pd.Timestamp("2026-06-08"), days[-1]]


def test_a_us_bar_still_forming_after_midnight_in_india_is_left_out(monkeypatch):
    days = pd.bdate_range("2026-06-01", "2026-06-11")
    closes = pd.DataFrame({"^GSPC": 100.0 + np.arange(9), "X": 50.0 + np.arange(9)}, index=days)
    held = pd.DataFrame({"symbol": ["X"], "units": [2.0]})
    feed(monkeypatch, closes, datetime(2026, 6, 11, 19, 0, tzinfo=timezone.utc))        # 00:30 IST on the 12th
    v = A.build_return_series(held, 30, "^GSPC", "S", anchor_date=datetime(2026, 6, 2))[0]
    assert v.index[-1] == pd.Timestamp("2026-06-10")


def test_risk_dispersion_counts_a_hedge():
    r = np.random.default_rng(4).normal(0, .01, (300, 4))
    r[:, 3] = -0.6 * r[:, :3].mean(axis=1) + r[:, 3] * 0.1
    px = pd.DataFrame(100 * np.exp(r.cumsum(axis=0)), pd.bdate_range("2024-01-01", periods=300), list("ABCD"))
    b = book(px, "EQUAL", n=4)
    assert (b["risk_contribution"] < 0).any()
    assert b.attrs["nco_rc_dispersion"] == pytest.approx(
        b["risk_contribution"].std(ddof=0) / b["risk_contribution"].mean())


def test_a_long_books_risk_charts_use_the_whole_books_equal_share():
    df = pd.DataFrame({"symbol": [f"S{i:02d}" for i in range(60)], "weightage_pct": 100 / 60, "volatility": .2,
                       "risk_contribution": [2 / 60] * 20 + [.5 / 60] * 40, "corr_to_book": .5, "cluster": 1})
    fig = charts.create_risk_contribution_chart(df)
    assert fig.layout.shapes[0].y0 == pytest.approx(100 / 60) and len(fig.data[0].x) == charts.CHART_ROWS
    assert list(fig.data[1].marker.color).count(charts.COLORS["rose"]) == 20


def test_the_panel_says_which_day_its_prices_are_from(monkeypatch):
    days = pd.bdate_range("2025-06-02", "2026-06-12")
    walk = 100 * np.exp(np.random.default_rng(2).normal(0, .01, (len(days), 3)).cumsum(axis=0))
    closes = pd.DataFrame(walk, index=days, columns=["A.NS", "B.NS", "C.NS"])

    def download(tickers, start=None, end=None, **_):
        px = closes.loc[start:]
        return pd.concat({"Close": px, "Open": px, "High": px * 1.01, "Low": px * .99, "Volume": px * 0 + 1e5}, axis=1)
    monkeypatch.setattr(backdata.yf, "download", download)
    for minute, want in ((15, "2026-06-11"), (45, "2026-06-12")):
        now = datetime(2026, 6, 12, 10, minute, tzinfo=timezone.utc)
        feed(monkeypatch, closes, now)
        monkeypatch.setattr(backdata.yf, "download", download)
        snaps = backdata.generate_historical_data(list(closes), datetime(2025, 6, 2), datetime(2026, 6, 12))
        assert snaps[-1][0] == days[-1] and str(snaps[-1][1].attrs["priced_on"]) == want


def test_a_bar_dated_tomorrow_is_still_forming():
    late = datetime(2026, 12, 1, 23, 30, tzinfo=timezone.utc)                   # 05:00 IST on the 2nd
    assert backdata.still_forming("GC=F", "2026-12-02", late)
    assert not backdata.still_forming("GC=F", "2026-12-01", late)


@pytest.mark.parametrize("odd", ["x", None, {}, {"instrument": "A", "params": {"quantity": 1}},
                                 {"instrument": {"tradingsymbol": "A"}, "params": [1]},
                                 {"instrument": {"tradingsymbol": ["A"]}, "params": {"quantity": 1}}])
def test_an_odd_entry_does_not_cost_the_rest_of_the_basket(odd):
    out, updated, _ = _sync_broker_json([odd, order("A", 1)], {"A": 10})
    assert updated == 1 and out[0] == odd and out[1]["params"]["quantity"] == 10
    assert _sync_gaps([out], {"A": 10}) == ([], []) and _sync_repeats([out], {"A": 10}) == {}

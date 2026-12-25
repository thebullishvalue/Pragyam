"""Regression tests for the defects found by the v13.4 audit. Offline: python -m pytest tests"""
import sys
from datetime import datetime
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import analytics as A                                                    # noqa: E402
import app                                                               # noqa: E402
import nco                                                               # noqa: E402
import regime as R                                                       # noqa: E402
import universe as U                                                     # noqa: E402
from ui.tabs.tab_broker import _sync_broker_json, _sync_gaps             # noqa: E402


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
        assert app._load_historical_data(datetime(2026, 1, 1), 100, "k") == []
        assert len(app._load_historical_data(datetime(2026, 1, 1), 100, "k")) == 3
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

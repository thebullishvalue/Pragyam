"""The research basket builder: whole units, limits kept, the condition really there on the basket's own candles."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "research"))
import basket_builder as BB  # noqa: E402
import pullback_basket as PB  # noqa: E402
import tape_solver as TS  # noqa: E402


@pytest.fixture(scope="module")
def data():
    rng, ix = np.random.default_rng(3), pd.bdate_range("2024-01-01", periods=420)
    out = {}
    for i in range(14):
        c = 100 * np.exp(np.cumsum(rng.normal(0.0012 * (i % 4), 0.01, len(ix))))
        o = np.r_[c[0], c[:-1]] * np.exp(rng.normal(0, 0.002, len(ix)))
        out[f"F{i}.NS"] = pd.DataFrame(dict(open=o, high=np.maximum(o, c) * 1.003, low=np.minimum(o, c) * 0.997,
                                            close=c), index=ix)
    return out


def test_goals_hold_on_the_baskets_own_candles(data):
    found = 0
    for goal in BB.GOALS:
        for day in list(data["F0.NS"].index[-24::4][: 2 if goal == "six" else 6]):
            r = BB.build(data, goal, day)
            if not r["units"]:
                assert r["why"]
                continue
            found += 1
            _, _, bars = TS.panel(data, day, list(r["units"]))
            u = np.array([list(r["units"].values())], dtype=float)
            value = u[0] * bars[3][-1]
            assert (u % 1 == 0).all() and value.sum() <= 2.5e6
            assert (value <= 0.10 * 2.5e6 + bars[3][-1] + 1e-6).all()
            k = TS.candles(bars, u)
            if goal == "six":
                assert (TS.margins(TS.read(k)) > 0).sum() == r["met"] >= 5
            elif goal != "trend":
                assert PB.fires(PB.read(k), PB.GREEN if goal == "dip" else PB.STRONG)[0]
    assert found >= 8


def test_limit_is_restored_and_inputs_are_checked(data):
    BB.build(data, "trend", data["F0.NS"].index[-1], limit=100)
    assert TS.CAP == 0.10
    with pytest.raises(ValueError):
        BB.build(data, "trend", data["F0.NS"].index[-1], limit=0)
    assert "sessions" in BB.build(data, "p", data["F0.NS"].index[100])["why"]


def test_missing_sessions_come_from_the_hourly_bars():
    day = pd.DataFrame(dict(open=[1.0], high=[2.0], low=[1.0], close=[2.0]), index=[pd.Timestamp("2026-12-17")])
    hours = pd.DatetimeIndex(["2026-12-17 09:15", "2026-12-18 09:15", "2026-12-18 10:15"], tz="Asia/Kolkata")
    h = pd.DataFrame(dict(open=[9.0, 3.0, 4.0], high=[9.0, 5.0, 6.0], low=[9.0, 2.0, 3.0], close=[9.0, 4.0, 5.0]),
                     index=hours)
    got = BB.with_missing(day, h)
    assert got.loc["2026-12-17"].tolist() == [1, 2, 1, 2] and got.loc["2026-12-18"].tolist() == [3, 6, 2, 5]


def test_chart_line():
    assert BB.chart({"AUTOIETF.NS": 3, "AAPL": 2}) == "3*NSE:AUTOIETF + 2*AAPL"

"""
research/basket_builder.py — quantities for a basket that, charted as ONE instrument, has the tape condition you name.

    python research/basket_builder.py six                         all six of the owner's tape states, else five
    python research/basket_builder.py p                           Sanket's P: trend tape 1 or more, histogram crossing
                                                                  below zero that day
    python research/basket_builder.py dip                         the same crossing with a green trend tape (above 0.5)
    python research/basket_builder.py trend                       the highest trend tape of any basket
    python research/basket_builder.py trend-p                     the highest trend tape among baskets firing P

    --date 2026-12-08    analysis date (default: the last closed session)
    --amount 2500000     rupees to place          --positions 30   the most holdings
    --limit 10           the most in one holding, percent (100: no limit)
    --symbols A.NS B.NS  instead of the app's ETF list

It prints the "3605*NSE:AUTOIETF + ..." line for the chart, with what each tape reads there. The candles of the sum are
worked out as the Anumaan terminal does (tape_solver.py). Prices are Yahoo's, at every run; sessions its daily series
misses are filled from its hourly bars, which reach back about two years. A fund without 293 sessions is left out.

THIS BUILDS A CHART CONDITION, NOT A BETTER RETURN. Measured on four universes, with a 10 % limit, 25 % and none, no
basket built this way beat the best live style across them: tape_solver_test.py, pullback_basket.py,
strongest_basket.py, open_basket.py. Not imported by the app.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import pullback_basket as PB                # noqa: E402
import strongest_basket as SB               # noqa: E402
import tape_solver as TS                    # noqa: E402

COLS = ["open", "high", "low", "close"]
GOALS = ("six", "p", "dip", "trend", "trend-p")


def with_missing(daily: pd.DataFrame, hourly: pd.DataFrame) -> pd.DataFrame:
    """The daily bars, plus the sessions only the hourly series has."""
    hourly = hourly.dropna()
    if hourly.empty:
        return daily.dropna()
    g = hourly.groupby(hourly.index.tz_localize(None).normalize())
    made = pd.DataFrame(dict(open=g["open"].first(), high=g["high"].max(), low=g["low"].min(), close=g["close"].last()))
    daily = daily.dropna()
    return pd.concat([daily, made[~made.index.isin(daily.index)]]).sort_index()


def prices(symbols: list) -> dict:
    """Each symbol's own candles up to the last closed session."""
    import yfinance as yf

    from backdata import still_forming
    ask = dict(tickers=symbols, auto_adjust=False, progress=False, group_by="ticker", threads=4)
    day, hour = yf.download(period="5y", interval="1d", **ask), yf.download(
        start=(pd.Timestamp.now() - pd.Timedelta(days=725)).strftime("%Y-%m-%d"), interval="60m", **ask)

    def of(frame, s):
        if s not in frame.columns.get_level_values(0):
            return pd.DataFrame(columns=COLS)
        return frame[s].rename(columns=str.lower)[COLS]
    out = {}
    for s in symbols:
        d, h = of(day, s), of(hour, s)
        if len(h):
            h = h.set_axis(h.index.tz_convert("Asia/Kolkata" if s.endswith((".NS", ".BO")) else "America/New_York"))
        d.index = pd.DatetimeIndex(d.index).tz_localize(None)
        d = with_missing(d, h)
        if len(d) and still_forming(s, d.index[-1]):
            d = d.iloc[:-1]
        if len(d):
            out[s] = d.astype(float)
    return out


def build(data: dict, goal: str, day, amount: float = 2.5e6, n: int = 30, limit: float = 10.0) -> dict:
    """units and reading, or units empty and `why`. The solvers' own rules and checks, on whole units."""
    if goal not in GOALS:
        raise ValueError(f"goal must be one of {', '.join(GOALS)}")
    if not 0 < limit <= 100 or n < 1 or amount <= 0:
        raise ValueError("the limit is 1 to 100 percent; positions and amount are above zero")
    data = {t: d for t, d in data.items() if (d.index <= pd.Timestamp(day)).sum() >= TS.NEED}
    if len(data) < 2:
        return dict(units={}, why=f"fewer than two symbols have the {TS.NEED} sessions the tapes need")
    kept, TS.CAP = TS.CAP, limit / 100
    try:
        if goal == "six":
            r = TS.solve(data, day, amount, n)
            r["note"] = f"{r['met']} of 6 met" + (f", missing {', '.join(r['misses'])}" if r.get("misses") else "")
        elif goal in ("p", "dip"):
            r = PB.solve(data, day, amount, n, PB.STRONG if goal == "p" else PB.GREEN)
            r["note"] = "fires"
            if not r["fires"]:
                r = dict(r, units={}, why=r.get("why", "the basket found is lost on rounding to whole units"))
        else:
            r = SB.solve(data, day, amount, n).get("TOP" if goal == "trend" else "TOP P")
            r = dict(r, note="the highest trend") if r else dict(units={}, why="no basket fires P on this date")
            if goal == "trend-p" and r["units"] and not r["fires"]:
                r = dict(r, units={}, why="the basket found is lost on rounding to whole units")
    finally:
        TS.CAP = kept
    return dict(r, units=r.get("units", {}))


def chart(units: dict) -> str:
    return " + ".join(f"{q}*NSE:{t[:-3]}" if t.endswith(".NS") else f"{q}*{t}" for t, q in units.items())


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Quantities for a basket with a chosen tape condition.")
    p.add_argument("goal", choices=GOALS)
    p.add_argument("--date", type=pd.Timestamp)
    p.add_argument("--amount", type=float, default=2.5e6)
    p.add_argument("--positions", type=int, default=30)
    p.add_argument("--limit", type=float, default=10.0)
    p.add_argument("--symbols", nargs="+")
    a = p.parse_args(argv)
    if not 0 < a.limit <= 100 or a.positions < 1 or a.amount <= 0:
        p.error("the limit is 1 to 100 percent; positions and amount are above zero")
    logging.disable(logging.WARNING)
    from universe import ETF_UNIVERSE
    data = prices(a.symbols or list(ETF_UNIVERSE))
    if not data:
        print("No prices came back.")
        return 1
    day = a.date if a.date is not None else max(d.index[-1] for d in data.values())
    out = [t for t, d in data.items() if (d.index <= day).sum() < TS.NEED]
    if out:
        print("Too new for the tapes, left out:", ", ".join(out))
    r = build(data, a.goal, day, a.amount, a.positions, a.limit)
    if not r["units"]:
        print(f"{day.date()}: no basket. {r['why'][0].upper() + r['why'][1:]}.")
        return 1
    x = r["reading"]
    if r["day"] != day.normalize():
        print(f"{day.date()} has no candle for every fund; read on the session before it.")
    print(f"{r['day'].date()} · {r['note']} · {len(r['units'])} holdings · {r['value']:,.0f} placed")
    print(" · ".join([f"trend {x['T']:+.2f}", f"histogram {x['hist' if 'hist' in x else 'u']:+.2f}"]
                     + ([f"yesterday {x['was']:+.2f}"] if "was" in x else
                        [f"over its 50-day average {x['ma50']:+.1%}", f"risk momentum {x['rmom']:+.2f}",
                         f"risk percentile {x['prk']:.0f} over {r['readings']} readings"])))
    print(chart(r["units"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())

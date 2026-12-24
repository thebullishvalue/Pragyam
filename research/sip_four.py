"""
research/sip_four.py — the four live styles (Equal Weight, ERC, HRP, Trend Reversal) as a monthly SIP on the ETF book
through its indices, as research/sip_test.py did for Anumaan Tree on 2026-12-06.

THE QUESTION (owner, 2026-12-24): "what's the results of SIP using all 4 current live styles as we did earlier few days
back, do it with etf index book".

THE SET-UP (a measurement of the four shipped styles; nothing is chosen, so nothing is pre-registered)
    · BOOK — etf_breadth_deploy's 21 sleeves (the indices the app's ETFs track: Nifty 50 / 500, Midcap 50, ten Indian
      sectors and themes, gold, silver, Nasdaq 100 and S&P 500 in rupees), 2007-09 → 2026-12-17. Price indices: no
      dividends.
    · STYLES — the app's own nco.compute_nco_portfolio on the last 400 sessions (style_blends.raw), every sleeve the
      style holds, the 10 % cap (style_blends.cut, size "all"). Trend Reversal holds only the sleeves trending below
      the average, so it holds fewer.
    · REBALANCE — the first trading day of each month, from the first with ten sleeves priced; 10 bp on turnover.
    · SIP — one unit at each rebalance close, the book carried at its net monthly return: V ← (V + 1)(1 + r)
      (sip_test.sip). Benchmark: the Nifty 50 price index (^NSEI, the NIFTY50 sleeve) on the same dates.
    · MEASURES — full-span SIP XIRR; every 60- and 120-month SIP window: median XIRR over the benchmark, share of
      windows won against it and against Equal Weight; lump-sum CAGR, volatility, Sharpe (no risk-free) and maximum
      drawdown on the monthly series, by era (to 2013, 2014-19, 2020-26) and in full.

RESULT (run 2026-12-24) — 196 monthly rebalances, 2010-08 → 2026-12-01; Trend Reversal holds 3-15 sleeves (median 10)
    SIP XIRR, full span:   EW 14.14 · ERC 14.90 · HRP 14.25 · REVERSAL 13.70 · Nifty 50 11.01
    5-year SIPs (137):     median EW 13.92 · ERC 14.46 · HRP 13.84 · REVERSAL 12.61 · Nifty 11.89; beat the Nifty
                           72 / 85 / 79 / 61 %; worst window −5.56 / −2.33 / −2.35 / −6.57 (Nifty −5.80)
    10-year SIPs (77):     median EW 14.38 · ERC 15.04 · HRP 14.95 · REVERSAL 15.57 · Nifty 12.57; beat the Nifty
                           90 / 100 / 100 / 86 %; REVERSAL best of four in 60 %; worst window 7.59 / 9.76 / 9.92 /
                           5.38 (Nifty 7.34)
    Lump sum, full span:   CAGR EW 12.56 · ERC 14.06 · HRP 13.68 · REVERSAL 10.98 · Nifty 10.03; Sharpe 0.86 / 1.09
                           / 1.08 / 0.68; max drawdown −28.2 / −23.5 / −22.5 / −31.7 (Nifty −32.2). REVERSAL lost
                           0.37 %/yr to 2013 (drawdown −31.7) and matched the others from 2014.
READING. As a monthly-rebalanced SIP on the ETF book, ERC is the best of the four: highest full-span XIRR, most
5-year windows won, the shallowest bad windows, the best Sharpe. Trend Reversal is the most variable — the best
10-year median and the best of four in 60 % of 10-year windows, but the lowest full-span XIRR, the worst windows and
the deepest drawdown, carried down by 2010-13. This is not the use it was validated for (buying broad stock universes
on washouts and holding); on the ETF book it was not the winner there either. Every style beat the Nifty 50 price
index (which has no dividends; neither do the sleeves).

Run:   python research/sip_four.py
"""
from __future__ import annotations

import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import etf_breadth_deploy as ED                    # noqa: E402
import style_blends as sb                          # noqa: E402

STYLES = {"EW": "EQUAL", "ERC": "ERC", "HRP": "HRP", "REVERSAL": "REVERSAL"}
COST_BP, BENCH = 10.0, "NIFTY50"
HORIZONS = (60, 120)
ERAS = (("to 2013", None, "2014-01-01"), ("2014-19", "2014-01-01", "2020-01-01"), ("2020-26", "2020-01-01", None),
        ("ALL", None, None))
OUT = os.path.join(HERE, "sip_four.pkl")


def xirr(dates, flows) -> float:
    from scipy.optimize import brentq
    t = np.array([(d - dates[0]).days / 365.25 for d in dates])
    f = np.array(flows, dtype=float)
    return brentq(lambda x: float(np.sum(f / (1.0 + x) ** t)), -0.99, 10.0)


def sip(rets: pd.Series, end: pd.Timestamp) -> float:
    v = 0.0
    for r in rets.to_numpy(dtype=float):
        v = (v + 1.0) * (1.0 + r)
    return xirr(list(rets.index) + [end], [-1.0] * len(rets) + [v])


def monthly() -> dict:
    if os.path.exists(OUT):
        return pickle.load(open(OUT, "rb"))
    px = pickle.load(open(ED.DATA, "rb"))["px"].loc[:ED.END]
    cal = px.index
    cols = np.array(px.columns)
    snaps = [(t, pd.DataFrame({"symbol": cols, "price": px.loc[t].to_numpy()})) for t in cal]
    months = list(pd.Series(cal, index=cal).groupby([cal.year, cal.month]).first())
    pos = {d: i for i, d in enumerate(cal)}
    W, used = {k: {} for k in STYLES}, []
    for a in months:
        hist = snaps[max(0, pos[a] - (sb.PANEL - 1)): pos[a] + 1]
        if px.loc[a].notna().sum() < sb.MIN_NAMES:
            continue
        w = {k: sb.cut(sb.raw(hist, m), None) for k, m in STYLES.items()}
        if not used and min(len(v) for v in w.values()) < 2:
            continue
        for k in STYLES:
            W[k][a] = w[k]
        used.append(a)
    P = px.ffill(limit=5)
    rets, held = {k: {} for k in STYLES}, {k: {} for k in STYLES}
    for k in STYLES:
        drift = pd.Series(dtype=float)
        for a, b in zip(used[:-1], used[1:]):
            w = W[k][a]
            r = (P.loc[b, w.index] / P.loc[a, w.index] - 1).fillna(0.0)
            turn = float(w.sub(drift, fill_value=0.0).abs().sum())
            rets[k][a] = float((w * r).sum()) - turn * COST_BP / 1e4
            g = w * (1 + r)
            drift = g / g.sum()
            held[k][a] = len(w)
    R = pd.DataFrame(rets)
    nb = pd.Series({a: P.loc[b, BENCH] / P.loc[a, BENCH] - 1 for a, b in zip(used[:-1], used[1:])})
    out = dict(R=R, bench=nb, ends=pd.Series(used[1:], index=used[:-1]), held=pd.DataFrame(held), W=W)
    pickle.dump(out, open(OUT, "wb"))
    return out


def stats(r: pd.Series) -> dict:
    yrs = len(r) / 12
    nav = (1 + r).cumprod()
    return dict(cagr=(nav.iloc[-1] ** (1 / yrs) - 1) * 100, vol=r.std() * np.sqrt(12) * 100,
                sharpe=r.mean() / r.std() * np.sqrt(12), mdd=(nav / nav.cummax() - 1).min() * 100)


def report() -> None:
    O = monthly()
    R, nb, ends, held = O["R"], O["bench"], O["ends"], O["held"]
    end = ends.iloc[-1]
    print(f"ETF BOOK THROUGH ITS INDICES · 21 sleeves · {len(R)} monthly rebalances {R.index[0]:%Y-%m} → "
          f"{end:%Y-%m-%d} · 10 bp · holdings: " + ", ".join(f"{k} {int(held[k].min())}-{int(held[k].max())} "
                                                f"(median {int(held[k].median())})" for k in STYLES))
    print("\nSIP — one unit a month, XIRR %/yr over the full span")
    full = {k: sip(R[k], end) * 100 for k in STYLES}
    full["Nifty 50"] = sip(nb, end) * 100
    print("   " + " · ".join(f"{k} {v:.2f}" for k, v in full.items()))
    for L in HORIZONS:
        print(f"\nEVERY {L // 12}-YEAR SIP ({len(R) - L + 1} windows) — median XIRR, edge over Nifty 50, windows won")
        xs = {k: [] for k in list(STYLES) + ["bench"]}
        for s0 in range(0, len(R) - L + 1):
            sl = slice(s0, s0 + L)
            e = ends.iloc[s0 + L - 1]
            for k in STYLES:
                xs[k].append(sip(R[k].iloc[sl], e) * 100)
            xs["bench"].append(sip(nb.iloc[sl], e) * 100)
        X = pd.DataFrame(xs)
        best = X[list(STYLES)].idxmax(axis=1)
        for k in STYLES:
            print(f"   {k:8s} median {X[k].median():6.2f} · over Nifty {np.median(X[k] - X['bench']):+6.2f} · "
                  f"beats Nifty {(X[k] > X['bench']).mean():4.0%} · beats EW {(X[k] > X['EW']).mean():4.0%} · best of four "
                  f"{(best == k).mean():4.0%} · worst window {X[k].min():6.2f}")
        print(f"   Nifty 50 median {X['bench'].median():6.2f} · worst window {X['bench'].min():6.2f}")
    print("\nLUMP SUM, monthly series — CAGR · volatility · Sharpe · max drawdown")
    for era, a, b in ERAS:
        x = R.loc[(R.index >= pd.Timestamp(a)) if a else slice(None)]
        x = x.loc[(x.index < pd.Timestamp(b)) if b else slice(None)]
        n = nb.reindex(x.index)
        cells = []
        for k in STYLES:
            s = stats(x[k])
            cells.append(f"{k} {s['cagr']:5.2f} {s['vol']:5.1f} {s['sharpe']:4.2f} {s['mdd']:6.1f}")
        s = stats(n)
        cells.append(f"Nifty {s['cagr']:5.2f} {s['vol']:5.1f} {s['sharpe']:4.2f} {s['mdd']:6.1f}")
        print(f"   {era:8s} ({len(x):3d} m)  " + " │ ".join(cells))
    for k in ("ERC", "HRP", "REVERSAL"):
        d = (R[k] - R["EW"]).dropna()
        print(f"   {k} − EW: {1200 * d.mean():+.2f}%/yr (monthly mean ×12) · t {d.mean() / d.std() * np.sqrt(len(d)):.2f}")


if __name__ == "__main__":
    report()

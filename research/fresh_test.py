"""
research/fresh_test.py — "Anumaan Tree" as an independent style, tested once on two universes no study has touched.

THE QUESTION (owner, 2026-12-06)
    "Forget about this as HRP; if we were to develop an independent style out of this, because it has shown edge,
    what will it be?"

PRE-REGISTRATION (written and committed before the fresh universes were built or any number on them was run)
═════════════════════════════════════════════════════════════════════════════════════════════════════════

1 · WHAT THE STYLE IS. research/anumaan_custom_hrp.py's A0, frozen — the same code, no parameter changed. With all
    four of HRP's inputs replaced it is no longer risk parity. Measured on the data already seen (every 6th month,
    2007-26), against Equal Weight it moves 22% (Nifty 50) and 23% (Dow 30) of the book, and the move is:
        toward TREND       active weight's rank correlation with the trend tape +0.65 / +0.70
        not toward CALM    with volatility −0.04 / +0.01 — HRP's low-volatility lean is gone
        away from STRETCH  with |ladder stretch| −0.24 / −0.19
        spread by GROUP    names grouped by how their risk behaves (risk tape, risk momentum); groups whose
                           histograms move together count as less diversified
    In words: Equal Weight, tilted toward each name's risk-adjusted trend over a quarter, a half and a year,
    neutral to volatility, leaning away from names that have closed outside their cones, diversified across
    risk groups. Working name: ANUMAAN TREE.

2 · WHY A FRESH TEST. Seven studies have now read every month of 2007-26 on the Nifty 50, the Dow 30, the Dow's
    point-in-time members and the 27-ETF book. A0 is proposed because of results on that data, so no further run
    on it is evidence. On it, A0 beat the best of EW / ERC / HRP in four of six cells and on the point-in-time
    Dow, with full-span t 0.97 — the most favourable reading in this series, and not significant.

3 · THE FRESH UNIVERSES — never loaded by any research script before this one:
        NN50    the NIFTY NEXT 50's constituents today (universe.get_index_stock_list) — no name in common with
                the Nifty 50; India's costs (10 bp)
        SP60    60 names drawn uniformly at random — numpy.random.default_rng(2026).choice(sorted list, 60,
                replace=False) — from today's S&P 500 constituents less the 35 names of the Dow research
                universe (research/pragyam_panels.tickers("dow_35")); US costs (3 bp)
    Data exactly as the research panels: yfinance 2005-01-01 → 2026-10-02, research/pragyam_panels.fetch / clean
    (adjusted OHLC, corporate actions, bad prints, dead quotes, holidays); the Anumaan readings from
    research/anumaan_axes.axes_of; the harness's prices are the cleaned closes carried over gaps of ≤ 5 sessions;
    EW / ERC / HRP's weights from nco through style_blends.raw, as for every other universe; monthly from the
    first month with ten names, every name priced, 10% cap.
    SURVIVORSHIP. Both are today's constituents — names that rose into these indices. That flatters a trend tilt
    more than Equal Weight; there is no point-in-time list for either. A pass here would still need one; a fail
    is decisive.

4 · THE BAR — one configuration, run once:
        1. net CAGR above the best of EW / ERC / HRP in every era cell (E1 < 2014, E2 2014-19, E3 ≥ 2020) of both
           universes that holds 36 months or more;
        2. the full-span monthly excess over each universe's full-span best existing style, averaged across the
           two, t ≥ 1.645 (one-sided 5%; one configuration, no correction).
    Reported beside it: the margin over Equal Weight and over HRP per cell, the active share, the names held.

PRE-STATED EXPECTATION. The trend tape carried no cross-sectional return on the seen data (rank IC −0.03 to +0.03,
research/count_pulse.py and daily_count.py), and A0's gain over Equal Weight was not significant. Expected: near
Equal Weight, with survivorship lending the trend tilt some help. A clear pass is not expected.

RESULT — recorded below after the run, never before.

RESULT (run once, 2026-12-06) — FAIL
    Built: Nifty Next 50, 47 of 50 names (three listed too recently for a year of bars); S&P 60, all 60. Both
    harnesses start 2005-04 (ten names priced); A0's Anumaan inputs are still warming through 2005-06 and take
    their neutral values there.
                          E1 < 2014        E2 2014-19       E3 ≥ 2020        full span    vol ÷ EW
      Nifty Next 50       24.85 vs 26.80   26.87 vs 23.31   39.17 vs 33.47   29.76 vs 27.80   0.94
        margin            −1.95 (HRP)      +3.57 (HRP)      +5.70 (EW)       +1.96 (HRP)
      S&P 60              15.66 vs 16.63   15.62 vs 16.23   27.56 vs 22.61   19.26 vs 18.36   0.96
        margin            −0.97 (EW)       −0.60 (EW)       +4.95 (EW)       +0.90 (EW)
    Condition 1 fails: three ruled cells trail (−1.95, −0.97, −0.60); from 2007-02, where the seen universes
    started, E1 still trails (−1.74, −0.91).
    Condition 2 fails. As first run the script printed t 2.01 over "308 months": it averaged the two universes'
    excess by date, and India and the US begin months on different days, so most months held one universe only.
    Aligned by calendar month (258 months with both, as the code now does): +1.37%/yr, t 1.60 < 1.645. Alone:
    Nifty Next 50 +2.12%/yr (t 1.53), S&P 60 +0.62%/yr (t 0.60).

    WHERE THE GAIN CAME FROM. From 2020 a handful of names made all of it. Summed monthly active contribution:
    Nifty Next 50 +36.7 points, of which Adani Green +20.9 and five names 98%; S&P 60 +26.9, of which Tesla,
    Super Micro, Bloom Energy, Dell and Marathon Petroleum 114%.
    SURVIVORSHIP, MEASURED on the S&P 60 with each name's date of entry to the S&P 500 (Wikipedia's list):
    across 2005-26 the style's active contribution was +13.7 points from names NOT YET in the index and −4.7 from
    names that were (2020+: +29.8 against −2.9). Tesla +11.6 before its entry on 2020-12-21, −2.9 after; Super
    Micro +8.0 before 2024-03-18, −1.7 after; Bloom Energy's +4.7 all before 2026-09-21. A trend tilt rides the
    runs that carry names into an index, which no investor in that index could hold. On members, it lost.
    No entry dates exist for the Nifty Next 50; Adani Green, IRFC (listed 2021) and CG Power suggest the same.

VERDICT. Anumaan Tree — Equal Weight tilted to the trend tape, volatility-neutral, away from stretch, by risk
group — fails its one fresh test, and where it gained, the gain was survivorship. Its in-sample result on the
Dow's actual members (+0.31%/yr over Equal Weight since 2020, research/anumaan_custom_hrp.py) was the honest
reading: no edge worth a style. Nothing ships.

Run:   python research/fresh_test.py build | run
"""
from __future__ import annotations

import os
import pickle
import sys
import time
import warnings
from datetime import datetime

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "candidates"))
sys.path.insert(0, os.path.dirname(HERE))

import style_blends as sb                         # noqa: E402
import style_search as ss                         # noqa: E402
import style_search_v14 as V                      # noqa: E402
import f_pragyam as F                             # noqa: E402
import pragyam_panels as pp                       # noqa: E402
import anumaan_axes as A                          # noqa: E402
import anumaan_custom_hrp as H                    # noqa: E402

FRESH = {"nn50": ("Nifty Next 50 (today)", 10.0), "sp60": ("S&P 500 random 60 ex-Dow (today)", 3.0)}
SEED, N_SP = 2026, 60
T_BAR = 1.645
MIN_MONTHS = 36


def tickers(u: str) -> list:
    import universe as U
    if u == "nn50":
        return list(U.get_index_stock_list("NIFTY NEXT 50")[0])
    sp = sorted(set(U.get_index_stock_list("S&P 500")[0]) - set(pp.tickers("dow_35")))
    return sorted(np.random.default_rng(SEED).choice(sp, N_SP, replace=False).tolist())


def build(u: str) -> None:
    t0 = time.time()
    tk = tickers(u)
    frames = pp.fetch(tk)
    hol = pp.holiday_dates(frames)
    axes = {k: {} for k in A.KEEP}
    closes = {}
    for t, d in frames.items():
        d = pp.clean(t, d, hol)
        if len(d) < 252 + 20:
            continue
        name = t.replace(".NS", "")
        a = A.axes_of(d)
        for k in A.KEEP:
            axes[k][name] = a[k]
        closes[name] = d["close"]
    panels = {k: pd.DataFrame(v).sort_index() for k, v in axes.items()}
    pickle.dump({"panels": panels, "meta": dict(universe=u, requested=len(tk), built=len(closes),
                                                 missing=sorted(set(tk) - set(frames)), seed=SEED,
                                                 at=datetime.now().isoformat(timespec="seconds"))},
                open(os.path.join(HERE, f"anumaan_{u}.pkl"), "wb"))
    px = pd.DataFrame(closes).sort_index().ffill(limit=5)
    cols = np.array(px.columns)
    snaps = [(t, pd.DataFrame({"symbol": cols, "price": px.loc[t].to_numpy()})) for t in px.index]
    cal = px.index
    months = list(pd.Series(cal, index=cal).groupby([cal.year, cal.month]).first())
    pos = {d: i for i, d in enumerate(cal)}
    raw, snap, used, started = {k: {} for k in V.EXISTING}, {}, [], False
    for a in months:
        hist = snaps[max(0, pos[a] - (sb.PANEL - 1)): pos[a] + 1]
        w = {k: sb.raw(hist, sb.METHOD[k]) for k in V.EXISTING}
        if not started:
            if min(len(v) for v in w.values()) < sb.MIN_NAMES:
                continue
            started = True
        for k in w:
            raw[k][a] = w[k]
        snap[a] = snaps[pos[a]][1].set_index("symbol")
        used.append(a)
    full = dict(u=u, name=FRESH[u][0], cost=FRESH[u][1], px=px, panels={}, months=used, raw=raw, snap=snap)
    pickle.dump(full, open(os.path.join(HERE, f"search_{u}_full.pkl"), "wb"))
    print(f"built {u}: {len(closes)} of {len(tk)} names · {len(used)} rebalances {used[0]:%Y-%m-%d} → {used[-1]:%Y-%m-%d}"
          f" · missing {sorted(set(tk) - set(frames))} · {time.time() - t0:.0f}s", flush=True)


def run() -> None:
    out_pkl = os.path.join(HERE, "fresh_test.pkl")
    if os.path.exists(out_pkl):
        raise SystemExit("the fresh test has been run once already — see " + out_pkl)
    runs, base, info = {}, {}, {}
    for u in FRESH:
        F.ENGINE_KEY[u] = u
        d = ss.load(u, holdout=True)
        t0 = time.time()
        runs[u] = ss.run(lambda c: H.style(c, "A0"), d)
        base[u] = V._existing(d)
        act = []
        for a in d["months"][::6]:
            w = H.style(ss.Ctx(d, a), "A0")
            act.append(0.5 * (w - 1.0 / len(w)).abs().sum())
        info[u] = dict(active=float(np.mean(act)), names=runs[u]["names"].describe()[["min", "50%", "max"]].to_dict(),
                       secs=time.time() - t0)
    pickle.dump(dict(runs=runs, base=base, info=info, at=datetime.now().isoformat(timespec="seconds")), open(out_pkl, "wb"))
    report()


def report() -> None:
    R = pickle.load(open(os.path.join(HERE, "fresh_test.pkl"), "rb"))
    runs, base = R["runs"], R["base"]
    ok, ex = True, []
    print(f"══ ANUMAAN TREE on fresh universes (run {R['at']}) · net CAGR, %/yr")
    for u in FRESH:
        print(f"\n── {FRESH[u][0]} · names held {R['info'][u]['names']} · active share vs EW {R['info'][u]['active']:.0%}")
        for era, a, b in V.ALL_ERAS:
            r = ss._era(runs[u], a, b)
            if len(r) == 0:
                continue
            bs = {k: V.cagr(ss._era(v, a, b)) for k, v in base[u].items()}
            best = max(bs, key=bs.get)
            m = V.cagr(r) - bs[best]
            ruled = len(r) >= MIN_MONTHS
            ok &= (m > 0) or not ruled
            print(f"  {era} ({len(r)} months{'' if ruled else ', not ruled'}): Anumaan Tree {V.cagr(r):6.2f} · EW {bs['EW']:6.2f} "
                  f"ERC {bs['ERC']:6.2f} HRP {bs['HRP']:6.2f} · margin over best ({best}) {m:+.2f} · over EW "
                  f"{V.cagr(r) - bs['EW']:+.2f} · over HRP {V.cagr(r) - bs['HRP']:+.2f}")
        full = {k: V.cagr(v) for k, v in base[u].items()}
        best = max(full, key=full.get)
        print(f"  full span: Anumaan Tree {V.cagr(runs[u]):.2f} · EW {full['EW']:.2f} ERC {full['ERC']:.2f} HRP {full['HRP']:.2f}"
              f" · vol ÷ EW {runs[u]['ret'].std() / base[u]['EW']['ret'].std():.2f}")
        e = runs[u]["ret"] - base[u][best]["ret"]
        e.index = pd.PeriodIndex(e.index, freq="M")         # India and the US start months on different days
        ex.append(e.rename(u))
    X = pd.concat(ex, axis=1).dropna().mean(axis=1)
    t = float(X.mean() / (X.std(ddof=1) / np.sqrt(len(X))))
    print(f"\nfull-span excess over each universe's best, averaged by calendar month: {X.mean() * 1200:+.2f} %/yr "
          f"(t {t:+.2f}, {len(X)} months)")
    print("VERDICT:", "PASS" if ok and t >= T_BAR else "FAIL", f"(every ruled cell above the best: {ok}; t ≥ {T_BAR}: {t >= T_BAR})")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    if cmd == "build":
        for u in FRESH:
            build(u)
    else:
        {"run": run, "report": report}[cmd]()

"""
research/pullback_basket.py — quantities that make a basket, charted as ONE instrument, fire Sanket's P.

    python research/pullback_basket.py solve <bars.pkl> <YYYY-MM-DD> [amount] [positions] [trend: 1 or 0.5]

THE CONDITION (owner, 2026-12-30: "same styling but when the basket has a condition similar to p from sanket system").
Sanket's ledger.py, P · PULL-BACK, both on one closed bar: the trend tape T is 1 or more, and the surprise column (the
10-bar move over the risk forecast made 10 bars ago) crosses below zero: at or above it on the bar before, below it on
this one. A strong uptrend on a short dip.

THE SOLVER is tape_solver.py's: the terminal's candles for the sum, the same starting books, the same moving of money
between pairs, whole units, 10 % cap, no random draws. The crossing is linear in the quantities (value now below the
value 10 sessions ago, value yesterday at or above the value 10 sessions before that), so a linear program first says
whether any book can cross today at all. Margins: T half a unit above 1 and the column 0.1 on either side of zero count
as comfortable; the search climbs on the smallest.
    GREEN DIP is the same crossing with T above 0.5, the level at which the trend tape turns green: "similar to P" for
    dates when no book has a trend of 1. On the live ETFs, October to December 2026, the solver found a P basket on none
    of 60 sessions; on 30 of them a separate optimiser (SLSQP on the real reading) put the highest T of any book at
    0.86.

PRE-REGISTRATION (committed before any solved basket is set against a return)
══════════════════════════════════════════════════════════════════════════════════
WHAT IS KNOWN. On single NSE stocks P led the market by +0.77 % (2007-16) and +0.40 % (2017-26) over 10 sessions,
+1.49 % and +0.88 % over 21 (Sanket studies v20, v23, v27): real, but the 10-session edge is below Sanket's 0.80 %
round trip. A basket is another matter: P on a sum of holdings has not been measured, and green_books/green_frontier
found a basket's own trend tape adds little to the live styles.
1 · BASKETS. First session of each month, N = 30, 10 % cap, 760 sessions, green_books.py's four universes, months, live
    books and costs; NSE is the 60 most traded of the date's 200, as in tape_solver_test.py. Closes only, weights for
    units.
2 · SIGNAL. P baskets minus the equally weighted universe over the next 10, 21 and 63 sessions, before costs, t over
    universe-quarters ≥ 2.39 (one-sided 5 %, Bonferroni over 6: P and GREEN DIP, three horizons).
3 · TWO STYLES. P where the month has one, else Equal Weight; GREEN DIP the same. PASS = CAGR above the best live style
    on all four universes and t of the average monthly excess ≥ 1.96 (Bonferroni over 2).
4 · CONTROL, described: READY, the same solver with T ≥ 1 and the column at or above zero yesterday AND today: the same
    strong trend without the dip. P minus READY on dates with both says whether the crossing itself adds anything.
EXPECTATION, stated now: the signal is positive and small, from the trend; no style pass, because the book is new
nearly every month and pays for it.

CHECKS (before the run). `read` and the signal equal Sanket's own ledger.compute on every solved live basket. On 46
dates of the ETF and Dow histories the separate optimiser found a P basket on 18; the solver found 17 of them, and the
one missed has a highest T of 1.005.

RESULTS (2026-12-30, run once)
══════════════════════════════════════════════════════════════════════════════════
A P basket exists in 26 % of ETF months, 84 % NSE, 80 % Nifty, 64 % Dow. NOTHING PASSED.
SIGNAL, over the equally weighted universe before costs, 10 / 21 / 63 sessions: P −0.05 / −0.09 / −0.23 % (t −0.6,
    −0.7, −1.0); GREEN DIP −0.09 / −0.15 / −0.19 % (t −1.2, −1.3, −0.9).
STYLE, CAGR against the best live style: P: ETF −1.6, NSE −13.5, Nifty −4.4, Dow +0.8 points a year, t −1.3;
    GREEN DIP −1.5, −14.5, −5.5, +0.1, t −2.1.
CONTROL. The same strong trend without the dip (READY) was no worse at any horizon: P minus READY −0.11 / −0.02 /
    −0.31 % (t −1.4, −0.2, −1.4). The crossing adds nothing to a basket.
The expectation (small and positive) was wrong in sign. Sanket's P edge is a stock's; a solver that must place a sum of
holdings just under zero today picks weights for the arithmetic of that day, and the holdings need not be P stocks.
LIVE ETFs. Strict P on 62 of 370 sessions from July 2025, the last on 9 September 2026 and none from October; GREEN DIP
on 13 of 60 from October. All 77 baskets agree with Sanket's own ledger.

Run:   python research/pullback_basket.py scan ETF NSE NIFTY DOW · report
"""
from __future__ import annotations

import os
import pickle
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import linprog

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import green_books as GB                    # noqa: E402
import quiet_start as QS                    # noqa: E402
import tape_solver as TS                    # noqa: E402

STRONG, GREEN, PANEL, HORIZONS, N, TRIES = 1.0, 0.5, 760, (10, 21, 63), 30, 6
KINDS = ("P", "GREEN DIP", "READY")
OUT = os.path.join(HERE, "pullback_basket_{}.pkl")


def _weights(n: int, span: int) -> np.ndarray:
    """What an EMA seeded on the first of n values gives each of them."""
    a = 2 / (span + 1)
    w = a * (1 - a) ** np.arange(n - 1, -1, -1.0)
    w[0] = (1 - a) ** (n - 1)
    return w


def read(k: np.ndarray) -> dict:
    """T, and the column today and yesterday, of many baskets: the script's risk forecast at the three bars needed."""
    o, h, lo, c = np.log(k)
    n, H = len(c), TS.H
    r2, gap, hl, co = np.diff(c, axis=0) ** 2, o[1:] - c[:-1], (h - lo)[1:], (c - o)[1:]
    gk = gap ** 2 + 0.5 * hl ** 2 - (2 * np.log(2) - 1) * co ** 2
    v = np.where((hl > 0) & (gk > 0), gk, r2)

    def sigma(back):
        m = n - 1 - back
        e5, e22, e252 = (_weights(m, s) for s in (5, 22, 252))
        vl = e252 @ v[:m]
        return np.sqrt(np.clip(e252 @ r2[:m] / vl, 0.5, 2.0) * (0.25 * (e5 @ v[:m]) + 0.40 * (e22 @ v[:m]) + 0.35 * vl))
    s0 = sigma(0)
    return dict(T=sum((c[-1] - c[-1 - j]) / (s0 * np.sqrt(j)) for j in (63, 126, 252)) / 3,
                u=(c[-1] - c[-1 - H]) / (sigma(H) * np.sqrt(H)), was=(c[-2] - c[-2 - H]) / (sigma(H + 1) * np.sqrt(H)))


def fires(r: dict, strong: float = STRONG) -> np.ndarray:
    return (r["T"] >= strong) & (r["u"] < 0) & (r["was"] >= 0)


def merit(r: dict, dip: bool = True, strong: float = STRONG) -> np.ndarray:
    """Positive when P fires (dip) or is only ready (not dip); climbs on shortfalls, then on the smallest margin."""
    m = np.stack([(r["T"] - strong) / 0.5, (-r["u"] if dip else r["u"]) / 0.1, r["was"] / 0.1])
    short = np.minimum(m, 0).sum(0)
    return np.where(short < 0, short, np.minimum(m, 1).min(0))


def crossing(bars: np.ndarray, cap: float) -> tuple:
    """The deepest margin, in price, by which any allowed book can cross below zero today; and that book."""
    c, H = bars[3] / bars[3][-1], TS.H
    now, was, n = c[-1] - c[-1 - H], c[-2] - c[-2 - H], c.shape[1]
    r = linprog(-np.r_[np.zeros(n), 1.0], A_ub=np.array([np.r_[now, 1.0], np.r_[-was, 1.0]]), b_ub=[0, 0],
                A_eq=[np.r_[np.ones(n), 0]], b_eq=[1.0], bounds=[(0, cap)] * n + [(None, None)])
    return -r.fun, np.clip(r.x[:n], 0, cap)


def find(bars: np.ndarray, n: int, cap: float, dip: bool = True, strong: float = STRONG) -> tuple:
    """Weights whose basket fires P, and their merit; (None, best merit) when the search finds none."""
    last = bars[3][-1]
    x, lp = crossing(bars, cap)
    if dip and x <= 0:
        return None, -np.inf

    def rate(W):
        return merit(read(TS.candles(bars, np.atleast_2d(W) / last)), dip, strong)
    S = TS.starts(bars, n, cap, [lp] if dip else [])
    s0, near = rate(np.array(S)), -np.inf
    for i in np.argsort(-s0, kind="stable")[:TRIES]:
        w, s = TS.climb(bars, S[i], n, cap, stop=0.8, rate=rate)
        if s > 0:
            return w, s
        near = max(near, s)
    return None, near


def solve(data: dict, day, amount: float = 2.5e6, n: int = 30, strong: float = STRONG) -> dict:
    """The basket for a date in whole units, read on the chart its own holdings make."""
    names, ix, bars = TS.panel(data, pd.Timestamp(day))
    cap = max(TS.CAP, 1 / min(n, len(names)))
    out = dict(day=ix[-1], fires=False, can_cross=crossing(bars, cap)[0] > 0)
    w, s = find(bars, n, cap, strong=strong)
    if w is None:
        return dict(out, why="the search found none" if out["can_cross"] else "no quantities can cross zero today")
    names, ix, bars = TS.panel(data, pd.Timestamp(day), [t for t, x in zip(names, w) if x > 0])
    u = TS.units(w[w > 0], bars[3][-1], amount, cap)
    r = read(TS.candles(bars, u[None]))
    return dict(out, fires=bool(fires(r, strong)[0]), units={t: int(q) for t, q in zip(names, u) if q > 0},
                sessions=len(ix),
                value=float(u @ bars[3][-1]), reading={k: float(v[0]) for k, v in r.items()})


def _job(args):
    a, win, fwd = args
    win = QS.clean(win)
    if win.shape[1] < GB.NMIN:
        return a, None
    bars, cap, out = np.stack([win.to_numpy(dtype=float)] * 4), max(TS.CAP, 1 / min(N, win.shape[1])), {}
    out["can"] = crossing(bars, cap)[0] > 0
    for k, dip, strong in (("P", True, STRONG), ("GREEN DIP", True, GREEN), ("READY", False, STRONG)):
        w, _ = find(bars, N, cap, dip, strong)
        if w is not None:
            b = pd.Series(w, win.columns)[w > 0]
            out[k] = dict(book=b, x={h: float(b @ f.reindex(b.index).fillna(0.0)
                                              - f.reindex(win.columns).fillna(0.0).mean())
                                     for h, f in fwd.items() if f is not None})
    return a, out


def scan(u: str) -> None:
    D = pickle.load(open(os.path.join(HERE, f"regime_select2_{u}.pkl"), "rb"))
    px, member, jobs = D["px"], GB.members(u, D), []
    pos = {t: i for i, t in enumerate(px.index)}
    for a in sorted(D["books"]):
        i = pos[a]
        if i + 1 >= PANEL:
            win = px.iloc[i + 1 - PANEL: i + 1]
            win = win[[c for c in member(a) if c in win.columns][:60]]
            jobs.append((a, win, {h: px.iloc[i + h][win.columns] / px.iloc[i][win.columns] - 1 if i + h < len(px)
                                  else None for h in HORIZONS}))
    with Pool(int(os.environ.get("JOBS", 4))) as pool:
        S = {a: r for a, r in pool.imap(_job, jobs, chunksize=1) if r is not None}
    pickle.dump(S, open(OUT.format(u), "wb"))
    print(u, len(S), "months, can cross", sum(r["can"] for r in S.values()), *(
        f"{k} {sum(k in r for r in S.values())}" for k in KINDS), flush=True)


def report() -> None:
    res, A = {}, []
    for u, cost in GB.COST.items():
        D = pickle.load(open(os.path.join(HERE, f"regime_select2_{u}.pkl"), "rb"))
        S, px, live = pickle.load(open(OUT.format(u), "rb")), D["px"], D["books"]
        ms, R, TO = list(S), {}, {}
        B = {k: {a: live[a][k] for a in ms} for k in GB.LIVE}
        for k in KINDS:
            B[k] = {a: S[a][k]["book"] if k in S[a] else live[a]["EW"] for a in ms}
        for k, b in B.items():
            R[k], TO[k] = GB.path(px, b, ms, cost)
        R = pd.DataFrame(R)
        nav = (1 + R).cumprod()
        res[u] = (R, pd.DataFrame({
            "CAGR": (nav.iloc[-1] ** (12 / len(R)) - 1) * 100, "vol": R.std() * 12 ** 0.5 * 100,
            "Sharpe": R.mean() / R.std() * 12 ** 0.5,
            "maxDD": (nav / nav.cummax().clip(lower=1) - 1).min() * 100, "turn/yr": pd.Series(TO)}))
        print(f"\n{u} · {len(ms)} months · could cross {np.mean([r['can'] for r in S.values()]):.0%} · found: "
              + " ".join(f"{k} {np.mean([k in r for r in S.values()]):.0%}" for k in KINDS))
        print(res[u][1].round(2).to_string())
        for a, r in S.items():
            A.append(dict(u=u, t=a, **{f"{k}{h}": r.get(k, {}).get("x", {}).get(h, np.nan)
                                       for k in KINDS for h in HORIZONS}))
    A = pd.DataFrame(A)
    print("\nSIGNAL, over the equally weighted universe, before costs (bar 2.39)")
    for h in HORIZONS:
        A[f"P minus READY{h}"] = A[f"P{h}"] - A[f"READY{h}"]
        for k in KINDS + ("P minus READY",):
            m, t, n, by = QS.quarter_t(A.dropna(subset=[f"{k}{h}"]), f"{k}{h}")
            print(f"   {h}s {k}: {m:+.2f}% t {t:+.2f} on {n} universe-quarters · "
                  + " ".join(f"{u} {x:+.2f}" for u, x in by.items())
                  + (f" · {'PASS' if t >= 2.39 else 'no'}" if k in KINDS[:2] else " (control)"))
    print("STYLE, over the best live style (bar 1.96)")
    for k in KINDS:
        lift, ex = [], []
        for R, tab in res.values():
            b = tab.loc[list(GB.LIVE), "CAGR"].idxmax()
            lift.append(tab.loc[k, "CAGR"] - tab.loc[b, "CAGR"])
            ex.append(R[k] - R[b])
        t = GB.nw_t(pd.concat(ex, axis=1).mean(axis=1), 3)
        e = GB.nw_t(pd.concat([R[k] - R["EW"] for R, _ in res.values()], axis=1).mean(axis=1), 3)
        print(f"   {k}: " + " ".join(f"{u} {x:+.2f}" for u, x in zip(res, lift))
              + f" · t {t:+.2f} · against EW t {e:+.2f}"
              + (f" · {'PASS' if min(lift) > 0 and t >= 1.96 else 'no'}" if k != "READY" else " (control)"))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "solve":
        r = solve(pickle.load(open(a[1], "rb")), a[2], float(a[3]) if len(a) > 3 else 2.5e6,
                  int(a[4]) if len(a) > 4 else 30, float(a[5]) if len(a) > 5 else STRONG)
        print({k: v for k, v in r.items() if k != "units"})
        print(TS.formula(r.get("units", {})))
    elif a[0] == "scan":
        for name in a[1:]:
            scan(name)
    else:
        report()

"""
research/strongest_basket.py — of every basket the solver can build, the one with the highest trend strength.

    python research/strongest_basket.py solve <bars.pkl> <YYYY-MM-DD> [amount] [positions]

THE QUESTION (owner, 2026-12-30): "what if the basket of portfolios curated, the one with highest trend strength?"
Trend strength is T, anumaan.pine's trend tape, read on the basket as ONE instrument (tape_solver.py's candles).
    TOP     the quantities with the highest T there is, nothing else asked.
    TOP P   the highest T among baskets that fire Sanket's P that day (pullback_basket.py: T of 1 or more, the surprise
            column crossing below zero). Without one: Equal Weight.
The six tape states ask for a FLAT trend, T of 0.5 at most, so "the strongest" has no room there and is not tested.

THE SEARCH, no random draws. To first order T is m'w / sqrt(w'Sw), so its maximum is on the Markowitz frontier: every
corner of green_frontier.py's critical line is read exactly, and the best start is climbed by moving money between
pairs (tape_solver.climb) until T rises no more. For TOP P the crossing is two linear constraints, held by SLSQP from
four fixed starts first. 10 % cap, 30 names at most.

PRE-REGISTRATION (committed before any of these baskets is set against a return)
══════════════════════════════════════════════════════════════════════════════════
KNOWN BEFORE, on the same data: green_frontier's LAYER1 (green, highest T PLUS ladder) trailed the best live style on
three of four universes and tied on Dow; P baskets, any that fired, trailed on three of four. This is a further look
at the same months, and choosing the strongest is the last obvious variant, so a pass would need confirming elsewhere.
1 · Dates, universes, live books, costs and 760 sessions of closes as in pullback_basket.py (NSE: the 60 most traded).
2 · STYLES. PASS = CAGR above the best live style on all four universes and t of the average monthly excess ≥ 1.96
    (one-sided 5 %, Bonferroni over 2).
3 · SIGNAL. Minus the equally weighted universe, 10, 21 and 63 sessions, before costs, t over universe-quarters ≥ 2.39
    (Bonferroni over 6).
4 · DESCRIBED. TOP by its own T: months with T of 1 or more against the rest. TOP P against the first P basket found.
EXPECTATION, stated now: TOP is momentum with a risk brake; best on NSE, near the live styles elsewhere, no pass.

CHECKS (before the run), on 38 dates of the live ETFs, the ETF and the Dow histories: TOP's T is within 0.001 of SLSQP
from six starts; TOP P is found wherever one exists and its T is within 0.012.

RESULTS (2026-12-30, run once)
══════════════════════════════════════════════════════════════════════════════════
NOTHING PASSED. TOP exists every month (median T 1.5 ETF, 2.3 NSE, 2.7 Nifty, 2.1 Dow); TOP P as often as P.
STYLE, CAGR against the best live style, points a year: TOP ETF −0.6, NSE −9.8, Nifty −1.2, Dow −0.1 (t −0.4);
    TOP P −1.9, −10.5, −0.8, +1.2 (t −0.2). Against Equal Weight t −0.1 and +0.2.
SIGNAL, over the equally weighted universe before costs, 10 / 21 / 63 sessions: TOP +0.05 / −0.04 / +0.07 %, TOP P
    +0.03 / +0.04 / +0.23 % (t at most 0.9).
DESCRIBED. The strongest P basket beat the first one found by 0.46 % over 63 sessions (t 2.7; +0.08 and +0.12 % over
    10 and 21, t 1.5): choosing by strength beats not choosing, and only brings P back level with the universe. TOP
    with T of 1 or more did no better than chance (+0.14 % over 63, t 0.7). On ETF and Dow TOP had smaller falls than
    Equal Weight (−24 against −28 %, −20 against −23 %), not smaller than ERC on ETF.
The expectation was wrong on NSE, where TOP was weakest against the live styles.

Run:   python research/strongest_basket.py scan ETF DOW NIFTY NSE · report
"""
from __future__ import annotations

import os
import pickle
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import minimize

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import green_books as GB                    # noqa: E402
import green_frontier as GF                 # noqa: E402
import pullback_basket as PB                # noqa: E402
import quiet_start as QS                    # noqa: E402
import tape_solver as TS                    # noqa: E402

KINDS, N, HORIZONS, PANEL = ("TOP", "TOP P"), 30, (10, 21, 63), 760
EDGE = 0.01                                 # percent of price on each side of the crossing, to survive whole units
OUT = os.path.join(HERE, "strongest_basket_{}.pkl")


def frontier(bars: np.ndarray, n: int, cap: float) -> np.ndarray:
    m, _, S = GF.inputs(pd.DataFrame(bars[3]))
    S = (S + np.eye(len(S)) * 1e-6 * np.trace(S) / len(S)) * 1e4
    return np.array([TS.keep_n(w, n, cap) for w in GF.frontier(m / np.abs(m).mean(), S, cap)])


def polish(bars: np.ndarray, start: np.ndarray, cap: float, up: bool = False) -> np.ndarray:
    """T raised with the crossing (down, or up) held as two linear constraints (SLSQP), which moves between pairs
    cannot follow."""
    last, n, H = bars[3][-1], bars.shape[2], TS.H
    c = bars[3] / last
    now, was = (c[-1] - c[-1 - H]) * 100, (c[-2] - c[-2 - H]) * 100
    if up:
        now, was = -now, -was

    def T(W):
        return PB.read(TS.candles(bars, np.atleast_2d(W) / last))["T"]
    res = minimize(lambda w: -T(w)[0], start, jac=lambda w: -(T(w + np.eye(n) * 1e-5) - T(w)[0]) / 1e-5,
                   method="SLSQP", bounds=[(0, cap)] * n, options=dict(maxiter=80, ftol=1e-6),
                   constraints=[dict(type="eq", fun=lambda w: w.sum() - 1, jac=lambda w: np.ones(n)),
                                dict(type="ineq", fun=lambda w: -(now @ w) - EDGE, jac=lambda w: -now),
                                dict(type="ineq", fun=lambda w: was @ w - EDGE, jac=lambda w: was)])
    w = np.where(res.x > 1e-4, np.clip(res.x, 0, cap), 0.0)
    return w / w.sum() if np.isfinite(w).all() and w.sum() > 0 else start


def strongest(bars: np.ndarray, n: int, cap: float, p_only: bool = False) -> tuple:
    """Weights with the highest T, and that T; (None, nan) when only P baskets count and there is none."""
    last = bars[3][-1]

    def rate(W):
        r = PB.read(TS.candles(bars, np.atleast_2d(W) / last))
        return np.where(PB.fires(r), r["T"], np.minimum(PB.merit(r), 0) - 1e-6) if p_only else r["T"]
    F = list(frontier(bars, n, cap))
    if p_only:
        w, _ = PB.find(bars, n, cap)
        if w is None:
            return None, np.nan
        F = F + [w]
        F += [polish(bars, x, cap) for x in (PB.crossing(bars, cap)[1], np.ones(len(w)) / len(w), F[0], w)]
    s0, best = rate(np.array(F)), (None, -np.inf)
    first = {int(np.argmax(s0))}
    for i in sorted(first):
        w, s = TS.climb(bars, F[i], n, cap, stop=np.inf, rate=rate)
        if s > best[1]:
            best = w, float(s)
    return best


def solve(data: dict, day, amount: float = 2.5e6, n: int = 30) -> dict:
    """Both baskets for a date in whole units, read on the chart their own holdings make."""
    names, _, bars = TS.panel(data, pd.Timestamp(day))
    cap, out = max(TS.CAP, 1 / min(n, len(names))), {}
    for k in KINDS:
        w, _ = strongest(bars, n, cap, k == "TOP P")
        if w is None:
            continue
        own, ix, b = TS.panel(data, pd.Timestamp(day), [t for t, x in zip(names, w) if x > 0])
        u = TS.units(w[w > 0], b[3][-1], amount, cap)
        r = PB.read(TS.candles(b, u[None]))
        out[k] = dict(day=ix[-1], units={t: int(q) for t, q in zip(own, u) if q > 0}, value=float(u @ b[3][-1]),
                      fires=bool(PB.fires(r)[0]), reading={a: float(v[0]) for a, v in r.items()})
    return out


def _job(args):
    a, win, fwd = args
    win = QS.clean(win)
    if win.shape[1] < GB.NMIN:
        return a, None
    bars, cap, out = np.stack([win.to_numpy(dtype=float)] * 4), max(TS.CAP, 1 / min(N, win.shape[1])), {}
    for k in KINDS:
        w, T = strongest(bars, N, cap, k == "TOP P")
        if w is not None:
            b = pd.Series(w, win.columns)[w > 0]
            out[k] = dict(book=b, T=T, x={h: float(b @ f.reindex(b.index).fillna(0.0)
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
    with Pool(4) as pool:
        S = {a: r for a, r in pool.imap(_job, jobs, chunksize=1) if r is not None}
    pickle.dump(S, open(OUT.format(u), "wb"))
    print(u, len(S), "months", *(f"{k} {sum(k in r for r in S.values())}" for k in KINDS), flush=True)


def report() -> None:
    res, A = {}, []
    for u, cost in GB.COST.items():
        D = pickle.load(open(os.path.join(HERE, f"regime_select2_{u}.pkl"), "rb"))
        S, px, live = pickle.load(open(OUT.format(u), "rb")), D["px"], D["books"]
        P0, ms, R, TO = pickle.load(open(PB.OUT.format(u), "rb")), list(S), {}, {}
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
        print(f"\n{u} · {len(ms)} months · TOP's T median {np.median([r['TOP']['T'] for r in S.values()]):.2f}, held "
              f"{np.median([len(r['TOP']['book']) for r in S.values()]):.0f} · TOP P in "
              f"{np.mean(['TOP P' in r for r in S.values()]):.0%}")
        print(res[u][1].round(2).to_string())
        for a, r in S.items():
            A.append(dict(u=u, t=a, T=r["TOP"]["T"], **{f"{k}{h}": r.get(k, {}).get("x", {}).get(h, np.nan)
                                                        for k in KINDS for h in HORIZONS},
                          **{f"P0{h}": P0.get(a, {}).get("P", {}).get("x", {}).get(h, np.nan) for h in HORIZONS}))
    A = pd.DataFrame(A)
    print("\nSTYLE, over the best live style (bar 1.96)")
    for k in KINDS:
        lift, ex = [], []
        for R, tab in res.values():
            b = tab.loc[list(GB.LIVE), "CAGR"].idxmax()
            lift.append(tab.loc[k, "CAGR"] - tab.loc[b, "CAGR"])
            ex.append(R[k] - R[b])
        t = GB.nw_t(pd.concat(ex, axis=1).mean(axis=1), 3)
        e = GB.nw_t(pd.concat([R[k] - R["EW"] for R, _ in res.values()], axis=1).mean(axis=1), 3)
        print(f"   {k}: " + " ".join(f"{u} {x:+.2f}" for u, x in zip(res, lift))
              + f" · t {t:+.2f} · against EW t {e:+.2f} · {'PASS' if min(lift) > 0 and t >= 1.96 else 'no'}")
    print("SIGNAL, over the equally weighted universe, before costs (bar 2.39)")
    for h in HORIZONS:
        A["d"] = A[f"TOP P{h}"] - A[f"P0{h}"]
        for name, g, c in (("TOP", A, f"TOP{h}"), ("TOP P", A, f"TOP P{h}"),
                           ("  TOP with T >= 1", A[A["T"] >= 1], f"TOP{h}"),
                           ("  TOP with T < 1", A[A["T"] < 1], f"TOP{h}"),
                           ("  TOP P minus the first P found", A, "d")):
            m, t, n, by = QS.quarter_t(g.dropna(subset=[c]), c)
            print(f"   {h}s {name}: {m:+.2f}% t {t:+.2f} on {n} universe-quarters · "
                  + " ".join(f"{u} {x:+.2f}" for u, x in by.items())
                  + (f" · {'PASS' if t >= 2.39 else 'no'}" if name in KINDS else ""))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "solve":
        got = solve(pickle.load(open(a[1], "rb")), a[2], float(a[3]) if len(a) > 3 else 2.5e6,
                    int(a[4]) if len(a) > 4 else 30)
        for k, r in got.items():
            print(k, {x: v for x, v in r.items() if x != "units"})
            print(TS.formula(r["units"]))
    elif a[0] == "scan":
        for name in a[1:]:
            scan(name)
    else:
        report()

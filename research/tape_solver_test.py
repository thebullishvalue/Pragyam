"""
research/tape_solver_test.py — do baskets solved to meet the six tape conditions earn more than the live styles?

PRE-REGISTRATION (committed before any solved basket is set against a return)
══════════════════════════════════════════════════════════════════════════════════
WHY AGAIN. quiet_start.py read a fixed list of about 350 to 1,250 books a date and seldom met one with all six states.
The owner pointed out (2026-12-30) that the quantities should be SOLVED for, the basket charted as one instrument, and
that five of six is acceptable. tape_solver.py does that: on the live ETFs it met all six on 11 of 60 sessions from
October to December 2026 and five on 27 more, where the list had found almost none. quiet_start.py's rarity was the
list's, not the condition's. Its return result was for the books it could find.

1 · BASKETS. tape_solver's search, first session of each month, N = 30, 10 % cap, 760 sessions, on green_books.py's
    four universes, months, live books and costs. These series hold closes only, so each candle is its close and the
    risk forecast runs on squared returns, the script's own fallback; the live ETFs' real candles go back too few years.
    Weights stand for units (a large amount). NSE: the 60 most traded of the date's 200, to keep the search feasible.
2 · TWO STYLES. SIX: the basket with all six, else Equal Weight. FIVE: six, else five, else Equal Weight.
3 · TEST. PASS = CAGR above the best live style on all four universes, t of the average monthly excess ≥ 1.96 (one-sided
    5 %, Bonferroni over 2). And the SIGNAL: solved baskets minus the equally weighted universe over the next 21 and 63
    sessions, on the dates that have one, t over universe-quarters ≥ 2.24 (four tests). Described: how often, which
    condition is missing, turnover.
EXPECTATION, stated now: no pass; turnover of a solved basket is high.

CHECKS (before the run). tape_solver's readings equal the Anumaan terminal's engine on ten baskets (1e-9), and all 39
baskets it solved for October to December 2026 have the same conditions met in the terminal's own formula and engine.

RESULTS (2026-12-30, run once)
══════════════════════════════════════════════════════════════════════════════════
Solving finds what the list did not: all six on 13 % of ETF months, 80 % NSE, 63 % Nifty, 33 % Dow; at least five on
56 %, 97 %, 94 %, 75 %. Missing when five: RISING 82, FLAT 84, NORMAL 35, HIST 12, INSIDE 13, MA50 4. NOTHING PASSED.
STYLE, CAGR against the best live style: SIX ETF −0.8, NSE −9.6, Nifty −2.7, Dow −1.8 points a year (t −2.2);
    FIVE −1.9, −10.0, −5.8, −0.7 (t −2.4). Against Equal Weight t −2.1 and −2.4.
SIGNAL, over the equally weighted universe before costs: SIX −0.20 % over 21 sessions (t −1.5) and −0.65 % over 63
    (t −2.7), behind on all four universes; five or six −0.18 % (t −2.1) and −0.27 % (t −1.5).
Where the basket exists it trailed before costs, and its turnover (up to 8.5 times a year) adds to that.

Run:   python research/tape_solver_test.py [ETF NSE NIFTY DOW] · report
"""
from __future__ import annotations

import os
import pickle
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import green_books as GB                    # noqa: E402
import quiet_start as QS                    # noqa: E402
import tape_solver as TS                    # noqa: E402

PANEL, HORIZONS, N, TRIES = 760, (21, 63), 30, 3
OUT = os.path.join(HERE, "tape_solver_{}.pkl")


def basket(win: pd.DataFrame) -> dict:
    """tape_solver.solve on closes, weights for units: the book with all six, else the one with five."""
    bars = np.stack([win.to_numpy(dtype=float)] * 4)
    cap = max(TS.CAP, 1 / min(N, win.shape[1]))
    p = TS.possible(bars, cap)
    if max(p["top"].values()) <= 0:
        return {}
    S = TS.starts(bars, N, cap, p["books"])
    m0 = TS.margins(TS.read(TS.candles(bars, np.array(S) / bars[3][-1])))
    for need in ((6, 5) if p["both"] > 0 else (5,)):
        for i in np.argsort(-TS.merit(m0, need), kind="stable")[:TRIES]:
            w, s = TS.climb(bars, S[i], N, cap, need)
            if s >= 0:
                m = TS.margins(TS.read(TS.candles(bars, (w / bars[3][-1])[None])))[:, 0]
                return dict(book=pd.Series(w, win.columns)[w > 0], met=int((m >= 0).sum()),
                            misses=[k for k, x in zip(TS.CONDS, m) if x < 0])
    return {}


def _job(args):
    a, win, fwd = args
    win = QS.clean(win)
    if win.shape[1] < GB.NMIN:
        return a, None
    r = basket(win)
    if r:
        b = r["book"]
        r["x"] = {h: float(b @ f.reindex(b.index).fillna(0.0) - f.reindex(win.columns).fillna(0.0).mean())
                  for h, f in fwd.items() if f is not None}
    return a, r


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
    m = [r.get("met", 0) for r in S.values()]
    print(f"{u}: {len(m)} months, six {m.count(6)}, five {m.count(5)}, none {m.count(0)}", flush=True)


def report() -> None:
    res, A = {}, []
    for u, cost in GB.COST.items():
        D = pickle.load(open(os.path.join(HERE, f"regime_select2_{u}.pkl"), "rb"))
        S, px, live = pickle.load(open(OUT.format(u), "rb")), D["px"], D["books"]
        ms, R, TO = list(S), {}, {}
        B = {k: {a: live[a][k] for a in ms} for k in GB.LIVE}
        for k, need in (("SIX", 6), ("FIVE", 5)):
            B[k] = {a: S[a]["book"] if S[a].get("met", 0) >= need else live[a]["EW"] for a in ms}
        for k, b in B.items():
            R[k], TO[k] = GB.path(px, b, ms, cost)
        R = pd.DataFrame(R)
        nav = (1 + R).cumprod()
        res[u] = (R, pd.DataFrame({
            "CAGR": (nav.iloc[-1] ** (12 / len(R)) - 1) * 100, "vol": R.std() * 12 ** 0.5 * 100,
            "Sharpe": R.mean() / R.std() * 12 ** 0.5,
            "maxDD": (nav / nav.cummax().clip(lower=1) - 1).min() * 100, "turn/yr": pd.Series(TO)}))
        met = pd.Series([r.get("met", 0) for r in S.values()])
        miss = pd.Series([r["misses"][0] for r in S.values() if r.get("met") == 5]).value_counts()
        print(f"\n{u} · {len(ms)} months · six {(met == 6).mean():.0%}, five {(met == 5).mean():.0%}, none "
              f"{(met == 0).mean():.0%} · missing when five: " + " ".join(f"{k} {n}" for k, n in miss.items())
              + f" · holdings median {np.median([len(r['book']) for r in S.values() if r]):.0f}")
        print(res[u][1].round(2).to_string())
        A += [dict(u=u, t=a, met=r["met"], **{f"x{h}": r["x"].get(h, np.nan) for h in HORIZONS})
              for a, r in S.items() if r]
    print("\nSTYLE, over the best live style (bar 1.96)")
    for k in ("SIX", "FIVE"):
        lift, ex = [], []
        for R, tab in res.values():
            b = tab.loc[list(GB.LIVE), "CAGR"].idxmax()
            lift.append(tab.loc[k, "CAGR"] - tab.loc[b, "CAGR"])
            ex.append(R[k] - R[b])
        t = GB.nw_t(pd.concat(ex, axis=1).mean(axis=1), 3)
        e = GB.nw_t(pd.concat([R[k] - R["EW"] for R, _ in res.values()], axis=1).mean(axis=1), 3)
        print(f"   {k}: " + " ".join(f"{u} {x:+.2f}" for u, x in zip(res, lift))
              + f" · t {t:+.2f} · against EW t {e:+.2f} · {'PASS' if min(lift) > 0 and t >= 1.96 else 'no'}")
    print("SIGNAL, over the equally weighted universe, before costs (bar 2.24)")
    A = pd.DataFrame(A)
    for name, g in (("SIX", A[A["met"] == 6]), ("FIVE OR SIX", A)):
        for h in HORIZONS:
            m, t, n, by = QS.quarter_t(g, f"x{h}")
            print(f"   {name} {h}s: {m:+.2f}% t {t:+.2f} on {n} universe-quarters · "
                  + " ".join(f"{u} {x:+.2f}" for u, x in by.items()) + f" · {'PASS' if t >= 2.24 else 'no'}")


if __name__ == "__main__":
    if sys.argv[1:] == ["report"]:
        report()
    else:
        for name in sys.argv[1:] or list(GB.COST):
            scan(name)

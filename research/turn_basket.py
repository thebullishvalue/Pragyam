"""
research/turn_basket.py — a quiet basket whose histogram has just turned up, and of those the one with the most trend.

THE REQUEST (owner, 2026-12-30): "ladder inside and green ladder tape, trend flat and green in color, momentum steady,
and histogram just flipped above zero from yesterday value. And among the combination of portfolios curated using the
solver, the one with highest trend value is selected as portfolio".

THE CONDITION, at anumaan.pine's own thresholds, on the basket as ONE instrument (tape_solver.py's candles):
    INSIDE   no rung of the ladder outside its band          LADDER   the ladder leans up: ladX >= 0
    TREND    0 <= T <= 0.5: the word is "flat", the colour green
    STEADY   the outer risk tape: forecast risk within 10 % (in logs) of 10 bars ago
    FLIP     the histogram (10-bar surprise) above zero today and below it yesterday
Among the baskets that have all of it, the highest T is taken, so T sits near its limit of 0.5 wherever it can.

THE SEARCH, no random draws. The flip is linear in the quantities, so a linear program says whether any basket can turn
today. From fixed starts (equal, inverse volatility, the frontier in eight directions, the linear program's) money moves
between pairs of holdings towards the condition. Once there T is raised: straight towards the basket with the most trend
that still turns today (SLSQP, strongest_basket.polish), as far as the rest holds, then by moves between pairs, again
while it helps. A small margin is kept at every threshold so whole units do not undo it. It finds high T, not a proven
maximum: the ladder and the risk tape are not smooth.

PRE-REGISTRATION (committed before any of these baskets is set against a return)
══════════════════════════════════════════════════════════════════════════════════
KNOWN BEFORE, same months: baskets solved for six states, for P, for the highest trend and with no limit on a holding
all failed to beat the live styles. This is one more look at the same history, so a pass would need confirming on new
data.
1 · Dates, universes, live books, costs, closes and 760 sessions as in strongest_basket.py (NSE: the 60 most traded).
2 · TWO STYLES: TURN 10 (10 % limit) and TURN (no limit); Equal Weight in months without a basket. PASS = CAGR above
    the best live style on all four universes and t of the average monthly excess ≥ 1.96 (one-sided 5 %, Bonferroni 2).
3 · SIGNAL. Minus the equally weighted universe over 10, 21 and 63 sessions, before costs, t over universe-quarters
    ≥ 2.39 (Bonferroni over 6).
4 · DESCRIBED. The highest T against the first basket found with the condition; each half of the months.
EXPECTATION, stated now: close to Equal Weight before costs, behind it after them; no pass.

CHECKS (before the run). Live ETFs, 60 sessions from October 2026: a basket on 25 with the 10 % limit and 44 without;
all 70 solved read the same in the Anumaan terminal's own engine.

RESULTS (2026-12-30, run once) — NO PASS for either
══════════════════════════════════════════════════════════════════════════════════
A basket exists in 10 % of ETF months, 88 % NSE, 69 % Nifty, 46 % Dow with the 10 % limit; 59, 92, 91, 81 % without.
The median T is 0.49 everywhere: the choice of the highest trend sits at the edge of "flat".
STYLE, CAGR against the best live style, points a year: TURN 10 ETF −0.4, NSE −7.4, Nifty −2.4, Dow +0.7 (t −1.6;
    against Equal Weight −1.2); TURN −4.1, −14.0, −7.0, −4.4 (t −3.2; against Equal Weight −2.9).
SIGNAL, over the equally weighted universe before costs, 10 / 21 / 63 sessions: TURN 10 0.00 / +0.01 / +0.08 % (t at
    most 0.3); TURN −0.22 / −0.35 / −0.74 % (t −1.9, −2.2, −2.5).
DESCRIBED. The highest T against the first basket found: TURN 10 −0.05 / −0.08 / −0.03 % (t −2.3, −2.3, −0.6), TURN
    +0.02 / +0.05 / +0.13 % (t at most 1.0): choosing by trend does not help inside this condition. In the second half
    TURN 10 led on no universe.

Run:   python research/turn_basket.py scan ETF DOW NIFTY NSE · report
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
import pullback_basket as PB                # noqa: E402
import quiet_start as QS                    # noqa: E402
import tape_solver as TS                    # noqa: E402
from strongest_basket import polish         # noqa: E402

PARTS = ("INSIDE", "LADDER", "TREND", "STEADY", "FLIP")
KINDS, N, HORIZONS, PANEL, TRIES = {"TURN 10": 0.10, "TURN": 1.0}, 30, (10, 21, 63), 760, 4
KEEP, ENOUGH = 0.005, 0.485                                   # the margin at a threshold; a T there is no point raising
OUT = os.path.join(HERE, "turn_basket_{}.pkl")


def read(k: np.ndarray) -> dict:
    return dict(TS.read(k), was=PB.read(k)["was"])


def met(r: dict) -> np.ndarray:
    """PARTS x baskets."""
    return np.stack([np.abs(r["rungs"]).max(0) <= 1, r["ladder"] >= 0, (r["T"] >= 0) & (r["T"] <= 0.5),
                     np.abs(r["rmom"]) <= 0.10, (r["hist"] > 0) & (r["was"] < 0)])


def merit(r: dict) -> np.ndarray:
    """Below zero: how far from the condition. At 1 or more: it is met, and the rest is T."""
    m = np.stack([(1 - KEEP - np.abs(r["rungs"]).max(0)) / 0.25, (r["ladder"] - KEEP) / 0.1, (r["T"] - KEEP) / 0.25,
                  (0.5 - KEEP - r["T"]) / 0.25, (0.10 - KEEP - np.abs(r["rmom"])) / 0.05, (r["hist"] - KEEP) / 0.1,
                  (-r["was"] - KEEP) / 0.1])
    short = np.minimum(m, 0).sum(0)
    return np.where(short < 0, short, 1 + r["T"])


def turning(bars: np.ndarray, cap: float) -> tuple:
    """The widest margin by which any allowed basket can turn up through zero today, and that basket."""
    c, H = bars[3] / bars[3][-1], TS.H
    now, was, n = c[-1] - c[-1 - H], c[-2] - c[-2 - H], c.shape[1]
    r = linprog(-np.r_[np.zeros(n), 1.0], A_ub=np.array([np.r_[-now, 1.0], np.r_[was, 1.0]]), b_ub=[0, 0],
                A_eq=[np.r_[np.ones(n), 0]], b_eq=[1.0], bounds=[(0, cap)] * n + [(None, None)])
    return -r.fun, np.clip(r.x[:n], 0, cap)


def raised(bars: np.ndarray, w: np.ndarray, s: float, n: int, cap: float, rate) -> tuple:
    """T raised as far as the condition lets it: straight towards the basket with the most trend that still turns today
    (the flip holds all the way, being linear), as far as the rest holds; then moves between pairs; again while it
    helps."""
    for _ in range(4):
        if s >= 1 + ENOUGH:
            break
        to = TS.keep_n(polish(bars, w, cap, up=True), n, cap)
        line = w + np.linspace(0, 1, 41)[:, None] * (to - w)
        line = line[(line > 1e-9).sum(1) <= n]
        v = rate(line)
        x, y = TS.climb(bars, line[int(np.argmax(v))], n, cap, stop=1 + ENOUGH, rate=rate, wide=6)
        if y <= s + 1e-3:
            break
        w, s = x, y
    return w, s


def find(bars: np.ndarray, n: int, cap: float) -> list:
    """Weights with the condition: the first found, then the one with the highest T. Empty when there is none."""
    last = bars[3][-1]
    x, lp = turning(bars, cap)
    if x <= 0:
        return []

    def rate(W):
        return merit(read(TS.candles(bars, np.atleast_2d(W) / last)))
    S, got = TS.starts(bars, n, cap, [lp]), []
    for i in np.argsort(-rate(np.array(S)), kind="stable")[:TRIES]:
        w, s = TS.climb(bars, S[i], n, cap, stop=0.0 if not got else 1 + ENOUGH, rate=rate, wide=6)
        if s >= 1 and not got:
            got = [(s, w)]
        if s >= 1:
            w, s = raised(bars, w, s, n, cap, rate)
            got.append((s, w))
        if s >= 1 + ENOUGH:
            break
    return [got[0][1], max(got[1:], key=lambda g: g[0])[1]] if got else []


def solve(data: dict, day, amount: float = 2.5e6, n: int = 30) -> dict:
    """The basket for a date in whole units, read on the chart its own holdings make. The limit is tape_solver.CAP."""
    names, ix, bars = TS.panel(data, pd.Timestamp(day))
    cap = max(TS.CAP, 1 / min(n, len(names)))
    out = dict(day=ix[-1], found=False, can_turn=turning(bars, cap)[0] > 0)
    got = find(bars, n, cap)
    if not got:
        return dict(out, why="the search found none" if out["can_turn"] else "no quantities can turn above zero today")
    w = got[1]
    for _ in range(4):                                        # fewer names, a longer chart, so the tapes move a little
        names, ix, bars = TS.panel(data, pd.Timestamp(day), [t for t, x in zip(names, w) if x > 0])
        w, last = w[w > 0], bars[3][-1]

        def rate(W):
            return merit(read(TS.candles(bars, np.atleast_2d(W) / last)))
        w, s = TS.climb(bars, w, n, cap, stop=1.0, rate=rate, wide=6)
        if s >= 1:
            w, s = raised(bars, w, s, n, cap, rate)
        if (w > 0).all():
            break
    u = TS.units(w, bars[3][-1], amount, cap)
    r = read(TS.candles(bars, u[None]))
    m = met(r)[:, 0]
    return dict(out, found=bool(m.all()), why="" if m.all() else "the basket found is lost on its own chart or on "
                "rounding: " + ", ".join(p for p, x in zip(PARTS, m) if not x),
                units={t: int(q) for t, q in zip(names, u) if q > 0}, value=float(u @ bars[3][-1]),
                readings=int(r["readings"]), reading=dict({k: float(r[k][0]) for k in (
                    "T", "ladder", "hist", "was", "ma50", "rmom", "prk")}, rungs=r["rungs"][:, 0].round(2).tolist()))


def _job(args):
    a, win, fwd = args
    win = QS.clean(win)
    if win.shape[1] < GB.NMIN:
        return a, None
    bars, out = np.stack([win.to_numpy(dtype=float)] * 4), {}
    for k, limit in KINDS.items():
        cap = max(limit, 1 / min(N, win.shape[1]))
        for name, w in zip((f"{k} first", k), find(bars, N, cap)):
            b = pd.Series(w, win.columns)[w > 0]
            r = read(TS.candles(bars, (w / bars[3][-1])[None]))
            assert met(r).all()
            out[name] = dict(book=b, T=float(r["T"][0]), x={h: float(b @ f.reindex(b.index).fillna(0.0)
                             - f.reindex(win.columns).fillna(0.0).mean()) for h, f in fwd.items() if f is not None})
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
    print(u, len(S), "months", {k: sum(k in r for r in S.values()) for k in KINDS}, flush=True)


def report() -> None:
    from open_basket import against, table
    R, A = {}, []
    for u, cost in GB.COST.items():
        D = pickle.load(open(os.path.join(HERE, f"regime_select2_{u}.pkl"), "rb"))
        S, live = pickle.load(open(OUT.format(u), "rb")), D["books"]
        ms, r, to = list(S), {}, {}
        for k in list(GB.LIVE) + list(KINDS):
            b = {a: live[a][k] if k in GB.LIVE else S[a][k]["book"] if k in S[a] else live[a]["EW"] for a in ms}
            r[k], to[k] = GB.path(D["px"], b, ms, cost)
        R[u] = pd.DataFrame(r)
        t = table(R[u]).assign(turn=pd.Series(to))
        t["months %"] = pd.Series({k: np.mean([k in x for x in S.values()]) * 100 for k in KINDS})
        t["names"] = pd.Series({k: np.median([len(x[k]["book"]) for x in S.values() if k in x] or [0]) for k in KINDS})
        t["T"] = pd.Series({k: np.median([x[k]["T"] for x in S.values() if k in x] or [0]) for k in KINDS})
        print(f"\n{u} · {len(ms)} months\n{t.round(2).to_string()}")
        for a, x in S.items():
            A.append(dict(u=u, t=a, **{f"{k}{h}": x.get(k, {}).get("x", {}).get(h, np.nan)
                                       for q in KINDS for k in (q, f"{q} first") for h in HORIZONS}))
    halves = (("ALL", R), ("1st half", {u: x.iloc[: len(x) // 2] for u, x in R.items()}),
              ("2nd half", {u: x.iloc[len(x) // 2:] for u, x in R.items()}))
    print("\nSTYLE, points a year over the best live style (bar 1.96)")
    for k in KINDS:
        for name, part in halves:
            lift, ex, sh = against(part, k)
            t = GB.nw_t(ex, 3)
            e = GB.nw_t(pd.concat([x[k] - x["EW"] for x in part.values()], axis=1).mean(axis=1), 3)
            print(f"   {k:8s} {name:8s} " + " ".join(f"{u} {v:+.1f}" for u, v in zip(R, lift))
                  + f" · t {t:+.2f} · Sharpe " + " ".join(f"{v:+.2f}" for v in sh) + f" · against EW t {e:+.2f}"
                  + (f" · {'PASS' if min(lift) > 0 and t >= 1.96 else 'no'}" if name == "ALL" else ""))
    print("SIGNAL, over the equally weighted universe, before costs (bar 2.39)")
    A = pd.DataFrame(A)
    for k in KINDS:
        for h in HORIZONS:
            A["gain"] = A[f"{k}{h}"] - A[f"{k} first{h}"]
            for name, c in ((k, f"{k}{h}"), ("  highest T minus first found", "gain")):
                m, t, n, by = QS.quarter_t(A.dropna(subset=[c]), c)
                print(f"   {h}s {name}: {m:+.2f}% t {t:+.2f} on {n} universe-quarters · "
                      + " ".join(f"{u} {x:+.2f}" for u, x in by.items())
                      + (f" · {'PASS' if t >= 2.39 else 'no'}" if name == k else ""))


if __name__ == "__main__":
    if sys.argv[1:] == ["report"]:
        report()
    else:
        for name in sys.argv[2:]:
            scan(name)

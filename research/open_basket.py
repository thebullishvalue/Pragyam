"""
research/open_basket.py — the basket solver without the 10 % limit: does any style of its kind beat the live ones?

THE QUESTION (owner, 2026-12-30): "no 10% limit, do as you wish, in that case which solver kind style beats existing
style".

PRE-REGISTRATION (committed before any of these baskets is set against a return)
══════════════════════════════════════════════════════════════════════════════════
KNOWN BEFORE. With the 10 % cap, on these same months, nothing passed: the six states, P and the highest trend
(tape_solver_test.py, pullback_basket.py, strongest_basket.py). Trying many styles and keeping the best finds a winner
by luck, so one is CHOSEN on the first half of the months and JUDGED on the second.
1 · TWELVE STYLES: six goals, each with no limit on a holding and with 25 %.
        TOP       the highest trend tape T of any basket
        TOP P     the highest T among baskets firing Sanket's P; else Equal Weight
        SIX       all six of the owner's tape states; else Equal Weight
        FIVE      six, else five of them; else Equal Weight
        CALM      the lowest risk: the last corner of the frontier
        REBOUND   the LOWEST T among baskets whose surprise column is at or above zero: the most beaten down that has
                  begun to rise, the solver's own form of Trend Reversal
    30 holdings at most. Dates, universes, live books, costs and closes as in strongest_basket.py.
2 · CHOICE. Months split in two halves by date, in each universe. The style with the highest t of the first half's
    monthly excess over that half's best live style (by CAGR, per universe; the average over universes, Newey-West 3).
3 · PASS. The chosen style, second half: CAGR above the second half's best live style on all four universes, and t ≥
    1.645 (one style, one-sided 5 %). SHARPE the same way, described.
4 · DESCRIBED, deciding nothing: all twelve over all months, against the best live style and Equal Weight; the largest
    t of twelve with the chance of one that large when none has an edge (sign-flipped blocks of 6 months, 5,000).
EXPECTATION, stated now: no limit means three to ten names (seen while timing the solver); wider swings, no
pass.

CHECKS (before the run). On 24 dates of the ETF and Dow histories, no limit: TOP's T is within 0.001 of SLSQP's; TOP P's
within 0.012, with 2 of 18 dates missed (Equal Weight is held there).

RESULTS (2026-12-30, run once)
══════════════════════════════════════════════════════════════════════════════════
NO PASS. CHOSEN on the first half: TOP P 25 % (t +0.13). SECOND HALF against the best live style, points a year:
    ETF −5.6, NSE −17.3, Nifty −10.5, Dow +1.3 (t −1.2); Sharpe −0.35, −0.89, −0.45, 0.00.
ALL MONTHS. None of the twelve beat the best live style on more than one universe, always Dow. Averaged over universes
    every one trailed; the largest t is −0.27 (98 % of no-edge worlds do as well). SIX, FIVE and REBOUND trailed at
    both limits, t −2.5 to −3.2.
    CALM had the smallest falls on ETF (−10 % against −24 % for ERC, Sharpe 1.18 against 1.15) for 4 points a year less
    return; its Sharpe trailed on the other three.
DOW, TOP with no limit: 23.4 % a year against 18.2, from one share. Without NVDA 17.2 against Equal Weight's 16.9;
    without NVDA and AMZN 14.8 against 16.5. The excess has t 1.4, and the list is today's Dow, which NVDA joined in
    2024: a real holder in 2009-2023 would not have had it in the universe.
The 10 % limit was not what held these baskets back: without it TOP, TOP P, SIX and FIVE
earned less on ETF, NSE and Nifty, except TOP P on ETF (13.7 % against 13.3).

Run:   python research/open_basket.py scan ETF DOW NIFTY NSE · report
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
import pullback_basket as PB                # noqa: E402
import quiet_start as QS                    # noqa: E402
import strongest_basket as SB               # noqa: E402
import tape_solver as TS                    # noqa: E402

GOALS, CAPS, N, PANEL, TRIES = ("TOP", "TOP P", "SIX", "FIVE", "CALM", "REBOUND"), (1.0, 0.25), 30, 760, 2
STYLES = [f"{g} {int(c * 100)}%" for g in GOALS for c in CAPS]
OUT = os.path.join(HERE, "open_basket_{}.pkl")


def rebound(bars: np.ndarray, cap: float) -> np.ndarray | None:
    last, n = bars[3][-1], bars.shape[2]

    def rate(W):
        r = PB.read(TS.candles(bars, np.atleast_2d(W) / last))
        return np.where(r["u"] >= 0, 100 - r["T"], np.minimum(r["u"], 0))
    alone = [TS.keep_n(np.eye(n)[i] + 1e-3 / n, N, cap) for i in range(n)] if cap < 1 else list(np.eye(n))
    F = alone + TS.starts(bars, N, cap, [])
    s = rate(np.array(F))
    best = (None, 0.0)
    for i in np.argsort(-s, kind="stable")[:TRIES]:
        w, v = TS.climb(bars, F[i], N, cap, stop=np.inf, rate=rate)
        if v > best[1]:
            best = w, v
    return best[0]


def states(bars: np.ndarray, cap: float) -> dict:
    """tape_solver_test.basket at another cap: the basket meeting six, and the one meeting six or else five."""
    p = TS.possible(bars, cap)
    if max(p["top"].values()) <= 0:
        return {}
    S = TS.starts(bars, N, cap, p["books"])
    m0 = TS.margins(TS.read(TS.candles(bars, np.array(S) / bars[3][-1])))
    for need in ((6, 5) if p["both"] > 0 else (5,)):
        for i in np.argsort(-TS.merit(m0, need), kind="stable")[:TRIES]:
            w, s = TS.climb(bars, S[i], N, cap, need, steps=(0.08, 0.04, 0.01), wide=5)
            if s >= 0:
                return dict(FIVE=w, **({"SIX": w} if need == 6 else {}))
    return {}


def _job(args):
    a, win = args
    win = QS.clean(win)
    if win.shape[1] < GB.NMIN:
        return a, None
    bars, out = np.stack([win.to_numpy(dtype=float)] * 4), {}
    for cap in CAPS:
        W = dict(TOP=SB.strongest(bars, N, cap)[0], CALM=SB.frontier(bars, N, cap)[-1], REBOUND=rebound(bars, cap),
                 **{"TOP P": SB.strongest(bars, N, cap, True)[0]}, **states(bars, cap))
        for g, w in W.items():
            if w is not None:
                out[f"{g} {int(cap * 100)}%"] = pd.Series(w, win.columns)[w > 0]
    return a, out


def jobs(u: str) -> list:
    D = pickle.load(open(os.path.join(HERE, f"regime_select2_{u}.pkl"), "rb"))
    px, member, out = D["px"], GB.members(u, D), []
    pos = {t: i for i, t in enumerate(px.index)}
    for a in sorted(D["books"]):
        i = pos[a]
        if i + 1 >= PANEL:
            win = px.iloc[i + 1 - PANEL: i + 1]
            out.append((a, win[[c for c in member(a) if c in win.columns][:60]]))
    return out


def scan(u: str) -> None:
    with Pool(4) as pool:
        S = {a: r for a, r in pool.imap(_job, jobs(u), chunksize=1) if r is not None}
    pickle.dump(S, open(OUT.format(u), "wb"))
    print(u, len(S), "months", {k: sum(k in r for r in S.values()) for k in STYLES}, flush=True)


def table(R: pd.DataFrame) -> pd.DataFrame:
    nav = (1 + R).cumprod()
    return pd.DataFrame({"CAGR": (nav.iloc[-1] ** (12 / len(R)) - 1) * 100, "vol": R.std() * 12 ** 0.5 * 100,
                         "Sharpe": R.mean() / R.std() * 12 ** 0.5,
                         "maxDD": (nav / nav.cummax().clip(lower=1) - 1).min() * 100})


def against(part: dict, k: str) -> tuple:
    """(points a year over each universe's best live style, the averaged monthly excess, points of Sharpe)."""
    lift, ex, sh = [], [], []
    for R in part.values():
        t = table(R)
        live = t.loc[list(GB.LIVE)]
        lift.append(t.loc[k, "CAGR"] - live["CAGR"].max())
        sh.append(t.loc[k, "Sharpe"] - live["Sharpe"].max())
        ex.append(R[k] - R[live["CAGR"].idxmax()])
    return lift, pd.concat(ex, axis=1).mean(axis=1), sh


def report() -> None:
    R, name = {}, list(GB.COST)
    for u, cost in GB.COST.items():
        D = pickle.load(open(os.path.join(HERE, f"regime_select2_{u}.pkl"), "rb"))
        S, live = pickle.load(open(OUT.format(u), "rb")), D["books"]
        ms, r, to = list(S), {}, {}
        for k in list(GB.LIVE) + STYLES:
            b = {a: live[a][k] if k in GB.LIVE else S[a].get(k, live[a]["EW"]) for a in ms}
            r[k], to[k] = GB.path(D["px"], b, ms, cost)
        R[u] = pd.DataFrame(r)
        t = table(R[u]).assign(turn=pd.Series(to))
        t["months"] = pd.Series({k: np.mean([k in x for x in S.values()]) * 100 for k in STYLES})
        t["names"] = pd.Series({k: np.median([len(x[k]) for x in S.values() if k in x] or [0]) for k in STYLES})
        print(f"\n{u} · {len(ms)} months\n{t.round(2).to_string()}")
    H = [{u: x.iloc[: len(x) // 2] for u, x in R.items()}, {u: x.iloc[len(x) // 2:] for u, x in R.items()}]

    def show(part, k):
        lift, ex, sh = against(part, k)
        return " ".join(f"{u} {v:+.1f}" for u, v in zip(name, lift)) + f" · t {GB.nw_t(ex, 3):+.2f} · Sharpe " \
            + " ".join(f"{v:+.2f}" for v in sh)
    print("\nFIRST HALF, over its best live style")
    first = {k: GB.nw_t(against(H[0], k)[1], 3) for k in STYLES}
    for k in STYLES:
        print(f"   {k:13s} {show(H[0], k)}")
    pick = max(first, key=first.get)
    lift, ex, sh = against(H[1], pick)
    t = GB.nw_t(ex, 3)
    print(f"CHOSEN: {pick}\nSECOND HALF: {show(H[1], pick)} · {'PASS' if min(lift) > 0 and t >= 1.645 else 'NO PASS'}")
    print("SECOND HALF, the others (described)")
    for k in STYLES:
        print(f"   {k:13s} {show(H[1], k)}")
    print("ALL MONTHS (described)")
    E = pd.DataFrame({k: against(R, k)[1] for k in STYLES}).fillna(0.0)
    for k in STYLES:
        e = pd.concat([x[k] - x["EW"] for x in R.values()], axis=1).mean(axis=1)
        print(f"   {k:13s} {show(R, k)} · against EW t {GB.nw_t(e, 3):+.2f}")
    top = max(GB.nw_t(E[k], 3) for k in STYLES)
    rng, X = np.random.default_rng(0), (E - E.mean()).to_numpy()
    block = np.arange(len(X)) // 6
    null = [max(GB.nw_t(pd.Series(c), 3) for c in (X * rng.choice([-1, 1], block[-1] + 1)[block][:, None]).T)
            for _ in range(5000)]
    print(f"   largest t of twelve {top:+.2f}; chance of one that large with no edge "
          f"{np.mean(np.array(null) >= top):.0%}")


if __name__ == "__main__":
    if sys.argv[1:] == ["report"]:
        report()
    else:
        for name in sys.argv[2:]:
            scan(name)

"""
research/tape_solver.py — quantities that make a basket, charted as ONE instrument, meet a set of tape conditions.

    python research/tape_solver.py <bars.pkl> <YYYY-MM-DD> [amount] [positions]

The basket is what the Anumaan terminal draws for "3605*NSE:AUTOIETF + 976*NSE:CPSEETF + ...": terminal/engine/data.py
_formula_of and formula.py candle. Its sessions are those every holding traded; each candle is worked out from the
holdings' own four prices, quantity times price, summed; the tapes and the histogram are anumaan.pine's on it.

THE CONDITIONS (owner, 2026-12-30), at the script's thresholds: every ladder rung inside its band · |T| <= 0.5 · close
above its 50-session mean · histogram (10-bar surprise) above zero · forecast risk up more than 0.10 in logs over 10
bars · risk percentile between 33.3 and 66.7.
    The script's percentile needs 500 readings of risk. On a shorter chart its risk tape is grey ("warming"). Here the
    percentile is taken over the readings there are, and the result says so.

THE SEARCH, no random draws. Each condition has a margin: positive when met, scaled so that 1 is comfortably inside.
Two of the six are linear in the quantities, so a linear program first tells whether ANY book can meet each. Then, from
fixed starting books (equal, inverse volatility, each ends of the frontier in green_frontier.py's eight directions, and
the linear program's), money is moved between pairs of holdings: every pair and direction is tried, the best move is
kept, and the step is halved when none helps (pattern search: Hooke & Jeeves 1961; Torczon 1997). It climbs on the sum
of shortfalls, then on the smallest margin, so the book found is one that rounding to whole units does not undo.
"""
from __future__ import annotations

import os
import pickle
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CONDS = ("INSIDE", "FLAT", "MA50", "HIST", "RISING", "NORMAL")
WARM, RN, H, RUNGS, ETA, TAIL, CAP = 252, 500, 10, (5, 10, 20, 40), 0.02, 0.10, 0.10
NEED = WARM + max(RUNGS) + 1                                  # bars for a ladder reading


def _ema(v: np.ndarray, n: int) -> np.ndarray:
    a, out = 2 / (n + 1), np.empty_like(v)
    out[0] = v[0]
    for t in range(1, len(v)):
        out[t] = a * v[t] + (1 - a) * out[t - 1]
    return out


def candles(bars: np.ndarray, U: np.ndarray) -> np.ndarray:
    """bars: 4 x sessions x names. U: books x names, quantities. The baskets' open, high, low, close."""
    o, h, lo, c = (b @ U.T for b in bars)
    return np.stack([o, np.maximum.reduce([o, h, lo, c]), np.minimum.reduce([o, h, lo, c]), c])


def read(k: np.ndarray) -> dict:
    """Every tape of many baskets at their last candle."""
    o, h, lo, c = np.log(k)
    n, m = c.shape
    r2, gap, hl, co = np.diff(c, axis=0) ** 2, o[1:] - c[:-1], (h - lo)[1:], (c - o)[1:]
    gk = gap ** 2 + 0.5 * hl ** 2 - (2 * np.log(2) - 1) * co ** 2
    v = np.where((hl > 0) & (gk > 0), gk, r2)
    vl = _ema(v, 252)
    kk = np.clip(_ema(r2, 252) / vl, 0.5, 2.0)
    sig = np.vstack([np.full((1, m), np.nan), np.sqrt(kk * (0.25 * _ema(v, 5) + 0.40 * _ema(v, 22) + 0.35 * vl))])
    sig[:WARM] = np.nan
    reg = np.ones((n, m), dtype=int)
    for t in range(WARM + RN, n):
        p = (sig[t - RN: t] <= sig[t]).mean(0) * 100
        reg[t] = np.where(p < 100 / 3, 0, np.where(p < 200 / 3, 1, 2))
    back = min(RN, n - 1 - WARM)
    prk = (sig[-1 - back: -1] <= sig[-1]).mean(0) * 100
    T = np.full((n, m), np.nan)
    T[WARM:] = sum((c[WARM:] - c[WARM - j: n - j]) / (sig[WARM:] * np.sqrt(j)) for j in (63, 126, 252)) / 3
    state = np.where(T > 0.5, 2, np.where(T < -0.5, 0, 1))
    z0, col, x = np.log(norm.ppf(1 - TAIL)), np.arange(m), []
    for j in RUNGS:
        by, q = np.zeros((2, 6, m)), np.full((2, n, m), np.nan)
        by[:, :3] = z0
        for t in range(WARM, n):
            if t - j >= WARM:
                u = (c[t] - c[t - j]) / (sig[t - j] * np.sqrt(j))
                e = ETA * (np.stack([u > q[0, t - j], u < -q[1, t - j]]) - TAIL)
                by[:, reg[t - j], col] += e
                by[:, 3 + state[t - j], col] += e
            q[:, t] = np.exp(by[:, reg[t], col] + by[:, 3 + state[t], col])
        x.append(np.where(u >= 0, u / q[0, n - 1 - j], u / q[1, n - 1 - j]))
    x = np.array(x)
    return dict(T=T[-1], rungs=x, ladder=x.mean(0), hist=(c[-1] - c[-1 - H]) / (sig[-1 - H] * np.sqrt(H)), prk=prk,
                ma50=k[3][-1] / k[3][-50:].mean(0) - 1, rmom=np.log(sig[-1] / sig[-1 - H]), readings=back)


def margins(r: dict) -> np.ndarray:
    """Six rows, positive when the condition is met; about 1 is comfortable."""
    return np.stack([(1 - np.abs(r["rungs"]).max(0)) / 0.25, (0.5 - np.abs(r["T"])) / 0.25, r["ma50"] / 0.01,
                     r["hist"] / 0.25, (r["rmom"] - 0.10) / 0.05, (100 / 6 - np.abs(r["prk"] - 50)) / 8])


def merit(m: np.ndarray, need: int = 6) -> np.ndarray:
    """Over the `need` best conditions: shortfalls first; once there are none, the smallest margin, up to 1."""
    m = np.sort(m, axis=0)[6 - need:]
    short = np.minimum(m, 0).sum(0)
    return np.where(short < 0, short, np.minimum(m, 1).min(0))


def possible(bars: np.ndarray, cap: float) -> dict:
    """The most any allowed book can reach on each linear condition, and the books that reach it."""
    c = bars[3] / bars[3][-1]
    a, b = 1 - c[-50:].mean(0), 1 - c[-1 - H]
    n = len(a)
    lim = dict(A_eq=[np.ones(n)], b_eq=[1.0], bounds=[(0, cap)] * n)
    top = {k: -linprog(-v, **lim).fun for k, v in (("MA50", a), ("HIST", b))}
    both = linprog(-np.r_[np.zeros(n), 1.0], A_ub=np.array([np.r_[-a / 0.01, 1], np.r_[-b / 0.01, 1]]), b_ub=[0, 0],
                   A_eq=[np.r_[np.ones(n), 0]], b_eq=[1.0], bounds=[(0, cap)] * n + [(None, None)])
    one = [np.clip(linprog(-v, **lim).x, 0, cap) for v in (a, b)]
    return dict(top=top, both=-both.fun, books=[np.clip(both.x[:n], 0, cap)] + one)


def keep_n(w: np.ndarray, n: int, cap: float) -> np.ndarray:
    import green_books as GB
    w = np.where(w > 1e-9, w, 0.0)
    if (w > 0).sum() > n:
        w[np.argsort(-w, kind="stable")[n:]] = 0.0
    old, GB.CAP = GB.CAP, cap
    try:
        return GB.capped(w[None])[0]
    finally:
        GB.CAP = old


def starts(bars: np.ndarray, n: int, cap: float, lp: list) -> list:
    import green_frontier as GF
    c = pd.DataFrame(bars[3])
    vol = c.pct_change().iloc[-252:].std().to_numpy()
    m, lad, S = GF.inputs(c)
    S = (S + np.eye(len(S)) * 1e-6 * np.trace(S) / len(S)) * 1e4
    m, lad = m / np.abs(m).mean(), lad / np.abs(lad).mean()
    out = [np.ones(len(vol)), 1 / vol, *lp]
    for t in np.arange(8) * np.pi / 4:
        C = GF.frontier(np.cos(t) * m + np.sin(t) * lad, S, cap)
        out += [C[0], C[len(C) // 2], C[-1]]
    return [keep_n(np.asarray(w, dtype=float), n, cap) for w in out]


def climb(bars, w, n, cap, need=6, stop=0.5, steps=(0.04, 0.02, 0.01, 0.005), most=40, wide=7, rate=None):
    """Move money between pairs until nothing helps. Each round first tries a little more of every name, to see which
    are worth taking from and giving to; then the `wide` best of each against each other; then, at the last step size,
    every pair there is before giving up."""
    last = bars[3][-1]

    def tapes(W):
        return merit(margins(read(candles(bars, np.atleast_2d(W) / last))), need)
    rate = rate or tapes                                      # pullback_basket.py climbs on another condition
    best, full = rate(w)[0], len(w) ** 2
    for d in steps:
        for _ in range(most):
            if best >= stop:
                return w, best
            g = rate(w * (1 - d / 4) + np.eye(len(w)) * d / 4)
            give, take = np.flatnonzero(w > 1e-9), np.flatnonzero(w < cap - 1e-9)
            give = give[np.argsort(g[give], kind="stable")]
            take = take[np.argsort(-g[take], kind="stable")]
            for few in (wide, full) if d == steps[-1] else (wide,):
                W = []
                for i in give[:few]:
                    for j in take[:few]:
                        q = min(d, w[i], cap - w[j])
                        if i == j or q <= 1e-9 or (w[j] <= 1e-9 and len(give) - (q >= w[i] - 1e-9) >= n):
                            continue
                        x = w.copy()
                        x[i] -= q
                        x[j] += q
                        W.append(x)
                r = rate(np.array(W)) if W else np.array([-np.inf])
                if r.max() > best + 1e-6:
                    break
            k = int(np.argmax(r))
            if r[k] <= best + 1e-6:
                break
            w, best = np.where(W[k] < 1e-9, 0.0, W[k]), r[k]
    return w, best


def units(w: np.ndarray, price: np.ndarray, amount: float, cap: float) -> np.ndarray:
    """Whole units, the cash left spent one unit at a time on whatever is furthest under its target."""
    goal = amount * w
    u = np.floor(goal / price)
    while True:
        cash = amount - u @ price
        ok = (w > 0) & (price <= cash) & ((u + 1) * price <= cap * amount + price)
        if not ok.any():
            return u
        u[np.argmax(np.where(ok, goal - u * price, -np.inf))] += 1


def panel(data: dict, day, names=None) -> tuple:
    """Sessions common to the names, up to the day, as 4 x sessions x names."""
    names = [t for t in (names or data) if (data[t].index <= day).sum() >= NEED]
    ix = None
    for t in names:
        i = data[t].index[data[t].index <= day]
        ix = i if ix is None else ix.intersection(i)
    return names, ix, np.stack([np.column_stack([data[t].loc[ix, k] for t in names])
                                for k in ("open", "high", "low", "close")])


def solve(data: dict, day, amount: float = 2.5e6, n: int = 30, tries: int = 6) -> dict:
    """The basket for a date: all six conditions if a book can be found, else five, else why there is none."""
    day = pd.Timestamp(day)
    names, ix, bars = panel(data, day)
    if len(names) < 2:
        return dict(day=day, met=0, why="too few funds have the sessions the tapes need")
    cap = max(CAP, 1 / min(n, len(names)))
    p = possible(bars, cap)
    out = dict(day=ix[-1], names=names, top=p["top"], both=p["both"], met=0)
    if max(p["top"].values()) <= 0:
        return dict(out, why="no quantities can put the basket above its 50-day average or its price of 10 sessions "
                             "ago, so two of the six are out of reach")
    S = starts(bars, n, cap, p["books"])
    m0 = margins(read(candles(bars, np.array(S) / bars[3][-1])))
    for need in ((6, 5) if p["both"] > 0 else (5,)):
        for i in np.argsort(-merit(m0, need), kind="stable")[:tries]:
            w, s = climb(bars, S[i], n, cap, need)
            if s < 0:
                continue
            r = finish(data, day, names, w, amount, n, cap, need)
            if r["met"] >= need:
                return dict(out, **r)
    return dict(out, why="the search found no book meeting five of the six")


def finish(data, day, names, w, amount, n, cap, need) -> dict:
    """Whole units, read on the chart those holdings make, which starts with the youngest fund HELD."""
    held = [t for t, x in zip(names, w) if x > 0]
    names, ix, bars = panel(data, day, held)
    w = w[w > 0]
    if merit(margins(read(candles(bars, (w / bars[3][-1])[None]))), need)[0] < 0.2:
        w, _ = climb(bars, w, n, cap, need)
        names, ix, bars = panel(data, day, [t for t, x in zip(names, w) if x > 0])
        w = w[w > 0]
    u = units(w, bars[3][-1], amount, cap)
    r = read(candles(bars, u[None]))
    m = margins(r)[:, 0]
    return dict(met=int((m > 0).sum()), misses=[k for k, x in zip(CONDS, m) if x <= 0], sessions=len(ix),
                units={t: int(q) for t, q in zip(names, u) if q > 0}, value=float(u @ bars[3][-1]),
                readings=int(r["readings"]), reading=dict({k: float(r[k][0]) for k in (
                    "T", "ladder", "hist", "ma50", "rmom", "prk")}, rungs=r["rungs"][:, 0].round(2).tolist()))


def formula(u: dict) -> str:
    return " + ".join(f"{q}*NSE:{t}" for t, q in u.items() if q > 0)


if __name__ == "__main__":
    D = pickle.load(open(sys.argv[1], "rb"))
    a = sys.argv[3:]
    R = solve(D, sys.argv[2], float(a[0]) if a else 2.5e6, int(a[1]) if len(a) > 1 else 30)
    print({k: v for k, v in R.items() if k not in ("units", "names")})
    print(formula(R.get("units", {})))

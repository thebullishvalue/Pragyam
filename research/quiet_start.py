"""
research/quiet_start.py — a quiet instrument starting to move: what comes after the script's six states line up.

THE QUESTION (owner, 2026-12-30): "what if when ladder tape is ladder inside, and trend tape is flat, combo is above
ma50, histogram above zero, momentum rising in outer risk tape, and risk normal in inner risk tape".

PRE-REGISTRATION (committed before any match is set against a return)
══════════════════════════════════════════════════════════════════════════════════
1 · THE SIX, at anumaan.pine's own thresholds, on the 760 closes to the date:
        INSIDE  no rung of the ladder outside its band (l. 450-451)    FLAT    |T| <= 0.5 (l. 368)
        MA50    close above its 50-session mean                        HIST    10-bar surprise above zero
        RISING  log change of forecast risk over 10 bars > 0.10        NORMAL  risk percentile 33.3 to 66.7 (l. 357)
2 · COUNTED FIRST, no returns seen: on 163 sample dates a listed book met all six on 0 % of ETF, NSE and NIFTY dates
    and 5 % of DOW dates; a single name about once a date among 188 NSE stocks. Too rare to be a monthly style, so it
    is tested as a SIGNAL.
3 · THE BOOKS. green_frontier.py's critical line listed trend-heavy books only. Here it is run in eight directions of
    (trend, ladder), 45 degrees apart, weak trend included: every corner and segment midpoint, no draws.
4 · TWO TESTS, two horizons:
        BOOKS   every third session; mean forward return of the matching books minus the equally weighted universe
        NAMES   every session, every name of the universe at that date; mean forward return of the matching names minus
                the equally weighted universe
    over 21 and 63 sessions, all four universes together. Matches bunch in time, so each universe's dates are averaged
    within a calendar quarter first and the t is over universe-quarters. PASS = t ≥ 2.24 (one-sided 5 %, Bonferroni
    over 4), at least 20 universe-quarters, and above zero in at least three of the four universes that have matches.
5 · DESCRIBED, deciding nothing: how often it happens; the same with each condition left out; before costs.
ORDER. states against pragyam_engine.run → noise and planted worlds → commit → run once → record.
EXPECTATION, stated now: no pass. Rising risk with a flat trend is a breakout as often as a breakdown.

CHECKS (before the run). The six states equal pragyam_engine.run's on 147 readings. Four worlds of noise pass nothing
(NAMES +0.55 %, t 1.33); a drift planted after every match is found on NAMES at both horizons.

RESULT (run once 2026-12-30) — NO PASS; every pooled figure is below zero
    Mean forward return over the equally weighted universe, before costs (t over universe-quarters, bar 2.24):
                 21 sessions                     63 sessions                       ETF / NSE / NIFTY / DOW, 21 sessions
        BOOKS    -0.26 % (t -0.95, 51)           -0.50 % (t -0.96, 51)             -0.59 / -3.18 / +0.04 / +0.02
        NAMES    -0.20 % (t -0.74, 191)          -0.61 % (t -1.41, 188)            -0.40 / +0.27 / -0.88 / -0.80
    HOW OFTEN. A listed book met all six on 1.7 % of ETF, 0.2 % of NSE, 1.7 % of NIFTY and 2.0 % of DOW dates (NSE: 2
    books in 745,408 readings); some single name on 4 / 46 / 15 / 8 %.
    ONE LEFT OUT. Eleven of the twelve five-condition versions are at or below zero at both horizons; the exception is
    BOOKS without FLAT, +0.41 % at 63 sessions (t 1.2), itself below zero at 21. Dropping any one does not rescue it.
READING. The six states together mark a rare moment, not a good one. Not a style and not a signal.

Run:   python research/quiet_start.py check | run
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
import green_frontier as GF                 # noqa: E402

ANGLES = np.arange(8) * np.pi / 4
CONDS = ("INSIDE", "FLAT", "MA50", "HIST", "RISING", "NORMAL")


def _ladder_inside(lc, sig, T, reg) -> np.ndarray:
    n, m = lc.shape
    state = np.where(T > 0.5, 2, np.where(T < -0.5, 0, 1))
    z0, col, inside = np.log(GB.norm.ppf(1 - GB.TAIL)), np.arange(m), np.ones(m, dtype=bool)
    for h in GB.RUNGS:
        by, q = np.zeros((2, 6, m)), np.full((2, n, m), np.nan)
        by[:, :3] = z0
        for t in range(GF.WARM, n):
            if t - h >= GF.WARM:
                u = (lc[t] - lc[t - h]) / (sig[t - h] * np.sqrt(h))
                out = np.stack([u > q[0, t - h], u < -q[1, t - h]])
                by[:, reg[t - h], col] += GB.ETA * (out - GB.TAIL)
                by[:, 3 + state[t - h], col] += GB.ETA * (out - GB.TAIL)
            q[:, t] = np.exp(by[:, reg[t], col] + by[:, 3 + state[t], col])
        inside &= ~out.any(0)
    return inside


def match(level: np.ndarray) -> np.ndarray:
    """The six conditions at the last row, one row each. The ladder is only worked out where at least four of the
    other five hold; elsewhere INSIDE reads False, which cannot change a match on six or on any five."""
    lc = np.log(level)
    n, m = lc.shape
    v = np.diff(lc, axis=0) ** 2
    sig = np.vstack([np.full((1, m), np.nan),
                     np.sqrt(0.25 * GB._ema(v, 5) + 0.40 * GB._ema(v, 22) + 0.35 * GB._ema(v, 252))])
    sig[:GF.WARM] = np.nan
    prk, reg = np.full((n, m), np.nan), np.ones((n, m), dtype=int)
    for t in range(GF.WARM + GF.RN, n):
        prk[t] = (sig[t - GF.RN: t] <= sig[t]).mean(0) * 100
        reg[t] = np.where(prk[t] < 100 / 3, 0, np.where(prk[t] < 200 / 3, 1, 2))
    T = np.full((n, m), np.nan)
    T[GF.WARM:] = sum((lc[GF.WARM:] - lc[GF.WARM - j: n - j]) / (sig[GF.WARM:] * np.sqrt(j))
                      for j in (63, 126, 252)) / 3
    c = np.stack([np.zeros(m, dtype=bool), np.abs(T[-1]) <= 0.5, level[-1] > level[-50:].mean(0),
                  lc[-1] > lc[-1 - GF.H], np.log(sig[-1] / sig[-1 - GF.H]) > 0.10,
                  (prk[-1] >= 100 / 3) & (prk[-1] < 200 / 3)])
    k = np.flatnonzero(c.sum(0) >= 4)
    if len(k):
        c[0, k] = _ladder_inside(lc[:, k], sig[:, k], T[:, k], reg[:, k])
    return c


def candidates(win: pd.DataFrame) -> np.ndarray:
    m, lad, S = GF.inputs(win)
    S = S + np.eye(len(S)) * 1e-6 * np.trace(S) / len(S)
    m, lad = m / np.abs(m).mean(), lad / np.abs(lad).mean()
    out = []
    for t in ANGLES:
        C = GF.frontier(np.cos(t) * m + np.sin(t) * lad, S * 1e4, GF.CAP)
        out += [C, (C[1:] + C[:-1]) / 2]
    W = np.vstack(out)
    for i in np.flatnonzero((W > 1e-9).sum(1) > GF.NMAX):
        W[i, np.argsort(-W[i], kind="stable")[GF.NMAX:]] = 0.0
    W[W <= 1e-9] = 0.0
    return np.unique(np.round(GB.capped(W), 10), axis=0)


def clean(win: pd.DataFrame) -> pd.DataFrame:
    win = win.loc[:, win.notna().all() & (win > 0).all()]
    return win.loc[:, win.iloc[-253:].pct_change().var() > 1e-10]


# ══ THE STUDY ═══════════════════════════════════════════════════════════════════════════════════════════════════════
HORIZONS, STEP, BAR = (21, 63), 3, 2.24
RUN = os.path.join(HERE, "quiet_start_run.pkl")
KEYS = ("ALL SIX",) + tuple("without " + c for c in CONDS)


def _job(args):
    """Excess forward return of the matches over the equally weighted universe, for all six and each five."""
    t, win, fwd, books = args
    w = clean(win)
    if w.shape[1] < GB.NMIN:
        return None
    rel, F, rows = (w / w.iloc[-1]).to_numpy(), {}, []
    for h, x in fwd.items():
        F[h] = None if x is None else x.reindex(w.columns).fillna(0.0).to_numpy()
    for kind, W in (("NAMES", np.eye(w.shape[1])),) + ((("BOOKS", candidates(w)),) if books else ()):
        c = match(rel @ W.T)
        for j, k in enumerate(KEYS):
            hit = c.all(0) if j == 0 else np.delete(c, j - 1, 0).all(0)
            rows.append(dict(t=t, kind=kind, key=k, hits=int(hit.sum()), of=len(hit), **{
                f"x{h}": (W[hit] @ F[h]).mean() - F[h].mean() if hit.any() and F[h] is not None else np.nan
                for h in HORIZONS}))
    return rows


def scan(u: str, D: dict, member, pool) -> pd.DataFrame:
    px, ms, jobs = D["px"], sorted(D["books"]), []
    now = None
    for i in range(px.index.get_loc(ms[0]), len(px)):
        if px.index[i] in D["books"]:
            now = [c for c in member(px.index[i]) if c in px.columns]
        if i + 1 < GF.PANEL:
            continue
        win = px.iloc[i + 1 - GF.PANEL: i + 1][now]
        jobs.append((px.index[i], win, {h: (px.iloc[i + h][now] / px.iloc[i][now] - 1) if i + h < len(px) else None
                                        for h in HORIZONS}, i % STEP == 0))
    got = [r for x in pool.imap(_job, jobs, chunksize=8) if x is not None for r in x]
    return pd.DataFrame(got).assign(u=u)


def quarter_t(d: pd.DataFrame, col: str) -> tuple:
    d = d[d[col].notna()]
    q = d.groupby([d["u"], d["t"].dt.to_period("Q")])[col].mean()
    t = q.mean() / q.std(ddof=1) * len(q) ** 0.5 if len(q) > 2 else np.nan
    return q.mean() * 100, t, len(q), d.groupby("u")[col].mean() * 100


def verdict(A: pd.DataFrame, show: bool = True) -> list:
    won = []
    for kind in ("BOOKS", "NAMES"):
        for h in HORIZONS:
            m, t, n, by = quarter_t(A[(A["kind"] == kind) & (A["key"] == "ALL SIX")], f"x{h}")
            ok = t >= BAR and n >= 20 and (by > 0).sum() >= min(3, len(by))
            won += [(kind, h)] if ok else []
            if show:
                print(f"   {kind} {h} sessions: {m:+.2f}% over Equal Weight, t {t:+.2f} on {n} universe-quarters · "
                      + " ".join(f"{u} {x:+.2f}" for u, x in by.items()) + f" · {'PASS' if ok else 'no'}")
    return won


def _world(seed: int, lift: float) -> dict:
    px = GB._world(np.random.default_rng(seed), False, n=30, days=1500)
    if lift:                                                 # a name that matches drifts up for 21 sessions
        a, r = px.to_numpy().copy(), None
        for i in range(GF.PANEL, len(a) - 22):
            hit = match(a[i + 1 - GF.PANEL: i + 1]).all(0)
            r = np.exp(np.cumsum(np.full(21, lift / 21)))[:, None] ** hit
            a[i + 1: i + 22] *= r
            a[i + 22:] *= r[-1]
        px = pd.DataFrame(a, px.index, px.columns)
    ms = pd.Series(px.index, px.index).groupby([px.index.year, px.index.month]).first()
    return dict(px=px, books={a: None for a in ms})


def check() -> None:
    import pragyam_engine as PE
    px, bad, k = pickle.load(open(os.path.join(HERE, "regime_select2_ETF.pkl"), "rb"))["px"], 0, 0
    px = px.iloc[-1700:].ffill().dropna(axis=1)
    for e in (800, 950, 1100, 1250, 1400, 1550, 1699):
        w = px.iloc[e - GF.PANEL + 1: e + 1]
        c = match(w.to_numpy())
        for j in range(w.shape[1]):
            x = w.iloc[:, j].to_numpy()
            R = PE.run(pd.DataFrame({q: x for q in ("open", "high", "low", "close")}))
            r, up = R.iloc[-1], np.log(R["sig"].iloc[-1] / R["sig"].iloc[-11])
            ref = [r["ladUp"] == 0 and r["ladDn"] == 0, r["trs"] == 1, x[-1] > x[-50:].mean(), r["u"] > 0, up > 0.10,
                   r["reg"] == 1]
            mine = list(c[:, j])
            if sum(ref[1:]) < 4:
                ref[0] = mine[0]
            bad, k = bad + (ref != mine), k + 1
    print(f"states against pragyam_engine.run: {bad} of {k} names differ")
    with Pool(4) as pool:
        for lift in (0.0, 0.04):
            A = pd.concat([scan(f"W{s}", _world(s, lift), lambda a: [f"S{i:02d}" for i in range(30)], pool)
                           for s in range(4)])
            print(f"planted {lift:.0%}: passes {verdict(A, show=False)} · NAMES 21 sessions "
                  "{:+.2f}% t {:+.2f} on {} quarters".format(*quarter_t(
                      A[(A.kind == "NAMES") & (A.key == "ALL SIX")], "x21")[:3]), flush=True)


def run() -> None:
    out = []
    with Pool(4) as pool:
        for u in GB.COST:
            D = pickle.load(open(os.path.join(HERE, f"regime_select2_{u}.pkl"), "rb"))
            out.append(scan(u, D, GB.members(u, D), pool))
            for kind, g in out[-1][out[-1]["key"] == "ALL SIX"].groupby("kind"):
                print(f"{u} {kind}: {len(g)} dates scanned, a match on {(g['hits'] > 0).mean():.1%}; "
                      f"{g['hits'].sum()} matches in {g['of'].sum()} readings", flush=True)
    A = pd.concat(out)
    pickle.dump(A, open(RUN, "wb"))
    print("\nPASSED:", verdict(A) or "none")
    print("\nLEFT OUT ONE AT A TIME (described)")
    for kind in ("BOOKS", "NAMES"):
        for k in KEYS:
            g = A[(A["kind"] == kind) & (A["key"] == k)]
            print(f"   {kind} {k:16s} dates with a match {(g['hits'] > 0).mean():6.1%} · " + " · ".join(
                "{}s {:+.2f}% t {:+.2f} ({})".format(h, *quarter_t(g, f"x{h}")[:3]) for h in HORIZONS))


if __name__ == "__main__":
    {"check": check, "run": run}[sys.argv[1]]()

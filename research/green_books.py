"""
research/green_books.py — search a universe's combinations for a book whose OWN trend and ladder tapes are green.

THE QUESTION (owner, 2026-12-30): "can we make a style, wherein, the system runs a permutation combination on selected
universe with provided amount and curate portfolio ... wherein when portfolio is curated its trend tape should be green
and ladder tape should be green as well (tapes from anumaan.pine)".

PRE-REGISTRATION (committed before any green book is set against a return)
══════════════════════════════════════════════════════════════════════════════════
WHAT IS ALREADY KNOWN. Single names: the greenest names by daily and rung count lagged (daily_count.py,
count_pulse.py); weighting by the trend tape on washouts trailed EW, ERC and HRP (trend_weight_deploy.py); the weakest
trend led after washouts (tape_atlas2.py). Never tested: the tapes of the BOOK as one instrument, and a search for it.

1 · THE BOOK AS ONE INSTRUMENT. Its units are fixed at the curation close and its value drawn back over the last 400
    sessions (the app's panel): the chart a reader gets by plotting the basket. On that line, closes only:
        TREND   T (anumaan.pine l. 367)      green when T > +0.5, the script's uptrend (l. 368)
        LADDER  ladX (l. 452), its four rungs' widths learned along the line   green when ladX >= 0 (l. 1349)
    GREEN = both.
2 · THE SEARCH. The combinations cannot be listed (2^21 to 200-choose-30, before weights), so 3,000 books a date are
    drawn: 10 to N names (N = 30, or all if fewer), 10 % cap; half equally weighted, half with random weights. Names
    need the 400 sessions. The seed is the date.
3 · WHICH GREEN BOOK. Many are green on most dates and "green" does not choose, so five rules, fixed now:
        AVG     the mean of all green books: what an unguided pick earns before its luck
        STRONG  the greenest: highest T + ladX
        CALM    the lowest volatility over 252 sessions
        SHARPE  the highest return over volatility over 252 sessions
        NEAR    the most evenly spread: smallest sum of squared weights, then highest T + ladX
    and the other reading of the request, sixth:
        NAMES   equal weight in the names whose own two tapes are green, N highest T
    No green book (or name) on a date: Equal Weight, since a style must return a book. Cash instead is reported only.
4 · UNIVERSES — regime_select2.py's: ETF (21 index sleeves), NSE (200 most traded of each date, delisted names
    included), NIFTY and DOW (today's members, so survivors: they flatter whatever has already risen). Costs 10/10/10/3
    bp; first session of each month; books of the four live styles from the same file.
5 · TEST A, DOES GREEN MATTER. At each date, the mean forward return of green books minus that of the books that are
    not, over 21, 63 and 252 sessions, on dates with at least 30 of each. Newey-West t with the overlap.
6 · TEST B, THE STYLE. Net monthly returns. PASS = CAGR above the best of the four live styles on all four universes and
    a t of the average monthly excess ≥ 2.39 (one-sided 5 %, Bonferroni over 6). Also shown: against Equal Weight and
    against ALL, the mean of every drawn book, green or not.
7 · ORDER: the tapes against pragyam_engine.run → synthetic worlds (noise must not pass; planted lasting trends must
    be found) → commit → run once → record.

EXPECTATION, stated now: no pass. Test A near zero or slightly negative at 21 sessions; CALM lower in volatility.

SYNTHETIC CHECK (2026-12-30, before the run; three sets of four invented universes each). The tapes equal
pragyam_engine.run on 30 books to 1e-15. Noise: no rule passed in any set, green minus the rest −0.01 % at 63 sessions.
Planted year-long drifts: every rule passed in every set, green ahead in 12 universes of 12.

RESULT (run once 2026-12-30) — NO RULE PASSES (bar t 2.39)
    %/yr over the best live style     ETF     NSE   NIFTY     DOW      t   t against EW   t against ALL
        AVG                         -1.32   -1.77   -2.27   -0.88  -1.06          -0.78           -1.37
        STRONG                      -1.87   -1.56   -0.87   -0.36  -0.60          +0.49           +0.26
        CALM                        -1.68   -3.94   -3.81   -2.49  -1.35          -1.22           -1.43
        SHARPE                      -1.87   -0.36   -2.47   -0.83  -0.64          +0.07           -0.10
        NEAR                        -1.58   -3.43   -2.84   -0.71  -1.19          -1.06           -1.56
        NAMES                       -1.87   -0.30   -8.22   -3.60  -1.53          -1.63           -1.85
    All 24 cells are below the best live style. On the ETF book all six are below Equal Weight too (13.47 %; the six
    12.42-12.97), at 1 to 6 times the book a year in turnover against 0.24.
    TEST A, green minus the rest of the same date: ETF +0.06 / +0.07 / +0.10 % over 21 / 63 / 252 sessions (t 0.74,
    0.35, 0.34); NSE +0.22 / +0.55 / +0.86 (2.29, 1.96, 1.71); NIFTY +0.05 / +0.09 / +0.57 (0.71, 0.68, 1.66); DOW
    -0.01 / -0.12 / +0.50 (-0.20, -1.23, 1.61). Nothing before costs but a little on NSE stocks, where turnover of 4.5
    to 10 times the book a year costs more than it gives.
    HOW OFTEN THERE IS ONE. No green book among 3,000 on 31 % of ETF dates (NSE 19, NIFTY 15, DOW 21), and every book
    green on 19 % (0, 9, 8). Books of one universe share its trend: the colour is mostly the market's, not the choice.
    ON 1 DEC 2026, ETF: 5 of 3,000. Cash until green, instead of Equal Weight: the ETF book's five search rules fall
    to 6.9-7.2 % a year, drawdowns -16 to -21 against -28.

AFTER THE RUN (owner's question; description, decides nothing). "None among 3,000 random draws" is not "none". On the
    ETF book's 55 such dates a directed search (climbing on the weaker of the two tapes, same 10-name and 10 % limits)
    found a green book on 17; on 38 of 177 dates (21 %) it found none either, with a median of 1 sleeve in 21 green on
    its own. The 17 found books made +0.07 % over the average of all sleeves in the next 21 sessions (t 0.17). Where
    any random draw was green, the median count was 2,690 of 3,000.

READING. The search works and finds green books when the market is up; they do not go on to earn more than the books it
turned down. Do not ship it as a style expected to earn more. EW's 5.41 % on NSE is this window (from 2018-03, the
small-cap fall); the monthly series equals regime_select2.py's to the last digit.

Run:   python research/green_books.py check | synthetic | run
"""
from __future__ import annotations

import os
import pickle
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import norm

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

COST = {"ETF": 10.0, "NSE": 10.0, "NIFTY": 10.0, "DOW": 3.0}
RULES = ("AVG", "STRONG", "CALM", "SHARPE", "NEAR", "NAMES")
LIVE = ("EW", "ERC", "HRP", "REVERSAL")
PANEL, DRAWS, NMAX, NMIN, CAP = 400, 3000, 30, 10, 0.10
WARM, RUNGS, ETA, TAIL = 252, (5, 10, 20, 40), 0.02, 0.10
HORIZONS = (21, 63, 252)
T_BAR = float(norm.ppf(1 - 0.05 / len(RULES)))
RUN = os.path.join(HERE, "green_books_run.pkl")


# ══ THE TAPES, for many lines at once ═══════════════════════════════════════════════════════════════════════════════
def _ema(v: np.ndarray, n: int) -> np.ndarray:
    a, out = 2 / (n + 1), np.empty_like(v)
    out[0] = v[0]
    for t in range(1, len(v)):
        out[t] = a * v[t] + (1 - a) * out[t - 1]
    return out


def tapes(level: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(T, ladX) at the last row of each column. Fewer than 752 bars, so the script's risk regime is still its middle
    one throughout; the widths learn by trend state alone, as the script does on a chart this long."""
    lc = np.log(level)
    n, m = lc.shape
    v = np.diff(lc, axis=0) ** 2
    s = np.sqrt(0.25 * _ema(v, 5) + 0.40 * _ema(v, 22) + 0.35 * _ema(v, 252))
    sig = np.vstack([np.full((1, m), np.nan), s])
    sig[:WARM] = np.nan
    T = np.full((n, m), np.nan)
    T[WARM:] = sum((lc[WARM:] - lc[WARM - j: n - j]) / (sig[WARM:] * np.sqrt(j)) for j in (63, 126, 252)) / 3
    state = np.where(T > 0.5, 2, np.where(T < -0.5, 0, 1))
    z0, col = np.log(norm.ppf(1 - TAIL)), np.arange(m)
    x = []
    for h in RUNGS:
        base, by = np.full((2, m), z0), np.zeros((2, 3, m))
        q = np.full((2, n, m), np.nan)
        for t in range(WARM, n):
            if t - h >= WARM:
                u = (lc[t] - lc[t - h]) / (sig[t - h] * np.sqrt(h))
                miss = np.stack([u > q[0, t - h], u < -q[1, t - h]])
                e = ETA * (miss - TAIL)
                base += e
                by[:, state[t - h], col] += e
            q[:, t] = np.exp(base + by[:, state[t], col])
        x.append(np.where(u >= 0, u / q[0, n - 1 - h], u / q[1, n - 1 - h]))
    return T[-1], np.mean(x, axis=0)


# ══ THE SEARCH ══════════════════════════════════════════════════════════════════════════════════════════════════════
def capped(W: np.ndarray) -> np.ndarray:
    """nco._apply_cap by row, over each row's own names."""
    on, W = W > 0, W / W.sum(1, keepdims=True)
    W = np.minimum(W, CAP)
    for _ in range(50):
        room = np.where(on, CAP - W, 0.0)
        W = np.minimum(W + (1 - W.sum(1, keepdims=True)) * room / np.maximum(room.sum(1, keepdims=True), 1e-12), CAP)
    return W / W.sum(1, keepdims=True)


def draw(n: int, rng, draws: int = DRAWS) -> np.ndarray:
    k = rng.integers(NMIN, min(NMAX, n) + 1, draws)
    rank = rng.random((draws, n)).argsort(1).argsort(1)
    raw = np.where(np.arange(draws)[:, None] % 2 == 0, 1.0, rng.exponential(size=(draws, n)) + 1e-6)
    return capped(np.where(rank < k[:, None], raw, 0.0))


def curate(win: pd.DataFrame, seed: int) -> dict | None:
    """The drawn books of one date and the book of each rule, from the 400 closes to it."""
    win = win.loc[:, win.notna().all() & (win > 0).all()]
    win = win.loc[:, win.pct_change().var() > 1e-10]
    n = win.shape[1]
    if n < NMIN:
        return None
    rel = (win / win.iloc[-1]).to_numpy(dtype=float)
    W = draw(n, np.random.default_rng(seed))
    line = rel @ W.T
    T, L = tapes(line)
    green = (T > 0.5) & (L >= 0)
    r = np.diff(np.log(line[-253:]), axis=0)
    vol, gain = r.std(0, ddof=1), r.mean(0)
    Tn, Ln = tapes(rel)
    ok = np.flatnonzero((Tn > 0.5) & (Ln >= 0))
    ok = ok[np.argsort(-Tn[ok], kind="stable")][:NMAX]
    out = dict(names=win.columns, W=W, T=T, L=L, green=green, books={})
    if green.any():
        g = np.flatnonzero(green)
        h = np.round((W[g] ** 2).sum(1), 6)
        pick = {"STRONG": g[np.argmax(T[g] + L[g])], "CALM": g[np.argmin(vol[g])],
                "SHARPE": g[np.argmax(gain[g] / vol[g])], "NEAR": g[np.lexsort((-(T[g] + L[g]), h))[0]]}
        out["books"] = {k: pd.Series(W[i], win.columns) for k, i in pick.items()}
        out["books"]["AVG"] = pd.Series(W[g].mean(0), win.columns)
    if len(ok):
        out["books"]["NAMES"] = pd.Series(1.0 / len(ok), win.columns[ok])
    out["books"] = {k: w[w > 0] for k, w in out["books"].items()}
    return out


def _job(args):
    a, win, fwd, live = args
    c = curate(win, int(a.strftime("%Y%m%d")))
    if c is None:
        return a, None
    F = {h: c["W"] @ x.reindex(c["names"]).fillna(0.0).to_numpy() for h, x in fwd.items() if x is not None}
    g = c["green"]
    A = {h: (f[g].mean() - f[~g].mean()) if min(g.sum(), (~g).sum()) >= 30 else np.nan for h, f in F.items()}
    own = {}
    for k, w in live.items():
        w = w[w.index.isin(c["names"])]
        t, lad = tapes((win[w.index] / win[w.index].iloc[-1]).to_numpy() @ (w / w.sum()).to_numpy()[:, None])
        own[k] = bool(t[0] > 0.5 and lad[0] >= 0)
    books = dict(c["books"], ALL=pd.Series(c["W"].mean(0), c["names"]))
    return a, dict(books=books, A=A, share=float(g.mean()), own=own,
                   trend=float((c["T"] > 0.5).mean()), ladder=float((c["L"] >= 0).mean()))


def study(D: dict, member, pool) -> dict:
    px, ms, jobs = D["px"], sorted(D["books"]), []
    pos = {t: i for i, t in enumerate(px.index)}
    for a in ms:
        i = pos[a]
        if i + 1 < PANEL:
            continue
        win = px.iloc[i + 1 - PANEL: i + 1]
        win = win[[c for c in member(a) if c in win.columns]]
        fwd = {h: (px.iloc[i + h][win.columns] / px.iloc[i][win.columns] - 1) if i + h < len(px) else None
               for h in HORIZONS}
        jobs.append((a, win, fwd, D["books"][a]))
    got = {a: r for a, r in pool.imap(_job, jobs, chunksize=2) if r is not None}
    first = min(got)
    return {a: got[a] for a in ms if a >= first and a in got}


# ══ SCORING ═════════════════════════════════════════════════════════════════════════════════════════════════════════
def nw_t(x, lag: int) -> float:
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    e = x - x.mean()
    v = e @ e / len(e) + sum(2 * (1 - j / (lag + 1)) * (e[j:] @ e[:-j]) / len(e) for j in range(1, lag + 1))
    return float(x.mean() / np.sqrt(max(v, 1e-18) / len(e)))


def path(px, books: dict, ms: list, cost: float) -> tuple[pd.Series, float]:
    """Net monthly returns and turnover a year. An empty book is cash."""
    drift, out, turn = pd.Series(dtype=float), {}, 0.0
    for a, b in zip(ms[:-1], ms[1:]):
        w = books[a]
        r = (px.loc[b, w.index] / px.loc[a, w.index] - 1).fillna(0.0)
        t = float(w.sub(drift, fill_value=0.0).abs().sum())
        out[a] = float((w * r).sum()) - t * cost / 1e4
        turn += t / 2
        g = w * (1 + r)
        drift = g / g.sum() if len(g) else g
    return pd.Series(out), turn / (len(out) / 12)


def score(px, S: dict, live: dict, cost: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    ms, R, TO = list(S), {}, {}
    for k in LIVE:
        R[k], TO[k] = path(px, {a: live[a][k] for a in ms}, ms, cost)
    R["ALL"], TO["ALL"] = path(px, {a: S[a]["books"]["ALL"] for a in ms}, ms, cost)
    for k in RULES:
        R[k], TO[k] = path(px, {a: S[a]["books"].get(k, live[a]["EW"]) for a in ms}, ms, cost)
        c = {a: S[a]["books"].get(k, pd.Series(dtype=float)) for a in ms}
        R[k + "/cash"], TO[k + "/cash"] = path(px, c, ms, cost)
    R = pd.DataFrame(R)
    nav = (1 + R).cumprod()
    tab = pd.DataFrame({"CAGR": (nav.iloc[-1] ** (12 / len(R)) - 1) * 100, "vol": R.std() * 12 ** 0.5 * 100,
                        "Sharpe": R.mean() / R.std() * 12 ** 0.5,
                        "maxDD": (nav / nav.cummax().clip(lower=1) - 1).min() * 100, "turn/yr": pd.Series(TO)})
    return R, tab


def verdict(res: dict, show: bool = True) -> list:
    passed = []
    if show:
        print(f"\nTEST B — every universe above the best live style, t ≥ {T_BAR:.2f}")
    for k in RULES:
        ex, lift, ew, al = [], [], [], []
        for R, tab in res.values():
            best = tab.loc[list(LIVE), "CAGR"].idxmax()
            ex.append(R[k] - R[best])
            ew.append(R[k] - R["EW"])
            al.append(R[k] - R["ALL"])
            lift.append(tab.loc[k, "CAGR"] - tab.loc[best, "CAGR"])
        t, t2, t3 = (nw_t(pd.concat(q, axis=1).mean(axis=1), 3) for q in (ex, ew, al))
        good = min(lift) > 0 and t >= T_BAR
        passed += [k] if good else []
        if show:
            print(f"   {k:7s} over the best: " + " ".join(f"{u} {x:+6.2f}" for u, x in zip(res, lift))
                  + f" · t {t:+.2f} · against EW t {t2:+.2f} · against ALL t {t3:+.2f} · {'PASS' if good else 'no'}")
    return passed


# ══ COMMANDS ════════════════════════════════════════════════════════════════════════════════════════════════════════
def check() -> None:
    import pragyam_engine as PE
    D = pickle.load(open(os.path.join(HERE, "regime_select2_ETF.pkl"), "rb"))
    px, rng, worst = D["px"].iloc[-1500:].ffill().dropna(axis=1), np.random.default_rng(1), 0.0
    for e in (420, 700, 900, 1100, 1300, 1499):
        w = px.iloc[e - PANEL + 1: e + 1]
        W = draw(w.shape[1], rng, 5)
        line = (w / w.iloc[-1]).to_numpy() @ W.T
        T, L = tapes(line)
        for j in range(5):
            x = line[:, j]
            r = PE.run(pd.DataFrame({k: x for k in ("open", "high", "low", "close")})).iloc[-1]
            worst = max(worst, abs(r["T"] - T[j]), abs(r["ladX"] - L[j]))
    W = draw(60, rng, 2000)
    print(f"tapes against pragyam_engine.run on 30 books: largest gap {worst:.1e} · weights: max {W.max():.4f}, "
          f"sum {W.sum(1).min():.6f}-{W.sum(1).max():.6f}, names {(W > 0).sum(1).min()}-{(W > 0).sum(1).max()}")


def _world(rng, planted: bool, n=30, days=2400):
    """Names with a common factor; planted: each has its own drift that lasts about a year."""
    f = rng.normal(0.0004, 0.009, days)
    d = np.zeros((days, n))
    if planted:
        for t in range(1, days):
            d[t] = 0.996 * d[t - 1] + rng.normal(0, 0.00012, n)
    r = f[:, None] + d + rng.normal(0, 0.012, (days, n))
    ix = pd.bdate_range("2015-01-01", periods=days)
    return pd.DataFrame(np.exp(np.cumsum(r, 0)) * 100, index=ix, columns=[f"S{i:02d}" for i in range(n)])


def synthetic() -> None:
    import nco
    import style_blends as sb
    global DRAWS
    with Pool(4) as pool:
        for planted in (False, True):
            hits, As = [], []
            for w in range(3):
                res = {}
                for u in range(4):
                    px = _world(np.random.default_rng(100 * w + u + 7000 * planted), planted)
                    ms = [a for a in pd.Series(px.index, px.index).groupby([px.index.year, px.index.month]).first()]
                    ew = pd.Series(1 / 30, px.columns)
                    live = {}
                    for a in ms:
                        v = 1 / px.loc[:a].iloc[-252:].pct_change().std().fillna(1.0).clip(lower=1e-4)
                        z = nco.trend_reversal_weights(nco.anumaan_trend(px.loc[:a].iloc[-PANEL:]))
                        rv = sb.cut(z.sort_values(ascending=False), None) if z.sum() > 0 else ew
                        live[a] = {"EW": ew, "ERC": v / v.sum(), "HRP": v / v.sum(), "REVERSAL": rv}
                    S = study(dict(px=px, books=live), lambda a: list(px.columns), pool)
                    res[u] = score(px, S, live, 10.0)
                    As.append(np.nanmean([s["A"].get(63, np.nan) for s in S.values()]) * 100)
                hits.append(verdict(res, show=False))
            print("planted" if planted else "noise  ", "passes per world:", hits,
                  f"· green minus the rest, 63 sessions: mean {np.mean(As):+.2f}%, above 0 in "
                  f"{sum(x > 0 for x in As)} of {len(As)}", flush=True)


def members(u: str, D: dict):
    if u != "NSE":
        return lambda a: list(D["px"].columns)
    import washout_hunt3_checks as C3
    V = C3.matrices_clean()
    cal = V["level"].index

    def m(a):
        i = cal.get_loc(a)
        win = slice(i - 251, i + 1)
        med = V["value"].iloc[win].median().where(V["level"].iloc[win].notna().mean() >= 0.95).dropna()
        return list(med.sort_values(ascending=False, kind="stable").index[:200])
    return m


def run() -> None:
    res, keep = {}, {}
    with Pool(4) as pool:
        for u, cost in COST.items():
            D = pickle.load(open(os.path.join(HERE, f"regime_select2_{u}.pkl"), "rb"))
            S = study(D, members(u, D), pool)
            res[u] = score(D["px"], S, D["books"], cost)
            keep[u] = S
            sh = pd.Series({a: s["share"] for a, s in S.items()})
            own = pd.DataFrame({a: s["own"] for a, s in S.items()}).T.astype(float)
            print(f"\n{u} · {len(S)} months {min(S):%Y-%m} → {max(S):%Y-%m} · share of drawn books green: mean "
                  f"{sh.mean():.0%}, all of them on {(sh == 1).mean():.0%} of dates, none on {(sh == 0).mean():.0%} · "
                  f"trend {np.mean([s['trend'] for s in S.values()]):.0%}, ladder "
                  f"{np.mean([s['ladder'] for s in S.values()]):.0%} · live books already green: "
                  + " ".join(f"{k} {own[k].mean():.0%}" for k in LIVE))
            print("   TEST A green minus the rest: " + " · ".join(
                f"{h} sessions {np.nanmean(x) * 100:+.2f}% (t {nw_t(x, max(1, h // 21)):+.2f}, "
                f"{int(np.isfinite(x).sum())} dates)" for h in HORIZONS
                for x in [np.array([s["A"].get(h, np.nan) for s in S.values()], dtype=float)]))
            print(res[u][1].round(2).to_string())
    print("\nPASSED:", verdict(res) or "none")
    pickle.dump(dict(res=res, S=keep), open(RUN, "wb"))


if __name__ == "__main__":
    {"check": check, "synthetic": synthetic, "run": run}[sys.argv[1]]()

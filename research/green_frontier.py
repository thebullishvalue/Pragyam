"""
research/green_frontier.py — a green-tape book from the efficient frontier, chosen by the risk tapes and the histogram.

THE REQUEST (owner, 2026-12-30): "curate a literature backed system on this idea, like first the engine to curate
combos for computing tapes, and then second layer to find the strongest combo out of it using the risk tapes from
anumaan.pine and a flip on positive from negative in histogram. totally literature based system no random draws".

PRE-REGISTRATION (committed before any book of this system is set against a return)
══════════════════════════════════════════════════════════════════════════════════
KNOWN BEFORE. green_books.py, same universes and months: random green books trailed the best live style everywhere, and
green books earned about what the rest did. This system proposes and chooses its books differently; the data are the
same, so a pass here would be a second look at them.

LAYER 1 · THE COMBINATIONS, no draws.
    The trend tape of a book with weights w is, to first order, m'w / sqrt(w'Sw): m_i the mean of name i's 63-, 126-
    and 252-session moves each over the root of its length, S the script's own 5/22/252 blend applied to the names'
    return products. The books with the most trend for each level of risk are therefore a Markowitz frontier, and the
    highest trend tape of all lies on it. The ladder is a second such goal, l from the 5-, 10-, 20- and 40-session
    moves. Trend, ladder and risk make a three-goal frontier. For each tilt in {0, 1/4, 1/2, 3/4, 1} between m and l
    the whole frontier is listed by the critical line: every corner book and the midpoint of every segment, long only,
    10 % cap. Books over N = 30 names keep the 30 heaviest. Deterministic: the same prices give the same list.
        Markowitz 1952/1956; Bailey & Lopez de Prado 2013 (critical line, bounds); Hirschberger, Steuer, Utz, Wimmer &
        Qi 2013 (three goals); Keller, Butler & Kipnis 2015 (momentum in a capped long-only critical line on ETFs).
    Each listed book is then read exactly, as one instrument with fixed units (green_books.py section 1), on the
    script's tapes over 760 sessions, what the risk percentile needs. GREEN = T > +0.5 and ladX >= 0.
LAYER 2 · THE STRONGEST GREEN BOOK. Three confirmations, all at the script's own thresholds:
        RISK      the risk tape is not stressed: percentile under 66.7 (l. 357)
        MOMENTUM  forecast risk is not rising: log change over 10 bars <= +0.10 (l. 362)
        FLIP      the histogram (10-bar surprise) is at or above zero and was below it within the last 10 sessions
    The book meeting the most is held; ties go to the highest T + ladX, the slow and the fast reading together.
        Moreira & Muir 2017 (less risk when variance is high), with Cederburg, O'Doherty, Wang & Yan 2020 against it
        out of sample, except for momentum; Goulding, Harvey & Mazzoleni 2023 (slow and fast trend: a dip inside an
        uptrend is a "correction", and speeds blended beat the average of either). They study a market or factor over
        time. None tests this selection rule, so the literature backs the parts and this run tests the whole.
    No green book: Equal Weight. Cash instead is reported only.

TEST. green_books.py's universes, months, costs and live books, from the first month with 760 sessions. ONE system,
    two hurdles: RETURN  CAGR above the best live style on all four universes, t of the average excess ≥ 1.96
                 SHARPE  Sharpe above the best live Sharpe on all four, t of the volatility-matched excess ≥ 1.96
    (one-sided 5 %, Bonferroni over 2). Described, deciding nothing: LAYER1 (green, highest T + ladX, no layer 2),
    cash instead of Equal Weight, and among green books of one date those with a confirmation against those without.
ORDER. tapes and frontier checked → synthetic worlds → commit → run once → record.
EXPECTATION, stated now: no pass on RETURN; SHARPE likelier, and not on all four.

CHECKS (2026-12-30, before the run). Tapes equal pragyam_engine.run to 1e-15; the critical line equals SLSQP at 28
points (variance within 1e-12); the exact trend tape and m'w/sqrt(w'Sw) correlate 0.99. Synthetic, three sets of three
universes: noise passes nothing (SYSTEM −2.4 %/yr against Equal Weight, its trading cost); planted year-long drifts
pass both hurdles in all three sets.

RESULT (run once 2026-12-30) — NO PASS on either hurdle (bar t 1.96)
                    CAGR: EW    ERC    HRP  REVERSAL  SYSTEM  LAYER1 | Sharpe: best live  SYSTEM | turnover a year
        ETF         14.88  15.06  14.40  15.10     14.01   14.04 |         1.15 (ERC)  1.01  |  3.9
        NSE         11.89   9.29  12.26  16.32     16.31   15.32 |         0.81 (HRP)  0.87  |  8.0
        NIFTY       20.15  19.84  19.78  19.76     18.31   18.14 |         1.29 (HRP)  1.08  |  6.2
        DOW         18.18  16.96  15.79  18.00     18.04   18.14 |         1.20 (EW)   1.20  |  5.3
    Over the best live style: RETURN −1.09 / −0.00 / −1.84 / −0.15, t +0.16; SHARPE −0.15 / +0.06 / −0.21 / −0.00,
    t −0.22.
    LAYER 1 does its job: a green book on 79 / 100 / 97 / 93 % of dates from 234-797 listed books. On 1 Dec 2026 the
    ETF list held 114 green of 298, where 3,000 random draws held 5.
    LAYER 2 adds nothing measurable: SYSTEM minus LAYER1 −0.03 / +0.99 / +0.17 / −0.10 %/yr (t −0.09 to +0.32). Among
    green books of one date none of the three confirmations led on all four universes; the flip's 21-session gaps are
    −0.14 / +0.20 / +0.01 / +0.14 % (|t| ≤ 1.1), and on NSE the calmer green books did worse (−0.99 %, t −2.5).

AFTER THE RUN (description). NSE is the one encouraging universe, and it is not proven: over EW t 0.57, over Trend
    Reversal −0.22; the lead over EW is −0.8 %/yr in the first half and +9.8 in the second, and 2024 alone is 33.7 %
    against 6.1. At 20 bp instead of 10 it earns 14.5 % (Trend Reversal 15.2), at 30 bp 12.7. ETF and NIFTY led EW in
    the first half (+0.5, +4.6) and trailed it in the second (−2.4, −7.9).
    THE APP. The risk percentile needs 753 sessions; 11 of the 30 live ETFs have 760, 27 have 400. A live version
    would have to read the percentile on the bars there are.

READING. A sound way to build a green-tape book, not one that beats the live styles.

Run:   python research/green_frontier.py check | synthetic | run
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

PANEL, RN, WARM, H, CAP, NMAX = 760, 500, 252, 10, 0.10, 30
TILTS = (0.0, 0.25, 0.5, 0.75, 1.0)
CHECKS = ("RISK", "MOMENTUM", "FLIP")
HORIZONS = (21, 63)
T_BAR = 1.96
RUN = os.path.join(HERE, "green_frontier_run.pkl")


# ══ THE TAPES ═══════════════════════════════════════════════════════════════════════════════════════════════════════
def tapes(level: np.ndarray) -> dict:
    """Every tape at the last row of each column, and the histogram over the last H + 1 rows."""
    lc = np.log(level)
    n, m = lc.shape
    v = np.diff(lc, axis=0) ** 2
    sig = np.vstack([np.full((1, m), np.nan),
                     np.sqrt(0.25 * GB._ema(v, 5) + 0.40 * GB._ema(v, 22) + 0.35 * GB._ema(v, 252))])
    sig[:WARM] = np.nan
    prk, reg = np.full((n, m), np.nan), np.ones((n, m), dtype=int)
    for t in range(WARM + RN, n):
        prk[t] = (sig[t - RN: t] <= sig[t]).mean(0) * 100
        reg[t] = np.where(prk[t] < 100 / 3, 0, np.where(prk[t] < 200 / 3, 1, 2))
    T = np.full((n, m), np.nan)
    T[WARM:] = sum((lc[WARM:] - lc[WARM - j: n - j]) / (sig[WARM:] * np.sqrt(j)) for j in (63, 126, 252)) / 3
    state = np.where(T > 0.5, 2, np.where(T < -0.5, 0, 1))
    z0, col, x = np.log(GB.norm.ppf(1 - GB.TAIL)), np.arange(m), []
    for h in GB.RUNGS:
        by, q = np.zeros((2, 6, m)), np.full((2, n, m), np.nan)
        by[:, :3] = z0
        for t in range(WARM, n):
            if t - h >= WARM:
                u = (lc[t] - lc[t - h]) / (sig[t - h] * np.sqrt(h))
                e = GB.ETA * (np.stack([u > q[0, t - h], u < -q[1, t - h]]) - GB.TAIL)
                by[:, reg[t - h], col] += e
                by[:, 3 + state[t - h], col] += e
            q[:, t] = np.exp(by[:, reg[t], col] + by[:, 3 + state[t], col])
        x.append(np.where(u >= 0, u / q[0, n - 1 - h], u / q[1, n - 1 - h]))
    k = np.arange(n - 1 - H, n)
    return dict(T=T[-1], L=np.mean(x, axis=0), prk=prk[-1], rmom=np.log(sig[-1] / sig[-1 - H]),
                hist=(lc[k] - lc[k - H]) / (sig[k - H] * np.sqrt(H)))


def confirm(tp: dict) -> np.ndarray:
    h = tp["hist"]
    return np.stack([tp["prk"] < 200 / 3, tp["rmom"] <= 0.10, (h[-1] >= 0) & (h[:-1] < 0).any(0)])


# ══ LAYER 1: THE CRITICAL LINE ══════════════════════════════════════════════════════════════════════════════════════
def frontier(mu: np.ndarray, S: np.ndarray, cap: float) -> np.ndarray:
    """Corner books of max lam*mu'w - w'Sw/2, sum 1, 0 <= w <= cap, from the most mu to the least variance."""
    n = len(mu)
    w, left = np.zeros(n), 1.0
    for i in np.argsort(-mu, kind="stable"):
        w[i] = min(cap, left)
        left -= w[i]
        last = i
        if left <= 1e-12:
            break
    side = np.where(w > 0, 1, -1)                            # +1 at the cap, -1 at zero, 0 free
    side[last] = 0
    lam, out = np.inf, [w.copy()]
    for _ in range(20 * n):
        F = np.flatnonzero(side == 0)
        wb = np.where(side > 0, cap, 0.0)
        X = np.linalg.solve(S[np.ix_(F, F)], np.column_stack([np.ones(len(F)), mu[F], S[F] @ wb]))
        s = X.sum(0)
        g0, g1 = (1 - wb.sum() + s[2]) / s[0], -s[1] / s[0]  # the multiplier, linear in lam
        a, b = wb.copy(), np.zeros(n)
        a[F], b[F] = g0 * X[:, 0] - X[:, 2], g1 * X[:, 0] + X[:, 1]
        d0, d1 = S @ a - g0, S @ b - g1 - mu                 # gradient: >= 0 at zero, <= 0 at the cap
        top = lam * (1 - 1e-12) if np.isfinite(lam) else np.inf
        with np.errstate(divide="ignore", invalid="ignore"):
            hit = np.where(side == 0, np.where(b > 1e-15, -a / b, np.where(b < -1e-15, (cap - a) / b, -np.inf)),
                           np.where(side * d1 < -1e-15, -d0 / d1, -np.inf))
        if len(F) == 1:
            hit[F] = -np.inf
        hit = np.where(np.isfinite(hit), np.minimum(hit, top), -np.inf)
        who = int(np.argmax(hit))
        best = hit[who]
        if best <= 0:
            out.append(np.clip(a, 0, cap))
            break
        lam = best
        out.append(np.clip(a + lam * b, 0, cap))
        side[who] = 0 if side[who] != 0 else (-1 if b[who] > 0 else 1)
    else:
        raise RuntimeError("the critical line did not end")
    return np.array(out)


def inputs(win: pd.DataFrame) -> tuple:
    lc = np.log(win.to_numpy(dtype=float))
    r = np.diff(lc, axis=0)
    k = np.arange(len(r))[::-1]
    p = np.zeros(len(r))
    for c, n in ((0.25, 5), (0.40, 22), (0.35, 252)):
        e = 2 / (n + 1) * (1 - 2 / (n + 1)) ** k
        e[0] = (1 - 2 / (n + 1)) ** (len(r) - 1)
        p += c * e
    S = (r * p[:, None]).T @ r

    def move(hs):
        return np.mean([(lc[-1] - lc[-1 - h]) / np.sqrt(h) for h in hs], axis=0)
    return move((63, 126, 252)), move(GB.RUNGS), S


def candidates(win: pd.DataFrame) -> np.ndarray:
    m, lad, S = inputs(win)
    S = S + np.eye(len(S)) * 1e-6 * np.trace(S) / len(S)
    out = []
    for t in TILTS:
        C = frontier((1 - t) * m + t * lad, S, CAP)
        out += [C, (C[1:] + C[:-1]) / 2]
    W = np.vstack(out)
    for i in np.flatnonzero((W > 1e-9).sum(1) > NMAX):
        W[i, np.argsort(-W[i], kind="stable")[NMAX:]] = 0.0
    W[W <= 1e-9] = 0.0
    return np.unique(np.round(GB.capped(W), 10), axis=0)


# ══ LAYER 2 AND THE STUDY ═══════════════════════════════════════════════════════════════════════════════════════════
def curate(win: pd.DataFrame) -> dict | None:
    win = win.loc[:, win.notna().all() & (win > 0).all()]
    win = win.loc[:, win.iloc[-253:].pct_change().var() > 1e-10]
    if win.shape[1] < GB.NMIN:
        return None
    W = candidates(win)
    tp = tapes((win / win.iloc[-1]).to_numpy() @ W.T)
    green, C = (tp["T"] > 0.5) & (tp["L"] >= 0), confirm(tp)
    out = dict(names=win.columns, W=W, green=green, C=C, books={}, met=np.nan)
    if green.any():
        s = tp["T"] + tp["L"]
        one = int(np.argmax(np.where(green, s, -np.inf)))
        two = int(np.argmax(np.where(green, C.sum(0) * 1e6 + s, -np.inf)))
        out["books"] = {k: pd.Series(W[i], win.columns)[W[i] > 0] for k, i in (("LAYER1", one), ("SYSTEM", two))}
        out["met"] = C[:, two]
    return out


def _job(args):
    a, win, fwd = args
    c = curate(win)
    if c is None:
        return a, None
    g, A = c["green"], {}
    for h, x in fwd.items():
        f = c["W"] @ x.reindex(c["names"]).fillna(0.0).to_numpy() if x is not None else None
        for i, k in enumerate(CHECKS):
            y, z = g & c["C"][i], g & ~c["C"][i]
            A[(k, h)] = f[y].mean() - f[z].mean() if f is not None and min(y.sum(), z.sum()) >= 5 else np.nan
    return a, dict(books=c["books"], A=A, n=len(g), green=int(g.sum()), met=c["met"], names=len(c["names"]))


def study(D: dict, member, pool) -> dict:
    px, jobs = D["px"], []
    pos = {t: i for i, t in enumerate(px.index)}
    for a in sorted(D["books"]):
        i = pos[a]
        if i + 1 >= PANEL:
            win = px.iloc[i + 1 - PANEL: i + 1]
            win = win[[c for c in member(a) if c in win.columns]]
            jobs.append((a, win, {h: (px.iloc[i + h][win.columns] / px.iloc[i][win.columns] - 1)
                                  if i + h < len(px) else None for h in HORIZONS}))
    return {a: r for a, r in pool.imap(_job, jobs, chunksize=2) if r is not None}


def score(px, S: dict, live: dict, cost: float) -> tuple:
    ms, R, TO = list(S), {}, {}
    for k in GB.LIVE:
        R[k], TO[k] = GB.path(px, {a: live[a][k] for a in ms}, ms, cost)
    for k in ("SYSTEM", "LAYER1"):
        R[k], TO[k] = GB.path(px, {a: S[a]["books"].get(k, live[a]["EW"]) for a in ms}, ms, cost)
    none = pd.Series(dtype=float)
    R["SYS/cash"], TO["SYS/cash"] = GB.path(px, {a: S[a]["books"].get("SYSTEM", none) for a in ms}, ms, cost)
    R = pd.DataFrame(R)
    nav = (1 + R).cumprod()
    return R, pd.DataFrame({"CAGR": (nav.iloc[-1] ** (12 / len(R)) - 1) * 100, "vol": R.std() * 12 ** 0.5 * 100,
                            "Sharpe": R.mean() / R.std() * 12 ** 0.5,
                            "maxDD": (nav / nav.cummax().clip(lower=1) - 1).min() * 100, "turn/yr": pd.Series(TO)})


def verdict(res: dict, show: bool = True) -> list:
    won = []
    for name, col in (("RETURN", "CAGR"), ("SHARPE", "Sharpe")):
        lift, ex = [], []
        for R, tab in res.values():
            b = tab.loc[list(GB.LIVE), col].idxmax()
            lift.append(tab.loc["SYSTEM", col] - tab.loc[b, col])
            k = R[b].std() / R["SYSTEM"].std() if name == "SHARPE" else 1.0
            ex.append(R["SYSTEM"] * k - R[b])
        t = GB.nw_t(pd.concat(ex, axis=1).mean(axis=1), 3)
        ok = min(lift) > 0 and t >= T_BAR
        won += [name] if ok else []
        if show:
            print(f"   {name}: SYSTEM over the best live style "
                  + " ".join(f"{u} {x:+.2f}" for u, x in zip(res, lift)) + f" · t {t:+.2f} · {'PASS' if ok else 'no'}")
    return won


# ══ COMMANDS ════════════════════════════════════════════════════════════════════════════════════════════════════════
def check() -> None:
    import pragyam_engine as PE
    from scipy.optimize import minimize
    D = pickle.load(open(os.path.join(HERE, "regime_select2_ETF.pkl"), "rb"))
    px, worst, gap, short, lin, viol = D["px"].iloc[-2200:].ffill().dropna(axis=1), 0.0, 0.0, 0.0, [], 0.0
    for e in (800, 1200, 1700, 2199):
        w = px.iloc[e - PANEL + 1: e + 1]
        m, lad, S = inputs(w)
        W = candidates(w)
        line = (w / w.iloc[-1]).to_numpy() @ W.T
        tp = tapes(line)
        lin.append(np.corrcoef(tp["T"], (W @ m) / np.sqrt(np.einsum("ij,jk,ik->i", W, S, W)))[0, 1])
        for j in np.linspace(0, len(W) - 1, 5).astype(int):
            x = line[:, j]
            r = PE.run(pd.DataFrame({k: x for k in ("open", "high", "low", "close")}))
            z = r.iloc[-1]
            worst = max(worst, abs(z["T"] - tp["T"][j]), abs(z["ladX"] - tp["L"][j]), abs(z["prk"] - tp["prk"][j]),
                        abs(np.log(r["sig"].iloc[-1] / r["sig"].iloc[-11]) - tp["rmom"][j]),
                        np.abs(r["u"].iloc[-11:].to_numpy() - tp["hist"][:, j]).max())
        C = frontier(m, S, CAP)
        viol = max(viol, np.abs(C.sum(1) - 1).max(), (C - CAP).max(), (-C).max())
        for q in np.linspace(0.05, 0.95, 7):                 # least variance for the same trend, by another solver
            t = np.quantile(C @ m, q)
            j = np.flatnonzero((C[:-1] @ m >= t) & (C[1:] @ m <= t))[0]
            f = (t - C[j + 1] @ m) / max((C[j] - C[j + 1]) @ m, 1e-18)
            mine = f * C[j] + (1 - f) * C[j + 1]
            K = 1e4
            o = minimize(lambda x: K * x @ S @ x, np.full(len(m), 1 / len(m)), jac=lambda x: 2 * K * S @ x,
                         bounds=[(0, CAP)] * len(m), method="SLSQP", options=dict(maxiter=2000, ftol=1e-14),
                         constraints=[dict(type="eq", fun=lambda x: x.sum() - 1),
                                      dict(type="eq", fun=lambda x: 100 * (x @ m - t))])
            short = max(short, (mine @ S @ mine) / (o.x @ S @ o.x) - 1)
            gap = max(gap, np.abs(o.x - mine).max())
    print(f"tapes against pragyam_engine.run, 20 books: largest gap {worst:.1e}\n"
          f"critical line against SLSQP, 28 points:"
          f" variance above the solver's by at most {short:.1e}, weights apart by {gap:.1e}; limits broken by "
          f"{viol:.1e}\nexact trend tape against m'w/sqrt(w'Sw): correlation {min(lin):.4f} at worst")


def synthetic() -> None:
    import nco
    import style_blends as sb
    with Pool(4) as pool:
        for planted in (False, True):
            wins, G = [], []
            for w in range(3):
                res = {}
                for u in range(3):
                    px = GB._world(np.random.default_rng(900 + 100 * w + u + 7000 * planted), planted, days=2000)
                    ms = list(pd.Series(px.index, px.index).groupby([px.index.year, px.index.month]).first())
                    live = {}
                    for a in ms:
                        v = 1 / px.loc[:a].iloc[-252:].pct_change().std().fillna(1.0).clip(lower=1e-4)
                        z = nco.trend_reversal_weights(nco.anumaan_trend(px.loc[:a].iloc[-400:]))
                        ew = pd.Series(1 / 30, px.columns)
                        live[a] = {"EW": ew, "ERC": v / v.sum(), "HRP": v / v.sum(),
                                   "REVERSAL": sb.cut(z.sort_values(ascending=False), None) if z.sum() > 0 else ew}
                    S = study(dict(px=px, books=live), lambda a: list(px.columns), pool)
                    res[u] = score(px, S, live, 10.0)
                    G.append(res[u][1].loc["SYSTEM", "CAGR"] - res[u][1].loc["EW", "CAGR"])
                wins.append(verdict(res, show=False))
            print("planted" if planted else "noise  ", wins, f"SYSTEM − EW mean {np.mean(G):+.2f} %/yr", flush=True)


def run() -> None:
    res, keep = {}, {}
    with Pool(4) as pool:
        for u, cost in GB.COST.items():
            D = pickle.load(open(os.path.join(HERE, f"regime_select2_{u}.pkl"), "rb"))
            S = study(D, GB.members(u, D), pool)
            res[u], keep[u] = score(D["px"], S, D["books"], cost), S
            has = [s for s in S.values() if s["green"]]
            M = np.array([s["met"] for s in has])
            nm = [s["names"] for s in S.values()]
            print(f"\n{u} · {len(S)} months {min(S):%Y-%m} → {max(S):%Y-%m} · names {min(nm)}-{max(nm)} · "
                  f"books a date, median {np.median([s['n'] for s in S.values()]):.0f} · "
                  f"a green one on {len(has) / len(S):.0%} of dates · "
                  f"the chosen book met " + " ".join(f"{k} {x:.0%}" for k, x in zip(CHECKS, M.mean(0)))
                  + f", all three {M.all(1).mean():.0%}")
            print("   green books with a confirmation minus those without, same date: " + " · ".join(
                f"{k} {h}s {np.nanmean(x) * 100:+.2f}% (t {GB.nw_t(x, h // 21):+.1f}, {np.isfinite(x).sum()})"
                for k in CHECKS for h in HORIZONS
                for x in [np.array([s["A"][(k, h)] for s in S.values()], dtype=float)]))
            print(res[u][1].round(2).to_string())
    print("\nPASSED:", verdict(res) or "none")
    pickle.dump(dict(res=res, S=keep), open(RUN, "wb"))


if __name__ == "__main__":
    {"check": check, "synthetic": synthetic, "run": run}[sys.argv[1]]()

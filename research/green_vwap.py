"""
research/green_vwap.py — the two-layer green-tape system, holding only books above VWAP, above the 50-day mean, or both.

THE QUESTION (owner, 2026-12-30): "what happens if we add vwap to condition, only combos above vwap? and also another
one where sma 50 above and one where above both vwap and sma 50".

PRE-REGISTRATION (committed before any filtered book is set against a return)
══════════════════════════════════════════════════════════════════════════════════
KNOWN BEFORE. green_frontier.py's SYSTEM on the same months: behind the best live style on ETF, NIFTY and DOW, level
with it on NSE (0.87 Sharpe, its one encouraging case). A third look at the same data: a pass would need fresh data.
Anumaan's header records that daily closes BELOW the session VWAP had the higher next-bar return.

1 · THE SYSTEM is green_frontier.py's, unchanged: the frontier's books, green on both tapes, then risk tapes and
    histogram flip. The filter comes between the layers: a green book that fails it is not a candidate.
2 · THE BOOK'S VWAP. Units fixed at the curation close, so the book's VWAP is the sum of units times each name's VWAP:
    what those units cost on average at the prices traded. Closes stand for the bar's typical price. A name reporting
    volume on under half of the window's bars has its bars weighted equally, the script's own fallback (vpVolUsable).
        VWAP_W    from the first session of the calendar week, the script's anchor on a daily chart. On the week's first
                  session the VWAP is that close and the book is level with it, which passes
        VWAP_50   over the last 50 sessions, the same reach as the mean
        SMA_50    the mean of the book's last 50 closes
    ABOVE is close >= line.
3 · FIVE FILTERS: VWAP_W · VWAP_50 · SMA_50 · VWAP_W+SMA · VWAP_50+SMA. No book left: Equal Weight, as before.
4 · TEST. green_frontier.py's two hurdles for each (CAGR, and Sharpe, above the best live style on all four universes),
    t ≥ 2.58 (one-sided 5 %, Bonferroni over 10). And the question asked, DOES THE FILTER HELP: filtered minus SYSTEM,
    pooled t ≥ 2.33 (Bonferroni over 5) and a gain on all four. Described: how often a filter leaves a book, how often
    it changes the choice, and green books above each line against green books below it on the same date.
5 · DATA. NIFTY and DOW volume from Yahoo (closes match the study's: under 0.01 % of daily returns differ by 0.5 %), ETF
    volume from the sleeves' own index feeds, NSE from the archive's traded value.
ORDER. unfiltered reproduces green_frontier.py's months exactly, VWAP against a plain loop → commit → run once → record.
EXPECTATION, stated now: SMA_50 changes little, since a book with both tapes green is nearly always above it. No pass.

CHECKS (before the run). Unfiltered books equal green_frontier.py's on the last 25 dates of each universe; VWAP equals
a plain loop. The return test is green_frontier.py's, whose synthetic check stands; it was not repeated here.

RESULT (run once 2026-12-30) — NO FILTER PASSES, AND NONE HELPS
    CAGR            ETF     NSE   NIFTY     DOW   minus SYSTEM, pooled t (bar 2.33)
      SYSTEM      14.01   16.31   18.31   18.04
      VWAP_W      13.92   16.39   17.70   17.17   -1.63
      VWAP_50     14.09   15.80   18.34   18.04   -0.52
      SMA_50      14.02   15.80   18.31   18.04   -1.04
      VWAP_W+SMA  13.97   16.39   17.70   17.17   -1.61
      VWAP_50+SMA 14.11   15.80   18.34   18.04   -0.47
      best live   15.10   16.32   20.15   18.18
    THE 50-SESSION LINES ARE ALREADY IN THE TAPES. Of green books, 97 / 98 / 99 / 100 % are above the 50-day mean and
    97 / 98 / 99 / 100 % above the 50-session VWAP. The filters alter 0-3 % of dates.
    THE WEEK'S VWAP does bind: 84-87 % of green books are above it. It leaves no book on 2-11 % of the dates that had
    one and changes the choice on 2-12 %. Green books above it did no better than green books below it on the same date
    (21 sessions: NSE -0.02 %, NIFTY -0.24 %, DOW +0.20 %; |t| <= 1.2).
READING. Do not add either. Both tapes green already says "above the 50-day line"; the week's VWAP is a few days of
    noise at a monthly rebalance.

Run:   python research/green_vwap.py check | run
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

LINES = ("VWAP_W", "VWAP_50", "SMA_50")
FILTERS = {"SYSTEM": (), "VWAP_W": (0,), "VWAP_50": (1,), "SMA_50": (2,), "VWAP_W+SMA": (0, 2), "VWAP_50+SMA": (1, 2)}
BAR, HELP = 2.58, 2.33
RUN = os.path.join(HERE, "green_vwap_run.pkl")


def volume(u: str, px: pd.DataFrame) -> pd.DataFrame:
    if u == "NSE":
        import washout_hunt3_checks as C3
        v = C3.matrices_clean()["value"].reindex(index=px.index, columns=px.columns) / px
    elif u == "ETF":
        import etf_breadth_deploy as ED
        from sip_test import SLEEVES
        f = pickle.load(open(ED.DATA, "rb"))["raw_frames"]
        v = pd.DataFrame({c: f[SLEEVES[c]]["volume"].reindex(px.index) for c in px.columns})
    else:
        v = pickle.load(open(os.path.join(HERE, f"green_vwap_{u}.pkl"), "rb"))[1].reindex(index=px.index,
                                                                                         columns=px.columns)
    return v.astype(float).fillna(0.0).clip(lower=0.0)


def vwap(rel: np.ndarray, vol: np.ndarray, k: int) -> np.ndarray:
    """Each name's VWAP over the last k rows."""
    p, v = rel[-k:], vol[-k:]
    v = np.where((v > 0).mean(0) >= 0.5, v, 1.0)
    return (p * v).sum(0) / v.sum(0)


def week_bars(ix: pd.DatetimeIndex) -> int:
    p = ix.to_period("W")
    return int((p == p[-1]).sum())


def _job(args):
    a, win, vol, fwd = args
    win = win.loc[:, win.notna().all() & (win > 0).all()]
    win = win.loc[:, win.iloc[-253:].pct_change().var() > 1e-10]
    if win.shape[1] < GB.NMIN:
        return a, None
    W, rel, vol = GF.candidates(win), (win / win.iloc[-1]).to_numpy(), vol[win.columns].to_numpy()
    line = rel @ W.T
    tp = GF.tapes(line)
    green, C, s = (tp["T"] > 0.5) & (tp["L"] >= 0), GF.confirm(tp).sum(0), tp["T"] + tp["L"]
    ref = np.stack([W @ vwap(rel, vol, week_bars(win.index)), W @ vwap(rel, vol, 50), line[-50:].mean(0)])
    above = line[-1] >= ref - 1e-9
    books, pick = {}, {}
    for k, need in FILTERS.items():
        ok = green & above[list(need)].all(0) if need else green
        if ok.any():
            i = int(np.argmax(np.where(ok, C * 1e6 + s, -np.inf)))
            books[k], pick[k] = pd.Series(W[i], win.columns)[W[i] > 0], i
    A = {}
    for h, x in fwd.items():
        f = W @ x.reindex(win.columns).fillna(0.0).to_numpy() if x is not None else None
        for j, k in enumerate(LINES):
            y, z = green & above[j], green & ~above[j]
            A[(k, h)] = f[y].mean() - f[z].mean() if f is not None and min(y.sum(), z.sum()) >= 5 else np.nan
    return a, dict(books=books, pick=pick, A=A, share=above[:, green].mean(1) if green.any() else np.full(3, np.nan))


def study(u: str, D: dict, pool) -> dict:
    px, member = D["px"], GB.members(u, D)
    V, pos, jobs = volume(u, px), {t: i for i, t in enumerate(px.index)}, []
    for a in sorted(D["books"]):
        i = pos[a]
        if i + 1 >= GF.PANEL:
            win = px.iloc[i + 1 - GF.PANEL: i + 1]
            win = win[[c for c in member(a) if c in win.columns]]
            jobs.append((a, win, V.iloc[i + 1 - GF.PANEL: i + 1], {h: (px.iloc[i + h][win.columns]
                         / px.iloc[i][win.columns] - 1) if i + h < len(px) else None for h in GF.HORIZONS}))
    return {a: r for a, r in pool.imap(_job, jobs, chunksize=2) if r is not None}


def score(px, S: dict, live: dict, cost: float) -> tuple:
    ms, R, TO = list(S), {}, {}
    for k in GB.LIVE:
        R[k], TO[k] = GB.path(px, {a: live[a][k] for a in ms}, ms, cost)
    for k in FILTERS:
        R[k], TO[k] = GB.path(px, {a: S[a]["books"].get(k, live[a]["EW"]) for a in ms}, ms, cost)
    R = pd.DataFrame(R)
    nav = (1 + R).cumprod()
    return R, pd.DataFrame({"CAGR": (nav.iloc[-1] ** (12 / len(R)) - 1) * 100, "vol": R.std() * 12 ** 0.5 * 100,
                            "Sharpe": R.mean() / R.std() * 12 ** 0.5,
                            "maxDD": (nav / nav.cummax().clip(lower=1) - 1).min() * 100, "turn/yr": pd.Series(TO)})


def check() -> None:
    rng = np.random.default_rng(3)
    p, v = rng.uniform(1, 2, (60, 4)), rng.uniform(0, 9, (60, 4))
    v[:40, 3] = v[45:, 3] = 0.0
    mine, slow = vwap(p, v, 50), []
    for j in range(4):
        w = [v[t, j] if j < 3 else 1.0 for t in range(10, 60)]
        slow.append(sum(p[t, j] * q for t, q in zip(range(10, 60), w)) / sum(w))
    print(f"VWAP against a plain loop: {np.abs(mine - slow).max():.1e} · bars in the week to Wed 2 Dec 2026: "
          f"{week_bars(pd.bdate_range('2026-11-02', '2026-12-02'))}")
    O = pickle.load(open(GF.RUN, "rb"))["S"]
    with Pool(4) as pool:
        for u in GB.COST:
            D = pickle.load(open(os.path.join(HERE, f"regime_select2_{u}.pkl"), "rb"))
            keep = sorted(D["books"])[-25:]
            S = study(u, dict(D, books={a: D["books"][a] for a in keep}), pool)
            gap = max((S[a]["books"]["SYSTEM"].sub(O[u][a]["books"]["SYSTEM"], fill_value=0).abs().max()
                       if "SYSTEM" in S[a]["books"] else float("SYSTEM" in O[u][a]["books"])) for a in S)
            v = volume(u, D["px"]).loc[keep[0]:]
            print(f"{u}: unfiltered book against green_frontier.py on {len(S)} dates, largest weight gap {gap:.1e} · "
                  f"names with volume on half the bars {(v > 0).mean().ge(0.5).mean():.0%}", flush=True)


def run() -> None:
    res, keep = {}, {}
    with Pool(4) as pool:
        for u, cost in GB.COST.items():
            D = pickle.load(open(os.path.join(HERE, f"regime_select2_{u}.pkl"), "rb"))
            S = study(u, D, pool)
            res[u], keep[u] = score(D["px"], S, D["books"], cost), S
            sh = np.nanmean([s["share"] for s in S.values()], axis=0)
            has = [s for s in S.values() if "SYSTEM" in s["pick"]]
            print(f"\n{u} · {len(S)} months · green books above: " + " ".join(f"{k} {x:.0%}" for k, x in zip(LINES, sh))
                  + " · of dates with a green book, filter leaves none / changes the choice: " + " · ".join(
                f"{k} {np.mean([k not in s['pick'] for s in has]):.0%} / "
                f"{np.mean([k in s['pick'] and s['pick'][k] != s['pick']['SYSTEM'] for s in has]):.0%}"
                for k in FILTERS if k != "SYSTEM"))
            print("   green books above minus below, same date: " + " · ".join(
                f"{k} {h}s {np.nanmean(x) * 100:+.2f}% (t {GB.nw_t(x, h // 21):+.1f}, {n})"
                for k in LINES for h in GF.HORIZONS
                for x in [np.array([s["A"][(k, h)] for s in S.values()], dtype=float)]
                for n in [int(np.isfinite(x).sum())] if n >= 10))
            print(res[u][1].round(2).to_string())
    print(f"\nTHE BAR: above the best live style on all four, t ≥ {BAR} · THE FILTER HELPS: above SYSTEM on all four, "
          f"t ≥ {HELP}")
    for k in FILTERS:
        out = []
        for col in ("CAGR", "Sharpe"):
            lift, ex = [], []
            for R, tab in res.values():
                b = tab.loc[list(GB.LIVE), col].idxmax()
                lift.append(tab.loc[k, col] - tab.loc[b, col])
                ex.append(R[k] * (R[b].std() / R[k].std() if col == "Sharpe" else 1.0) - R[b])
            t = GB.nw_t(pd.concat(ex, axis=1).mean(axis=1), 3)
            out.append(f"{col} " + " ".join(f"{x:+.2f}" for x in lift)
                       + f" t {t:+.2f} {'PASS' if min(lift) > 0 and t >= BAR else 'no'}")
        if k != "SYSTEM":
            d = [tab.loc[k, "CAGR"] - tab.loc["SYSTEM", "CAGR"] for _, tab in res.values()]
            t = GB.nw_t(pd.concat([R[k] - R["SYSTEM"] for R, _ in res.values()], axis=1).mean(axis=1), 3)
            out.append("against SYSTEM " + " ".join(f"{x:+.2f}" for x in d)
                       + f" t {t:+.2f} {'HELPS' if min(d) > 0 and t >= HELP else 'no'}")
        print(f"   {k:12s} " + " · ".join(out))
    pickle.dump(dict(res=res, S=keep), open(RUN, "wb"))


if __name__ == "__main__":
    {"check": check, "run": run}[sys.argv[1]]()

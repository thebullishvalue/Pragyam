"""
research/daily_count.py — the daily count (one vote per tape per day, no rungs) and composite-proportional weights
over the user's position count.

THE IDEAS (owner, 2026-12-06, after research/count_pulse.py)
    1. "Remove the rungs and apply the count logic to the daily itself."
    2. "A style where the composite number is the weight, over the total composite of the user-selected position
       count": w_i = C_i / Σ_{j in the N held} C_j.

PRE-REGISTRATION (written and committed before any number below was run)
═════════════════════════════════════════════════════════════════════════

1 · THE DAILY COUNT — each tape casts ONE vote on each daily bar, by the colour anumaan.pine v2.8 draws it:
        STRETCH LADDER   green (ladX ≥ 0) +1, red −1 (l. 1349)          — its hue, not its rungs
        TREND            up (T > +0.5σ) +1, flat 0, down (T < −0.5σ) −1 (l. 368)
        RISK             calm +1, normal 0, stressed −1 (l. 357)
        RISK MOMENTUM    falling +1, steady 0, rising −1 (l. 362)
        D = the sum ∈ [−4, 4], on each name's own bars; a tape still warming votes 0.
    And the count applied across the days: Σ = the sum of D over the name's last 21 sessions ∈ [−84, 84] — how
    much of the past month its tapes spent green.
    The rung count C ∈ [−9, 9] is research/count_pulse.py's, unchanged.

2 · COMPOSITE-PROPORTIONAL WEIGHTS, as the app would build them: every priced name's raw weight is its composite's
    positive part; the top N by that weight are kept (ties in the universe's order, as the app breaks Equal
    Weight's), renormalised — w_i = C_i / Σ C over the N — and capped at 10% (relaxed to 1/N when infeasible).
    Names with a composite ≤ 0 are not held, so the book can hold fewer than N; if no name is positive, the
    month holds Equal Weight.
    NOTE, from the app's rule alone: at N ≤ 10 the 10% cap forces every weight to 1/N, so the composite then only
    SELECTS. The weighting acts only above ten names: N = 15 and N = 30 (the app's default) are tested.

3 · EIGHT CONFIGURATIONS, monthly, the harness's costs:
        D1   tilt on the daily count          w ∝ EW · exp(0.5 · rank_z(D))       every priced name
        D2   tilt on the month's tally        w ∝ EW · exp(0.5 · rank_z(Σ))       every priced name
        P·C·15, P·C·30     proportional to the rung count C, N = 15, 30
        P·D·15, P·D·30     proportional to the daily count D
        P·Σ·15, P·Σ·30     proportional to the tally Σ

4 · MECHANISM (Part A, diagnostic, 2007-19 first): rank IC with next month's return against the universe for each
    tape's daily vote, D, Σ and C; next month by D bucket (≤ −2, −1, 0, +1, ≥ +2); Σ's top-minus-bottom quintile.
    For the proportional books: names actually held, how often fewer than N, the largest weight.

5 · THE BAR — research/style_search_v14.py's, at the configuration's own position count: net CAGR above the best of
    EW / ERC / HRP built by the same pipeline at the same N in all six cells (E1 < 2014, E2 2014-19, E3 ≥ 2020;
    Nifty 50, Dow 30); not behind them on the point-in-time Dow in E3; full-span t ≥ 2.498 (one-sided 5%,
    Bonferroni over eight). D1 and D2 are full-universe books, compared with the full-universe styles. At N < the
    universe, Equal Weight's N are the first N in the universe's order — what the app holds — so each N-book's
    margin over the FULL-universe best is shown beside it, and a book that clears its own N but trails the full
    universe is reported as such. All eight go to the holdout. ORDER: 2007-19 recorded and committed; then 2020+,
    the point-in-time Dow and the 27-ETF book, once.

PRE-STATED EXPECTATION. The daily count is the rung count with each tape's rungs merged: the ladder's hue is the
sign of the same short-horizon surprises that leaned to one-month reversal (count_pulse.py A1: ladder IC −0.02 to
−0.05), trend and the risk tapes carried nothing. D should carry nothing; Σ, a month of ladder hue, measures the
past month's move and should lean to reversal. Proportional weighting on a composite with no information is a
concentrated reshuffle of Equal Weight: no edge is expected. The bar is the same either way.

RESULT — recorded below after the runs, never before.

DISCOVERY, 2007-19 (run 2026-12-06, recorded and committed before the holdout)
    PART A — rank IC with next month's return against the universe (mean, t):
                          Nifty E1        Nifty E2        Dow E1          Dow E2
        ladder hue vL     −0.008 (−0.3)   −0.033 (−1.4)   −0.011 (−0.5)   +0.008 (+0.3)
        trend vT          +0.016 (+0.6)   +0.027 (+0.9)   −0.024 (−0.8)   +0.004 (+0.1)
        risk vR           −0.002 (−0.1)   −0.007 (−0.3)   +0.001 (+0.0)   +0.033 (+1.4)
        risk momentum vM  +0.011 (+0.6)   −0.003 (−0.2)   −0.014 (−0.6)   −0.010 (−0.4)
        daily count D     +0.002 (+0.1)   +0.001 (+0.0)   −0.021 (−0.8)   +0.021 (+0.8)
        month tally Σ     +0.015 (+0.5)   +0.003 (+0.1)   +0.006 (+0.2)   +0.029 (+1.0)
        rung count C      −0.004 (−0.1)   +0.009 (+0.3)   −0.027 (−0.9)   −0.005 (−0.2)
    Removing the rungs changes nothing: the daily count's IC is −0.02 to +0.02, the tally's 0.00 to +0.03, the
    rung count's −0.03 to +0.01. By daily count (≤−2 / −1 / 0 / +1 / ≥+2, %/month): Nifty E1 +0.37 / −0.26 /
    −1.40 / −0.31 / −0.25, E2 +0.37 / +0.03 / −0.59 / +0.02 / −0.50; Dow E1 +0.30 / −0.75 / +0.06 / −0.30 / +0.17,
    E2 +0.27 / −0.22 / +0.20 / −0.14 / +0.12 — not monotone; the most negative counts did best in every cell
    (+0.27 to +0.37, |t| ≤ 0.8). Σ's top fifth minus its bottom fifth: −0.15, +0.02, −0.14, +0.30 %/month.

    PART B — net CAGR margin, %/yr, over the best of EW/ERC/HRP at the same N; and full-span CAGR (2007-19)
    against the FULL-universe best (Nifty HRP / EW, Dow EW):
                                 Nifty E1  Nifty E2  Dow E1  Dow E2   t      vs full: Nifty  Dow    held (Nifty/Dow)
        D1 tilt · D                −2.26     −0.15    −0.51   +0.89  −0.56        —          —      all
        D2 tilt · Σ                −0.91     −0.48    −0.16   +0.90  −0.34        —          —      all
        P·C·15                     −6.20     −5.72    +0.34   +1.75  −0.94     −1.08      −0.01    13.7 / 13.5
        P·C·30                     −3.12     −1.60    −0.82   −0.18  −0.73     −1.24      −0.53    23.2 / 19.3
        P·D·15                     −4.99     −4.83    +2.84   +2.10  +0.09     −0.02      +1.50    13.3 / 12.4
        P·D·30                     −3.37     −2.93    +1.99   −0.88  +0.17     −1.98      +0.68    21.5 / 16.8
        P·Σ·15                     −2.00     −7.98    −1.38   +2.54  −0.71     +0.07      −0.59    13.9 / 13.4
        P·Σ·30                     −0.43     −3.31    +0.04   −0.50  −0.19     −0.59      −0.20    24.1 / 20.5
    No configuration clears all four discovery cells. On Nifty every proportional book trails its own-N
    baseline by 0.4-8.0%/yr: the app's Equal Weight at 15 and 30 names is the first names in the universe's
    order, which on Nifty include Bajaj Finance and Bajaj Finserv, and beat the full universe. Against the full
    universe the proportional books are −2.0 to +0.1 (Nifty) and −0.6 to +1.5 (Dow) %/yr.
    THE BOOK CAN COLLAPSE. Names with a composite ≤ 0 are not held, so when the tapes turn red together the book
    shrinks: under five names in 5-7 of 155 months on Nifty and 8-13 on the Dow — sell-offs across the period,
    2008 most of all — down to a single stock (the cap relaxes to 1/N). Composite-proportional weighting holds the fewest names
    exactly when breadth collapses.
    All eight go to the holdout, as pre-registered.

HOLDOUT, 2020-26, the point-in-time Dow and the 27-ETF book (run once, 2026-12-06) — ALL EIGHT REJECTED
    PART A, 2020+, rank IC:  daily count D  Nifty −0.018 (t −1.0), Dow +0.007 (+0.3); tally Σ −0.027 (−1.2),
    +0.006 (+0.2); rung count C −0.026 (−1.2), +0.018 (+0.6). On Nifty a daily count of +2 or more trailed by
    1.10%/month (t −2.3) — the most-green names lagged again, as the rung count's ≥ +4 did (count_pulse.py).

    PART B, net CAGR margin over the best of EW/ERC/HRP at the same N, %/yr:
                         Nifty E1/E2/E3          Dow E1/E2/E3          PIT Dow E3  full t   ETF
        D1 tilt · D      −2.26 / −0.15 / −0.75   −0.51 / +0.89 / −0.26    −0.37    −0.20   −1.89
        D2 tilt · Σ      −0.91 / −0.48 / −1.00   −0.16 / +0.90 / +0.27    −0.34    +0.07   −0.50
        P·C·15           −6.20 / −5.72 / −13.34  +0.34 / +1.75 / +0.95    −4.49    −1.53   −8.92
        P·C·30           −3.12 / −1.60 / −5.38   −0.82 / −0.18 / +1.82    −1.26    −0.73   −4.29
        P·D·15           −4.99 / −4.83 / −6.63   +2.84 / +2.10 / −2.05    −2.71    +0.02   −7.92
        P·D·30           −3.37 / −2.93 / −0.09   +1.99 / −0.88 / −0.28    +0.53    +0.65   −2.64
        P·Σ·15           −2.00 / −7.98 / −8.28   −1.38 / +2.54 / −0.95    −3.37    −0.80  −15.28
        P·Σ·30           −0.43 / −3.31 / −3.13   +0.04 / −0.50 / +0.18    −0.46    +0.07  −10.75
    Against the FULL-universe best instead (shown, as pre-registered, since the app's Equal Weight at N is a
    lucky first-N on Nifty), per cell Nifty E1/E2/E3, Dow E1/E2/E3 and the full-span t:
        P·C·15  −2.15 −0.90 −6.28 +0.45 −0.55 +2.39 (t −0.55)    P·C·30  −3.11 −0.11 −5.26 −0.82 −0.18 +1.82 (−0.79)
        P·D·15  −0.94 −0.01 +0.43 +2.95 −0.20 −0.62 (t +0.96)    P·D·30  −3.36 −1.44 +0.03 +1.99 −0.88 −0.28 (+0.62)
        P·Σ·15  +2.05 −3.16 −1.22 −1.27 +0.24 +0.49 (t +0.32)    P·Σ·30  −0.42 −1.82 −3.01 +0.04 −0.50 +0.18 (+0.03)
    No book clears all six cells against either baseline; the best, P·D·15, is positive in two of six (t 0.96).
    On the ETF book (19 months) every proportional book trails by 2.6-15.3%/yr.

VERDICT. One vote per tape per day is the rung count with its rungs merged, and it carries the same nothing:
rank IC −0.03 to +0.03 in every era, the most-green names lagging on Nifty since 2020. Weighting by the
composite over the user's N positions concentrates on a signal that holds no information, and it adds two
structural faults of its own: at N ≤ 10 the 10% cap makes it equal weight (the composite only selects), and
because names with a composite ≤ 0 are dropped, the book shrinks — to a single stock at worst — in exactly the
months breadth collapses. Nothing ships.

Run:   python research/daily_count.py check | mechanism <disc|hold> | portfolio <disc|hold> | report <disc|hold>
"""
from __future__ import annotations

import os
import pickle
import sys
import time
import warnings
from datetime import datetime
from multiprocessing import Pool

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "candidates"))
sys.path.insert(0, os.path.dirname(HERE))

import style_search as ss                         # noqa: E402
import style_search_v14 as V                      # noqa: E402
import f_pragyam as F                             # noqa: E402
import anumaan_axes as A                          # noqa: E402
import count_pulse as K                           # noqa: E402

T_BAR = 2.498
VOTES = ("vL", "vT", "vR", "vM")
CONFIGS = (("D1", "D", None), ("D2", "S", None),
           ("P", "C", 15), ("P", "C", 30), ("P", "D", 15), ("P", "D", 30), ("P", "S", 15), ("P", "S", 30))
SYM = {"C": "C", "D": "D", "S": "Σ"}
_CACHE: dict = {}
_DATA: dict = {}


def label(c) -> str:
    return {"D1": "D1 tilt · daily count D", "D2": "D2 tilt · month tally Σ"}.get(c[0]) or f"P·{SYM[c[1]]}·{c[2]} proportional"


# ── the daily count ────────────────────────────────────────────────────────────────────────────────
def daily_votes(P: dict) -> dict:
    live = P["sig"].notna()                                   # the name has a bar and its risk engine is warm
    vL = pd.DataFrame(np.where(P["ladX"] >= 0.0, 1.0, -1.0), index=P["ladX"].index,
                      columns=P["ladX"].columns).where(P["ladX"].notna(), 0.0)
    T = P["T"]
    vT = pd.DataFrame(np.where(T > 0.5, 1.0, np.where(T < -0.5, -1.0, 0.0)), index=T.index,
                      columns=T.columns).where(T.notna(), 0.0)
    tc = K.tape_counts(P)
    out = {"vL": vL, "vT": vT, "vR": tc["R"], "vM": tc["M"]}
    out = {k: v.where(live) for k, v in out.items()}
    out["D"] = sum(out[k] for k in VOTES)
    out["S"] = pd.DataFrame({c: out["D"][c].dropna().rolling(21, min_periods=21).sum() for c in out["D"].columns})
    return out


def panels(d: dict) -> dict:
    key = ("panels", d["u"], len(d["px"].index))
    if key not in _CACHE:
        out = daily_votes(A.load(F.ENGINE_KEY[d["u"]]))
        cal = d["px"].index
        al = {k: v.reindex(v.index.union(cal)).ffill(limit=5).reindex(cal) for k, v in out.items()}
        al["C"] = K.panels(d)["C"]
        _CACHE[key] = al
    return _CACHE[key]


def style(ctx, c) -> pd.Series:
    X = panels(ctx._d)
    if c[0] in ("D1", "D2"):
        return K._tilt(ctx, X[c[1]].loc[ctx.date])
    w = X[c[1]].loc[ctx.date].reindex(ctx.priced).clip(lower=0.0).fillna(0.0)
    return w if w.sum() > 0 else pd.Series(1.0, index=ctx.priced)


# ── Part A ─────────────────────────────────────────────────────────────────────────────────────────
def mechanism(which: str) -> None:
    hold = which == "hold"
    eras = V.DISC_ERAS if not hold else (("E3", "2020-01-01", None),)
    print(f"══ PART A · mechanism · {'2007-19' if not hold else '2020+'} · {datetime.now():%Y-%m-%d %H:%M}")
    for u in V.STOCKS:
        d = ss.load(u, holdout=hold)
        X, px, months = panels(d), d["px"], d["months"]
        rows = []
        for a, b in zip(months[:-1], months[1:]):
            p0, p1 = px.loc[a], px.loc[b]
            ok = p0.index[(p0 > 0) & (p1 > 0)].intersection(X["D"].columns)
            r = p1[ok] / p0[ok] - 1.0
            rows.append((a, r - r.mean()))
        print(f"\n── {u}")
        for era, lo, hi in eras:
            sel = [(a, y) for a, y in rows if a >= pd.Timestamp(lo or "1900") and a < pd.Timestamp(hi or "2100")]
            ics = {k: [] for k in VOTES + ("D", "S", "C")}
            bk = {k: [] for k in ("≤−2", "−1", "0", "+1", "≥+2")}
            q51 = []
            for a, y in sel:
                for k in ics:
                    x = X[k].loc[a].reindex(y.index)
                    if x.nunique() > 1:
                        ics[k].append(x.corr(y, method="spearman"))
                Dv = X["D"].loc[a].reindex(y.index)
                for name, m in (("≤−2", Dv <= -2), ("−1", Dv == -1), ("0", Dv == 0), ("+1", Dv == 1), ("≥+2", Dv >= 2)):
                    if m.sum():
                        bk[name].append(y[m].mean())
                Sv = X["S"].loc[a].reindex(y.index).dropna()
                if len(Sv) >= 10:
                    q = pd.qcut(Sv.rank(method="first"), 5, labels=False)
                    q51.append(y[Sv.index][q == 4].mean() - y[Sv.index][q == 0].mean())
            print(f"  {era} rank IC (mean, t): " + " · ".join(f"{k} {K._t(v)[0]:+.3f} ({K._t(v)[1]:+.1f})" for k, v in ics.items()))
            print(f"  {era} next month by D, %/mo (t): " + " · ".join(f"{k} {K._t(v)[0] * 100:+.2f} ({K._t(v)[1]:+.1f})" for k, v in bk.items())
                  + f" · Σ top − bottom fifth {K._t(q51)[0] * 100:+.2f} (t {K._t(q51)[1]:+.1f})")


# ── Part B ─────────────────────────────────────────────────────────────────────────────────────────
def _pit(fn):
    import style_search_pit as P
    init = ss.Ctx.__init__

    def pit_init(self, data, a):
        init(self, data, a)
        self.priced = pd.Index([s for s in self.priced if P.member(s, a)])
    ss.Ctx.__init__ = pit_init
    try:
        return fn()
    finally:
        ss.Ctx.__init__ = init


def _job(args):
    c, u, pit = args
    t0 = time.time()
    d = _DATA[u]
    go = (lambda: ss.run(lambda x, c=c: style(x, c), d, c[2]))
    return (c, u), (_pit(go) if pit else go()), time.time() - t0


def _base_job(args):
    u, n, pit = args
    d = _DATA[u]
    go = (lambda: {k: ss.run(lambda x, k=k: x.raw[k], d, n) for k in V.EXISTING})
    return (u, n), (_pit(go) if pit else go())


def portfolio(which: str) -> None:
    hold = which == "hold"
    out_pkl = os.path.join(HERE, f"daily_count_{which}.pkl")
    if hold and os.path.exists(out_pkl):
        raise SystemExit("the holdout has been run once already — see " + out_pkl)
    us = V.STOCKS + (("etf_27",) if hold else ())
    for u in us:
        _DATA[u] = ss.load(u, holdout=hold)
    if hold:
        import style_search_pit as P
        _DATA["dow_pit"] = pickle.load(open(P.PKL, "rb"))
    jobs = [(c, u, False) for c in CONFIGS for u in us] + ([(c, "dow_pit", True) for c in CONFIGS] if hold else [])
    bjobs = [(u, n, False) for u in us for n in (None, 15, 30)] + ([("dow_pit", n, True) for n in (None, 15, 30)] if hold else [])
    runs, base = {}, {}
    with Pool(4) as pool:
        for key, r, secs in pool.imap_unordered(_job, jobs):
            runs[key] = r
            print(f"  {key[1]:9s} {label(key[0]):30s} {secs:5.0f}s", flush=True)
        for key, r in pool.imap_unordered(_base_job, bjobs):
            base[key] = r
    pickle.dump(dict(runs=runs, base=base, at=datetime.now().isoformat(timespec="seconds")), open(out_pkl, "wb"))
    report(which)


def report(which: str) -> None:
    R = pickle.load(open(os.path.join(HERE, f"daily_count_{which}.pkl"), "rb"))
    runs, base = R["runs"], R["base"]
    eras = V.DISC_ERAS if which == "disc" else V.ALL_ERAS
    pd.set_option("display.width", 280)
    rows = []
    for c in CONFIGS:
        n = c[2]
        row, ok = {"config": label(c)}, True
        for u in V.STOCKS:
            for _, x in V.era_table({c: runs[(c, u)]}, base[(u, n)], eras).iterrows():
                row[f"{u[:4]}:{x['era']}"] = x["margin"]
                ok &= x["margin"] > 0
            if n is not None:
                row[f"vsFULL_{u[:4]}"] = V.cagr(runs[(c, u)]) - max(V.cagr(v) for v in base[(u, None)].values())
        ex = [(runs[(c, u)]["ret"] - base[(u, n)][max(V.EXISTING, key=lambda q: V.cagr(base[(u, n)][q]))]["ret"]).rename(u)
              for u in V.STOCKS]
        X = pd.concat(ex, axis=1).dropna().mean(axis=1)
        row["t_full"] = float(X.mean() / (X.std(ddof=1) / np.sqrt(len(X))))
        if which == "hold":
            e3 = lambda r: ss._era(r, "2020-01-01", None)      # noqa: E731
            row["pit_E3"] = V.cagr(e3(runs[(c, "dow_pit")])) - max(V.cagr(e3(v)) for v in base[("dow_pit", n)].values())
            row["etf"] = V.cagr(runs[(c, "etf_27")]) - max(V.cagr(v) for v in base[("etf_27", n)].values())
            row["VERDICT"] = ("ACCEPTED" if ok and row["pit_E3"] >= 0 and row["t_full"] >= T_BAR else
                              "UNPROVEN" if ok and row["pit_E3"] >= 0 else "REJECTED")
        for u in V.STOCKS:
            r = runs[(c, u)]
            row[f"names_{u[:4]}"] = f"{r['names'].mean():.1f} (min {r['names'].min()})"
            row[f"top_{u[:4]}"] = round(float(r["top"].mean()) * 100, 1)
        rows.append(row)
    best = {f"{u}@{n}": {e: max(V.EXISTING, key=lambda q: V.cagr(ss._era(base[(u, n)][q], a, b))) for e, a, b in eras}
            for u in V.STOCKS for n in (None, 15, 30)}
    print(f"\n══ PART B · portfolios ({'2007-19' if which == 'disc' else 'full, holdout'}, run {R['at']}) · margin over the "
          "best of EW/ERC/HRP at the same N per cell, %/yr net; vsFULL = full-span CAGR minus the full-universe best")
    print("best existing:", best)
    print(pd.DataFrame(rows).round(2).to_string(index=False))


def check() -> None:
    d = ss.load("nifty_50", holdout=False)
    X = panels(d)
    for k in VOTES + ("D", "S", "C"):
        v = X[k].stack()
        print(f"  {k:2s} range [{v.min():+.0f}, {v.max():+.0f}] mean {v.mean():+.2f} sd {v.std():.2f}")
    P = A.load("nifty_50")
    nm, t = "INFY", P["sig"].dropna().index[400]
    raw = daily_votes(P)
    print(f"  {nm} {t.date()}: ladX {P['ladX'].loc[t, nm]:+.2f} T {P['T'].loc[t, nm]:+.2f} prk {P['prk'].loc[t, nm]:.0f} "
          f"rMom {P['rMom'].loc[t, nm]:+.3f} → votes " + " ".join(f"{k}{raw[k].loc[t, nm]:+.0f}" for k in VOTES)
          + f" · D {raw['D'].loc[t, nm]:+.0f}")
    ctx = ss.Ctx(d, d["months"][100])
    for c in CONFIGS:
        w = style(ctx, c)
        print(f"  {label(c):30s} raw names>0 {int((w > 0).sum())}")
    for c in (("P", "C", 10), ("P", "C", 15), ("P", "C", 30)):
        r = ss.run(lambda x, c=c: style(x, c), d, c[2]).iloc[100]
        print(f"  N={c[2]}: held {int(r['names'])}, largest weight {r['top']:.3f}"
              + ("  ← the 10% cap at N ≤ 10 forces 1/N" if c[2] == 10 else ""))
    ctx = ss.Ctx(d, d["months"][100])
    w = style(ctx, ("P", "C", 30)).sort_values(ascending=False, kind="stable").head(30)
    w = w[w > 0] / w[w > 0].sum()
    print(f"  N=30 uncapped C/ΣC: top {w.iloc[0]:.3f} … bottom {w.iloc[-1]:.3f}, sum {w.sum():.3f}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    arg = sys.argv[2] if len(sys.argv) > 2 else "disc"
    {"check": check, "mechanism": lambda: mechanism(arg), "portfolio": lambda: portfolio(arg),
     "report": lambda: report(arg)}[cmd]()

"""
research/style_hunt6.py — style hunt, round six: follow what has been working (signal momentum, style momentum).

THE QUESTION (owner, 2026-12-22): "no not taking this fundamental route ... go more deep and logical, read 1000's of
literature first and then absorb, and then start ideating style for us"

THE LOGIC, FROM ROUND FIVE AND THE TIMING LITERATURE
═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
•   Round five: no price signal ranks the ETF book's sleeves with a stable sign — each worked in some years and
    reversed in others (2012-18 → 2020-25: low volatility +0.18 → −0.14, 52-week high +0.19 → −0.09). And the best
    of Equal Weight, ERC and HRP changes with the start date (round three: EW 43% / HRP 29% / ERC 28%).
•   A static rule cannot survive sign flips. A rule that FOLLOWS the sign can, if the flips are slow: if a signal
    that has worked for a year keeps working next month, weight the signals by their recent record; if the style
    that led for a year keeps leading, hold it.
•   The literature is split on exactly this. For: anomaly momentum (Seyhun & Xu 2020: last month's best anomalies
    beat the rest by ~60 bp a month; "anomaly returns show momentum, strongest over 4-8 weeks"), factor momentum
    (Gupta & Kelly 2019: 61 of 65 factors' own past returns predict them; Ehsani & Linnainmaa 2022), style
    momentum (Chen & De Bondt 2004 within the S&P 500; Barberis & Shleifer 2003's style investors), factor timing
    (Haddad, Kozak & Santosh 2020; Neuhierl et al. 2023, "Timing the factor zoo", 300+ factors). Against:
    Asness et al. 2017, "Factor timing is hard"; style momentum time-varying and state-dependent (China).
•   So, as in round five, the persistence is measured BEFORE a style is built, on 2012-18 only.

PRE-REGISTRATION (written and committed before the real run; the run happens once)
═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
1 · TWO SCREENS on the ETF book (21 index sleeves), discovery months 2013-01 → 2018-12 (a first year to build the
    trailing record). Months run from one rebalance (first session of the month) to the next.
    A  SIGNAL PERSISTENCE. Round five's twelve signals (style_hunt5.signals). Each month, each signal's IC = the
       Spearman correlation across sleeves between the signal and the sleeve's return to the next rebalance. Each
       month t: the cross-sectional slope of IC_t on the signals' mean IC over months t-12 … t-1 (12 signals).
       Persistence = the mean slope, Newey-West t (3 lags).
    B  STYLE PERSISTENCE. Monthly returns of EW / ERC / HRP as rebalanced (round two's books, 10 bp). Each month
       t: the return of the style with the best cumulative return over months t-12 … t-1, minus the mean of the
       three. Persistence = the mean, Newey-West t (3 lags).
    A screen PASSES at t ≥ 2.24 (one-sided 2.5% over the two screens). A style whose screen fails is ruled out
    whatever its results; both are still run and reported, for the record.

2 · THE STYLES.
    SIGMOM  (screen A) Each month: wₛ = the signal's mean IC over the last 12 months (needs ≥ 6), each signal as a
            cross-sectional z-score clipped at ±2; z = Σ wₛ·zₛ / Σ|wₛ|. Book ∝ ERC's capped book × exp(κ·z), κ =
            0.5, water-filled under the 10% cap to 100%.
    STYMOM  (screen B) Each month: the book of whichever of EW / ERC / HRP had the best cumulative return over
            the last 12 months (needs ≥ 6).

3 · THE BAR — round five's, unchanged, on what the screens never saw:
        H1 ETF 2020-26 strict on CAGR, XIRR, Sharpe, max drawdown against all three · H2 point in time from starts
        ≥ 2020 (12 months; to the end): ahead of the best from ≥ half the starts and positive mean margin, both ·
        H3 LIVE 28 starts held to 2026-12-22: the same · H4 FRESH: Sharpe and CAGR above the best baseline.
        WINNER = H1-H4 and p ≤ 0.05 / 2 (2020-26 Sharpe against the best baseline). ETF-BOOK WINNER = H1-H3.
    On LIVE the trailing record starts with the funds' first estimable month (2024-01: 252 sessions from the
    2023-01 data start), so the first starts use 6-8 months, as declared in §2.

PRE-STATED EXPECTATION. Round five's ICs flipped once between two seven-year halves — slow enough, perhaps, for a
12-month record to catch. On 21 sleeves the monthly IC is noisy (one month's IC has a standard error of ~0.23), so
screen A may not reach 2.24. Style persistence among three styles that are 0.98 correlated is likely small.

RESULT (run 2026-12-22, once; recorded after it)
═══════════════════════════════════════════════════
BOTH SCREENS FAIL, so both styles are ruled out; their results below confirm it. No style ships.

SCREENS, discovery 2013-18 (72 months):
    A signal persistence: mean slope of this month's IC on the last 12 months' +0.019, t +0.08. A signal's record
      over the past year says nothing about its next month on this book.
    B style persistence: the trailing-12-month best of EW / ERC / HRP earned −0.019%/month against the three's
      mean next month, t −0.30. The leading style does not keep leading.

THE STYLES, for the record (2020-26 / full span CAGR · Sharpe): SIGMOM 17.51 · 0.86 / 14.49 · 0.69; STYMOM
    18.25 · 0.90 / 14.75 · 0.69; ERC 18.10 · 0.92 / 14.91 · 0.73. Point in time, ahead of the best of the three:
    ETF 12 months from 2020 SIGMOM 19%, STYMOM 0%; to the end 21% / 0%; LIVE 7% / 0%. FRESH Sharpe 0.59 / 0.58
    against HRP 0.59.

WHAT SIX ROUNDS NOW SHOW. Rounds one-four: no risk formula beats the best of the three from most starts, and the
ones that win the long run do it by leaning to gold and the US. Round five: no price signal ranks the sleeves with a
stable sign. Round six: the signs do not persist month to month either, and neither does the lead among the three
styles. On this book the ordering of returns, of signals and of styles is, at these horizons, indistinguishable
from noise — which is the condition under which no price-based style can beat the best of Equal Weight, ERC and
HRP from most starts.

Run:   python research/style_hunt6.py synthetic | run | report
"""
from __future__ import annotations

import datetime as dt
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import etf_breadth_deploy as E                     # noqa: E402
import style_blends as sb                          # noqa: E402
import style_hunt as H1                            # noqa: E402
import style_hunt2 as H2                           # noqa: E402
import style_hunt3 as H3                           # noqa: E402
import style_hunt5 as H5                           # noqa: E402
import nco                                         # noqa: E402

RUN = os.path.join(HERE, "style_hunt6_run{}.pkl")
BASES = H3.BASES
CANDS = ("SIGMOM", "STYMOM")
ALL = BASES + CANDS
DISC = ("2013-01-01", "2019-01-01")
HOLD = "2020-01-01"
T_BAR = 2.24
KAPPA = 0.5
LOOK, MIN_LOOK = 12, 6
SEED = 20261226


# ══ PER-BOOK PANELS: signals at each rebalance, the realised IC to the next, the styles' monthly returns ═══════════
def panels(px, days, get_R, cash_g, B, cost, cash_r):
    """ICs and baseline monthly returns, indexed by rebalance day; S[i] the signal table at day i."""
    S, IC = {}, {}
    for k, i in enumerate(days):
        R = get_R(i)
        S[i] = H5.signals(px.iloc[: i + 1], R, cash_g)
        if k + 1 < len(days):
            j = days[k + 1]
            f = px[R.columns].iloc[j] / px[R.columns].iloc[i] - 1
            row = {}
            for s in H5.SIGNALS:
                v = S[i][s]
                ok = v.notna() & f.notna()
                row[s] = spearmanr(v[ok], f[ok])[0] if ok.sum() >= 5 else np.nan
            IC[i] = row
    IC = pd.DataFrame(IC).T
    nav = {k: H2.simulate(px, days, B[k], cash_r, cost)["nav"] for k in BASES}
    reb = px.index[days]
    M = pd.DataFrame({k: nav[k].reindex(reb).to_numpy() for k in BASES}, index=days)
    MR = (M.shift(-1) / M - 1).iloc[:-1]                       # return from day i to the next rebalance
    return S, IC, MR


def trailing(df: pd.DataFrame, i: int, days: list) -> pd.DataFrame:
    """Rows of df (indexed by rebalance day) for the LOOK months before day i — all realised by day i."""
    k = days.index(i)
    prev = [d for d in days[max(0, k - LOOK): k] if d in df.index]
    return df.loc[prev]


def screens(IC, MR, days, px):
    a, b = pd.Timestamp(DISC[0]), pd.Timestamp(DISC[1])
    slopes, gaps = [], []
    for i in days:
        if not (a <= px.index[i] < b) or i not in IC.index or i not in MR.index:
            continue
        tr = trailing(IC, i, days)
        if len(tr) < LOOK:
            continue
        x, y = tr.mean(), IC.loc[i]
        ok = x.notna() & y.notna()
        xc = x[ok] - x[ok].mean()
        slopes.append(float((xc * (y[ok] - y[ok].mean())).sum() / (xc * xc).sum()))
        trm = trailing(MR, i, days)
        win = (1 + trm).prod().idxmax()
        gaps.append(float(MR.loc[i, win] - MR.loc[i].mean()))
    return dict(A=dict(mean=np.mean(slopes), t=H5.newey_west_t(np.array(slopes), 3), n=len(slopes)),
                B=dict(mean=np.mean(gaps) * 100, t=H5.newey_west_t(np.array(gaps), 3), n=len(gaps)))


def cand_books(px, days, S, IC, MR, B, get_R):
    W = {k: {i: B[k][i] for i in days} for k in BASES}
    W["SIGMOM"], W["STYMOM"] = {}, {}
    for i in days:
        R = get_R(i)
        tr = trailing(IC, i, days)
        base = B["ERC"][i].reindex(R.columns).fillna(0.0)
        if len(tr) >= MIN_LOOK:
            w = tr.mean().fillna(0.0)
            Z = pd.DataFrame({s: H5.zscore(S[i][s]) for s in H5.SIGNALS}).fillna(0.0)
            z = (Z * w).sum(axis=1) / max(w.abs().sum(), 1e-12)
        else:
            z = pd.Series(0.0, index=R.columns)
        W["SIGMOM"][i] = H2.capfill(base * np.exp(KAPPA * z.reindex(R.columns).fillna(0.0)), 1.0) \
            .reindex(px.columns).fillna(0.0)
        trm = trailing(MR, i, days)
        pick = (1 + trm).prod().idxmax() if len(trm) >= MIN_LOOK else "ERC"
        W["STYMOM"][i] = B[pick][i]
    return W


# ══ RUN ════════════════════════════════════════════════════════════════════════════════════════════════════════════
def book(name, px, cash_r, days, B, get_R, cost, eras, pit=True):
    cash_g = (1 + cash_r).cumprod()
    S, IC, MR = panels(px, days, get_R, cash_g, B, cost, cash_r)
    W = cand_books(px, days, S, IC, MR, B, get_R)
    sims = {k: H2.simulate(px, days, W[k], cash_r, cost) for k in ALL}
    reb = px.index[days]
    out = dict(IC=IC, MR=MR, weights=W, cash_r=cash_r, nav={k: sims[k]["nav"] for k in ALL},
               turnover={k: sims[k]["turnover"] for k in ALL})
    if eras:
        out["stats"] = {k: {e: H1.era_stats(sims[k]["nav"], cash_r, reb, a, b) for e, a, b in eras} for k in ALL}
    if pit:
        H3.ALL = ALL
        out["pit12"] = H3.pit(px, cash_g, days, W, 252)
        out["pitend"] = H3.pit(px, cash_g, days, W, None)
    return out


def run(synthetic_mode: bool = False) -> None:
    path = RUN.format("_synthetic" if synthetic_mode else "")
    if os.path.exists(path) and not synthetic_mode:
        raise SystemExit(f"{path} exists: the real run happens once.")
    t0 = time.time()
    R2 = pickle.load(open(H2.RUN.format(""), "rb"))
    D, F, L = pickle.load(open(E.DATA, "rb")), pickle.load(open(H2.FRESH, "rb")), pickle.load(open(H3.LIVE, "rb"))
    epx, fpx, lpx = D["px"], F["px"], L["px"].ffill(limit=5)
    if synthetic_mode:
        rng = np.random.default_rng(11)

        def rw(p):
            r = rng.normal(0.0004, 0.012, p.shape) + rng.normal(0, 0.007, (len(p), 1))
            return pd.DataFrame(100 * np.exp(np.cumsum(r, 0)), index=p.index, columns=p.columns).where(p.notna())
        epx, fpx, lpx = rw(epx), rw(fpx), rw(lpx)
    out = {}
    for name, px, cash_r in (("ETF", epx, H1.cash_returns(epx.index, H1.SPREAD)),
                             ("FRESH", fpx, H2.tbill_returns(F["irx"]))):
        days = sorted(R2[name]["weights"]["EW"])
        B = {k: R2[name]["weights"][k] for k in BASES}
        rets = px.pct_change()
        out[name] = book(name, px, cash_r, days, B, lambda i, r=rets: H2.full(r, i, 252),
                         H2.UNIVERSES[name]["cost"], H2.UNIVERSES[name]["eras"])
        print(f"{name}: {time.time() - t0:.0f}s")
    out["screens"] = screens(out["ETF"]["IC"], out["ETF"]["MR"], sorted(R2["ETF"]["weights"]["EW"]), epx)
    print("screens:", out["screens"])
    # LIVE: baseline books monthly from 2024-01 (the funds' first estimable month), as the app builds them.
    H3.LIVE_FROM = "2024-01-01"
    H3.CANDS, H3.ALL, H3.FN = (), BASES, {}
    Wb, ldays = H3.live_books(lpx)
    cols = np.array(lpx.columns)
    snaps = [(t, pd.DataFrame({"symbol": cols, "price": lpx.loc[t].to_numpy()})) for t in lpx.index]

    def live_R(i):
        hist = snaps[max(0, i - sb.PANEL + 1): i + 1]
        prices = [s for s, p in zip(cols, lpx.iloc[i]) if np.isfinite(p)]
        return nco.build_returns_matrix(hist, symbols=prices, lookback=252)
    lcash = H1.cash_returns(lpx.index, H1.SPREAD)
    lv = book("LIVE", lpx, lcash, ldays, Wb, live_R, H2.UNIVERSES["ETF"]["cost"], None, pit=False)
    starts = [i for i in ldays if lpx.index[i] >= pd.Timestamp("2024-09-01")]
    H3.ALL = ALL
    lv["pit"] = H3.pit(lpx, (1 + lcash).cumprod(), starts, lv["weights"], None)
    out["LIVE"] = lv
    print(f"LIVE: {time.time() - t0:.0f}s")
    out["passed"] = {k: v["t"] >= T_BAR for k, v in out["screens"].items()}
    if not synthetic_mode:
        verdict(out)
    out.update(synthetic=synthetic_mode, at=dt.datetime.now().isoformat(timespec="seconds"))
    pickle.dump(out, open(path, "wb"))
    report(path)


def verdict(out: dict) -> None:
    st, fs = out["ETF"]["stats"], out["FRESH"]["stats"]
    hold = pd.Timestamp(HOLD)
    p12 = out["ETF"]["pit12"][out["ETF"]["pit12"].index >= hold]
    pend = out["ETF"]["pitend"][out["ETF"]["pitend"].index >= hold]
    best_h = max(BASES, key=lambda k: st[k]["H"]["sharpe"])
    dr = {k: out["ETF"]["nav"][k].pct_change().dropna() for k in ALL}
    dr = {k: v[v.index >= hold] for k, v in dr.items()}
    cash = out["ETF"]["cash_r"].reindex(dr["EW"].index)
    rng = np.random.default_rng(SEED)
    V = {}
    for k, scr in (("SIGMOM", "A"), ("STYMOM", "B")):
        h1 = H2.strict(st, k, "H")
        a, b, c = H3.pit_pass(p12, k), H3.pit_pass(pend, k), H3.pit_pass(out["LIVE"]["pit"], k)
        h4 = (fs[k]["ALL"]["sharpe"] > max(fs[x]["ALL"]["sharpe"] for x in BASES) and
              fs[k]["ALL"]["cagr"] > max(fs[x]["ALL"]["cagr"] for x in BASES))
        p = H1.sharpe_test(dr[k], dr[best_h], cash, rng)
        core = out["passed"][scr] and h1 and a["ok"] and b["ok"] and c["ok"]
        V[k] = dict(screen=out["passed"][scr], h1=h1, pit12=a, pitend=b, live=c, h4=h4, p=p,
                    tag="WINNER" if core and h4 and p <= 0.05 / 2 else "ETF-BOOK WINNER" if core else "—")
    out["verdict"], out["best_h"] = V, best_h


def report(path: str = RUN.format("")) -> None:
    R = pickle.load(open(path, "rb"))
    sc = R["screens"]
    print(f"\nSCREENS (discovery {DISC[0]} → {DISC[1]}; pass t ≥ {T_BAR})")
    print(f"    A signal persistence: mean slope {sc['A']['mean']:+.3f}, t {sc['A']['t']:+.2f}, {sc['A']['n']} months"
          f" → {'PASS' if R['passed']['A'] else 'fail'}")
    print(f"    B style persistence:  winner − mean {sc['B']['mean']:+.3f}%/month, t {sc['B']['t']:+.2f}, "
          f"{sc['B']['n']} months → {'PASS' if R['passed']['B'] else 'fail'}")
    print("    (the styles are reported below whether or not their screen passed; a failed screen rules them out)")
    hold = pd.Timestamp(HOLD)
    for u, eras in (("ETF", ("H", "ALL")), ("FRESH", ("ALL",))):
        st = R[u].get("stats")
        if not st:
            continue
        for e in eras:
            if e not in st["EW"]:
                continue
            print(f"\n{u} {e}  {'style':<8}{'CAGR':>7}{'XIRR':>7}{'Sharpe':>8}{'MaxDD':>8}{'turn':>6}")
            for k in ALL:
                s = st[k][e]
                print(f"        {k:<8}{s['cagr']:7.2f}{s['xirr']:7.2f}{s['sharpe']:8.2f}{s['mdd']:8.1f}"
                      f"{R[u]['turnover'][k]:6.2f}")
    for lab, df in (("ETF held 12 months, starts ≥ 2020", R["ETF"]["pit12"]),
                    ("ETF held to the end, starts ≥ 2020", R["ETF"]["pitend"]),
                    ("LIVE held to 2026-12-22", R["LIVE"]["pit"])):
        df = df[df.index >= hold] if "ETF" in lab else df
        print(f"\nPOINT IN TIME · {lab} · {len(df)} starts")
        for k in ALL:
            m = df[k] - df["best"]
            print(f"        {k:<8} mean {df[k].mean():7.2f}  ahead of best {(m > 0).mean():5.0%}"
                  f"  margin {m.mean():+6.2f}  · vs EW {(df[k] > df['EW']).mean():4.0%} "
                  f"ERC {(df[k] > df['ERC']).mean():4.0%} HRP {(df[k] > df['HRP']).mean():4.0%}")
    if "verdict" in R:
        print(f"\nVERDICT (2020-26 best-Sharpe baseline {R['best_h']}; p ≤ 0.025)")
        for k, v in R["verdict"].items():
            print(f"    {k:<7} screen {v['screen']!s:<5} H1 {v['h1']!s:<5} H2-12m {v['pit12']['ok']!s:<5} "
                  f"H2-end {v['pitend']['ok']!s:<5} H3 {v['live']['ok']!s:<5} H4 {v['h4']!s:<5} p {v['p']:.4f}"
                  f" → {v['tag']}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    {"synthetic": lambda: run(True), "run": lambda: run(False), "report": lambda: report()}[cmd]()

"""
research/style_hunt3.py — style hunt, round three: six more literature styles, judged on the point-in-time test.

THE QUESTION (owner, 2026-12-22, after HERC was removed in v13.2.1)
    "go back to research mode, scrape SSRN in exhaustive manner for something that works for us in identifying a
    style that wins, including the point in time test that we did. FIND IT!"

    The point-in-time test the owner ran: build each style's book on the live ETF universe on a chosen date, hold it
    unchanged to today, and see which book is worth most. HERC, the round-two candidate, lost that test on every
    start since February 2026 (CHANGELOG 13.2.1).

PRE-REGISTRATION (written and committed before the real run; the run happens once)
═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════

1 · WHAT IS ALREADY RULED OUT IN THIS REPO, AND NOT RE-TESTED. Inverse volatility and minimum variance (shipped
    research), max diversification (withdrawn), RMT-cleaned ERC and spectral-cluster parity (v14 — the closest thing
    to López de Prado, Lipton & Balasubramanian's 2026 "Spectral Risk Parity"), minimum-torsion bets, network
    periphery, universal portfolios (v14), five dynamical ideas (v15), regime selection, the Anumaan family, blends of
    HRP and EW (style_blends), SMA10 / absolute-momentum / volatility-target overlays and PAA (round one), HERC, MCA,
    AAA, EAA and Clare et al.'s trend-filtered risk parity (round two).

2 · SIX CANDIDATES — every one finds its book from prices alone (no list to maintain when constituents change).
    Rebalanced on the first session of each month; 10% cap per name, as the app.
        SCHUR   Schur-complementary allocation (Cotton 2024, arXiv 2411.05807), γ = 0.5: halfway between HRP and
                minimum variance. Names ordered by the single-linkage tree of the correlation distance; the order is
                halved recursively; each half's block of the Ledoit-Wolf covariance is replaced by
                A − γ·B·D⁻¹·Bᵀ (and D − γ·Bᵀ·A⁻¹·B), so a half's internal weights see what the other half hedges;
                the two halves split capital inversely to their book's variance on the augmented blocks. The weights
                are then capped (the pipeline's top-N + cap, sb.cut).
        DRP     Downside risk parity: equal risk contribution on the semicovariance (Estrada 2008; risk budgeting
                under general risk measures, Asimit, Peng, Tunaru & Zhou 2023): Σ⁻ = Rₘᵀ Rₘ / T, Rₘ = min(r, 0),
                252 sessions; nco.erc_weights; capped.
        G52     52-week-high tilt (George & Hwang 2004, Journal of Finance; industry version, the same authors):
                ERC's capped book × (price / 252-session high)⁴, water-filled under the cap to 100%.
        FIP     "Frog in the pan" momentum (Da, Gurun & Warachka 2014, Review of Financial Studies): 12-1-month
                momentum PRET; information discreteness ID = sign(PRET) · (%negative − %positive daily returns over
                the same window). Score = rank of PRET + rank of −ID (the smooth winners first); hold the 10
                best-scored names at 10% each. (Amended after the synthetic run, before the real one: the first
                form — top half by PRET, ∝ (1 / volatility)(1 − ID) under the cap — put 10% in each of ten names on
                19- and 21-fund books, the same book as IMOM.)
        IMOM    Industry momentum through ETFs (Moskowitz & Grinblatt 1999; Fieberg, Hesse & Poddig / "Industry
                momentum: an exchange-traded funds approach", Accounting & Finance 2021): the 10 names with the
                highest 12-1-month return, 10% each (fewer than 10 → the rest in cash).
        ENS     Averaging of rules (Tu & Zhou 2011 "Markowitz meets Talmud"; Füss, Glück, Koeppel & Miebs, SSRN
                4714463): ⅓ Equal Weight + ⅓ ERC + ⅓ HRP, each as the app builds it.
    Cash earns the round-one rate (RBI repo − 0.25) on the Indian books, the 13-week T-bill on FRESH.

3 · THREE BOOKS AND FOUR TESTS. Baselines EW / ERC / HRP exactly as the app builds them (the ETF and FRESH baseline
    weights are round two's, reused from style_hunt2_run.pkl; LIVE's are rebuilt by nco.compute_nco_portfolio).
    T1  LONG RUN, ETF book (21 index sleeves, 2012-01 → 2026-12, monthly, 10 bp): CAGR, SIP XIRR, Sharpe and max
        drawdown over the full span, each better than all three baselines (strict); Sharpe ahead of the best
        baseline in at least two of the eras D1 2012-15, D2 2016-19, H 2020-26.
    T2  POINT IN TIME, ETF book: from every monthly rebalance, the book bought and held, untouched, (a) for 12
        months and (b) to the book's last session. The candidate's return minus the BEST of the three baselines'
        from the same start. Pass: ahead of the best in at least half the starts AND a positive mean margin, in
        both (a) and (b).
    T3  POINT IN TIME, LIVE (the owner's test): the 30 funds of universe.ETF_UNIVERSE as listed (Yahoo closes,
        fetched 2026-12-22, saved as style_hunt3_live.pkl), the first session of each month from 2024-09 to 2026-12
        (28 starts), held to the last close, 2026-12-22. Eligibility as the app (nco.build_returns_matrix, 252
        sessions); baselines at 30 positions. Pass: ahead of the best of the three in at least half the starts AND a
        positive mean margin.
    T4  FRESH BOOK (round two's 19 global ETFs, 2008-01 → 2026-12, 3 bp): Sharpe and CAGR over the full span above
        the best baseline's.

4 · THE VERDICT, fixed now.
        WINNER            passes T1, T2, T3 and T4, and its full-span ETF Sharpe beats the best baseline's at
                          bootstrap p ≤ 0.05 / 6 (stationary bootstrap, round one's sharpe_test).
        ETF-BOOK WINNER   passes T1, T2 and T3 (the owner's book and test) but not T4 or the p — would ship only
                          stated as such.
        —                 otherwise.
    No candidate is re-tuned after the run. A synthetic run (random-walk prices) checks the code before the freeze.

PRE-STATED EXPECTATION. The point-in-time test is the hard one: from a single start a book wins or loses on its one or
two largest bets, and beating the best of three alternatives from most starts needs a lead that is not one bet. The
momentum styles (FIP, IMOM, G52) should do best where trends persisted (2020-24) and worst at reversals (the 2026
metals fall); ENS cannot beat the best of its own members from most starts; SCHUR and DRP sit near ERC/HRP.

RESULT (run 2026-12-22, once; recorded after it)
═══════════════════════════════════════════════════
NO WINNER AND NO ETF-BOOK WINNER. All six fail T1, T2 and T3; FIP and IMOM pass T4 only.

T1 · ETF book 2012-26 (CAGR · XIRR · Sharpe · MaxDD): EW 14.16 · 14.46 · 0.61 · −34.6; ERC 14.91 · 15.11 · 0.73 ·
    −30.7; HRP 14.50 · 14.41 · 0.72 · −30.0. Closest: G52 14.85 · 14.85 · 0.74 · −30.1 (Sharpe ahead in D1 and
    H, not D2; CAGR and XIRR short of ERC; p 0.37). DRP 14.73 · 0.71; FIP 14.73 · 0.62; ENS 14.54 · 0.69;
    SCHUR 14.21 · 0.67; IMOM 13.59 · 0.55.
T2 · point in time, ETF book (share of starts ahead of the best of EW/ERC/HRP · mean margin, points):
        held 12 months (168 starts)   IMOM 41% −2.07 · FIP 39% −2.18 · G52 31% −1.59 · SCHUR 16% · DRP 4% · ENS 0%
        held to the end (180 starts)  IMOM 37% −7.38 · G52 34% −2.29 · FIP 32% · SCHUR 9% · DRP 9% · ENS 0%
T3 · point in time, LIVE 30 funds, 28 starts held to 2026-12-22: FIP 50% but margin −1.21; IMOM 46% −1.00;
    SCHUR 29% −0.26; G52 25% −0.57; DRP and ENS 0%. Mean return: HRP 11.53, SCHUR 11.52, G52 11.21, EW 10.11.
T4 · FRESH 2008-26: FIP 9.23%/yr, Sharpe 0.61 and IMOM 9.03 / 0.60 above every baseline (best EW 7.72 / HRP
    0.59), at max drawdown −38.0 and −28.5 and 1.7-2.0x turnover a year; G52 Sharpe 0.60 at CAGR 6.78.

WHY THE POINT-IN-TIME BAR IS SO HARD (post hoc, decides nothing). "Ahead of the best of the three" is ahead of
an oracle that picks the winning baseline after the fact. No baseline passes it either: on the ETF book held 12
months the best of three was EW from 43% of starts, HRP 29%, ERC 28%; held to the end ERC 37%, HRP 37%, EW 26%;
on LIVE, HRP 79%. Against ONE baseline at a time, G52 beat ERC from 59% of 12-month starts and HRP from 60%, EW
from 67% of hold-to-end starts, and EW 79% / ERC 68% on LIVE, but HRP only 29% there. A rule close to the three
beats each about half the time; beating the best of the three from most starts needs a different book, and the
different books here (FIP, IMOM) won big in some starts and lost big in others: mean margins all negative.

VERDICT: nothing ships. Equal Weight, ERC and HRP remain the styles. The one idea that improves the long-run
record a little (G52: ERC tilted toward names near their 52-week high) is within noise of ERC (p 0.37).

Run:   python research/style_hunt3.py synthetic | run | report
"""
from __future__ import annotations

import datetime as dt
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import etf_breadth_deploy as E                     # noqa: E402
import style_blends as sb                          # noqa: E402
import style_hunt as H1                            # noqa: E402
import style_hunt2 as H2                           # noqa: E402
import nco                                         # noqa: E402

RUN = os.path.join(HERE, "style_hunt3_run{}.pkl")
LIVE = os.path.join(HERE, "style_hunt3_live.pkl")
BASES = ("EW", "ERC", "HRP")
CANDS = ("SCHUR", "DRP", "G52", "FIP", "IMOM", "ENS")
ALL = BASES + CANDS
CAP = sb.CAP
SEED = 20261224
GAMMA = 0.5
LIVE_FROM, LIVE_POS = "2024-09-01", 30


# ══ CANDIDATES — each takes the price panel P (rows to the rebalance session inclusive), the 252-session returns R
#    of the eligible names, and the three baseline books over P's columns; returns weights over P's columns. ══════════
def _order(corr: np.ndarray) -> list:
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform
    d = nco.correlation_distance(corr)
    return list(leaves_list(linkage(squareform(d, checks=False), method="single")))


def _schur(S: np.ndarray, gamma: float) -> np.ndarray:
    n = S.shape[0]
    if n == 1:
        return np.ones(1)
    m = n // 2
    A, D, B = S[:m, :m], S[m:, m:], S[:m, m:]
    Ac = A - gamma * B @ np.linalg.solve(D, B.T)
    Dc = D - gamma * B.T @ np.linalg.solve(A, B)
    Ac, Dc = (Ac + Ac.T) / 2, (Dc + Dc.T) / 2
    wa, wd = _schur(Ac, gamma), _schur(Dc, gamma)
    va, vd = max(wa @ Ac @ wa, 1e-18), max(wd @ Dc @ wd, 1e-18)
    a = 1.0 - va / (va + vd)
    return np.concatenate([a * wa, (1.0 - a) * wd])


def schur(P, R, B):
    cov = nco.ledoit_wolf(R.to_numpy())
    o = _order(np.corrcoef(R.to_numpy(), rowvar=False))
    w = np.zeros(len(o))
    w[o] = _schur(cov[np.ix_(o, o)], GAMMA)
    w = np.clip(w, 0.0, None)
    return _capped(pd.Series(w / w.sum(), index=R.columns), P)


def drp(P, R, B):
    X = np.minimum(R.to_numpy(), 0.0)
    S = X.T @ X / len(X)
    return _capped(pd.Series(nco.erc_weights(S), index=R.columns), P)


def g52(P, R, B):
    hi = P.iloc[-252:].max()
    near = (P.iloc[-1] / hi).reindex(B["ERC"].index)
    return H2.capfill(B["ERC"] * near.fillna(0.0) ** 4, 1.0).reindex(P.columns).fillna(0.0)


def _mom(P, R):
    ok = [c for c in R.columns if np.isfinite(P[c].iloc[-253]) and np.isfinite(P[c].iloc[-22])]
    return (P[ok].iloc[-22] / P[ok].iloc[-253] - 1.0).dropna()


def fip(P, R, B):
    mom = _mom(P, R)
    r = P[mom.index].pct_change().iloc[-252:-21]
    ID = np.sign(mom) * ((r < 0).mean() - (r > 0).mean())
    score = mom.rank() + (-ID).rank()
    top = score.sort_values(ascending=False, kind="stable").head(10).index
    return H2.capfill(pd.Series(1.0, index=top), 1.0).reindex(P.columns).fillna(0.0)


def imom(P, R, B):
    mom = _mom(P, R)
    top = mom.sort_values(ascending=False, kind="stable").head(10).index
    return H2.capfill(pd.Series(1.0, index=top), 1.0).reindex(P.columns).fillna(0.0)


def ens(P, R, B):
    return ((B["EW"] + B["ERC"] + B["HRP"]) / 3.0).reindex(P.columns).fillna(0.0)


def _capped(w: pd.Series, P) -> pd.Series:
    return sb.cut(w.sort_values(ascending=False, kind="stable"), None).reindex(P.columns).fillna(0.0)


FN = dict(SCHUR=schur, DRP=drp, G52=g52, FIP=fip, IMOM=imom, ENS=ens)


# ══ BOOKS ══════════════════════════════════════════════════════════════════════════════════════════════════════════
def cand_weights(px: pd.DataFrame, days: list, B: dict) -> dict:
    rets = px.pct_change()
    W = {k: {} for k in ALL}
    for i in days:
        R = H2.full(rets, i, 252)
        base = {k: B[k][i] for k in BASES}
        for k in BASES:
            W[k][i] = base[k]
        for k in CANDS:
            W[k][i] = FN[k](px.iloc[: i + 1], R, base)
    return W


def hold(pf: pd.DataFrame, cash_g: pd.Series, w: pd.Series, i: int, j: int) -> float:
    """Return of the book w bought at session i and held untouched to session j (pf: prices carried forward, so a
    name with no later price is valued at its last)."""
    p0, p1 = pf.iloc[i], pf.iloc[j]
    g = (p1 / p0).where(w > 0, 0.0).fillna(0.0)
    c = 1.0 - w.sum()
    return float((w * g).sum() + c * cash_g.iloc[j] / cash_g.iloc[i] - 1.0) * 100


def pit(px, cash_g, days, W, horizon) -> pd.DataFrame:
    """Point in time: from every start, each style's buy-and-hold return to start + horizon (None = the last session)."""
    rows = []
    pf = px.ffill()
    last = len(px) - 1
    for i in days:
        j = last if horizon is None else i + horizon
        if j > last:
            continue
        rows.append({"start": px.index[i], **{k: hold(pf, cash_g, W[k][i], i, j) for k in ALL}})
    df = pd.DataFrame(rows).set_index("start")
    df["best"] = df[list(BASES)].max(axis=1)
    return df


def pit_pass(df: pd.DataFrame, k: str) -> dict:
    m = df[k] - df["best"]
    return dict(share=float((m > 0).mean()), mean=float(m.mean()), n=int(len(m)),
                ok=bool((m > 0).mean() >= 0.5 and m.mean() > 0))


def live_books(px: pd.DataFrame) -> pd.DataFrame:
    cols = np.array(px.columns)
    snaps = [(t, pd.DataFrame({"symbol": cols, "price": px.loc[t].to_numpy()})) for t in px.index]
    idx = pd.Series(range(len(px)), index=px.index)
    idx = idx[idx.index >= LIVE_FROM]
    starts = idx.groupby([idx.index.year, idx.index.month]).first().tolist()
    W = {k: {} for k in ALL}
    for i in starts:
        hist = snaps[max(0, i - sb.PANEL + 1): i + 1]
        prices = {s: float(p) for s, p in zip(cols, px.iloc[i]) if np.isfinite(p)}
        base = {}
        for k in BASES:
            b = nco.compute_nco_portfolio(hist, prices, 2.5e6, LIVE_POS, method=sb.METHOD[k], max_pos_pct=CAP)
            w = pd.Series(b["weightage_pct"].to_numpy() / 100.0, index=b["symbol"].astype(str))
            base[k] = (w / w.sum()).reindex(cols).fillna(0.0)
            W[k][i] = base[k]
        R = nco.build_returns_matrix(hist, symbols=list(prices), lookback=252)
        P = px.iloc[: i + 1]
        for k in CANDS:
            W[k][i] = FN[k](P, R, base)
    return W, starts


# ══ RUN ════════════════════════════════════════════════════════════════════════════════════════════════════════════
def book_tests(name, px, cash_r, days, B, eras, cost) -> dict:
    t0 = time.time()
    W = cand_weights(px, days, B)
    for k, v in W.items():
        for w in v.values():
            assert w.sum() <= 1 + 1e-9 and w.min() >= -1e-12 and w.max() <= CAP + 1e-9, (name, k)
    sims = {k: H2.simulate(px, days, W[k], cash_r, cost) for k in ALL}
    reb = px.index[days]
    st = {k: {e: H1.era_stats(sims[k]["nav"], cash_r, reb, a, b) for e, a, b in eras} for k in ALL}
    cash_g = (1.0 + cash_r).cumprod()
    out = dict(stats=st, nav={k: sims[k]["nav"] for k in ALL}, turnover={k: sims[k]["turnover"] for k in ALL},
               weights=W, cash_r=cash_r)
    if name == "ETF":
        out["pit12"] = pit(px, cash_g, days, W, 252)
        out["pitend"] = pit(px, cash_g, days, W, None)
    print(f"{name}: {len(days)} rebalances, {time.time() - t0:.0f}s")
    return out


def run(synthetic_mode: bool = False) -> None:
    path = RUN.format("_synthetic" if synthetic_mode else "")
    if os.path.exists(path) and not synthetic_mode:
        raise SystemExit(f"{path} exists: the real run happens once.")
    R2 = pickle.load(open(H2.RUN.format(""), "rb"))
    D = pickle.load(open(E.DATA, "rb"))
    F = pickle.load(open(H2.FRESH, "rb"))
    L = pickle.load(open(LIVE, "rb"))
    epx, fpx, lpx = D["px"], F["px"], L["px"]
    rng = np.random.default_rng(5)

    def rw(p):
        r = rng.normal(0.0004, 0.012, p.shape) + rng.normal(0, 0.007, (len(p), 1))
        return pd.DataFrame(100 * np.exp(np.cumsum(r, 0)), index=p.index, columns=p.columns).where(p.notna())
    if synthetic_mode:
        epx, fpx, lpx = rw(epx), rw(fpx), rw(lpx)
    out = {}
    for name, px, cash_r in (("ETF", epx, H1.cash_returns(epx.index, H1.SPREAD)),
                             ("FRESH", fpx, H2.tbill_returns(F["irx"]))):
        U = H2.UNIVERSES[name]
        days = sorted(R2[name]["weights"]["EW"])
        B = {k: R2[name]["weights"][k] for k in BASES}
        if synthetic_mode:                           # baselines rebuilt on the synthetic prices (a short span)
            days = days[-24:]
            B = H1.base_weights(px, days)
        eras = U["eras"] if not synthetic_mode else (("ALL", str(px.index[days[0]].date()), "2027-01-01"),)
        out[name] = book_tests(name, px, cash_r, days, B, eras, U["cost"])
    t0 = time.time()
    lpx = lpx.ffill(limit=5)
    Wl, starts = live_books(lpx)
    cash_l = (1.0 + H1.cash_returns(lpx.index, H1.SPREAD)).cumprod()
    out["LIVE"] = dict(weights=Wl, pit=pit(lpx, cash_l, starts, Wl, None))
    print(f"LIVE: {len(starts)} starts, {time.time() - t0:.0f}s")
    if not synthetic_mode:
        verdict(out)
    out.update(synthetic=synthetic_mode, at=dt.datetime.now().isoformat(timespec="seconds"))
    pickle.dump(out, open(path, "wb"))
    report(path)


def verdict(out: dict) -> None:
    st, fs = out["ETF"]["stats"], out["FRESH"]["stats"]
    best_e = max(BASES, key=lambda k: st[k]["ALL"]["sharpe"])
    best_f_s = max(fs[b]["ALL"]["sharpe"] for b in BASES)
    best_f_c = max(fs[b]["ALL"]["cagr"] for b in BASES)
    dr = {k: out["ETF"]["nav"][k].pct_change().dropna() for k in ALL}
    cash = out["ETF"]["cash_r"].reindex(dr["EW"].index)
    rng = np.random.default_rng(SEED)
    V = {}
    for k in CANDS:
        t1 = H2.strict(st, k, "ALL") and sum(
            st[k][e]["sharpe"] > max(st[b][e]["sharpe"] for b in BASES) for e in ("D1", "D2", "H")) >= 2
        a, b = pit_pass(out["ETF"]["pit12"], k), pit_pass(out["ETF"]["pitend"], k)
        c = pit_pass(out["LIVE"]["pit"], k)
        t4 = fs[k]["ALL"]["sharpe"] > best_f_s and fs[k]["ALL"]["cagr"] > best_f_c
        p = H1.sharpe_test(dr[k], dr[best_e], cash, rng)
        core = t1 and a["ok"] and b["ok"] and c["ok"]
        tag = "WINNER" if core and t4 and p <= 0.05 / len(CANDS) else "ETF-BOOK WINNER" if core else "—"
        V[k] = dict(t1=t1, pit12=a, pitend=b, live=c, t4=t4, p=p, tag=tag)
    out["verdict"], out["etf_best"] = V, best_e


def report(path: str = RUN.format("")) -> None:
    R = pickle.load(open(path, "rb"))
    for u in ("ETF", "FRESH"):
        st = R[u]["stats"]
        for e in st["EW"]:
            print(f"\n{u} {e}  {'style':<7}{'CAGR':>7}{'XIRR':>7}{'Sharpe':>8}{'MaxDD':>8}{'vol':>6}{'turn':>6}")
            for k in ALL:
                s = st[k][e]
                print(f"        {k:<7}{s['cagr']:7.2f}{s['xirr']:7.2f}{s['sharpe']:8.2f}{s['mdd']:8.1f}{s['vol']:6.1f}"
                      f"{R[u]['turnover'][k]:6.2f}")
    tests = [("ETF", "pit12", "12 months"), ("ETF", "pitend", "to the end")] if "pit12" in R["ETF"] else []
    for u, key, lab in tests + [("LIVE", "pit", "to 2026-12-22")]:
        df = R[u][key]
        print(f"\nPOINT IN TIME · {u} · held {lab} · {len(df)} starts — share of starts ahead of the best of "
              f"EW/ERC/HRP, mean margin (points)")
        for k in ALL:
            m = df[k] - df["best"]
            print(f"        {k:<7} mean return {df[k].mean():7.2f}   ahead of best {(m > 0).mean():5.0%}   "
                  f"margin {m.mean():+6.2f}")
    if "verdict" in R:
        print(f"\nVERDICT (ETF best-Sharpe baseline {R['etf_best']}; Bonferroni p ≤ {0.05 / len(CANDS):.4f})")
        for k, v in R["verdict"].items():
            print(f"    {k:<6} T1 {v['t1']!s:<5} T2-12m {v['pit12']['ok']!s:<5} T2-end {v['pitend']['ok']!s:<5} "
                  f"T3 live {v['live']['ok']!s:<5} T4 fresh {v['t4']!s:<5} p {v['p']:.4f} → {v['tag']}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    {"synthetic": lambda: run(True), "run": lambda: run(False), "report": lambda: report()}[cmd]()

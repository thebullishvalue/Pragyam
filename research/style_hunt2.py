"""
research/style_hunt2.py — the style hunt, round two: literature styles that group the book themselves, judged on a
universe no study in this repository has run.

THE QUESTION (owner, 2026-12-22, after research/style_hunt.py)
    "Research more and find a winner, run multiple literature research backed ideas and find one winner. This grouping
    is fine but if I change the constituents it will need manual work to group again, not logical. Research more,
    scrape through SSRN and find literature ideas that can achieve our find."

WHERE ROUND ONE LEFT IT. Group risk parity (GRP: equal risk across India, metals and US, grouped by hand) was STRICT
on the 2020-26 holdout — ahead of EW, ERC and HRP on CAGR, SIP XIRR, Sharpe and drawdown — but UNPROVEN (p 0.40),
and level with ERC over 2012-26. The owner rejects hand-made groups: a style must work on any constituents.

PRE-REGISTRATION (written and committed before any candidate's return on either universe is computed)
═══════════════════════════════════════════════════════════════════════════════════════════════════

1 · THE CANDIDATES — six, from the literature, none needing a hand-made group, a manual list or a named asset.
    Already tried in this repository and not repeated: inverse volatility, minimum variance, maximum diversification,
    NCO, minimum-torsion / maximum effective bets, random-matrix ERC, spectral cluster parity, network periphery,
    exponentiated gradient, Kelly / excess-growth, volatility power, the v14-v15 dynamical styles, Faber SMA10,
    absolute momentum, Keller's PAA and volatility targeting (round one).
      HERC   Raffinot (2018), "The Hierarchical Equal Risk Contribution Portfolio", SSRN 3237540 — the automatic
             form of GRP. Ward linkage on correlation distance √(½(1 − ρ)), 252 sessions; the number of clusters k
             (2 ≤ k ≤ 10) by López de Prado's ONC criterion (SSRN 3167017; "Machine Learning for Asset Managers",
             2020): the k whose silhouette scores on the correlation distance have the largest mean / s.d.; down
             the dendrogram to those k clusters, each split giving the two children equal risk (weights ∝ 1/σ of
             each child's inverse-volatility book); inside a cluster, inverse volatility.
             CHANGED BEFORE ANY RETURN WAS COMPUTED, and disclosed: the first draft chose k by Raffinot's gap
             statistic (Tibshirani, Walther & Hastie 2001). Checked on the real books' correlations only (no
             return of any style), it returned k = 1 on invented prices and k = 10, the maximum, on every date of
             both real books — degenerate in 252 dimensions. ONC, on five dates per book, found India / US /
             metals on ETF (k 2-3) and equities / bonds / metals on FRESH (k 2-5) with no list supplied.
      MCA    Varadi, Kapler, Bee & Rittenhouse (2012), "The Minimum Correlation Algorithm": 60 sessions; adjusted
             correlation 1 − Φ((ρ − mean ρ) / sd ρ); rank weights on each asset's average adjusted correlation;
             weights = adjusted matrix × rank weights, then × 1/σ, normalised.
      AAA    Butler, Philbrick & Gordillo (2012), "Adaptive Asset Allocation": the top half by 126-session return,
             long-only minimum variance over them on a 21-session Ledoit-Wolf covariance (the paper's ~1 month).
      EAA    Keller & Butler (2014), "A Century of Generalized Momentum: Elastic Asset Allocation", SSRN: monthly.
             R = mean of the 1, 3, 6 and 12-month returns less cash's; V = s.d. of the last 12 monthly returns;
             C = correlation of those with the book's equal-weight index. z = (R · (1 − C)^0.5 / V^0.5)^2 for R > 0,
             else 0 — the "golden offensive" exponents wR 1, wC ½, wV ½, wS 2, AS DESCRIBED in the secondary
             sources (the paper itself could not be fetched here; recorded so). Crash protection: cash share =
             (assets with R ≤ 0) / N. The rest in proportion to z over the top max(1 + ⌈√N⌉, 10) — 10 so that the
             10% cap can be met — water-filled under the cap; anything unplaced is cash.
      HERC·SMA10  HERC, each sleeve held only while above its 10-month average (Faber 2007), else cash — the
             combination Clare, Seaton, Smith & Thomas (2016, SSRN "The Trend is Our Friend") report strongest:
             risk parity with trend following.
      CSST   Clare, Seaton, Smith & Thomas (2016), momentum with trend: the top half by 252-session return,
             inverse-volatility weights (252 sessions) across that half, each held only while above its 10-month
             average, else cash.
    Every weight vector passes through the app's 10% cap (style_blends.cut; for EAA, AAA and CSST the water-fill,
    so that a month with fewer than ten eligible names holds each at most 10% and the rest in cash) before any cash;
    a sleeve without the history a rule needs is left out of that rule (held at base weight by the SMA10 filter, as
    in round one).

2 · TWO UNIVERSES.
    ETF   round one's book: 21 sleeves, 2012-01 → 2026-12-17, 10 bp, cash = repo − 0.25. Its 2020-26 holdout
          has been SEEN (round one); it is read again but cannot carry the verdict alone.
    FRESH a global multi-asset ETF book never run by any script in this repository (the app shows only DBC, as a
          benchmark): XLB XLE XLF XLI XLK XLP XLU XLV XLY (US sectors), TLT IEF LQD TIP (US bonds), EFA EEM
          (developed and emerging equity), VNQ (US real estate), DBC (commodities), GLD SLV — 19 funds, Yahoo
          dividend-adjusted closes (total return), USD, 3 bp, cash = the 13-week T-bill yield (^IRX) accrued
          daily. Rebalanced from
          2008-01 (every fund priced from 2006-04, 400 sessions for ERC/HRP) to 2026-12-18. Eras F1 2008-13,
          F2 2014-19, F3 2020-26.
    The book, costs, cap and engine are round one's (style_hunt.simulate's logic with the universe's cost).

3 · THE BAR — against EW, ERC and HRP as the app builds them on each universe (style_blends.raw → cut):
      ETF-H     ahead of each of the three on all four measures (CAGR, SIP XIRR, Sharpe, max drawdown) in the
                ETF book's 2020-26 holdout.
      FRESH     ahead of each of the three on all four over the FRESH book's whole span, 2008-01 → 2026-12.
      ERAS      ahead of the best of the three on Sharpe in at least two of F1, F2, F3.
      PROVEN    FRESH's Sharpe lead over the best-Sharpe existing style, whole span: paired stationary bootstrap of
                daily excess returns (mean block 63, 10,000 draws), one-sided p ≤ 0.05 / 18 — Bonferroni over
                every candidate of both rounds (12 + 6).
    A WINNER clears all four. ETF-H + FRESH + ERAS without PROVEN is an UNPROVEN WINNER. Reported, not ruled on:
    round one's GRP cannot be run on FRESH (its groups are hand-made); HERC is its automatic form. PBO (CSCV) on each
    universe's nine styles.

4 · RUNS. `build` fetches FRESH once (research/style_hunt2_fresh.pkl, git-ignored); `synthetic` exercises the code
    on invented prices; `run` runs both universes ONCE and refuses if its run file exists; `report` reads it.

PRE-STATED EXPECTATION (before the run). The risk allocators (HERC, MCA) will sit with ERC and HRP — this repository
has never seen a risk allocator beat them on return. The trend-and-momentum styles (EAA, CSST, HERC·SMA10) will cut
drawdowns on both books, and on FRESH — where bonds can carry a falling-equity year such as 2008 — they may lead on
Sharpe; on CAGR they are likely behind Equal Weight through 2009-26's long equity rally. Most likely no WINNER, at
most one UNPROVEN.

RESULT (run 2026-12-22, once; recorded after it)
═══════════════════════════════════════════════
HERC's clusters, found with no list: ETF k 2-6 (median 2), FRESH k 2-5 (median 3).
CAGR · SIP XIRR · Sharpe · max drawdown:
  ETF 2020-26      EW 17.40 · 16.92 · 0.81 · −34.6   ERC 18.10 · 17.43 · 0.92 · −30.7   HRP 17.29 · 15.95 · 0.89 · −30.0
                   HERC 18.73 · 18.39 · 0.97 · −29.9 (STRICT) · HERC·SMA10 14.63 · 13.81 · 0.97 · −11.3
  ETF 2012-26      ERC 14.91 · 15.11 · 0.73 · −30.7  HERC 16.14 · 16.13 · 0.83 · −29.9 — ahead of all three in D1,
                   D2 and H
  FRESH 2008-26    EW 7.72 · 8.94 · 0.52 · −40.2     ERC 6.97 · 7.69 · 0.58 · −30.6    HRP 7.11 · 7.74 · 0.59 · −29.4
                   HERC 6.79 · 7.45 · 0.57 · −30.6 · AAA 8.30 · 8.97 · 0.58 · −30.8 · EAA 6.48 · 6.91 · 0.62 · −10.6
VERDICT, by the rule in 3: NO WINNER, and no UNPROVEN WINNER. No candidate is FRESH (ahead of all three on all four
over 2008-26). HERC clears ETF-H; AAA and EAA lead on Sharpe in two of FRESH's three eras; every Sharpe p ≥ 0.45.
PBO: ETF 0.09, FRESH 0.74.
Reported after the run, ruling nothing — HERC against each existing style, monthly gap and Sharpe-lead bootstrap p:
  ETF    +1.02%/yr over ERC (t 2.04, p 0.005) · +1.41 over HRP (t 2.33, p 0.008) · +1.43 over EW (t 1.21, p 0.001);
         ahead of the best of the three in 70% of rolling 3-year windows; on average 18% metals and 19% US.
  FRESH  −0.15 to ERC (t −0.53) · −0.30 to HRP · −1.14 to EW; ahead in 4% of 3-year windows.
  Read: on a book where one block (17 Indian sleeves) dominates the count, letting the correlation tree split risk
  between blocks found the allocation that paid; on a book whose blocks are already balanced (FRESH), it is
  another risk parity. The ETF figures are the series' strongest yet, but on a book every study has now read.
AGAINST EXPECTATION: as expected, no winner; HERC on ETF was not expected.
"""
from __future__ import annotations

import datetime as dt
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage, to_tree
from scipy.optimize import minimize
from scipy.spatial.distance import squareform
from scipy.stats import norm

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import etf_breadth_deploy as E                     # noqa: E402
import style_blends as sb                          # noqa: E402
import style_hunt as H1                            # noqa: E402

RUN = os.path.join(HERE, "style_hunt2_run{}.pkl")
FRESH = os.path.join(HERE, "style_hunt2_fresh.pkl")
TICKERS = ("XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "TLT", "IEF", "LQD", "TIP", "EFA", "EEM",
           "VNQ", "DBC", "GLD", "SLV")
BASES = ("EW", "ERC", "HRP")
CANDS = ("HERC", "MCA", "AAA", "EAA", "HERC·SMA10", "CSST")
ALL = BASES + CANDS
K_TOTAL = 18
CAP = sb.CAP
SEED = 20261223
UNIVERSES = {
    "ETF": dict(start="2012-01-01", cost=10e-4,
                eras=(("D1", "2012-01-01", "2016-01-01"), ("D2", "2016-01-01", "2020-01-01"),
                      ("H", "2020-01-01", "2027-01-01"), ("ALL", "2012-01-01", "2027-01-01"))),
    "FRESH": dict(start="2008-01-01", cost=3e-4,
                  eras=(("F1", "2008-01-01", "2014-01-01"), ("F2", "2014-01-01", "2020-01-01"),
                        ("F3", "2020-01-01", "2027-01-01"), ("ALL", "2008-01-01", "2027-01-01"))),
}


# ══ DATA ═════════════════════════════════════════════════════════════════════════════════════════════════════════════
def build() -> None:
    if os.path.exists(FRESH):
        raise SystemExit(f"{FRESH} exists")
    f = E._yahoo(list(TICKERS) + ["^IRX"], "2005-01-01", "2026-12-19")
    irx = f.pop("^IRX")["close"]
    cal = f["XLK"].index
    px = pd.DataFrame({t: f[t]["adj_close"].reindex(cal) for t in TICKERS})          # dividends reinvested
    pickle.dump(dict(px=px, irx=irx.reindex(cal).ffill(), at=dt.datetime.now().isoformat(timespec="seconds")),
                open(FRESH, "wb"))
    print(f"FRESH: {px.shape[1]} funds, {len(px)} sessions {px.index[0]:%Y-%m-%d} → {px.index[-1]:%Y-%m-%d}; first "
          f"priced {px.apply(lambda s: s.first_valid_index()).max():%Y-%m-%d}; NaN after start "
          f"{int(px.loc['2006-05-01':].isna().sum().sum())}")


def tbill_returns(irx: pd.Series) -> pd.Series:
    days = pd.Series(irx.index, index=irx.index).diff().dt.days.fillna(0).to_numpy()
    rate = irx.ffill().shift(1).bfill().to_numpy() / 100.0
    return pd.Series((1.0 + rate) ** (days / 365.0) - 1.0, index=irx.index)


# ══ BUILDING BLOCKS ══════════════════════════════════════════════════════════════════════════════════════════════════
def capfill(score: pd.Series, budget: float, cap: float = CAP) -> pd.Series:
    """Weights ∝ score, each ≤ cap, summing to min(budget, cap · n): water-filling."""
    s = score[score > 0].astype(float)
    w = pd.Series(0.0, index=score.index)
    if s.empty or budget <= 0:
        return w
    target = min(budget, cap * len(s))
    free, fixed = s.copy(), pd.Series(dtype=float)
    while True:
        rem = target - fixed.sum()
        x = free / free.sum() * rem
        over = x[x > cap + 1e-12]
        if over.empty:
            break
        fixed = pd.concat([fixed, pd.Series(cap, index=over.index)])
        free = free.drop(over.index)
        if free.empty:
            x = pd.Series(dtype=float)
            break
    w[fixed.index] = fixed
    w[x.index] = x
    return w


def full(rets: pd.DataFrame, i: int, n: int) -> pd.DataFrame:
    win = rets.iloc[i - n + 1: i + 1]
    return win[[c for c in win.columns if win[c].notna().all()]]


def gap_k(X: np.ndarray, Z, rng, kmax: int = 10, B: int = 20) -> int:
    """Tibshirani-Walther-Hastie gap statistic on the dendrogram Z (assets as points X)."""
    def logW(Y, labels):
        w = 0.0
        for c in np.unique(labels):
            P = Y[labels == c]
            if len(P) > 1:
                w += ((P[:, None, :] - P[None, :, :]) ** 2).sum() / (2 * len(P))
        return np.log(max(w, 1e-300))
    n = len(X)
    kmax = min(kmax, n - 1)
    lo, hi = X.min(0), X.max(0)
    refs = [rng.uniform(lo, hi, X.shape) for _ in range(B)]
    zrefs = [linkage(R, "ward") for R in refs]
    gap, s = [], []
    for k in range(1, kmax + 1):
        lw = logW(X, fcluster(Z, k, "maxclust"))
        lr = np.array([logW(R, fcluster(zr, k, "maxclust")) for R, zr in zip(refs, zrefs)])
        gap.append(lr.mean() - lw)
        s.append(lr.std() * np.sqrt(1 + 1 / B))
    for k in range(1, kmax):
        if gap[k - 1] >= gap[k] - s[k]:
            return k
    return kmax


def onc_k(D: np.ndarray, Z, kmax: int = 10) -> int:
    """López de Prado's ONC criterion on the dendrogram: max over k of mean / s.d. of the silhouette scores."""
    from sklearn.metrics import silhouette_samples
    best, bk = -np.inf, 2
    for k in range(2, min(kmax, len(D) - 1) + 1):
        lab = fcluster(Z, k, "maxclust")
        if len(set(lab)) < 2:
            continue
        sc = silhouette_samples(D, lab, metric="precomputed")
        q = sc.mean() / sc.std() if sc.std() > 0 else -np.inf
        if q > best:
            best, bk = q, k
    return bk


def herc(rets: pd.DataFrame, i: int, rng) -> pd.Series:
    R = full(rets, i, 252)
    cols = list(R.columns)
    C = R.corr().to_numpy()
    D = np.sqrt(np.clip(0.5 * (1 - C), 0, None))
    np.fill_diagonal(D, 0)
    Z = linkage(squareform(D, checks=False), "ward")
    k = onc_k(D, Z)
    labels = fcluster(Z, k, "maxclust")
    vol = R.std().to_numpy()
    cov = R.cov().to_numpy()

    def leaves(node):
        return node.pre_order()

    def ivp(ix):
        w = 1.0 / vol[ix]
        return w / w.sum()

    def sigma(ix):
        w = ivp(ix)
        return float(np.sqrt(w @ cov[np.ix_(ix, ix)] @ w))

    w = np.zeros(len(cols))

    def walk(node, mass):
        ix = leaves(node)
        if len(set(labels[ix])) == 1 or node.is_leaf():
            w[ix] += mass * ivp(ix)
            return
        l, r = node.get_left(), node.get_right()
        sl, sr = sigma(l.pre_order()), sigma(r.pre_order())
        a = (1 / sl) / (1 / sl + 1 / sr)
        walk(l, mass * a)
        walk(r, mass * (1 - a))

    walk(to_tree(Z), 1.0)
    out = pd.Series(w, index=cols)
    return sb.cut(out.sort_values(ascending=False, kind="stable"), None).reindex(rets.columns).fillna(0.0), k


def mca(rets: pd.DataFrame, i: int) -> pd.Series:
    R = full(rets, i, 60)
    C = R.corr().to_numpy()
    off = C[~np.eye(len(C), dtype=bool)]
    A = 1 - norm.cdf((C - off.mean()) / off.std())
    np.fill_diagonal(A, 0)
    avg = A.sum(1) / (len(A) - 1)
    rank = pd.Series(avg).rank().to_numpy()
    rw = rank / rank.sum()
    w = A @ rw
    w = w / w.sum() / R.std().to_numpy()
    out = pd.Series(w / w.sum(), index=R.columns)
    return sb.cut(out.sort_values(ascending=False, kind="stable"), None).reindex(rets.columns).fillna(0.0)


def aaa(px: pd.DataFrame, rets: pd.DataFrame, i: int) -> pd.Series:
    from sklearn.covariance import LedoitWolf
    mom = (px.iloc[i] / px.iloc[i - 126] - 1.0).dropna()
    top = mom.sort_values(ascending=False).head(int(np.ceil(len(mom) / 2))).index
    R = rets[top].iloc[i - 20: i + 1].dropna(axis=1)
    S = LedoitWolf().fit(R.to_numpy()).covariance_
    n = S.shape[0]
    cap = max(CAP, 1.0 / n)
    res = minimize(lambda x: x @ S @ x, np.full(n, 1 / n), jac=lambda x: 2 * S @ x, method="SLSQP",
                   bounds=[(0, cap)] * n, constraints=[{"type": "eq", "fun": lambda x: x.sum() - 1}])
    w = pd.Series(np.clip(res.x, 0, None), index=R.columns)
    return capfill(w, 1.0).reindex(px.columns).fillna(0.0)


def eaa(px: pd.DataFrame, i: int, me: pd.DataFrame, cash_g: pd.Series) -> pd.Series:
    t = px.index[i]
    m = pd.concat([me.tail(12), px.iloc[[i]]])                   # 12 completed month-ends + today
    if len(m) < 13:
        return pd.Series(0.0, index=px.columns)
    cg = cash_g.reindex(m.index, method="ffill")
    R = sum((m.iloc[-1] / m.iloc[-1 - h] - 1.0) - (cg.iloc[-1] / cg.iloc[-1 - h] - 1.0) for h in (1, 3, 6, 12)) / 4
    mr = m.pct_change().iloc[1:]
    ok = mr.notna().all() & R.notna()
    R, mr = R[ok], mr.loc[:, ok]
    V = mr.std()
    C = mr.corrwith(mr.mean(axis=1))
    z = (R.clip(lower=0) * (1 - C).clip(lower=0) ** 0.5 / V ** 0.5) ** 2
    N = len(R)
    budget = 1.0 - (R <= 0).sum() / N
    top = z[z > 0].sort_values(ascending=False).head(max(1 + int(np.ceil(np.sqrt(N))), 10))
    return capfill(top, budget).reindex(px.columns).fillna(0.0)


def csst(px: pd.DataFrame, rets: pd.DataFrame, i: int, sm: pd.Series) -> pd.Series:
    mom = (px.iloc[i] / px.iloc[i - 252] - 1.0).dropna()
    top = mom.sort_values(ascending=False).head(int(np.ceil(len(mom) / 2))).index
    vol = rets[top].iloc[i - 251: i + 1].std()
    w = (1 / vol) / (1 / vol).sum()
    w = capfill(w, 1.0)
    return (w * sm.reindex(w.index).astype(float)).reindex(px.columns).fillna(0.0)


# ══ WEIGHTS AND ENGINE ═══════════════════════════════════════════════════════════════════════════════════════════════
def weights(px: pd.DataFrame, days: list, B: dict, cash_g: pd.Series) -> tuple:
    rets = px.pct_change()
    rng = np.random.default_rng(SEED)
    W = {k: {} for k in ALL}
    ks = []
    for i in days:
        me = H1.month_ends(px, i)
        sm = H1.sma10(px, i, me)
        for k in BASES:
            W[k][i] = B[k][i]
        hw, k = herc(rets, i, rng)
        ks.append(k)
        W["HERC"][i] = hw
        W["HERC·SMA10"][i] = hw * sm.astype(float)
        W["MCA"][i] = mca(rets, i)
        W["AAA"][i] = aaa(px, rets, i)
        W["EAA"][i] = eaa(px, i, me, cash_g)
        W["CSST"][i] = csst(px, rets, i, sm)
    return W, ks


def simulate(px, days, Wk, cash_r, cost) -> dict:
    old = H1.COST
    H1.COST = cost
    try:
        return H1.simulate(px, days, Wk, cash_r)
    finally:
        H1.COST = old


def strict(st, k, era) -> bool:
    s = st[k][era]
    return all(s["cagr"] > st[b][era]["cagr"] and s["xirr"] > st[b][era]["xirr"] and
               s["sharpe"] > st[b][era]["sharpe"] and s["mdd"] > st[b][era]["mdd"] for b in BASES)


def universe(name: str, px: pd.DataFrame, cash_r: pd.Series) -> dict:
    U = UNIVERSES[name]
    old = H1.START
    H1.START = pd.Timestamp(U["start"])
    days = H1.rebalance_days(px.index)
    H1.START = old
    t0 = time.time()
    B = H1.base_weights(px, days)
    cash_g = (1.0 + cash_r).cumprod()
    W, ks = weights(px, days, B, cash_g)
    for k, v in W.items():
        for w in v.values():
            assert w.sum() <= 1 + 1e-9 and w.min() >= -1e-12 and w.max() <= CAP + 1e-9, (name, k)
    sims = {k: simulate(px, days, W[k], cash_r, U["cost"]) for k in ALL}
    reb = px.index[days]
    st = {k: {e: H1.era_stats(sims[k]["nav"], cash_r, reb, a, b) for e, a, b in U["eras"]} for k in ALL}
    for k in ALL:
        for e, a, b in U["eras"]:
            c = sims[k]["cash"]
            st[k][e]["cash"] = float(c[(c.index >= a) & (c.index < b)].mean() * 100)
    monthly = pd.DataFrame({k: sims[k]["nav"].groupby([sims[k]["nav"].index.year, sims[k]["nav"].index.month]).last()
                            .pct_change().dropna() for k in ALL})
    print(f"{name}: {len(days)} rebalances in {time.time() - t0:.0f}s; HERC clusters k: median {int(np.median(ks))}, "
          f"range {min(ks)}-{max(ks)}")
    return dict(stats=st, nav={k: sims[k]["nav"] for k in ALL}, cash={k: sims[k]["cash"] for k in ALL},
                turnover={k: sims[k]["turnover"] for k in ALL}, weights=W, herc_k=ks, cash_r=cash_r,
                pbo=H1.pbo(monthly))


def run(synthetic_mode: bool = False) -> None:
    path = RUN.format("_synthetic" if synthetic_mode else "")
    if os.path.exists(path) and not synthetic_mode:
        raise SystemExit(f"{path} exists: the real run happens once.")
    D = pickle.load(open(E.DATA, "rb"))
    F = pickle.load(open(FRESH, "rb"))
    if synthetic_mode:
        D = E.synthetic(D)
        rng = np.random.default_rng(3)
        p = F["px"]
        r = rng.normal(0.0003, 0.011, p.shape) + rng.normal(0, 0.006, (len(p), 1))
        F = dict(F, px=pd.DataFrame(100 * np.exp(np.cumsum(r, 0)), index=p.index, columns=p.columns).where(p.notna()))
    out = dict(ETF=universe("ETF", D["px"], H1.cash_returns(D["px"].index, H1.SPREAD)),
               FRESH=universe("FRESH", F["px"], tbill_returns(F["irx"])))
    Fr = out["FRESH"]
    st = Fr["stats"]
    best = max(BASES, key=lambda k: st[k]["ALL"]["sharpe"])
    dr = {k: Fr["nav"][k].pct_change().dropna() for k in ALL}
    cash = Fr["cash_r"].reindex(dr["EW"].index)
    rng = np.random.default_rng(SEED)
    verdict = {}
    for k in CANDS:
        p = H1.sharpe_test(dr[k], dr[best], cash, rng)
        eras = sum(st[k][e]["sharpe"] > max(st[b][e]["sharpe"] for b in BASES) for e in ("F1", "F2", "F3"))
        v = dict(etf_h=strict(out["ETF"]["stats"], k, "H"), etf_all=strict(out["ETF"]["stats"], k, "ALL"),
                 fresh=strict(st, k, "ALL"), eras=eras, p=p)
        v["proven"] = p <= 0.05 / K_TOTAL
        core = v["etf_h"] and v["fresh"] and eras >= 2
        v["tag"] = "WINNER" if core and v["proven"] else "UNPROVEN WINNER" if core else "—"
        verdict[k] = v
    out.update(verdict=verdict, fresh_best=best, synthetic=synthetic_mode,
               at=dt.datetime.now().isoformat(timespec="seconds"))
    pickle.dump(out, open(path, "wb"))
    report(path)


def report(path: str = RUN.format("")) -> None:
    R = pickle.load(open(path, "rb"))
    for u in ("ETF", "FRESH"):
        st = R[u]["stats"]
        for e, _, _ in UNIVERSES[u]["eras"]:
            head = f"{'style':<12}{'CAGR':>7}{'XIRR':>7}{'Sharpe':>8}{'MaxDD':>8}{'Calmar':>8}{'vol':>6}{'cash%':>7}"
            print(f"\n{u} {e}  {head}")
            for k in ALL:
                s = st[k][e]
                print(f"    {k:<12}{s['cagr']:7.2f}{s['xirr']:7.2f}{s['sharpe']:8.2f}{s['mdd']:8.1f}{s['calmar']:8.2f}"
                      f"{s['vol']:6.1f}{s['cash']:7.1f}")
        print(f"  {u} PBO {R[u]['pbo']:.2f} · HERC k median {int(np.median(R[u]['herc_k']))} "
              f"({min(R[u]['herc_k'])}-{max(R[u]['herc_k'])}) · turnover/yr " +
              " ".join(f"{k} {v:.2f}" for k, v in R[u]["turnover"].items()))
    print(f"\nFRESH best-Sharpe existing style: {R['fresh_best']} · Bonferroni p ≤ {0.05 / K_TOTAL:.4f}")
    for k, v in R["verdict"].items():
        print(f"    {k:<12} ETF-H {v['etf_h']!s:<5} (ETF all {v['etf_all']!s:<5}) FRESH {v['fresh']!s:<5} "
              f"eras {v['eras']}/3  p {v['p']:.4f}  → {v['tag']}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    {"build": build, "synthetic": lambda: run(True), "run": lambda: run(False), "report": lambda: report()}[cmd]()

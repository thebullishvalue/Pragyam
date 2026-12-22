"""
research/style_hunt.py — a style that beats Equal Weight, ERC and HRP on the ETF book, with cash allowed.

THE QUESTION (owner, 2026-12-22)
    "With all this research and even more, can we not reverse engineer a portfolio style strategy that beats all the
    existing styles?" Then: "Beat means combination of xirr, sharpe, drawdown and returns. Yes beats all three
    existing styles EW, ERC and HRP. You MUST find and curate a style that beats them all. Be creative, venturous,
    curious to literature research ..." Asked whether a style may hold cash and whether out-of-sample judging is
    acceptable: "Yes cash allowed, out-of-sample is fine, GO".

WHAT IS NEW HERE
    research/etf_all.py closed the style-research series: 66 configurations on this book, every one fully invested,
    none beat the best of EW / ERC / HRP (highest t 1.02). Every one of them changed only HOW the money is split
    between sleeves. This study adds what none of them could do — step aside: a sleeve, or part of the book, may sit
    in cash (a liquid fund) when its own trend or the book's risk says so. That is where the published evidence for
    better Sharpe ratios and smaller drawdowns across asset classes lies, and where the owner's "beat" (return, SIP
    XIRR, Sharpe and drawdown together) can be won.

PRE-REGISTRATION (written and committed before any return of any candidate on the real book is computed)
═════════════════════════════════════════════════════════════════════════════════════════════════════════

1 · THE BOOK. The breadth study's ETF book (research/etf_breadth_deploy.py, DATA): 21 sleeves — 17 Indian indices,
    gold, silver, Nasdaq 100 and S&P 500 in rupees — daily closes 2007-09 → 2026-12-17, every sleeve priced from
    2011-09-07. Rebalanced at the close of the first session of each month from 2012-01; weights take effect from
    the next session; the book drifts with prices between rebalances and is valued every session. Cost 10 bp per
    unit of one-way turnover (½ Σ|Δw| over sleeves and cash) on the drifted book. Long-only; no borrowing; every
    style, existing or new, passes through the pipeline's last step (style_blends.cut: the 10% cap) before any cash
    overlay, so no sleeve ever exceeds 10%.

2 · CASH. Whatever is not in a sleeve sits in a liquid fund earning the RBI policy repo rate less 0.25 points,
    accrued daily on calendar days (REPO below: the repo rate's changes since 2011, from RBI's announcements).
    Sensitivities, reported and ruled on in 7: repo less 1.0 point; and zero.

3 · THE EXISTING STYLES (the bar). Equal Weight, ERC and HRP exactly as the app builds them: style_blends.raw over
    the last 400 sessions (nco.compute_nco_portfolio), then style_blends.cut — fully invested.

4 · THE CANDIDATES — twelve, every parameter a published default, fixed here, none tuned on this book:
    Building blocks
      GRP    group risk parity. Three clusters, as the breadth study found the book's correlation tree to be: India
             (the 17 Indian sleeves), Metals (gold, silver), US (Nasdaq 100, S&P 500). Within a cluster, inverse
             volatility; across clusters, inverse volatility of each cluster's book — so each cluster carries about
             the same risk. 252 sessions of daily returns; a sleeve needs all 252. Then the 10% cap.
             (Seen on the synthetic run: the cap binds on the four non-Indian sleeves, so GRP holds 10% in each
             of gold, silver, Nasdaq 100 and S&P 500 — 40% outside India — and ~3.5% in each Indian sleeve.)
      SMA10  Faber (2007), "A Quantitative Approach to Tactical Asset Allocation": a sleeve is held at its base weight
             only while its price at the rebalance is above the mean of its last ten completed month-end closes;
             otherwise that weight goes to cash.
      ABS12  Antonacci (2012/2014), absolute (time-series) momentum: held only while the sleeve's 252-session return
             beats cash's over the same sessions; otherwise its weight goes to cash.
      PAA    Keller & Keuning (2016), "Protective Asset Allocation", a = 2, L = 12, as published except Top = 10 (so
             equal weights meet the 10% cap): MOM = price / mean(price and the last 12 completed month-end closes)
             − 1 over the sleeves with that history (N of them); n of them have MOM > 0; cash fraction
             BF = min(1, (N − n) / (N − N/2)); the rest is split equally over the 10 highest-MOM sleeves with
             MOM > 0, each at most (1 − BF)/10; anything unplaced is cash.
      VT     volatility targeting, Moreira & Muir (2017) / Harvey et al. (2018): exposure = min(1, σ_long / σ_short),
             σ_short the book's realised volatility over the last 63 sessions at the weights it is about to hold,
             σ_long the fully invested base book's over the last 756 (at least 252); the rest is cash. It never
             adds exposure (no leverage); it cuts when risk runs above its own long-run level.
    A sleeve without the history a signal needs is held at its base weight.
    The twelve
       1  GRP                fully invested
       2  EW·SMA10           3  ERC·SMA10          4  HRP·SMA10          5  GRP·SMA10
       6  ERC·ABS12          7  GRP·ABS12
       8  PAA
       9  ERC·VT            10  GRP·VT
      11  ERC·SMA10·VT      12  GRP·SMA10·VT       (the filter first, then VT on what the filter keeps)

5 · ERAS. Discovery D1 2012-01 → 2015-12 and D2 2016-01 → 2019-12: reported for every candidate, used to rule on
    nothing (all twelve go to the holdout; nothing is added after a result is seen). HOLDOUT H 2020-01 → 2026-12-17
    — 7 years, run once. Each era is read off one continuous run (no restart at the boundary).
    DISCLOSED: the holdout years are not unseen by the researcher. Earlier studies in this repository reported the
    existing styles on this book through 2026, and the breadth study found gold and US equity drove 2016-26. What
    protects this test is that no candidate's rule or parameter was chosen on this book — each is a published
    default — and that all twelve are counted.

6 · MEASURES, per era: CAGR; SIP XIRR (one rupee at each rebalance in the era, valued at its end); Sharpe ratio
    (daily return over the day's cash return, √252); maximum drawdown (daily NAV, within the era); and, reported
    only, Calmar (CAGR / |max drawdown|), volatility, average cash share and turnover.

7 · THE BAR (owner: "combination of xirr, sharpe, drawdown and returns"; "beats all three"):
      STRICT     in the holdout, ahead of EACH of EW, ERC and HRP on all four: CAGR, SIP XIRR, Sharpe, and a
                 smaller maximum drawdown.
      PROVEN     STRICT, and the Sharpe ratio's lead over the holdout's best-Sharpe existing style is significant:
                 paired stationary bootstrap of daily excess returns (mean block 63, 10,000 draws), one-sided
                 p ≤ 0.05 / 12 (Bonferroni over the twelve).
      ROBUST     STRICT still holds with cash at repo − 1.0 and at zero.
      A WINNER is STRICT + PROVEN + ROBUST. STRICT + ROBUST without PROVEN is an UNPROVEN WINNER: it goes to the
      owner, it does not ship on its own. RISK WINNER (reported, never a winner): ahead of all three on Sharpe,
      drawdown and Calmar while behind on CAGR or SIP XIRR. Among several winners, the pick is the best mean rank
      across the four measures in the holdout among all fifteen styles.
    Overfitting diagnostic, reported: the probability of backtest overfitting (Bailey, Borwein, López de Prado and
    Zhu 2017, CSCV), fifteen styles' monthly returns over the full span, 16 blocks, Sharpe ratio.

8 · RUNS. `python research/style_hunt.py synthetic` (invented prices, exercises the code); then
    `python research/style_hunt.py run` ONCE — it refuses if the run file exists; `report` reads it.

PRE-STATED EXPECTATION (written before the run). The trend filters and volatility targeting should cut the
drawdown and lift the Sharpe ratio in 2020 (partly — a monthly filter is slow for a one-month crash) and in 2022;
the 2020-26 holdout was a strong market for every cluster, where stepping aside costs return. Most likely: two or
three RISK WINNERS, possibly one STRICT candidate on the cluster-balanced books (GRP), nothing PROVEN — seven years
cannot make a Sharpe gap of a few tenths significant after twelve tries.

RESULT (run 2026-12-22, once; recorded after it)
═══════════════════════════════════════════════
Holdout H, 2020-01 → 2026-12-17 (CAGR · SIP XIRR · Sharpe · max drawdown):
    EW   17.40 · 16.92 · 0.81 · −34.6        ERC 18.10 · 17.43 · 0.92 · −30.7        HRP 17.29 · 15.95 · 0.89 · −30.0
    GRP  18.59 · 18.20 · 0.95 · −29.97       ← ahead of all three on all four: STRICT, and ROBUST (it holds no cash)
    the SMA10 books 13.8-14.9 · 12.2-14.3 · 0.87-0.96 · −10 to −12   (cash 26-28% on average)
    ABS12 11.4-12.2 / 0.66-0.69 · PAA 14.82 / 0.85 / −14.5 · VT 15.3-15.8 / 0.82-0.85 / −26.5 to −27.3
VERDICT, by the rule in 7:
    GRP is an UNPROVEN WINNER. Its Sharpe lead over ERC (the holdout's best existing) has one-sided p 0.40 against
    the bar 0.0042; its drawdown lead over HRP is 0.08 points. It was behind in D1 (12.44 against HRP's 14.43) and
    ahead in D2. Reported after the run, ruling nothing: over the full span 2012-26 its monthly gap to ERC is
    0.00%/yr (t 0.01), +0.40 over HRP (t 0.53), +0.42 over EW (t 0.35); it beat the best of the three in 43% of
    rolling 3-year windows. In substance GRP is ERC with India held to 60% and gold, silver, Nasdaq 100 and S&P 500
    at the 10% cap — the allocation the breadth study said drove the decade.
    No other candidate is STRICT. Five are RISK WINNERS — ERC·SMA10, HRP·SMA10, GRP·SMA10, ERC·SMA10·VT,
    GRP·SMA10·VT: the 10-month trend filter cut the holdout's worst drawdown from 30-35% to 10-12% at an equal or
    slightly higher Sharpe ratio, for 3-4 points of CAGR and 3-5 of SIP XIRR. Their full-span Sharpe ratio is lower
    than the existing styles' (0.60-0.61 against 0.72-0.73): in 2012-19 they gave up return without a crash to
    repay it. Absolute momentum, PAA and volatility targeting did not help on any measure that matters.
    Probability of backtest overfitting across the fifteen styles: 0.65 — choosing among them by past Sharpe ratio
    picks a below-median style out of sample more often than not.
AGAINST EXPECTATION: as expected, nothing PROVEN and several RISK WINNERS; GRP turned STRICT, as the expectation
allowed, by margins of 0.03-0.8 on three measures and 0.08 points of drawdown on the fourth.
"""
from __future__ import annotations

import datetime as dt
import itertools
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import etf_breadth_deploy as E                     # noqa: E402  (the book, synthetic(), xirr, bootstrap indices)
import style_blends as sb                          # noqa: E402

RUN = os.path.join(HERE, "style_hunt_run{}.pkl")
START = pd.Timestamp("2012-01-01")
ERAS = (("D1", "2012-01-01", "2016-01-01"), ("D2", "2016-01-01", "2020-01-01"), ("H", "2020-01-01", "2027-01-01"))
COST = 10e-4
SPREAD = 0.25
CLUSTERS = {"Metals": ("GOLD", "SILVER_INR"), "US": ("NDX_INR", "SPX_INR")}
BASES = ("EW", "ERC", "HRP")
CANDS = ("GRP", "EW·SMA10", "ERC·SMA10", "HRP·SMA10", "GRP·SMA10", "ERC·ABS12", "GRP·ABS12", "PAA",
         "ERC·VT", "GRP·VT", "ERC·SMA10·VT", "GRP·SMA10·VT")
ALL = BASES + CANDS
K = len(CANDS)
MEASURES = ("cagr", "xirr", "sharpe", "mdd")
SEED = 20261222

# RBI policy repo rate: (effective date, %), 2011 → 2026.
REPO = (("2011-01-01", 6.25), ("2011-01-25", 6.50), ("2011-03-17", 6.75), ("2011-05-03", 7.25), ("2011-06-16", 7.50),
        ("2011-07-26", 8.00), ("2011-09-16", 8.25), ("2011-10-25", 8.50), ("2012-04-17", 8.00), ("2013-01-29", 7.75),
        ("2013-03-19", 7.50), ("2013-05-03", 7.25), ("2013-09-20", 7.50), ("2013-10-29", 7.75), ("2014-01-28", 8.00),
        ("2015-01-15", 7.75), ("2015-03-04", 7.50), ("2015-06-02", 7.25), ("2015-09-29", 6.75), ("2016-04-05", 6.50),
        ("2016-10-04", 6.25), ("2017-08-02", 6.00), ("2018-06-06", 6.25), ("2018-08-01", 6.50), ("2019-02-07", 6.25),
        ("2019-04-04", 6.00), ("2019-06-06", 5.75), ("2019-08-07", 5.40), ("2019-10-04", 5.15), ("2020-03-27", 4.40),
        ("2020-05-22", 4.00), ("2022-05-04", 4.40), ("2022-06-08", 4.90), ("2022-08-05", 5.40), ("2022-09-30", 5.90),
        ("2022-12-07", 6.25), ("2023-02-08", 6.50), ("2025-02-07", 6.25), ("2025-04-09", 6.00), ("2025-06-06", 5.50),
        ("2025-12-05", 5.25))


def cash_returns(idx: pd.DatetimeIndex, spread) -> pd.Series:
    """Each session's liquid-fund return (earned from the previous session to this one); spread None → zero."""
    if spread is None:
        return pd.Series(0.0, index=idx)
    r = pd.Series({pd.Timestamp(d): v for d, v in REPO}).sort_index()
    rate = (r.reindex(r.index.union(idx)).ffill().reindex(idx) - spread) / 100.0
    days = pd.Series(idx, index=idx).diff().dt.days.fillna(0).to_numpy()
    return pd.Series((1.0 + rate.to_numpy()) ** (days / 365.0) - 1.0, index=idx)


def rebalance_days(idx: pd.DatetimeIndex) -> list:
    s = pd.Series(np.arange(len(idx)), index=idx)
    s = s[s.index >= START]
    return s.groupby([s.index.year, s.index.month]).first().to_list()


# ══ WEIGHTS ══════════════════════════════════════════════════════════════════════════════════════════════════════════
def base_weights(px: pd.DataFrame, days: list) -> dict:
    """EW / ERC / HRP at every rebalance, as the app builds them (fully invested, capped)."""
    cols = np.array(px.columns)
    snaps = [(t, pd.DataFrame({"symbol": cols, "price": px.loc[t].to_numpy()})) for t in px.index]
    out = {k: {} for k in BASES}
    for i in days:
        hist = snaps[max(0, i - (sb.PANEL - 1)): i + 1]
        for k in BASES:
            w = sb.cut(sb.raw(hist, sb.METHOD[k]).sort_values(ascending=False, kind="stable"), None)
            out[k][i] = w.reindex(cols).fillna(0.0)
    return out


def grp(rets: pd.DataFrame, i: int) -> pd.Series:
    win = rets.iloc[i - 251: i + 1]
    ok = [c for c in rets.columns if win[c].notna().all()]
    vol = win[ok].std()
    groups = {g: [s for s in m if s in ok] for g, m in CLUSTERS.items()}
    groups["India"] = [s for s in ok if all(s not in m for m in CLUSTERS.values())]
    inner, cvol = {}, {}
    for g, m in groups.items():
        if not m:
            continue
        w = (1.0 / vol[m]) / (1.0 / vol[m]).sum()
        inner[g] = w
        cvol[g] = float((win[m] @ w).std())
    outer = pd.Series({g: 1.0 / v for g, v in cvol.items()})
    outer = outer / outer.sum()
    w = pd.concat([inner[g] * outer[g] for g in inner])
    return sb.cut(w.sort_values(ascending=False, kind="stable"), None).reindex(rets.columns).fillna(0.0)


def month_ends(px: pd.DataFrame, i: int) -> pd.DataFrame:
    """Completed month-end closes before the rebalance session i (the current month excluded)."""
    t = px.index[i]
    p = px.iloc[: i + 1]
    me = p.groupby([p.index.year, p.index.month]).tail(1)
    return me[(me.index.year < t.year) | ((me.index.year == t.year) & (me.index.month < t.month))]


def sma10(px, i, me) -> pd.Series:
    last = me.tail(10)
    ok = last.notna().sum() == 10
    sig = px.iloc[i] > last.mean()
    return sig | ~ok


def abs12(px, i, cash_g) -> pd.Series:
    if i < 252:
        return pd.Series(True, index=px.columns)
    r = px.iloc[i] / px.iloc[i - 252] - 1.0
    c = cash_g.iloc[i] / cash_g.iloc[i - 252] - 1.0
    return (r > c) | r.isna()


def paa(px, i, me) -> pd.Series:
    last = me.tail(12)
    ok = (last.notna().sum() == 12) & px.iloc[i].notna()
    mom = (px.iloc[i] / ((last.sum() + px.iloc[i]) / 13.0) - 1.0)[ok]
    N, n = len(mom), int((mom > 0).sum())
    bf = min(1.0, (N - n) / (N - N / 2.0)) if N else 1.0
    good = mom[mom > 0].sort_values(ascending=False).head(10)
    w = pd.Series(0.0, index=px.columns)
    w[good.index] = (1.0 - bf) / 10.0
    return w


def vt(rets, i, w: pd.Series, base: pd.Series) -> pd.Series:
    long_ = rets.iloc[max(0, i - 755): i + 1]
    if len(long_) < 252 or w.sum() <= 0:
        return w
    short = rets.iloc[i - 62: i + 1].fillna(0.0).to_numpy() @ w.to_numpy()
    lng = long_.fillna(0.0).to_numpy() @ base.to_numpy()
    return w * min(1.0, np.std(lng) / (np.std(short) + 1e-12))


def weights(px: pd.DataFrame, days: list, B: dict, cash_g: pd.Series) -> dict:
    rets = px.pct_change()
    W = {k: {} for k in ALL}
    for i in days:
        me = month_ends(px, i)
        sm, ab = sma10(px, i, me), abs12(px, i, cash_g)
        b = {k: B[k][i] for k in BASES}
        b["GRP"] = grp(rets, i)
        for k in BASES:
            W[k][i] = b[k]
        W["GRP"][i] = b["GRP"]
        for k in ("EW", "ERC", "HRP", "GRP"):
            W[f"{k}·SMA10"][i] = b[k] * sm.astype(float)
        for k in ("ERC", "GRP"):
            W[f"{k}·ABS12"][i] = b[k] * ab.astype(float)
            W[f"{k}·VT"][i] = vt(rets, i, b[k], b[k])
            W[f"{k}·SMA10·VT"][i] = vt(rets, i, b[k] * sm.astype(float), b[k])
        W["PAA"][i] = paa(px, i, me)
    return W


# ══ ENGINE ═══════════════════════════════════════════════════════════════════════════════════════════════════════════
def simulate(px: pd.DataFrame, days: list, Wk: dict, cash_r: pd.Series) -> dict:
    """One style, continuously from the first rebalance: daily NAV, cash share, turnover per rebalance."""
    r = px.pct_change().fillna(0.0).to_numpy()
    cr = cash_r.to_numpy()
    reb = set(days)
    i0 = days[0]
    h = np.zeros(px.shape[1])
    c = 1.0
    nav, cash_sh, to = [], [], []
    for i in range(i0, len(px)):
        if i > i0:
            h = h * (1.0 + r[i])
            c = c * (1.0 + cr[i])
        V = h.sum() + c
        if i in reb:
            w = Wk[i].to_numpy()
            cur = np.append(h / V, c / V)
            tgt = np.append(w, 1.0 - w.sum())
            t = 0.5 * np.abs(tgt - cur).sum()
            V = V * (1.0 - COST * t)
            h, c = w * V, (1.0 - w.sum()) * V
            to.append(t)
        nav.append(V)
        cash_sh.append(c / V)
    idx = px.index[i0:]
    return dict(nav=pd.Series(nav, index=idx), cash=pd.Series(cash_sh, index=idx), turnover=float(np.mean(to)) * 12)


def era_stats(nav: pd.Series, cash_r: pd.Series, reb_dates: pd.DatetimeIndex, a, b) -> dict:
    a, b = pd.Timestamp(a), pd.Timestamp(b)
    rd = reb_dates[(reb_dates >= a) & (reb_dates < b)]
    seg = nav[(nav.index >= rd[0]) & (nav.index < b)]
    yrs = (seg.index[-1] - seg.index[0]).days / 365.25
    cagr = (seg.iloc[-1] / seg.iloc[0]) ** (1.0 / yrs) - 1.0
    d = seg.pct_change().dropna()
    ex = d - cash_r.reindex(d.index)
    sharpe = float(ex.mean() / ex.std() * np.sqrt(252))
    mdd = float((seg / seg.cummax() - 1.0).min())
    tau = np.array([(t - rd[0]).days / 365.25 for t in rd] + [yrs])
    units = (1.0 / nav.reindex(rd)).sum()
    flows = np.append(-np.ones(len(rd)), units * seg.iloc[-1])
    return dict(cagr=cagr * 100, xirr=E.xirr(tau, flows) * 100, sharpe=sharpe, mdd=mdd * 100,
                calmar=cagr / abs(mdd), vol=float(d.std() * np.sqrt(252) * 100))


def sharpe_test(ra: pd.Series, rb: pd.Series, cash: pd.Series, rng, n=10_000, block=63) -> float:
    """One-sided p that style a's Sharpe ratio does not exceed b's: paired stationary bootstrap of excess returns."""
    xa, xb = (ra - cash).to_numpy(), (rb - cash).to_numpy()
    sr = lambda x: x.mean(axis=-1) / x.std(axis=-1)                       # noqa: E731
    out = np.empty(n)
    for j in range(n):
        ix = E.stationary_indices(len(xa), block, rng)
        out[j] = sr(xa[ix]) - sr(xb[ix])
    return float((out <= 0).mean())


def pbo(M: pd.DataFrame, S: int = 16) -> float:
    """CSCV probability of backtest overfitting on monthly returns (columns = styles), Sharpe ratio."""
    X = M.to_numpy()
    blocks = np.array_split(np.arange(len(X)), S)
    sr = lambda x: x.mean(0) / x.std(0)                                     # noqa: E731
    logits = []
    for comb in itertools.combinations(range(S), S // 2):
        ins = np.concatenate([blocks[j] for j in comb])
        oos = np.concatenate([blocks[j] for j in range(S) if j not in comb])
        best = int(np.argmax(sr(X[ins])))
        rank = (sr(X[oos]) < sr(X[oos])[best]).sum() + 1
        w = rank / (X.shape[1] + 1)
        logits.append(np.log(w / (1 - w)))
    return float((np.array(logits) <= 0).mean())


# ══ THE RUN ══════════════════════════════════════════════════════════════════════════════════════════════════════════
def evaluate(px, days, W, spread) -> dict:
    cash_r = cash_returns(px.index, spread)
    sims = {k: simulate(px, days, W[k], cash_r) for k in ALL}
    reb = px.index[days]
    stats = {k: {e: era_stats(sims[k]["nav"], cash_r, reb, a, b) for e, a, b in ERAS} for k in ALL}
    for k in ALL:
        for e, a, b in ERAS:
            c = sims[k]["cash"]
            stats[k][e]["cash"] = float(c[(c.index >= a) & (c.index < b)].mean() * 100)
        stats[k]["turnover"] = sims[k]["turnover"]
    return dict(sims=sims, stats=stats, cash_r=cash_r)


def strict(stats: dict, k: str, era: str = "H") -> bool:
    s = stats[k][era]
    return all(s["cagr"] > stats[b][era]["cagr"] and s["xirr"] > stats[b][era]["xirr"] and
               s["sharpe"] > stats[b][era]["sharpe"] and s["mdd"] > stats[b][era]["mdd"] for b in BASES)


def risk_win(stats: dict, k: str, era: str = "H") -> bool:
    s = stats[k][era]
    return all(s["sharpe"] > stats[b][era]["sharpe"] and s["mdd"] > stats[b][era]["mdd"] and
               s["calmar"] > stats[b][era]["calmar"] for b in BASES)


def run(synthetic_mode: bool = False) -> None:
    path = RUN.format("_synthetic" if synthetic_mode else "")
    if os.path.exists(path) and not synthetic_mode:
        raise SystemExit(f"{path} exists: the real run happens once.")
    t0 = time.time()
    D = pickle.load(open(E.DATA, "rb"))
    if synthetic_mode:
        D = E.synthetic(D)
    px = D["px"]
    days = rebalance_days(px.index)
    B = base_weights(px, days)
    print(f"base weights: {len(days)} rebalances in {time.time() - t0:.0f}s")
    cash_g = (1.0 + cash_returns(px.index, SPREAD)).cumprod()
    W = weights(px, days, B, cash_g)
    main = evaluate(px, days, W, SPREAD)
    sens = {}
    for label, sp in (("repo-1.0", 1.0), ("zero", None)):
        g = (1.0 + cash_returns(px.index, sp)).cumprod()
        sens[label] = evaluate(px, days, weights(px, days, B, g), sp)["stats"]
    st = main["stats"]
    rng = np.random.default_rng(SEED)
    hs = main["sims"]
    a, b = pd.Timestamp(ERAS[2][1]), pd.Timestamp(ERAS[2][2])
    best_base = max(BASES, key=lambda k: st[k]["H"]["sharpe"])
    dret = {k: hs[k]["nav"].pct_change().dropna() for k in ALL}
    win = lambda s: s[(s.index >= a) & (s.index < b)]                     # noqa: E731
    cash_h = win(main["cash_r"].reindex(dret["EW"].index))
    p = {k: sharpe_test(win(dret[k]), win(dret[best_base]), cash_h, rng) for k in CANDS}
    monthly = pd.DataFrame({k: hs[k]["nav"].groupby([hs[k]["nav"].index.year, hs[k]["nav"].index.month]).last()
                            .pct_change().dropna() for k in ALL})
    verdict = {}
    for k in CANDS:
        s_ = strict(st, k)
        verdict[k] = dict(strict=s_, proven=s_ and p[k] <= 0.05 / K,
                          robust=s_ and all(strict(sens[x], k) for x in sens), risk=risk_win(st, k),
                          strict_d1=strict(st, k, "D1"), strict_d2=strict(st, k, "D2"), p=p[k])
    ranks = pd.DataFrame({m: pd.Series({k: st[k]["H"][m] for k in ALL}).rank(ascending=False) for m in MEASURES})
    out = dict(stats=st, sens=sens, verdict=verdict, best_base=best_base, pbo=pbo(monthly), ranks=ranks.mean(1),
               weights=W, nav={k: hs[k]["nav"] for k in ALL}, cash={k: hs[k]["cash"] for k in ALL},
               synthetic=synthetic_mode, at=dt.datetime.now().isoformat(timespec="seconds"))
    pickle.dump(out, open(path, "wb"))
    print(f"done in {time.time() - t0:.0f}s → {path}")
    report(path)


def report(path: str = RUN.format("")) -> None:
    R = pickle.load(open(path, "rb"))
    st, V = R["stats"], R["verdict"]
    for e, _, _ in ERAS:
        print(f"\n{e}  {'style':<14}{'CAGR':>7}{'XIRR':>7}{'Sharpe':>8}{'MaxDD':>8}{'Calmar':>8}{'vol':>6}{'cash%':>7}")
        for k in ALL:
            s = st[k][e]
            print(f"    {k:<14}{s['cagr']:7.2f}{s['xirr']:7.2f}{s['sharpe']:8.2f}{s['mdd']:8.1f}{s['calmar']:8.2f}"
                  f"{s['vol']:6.1f}{s['cash']:7.1f}")
    print(f"\nholdout best-Sharpe existing style: {R['best_base']} · PBO {R['pbo']:.2f} · Bonferroni p ≤ {0.05 / K:.4f}")
    for k in CANDS:
        v = V[k]
        tag = ("WINNER" if v["strict"] and v["proven"] and v["robust"] else "UNPROVEN WINNER" if v["strict"] and
               v["robust"] else "STRICT, NOT ROBUST" if v["strict"] else "RISK WINNER" if v["risk"] else "—")
        print(f"    {k:<14} strict H {v['strict']!s:<5} D1 {v['strict_d1']!s:<5} D2 {v['strict_d2']!s:<5} "
              f"p {v['p']:.4f}  mean rank {R['ranks'][k]:.2f}  → {tag}")
    for lab, s2 in R["sens"].items():
        print(f"  cash {lab}: " + " · ".join(f"{k} {s2[k]['H']['sharpe']:.2f}/{s2[k]['H']['cagr']:.1f}" for k in ALL))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    {"synthetic": lambda: run(True), "run": lambda: run(False), "report": lambda: report()}[cmd]()

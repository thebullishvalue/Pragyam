"""
research/anumaan_custom_hrp.py — a custom HRP whose inputs are Anumaan's tapes: the stretch ladder, trend tape and
histogram in place of risk share, volatility and independence; the risk and risk-momentum tapes for the clusters.

THE IDEA (owner, 2026-12-06)
    "Develop a custom HRP using the Anumaan ladder, trend tape and histogram as substitutes for risk share,
    volatility and independence, and use the risk and momentum tapes for the cluster structure."

PRE-REGISTRATION (written and committed before any number below was run)
═════════════════════════════════════════════════════════════════════════

1 · WHAT HRP IS MADE OF. The shipped HRP (nco.hrp_weights, averaged over three windows 21 sessions apart by
    nco.hrp_staggered) uses 252 days of returns for four things:
        STRUCTURE     the tree: single linkage on d_ij = √(½(1 − ρ_ij)), unwound into a leaf order
        VOLATILITY    each name's σ²_i: inverse-variance weights inside a cluster, and the diagonal of Σ
        INDEPENDENCE  ρ_ij, the off-diagonals of Σ = σσᵀ ∘ ρ, which make a cluster's variance V = wᵀΣw
        RISK SHARE    the split between the two halves at each bisection: α = 1 − V_L / (V_L + V_R) — each half
                      takes capital inversely to its variance, so the halves share risk EQUALLY.
    Here each is replaced, one Anumaan reading per role, and the algorithm — linkage, leaf order, bisection,
    staggered windows — is unchanged. Each substitute is put on the scale of what it replaces, so only the
    information changes, not the aggressiveness.

2 · THE SUBSTITUTES (anumaan.pine v2.8 readings at the window's last close; series over the window's 252 sessions):
    STRUCTURE ← risk tape + risk momentum tape
        d_ij = ½ · √(½(1 − ρᴹ_ij)) + ½ · |prk_i − prk_j| / 100
        ρᴹ is the correlation of the two names' risk momentum (log σ̂ₜ/σ̂ₜ₋H, l. 362) over the window — whether risk
        shocks hit them together; |Δprk| is how far apart their risk tapes stand now (percentile of σ̂ among its
        last 500 bars, l. 356) — whether they sit in the same risk regime. Both terms are metrics on [0, 1].
    VOLATILITY ← trend tape
        ν_i = exp(−λ · T_i), T the trend tape in σ (l. 367). λ = sd(log σ²) / sd(T) across the window's names,
        so ν spreads exactly as far as the variances it replaces; a name in a stronger uptrend is treated as
        lower-risk and weighted up, a downtrend as higher-risk.
    INDEPENDENCE ← histogram
        ρᵘ_ij = the correlation of the two names' surprise columns u (l. 443) over the window — co-movement of
        moves measured in each name's own forecast risk. ρᵘ replaces ρ wherever HRP uses independence: in Σ and,
        unless STRUCTURE is also replaced, in the tree.
    RISK SHARE ← stretch ladder
        The halves stop sharing risk equally: each half k gets a risk budget b_k = exp(−m_k), m_k its names' mean
        |ladX| weighted as inside the half (ladX, the ladder's mean rung position in units of its band, l. 452;
        1 = closed at the band's edge). α_L = (b_L / V_L) / (b_L / V_L + b_R / V_R) — equal budgets give HRP's α
        exactly. A half whose names have closed outside their cones, either way, has taken more risk than was
        forecast and is given less.
    A reading still warming takes a neutral value: T its window median, |ladX| 0, prk 50, u and rMom 0.

3 · FIVE CONFIGURATIONS, monthly, every name with a covariance (as HRP), 10% cap, the harness's costs:
        A0  ANUMAAN-HRP          all four substitutions — the owner's design
        A1  structure only       the tree from the two risk tapes; everything else HRP
        A2  volatility only      ν from the trend tape
        A3  independence only    ρᵘ from the histogram (tree and Σ)
        A4  risk share only      budgets from the ladder
    A1-A4 show which substitution helps or hurts. Shown, not ruled on: R0, the same code with no substitution,
    which reproduces the shipped HRP's weights to 1e-16 (checked on 13 months per universe, names entered in the
    snapshot's order as the app enters them — HRP's halving of the leaf order makes weights order-dependent).

4 · ROLE CHECKS (Part A, 2007-19 first): does each substitute do the job of what it replaces? Rank correlation,
    mean over months with t:
        VOLATILITY    σ² against ν (i.e. −T) with next month's realised variance
        INDEPENDENCE  ρ, ρᵘ, and −d (the risk-tape distance) with the pair's realised return correlation over
                      the next 63 sessions
        RISK SHARE    |ladX| with next month's realised variance, and with next month's return against the universe

5 · THE BAR — research/style_search_v14.py's: net CAGR above the best of EW / ERC / HRP in all six cells (E1 < 2014,
    E2 2014-19, E3 ≥ 2020; Nifty 50, Dow 30); not behind them on the point-in-time Dow, E3; full-span t ≥ 2.326
    (one-sided 5%, Bonferroni over five). Each configuration is also shown against the shipped HRP, per cell
    and with its full-span t. All five go to the holdout. ORDER: 2007-19 recorded and committed; then 2020+,
    the point-in-time Dow and the 27-ETF book, once.

PRE-STATED EXPECTATION. Variance and return correlation are what HRP needs because risk is persistent: last
year's variance forecasts next month's well. None of the substitutes is a risk forecast. The trend tape is a
momentum reading (count_pulse.py: trend IC −0.03 to +0.03), so A2 turns HRP into a momentum tilt that also
forgets which names are volatile. The histogram's correlation is a cousin of return correlation, so A3 should
sit near HRP. The risk tapes measure co-movement of risk, not of returns; HRP's tree changes its weights only
modestly (research/anumaan_hrp.py). The ladder's stretch lean to reversal (count_pulse.py) gives A4 a small
contrarian tilt. HRP beats Equal Weight in one cell of six (Nifty before 2014); clearing all six needs
+1-2%/yr over HRP everywhere. Not expected.

RESULT — recorded below after the runs, never before.

DISCOVERY, 2007-19 (run 2026-12-06, recorded and committed before the holdout)
    PART A — does each substitute do its role's job? Rank correlation, mean over months (t):
                                            Nifty E1        Nifty E2        Dow E1          Dow E2
      VOLATILITY    σ² → next month's var   +0.518 (34.3)   +0.551 (40.1)   +0.744 (62.7)   +0.584 (31.9)
                    ν(trend) → same         +0.072 (2.1)    +0.045 (1.6)    +0.091 (3.1)    +0.026 (0.7)
      INDEPENDENCE  ρ → next 63 sessions'   +0.487 (48.7)   +0.441 (35.1)   +0.442 (36.9)   +0.423 (32.8)
                    ρᵘ (histogram) → same   +0.349 (34.1)   +0.319 (24.0)   +0.311 (27.0)   +0.323 (21.6)
                    −d (risk tapes) → same  +0.202 (18.4)   +0.121 (12.0)   +0.217 (16.1)   +0.126 (10.4)
      RISK SHARE    |ladX| → next month var +0.090 (3.7)    +0.052 (2.5)    +0.001 (0.0)    −0.058 (−2.2)
                    |ladX| → relative ret.  +0.037 (1.8)    −0.020 (−1.1)   +0.014 (0.5)    −0.069 (−2.9)
    No substitute does its role's job as well as what it replaces. The trend tape barely forecasts risk
    (+0.03 to +0.09 against σ²'s +0.52 to +0.74). The histogram's correlation is the best substitute — about
    seven-tenths of return correlation's forecast of future co-movement — and the risk tapes' distance about a
    third. The ladder's stretch is not a risk measure (−0.06 to +0.09).

    PART B — net CAGR margin over the best of EW/ERC/HRP, and against the shipped HRP, %/yr:
                                     vs best: Nifty E1 E2   Dow E1 E2    vs HRP: Nifty E1 E2   Dow E1 E2   t vs HRP  t
      A0 ANUMAAN-HRP (all four)            −0.38  +0.88   −0.29  +2.62        −0.38  +1.91   +1.60  +5.37    +1.76  +0.38
      A1 structure ← risk tapes            −1.34  −0.96   −1.49  −2.83        −1.34  +0.07   +0.40  −0.07    −0.92  −3.15
      A2 volatility ← trend tape           +1.71  +1.85   −0.68  +1.78        +1.71  +2.88   +1.21  +4.53    +2.42  +0.84
      A3 independence ← histogram          −2.00  −1.85   −1.36  −2.71        −2.00  −0.81   +0.53  +0.04    −1.90  −2.93
      A4 risk share ← ladder               −1.00  −1.44   −1.37  −2.04        −1.00  −0.41   +0.52  +0.71    +0.12  −2.16
      R0 replica of the shipped HRP        −0.00  −1.03   −1.89  −2.76         0.00   0.00    0.00   0.00      —     −2.37
    A2 beat the best existing style in three of four cells and HRP in all four (t 2.42 against HRP). It is not
    a better risk forecast — Part A shows the trend tape is a poor one. It stops HRP's tilt toward low-volatility
    names (which is why HRP trails Equal Weight in three cells) and tilts toward the strongest trends instead:
    momentum, on today's constituents, where survivorship flatters it most. A0's gain over HRP is A2's, diluted by
    A1 and A3, which lose against HRP. The point-in-time Dow is the test that matters. All five go to the holdout.

HOLDOUT, 2020-26, the point-in-time Dow and the 27-ETF book (run once, 2026-12-06) — ALL FIVE REJECTED
    PART A, 2020+: the roles hold as before. σ² forecasts next month's variance at +0.56 / +0.64 (Nifty / Dow),
    the trend tape at −0.09 / +0.10; ρ forecasts co-movement at +0.42 / +0.52, ρᵘ +0.30 / +0.40, the risk-tape
    distance +0.13 / +0.13; the ladder's stretch forecasts neither variance (+0.00 / −0.03) nor return.

    PART B, net CAGR margin, %/yr:
                                  over the best of EW/ERC/HRP                                over the shipped HRP
                                  Nifty E1/E2/E3       Dow E1/E2/E3       PIT E3  ETF  t     Nifty E1/E2/E3       Dow E1/E2/E3       PIT E3  ETF    t
      A0 ANUMAAN-HRP             −0.38 +0.88 +0.70    −0.29 +2.62 +2.01   +0.31 −2.99 0.97   −0.38 +1.91 +3.08    +1.60 +5.37 +4.83   +1.31 −1.41  2.41
      A1 structure ← risk tapes  −1.34 −0.96 −2.64    −1.49 −2.83 −2.33   −0.66 −4.91 −1.81  −1.34 +0.07 −0.26    +0.40 −0.07 +0.49   +0.34 −3.34 −0.98
      A2 volatility ← trend      +1.71 +1.85 +3.04    −0.68 +1.78 −0.29   −1.20 −0.33 1.31   +1.71 +2.88 +5.42    +1.21 +4.53 +2.52   −0.20 +1.25  3.06
      A3 independence ← hist.    −2.00 −1.85 −3.45    −1.36 −2.71 −2.93   −0.91 −3.27 −1.96  −2.00 −0.81 −1.07    +0.53 +0.04 −0.11   +0.09 −1.70 −2.66
      A4 risk share ← ladder     −1.00 −1.44 −2.76    −1.37 −2.04 −2.03   −0.30 −1.38 −1.20  −1.00 −0.41 −0.38    +0.52 +0.71 +0.79   +0.71 +0.20  0.58
    Full-span CAGR, 2007-26: A0 21.07 / 16.89, A2 22.90 / 15.70, HRP 19.57 / 13.05, EW 20.10 / 15.52 (Nifty / Dow).
    Monthly volatility as a multiple of HRP's: A0 1.10 / 1.13, A2 1.08 / 1.11, EW 1.18 / 1.16. Worst drawdown:
    A0 −54.0% / −41.6%, A2 −52.6% / −42.2%, HRP −49.3% / −36.4%, EW −56.5% / −39.9%.

    AS A STYLE: rejected. A0 came closest of any Anumaan design in this series — above the best existing style in
    four of six cells and on the Dow's actual members (+0.31) — but trails it before 2014 on both indices (−0.38,
    −0.29), on the ETF book (−2.99), and its full-span t is 0.97 against 2.326. A2 beat it in four cells, then
    trailed Equal Weight by 1.20%/yr on the Dow's actual members.
    AGAINST HRP: what the discovery record named before the holdout held out of sample. A2 beat the shipped HRP
    in all six cells (t 3.06) and A0 in five (t 2.41); from 2020 by 2.5-5.4%/yr. But A2's gain is survivorship on
    the Dow — on its actual members it trailed HRP by 0.20%/yr — while A0 kept +1.31%/yr there. Both buy their
    return with risk: 8-13% more volatility than HRP and drawdowns 3-6 points deeper, between HRP and Equal Weight.
    The gain comes from the volatility substitution. The trend tape cannot forecast risk, so ν stops steering HRP
    toward low-volatility names (the tilt that makes HRP trail Equal Weight) and steers it toward strong trends.
    The other three substitutions, alone, lose to HRP or match it (t −0.98, −2.66, +0.58): the risk tapes and the
    histogram measure co-movement less well than returns do, and the ladder's stretch is not a risk measure.

VERDICT. A custom HRP on Anumaan's tapes is a higher-return, higher-risk HRP, not a better style: it does not beat
Equal Weight across eras, and the part that works — the trend tape in volatility's place — works by ceasing to be
risk parity. Nothing ships. Replacing the shipped HRP with A0 would be a separate decision on a different bar
(beat HRP, not the best style) that this study did not pre-register; A0 fails even that bar in Nifty E1 (−0.38)
and on the ETF book (−1.41).

Run:   python research/anumaan_custom_hrp.py check | roles <disc|hold> | portfolio <disc|hold> | report <disc|hold>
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
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "candidates"))
sys.path.insert(0, os.path.dirname(HERE))

import nco                                        # noqa: E402
import style_search as ss                         # noqa: E402
import style_search_v14 as V                      # noqa: E402
import f_pragyam as F                             # noqa: E402
import anumaan_axes as A                          # noqa: E402
import count_pulse as K                           # noqa: E402

LOOKBACK = 252
T_BAR = 2.326
ROLES = ("tree", "vol", "indep", "share")
CONFIGS = {"A0": frozenset(ROLES), "A1": frozenset({"tree"}), "A2": frozenset({"vol"}),
           "A3": frozenset({"indep"}), "A4": frozenset({"share"})}
NAMES = {"A0": "ANUMAAN-HRP (all four)", "A1": "structure ← risk tapes", "A2": "volatility ← trend tape",
         "A3": "independence ← histogram", "A4": "risk share ← ladder", "R0": "replica of shipped HRP"}
READ = ("T", "ladX", "prk", "rMom", "u")
_CACHE: dict = {}
_DATA: dict = {}


# ── inputs ─────────────────────────────────────────────────────────────────────────────────────────
def readings(d: dict) -> dict:
    key = ("read", d["u"], len(d["px"].index))
    if key not in _CACHE:
        P = A.load(F.ENGINE_KEY[d["u"]])
        cal = d["px"].index
        _CACHE[key] = {k: P[k].reindex(P[k].index.union(cal)).ffill(limit=5).reindex(cal) for k in READ}
    return _CACHE[key]


def history(px: pd.DataFrame, a: pd.Timestamp, rows: int = nco.HRP_PANEL) -> list:
    """The (date, snapshot) history nco reads, rebuilt from the harness's cleaned closes."""
    sub = px.loc[:a].tail(rows)
    cols = np.array(sub.columns)
    return [(t, pd.DataFrame({"symbol": cols, "price": sub.loc[t].to_numpy()})) for t in sub.index]


def _corr(X: np.ndarray) -> np.ndarray:
    return np.nan_to_num(np.corrcoef(X, rowvar=False), nan=0.0)


def leaf_order(dist: np.ndarray) -> list:
    """nco.hrp_weights' quasi-diagonal ordering, verbatim."""
    Z = linkage(squareform(dist, checks=False), method="single").astype(int)
    srt = pd.Series([Z[-1, 0], Z[-1, 1]])
    num = Z[-1, 3]
    while srt.max() >= num:
        srt.index = range(0, srt.shape[0] * 2, 2)
        df0 = srt[srt >= num]
        i, j = df0.index, df0.values - num
        srt[i] = Z[j, 0]
        srt = pd.concat([srt, pd.Series(Z[j, 1], index=i + 1)]).sort_index()
    return [int(x) for x in srt.tolist()]


def gen_hrp(dist: np.ndarray, nu: np.ndarray, rho: np.ndarray, stretch=None) -> np.ndarray:
    """HRP with each input supplied: the tree's distance, per-name variance ν, the correlation in Σ, and (for the
    risk share) per-name stretch. With d(ρ), ν = σ², ρ and no stretch it is nco.hrp_weights."""
    n = len(nu)
    if n == 1:
        return np.ones(1)
    order = leaf_order(dist)
    sd = np.sqrt(nu)
    cov = np.outer(sd, sd) * rho
    np.fill_diagonal(cov, nu)

    def half(idx):
        sub = cov[np.ix_(idx, idx)]
        w = nco.inverse_variance(sub)
        v = float(w @ sub @ w)
        b = 1.0 if stretch is None else float(np.exp(-(w @ stretch[idx])))
        return v, b

    w = np.ones(n)
    clusters = [order]
    while clusters:
        clusters = [c[a:b] for c in clusters for a, b in ((0, len(c) // 2), (len(c) // 2, len(c))) if len(c) > 1]
        for i in range(0, len(clusters) - 1, 2):
            c0, c1 = clusters[i], clusters[i + 1]
            (v0, b0), (v1, b1) = half(c0), half(c1)
            if stretch is None:
                alpha = 1.0 - v0 / (v0 + v1) if (v0 + v1) > 1e-18 else 0.5
            else:
                q0, q1 = b0 / max(v0, 1e-18), b1 / max(v1, 1e-18)
                alpha = q0 / (q0 + q1)
            w[c0] *= alpha
            w[c1] *= 1.0 - alpha
    t = w.sum()
    return w / t if t > 1e-12 else np.full(n, 1.0 / n)


def window_inputs(R: pd.DataFrame, X: dict, roles: frozenset) -> tuple:
    """(dist, ν, ρ for Σ, stretch) for one estimation window R (dates × names)."""
    names, t, dates = list(R.columns), R.index[-1], R.index
    M = R.to_numpy(dtype=float)
    cov, corr = np.cov(M, rowvar=False), _corr(M)
    sig2 = np.diag(cov).copy()
    rho = corr
    if "indep" in roles:
        rho = _corr(X["u"].loc[dates, names].fillna(0.0).to_numpy(dtype=float))
        np.fill_diagonal(rho, 1.0)
    if "tree" in roles:
        rm = _corr(X["rMom"].loc[dates, names].fillna(0.0).to_numpy(dtype=float))
        prk = X["prk"].loc[t, names].fillna(50.0).to_numpy(dtype=float)
        dist = 0.5 * nco.correlation_distance(rm) + 0.5 * np.abs(prk[:, None] - prk[None, :]) / 100.0
        np.fill_diagonal(dist, 0.0)
    else:
        dist = nco.correlation_distance(rho)
    nu = sig2
    if "vol" in roles:
        T = X["T"].loc[t, names]
        T = T.fillna(T.median() if T.notna().any() else 0.0).to_numpy(dtype=float)
        ls = np.log(np.where(sig2 > 0, sig2, np.nan))
        lam = float(np.nanstd(ls) / np.std(T)) if np.std(T) > 0 else 0.0
        nu = np.exp(-lam * (T - T.mean()))
    stretch = None
    if "share" in roles:
        stretch = X["ladX"].loc[t, names].abs().fillna(0.0).to_numpy(dtype=float)
    return dist, nu, rho, stretch


def custom_hrp(px: pd.DataFrame, a: pd.Timestamp, symbols, X: dict, roles: frozenset) -> pd.Series:
    """nco.hrp_staggered with the chosen inputs replaced: the mean over windows 0, 21 and 42 sessions back."""
    hist = history(px, a)
    R0 = nco.build_returns_matrix(hist, symbols=list(symbols), lookback=LOOKBACK)
    if R0.shape[1] < 2:
        return pd.Series(1.0, index=R0.columns)
    est = list(R0.columns)
    parts = [pd.Series(gen_hrp(*window_inputs(R0, X, roles)), index=est)]
    for j in range(1, nco.HRP_WINDOWS):
        end = len(hist) - nco.HRP_STEP * j
        if end < LOOKBACK + 1:
            continue
        Rj = nco.build_returns_matrix(hist[:end], symbols=est, lookback=LOOKBACK)
        nj = Rj.shape[1]
        if Rj.empty or nj < 2 or len(Rj) < nco.MIN_OBS or len(Rj) < nco.MIN_OBS_PER_ASSET * nj:
            continue
        parts.append(pd.Series(gen_hrp(*window_inputs(Rj, X, roles)), index=Rj.columns).reindex(est))
    W = pd.concat(parts, axis=1).mean(axis=1, skipna=True).fillna(0.0)
    return W / W.sum()


def style(ctx, k: str) -> pd.Series:
    """Names enter in the snapshot's order, as the app passes them: HRP's bisection halves the leaf order,
    and the leaf order depends on the input order, so another order moves weights by up to ~0.1 pt."""
    roles = frozenset() if k == "R0" else CONFIGS[k]
    pr = set(ctx.priced)
    names = [s for s in ctx.snap.index if s in pr]
    return custom_hrp(ctx._d["px"], ctx.date, names, readings(ctx._d), roles)


# ── Part A: role checks ────────────────────────────────────────────────────────────────────────────
def roles(which: str) -> None:
    hold = which == "hold"
    eras = V.DISC_ERAS if not hold else (("E3", "2020-01-01", None),)
    print(f"══ PART A · role checks · {'2007-19' if not hold else '2020+'} · {datetime.now():%Y-%m-%d %H:%M}")
    for u in V.STOCKS:
        d = ss.load(u, holdout=hold)
        X, px, months = readings(d), d["px"], d["months"]
        rets = px.pct_change(fill_method=None)
        rec = []
        for a, b in zip(months[:-1], months[1:]):
            R = nco.build_returns_matrix(history(px, a), lookback=LOOKBACK)
            if R.shape[1] < 10:
                continue
            nm = list(R.columns)
            fut = rets.loc[a:b, nm].iloc[1:]
            fut3 = rets.loc[a:, nm].iloc[1:64]
            rv = fut.var().rank()
            M = R.to_numpy(dtype=float)
            sig2 = pd.Series(np.diag(np.cov(M, rowvar=False)), index=nm)
            T = X["T"].loc[a, nm]
            lad = X["ladX"].loc[a, nm].abs()
            rel = (px.loc[b, nm] / px.loc[a, nm] - 1.0)
            rel = rel - rel.mean()
            iu = np.triu_indices(len(nm), 1)
            fc = _corr(fut3.fillna(0.0).to_numpy(dtype=float))[iu]
            rho = _corr(M)[iu]
            rhou = _corr(X["u"].loc[R.index, nm].fillna(0.0).to_numpy(dtype=float))[iu]
            rm = _corr(X["rMom"].loc[R.index, nm].fillna(0.0).to_numpy(dtype=float))
            prk = X["prk"].loc[a, nm].fillna(50.0).to_numpy(dtype=float)
            dist = (0.5 * nco.correlation_distance(rm) + 0.5 * np.abs(prk[:, None] - prk[None, :]) / 100.0)[iu]
            sp = lambda x, y: pd.Series(x).corr(pd.Series(y), method="spearman")      # noqa: E731
            rec.append(dict(month=a, vol_sig2=sp(sig2.to_numpy(), rv.to_numpy()), vol_nu=sp((-T).to_numpy(), rv.to_numpy()),
                            ind_rho=sp(rho, fc), ind_rhou=sp(rhou, fc), ind_tree=sp(-dist, fc),
                            sh_var=sp(lad.to_numpy(), rv.to_numpy()), sh_ret=sp(lad.to_numpy(), rel.to_numpy())))
        df = pd.DataFrame(rec).set_index("month")
        print(f"\n── {u}")
        for era, lo, hi in eras:
            e = df[(df.index >= pd.Timestamp(lo or "1900")) & (df.index < pd.Timestamp(hi or "2100"))]
            f = lambda c: f"{K._t(e[c])[0]:+.3f} (t {K._t(e[c])[1]:+.1f})"      # noqa: E731
            print(f"  {era} VOLATILITY   next month's variance ~ σ² {f('vol_sig2')} · ~ ν(trend) {f('vol_nu')}")
            print(f"  {era} INDEPENDENCE next 63 sessions' correlation ~ ρ {f('ind_rho')} · ~ ρᵘ {f('ind_rhou')} · ~ −d(risk tapes) {f('ind_tree')}")
            print(f"  {era} RISK SHARE   |ladX| ~ next month's variance {f('sh_var')} · ~ next month's relative return {f('sh_ret')}")


# ── Part B: portfolios ─────────────────────────────────────────────────────────────────────────────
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
    k, u, pit = args
    t0 = time.time()
    go = (lambda: ss.run(lambda c, k=k: style(c, k), _DATA[u]))
    return (k, u), (_pit(go) if pit else go()), time.time() - t0


def portfolio(which: str) -> None:
    hold = which == "hold"
    out_pkl = os.path.join(HERE, f"custom_hrp_{which}.pkl")
    if hold and os.path.exists(out_pkl):
        raise SystemExit("the holdout has been run once already — see " + out_pkl)
    us = V.STOCKS + (("etf_27",) if hold else ())
    for u in us:
        _DATA[u] = ss.load(u, holdout=hold)
    if hold:
        import style_search_pit as P
        _DATA["dow_pit"] = pickle.load(open(P.PKL, "rb"))
    ks = list(CONFIGS) + ["R0"]
    jobs = [(k, u, False) for k in ks for u in us] + ([(k, "dow_pit", True) for k in ks] if hold else [])
    runs = {}
    with Pool(4) as pool:
        for key, r, secs in pool.imap_unordered(_job, jobs):
            runs[key] = r
            print(f"  {key[1]:9s} {key[0]} {NAMES[key[0]]:28s} {secs:5.0f}s", flush=True)
    base = {u: V._existing(_DATA[u]) for u in us}
    extra = {}
    if hold:
        extra["base_pit"] = _pit(lambda: {k: ss.run(lambda c, k=k: c.raw[k], _DATA["dow_pit"]) for k in V.EXISTING})
    pickle.dump(dict(runs=runs, base=base, at=datetime.now().isoformat(timespec="seconds"), **extra), open(out_pkl, "wb"))
    report(which)


def report(which: str) -> None:
    R = pickle.load(open(os.path.join(HERE, f"custom_hrp_{which}.pkl"), "rb"))
    runs, base = R["runs"], R["base"]
    eras = V.DISC_ERAS if which == "disc" else V.ALL_ERAS
    pd.set_option("display.width", 280)
    rows = []
    for k in list(CONFIGS) + ["R0"]:
        row, ok = {"config": f"{k} {NAMES[k]}" + ("  (shown)" if k == "R0" else "")}, True
        for u in V.STOCKS:
            for _, x in V.era_table({k: runs[(k, u)]}, base[u], eras).iterrows():
                row[f"{u[:4]}:{x['era']}"] = x["margin"]
                ok &= x["margin"] > 0
        for u in V.STOCKS:
            for era, a, b in eras:
                row[f"vsHRP_{u[:4]}:{era}"] = V.cagr(ss._era(runs[(k, u)], a, b)) - V.cagr(ss._era(base[u]["HRP"], a, b))
        dif = pd.concat([(runs[(k, u)]["ret"] - base[u]["HRP"]["ret"]).rename(u) for u in V.STOCKS], axis=1).dropna().mean(axis=1)
        row["t_vsHRP"] = float(dif.mean() / (dif.std(ddof=1) / np.sqrt(len(dif)))) if dif.std() > 0 else 0.0
        ex = [(runs[(k, u)]["ret"] - base[u][max(V.EXISTING, key=lambda q: V.cagr(base[u][q]))]["ret"]).rename(u)
              for u in V.STOCKS]
        X = pd.concat(ex, axis=1).dropna().mean(axis=1)
        row["t_full"] = float(X.mean() / (X.std(ddof=1) / np.sqrt(len(X))))
        if which == "hold":
            e3 = lambda r: ss._era(r, "2020-01-01", None)      # noqa: E731
            row["pit_E3"] = V.cagr(e3(runs[(k, "dow_pit")])) - max(V.cagr(e3(v)) for v in R["base_pit"].values())
            row["etf"] = V.cagr(runs[(k, "etf_27")]) - max(V.cagr(v) for v in base["etf_27"].values())
            if k != "R0":
                row["VERDICT"] = ("ACCEPTED" if ok and row["pit_E3"] >= 0 and row["t_full"] >= T_BAR else
                                  "UNPROVEN" if ok and row["pit_E3"] >= 0 else "REJECTED")
        for u in V.STOCKS:
            row[f"turn_{u[:4]}"] = ss.metrics(runs[(k, u)])["turnover"]
            row[f"top_{u[:4]}"] = round(float(runs[(k, u)]["top"].mean()) * 100, 1)
        rows.append(row)
    print(f"\n══ PART B · portfolios ({'2007-19' if which == 'disc' else 'full, holdout'}, run {R['at']}) · "
          "margin over the best of EW/ERC/HRP per cell, and against the shipped HRP, %/yr net")
    print(pd.DataFrame(rows).round(2).to_string(index=False))


def check() -> None:
    rng = np.random.default_rng(1)
    M = rng.normal(size=(252, 12)) @ rng.normal(size=(12, 12)) * 0.01
    cov, corr = np.cov(M, rowvar=False), _corr(M)
    w1 = nco.hrp_weights(cov, corr)
    w2 = gen_hrp(nco.correlation_distance(corr), np.diag(cov).copy(), corr)
    w3 = gen_hrp(nco.correlation_distance(corr), np.diag(cov).copy(), corr, stretch=np.zeros(12))
    print(f"gen_hrp vs nco.hrp_weights: max |Δw| {np.abs(w1 - w2).max():.2e}; with zero stretch {np.abs(w1 - w3).max():.2e}")
    for u in V.STOCKS:
        d = ss.load(u, holdout=False)
        X = readings(d)
        worst = 0.0
        for a in d["months"][12::12]:
            ctx = ss.Ctx(d, a)
            mine = style(ctx, "R0")
            ship = pd.Series(ctx.raw["HRP"], dtype=float)
            idx = mine.index.union(ship.index)
            worst = max(worst, float((mine.reindex(idx, fill_value=0) - ship.reindex(idx, fill_value=0)).abs().max()))
        print(f"{u}: replica R0 vs the shipped HRP's weights, max |Δw| over 13 months {worst:.2e}")
        ctx = ss.Ctx(d, d["months"][100])
        R = nco.build_returns_matrix(history(d["px"], ctx.date), symbols=list(ctx.priced), lookback=LOOKBACK)
        dist, nu, rho, st = window_inputs(R, X, CONFIGS["A0"])
        sig2 = np.diag(np.cov(R.to_numpy(dtype=float), rowvar=False))
        print(f"   A0 inputs at {ctx.date.date()}: sd log ν {np.std(np.log(nu)):.3f} = sd log σ² {np.std(np.log(sig2)):.3f} · "
              f"ρᵘ PSD {np.linalg.eigvalsh(rho).min() > -1e-9} · d in [{dist[np.triu_indices(len(nu), 1)].min():.2f}, "
              f"{dist.max():.2f}] · mean |ladX| {st.mean():.2f}")
        for k in CONFIGS:
            w = style(ctx, k)
            print(f"   {k} {NAMES[k]:28s} names {len(w)} · max {w.max():.3f} · min {w.min():.4f} · sum {w.sum():.3f}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    arg = sys.argv[2] if len(sys.argv) > 2 else "disc"
    {"check": check, "roles": lambda: roles(arg), "portfolio": lambda: portfolio(arg),
     "report": lambda: report(arg)}[cmd]()

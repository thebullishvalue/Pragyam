"""
research/count_pulse.py — the rung count: every rung of Anumaan's four tapes counted, summed into one composite per
name, with the surprise histogram as its pulse; tested as a portfolio style.

THE IDEA (owner, 2026-12-06)
    "Give every rung value of the four tapes a logical count, and hence create a composite count per symbol; use
    this composite in a structured system to curate a portfolio; use the histogram as a pulse to the composite."

PRE-REGISTRATION (written and committed before any number below was run)
═════════════════════════════════════════════════════════════════════════

1 · THE COUNT — three-valued logic, one vote per rung, each threshold the one anumaan.pine v2.8 draws:
    STRETCH LADDER   4 rungs (H/2, H, 2H, 4H bars); a rung closed above its own learned band +1, below −1,
    (outer, top)     inside 0 (l. 450-451)                                                 L  = ladUp − ladDn ∈ [−4, 4]
    TREND            3 rungs, the moves over 63, 126 and 252 bars in σ that the tape averages (l. 367); each
    (inner, top)     +1 above +0.5σ, −1 below −0.5σ, 0 flat — the tape's own up/flat/down cut (l. 368)
                                                                                           Tc ∈ [−3, 3]
    RISK             1 rung: calm +1 (risk in the lowest third of its last 500 bars), normal 0, stressed −1
    (inner, bottom)  (l. 357) — gold is risk, calm is its absence                          R  ∈ [−1, 1]
    RISK MOMENTUM    1 rung: falling +1 (log σ̂ down more than 0.10 over H bars), steady 0, rising −1 (l. 362)
    (outer, bottom)                                                                        M  ∈ [−1, 1]
    COMPOSITE        C = L + Tc + R + M ∈ [−9, 9], read on each name's own bars at the rebalance close. A tape
                     still warming counts 0, as the script draws it neutral grey.

2 · THE PULSE — the histogram is u, the surprise column: the last H-bar move over the risk forecast made H bars
    ago (l. 443). It beats around zero. Read against the count as PHASE:
        the pulse AGAINST the count (C > 0 and u < 0: a pull-back in a strong name; C < 0 and u > 0: a bounce in
        a weak one) is when the count's reading is fresh — it is amplified;
        the pulse WITH the count (the move already made) is damped.
        S = C · (1 − tanh(u · sign C)),  the gate running from 0 (pulse far with the count) to 2 (far against).
    This is the script's pull-back mark (trend tape ≥ 1 while the surprise crosses below zero, l. 541) made
    continuous, two-sided and applied to the whole count.

3 · THE SYSTEM — five configurations, monthly, every name priced, 10% cap, the harness's costs:
    K1  COUNT           w ∝ EW · exp(0.5 · rank_z(C))          the composite as read: more rungs green, more weight
    K2  COUNT · PULSE   w ∝ EW · exp(0.5 · rank_z(S))          the composite timed by its pulse
    K3  LEARNED COUNT   each count value's worth learned from the universe's own past: the next-month return
                        against the universe's equal weight, averaged per month then across months (a month is one
                        observation), each count shrunk toward a line in C by empirical Bayes: the line by weighted
                        least squares, τ² by moments, each count's standard error its own (a count seen in under
                        three months takes the line). Only months whose next month has closed by the rebalance
                        enter; no map before 36 such months.
                        w ∝ EW · exp(50 · μ̂(C)) — a state worth +1%/month gets ×1.65; an unproven state, ×1.
    K4  LEARNED COUNT · PULSE    as K3, the state (C, pulse below zero or not): 38 states, a line per phase.
    K5  CONCENTRATED    the top third of names by S, equal weight: the count-pulse as a style, not a tilt.
    rank_z is nco.rank_z; the exp tilt is research/candidates/h_dynamics.py's. K3/K4 let the data choose the
    direction — continuation or reversal — so a count worth reading the other way can still pay.

4 · MECHANISM (Part A, diagnostic, 2007-19 recorded first, nothing chosen from it):
    A1  rank IC of next month's relative return with C, each tape's count, u and S — mean, t, per era
    A2  next month's relative return by count bucket (≤ −4, −3..−1, 0, +1..+3, ≥ +4): is it monotone?
    A3  the pulse: within C > 0 and within C < 0, next month after u < 0 against u ≥ 0
    A4  how much the four tapes' counts agree: their mean cross-sectional correlation

5 · THE BAR — research/style_search_v14.py's: net CAGR above the best of EW / ERC / HRP in all six cells
    (E1 < 2014, E2 2014-19, E3 ≥ 2020; Nifty 50, Dow 30), not behind them on the point-in-time Dow in E3, and
    full-span t ≥ 2.326 (one-sided 5%, Bonferroni over five). No selection: all five go to the holdout.
    ORDER: Part A and Part B on 2007-19, recorded and committed; then 2020+, the point-in-time Dow and the
    27-ETF book, once.

PRE-STATED EXPECTATION. research/anumaan_hrp.py M3 measured these readings on the same discovery data: no
return anywhere (|rank IC| ≤ 0.055); the short-move readings — the ladder, the midline, the surprise — lean to
one-month reversal; trend and risk near zero. The ladder holds four of the count's nine votes, so C, read as
the owner reads it, should lean slightly the wrong way. K2's gate was designed knowing the surprise reverses (M3,
2014-19), so its discovery figures are not independent of that; the holdout is what counts. The learned maps
can only harvest what the count holds; an edge clearing all six cells is not expected.

DISCLOSED BEFORE ANY RUN. The learned map was first written to shrink every count toward zero with one pooled
variance. A machinery check printed its map at one month (2015-06, Nifty, from the discovery data): rare counts
stayed nearly unshrunk (C = −7, 17 months, +2.1%) because one variance served counts held by one name a month and
by six. It was rewritten as above — per-count standard errors, shrinkage toward a line — before any portfolio or
mechanism figure was run. Its map at the same month was printed once to confirm the fix: no spread beyond the
line (τ² = 0), a line falling 0.03%/month per count. Those two maps are the only discovery numbers seen.

RESULT — recorded below after the runs, never before.

DISCOVERY, 2007-19 (run 2026-12-06, recorded and committed before the holdout)
    PART A — next month against the universe's equal weight:
      A1 rank IC (mean, t)    Nifty E1        Nifty E2        Dow E1          Dow E2
         ladder L             −0.051 (−2.3)   −0.025 (−1.2)   −0.019 (−0.8)   −0.017 (−0.7)
         trend Tc             +0.019 (+0.7)   +0.018 (+0.6)   −0.029 (−1.0)   +0.012 (+0.4)
         risk R               −0.006 (−0.3)   −0.004 (−0.2)   +0.004 (+0.1)   +0.034 (+1.4)
         risk momentum M      +0.011 (+0.6)   −0.005 (−0.3)   −0.019 (−0.8)   −0.011 (−0.5)
         composite C          −0.004 (−0.1)   +0.009 (+0.3)   −0.027 (−0.9)   −0.005 (−0.2)
         pulse u              −0.034 (−1.3)   −0.046 (−2.0)   −0.015 (−0.7)   −0.041 (−1.8)
         count · pulse S      +0.029 (+1.3)   +0.034 (+1.3)   −0.029 (−1.1)   +0.023 (+0.9)
      The count carries nothing: its votes cancel — the ladder leans to reversal (as M3 found), trend and the
      risk tapes are near zero. The pulse reverses (IC −0.02 to −0.05). Timing the count by its pulse turns it
      positive in three cells of four (+0.02 to +0.03), never significant alone.
      A2 By count bucket (≤−4 / −3..−1 / 0 / +1..+3 / ≥+4, %/month): Nifty E1 +0.91 / −0.35 / −0.73 / −0.36 /
         +0.17; E2 +1.13 / −0.28 / −0.75 / +0.09 / −0.69; Dow E1 +0.22 / +0.57 / −0.54 / −0.16 / −0.12; E2 −0.16 /
         +0.26 / −0.11 / +0.03 / +0.19. Not monotone anywhere; on Nifty the weakest counts did best (|t| ≤ 1.7).
      A3 The gate's direction (pulse against minus pulse with, %/month): C > 0 — Nifty −0.19 (t −0.3), +0.85
         (t 1.8); Dow −1.11 (t −1.4), +0.89 (t 1.6). C < 0 — Nifty −0.90, −1.08; Dow +0.16, −0.21. A pull-back in a
         strong name paid in 2014-19 and not before; a bounce in a weak name was not a sign to cut it.
      A4 The four tapes vote nearly independently: ladder-trend +0.24 to +0.33, risk-momentum +0.19 to +0.27,
         every other pair within ±0.23.

    PART B — net CAGR margin over the best of EW/ERC/HRP, %/yr (best: Nifty E1 HRP, others EW):
                                    Nifty E1  Nifty E2  Dow E1  Dow E2   t (2007-19)  corr. with EW  turnover
      K1 count                        −2.63     +0.11    −0.79   −0.21     −1.15          0.99          2.1
      K2 count · pulse                −0.17     +1.90    −1.61   +0.99     +0.11          0.99          2.6
      K3 learned count                −1.83     −0.09    −0.03   +0.01     −0.34          1.00          0.5
      K4 learned count · pulse        −1.72     +0.59    −0.02   +0.01     −0.26          1.00          1.0
      K5 concentrated count · pulse   +1.79     +5.61    −1.73   +3.68     +1.05          0.94          6.4
    The learned maps found almost nothing to learn and stayed within 0.1%/yr of Equal Weight on the Dow.
    K5 — the top third by count · pulse, equal weight — beat the best existing style in three of four cells
    (Nifty 23.3%/yr against 18.8-19.3), trailing on the Dow before 2014; its t over 2007-19 is 1.05. A
    concentrated book on today's constituents is where survivorship pays most; the point-in-time Dow is the
    test of that. All five go to the holdout, as pre-registered.

HOLDOUT, 2020-26, the point-in-time Dow and the 27-ETF book (run once, 2026-12-06) — ALL FIVE REJECTED
    PART A, 2020+:   rank IC        Nifty 50         Dow 30
                     composite C    −0.026 (−1.2)    +0.018 (+0.6)
                     pulse u        −0.020 (−1.0)    −0.005 (−0.2)
                     count·pulse S  −0.023 (−1.1)    +0.001 (+0.0)
    The pulse's timing, positive in three discovery cells of four, is gone: S's IC is −0.02 and 0.00. The gate's
    direction flipped on Nifty (a pull-back in a strong name −0.60%/month against a rise, t −1.2) and held on the
    Dow (+0.63, t 1.2). On Nifty the highest counts (≥ +4) trailed by 1.24%/month (t −3.0) — the strongest
    readings reversed; in 2014-19 the same bucket was −0.69 (t −1.6), before 2014 +0.17.

    PART B, net CAGR margin over the best of EW/ERC/HRP, %/yr:
                                    Nifty E1/E2/E3         Dow E1/E2/E3          PIT Dow E3  full t   ETF
      K1 count                      −2.63 / +0.11 / −1.54  −0.79 / −0.21 / +0.30   +0.09    −1.07   −1.07
      K2 count · pulse              −0.17 / +1.90 / −1.72  −1.61 / +0.99 / −0.75   −1.25    +0.02   −1.05
      K3 learned count              −1.83 / −0.09 / +0.21  −0.03 / +0.01 / −0.06   +0.06    +0.78    0.00
      K4 learned count · pulse      −1.72 / +0.59 / −0.16  −0.02 / +0.01 / +0.66   +0.03    +1.11    0.00
      K5 concentrated count · pulse +1.79 / +5.61 / −4.25  −1.73 / +3.68 / −0.58   −1.13    +0.72   −2.69
    K5, the discovery near-miss, lost 4.25%/yr on Nifty and 0.58%/yr on the Dow from 2020, 1.13%/yr on the Dow's
    actual members and 2.69%/yr on the ETFs. The learned maps stayed within ±0.66%/yr of Equal Weight in every
    cell — their −1.7 to −1.8 in Nifty E1 is HRP's lead over Equal Weight there; K4's full-span t, 1.11, is the
    highest and well short of 2.326. (The ETF window is 19 months, short of the 36 a learned map needs, so K3's
    and K4's 0.00 there is Equal Weight itself.)

VERDICT. Counted rung by rung, the four tapes cast nearly independent votes that sum to no information: the
ladder's votes lean to reversal, trend and the two risk tapes to nothing, so the composite's rank IC is −0.03
to +0.02 in every era. Timing it by its pulse looked useful in 2014-19 and was not after. Concentrating on the
highest count-pulse names beat the shipped styles in three of four discovery cells and lost in every holdout
test. Learned from history, the count is worth almost nothing, and the maps that learned it barely leave Equal
Weight. Nothing ships.

Run:   python research/count_pulse.py check | mechanism <disc|hold> | portfolio <disc|hold> | report <disc|hold>
"""
from __future__ import annotations

import math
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

import nco                                        # noqa: E402
import style_search as ss                         # noqa: E402
import style_search_v14 as V                      # noqa: E402
import f_pragyam as F                             # noqa: E402
import anumaan_axes as A                          # noqa: E402

LAM = 0.5                                         # h_dynamics.tilt's strength
C_EB = 50.0                                       # learned tilt: exp(50 · μ̂), μ̂ in monthly return
MIN_MONTHS = 36
T_BAR = 2.326
TAPES = ("L", "Tc", "R", "M")
CONFIGS = ("K1", "K2", "K3", "K4", "K5")
NAMES = {"K1": "count", "K2": "count·pulse", "K3": "learned count", "K4": "learned count·pulse",
         "K5": "concentrated count·pulse"}
_CACHE: dict = {}
_DATA: dict = {}


# ── the count ──────────────────────────────────────────────────────────────────────────────────────
def tape_counts(P: dict) -> dict:
    """The four tapes' counts on each name's own bars; warming counts 0."""
    L = (P["ladUp"] - P["ladDn"]).fillna(0.0)
    Tc = sum(np.sign(P[f"T{j}"].where(P[f"T{j}"].abs() > 0.5, 0.0)).fillna(0.0) for j in (63, 126, 252))
    prk = P["prk"]
    R = pd.DataFrame(np.where(prk < 100.0 / 3.0, 1.0, np.where(prk >= 200.0 / 3.0, -1.0, 0.0)),
                     index=prk.index, columns=prk.columns).where(prk.notna(), 0.0)
    rm = P["rMom"]
    M = pd.DataFrame(np.where(rm < -0.10, 1.0, np.where(rm > 0.10, -1.0, 0.0)),
                     index=rm.index, columns=rm.columns).where(rm.notna(), 0.0)
    return {"L": L, "Tc": Tc, "R": R, "M": M}


def pulse_score(C, u):
    """S = C · (1 − tanh(u · sign C)): the count amplified when its pulse runs against it."""
    return C * (1.0 - np.tanh(u * np.sign(C)))


def panels(d: dict) -> dict:
    """Counts, composite, pulse and S on the universe's own calendar (carried ≤ 5 sessions, as prices are)."""
    key = ("panels", d["u"], len(d["px"].index))
    if key not in _CACHE:
        P = A.load(F.ENGINE_KEY[d["u"]])
        out = tape_counts(P)
        out["C"] = out["L"] + out["Tc"] + out["R"] + out["M"]
        out["u"] = P["u"]
        cal = d["px"].index
        al = {k: v.reindex(v.index.union(cal)).ffill(limit=5).reindex(cal) for k, v in out.items()}
        al["S"] = pulse_score(al["C"], al["u"].fillna(0.0))
        _CACHE[key] = al
    return _CACHE[key]


def _members(d: dict):
    if d["u"] != "dow_pit":
        return None
    import style_search_pit as P
    return P.member


def history(d: dict) -> pd.DataFrame:
    """One row per (rebalance month, name): its count, pulse phase and next month's return against the
    universe's equal weight. Point-in-time use filters on `nxt` ≤ the rebalance date."""
    key = ("hist", d["u"], len(d["px"].index))
    if key not in _CACHE:
        X, px, months, mem = panels(d), d["px"], d["months"], _members(d)
        rows = []
        for a, b in zip(months[:-1], months[1:]):
            p0, p1 = px.loc[a], px.loc[b]
            ok = p0.index[(p0 > 0) & (p1 > 0)]
            if mem is not None:
                ok = pd.Index([s for s in ok if mem(s, a)])
            ok = ok.intersection(X["C"].columns)
            ok = ok[X["C"].loc[a, ok].notna()]
            if len(ok) < 5:
                continue
            r = p1[ok] / p0[ok] - 1.0
            rows.append(pd.DataFrame(dict(month=a, nxt=b, name=ok, C=X["C"].loc[a, ok].to_numpy(),
                                          p=(X["u"].loc[a, ok].fillna(0.0) < 0).astype(int).to_numpy(),
                                          y=(r - r.mean()).to_numpy())))
        _CACHE[key] = pd.concat(rows, ignore_index=True)
    return _CACHE[key]


def _design(idx, keys: list) -> np.ndarray:
    """The prior's line: 1, C — and for the (C, pulse) state its own intercept and slope per pulse phase."""
    fr = idx.to_frame(index=False) if isinstance(idx, pd.MultiIndex) else pd.DataFrame({keys[0]: idx})
    C = fr["C"].to_numpy(dtype=float)
    if "p" not in keys:
        return np.column_stack([np.ones_like(C), C])
    p = fr["p"].to_numpy(dtype=float)
    return np.column_stack([np.ones_like(C), C, p, p * C])


def eb_map(H: pd.DataFrame, keys: list) -> pd.Series:
    """Each state's next-month relative return, shrunk toward a line in the count (the count is ordered).

    A month is one observation of a state (its names' mean). Each state's standard error is its own: a rare
    count is one name a month, a common one several. The line is fitted by weighted least squares, τ² — how
    far true state values stray from it — by moments, and each state is pulled to the line by
    se² / (se² + τ²). States seen in fewer than three months take the line's value."""
    g = H.groupby(["month"] + keys)["y"].mean()
    st = g.groupby(level=list(range(1, len(keys) + 1))).agg(["mean", "count", "var"])
    if len(keys) == 1:
        st.index = st.index.get_level_values(0) if isinstance(st.index, pd.MultiIndex) else st.index
    fit = st[st["count"] >= 3]
    if len(fit) < 4:
        return pd.Series(0.0, index=st.index)
    y, se2 = fit["mean"].to_numpy(), (fit["var"] / fit["count"]).to_numpy()
    X = _design(fit.index, keys)
    tau2 = 0.0
    for _ in range(20):
        w = 1.0 / (se2 + tau2)
        beta = np.linalg.lstsq(X * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
        e = y - X @ beta
        tau2_new = max(0.0, float(np.mean(e ** 2 - se2)))
        if abs(tau2_new - tau2) < 1e-12:
            break
        tau2 = tau2_new
    line = pd.Series(_design(st.index, keys) @ beta, index=st.index)
    out = line.copy()
    b = tau2 / (tau2 + se2)
    out.loc[fit.index] = line.loc[fit.index].to_numpy() + b * (y - line.loc[fit.index].to_numpy())
    return out


def learned(ctx, keys: list) -> pd.Series:
    H = history(ctx._d)
    H = H[H["nxt"] <= ctx.date]
    base = pd.Series(1.0 / len(ctx.priced), index=ctx.priced)
    if H["month"].nunique() < MIN_MONTHS:
        return base
    mu = eb_map(H, keys)
    X = panels(ctx._d)
    st = pd.DataFrame({"C": X["C"].loc[ctx.date].reindex(ctx.priced),
                       "p": (X["u"].loc[ctx.date].reindex(ctx.priced).fillna(0.0) < 0).astype(int)})
    idx = pd.MultiIndex.from_frame(st[keys].fillna(0.0)) if len(keys) > 1 else st[keys[0]].fillna(0.0)
    m = pd.Series(mu.reindex(idx).to_numpy(), index=ctx.priced).fillna(0.0)
    return base * np.exp(C_EB * m)


# ── the five configurations ────────────────────────────────────────────────────────────────────────
def _tilt(ctx, s: pd.Series) -> pd.Series:
    s = s.reindex(ctx.priced)
    return np.exp(LAM * nco.rank_z(s.where(np.isfinite(s))))


def style(ctx, k: str) -> pd.Series:
    X = panels(ctx._d)
    if k == "K1":
        return _tilt(ctx, X["C"].loc[ctx.date])
    if k == "K2":
        return _tilt(ctx, X["S"].loc[ctx.date])
    if k == "K3":
        return learned(ctx, ["C"])
    if k == "K4":
        return learned(ctx, ["C", "p"])
    s = X["S"].loc[ctx.date].reindex(ctx.priced).fillna(0.0).sort_values(ascending=False, kind="stable")
    top = s.index[: math.ceil(len(s) / 3)]
    return pd.Series(1.0, index=top).reindex(ctx.priced).fillna(0.0)


# ── Part A: mechanism ──────────────────────────────────────────────────────────────────────────────
def _t(x) -> tuple:
    x = pd.Series(x, dtype=float).dropna()
    return (float(x.mean()), float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))) if len(x) > 2 else np.nan, len(x))


def mechanism(which: str) -> None:
    hold = which == "hold"
    eras = V.DISC_ERAS if not hold else (("E3", "2020-01-01", None),)
    print(f"══ PART A · mechanism · {'2007-19' if not hold else '2020+'} · {datetime.now():%Y-%m-%d %H:%M}")
    for u in V.STOCKS:
        d = ss.load(u, holdout=hold)
        X, H = panels(d), history(d)
        print(f"\n── {u}")
        for era, a, b in eras:
            h = H[(H["month"] >= pd.Timestamp(a or "1900-01-01")) & (H["month"] < pd.Timestamp(b or "2100-01-01"))]
            ics = {k: [] for k in TAPES + ("C", "u", "S")}
            for m, g in h.groupby("month"):
                nm = g["name"].to_numpy()
                y = pd.Series(g["y"].to_numpy(), index=nm)
                for k in ics:
                    x = X[k].loc[m].reindex(nm) if k != "C" else pd.Series(g["C"].to_numpy(), index=nm)
                    if x.nunique() > 1:
                        ics[k].append(x.corr(y, method="spearman"))
            print(f"  {era} A1 rank IC (mean, t): " + " · ".join(f"{k} {_t(v)[0]:+.3f} ({_t(v)[1]:+.1f})" for k, v in ics.items()))
            bk = pd.cut(h["C"], [-10, -3.5, -0.5, 0.5, 3.5, 10], labels=["≤−4", "−3..−1", "0", "+1..+3", "≥+4"])
            per = h.assign(b=bk).groupby(["month", "b"], observed=True)["y"].mean().unstack()
            print(f"  {era} A2 next month vs universe by count, %/mo (t, share of names): " + " · ".join(
                f"{c} {_t(per[c])[0] * 100:+.2f} ({_t(per[c])[1]:+.1f}, {float((bk == c).mean()):.0%})" for c in per.columns))
            parts = []
            for side, sel in (("C>0", h["C"] > 0), ("C<0", h["C"] < 0)):
                q = h[sel].groupby(["month", "p"])["y"].mean().unstack()
                if q.shape[1] == 2:
                    dif = q[1] - q[0] if side == "C>0" else q[0] - q[1]
                    m_, t_, n_ = _t(dif)
                    parts.append(f"{side}: pulse against − with {m_ * 100:+.2f} %/mo (t {t_:+.1f})")
            print(f"  {era} A3 " + " · ".join(parts) + "   [C>0: u<0 minus u≥0; C<0: u>0 minus u≤0 — positive = the gate's direction pays]")
            ms = h["month"].unique()
            cors = []
            for m in ms[::3]:
                M = pd.DataFrame({k: X[k].loc[m] for k in TAPES}).dropna()
                if len(M) > 5:
                    cors.append(M.corr().to_numpy()[np.triu_indices(4, 1)])
            cm = np.nanmean(np.array(cors), axis=0)
            pairs = [f"{TAPES[i]}-{TAPES[j]}" for i, j in zip(*np.triu_indices(4, 1))]
            print(f"  {era} A4 tape-count correlation: " + " · ".join(f"{p} {c:+.2f}" for p, c in zip(pairs, cm)))


# ── Part B: portfolios ─────────────────────────────────────────────────────────────────────────────
def _job(args):
    k, u, pit = args
    t0 = time.time()
    d = _DATA[u]
    fn = (lambda c, k=k: style(c, k))
    if pit:
        import style_search_pit as P
        init = ss.Ctx.__init__

        def pit_init(self, data, a):
            init(self, data, a)
            self.priced = pd.Index([s for s in self.priced if P.member(s, a)])
        ss.Ctx.__init__ = pit_init
        try:
            r = ss.run(fn, d)
        finally:
            ss.Ctx.__init__ = init
    else:
        r = ss.run(fn, d)
    return (k, u), r, time.time() - t0


def portfolio(which: str) -> None:
    hold = which == "hold"
    out_pkl = os.path.join(HERE, f"count_pulse_{which}.pkl")
    if hold and os.path.exists(out_pkl):
        raise SystemExit("the holdout has been run once already — see " + out_pkl)
    us = V.STOCKS + (("etf_27",) if hold else ())
    for u in us:
        _DATA[u] = ss.load(u, holdout=hold)
    if hold:
        import style_search_pit as P
        _DATA["dow_pit"] = pickle.load(open(P.PKL, "rb"))
    jobs = [(k, u, False) for k in CONFIGS for u in us] + ([(k, "dow_pit", True) for k in CONFIGS] if hold else [])
    runs = {}
    with Pool(4) as pool:
        for key, r, secs in pool.imap_unordered(_job, jobs):
            runs[key] = r
            print(f"  {key[1]:9s} {key[0]} {NAMES[key[0]]:26s} {secs:5.0f}s", flush=True)
    base = {u: V._existing(_DATA[u]) for u in us}
    extra = {}
    if hold:
        import style_search_pit as P
        init = ss.Ctx.__init__

        def pit_init(self, data, a):
            init(self, data, a)
            self.priced = pd.Index([s for s in self.priced if P.member(s, a)])
        ss.Ctx.__init__ = pit_init
        try:
            extra["base_pit"] = {k: ss.run(lambda c, k=k: c.raw[k], _DATA["dow_pit"]) for k in V.EXISTING}
        finally:
            ss.Ctx.__init__ = init
    pickle.dump(dict(runs=runs, base=base, at=datetime.now().isoformat(timespec="seconds"), **extra), open(out_pkl, "wb"))
    report(which)


def report(which: str) -> None:
    R = pickle.load(open(os.path.join(HERE, f"count_pulse_{which}.pkl"), "rb"))
    runs, base = R["runs"], R["base"]
    eras = V.DISC_ERAS if which == "disc" else V.ALL_ERAS
    pd.set_option("display.width", 260)
    rows = []
    for k in CONFIGS:
        row, ok = {"config": f"{k} {NAMES[k]}"}, True
        for u in V.STOCKS:
            for _, x in V.era_table({k: runs[(k, u)]}, base[u], eras).iterrows():
                row[f"{u[:4]}:{x['era']}"] = x["margin"]
                ok &= x["margin"] > 0
            row[f"cagr_{u[:4]}"] = V.cagr(runs[(k, u)])
        ex = [(runs[(k, u)]["ret"] - base[u][max(V.EXISTING, key=lambda q: V.cagr(base[u][q]))]["ret"]).rename(u)
              for u in V.STOCKS]
        X = pd.concat(ex, axis=1).dropna().mean(axis=1)
        row["t_full"] = float(X.mean() / (X.std(ddof=1) / np.sqrt(len(X))))
        if which == "hold":
            e3 = lambda r: ss._era(r, "2020-01-01", None)      # noqa: E731
            row["pit_E3"] = V.cagr(e3(runs[(k, "dow_pit")])) - max(V.cagr(e3(v)) for v in R["base_pit"].values())
            row["etf"] = V.cagr(runs[(k, "etf_27")]) - max(V.cagr(v) for v in base["etf_27"].values())
            row["VERDICT"] = ("ACCEPTED" if ok and row["pit_E3"] >= 0 and row["t_full"] >= T_BAR else
                              "UNPROVEN" if ok and row["pit_E3"] >= 0 else "REJECTED")
        for u in V.STOCKS:
            m = ss.metrics(runs[(k, u)])
            row[f"turn_{u[:4]}"] = m["turnover"]
            row[f"corrEW_{u[:4]}"] = float(runs[(k, u)]["ret"].corr(base[u]["EW"]["ret"]))
        rows.append(row)
    print(f"\n══ PART B · portfolios ({'2007-19' if which == 'disc' else 'full, holdout'}, run {R['at']}) · "
          "margin over the best of EW/ERC/HRP per cell, %/yr net")
    best = {u: {e: max(V.EXISTING, key=lambda q: V.cagr(ss._era(base[u][q], a, b))) for e, a, b in eras} for u in V.STOCKS}
    print("best existing per cell:", best)
    print(pd.DataFrame(rows).round(2).to_string(index=False))


def check() -> None:
    print("pulse gate S = C·(1 − tanh(u·sgn C)):")
    for C, u in ((5, -1), (5, 1), (-5, 1), (-5, -1), (0, 2)):
        print(f"   C {C:+d}, u {u:+d} → S {pulse_score(np.float64(C), np.float64(u)):+.2f}")
    rng = np.random.default_rng(0)
    rows = []
    for m in range(120):
        for s in range(-3, 4):
            y = rng.normal(0.004 * s, 0.03, 4)
            rows += [dict(month=m, C=float(s), y=v) for v in y]
    mu = eb_map(pd.DataFrame(rows), ["C"])
    print("EB map, true effect 0.4%·C:", " ".join(f"{int(c):+d}:{v * 100:+.2f}" for c, v in mu.items()))
    rows = [dict(month=m, C=float(s), y=rng.normal(0, 0.03)) for m in range(120) for s in range(-3, 4) for _ in range(4)]
    mu = eb_map(pd.DataFrame(rows), ["C"])
    print("EB map, pure noise (flat, near 0):", " ".join(f"{int(c):+d}:{v * 100:+.3f}" for c, v in mu.items()))
    d = ss.load("nifty_50", holdout=False)
    X = panels(d)
    C = X["C"].stack()
    print(f"Nifty 2007-19 · C range [{C.min():.0f}, {C.max():.0f}] · mean {C.mean():+.2f} · sd {C.std():.2f} · "
          + " · ".join(f"{k} mean {X[k].stack().mean():+.2f}" for k in TAPES))
    H = history(d)
    print(f"history rows {len(H)} · months {H['month'].nunique()} · mean relative return {H['y'].mean():+.5f} (≈ 0)")
    for k in CONFIGS:
        ctx = ss.Ctx(d, d["months"][100])
        w = style(ctx, k).reindex(ctx.priced)
        print(f"  {k} {NAMES[k]:26s} ok={bool(np.isfinite(w).all() and (w >= 0).all() and w.sum() > 0)} "
              f"names>0 {int((w > 1e-12).sum())} · max/min nonzero {float(w.max() / w[w > 1e-12].min()):.2f}")
    ctx = ss.Ctx(d, d["months"][20])
    print("K3 before 36 months of history → equal weight:", bool(np.allclose(style(ctx, "K3"), 1.0 / len(ctx.priced))))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    arg = sys.argv[2] if len(sys.argv) > 2 else "disc"
    {"check": check, "mechanism": lambda: mechanism(arg), "portfolio": lambda: portfolio(arg),
     "report": lambda: report(arg)}[cmd]()

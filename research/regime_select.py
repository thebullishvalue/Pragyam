"""
research/regime_select.py — the style chosen by the regime: Pragyam reads its own eight-factor regime and picks the
weighting style, so the user sets only the date and the universe.

THE VISION (owner, 2026-12-06)
    "The system decides the style to use based on the regime analysis Pragyam already computes; the user selects the
    analysis date and every config other than the style. Take the existing styles, add Anumaan Tree and the other
    potential styles to the mix, analyse how an auto-selector can be built from the regime tab's data, and try to beat
    the existing styles. Be exhaustive in the logic and perfect in the mechanism."

PRE-REGISTRATION (written and committed before any style return below is computed)
═══════════════════════════════════════════════════════════════════════════════════

1 · THE REGIME — regime.MarketRegimeDetector, unchanged, exactly as the app runs it: the last 10 daily snapshots up to
    and including the rebalance date (the first trading day of the month), the universe's own names (on the Dow's
    actual members, the members of that date), read at that close; the book it chooses is held to the next rebalance.
    What it gives, all of it "regime tab data": the label (seven), the composite score, the eight factor scores.
    Snapshots: the research harness's own indicator panels (backdata's indicators) for Nifty 50, Dow 30 and the Dow's
    actual members; for Nifty Next 50, S&P 60 and the ETF book through its indices, backdata.calculate_all_indicators
    run here on the same cleaned bars as their Anumaan panels (indices without volume carry no oscillator and no
    volume profile — the detector then reads the factors it can).
    STATES. The app's own three "mixes" (REGIME_MIX_MAP) were checked before any return: on Nifty 50, 2007-19, its
    Bull mix fired in 3 of 155 months. The labels are grouped by direction instead:
        UP   = STRONG_BULL, BULL, WEAK_BULL  (composite ≥ 0.50)
        FLAT = CHOP                          (0.10 to 0.50)
        DOWN = WEAK_BEAR, BEAR, CRISIS       (below 0.10)
    A month whose detection fails reads FLAT, its factors 0; failures are counted.

2 · THE POOLS — the styles a selector may choose, each run alone first (net monthly returns, its own book):
    POOL3  Equal Weight, ERC, HRP — the shipped three: a selector over them ships with no new engine.
    POOL4  POOL3 + Anumaan Tree (research/anumaan_custom_hrp.py's A0).
    POOLX  POOL4 + up to four of the series' other 66 configurations (research/etf_all.configs), chosen mechanically
           on discovery data only (Nifty 50 and Dow 30, 2007-19, full books): eligible if its CAGR is no more than
           1.0%/yr below Equal Weight's on both, its tracking error against Equal Weight at least 1%/yr, and it is a
           monthly book (midline's three daily layers are not; daily count's P·…·15 carry their position count and
           at the full book are the ·30s, so they are left out); then greedily the eligible one whose monthly return
           over Equal Weight is least correlated (smallest largest |ρ|) with the members' already in (ERC, HRP, Tree
           over EW), until four are in or the smallest largest |ρ| exceeds 0.80. A0 itself is Tree.
    Where a chosen configuration needs the Pragyam risk-engine panels and a universe lacks them (Nifty Next 50, S&P
    60), they are built from the same bars, as research/pragyam_panels does.

3 · THE SELECTORS — each month, one style's book (the selector's own returns carry its switching turnover and costs):
    R    RULE, fixed by logic before any data: UP → the full-risk style (POOL3: Equal Weight; POOL4: Anumaan Tree),
         FLAT → ERC, DOWN → HRP — risk on when the market trends up, balanced when it chops, defensive when it falls,
         as the regime's own descriptions say (REGIME_DESCRIPTIONS).
    LEARNED — the target is each style's next-month return over the pool's mean ("relative"); the style with the
    highest estimate is held (ties to the pool's order); before 36 months of history, Equal Weight (the app's
    default).
         ·3   by state (UP / FLAT / DOWN): each state's mean, shrunk toward the style's mean in all states by empirical
              Bayes (τ² by moments across states; a state seen in under 3 months takes the prior).
         ·7   by label (seven): each label's mean shrunk toward its state's ·3 estimate the same way.
         ·F   by the factors: per style, ridge regression of relative return on the eight factor scores and the
              composite (standardised; penalty λ = n, coefficients about halved), intercept the style's mean.
    Two ways each is learned:
         F·  FIXED  — fitted once on discovery (Nifty 50 and Dow 30 pooled, 2007-19) and frozen: what would ship as
                      constants in the app, applied to any universe. Its discovery cells are in-sample.
         W·  WALK-FORWARD — refitted every month on the universe's own past only.
    20 configurations: R × {POOL3, POOL4}; {F3, F7, FF, W3, W7, WF} × {POOL3, POOL4, POOLX}.
    CONTROLS (reported, never candidates): ORACLE (next month's best style, known in advance — the ceiling); MOM12
    (the style with the best last 12 months — a selector that ignores the regime); BLEND (the pool's books averaged);
    RANDOM (1000 random monthly picks, standalone returns — where a selector's pick sits among chance).

4 · MECHANISM (Part A — discovery only, recorded and committed before Part B): months per label and state, and how
    often the state holds to the next month; each style's relative return by state, with t; the oracle's ceiling and
    how often each style is the month's best; whether the state explains the relative returns (F-test) and whether
    the factors forecast them out of sample (walk-forward R²); how often last month's best style is this month's.

5 · THE BAR — "beats the existing styles": net CAGR above the BEST of Equal Weight, ERC and HRP (the hindsight
    choice, per cell) in every out-of-sample cell, and t ≥ 2.81 (one-sided 5%, Bonferroni over 20) for the monthly
    excess over each universe's full-span best of the three, Nifty 50 and Dow 30 averaged by month.
        out-of-sample cells, R and W·:  Nifty 50 and Dow 30 × E1 (to 2013), E2 (2014-19), E3 (2020-26); the Dow's
                                        actual members from 2020; the ETF book through its indices (2011-26)
        out-of-sample cells, F·:        Nifty 50 and Dow 30 × E3; the Dow's actual members from 2020; the ETF book
                                        (t over 2020-26 only)
    Nifty Next 50 and S&P 60 (today's constituents, survivorship in every style alike) are reported, not required.
    SIP (research/sip_test.py): every configuration's XIRR against the best of the three and the index fund, and the
    share of 5- and 10-year SIPs won against the best of the three, on all six universes.
    A configuration that passes is put forward as the auto-selector, with its pool; none passing, the regime stays
    context, as the app says today.

6 · ORDER: the regime series and POOLX's choice (discovery returns of the 66 only) → Part A on 2007-19, recorded →
    Part B: every selector on 2007-19 (Nifty 50, Dow 30), recorded, the F· maps frozen → Part C, once: 2020-26, the
    Dow's actual members, the ETF book, Nifty Next 50, S&P 60, SIP.

PRE-STATED EXPECTATION. Equal Weight, ERC and HRP differ mainly in how much they hold of volatile names; which wins a
month is mostly whether volatile names rose. A regime read at the close says what the market has done; what pays
next month depends on what it does next, and at turning points (2009, 2020) DOWN regimes would hold HRP into the
rebound. The oracle's ceiling will be large; the selectors will recover little of it. The app's own history says
per-regime calibration failed its gate before (app.py, header).

RESULT — recorded below after each part, never before.

THE REGIME SERIES (2026-12-06): no detection failed on any universe. States, months UP / FLAT / DOWN: Nifty 50
77/84/75 · Dow 30 83/89/64 · the Dow's actual members 26/37/30 · ETF book 62/59/61 · Nifty Next 50 77/94/87 · S&P 60
82/111/65. THE STATE HOLDS TO THE NEXT MONTH ONLY 30-44% OF THE TIME (chance, three states: 33%): read monthly, the
ten-day regime is close to noise.
POOLX (discovery only): 28 of 59 eligible; added, by smallest largest |ρ| with the members over EW —
koopman_modes(rank=4) 0.04 · fractal_memory(lookback=1008) 0.12 · moving_frame(c=0.0) 0.27 · topological_switch(thr=0.5,
H0) 0.36.

PART A (discovery 2007-19, recorded before Part B)
    Relative return by state, %/month (t), POOL3:
                      Nifty 50                               Dow 30
                EW            ERC           HRP          EW            ERC           HRP
        UP     −0.21 (−2.1)  +0.03 (+1.3)  +0.18 (+1.6)   −0.01 (−0.2)  −0.02 (−2.1)  +0.04 (+0.6)
        FLAT   +0.07 (+0.6)  −0.02 (−1.6)  −0.05 (−0.4)   +0.26 (+3.5)  +0.00 (+0.0)  −0.26 (−3.7)
        DOWN   +0.21 (+1.4)  −0.04 (−2.0)  −0.17 (−1.2)   +0.04 (+0.3)  +0.01 (+0.5)  −0.05 (−0.3)
    1. On Nifty the regime points the OTHER WAY from the logic of rule R: after UP months HRP leads and Equal Weight
       lags; after DOWN months Equal Weight leads — volatile names rebound after falls and stall after rallies. R is
       built backwards for Nifty before it runs.
    2. On the Dow the pattern is different again: the spread sits in FLAT (Equal Weight +0.26, HRP −0.26), not in UP
       or DOWN. The two universes disagree, so one map fitted to both averages two different patterns.
    3. The eight factors do not forecast out of sample: walk-forward R² −0.11 to +0.05, on the Dow negative for every
       style.
    4. The state's F-test is below 0.05 for EW and ERC on Nifty, EW and HRP on the Dow, Tree in POOLX on Nifty — 6 of
       30 tests, against 1.5 expected by chance; the effects are real in-sample and of the size of 0.2%/month.
    5. The ceiling is large and out of reach: the oracle makes 28.5%/yr on Nifty (POOL3) against the best fixed
       19.25, 21.6 against 16.2 on the Dow; 45.8 and 32.0 with POOLX.
    6. The month's best style repeats 45% (Nifty) and 49% (Dow) of the time, POOL3 — not persistence: with HRP and
       Equal Weight each best in 40-60% of months, the chance of a repeat is 43% and 48%.

PART B (discovery 2007-19, Nifty 50 and Dow 30; recorded before Part C) — margin over the best of EW / ERC / HRP, %/yr
                    Nifty E1  Nifty E2  Dow E1  Dow E2   t (out of sample)   switches/yr
    R·POOL3          −2.20    −2.72    −0.88   −1.85    −2.37               7
    R·POOL4          −0.63    −0.72    −1.34   −0.71    −0.78               7
    W3·POOL3         −1.69    −0.38    −0.01   −0.09    +0.14               2
    W3·POOL4         −1.93    +2.27    −0.07   +0.66    +0.83               2-3
    W3·POOLX         −4.48    +5.01    −2.24   +0.05    +0.20               1-2
    W7·POOL3/4/X     −2.40 to −4.08 in E1 · t −0.19 / +0.56 / +0.56
    WF·POOL3         −0.25    +0.10    −0.39   −0.04    +0.54               2-5
    WF·POOL4         +0.75    +1.02    −1.26   +1.35    +1.07               4-5
    WF·POOLX         −2.36    +4.56    −1.70   +1.61    +0.88               5-6
    controls: ORACLE POOL3 +10.5 / +6.5 / +6.6 / +3.9 · MOM12 t −0.70 / −0.11 / +0.29 · BLEND t −1.20 / −0.35 / +0.76
    F· maps are fitted on these months (in-sample): F3·POOL4 +1.00 / +2.60 / +0.25 / +2.06; FF·POOLX +2.98 / +7.98 /
    +4.43 / +1.76 — their test is Part C.
    1. Rule R is beaten by the regime it reads, as Part A showed: R·POOL3 −2.37 t, behind in all four cells.
    2. Out of sample (W·), no selector is near the bar: best t 1.07 (WF·POOL4); E1 is lost by every W· (36 months on
       Equal Weight while it learns, then maps learned from 2007-10's crash).
    3. The seven labels add nothing to the three states: every label's estimate shrinks fully to its state's (τ² = 0;
       F7 = F3 and W7 ≈ W3, the largest gap 5.5 bp/month).
    4. THE FROZEN MAPS (what would ship), estimated relative return, bp/month:
           F3·POOL3   UP → HRP (+4.7)    FLAT → EW (+12.5)    DOWN → EW (+9.5)
           F3·POOL4   UP → Tree (+8.7)   FLAT → Tree (+19.0)  DOWN → EW (+9.4)
           F3·POOLX   topological_switch(0.5, H0) in every state (+20.7) — no longer a selector: one style, chosen
                      for its 2007-19 record
       F3·POOL4 holds Tree 70-76% of months and Equal Weight the rest.

PART C (run once, 2026-12-06 18:08) — margin over the best of EW / ERC / HRP, %/yr; t as pre-registered (F·: 2020-26)
                   Nifty E3  Dow E3  actual Dow  ETF book  Nifty Next 50  S&P 60    t
    R·POOL3         −0.53    −1.70    −0.47     −0.24     −2.45          −2.86    −2.34
    R·POOL4         −0.10    −1.07    −1.31     +0.73     −0.30          −1.37    −1.06
    F3·POOL3        −1.75    −0.26    −0.52     −1.07     −1.28          +0.28    −1.52
    F3·POOL4        +0.68    +2.21    −0.40     +0.27     +0.76          +1.48    +1.39
    F3·POOLX        +8.09    −1.46    −4.10     −0.31     −1.92          +6.68    +1.36
    FF·POOL3        −2.00    +0.29    +0.37     −0.85     −1.22          +0.44    −1.82
    FF·POOL4        +0.95    +1.37    −0.51     −0.06     +0.89          +1.74    +1.14
    FF·POOLX        +9.02    −0.29    −3.99     −0.55     −1.80          +7.23    +1.97
    W3·POOL3        −0.72     0.00    −0.69     −0.62     −1.20          −0.70    −0.82
    W3·POOL4        +0.68    +2.01    −1.61     +0.20     +0.72          −0.50    +1.48
    W3·POOLX        +6.76    +1.10    −1.66     +0.09     −0.06          +5.54    +1.48
    W7·POOL3/4/X    as W3 within 0.4 bar S&P 60 (POOL4 +0.32, POOLX +6.45) and POOLX's actual Dow −0.25, ETF +1.07
                                                                                          t −1.30 / +1.05 / +1.81
    WF·POOL3        −1.89    +0.09    +0.71     −1.64     −0.40          −0.13    −0.48
    WF·POOL4        +0.14    +1.63    +0.17     −1.41     +0.32          +0.62    +1.24
    WF·POOLX        +5.85    +2.38    +0.10     −0.62     +0.15          +4.75    +2.26 (Nifty E1 −2.36)
    controls: ORACLE POOL3 +4.9 / +5.6 / +6.6 / +5.3 (… the ceiling); MOM12 POOL4 −0.11 / +0.27 / +0.02 / −0.30;
              BLEND POOL4 −0.77 / −0.50 / −0.22 / −0.16
    NONE OF THE 20 PASSES. Highest t: WF·POOLX 2.26 (bar 2.81), and it lost Nifty E1 and the ETF book.
    1. AGAINST HOLDING TREE OUTRIGHT (Tree alone over the best of the three: +0.70 / +2.01 / +0.31 / +0.64 / +1.96 /
       +0.90): every POOL4 selector trails plain Anumaan Tree on the actual Dow and Nifty Next 50, and all but
       R·POOL4 (+0.09) on the ETF book — F3·POOL4 −0.02 / +0.19 / −0.71 / −0.37 / −1.20 / +0.58; W3·POOL4 −0.02 /
       0.00 / −1.92 / −0.43 / −1.24 / −1.40.
       The regime switching subtracts; what the POOL4 selectors earn is the Tree they hold most of the time.
    2. The POOLX gains are one member's: topological_switch(0.5, H0) alone is +8.09 on Nifty from 2020 and +6.68 on
       S&P 60, −4.10 on the actual Dow and −1.92 on Nifty Next 50 — the selectors that hold it inherit both.
    3. Among the shipped three (POOL3) the regime never helps: every POOL3 selector is behind the best of the three on
       the ETF book and on Nifty from 2020, and t runs −2.34 to −0.48.
    4. Of the oracle's gap over the pool's best fixed style the selectors recover −10% to +9% (Nifty and Dow, full
       span).
SIP (one unit a month; F· XIRRs include their in-sample years 2009-19): F3·POOL4 wins 67-86% of 5-year SIPs
    against the best of the three on today's constituents and the ETF book and 18% on the Dow's actual members, where
    no POOL4 selector wins more than WF·POOL4's 41% (R·POOL4 and W3·POOL4 none). R·POOL4 and WF·POOL4 also lose most
    5-year SIPs elsewhere (R: Dow 17%, S&P 60 24%; WF: ETF 25%). POOL3 selectors lose most windows on most universes
    (W3·POOL3 0-25% of 5-year SIPs). F3·POOL4's SIP XIRR against plain Tree's (research/sip_test.py): Nifty 23.00 /
    21.99 · Dow 18.52 / 18.48 · actual Dow 12.44 / 12.06 · ETF book 15.43 / 15.71 · Nifty Next 50 28.74 / 30.39 ·
    S&P 60 21.02 / 20.66 — on the actual Dow both trail Equal Weight's 12.87.

VERDICT. A regime auto-selector can be built — the frozen F3·POOL4 map is three lines (UP → Tree, FLAT → Tree, DOWN
→ Equal Weight) — but it does not beat the existing styles: it fails the actual Dow, its t is 1.39, and it does no
better than holding Anumaan Tree all the time. The reasons are in Part A and do not depend on the selector's design:
the monthly regime is close to noise (it holds 30-44% of months against 33% by chance), its link to which style
wins next runs against the obvious logic on Nifty and differs on the Dow, and the factor scores do not forecast out
of sample. By the rule fixed beforehand the regime stays context, as the app says.


Run:   python research/regime_select.py ind | regimes | poolx | partA | partB | partC | sip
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
from scipy.stats import f as f_dist
from scipy.stats import norm

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "candidates"))
sys.path.insert(0, os.path.dirname(HERE))

import style_search as ss                         # noqa: E402
import style_search_v14 as V                      # noqa: E402
import style_search_pit as PIT                    # noqa: E402
import style_blends as sb                         # noqa: E402
import f_pragyam as F                             # noqa: E402
import pragyam_panels as pp                       # noqa: E402
import pragyam_engine as eng                      # noqa: E402
import anumaan_custom_hrp as H                    # noqa: E402
import etf_all as EA                              # noqa: E402
import sip_test as S                              # noqa: E402
import spectrum_count as SC                       # noqa: E402
import backdata as bd                             # noqa: E402
from regime import MarketRegimeDetector           # noqa: E402

UNIVERSES = ("nifty_50", "dow_30", "dow_pit", S.IDX, "nn50", "sp60")
FRESH = ("nn50", "sp60", S.IDX)
for _u in FRESH:
    F.ENGINE_KEY[_u] = _u
NEED = ("rsi latest", "osc latest", "ma200 latest", "ma90 latest", "zscore latest", "dev20 latest", "ma20 latest",
        "vap latest")
STATE = {"STRONG_BULL": "UP", "BULL": "UP", "WEAK_BULL": "UP", "CHOP": "FLAT", "WEAK_BEAR": "DOWN", "BEAR": "DOWN",
         "CRISIS": "DOWN", "UNKNOWN": "FLAT"}
STATES = ("UP", "FLAT", "DOWN")
LABELS = ("STRONG_BULL", "BULL", "WEAK_BULL", "CHOP", "WEAK_BEAR", "BEAR", "CRISIS")
FACTORS = ("momentum", "trend", "breadth", "velocity", "extremes", "volatility", "correlation", "acceptance")
FEATS = tuple(f"f_{k}" for k in FACTORS) + ("score",)
POOL3 = ("EW", "ERC", "HRP")
POOL4 = POOL3 + ("TREE",)
RULE = {"POOL3": {"UP": "EW", "FLAT": "ERC", "DOWN": "HRP"}, "POOL4": {"UP": "TREE", "FLAT": "ERC", "DOWN": "HRP"}}
DEFAULT = "EW"
MIN_HIST = 36
CONFIGS = [("R", "POOL3"), ("R", "POOL4")] + [(s, p) for s in ("F3", "F7", "FF", "W3", "W7", "WF")
                                               for p in ("POOL3", "POOL4", "POOLX")]
K = len(CONFIGS)
T_BAR = float(norm.ppf(1.0 - 0.05 / K))
SPLIT = pd.Timestamp("2020-01-01")
P_REG = os.path.join(HERE, "regime_series.pkl")
P_X = os.path.join(HERE, "regime_poolx.pkl")
P_DISC = os.path.join(HERE, "regime_disc.pkl")
P_FULL = os.path.join(HERE, "regime_full.pkl")


def _p(*a):
    print(*a, flush=True)


# ── data ───────────────────────────────────────────────────────────────────────────────────────────
def load(u: str, disc: bool = False) -> dict:
    if u == "dow_pit":
        return pickle.load(open(PIT.PKL, "rb"))
    return ss.load(u, holdout=not disc)


def ind() -> None:
    """backdata's indicators for the universes the harness built without them."""
    osc = bd.LiquidityOscillator()
    for u in FRESH:
        t0 = time.time()
        cols = {c: {} for c in NEED}
        for name, d in SC._bars(u).items():
            x = bd.calculate_all_indicators(d[["open", "high", "low", "close", "volume"]].copy(), osc)
            if x is None:
                continue
            for c in NEED:
                if c in x.columns:
                    cols[c][name] = x[c]
        P = {c: pd.DataFrame(v).sort_index() for c, v in cols.items() if v}
        pickle.dump(P, open(os.path.join(HERE, f"regime_ind_{u}.pkl"), "wb"))
        _p(f"  indicators {u}: {len(P.get('rsi latest', pd.DataFrame()).columns)} names · columns {sorted(P)} · {time.time() - t0:.0f}s")


def ind_panels(d: dict) -> dict:
    if d["panels"]:
        return d["panels"]
    P = pickle.load(open(os.path.join(HERE, f"regime_ind_{d['u']}.pkl"), "rb"))
    cal = d["px"].index
    return {c: p.reindex(p.index.union(cal)).ffill(limit=5).reindex(cal) for c, p in P.items()}


# ── 1 · the regime series ──────────────────────────────────────────────────────────────────────────
def regime_series(d: dict, members=None) -> pd.DataFrame:
    P, px = ind_panels(d), d["px"]
    cal = px.index
    det = MarketRegimeDetector()
    rows = []
    for a in d["months"][:-1]:
        i = cal.get_loc(a)
        hist = []
        for t in cal[max(0, i - 9): i + 1]:
            df = pd.DataFrame({c: P[c].loc[t] for c in NEED if c in P and t in P[c].index})
            df["price"] = px.loc[t]
            df = df[df["price"].notna()]
            if members is not None:
                df = df[[members(s, a) for s in df.index]]
            hist.append((t, df))
        ok = True
        try:
            r = det.detect(hist, analysis_date=a).to_dict()
            lab = r["regime"]
            fs = {f"f_{k}": float((r["factors"].get(k) or {}).get("score", 0.0) or 0.0) for k in FACTORS}
            sc = float(r["composite_score"])
        except Exception:
            ok, lab, sc = False, "UNKNOWN", 0.0
            fs = {f"f_{k}": 0.0 for k in FACTORS}
        if not np.isfinite(sc):
            ok, sc = False, 0.0
        rows.append(dict(month=a, label=lab, state=STATE.get(lab, "FLAT"), score=sc, ok=ok,
                         **{k: (v if np.isfinite(v) else 0.0) for k, v in fs.items()}))
    return pd.DataFrame(rows).set_index("month")


def regimes() -> None:
    out = {}
    for u in UNIVERSES:
        d = load(u)
        out[u] = regime_series(d, PIT.member if u == "dow_pit" else None)
        z = out[u]
        stay = float((z["state"] == z["state"].shift(-1)).iloc[:-1].mean())
        _p(f"  {u:9s} {len(z)} months · failures {int((~z['ok']).sum())} · states {z['state'].value_counts().to_dict()}"
           f" · labels {z['label'].value_counts().to_dict()} · state holds next month {stay:.0%}")
    pickle.dump(dict(series=out, at=datetime.now().isoformat(timespec="seconds")), open(P_REG, "wb"))


def reg(u: str) -> pd.DataFrame:
    return pickle.load(open(P_REG, "rb"))["series"][u]


# ── 2 · the pools ──────────────────────────────────────────────────────────────────────────────────
_DATA: dict = {}


def _pit(fn):
    return SC._pit(fn)


def processed(w, priced) -> pd.Series:
    w = pd.Series(w, dtype=float)
    w = w[w.index.isin(priced)].clip(lower=0.0).fillna(0.0)
    return sb.cut(w.sort_values(ascending=False, kind="stable"), None)


def style_fn(name: str):
    if name in POOL3:
        return lambda c: c.raw[name]
    if name == "TREE":
        return lambda c: H.style(c, "A0")
    i = [lab for _, lab, _ in EA.configs()].index(name)
    return EA.fn_of(EA.configs()[i][2][1])


def _style_job(args):
    name, u = args
    d = _DATA[u]
    f = style_fn(name)
    store = {}

    def g(c):
        w = f(c)
        store[c.date] = processed(w, c.priced)
        return w
    t0 = time.time()
    r = _pit(lambda: ss.run(g, d)) if u == "dow_pit" else ss.run(g, d)
    return (name, u), r, store, time.time() - t0


def run_styles(names, us, disc: bool) -> dict:
    for u in us:
        _DATA[u] = load(u, disc)
    R, W = {}, {}
    with Pool(4) as pool:
        for (name, u), r, store, secs in pool.imap_unordered(_style_job, [(n, u) for u in us for n in names]):
            R[(name, u)], W[(name, u)] = r, store
            _p(f"    {u:9s} {name:40s} {secs:5.0f}s")
    return dict(R=R, W=W)


def poolx() -> None:
    if os.path.exists(P_X):
        raise SystemExit("POOLX was chosen once already — see " + P_X)
    labs = [lab for s, lab, (kind, spec) in EA.configs() if kind == "m" and not lab.startswith("A0 ")
            and not (spec[0] == "dc" and spec[3] == 15)]
    res = run_styles(list(POOL4) + labs, V.STOCKS, disc=True)
    R = res["R"]
    rel = {n: pd.concat([R[(n, u)]["ret"] - R[("EW", u)]["ret"] for u in V.STOCKS], ignore_index=True)
           for n in list(POOL4) + labs}
    rows = []
    for n in labs:
        gap = min(V.cagr(R[(n, u)]) - V.cagr(R[("EW", u)]) for u in V.STOCKS)
        te = float(rel[n].std() * np.sqrt(12) * 100)
        rows.append(dict(name=n, gap=gap, te=te, eligible=gap >= -1.0 and te >= 1.0))
    T = pd.DataFrame(rows).set_index("name")
    members, chosen, trail = ["ERC", "HRP", "TREE"], [], []
    cand = list(T.index[T["eligible"]])
    while cand and len(chosen) < 4:
        score = {n: max(abs(float(np.corrcoef(rel[n], rel[m])[0, 1])) for m in members) for n in cand}
        best = min(score, key=score.get)
        if score[best] > 0.80:
            break
        chosen.append(best)
        members.append(best)
        cand.remove(best)
        trail.append((best, round(score[best], 3)))
    pickle.dump(dict(chosen=chosen, trail=trail, table=T, R=R, W=res["W"], at=datetime.now().isoformat(timespec="seconds")),
                open(P_X, "wb"))
    _p(f"  eligible {int(T['eligible'].sum())} of {len(T)} · POOLX adds {trail}")
    _p(T.sort_values("gap", ascending=False).round(2).to_string())


def pools() -> dict:
    X = pickle.load(open(P_X, "rb"))["chosen"]
    return {"POOL3": POOL3, "POOL4": POOL4, "POOLX": POOL4 + tuple(X)}


# ── 3 · the selectors ──────────────────────────────────────────────────────────────────────────────
def eb(Y: pd.DataFrame, z: pd.Series, prior: pd.DataFrame) -> pd.DataFrame:
    """Per style, each state's mean shrunk toward prior.loc[state, style] (empirical Bayes, τ² by moments)."""
    out = {}
    for s in Y.columns:
        g = Y[s].groupby(z)
        m, n, v = g.mean(), g.count(), g.var(ddof=1)
        pri = prior[s].reindex(m.index)
        se2 = (v / n).where(n >= 3)
        dev = (m - pri)[se2.notna()]
        tau2 = max(float((dev ** 2).mean() - se2.dropna().mean()), 0.0) if len(dev) >= 2 else 0.0
        shrink = (tau2 / (tau2 + se2)).fillna(0.0)
        est = pri + shrink * (m - pri)
        out[s] = est
    return pd.DataFrame(out)


def fit(Y: pd.DataFrame, Z: pd.DataFrame, kind: str):
    """A fitted map from regime rows to each style's estimated relative return."""
    if kind == "3":
        prior = pd.DataFrame({s: Y[s].mean() for s in Y.columns}, index=list(STATES))
        est = eb(Y, Z["state"], prior).reindex(list(STATES))
        est = est.fillna(prior)
        return ("3", est)
    if kind == "7":
        e3 = fit(Y, Z, "3")[1]
        prior = pd.DataFrame({s: [e3.loc[STATE[lab], s] for lab in LABELS] for s in Y.columns}, index=list(LABELS))
        est = eb(Y, Z["label"], prior).reindex(list(LABELS)).fillna(prior)
        return ("7", (est, e3))
    X = Z[list(FEATS)].astype(float)
    mu, sd = X.mean(), X.std(ddof=0).replace(0.0, 1.0)
    Q = ((X - mu) / sd).to_numpy()
    n = len(Q)
    A = Q.T @ Q + n * np.eye(Q.shape[1])
    B = np.linalg.solve(A, Q.T @ (Y - Y.mean()).to_numpy())
    return ("F", (mu, sd, Y.mean(), B))


def predict(model, row: pd.Series) -> pd.Series:
    kind, m = model
    if kind == "3":
        return m.loc[row["state"]]
    if kind == "7":
        est, e3 = m
        return est.loc[row["label"]] if row["label"] in est.index else e3.loc[row["state"]]
    mu, sd, ybar, B = m
    x = ((row[list(FEATS)].astype(float) - mu) / sd).to_numpy()
    return ybar + pd.Series(x @ B, index=ybar.index)


def pick(est, pool) -> str:
    if est is None:
        return DEFAULT
    est = est.reindex(list(pool))
    return str(est.idxmax()) if est.notna().any() else DEFAULT


def relative(R: dict, u: str, pool) -> pd.DataFrame:
    M = pd.DataFrame({s: R[(s, u)]["ret"] for s in pool})
    return M.sub(M.mean(axis=1), axis=0)


def choices(sel: str, pool_name: str, pool, u: str, R: dict, Z: pd.DataFrame, fixed: dict) -> pd.Series:
    """The style held each month by one configuration on one universe."""
    idx = R[(pool[0], u)].index
    if sel == "R":
        return pd.Series([RULE[pool_name][Z.loc[a, "state"]] for a in idx], index=idx)
    if sel.startswith("F"):
        model = fixed[(sel[1], pool_name)]
        return pd.Series([pick(predict(model, Z.loc[a]), pool) for a in idx], index=idx)
    Y = relative(R, u, pool)
    out = []
    for k, a in enumerate(idx):
        if k < MIN_HIST:
            out.append(DEFAULT)
            continue
        model = fit(Y.iloc[:k], Z.loc[idx[:k]], sel[1])
        out.append(pick(predict(model, Z.loc[a]), pool))
    return pd.Series(out, index=idx)


def controls(pool, u: str, R: dict) -> dict:
    M = pd.DataFrame({s: R[(s, u)]["ret"] for s in pool})
    oracle = M.idxmax(axis=1)
    mom = [DEFAULT if k < 12 else str(M.iloc[k - 12:k].mean().idxmax()) for k in range(len(M))]
    return {"ORACLE": oracle, "MOM12": pd.Series(mom, index=M.index)}


def run_choice(d: dict, u: str, W: dict, ch: pd.Series = None, blend=None) -> pd.DataFrame:
    def fn(c):
        if blend is not None:
            ws = [W[(s, u)][c.date] for s in blend]
            idx = sorted(set().union(*[set(w.index) for w in ws]))
            return sum(w.reindex(idx, fill_value=0.0) for w in ws) / len(ws)
        return W[(ch.loc[c.date], u)][c.date]
    return _pit(lambda: ss.run(fn, d)) if u == "dow_pit" else ss.run(fn, d)


def random_pct(pool, u: str, R: dict, r_sel: pd.Series, n: int = 1000) -> float:
    """Where a selector's standalone-return CAGR sits among n random monthly picks (no switching costs either side)."""
    M = pd.DataFrame({s: R[(s, u)]["ret"] for s in pool}).to_numpy()
    rng = np.random.default_rng(2026)
    picks = rng.integers(0, M.shape[1], size=(n, M.shape[0]))
    sims = np.prod(1.0 + M[np.arange(M.shape[0]), picks], axis=1)
    return float(np.mean(sims < np.prod(1.0 + r_sel.to_numpy())))


# ── 4 · Part A: mechanism, discovery only ──────────────────────────────────────────────────────────
def partA() -> None:
    X = pickle.load(open(P_X, "rb"))
    R, P = X["R"], pools()
    _p(f"══ PART A · discovery 2007-19 · Nifty 50, Dow 30 · {datetime.now():%Y-%m-%d %H:%M}")
    for u in V.STOCKS:
        Z = reg(u)
        Z = Z[Z.index < SPLIT]
        idx = R[("EW", u)].index
        Zi = Z.reindex(idx)
        stay = float((Zi["state"] == Zi["state"].shift(-1)).iloc[:-1].mean())
        _p(f"\n── {u} · {len(idx)} months · states {Zi['state'].value_counts().to_dict()} · state holds next month {stay:.0%}")
        for pn in ("POOL3", "POOL4", "POOLX"):
            pool = P[pn]
            Y = relative(R, u, pool)
            M = pd.DataFrame({s: R[(s, u)]["ret"] for s in pool})
            _p(f"  {pn}: relative return by state, %/month (t)")
            rows = {}
            for st in STATES:
                m = Zi["state"] == st
                rows[st] = {s: f"{100 * Y.loc[m, s].mean():+.2f} ({Y.loc[m, s].mean() / (Y.loc[m, s].std() / np.sqrt(m.sum())):+.1f})"
                            for s in pool} | {"months": int(m.sum())}
            _p(pd.DataFrame(rows).T.to_string())
            ftests = []
            for s in pool:
                y, z = Y[s], Zi["state"]
                gm = y.groupby(z).mean()
                ssb = float(sum(y[z == k].count() * (gm[k] - y.mean()) ** 2 for k in gm.index))
                ssw = float(sum(((y[z == k] - gm[k]) ** 2).sum() for k in gm.index))
                df1, df2 = len(gm) - 1, len(y) - len(gm)
                Fv = (ssb / df1) / (ssw / df2) if df1 > 0 and ssw > 0 else np.nan
                ftests.append(f"{s} p={1 - f_dist.cdf(Fv, df1, df2):.2f}")
            _p("  does the state explain it (F-test): " + " · ".join(ftests))
            oos = []
            for s in pool:
                e1, e0 = [], []
                for k in range(MIN_HIST, len(idx)):
                    mdl = fit(Y.iloc[:k], Zi.iloc[:k], "F")
                    e1.append(float(Y[s].iloc[k] - predict(mdl, Zi.iloc[k])[s]))
                    e0.append(float(Y[s].iloc[k] - Y[s].iloc[:k].mean()))
                oos.append(f"{s} {1 - np.sum(np.square(e1)) / np.sum(np.square(e0)):+.3f}")
            _p("  factors' out-of-sample R² (walk-forward ridge against the running mean): " + " · ".join(oos))
            best = M.idxmax(axis=1)
            orc = (1.0 + M.max(axis=1)).prod() ** (12 / len(M)) * 100 - 100
            fx = max(V.cagr(R[(s, u)]) for s in pool)
            persist = float((best == best.shift(1)).iloc[1:].mean())
            _p(f"  oracle {orc:.1f}%/yr against the best fixed {fx:.2f} · month's best: {best.value_counts(normalize=True).round(2).to_dict()}"
               f" · last month's best is this month's {persist:.0%} (chance {1 / len(pool):.0%})")


# ── 5 · Part B: discovery, and the fixed maps ──────────────────────────────────────────────────────
def evaluate(R, W, us, disc: bool, fixed: dict) -> dict:
    P = pools()
    out = {}
    for u in us:
        d = load(u, disc)
        Z = reg(u)
        for sel, pn in CONFIGS:
            ch = choices(sel, pn, P[pn], u, R, Z, fixed)
            out[(sel, pn, u)] = dict(choice=ch, run=run_choice(d, u, W, ch))
        for pn in ("POOL3", "POOL4", "POOLX"):
            for k, ch in controls(P[pn], u, R).items():
                out[(k, pn, u)] = dict(choice=ch, run=run_choice(d, u, W, ch))
            out[("BLEND", pn, u)] = dict(choice=None, run=run_choice(d, u, W, blend=P[pn]))
        _p(f"    selectors done: {u}")
    return out


def fit_fixed(R: dict) -> dict:
    P = pools()
    fixed = {}
    for pn, pool in P.items():
        Y = pd.concat([relative(R, u, pool) for u in V.STOCKS], ignore_index=True)
        Z = pd.concat([reg(u).reindex(R[(pool[0], u)].index) for u in V.STOCKS], ignore_index=True)
        for kind in ("3", "7", "F"):
            fixed[(kind, pn)] = fit(Y, Z, kind)
    return fixed


def partB() -> None:
    if os.path.exists(P_DISC):
        raise SystemExit("Part B has been run once already — see " + P_DISC)
    X = pickle.load(open(P_X, "rb"))
    R, W = dict(X["R"]), dict(X["W"])
    fixed = fit_fixed(R)
    out = evaluate(R, W, V.STOCKS, True, fixed)
    pickle.dump(dict(out=out, fixed=fixed, at=datetime.now().isoformat(timespec="seconds")), open(P_DISC, "wb"))
    report("B")


# ── 6 · Part C: once ───────────────────────────────────────────────────────────────────────────────
def engine_panels() -> None:
    """Pragyam risk-engine panels for universes that lack them, from the same bars (research/pragyam_panels)."""
    for u in ("nn50", "sp60"):
        p = os.path.join(HERE, f"pragyam_{u}.pkl")
        if os.path.exists(p):
            continue
        cols = {k: {} for k in pp.KEEP}
        for name, d in SC._bars(u).items():
            r = eng.run(d[["open", "high", "low", "close"]])
            for k in pp.KEEP:
                cols[k][name] = r[k]
        pickle.dump({"panels": {k: pd.DataFrame(v).sort_index() for k, v in cols.items()},
                     "meta": dict(universe=u, at=datetime.now().isoformat(timespec="seconds"))}, open(p, "wb"))
        _p(f"  engine panels {u}")


def partC() -> None:
    if os.path.exists(P_FULL):
        raise SystemExit("Part C has been run once already — see " + P_FULL)
    engine_panels()
    names = pools()["POOLX"]
    res = run_styles(names, UNIVERSES, disc=False)
    fixed = pickle.load(open(P_DISC, "rb"))["fixed"]
    out = evaluate(res["R"], res["W"], UNIVERSES, False, fixed)
    pickle.dump(dict(out=out, R=res["R"], at=datetime.now().isoformat(timespec="seconds")), open(P_FULL, "wb"))
    report("C")


# ── the report ─────────────────────────────────────────────────────────────────────────────────────
def _excess(r: pd.DataFrame, base: dict, a=None) -> pd.Series:
    best = max(POOL3, key=lambda k: V.cagr(base[k]))
    e = (r["ret"] - base[best]["ret"].reindex(r.index)).dropna()
    if a is not None:
        e = e[e.index >= a]
    e.index = pd.PeriodIndex(e.index, freq="M")
    return e


def report(part: str) -> None:
    if part == "B":
        D = pickle.load(open(P_DISC, "rb"))
        R = pickle.load(open(P_X, "rb"))["R"]
        us, eras = V.STOCKS, V.DISC_ERAS
    else:
        D = pickle.load(open(P_FULL, "rb"))
        R = D["R"]
        us, eras = UNIVERSES, V.ALL_ERAS
    out, P = D["out"], pools()
    base = {u: {s: R[(s, u)] for s in POOL3} for u in us}
    _p(f"══ PART {part} · run {D['at']} · bar t ≥ {T_BAR:.2f} over {K} configurations")
    for pn in ("POOL3", "POOL4", "POOLX"):
        _p(f"   {pn} = {P[pn]}")
    _p("   standalone CAGR, full span: " + " · ".join(
        f"{u} " + ", ".join(f"{s} {V.cagr(R[(s, u)]):.2f}" for s in P["POOLX"]) for u in us))
    rows = []
    keys = CONFIGS + [(c, p) for c in ("ORACLE", "MOM12", "BLEND") for p in ("POOL3", "POOL4", "POOLX")]
    for sel, pn in keys:
        row = dict(config=f"{sel}·{pn}")
        cells_ok = True
        for u in us:
            r = out[(sel, pn, u)]["run"]
            ch = out[(sel, pn, u)]["choice"]
            b = base[u]
            if u in V.STOCKS:
                for era, a, bb in eras:
                    x = ss._era(r, a, bb)
                    m = V.cagr(x) - max(V.cagr(ss._era(b[k], a, bb)) for k in POOL3)
                    row[f"{u[:4]}·{era}"] = round(m, 2)
                    if not sel.startswith("F") or era == "E3":
                        cells_ok &= m > 0
            elif u == "dow_pit":
                x = ss._era(r, "2020-01-01", None)
                m = V.cagr(x) - max(V.cagr(ss._era(b[k], "2020-01-01", None)) for k in POOL3)
                row["pit·E3"] = round(m, 2)
                cells_ok &= m >= 0
            else:
                m = V.cagr(r) - max(V.cagr(b[k]) for k in POOL3)
                row[f"{u[:6]}"] = round(m, 2)
                if u == S.IDX:
                    cells_ok &= m >= 0
            if ch is not None and u in V.STOCKS:
                row[f"{u[:4]}·switch/yr"] = round(float((ch != ch.shift(1)).iloc[1:].mean() * 12), 1)
        a0 = SPLIT if sel.startswith("F") else None
        if part == "B" and sel.startswith("F"):
            row["t"] = np.nan
        else:
            X = pd.concat([_excess(out[(sel, pn, u)]["run"], base[u], a0) for u in V.STOCKS], axis=1).dropna().mean(axis=1)
            row["t"] = round(float(X.mean() / X.std() * np.sqrt(len(X))), 2) if len(X) > 2 else np.nan
        if (sel, pn) in CONFIGS:
            row["PASS"] = bool(part == "C" and cells_ok and row["t"] >= T_BAR)
        if (sel, pn, us[0]) in out and sel not in ("BLEND",):
            row["rand%"] = round(100 * random_pct(P[pn], us[0], R, pd.Series(
                [R[(s, us[0])]["ret"].loc[a] for a, s in out[(sel, pn, us[0])]["choice"].items()])), 0)
        rows.append(row)
    T = pd.DataFrame(rows).set_index("config")
    pd.set_option("display.width", 280)
    pd.set_option("display.max_columns", 60)
    _p("   margins over the best of EW / ERC / HRP, %/yr (F· discovery cells are in-sample); rand% = Nifty pick vs chance")
    _p(T.to_string())
    for sel, pn in CONFIGS[:2] + [("W3", "POOL4"), ("F3", "POOL4")]:
        for u in V.STOCKS:
            ch = out[(sel, pn, u)]["choice"]
            _p(f"   {sel}·{pn} {u}: held {ch.value_counts(normalize=True).round(2).to_dict()}")
    pickle.dump(T, open(os.path.join(HERE, f"regime_report_{part}.pkl"), "wb"))


def sip() -> None:
    D = pickle.load(open(P_FULL, "rb"))
    out, R = D["out"], D["R"]
    Bp = S.bench_prices()
    rows = []
    for u in UNIVERSES:
        d = load(u)
        nxt = dict(zip(d["months"][:-1], d["months"][1:]))
        idx = R[("EW", u)].index
        ends = pd.Series([nxt[a] for a in idx], index=idx)
        bp = Bp[S.BENCH[u]].dropna()
        px = lambda t: float(bp.loc[:t].iloc[-1]) if len(bp.loc[:t]) else np.nan      # noqa: E731
        br = pd.Series([px(e) / px(a) - 1.0 for a, e in zip(idx, ends)], index=idx)
        ok = br.notna()
        en = ends[ok]
        base = {s: R[(s, u)]["ret"].reindex(idx)[ok] for s in POOL3}
        bx = {s: S.sip(v, en.iloc[-1]) for s, v in base.items()}
        best = max(bx, key=bx.get)
        roll = {}
        for L in S.HORIZONS:
            nn = len(en) - L + 1
            if nn > 0:
                roll[L] = np.array([S.sip(base[best].iloc[s:s + L], en.iloc[s + L - 1]) for s in range(nn)])
        for sel, pn in CONFIGS + [("MOM12", "POOL4"), ("BLEND", "POOL4"), ("ORACLE", "POOL4")]:
            v = out[(sel, pn, u)]["run"]["ret"].reindex(idx)[ok]
            row = dict(universe=u, config=f"{sel}·{pn}", XIRR=round(100 * S.sip(v, en.iloc[-1]), 2),
                       best3=f"{best} {100 * bx[best]:.2f}", bench=round(100 * S.sip(br[ok], en.iloc[-1]), 2))
            for L, xb in roll.items():
                xs = np.array([S.sip(v.iloc[s:s + L], en.iloc[s + L - 1]) for s in range(len(xb))])
                row[f"{L // 12}y_win_vs_best3"] = f"{np.mean(xs > xb):.0%}"
            rows.append(row)
    T = pd.DataFrame(rows).set_index(["config", "universe"])["XIRR"].unstack()
    _p("══ SIP XIRR %/yr by configuration (columns: universes)")
    _p(T.round(2).to_string())
    Q = pd.DataFrame(rows).set_index(["config", "universe"])
    _p(Q.drop(columns=["XIRR"]).unstack().to_string())
    pickle.dump(pd.DataFrame(rows), open(os.path.join(HERE, "regime_sip.pkl"), "wb"))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "partA"
    {"ind": ind, "regimes": regimes, "poolx": poolx, "partA": partA, "partB": partB, "partC": partC,
     "reportB": lambda: report("B"), "reportC": lambda: report("C"), "sip": sip}[cmd]()

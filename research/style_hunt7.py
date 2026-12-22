"""
research/style_hunt7.py — style hunt, round seven: the combination forecast — every signal at once, signs from theory.

THE QUESTION (owner, 2026-12-22): "go back to ssrn again"

THE IDEA (Rapach, Strauss & Zhou 2010, Review of Financial Studies, "Out-of-sample equity premium prediction:
combination forecasts and links to the real economy"). Welch & Goyal (2008) found that predictors which work in
sample fail one by one out of sample. RSZ showed that the equal-weight COMBINATION of those same individually failing
predictors beats the benchmark out of sample: averaging cancels the parameter instability that sinks each one, at a
far lower forecast volatility. Round five screened twelve published cross-sectional signals ONE AT A TIME and none
passed; their combination was never tested. With signs fixed by each paper (not by the data) and equal weights,
the combination has nothing fitted, so it is judged on the whole span with round three's bar.

PRE-REGISTRATION (written and committed before the real run; the run happens once)
═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
1 · THE SIGNALS. Round five's twelve (style_hunt5.signals), each signed as its paper says (higher = better):
    MOM12_1, MOM12_7, MOM1, TSMOM, HIGH52, FIP, RESMOM, LOWBETA, LOWVOL, LOWMAX, SEAS, LAGMKT — all +1. Each a
    cross-sectional z-score clipped at ±2. Cash for TSMOM: the repo-based rate on every book (constant across funds,
    so it barely moves the ranking).

2 · TWO COMBINATIONS (RSZ's mean and trimmed mean):
        COMBO    z = mean of the twelve z-scores (a missing signal is skipped).
        COMBO-T  z = per fund, the mean after dropping its highest and lowest z-score.
    Book ∝ ERC's capped book × exp(0.5·z), water-filled under the 10% cap to 100%.

3 · THE BAR — round three's (style_hunt3.py §3-4) verbatim, Bonferroni over 2: T1 ETF 2012-26 strict on CAGR,
    XIRR, Sharpe, max drawdown and Sharpe ahead in ≥ 2 eras; T2 ETF point in time held 12 months and to the end,
    ahead of the best of EW / ERC / HRP from ≥ half the starts and positive mean margin; T3 LIVE 28 starts, the same;
    T4 FRESH Sharpe and CAGR above the best. WINNER = T1-T4 and p ≤ 0.025; ETF-BOOK WINNER = T1-T3.

PRE-STATED EXPECTATION. Round five's post-hoc table showed the signals flipping TOGETHER between 2012-18 and
2020-25 (ten of twelve negative after 2020), so averaging may cancel less than it did for RSZ's equity-premium
predictors: likely ahead in 2012-19, behind after.

RESULT (run 2026-12-22, once; recorded after it)
═══════════════════════════════════════════════════
NO WINNER. The combination is the most CONSISTENT improvement found in seven rounds on the monthly-rebalanced book,
and it fails the owner's point-in-time test.

T1 · ETF book, monthly rebalanced (CAGR · XIRR · Sharpe · MaxDD):
        2012-15  COMBO 14.91 · 10.81 · 0.65 · −10.4   best baseline HRP 14.43 · 10.44 · 0.62 · −10.3
        2016-19  COMBO 10.96 ·  9.32 · 0.55 · −11.2   best baseline ERC 10.90 ·  9.21 · 0.52 · −11.0
        2020-26  COMBO 18.26 · 17.60 · 0.94 · −30.2   best baseline ERC 18.10 · 17.43 · 0.92 · −30.7
        2012-26  COMBO 15.28 · 15.30 · 0.77 · −30.2   ERC 14.91 · 15.11 · 0.73 · −30.7; HRP −30.0
    Ahead of all three on CAGR, XIRR and Sharpe in every era and over the span; T1 fails only on max drawdown
    (−30.2 against HRP's −30.0). Sharpe against ERC: p 0.09 (bar 0.025). COMBO-T the same within 0.05.
T2 · point in time, ETF: held 12 months ahead of the best from 27% of starts (margin −1.61); to the end 32%
    (−2.98). COMBO-T 28% / 34%.
T3 · LIVE: ahead of the best from 18% of the 28 starts (−0.89); COMBO-T 25% (−0.83).
T4 · FRESH 2008-26: Sharpe 0.63 against HRP's 0.59, CAGR 7.21 against EW's 7.72: fails on CAGR.

WHY IT HELPS THE REBALANCED BOOK AND NOT THE HELD ONE (post hoc). Combined, the twelve signals tilt ERC a little
toward what is about to do well over the NEXT MONTH — refreshed every month, those small edges compound (+0.37%/yr
over ERC, every era). Bought once and held for a year, the tilt goes stale after the first month while the book's
fate is set by its large positions; from a single start it is ahead of the best of the three about a third of the
time. RSZ's combination works here in the sense it was built for — a steadier, slightly better forecast — but the
edge is a monthly-rebalancing edge, too small to beat the best of three on a buy-and-hold test.

VERDICT: nothing ships under the bar fixed before the run. COMBO is recorded as the strongest monthly-rebalanced
result of the series (ahead of all three baselines on CAGR, XIRR and Sharpe in every era, p 0.09).

POST HOC, after round seven (2026-12-22, decides nothing): the combined signal's rank IC by horizon, ETF book —
                   2012-19          2020-26          2012-26
        1 month    0.072 (t 1.60)   0.043 (t 1.15)   0.059 (t 1.96)
        3 months   0.109 (t 1.85)  −0.002 (t −0.04)  0.058 (t 1.44)
        6 months   0.136 (t 1.77)  −0.051 (t −0.70)  0.052 (t 0.92)
       12 months   0.170 (t 1.77)  −0.145 (t −1.64)  0.035 (t 0.44)
    Only the one-month forecast keeps its sign after 2020; from three months on it reverses. A book bought and held
    for months, the owner's test, has no price-based forecast behind it on this book.

Run:   python research/style_hunt7.py synthetic | run | report
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import style_hunt as H1                            # noqa: E402
import style_hunt2 as H2                           # noqa: E402
import style_hunt3 as H3                           # noqa: E402
import style_hunt5 as H5                           # noqa: E402

CANDS = ("COMBO", "COMBO-T")
KAPPA = 0.5


def _z(P, R) -> pd.DataFrame:
    cash_g = (1 + H1.cash_returns(P.index, H1.SPREAD)).cumprod()
    S = H5.signals(P, R, cash_g)
    return pd.DataFrame({s: H5.zscore(S[s]) for s in H5.SIGNALS})


def _book(P, R, B, z):
    base = B["ERC"].reindex(R.columns).fillna(0.0)
    return H2.capfill(base * np.exp(KAPPA * z.reindex(R.columns).fillna(0.0)), 1.0).reindex(P.columns).fillna(0.0)


def combo(P, R, B):
    return _book(P, R, B, _z(P, R).mean(axis=1))


def combo_t(P, R, B):
    Z = _z(P, R)

    def trim(row):
        v = np.sort(row.dropna().to_numpy())
        return v[1:-1].mean() if len(v) > 2 else (v.mean() if len(v) else 0.0)
    return _book(P, R, B, Z.apply(trim, axis=1))


H3.CANDS = CANDS
H3.ALL = H3.BASES + CANDS
H3.FN = {"COMBO": combo, "COMBO-T": combo_t}
H3.RUN = os.path.join(HERE, "style_hunt7_run{}.pkl")

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    {"synthetic": lambda: H3.run(True), "run": lambda: H3.run(False),
     "report": lambda: H3.report(H3.RUN.format(""))}[cmd]()

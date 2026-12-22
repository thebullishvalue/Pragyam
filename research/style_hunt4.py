"""
research/style_hunt4.py — style hunt, round four: five more literature styles, on round three's tests unchanged.

THE QUESTION (owner, 2026-12-22, after round three found no winner)
    "go back to SSRN again, exhaustive absorption and research finding"

PRE-REGISTRATION (written and committed before the real run; the run happens once)
═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════

1 · WHAT IS NEW. Rounds one to three, the v14 / v15 searches and the earlier studies (style_hunt3's list) covered
    risk-based weighting, clustering, trend filters, cross-sectional momentum, the 52-week high and rule averaging.
    Four families of the literature remain untested here: calendar seasonality, residual momentum, low beta, and
    mean-variance with estimated means. Plus one 2026 hybrid of risk budgeting and mean-variance.

2 · FIVE CANDIDATES — each builds its book from prices alone; monthly; 10% cap per name; any shortfall in cash.
        SEAS    Same-calendar-month seasonality (Heston & Sadka 2008 JFE; 2010 JFQA, international; industry
                seasonality in Keloharju, Linnainmaa & Nyberg 2016 JF). Score = a name's average return in the
                coming calendar month over every past year it has (at least 3 years, else not held). The 10
                highest-scored names at 10% each.
        RMOM    Residual momentum (Blitz, Huij & Martens 2011 JEF). Each name's daily returns over months 12 to 1
                before the rebalance regressed on the book's equal-weight return; score = mean residual / residual
                s.d. The 10 highest at 10% each.
        BAB     Betting against beta across industries, long only (Frazzini & Pedersen 2014 JFE; Asness, Frazzini
                & Pedersen 2014 FAJ). β of each name on the equal-weight book over 252 sessions; weights ∝
                1 / max(β, 0.1), water-filled under the cap to 100%.
        ZMV     Long-only maximum Sharpe from sample means (Zakamulin 2025, "Mean-Variance Strikes Back", SSRN
                5527080): mean daily return over up to 756 sessions (at least 252), Ledoit-Wolf covariance, weights
                in [0, 10%] summing to 1, SLSQP.
        RBMV    Risk-budgeted mean-variance, in the sense of risk budgets set by expected return (after
                "Risk-Budgeted Mean-Variance Portfolios", arXiv 2612.29469): risk budgets bᵢ ∝ 1 + max(zᵢ, 0),
                z the cross-sectional z-score of 12-1-month momentum / 252-session volatility; solved on the
                Ledoit-Wolf covariance by nco.erc_weights' coordinate descent with budgets; capped.

3 · THE TESTS AND THE VERDICT are round three's, verbatim (style_hunt3.py §3-4), Bonferroni over these 5:
        T1 long run, ETF book 2012-26 (strict on CAGR, XIRR, Sharpe, max drawdown; Sharpe ahead in ≥ 2 of 3 eras)
        T2 point in time, ETF book: from every start, held 12 months and held to the end — ahead of the best of
           EW / ERC / HRP in ≥ half the starts AND a positive mean margin, both
        T3 point in time, LIVE 30 funds, 28 starts since 2024-09 held to 2026-12-22 — the same
        T4 FRESH 19-fund global book 2008-26: Sharpe and CAGR above the best baseline
        WINNER = T1-T4 and p ≤ 0.05 / 5 · ETF-BOOK WINNER = T1-T3 · otherwise —.
    SEAS needs 3 past years of a calendar month; the live prices start 2023-01, so on LIVE it holds cash until the
    2026 starts (the synthetic run showed it holding from there). It is still judged on T3 as declared.

PRE-STATED EXPECTATION. Round three: nothing beats the best of the three from most starts. Seasonality and residual
momentum are the families with the strongest published out-of-sample record in equities; on 21 sleeves their
signal is thin. BAB and ZMV lean to gold and other low-correlation sleeves; RBMV sits near ERC.

RESULT (run 2026-12-22, once; recorded after it)
═══════════════════════════════════════════════════
NO WINNER AND NO ETF-BOOK WINNER. The nearest of all four rounds is BAB, which fails T3 outright.

T1 · ETF book 2012-26 (CAGR · XIRR · Sharpe · MaxDD): ERC 14.91 · 15.11 · 0.73 · −30.7 (best baseline);
    BAB 15.55 · 15.72 · 0.81 · −29.2 — strict on all four over the full span and Sharpe ahead in all three eras
    (D1 0.63 / HRP 0.62, D2 0.65 / ERC 0.52, H 0.99 / ERC 0.92): PASS. Bootstrap p against ERC 0.0103, just
    outside 0.05 / 5 = 0.010. RBMV 15.09 · 0.74, ZMV 14.65 · 0.73, RMOM 13.92 · 0.61, SEAS 13.06 · 0.52.
T2 · point in time, ETF book (ahead of the best of EW/ERC/HRP · mean margin):
        held 12 months (168)   ZMV 49% −1.76 · BAB 48% −1.30 · RMOM 45% −1.21 · SEAS 33% · RBMV 23%
        held to the end (180)  BAB 68% +2.26 (PASS) · RMOM 42% −0.73 · SEAS 39% · ZMV 38% · RBMV 28%
T3 · LIVE, 28 starts held to 2026-12-22: RMOM 46% −1.10 · RBMV 43% · ZMV 36% · SEAS 18% · BAB 0% −0.92. BAB
    beat ERC and EW from 57% of the live starts but HRP from none (margin to the best: median −0.71, worst −4.51).
T4 · FRESH 2008-26: RMOM 9.26%/yr Sharpe 0.67 and ZMV 8.33 / 0.73 beat every baseline (EW 7.72 / HRP 0.59);
    BAB's Sharpe 0.63 is above but its CAGR 6.89 is not.

WHAT BAB HOLDS (post hoc). Weights ∝ 1 / β to the book's equal-weight return lean to the sleeves the Indian block
moves least with: average weight GOLD 9.7%, SPX 9.0%, NDX 8.5%, SILVER 7.7% against ERC's 9.7 / 7.3 / 6.3 / 5.3 —
the same direction as HERC and round one's group parity, less concentrated. Its long-run lead is that lean paying
2012-26; on the live funds, where HRP was the best of the three from 79% of the starts, it never beat HRP.

VERDICT: nothing ships. BAB is the best-supported idea of the four rounds on the ETF book's own history (passes
T1 and T2-to-the-end, p 0.0103) and is recorded as the candidate to re-test on fresh data as it accrues — not now:
it fails the owner's live test against HRP from every start.

Run:   python research/style_hunt4.py synthetic | run | report
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import style_hunt2 as H2                           # noqa: E402
import style_hunt3 as H3                           # noqa: E402
import nco                                         # noqa: E402

CANDS = ("SEAS", "RMOM", "BAB", "ZMV", "RBMV")
CAP = H3.CAP


def _top10(score: pd.Series, cols) -> pd.Series:
    top = score.dropna().sort_values(ascending=False, kind="stable").head(10).index
    return H2.capfill(pd.Series(1.0, index=top), 1.0).reindex(cols).fillna(0.0)


def seas(P, R, B):
    t = P.index[-1]
    nxt = t.month                                            # the month the book is about to be held through
    m = P.resample("ME").last()
    m = m[m.index < t.replace(day=1)]                        # completed months only
    r = m.pct_change()
    same = r[r.index.month == nxt]
    score = same.mean().where(same.notna().sum() >= 3)
    score = score.reindex(R.columns)
    return _top10(score, P.columns)


def rmom(P, R, B):
    r = P[R.columns].pct_change().iloc[-252:-21]
    r = r.loc[:, r.notna().all()]
    mkt = r.mean(axis=1)
    x = mkt - mkt.mean()
    beta = (r.sub(r.mean())).mul(x, axis=0).sum() / (x * x).sum()
    res = r - np.outer(mkt, beta)
    return _top10(res.mean() / res.std(), P.columns)


def bab(P, R, B):
    mkt = R.mean(axis=1)
    beta = R.apply(lambda c: np.cov(c, mkt)[0, 1]) / mkt.var()
    return H2.capfill(1.0 / beta.clip(lower=0.1), 1.0).reindex(P.columns).fillna(0.0)


def zmv(P, R, B):
    from scipy.optimize import minimize
    r = P[R.columns].pct_change().iloc[-756:]
    mu = r.mean().to_numpy()
    S = nco.ledoit_wolf(R.to_numpy())
    n = len(mu)
    cap = max(CAP, 1.0 / n)

    def neg_sr(w):
        return -(w @ mu) / np.sqrt(max(w @ S @ w, 1e-18))
    res = minimize(neg_sr, np.full(n, 1.0 / n), method="SLSQP", bounds=[(0, cap)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}], options={"maxiter": 500})
    w = pd.Series(np.clip(res.x, 0, None), index=R.columns)
    return H2.capfill(w, 1.0).reindex(P.columns).fillna(0.0)


def budget_weights(S: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Risk budgeting by cyclical coordinate descent (Spinu 2013), as nco.erc_weights with budgets b (Σb = 1)."""
    x = 1.0 / np.sqrt(np.clip(np.diag(S), 1e-20, None))
    for _ in range(1000):
        x0 = x.copy()
        for i in range(len(b)):
            a = S[i, i]
            c = S[i] @ x - x[i] * a
            x[i] = (-c + np.sqrt(c * c + 4.0 * a * b[i])) / (2.0 * a)
        if np.abs(x - x0).max() <= 1e-12 * max(1.0, np.abs(x).max()):
            break
    return x / x.sum()


def rbmv(P, R, B):
    mom = H3._mom(P, R).reindex(R.columns)
    s = (mom / (R.std() * np.sqrt(252))).fillna(0.0)
    z = (s - s.mean()) / s.std() if s.std() > 0 else s * 0
    b = (1.0 + z.clip(lower=0)).to_numpy()
    w = budget_weights(nco.ledoit_wolf(R.to_numpy()), b / b.sum())
    return H3._capped(pd.Series(w, index=R.columns), P)


# Round three's harness reads its candidate list from module globals; round four points them at these five.
H3.CANDS = CANDS
H3.ALL = H3.BASES + CANDS
H3.FN = dict(SEAS=seas, RMOM=rmom, BAB=bab, ZMV=zmv, RBMV=rbmv)
H3.RUN = os.path.join(HERE, "style_hunt4_run{}.pkl")

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    {"synthetic": lambda: H3.run(True), "run": lambda: H3.run(False),
     "report": lambda: H3.report(H3.RUN.format(""))}[cmd]()

"""
research/regime_select2.py — the last test of a style picked from the regime: Trend Reversal in the pool, and the shape
of the composite score's history as the signal.

THE QUESTION (owner, 2026-12-26): "if we're to curate an auto selector of portfolio style using the composite score in
score history from regime page, what does the measured analysis say, is there better returns that way?" and "yes, run
the final test with Trend Reversal included". research/regime_select.py (2026-12-06) answered no for Equal Weight, ERC
and HRP, 20 selectors. It left two gaps, and this run closes them: Trend Reversal was not a style then, and only the
score at the rebalance close was read, not its history.

PRE-REGISTRATION (committed before any selector or signal is set against a return)
══════════════════════════════════════════════════════════════════════════════════

WHAT IS ALREADY KNOWN. The four styles' own returns on the ETF book (sip_four.py) and Trend Reversal's on the stock
archive's washout days (tape_atlas2.py) have been seen, and regime_select.py's Part A on 2007-19 Nifty and Dow (volatile
names led after weak readings on Nifty; no such pattern on the Dow). Rule C below leans on the last two. The composite
score's history has not been set against Trend Reversal on any universe.

1 · FOUR UNIVERSES, first session of each month:
        ETF    the ETF book through its 21 indices, 2010-08 → 2026-12 (books: sip_four.py), 10 bp
        NSE    the 200 most traded NSE stocks of each date, delisted names included, 30 held, 2017-07 → 2026-12, 10 bp
        NIFTY  Nifty 50, today's members, every name held, 2007 → 2026-10, 10 bp
        DOW    Dow 30, today's members, every name held, 2007 → 2026-10, 3 bp
    NIFTY and DOW hold today's winners: names that fell and stayed fallen are missing, which flatters a style that buys
    the fallen. ETF and NSE do not have that fault and are the two that count most.
2 · FOUR STYLES, by the app's own code: EW, ERC, HRP, REVERSAL.
3 · THE SCORE — regime.MarketRegimeDetector as the app's history chart runs it: every session, the ten sessions to it,
    the universe's own names at that date. The ETF indices and the stock archive have closes only (the archive has
    volume as well), so high = low = close there, and factors without data read as the detector reads them.
4 · FOUR SIGNALS from its history, known at the rebalance close:
        NOW the score · M21 its mean over 21 sessions · M63 over 63 · TURN = M21 − M63
    Each is graded LOW / MID / HIGH against the terciles of its own past month-start values (at least 24), so no future
    value and no fixed threshold is used.
5 · THREE WAYS TO CHOOSE, on each signal (12), and two that read all four signals (14 in all):
        C   the logic, fixed now: LOW → REVERSAL (buy the fallen when the market is weak) · MID → EW · HIGH → HRP
            (defensive when it has run)
        W   learned each month from the universe's own past: each style's mean return over the four's mean, by grade,
            shrunk to its overall mean (regime_select.eb); the highest is held; EW until 36 months are known
        F   learned once on 2007-19 (NIFTY, DOW and ETF pooled, months before 2020) and frozen
        WR, FR   the same two with a ridge regression on the four signals in place of grades
6 · TWO USES, 28 configurations:
        M   the whole portfolio follows the choice, rebalanced monthly; switching pays its turnover
        H   the month's money buys the chosen style's book and is held 12 months untouched, because Trend Reversal's
            edge came from holding. What is learned uses only purchases whose 12 months are over.
7 · THE BAR. Each universe is scored on the months from its 37th month on; F on months from 2020 only. Two hurdles:
        STRONG  above the best of the four fixed styles, known with hindsight, on all four universes, with a t of the
                universes' average monthly excess ≥ 2.91 (one-sided 5 %, Bonferroni over 28; Newey-West 11 lags for H)
        FAIR    above what a user could have done without the regime: hold the style that has been best so far
                (LEADER, no hindsight) — on all four universes, t ≥ 2.91. Passing FAIR alone means a selector has
                information but a fixed style is still as good
    AND THE TIMING TEST for anything that passes either: the same sequence of choices slid round the calendar to every
    other start; the selector must be above 95 % of them, or its return is its mix of styles and not the regime.
8 · CONTROLS: the four fixed styles, LEADER, BLEND (a quarter in each), PERFECT (next month's best).
9 · ORDER: inputs → a synthetic check (noise must not pass; a planted link must be found) → commit → run once → record.

EXPECTATION, stated now: no pass. A ten-day score that keeps its grade for a month little more often than chance has
little to say about a style whose edge takes years; M63 is the likeliest to show something, and NIFTY the likeliest
place, for the wrong reason (section 1).

SYNTHETIC CHECK (2026-12-26, before the run; invented returns on the real scores, 8 worlds each). Noise: no STRONG
pass, one FAIR pass (F·TURN, use H). A planted 1 % a month to the style rule C names by M63's grade: C·M63, W·M63 and
F·M63 pass STRONG in 8, 7 and 8 worlds of 8 for use M. Use H is weaker sighted: the planted month is a twelfth of its
holding time, so it passed FAIR in at most 4 of 8 and STRONG in none, and a "no" from H says less than a "no" from M.
The engine returns sip_four.py's published monthly series for all four styles exactly.

RESULT (run once 2026-12-26) — NO SELECTOR PASSES: 0 of 28 STRONG, 0 of 28 FAIR (bar t 2.91)
    Best t against the best fixed style 0.58 (C·M63·M); against the leader so far 2.61 (C·M63·M, above it on all four
    universes and still under the bar). The likeliest winner by the pre-stated logic, C·M63·M, %/yr over the best fixed
    style: ETF +0.59 · NSE −2.89 · NIFTY +2.70 · DOW −0.94.
    USE M, from month 37, CAGR   EW     ERC    HRP    REVERSAL  LEADER  C·M63  (PERFECT)
        ETF                    14.89  15.19  14.51   15.10     14.55   15.78   27.42
        NSE                    15.22   8.99  12.55   20.56     12.53   17.67   47.17
        NIFTY                  18.82  18.48  18.23   18.88     15.72   21.58   37.34
        DOW                    17.89  16.70  15.52   17.54     16.92   16.95   31.80
    FR·ALL·H is above the best fixed style on NSE, NIFTY and DOW by 0.10-0.79 and below it on ETF by 0.12, t 0.51.
    The grade a month later is the same as now: NOW 35-43 % (chance 33-34), M21 46-55, M63 71-81, TURN 32-34. So
    smoothing does fix the persistence regime_select.py found missing. It does not make the choice pay enough.

AFTER THE RUN (description, not tested in advance; it cannot pass anything)
    · One pattern has the same sign on all four universes: Trend Reversal does better over the 12 months after a LOW
      score. Its return over the mean of the other three, 12 months after M63 LOW against after the rest: ETF +2.75 / −2.39
      (t 1.98), NSE +4.42 / +2.22 (0.25), NIFTY +9.59 / −3.01 (1.75), DOW +7.67 / +0.45 (3.51). Those rest on 8, 6, 13
      and 11 separate weak spells, NIFTY and DOW hold today's winners, and the four share the same crises. It is what
      the washout studies found by another road, not a new edge.
    · C·M63·M against the fixed styles on ETF: SIP XIRR 15.82 (ERC 15.59), Sharpe 1.05 (ERC 1.17), drawdown −28.2
      (ERC −23.5): more return than ERC by taking more risk. It changes style 2-4 times a year.
    · A timing share of 0.00 is a tie, not a failure: F·M21·M and F·TURN·M froze to Trend Reversal in every grade.

READING. The composite score's history says a little about when Trend Reversal is worth holding and not enough to run
the choice of style. The closest rule leaned the right way against following the past leader (t 2.61) but its real
timing beat shifted calendars by 87, 91, 100 and 49 %, short of 95 % on three of four. Do not build the selector.

Run:   python research/regime_select2.py inputs ETF|NSE|NIFTY|DOW · synthetic · run
"""
from __future__ import annotations

import os
import pickle
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import norm

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

UNIVERSES = {"ETF": 10.0, "NSE": 10.0, "NIFTY": 10.0, "DOW": 3.0}
STYLES = ("EW", "ERC", "HRP", "REVERSAL")
METHOD = {"EW": "EQUAL", "ERC": "ERC", "HRP": "HRP", "REVERSAL": "REVERSAL"}
SIGNALS = ("NOW", "M21", "M63", "TURN")
GRADES = ("LOW", "MID", "HIGH")
LOGIC = {"LOW": "REVERSAL", "MID": "EW", "HIGH": "HRP"}
CONFIGS = [(k, s) for k in "CWF" for s in SIGNALS] + [("WR", "ALL"), ("FR", "ALL")]
USES = ("M", "H")
K = len(CONFIGS) * len(USES)
T_BAR = float(norm.ppf(1 - 0.05 / K))
MIN_GRADE, MIN_LEARN, HOLD, SPLIT = 24, 36, 12, pd.Timestamp("2020-01-01")
NEED = ("rsi latest", "osc latest", "ma200 latest", "ma90 latest", "zscore latest", "dev20 latest", "ma20 latest",
        "vap latest")
INPUT = os.path.join(HERE, "regime_select2_{}.pkl")
RUN = os.path.join(HERE, "regime_select2_run.pkl")


# ══ INPUTS: books at each month start, prices, the daily score ══════════════════════════════════════════════════════
def _indicators(args):
    import backdata as bd
    name, close, volume = args
    c = close.dropna()
    if len(c) < 30:
        return name, None
    bar = pd.DataFrame({k: c for k in ("open", "high", "low", "close")})
    bar["volume"] = volume.reindex(c.index).fillna(0.0) if volume is not None else 0.0
    x = bd.calculate_all_indicators(bar, bd.LiquidityOscillator())
    return name, None if x is None else x[[k for k in NEED if k in x.columns]].astype(float)


def _score_job(args):
    from regime import MarketRegimeDetector
    hist, t = args
    try:
        s = float(MarketRegimeDetector().detect(hist, analysis_date=t).to_dict()["composite_score"])
    except Exception:  # noqa: BLE001 — counted as missing
        s = np.nan
    return t, s


def daily_score(snaps: list, pool) -> pd.Series:
    """The composite for every session, from the ten sessions to it: the app's score history."""
    jobs = ((snaps[i - 9: i + 1], snaps[i][0]) for i in range(9, len(snaps)))
    return pd.Series(dict(pool.imap(_score_job, jobs, chunksize=40))).sort_index()


def _raw_job(args):
    import style_blends as sb
    a, hist = args
    return a, {k: sb.cut(sb.raw(hist, m), None) for k, m in METHOD.items()}


def _indicator_snaps(px: pd.DataFrame, vol, member, pool) -> list:
    cols = {}
    for name, x in pool.imap_unordered(_indicators, [(c, px[c], None if vol is None else vol[c]) for c in px.columns],
                                       chunksize=4):
        if x is not None:
            for k in x.columns:
                cols.setdefault(k, {})[name] = x[k]
    P = {k: pd.DataFrame(v).reindex(index=px.index, columns=px.columns) for k, v in cols.items()}
    out = []
    for t in px.index:
        ok = px.loc[t].notna()
        if member is not None:
            ok &= px.columns.isin(member(t))
        names = px.columns[ok.to_numpy()]
        out.append((t, pd.DataFrame({"symbol": names, "price": px.loc[t, names].to_numpy(dtype=float),
                                     **{k: (P[k].loc[t, names].to_numpy(dtype=float) if k in P
                                            else np.full(len(names), np.nan)) for k in NEED}})))
    return out


def _months(cal) -> list:
    return list(pd.Series(cal, index=cal).groupby([cal.year, cal.month]).first())


def _nse_job(args):
    import nco
    import style_blends as sb
    a, hist = args
    prices = {s: float(p) for s, p in zip(hist[-1][1]["symbol"], hist[-1][1]["price"]) if np.isfinite(p)}
    out = {}
    for k, m in METHOD.items():
        b = nco.compute_nco_portfolio(hist, prices, sb.CAPITAL, 30, method=m, max_pos_pct=sb.CAP)
        w = pd.Series(b["weightage_pct"].to_numpy() / 100.0, index=b["symbol"].astype(str))
        out[k] = w / w.sum()
    return a, out


def inputs(u: str) -> None:
    import style_blends as sb
    with Pool(4) as pool:
        if u == "ETF":
            import etf_breadth_deploy as ED
            px = pickle.load(open(ED.DATA, "rb"))["px"].loc[:ED.END]
            W = pickle.load(open(os.path.join(HERE, "sip_four.pkl"), "rb"))["W"]
            books = {a: {k: W[k][a] for k in STYLES} for a in W["EW"]}
            snaps = _indicator_snaps(px, None, None, pool)
        elif u == "NSE":
            import washout_hunt3_checks as C3
            M = C3.matrices_clean()
            cal = M["level"].index
            months = [a for a in _months(cal) if cal.get_loc(a) >= 251]
            uni = {}
            for a in months:
                i = cal.get_loc(a)
                win = slice(i - 251, i + 1)
                med = M["value"].iloc[win].median().where(M["level"].iloc[win].notna().mean() >= 0.95).dropna()
                uni[a] = list(med.sort_values(ascending=False, kind="stable").index[:200])
            ever = sorted(set().union(*uni.values()))
            level, px = M["level"][ever], M["carry"][ever]
            jobs = []
            for a in months:
                lv = px[uni[a]].iloc[max(0, cal.get_loc(a) - sb.PANEL + 1): cal.get_loc(a) + 1]
                jobs.append((a, [(t, pd.DataFrame({"symbol": uni[a], "price": r})) for t, r in
                                 zip(lv.index, lv.to_numpy())]))
            books = dict(pool.imap(_nse_job, jobs, chunksize=2))
            starts = pd.DatetimeIndex(months)

            def member(t):
                j = starts.searchsorted(t, side="right") - 1
                return uni[months[max(j, 0)]]
            snaps = _indicator_snaps(level, M["value"][ever] / level, member, pool)
        else:
            full = sb.snapshots({"NIFTY": "nifty_50", "DOW": "dow_30"}[u])
            snaps = [(pd.Timestamp(t), s[["symbol", "price"] + [c for c in NEED if c in s.columns]].copy())
                     for t, s in full]
            for _, s in snaps:
                s["price"] = pd.to_numeric(s["price"], errors="coerce")
            px = pd.DataFrame({t: s.drop_duplicates("symbol").set_index("symbol")["price"] for t, s in snaps}).T
            cal = px.index
            jobs = []
            for a in _months(cal):
                i = cal.get_loc(a)
                jobs.append((a, [(t, s[["symbol", "price"]]) for t, s in snaps[max(0, i - sb.PANEL + 1): i + 1]]))
            books = {a: w for a, w in pool.imap(_raw_job, jobs, chunksize=2)}
            first = next(a for a in books if min(len(v) for v in books[a].values()) >= 2
                         and len(books[a]["EW"]) >= sb.MIN_NAMES)
            books = {a: w for a, w in books.items() if a >= first}
            snaps = [(t, s[s["price"].notna()]) for t, s in snaps]
        score = daily_score(snaps, pool)
    out = dict(px=px.ffill(limit=5) if u != "NSE" else px, books=books, score=score)
    pickle.dump(out, open(INPUT.format(u), "wb"))
    print(f"{u}: {len(books)} books {min(books):%Y-%m} → {max(books):%Y-%m} · score on {score.notna().sum()} of "
          f"{len(score)} sessions, mean {score.mean():+.2f}, sd {score.std():.2f} · holdings median "
          + " ".join(f"{k} {int(np.median([len(b[k]) for b in books.values()]))}" for k in STYLES), flush=True)


# ══ SIGNALS ═════════════════════════════════════════════════════════════════════════════════════════════════════════
def signals(score: pd.Series, months: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The four signals at each month start, and each one's grade against its own past (its current value left out)."""
    s = score.dropna()
    m21, m63 = s.rolling(21, min_periods=15).mean(), s.rolling(63, min_periods=45).mean()
    D = pd.DataFrame({"NOW": s, "M21": m21, "M63": m63, "TURN": m21 - m63})
    X = D.reindex(D.index.union(months)).ffill(limit=5).reindex(months)
    every = D.loc[: months[0]].iloc[:-1]
    past = every.loc[_months(every.index)] if len(every) else D.iloc[:0]
    G = pd.DataFrame(index=months, columns=list(SIGNALS), dtype=object)
    for c in SIGNALS:
        seen = list(past[c].dropna())
        for a in months:
            v = X.at[a, c]
            if np.isfinite(v):
                if len(seen) >= MIN_GRADE:
                    lo, hi = np.quantile(seen, [1 / 3, 2 / 3])
                    G.at[a, c] = "LOW" if v <= lo else "HIGH" if v > hi else "MID"
                seen.append(v)
    return X, G


# ══ RETURNS ═════════════════════════════════════════════════════════════════════════════════════════════════════════
def month_returns(D: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Gross next-month return, and 12-month buy-and-hold return, of each style's fresh book at each month start."""
    P, B = D["px"], D["books"]
    ms = sorted(B)

    def gain(w, a, b):
        return float((w * (P.loc[b, w.index] / P.loc[a, w.index]).fillna(1.0)).sum()) - 1
    one = pd.DataFrame({k: {a: gain(B[a][k], a, b) for a, b in zip(ms[:-1], ms[1:])} for k in STYLES})
    yr = pd.DataFrame({k: {a: gain(B[a][k], a, b) for a, b in zip(ms[:-HOLD], ms[HOLD:])} for k in STYLES})
    return one, yr


def follow(D: dict, choice: pd.Series, cost: float) -> pd.Series:
    """Use M: the portfolio follows the choice month by month, net of turnover. 'BLEND' holds a quarter in each."""
    P, B = D["px"], D["books"]
    drift, out = pd.Series(dtype=float), {}
    ends = dict(zip(sorted(B)[:-1], sorted(B)[1:]))
    for a, k in choice.items():
        w = (pd.concat([B[a][s] for s in STYLES]).groupby(level=0).sum() / 4) if k == "BLEND" else B[a][k]
        r = (P.loc[ends[a], w.index] / P.loc[a, w.index] - 1).fillna(0.0)
        out[a] = float((w * r).sum()) - float(w.sub(drift, fill_value=0.0).abs().sum()) * cost / 1e4
        g = w * (1 + r)
        drift = g / g.sum()
    return pd.Series(out)


def hold(yr: pd.DataFrame, choice: pd.Series, cost: float) -> pd.Series:
    """Use H: each month's purchase held 12 months, net of buying and selling."""
    c = choice.reindex(yr.index).dropna()
    r = pd.Series({a: yr.loc[a].mean() if k == "BLEND" else yr.at[a, k] for a, k in c.items()})
    return (1 + r) * (1 - cost / 1e4) ** 2 - 1


# ══ CHOOSING ════════════════════════════════════════════════════════════════════════════════════════════════════════
def learn_grade(Y: pd.DataFrame, g: pd.Series) -> pd.DataFrame:
    """Each style's mean relative return by grade, shrunk toward its overall mean (regime_select.eb)."""
    ok = g.notna()
    Y, g = Y[ok], g[ok]
    out = pd.DataFrame({s: Y[s].mean() for s in STYLES}, index=list(GRADES))
    for s in STYLES:
        q = Y[s].groupby(g)
        m, n, v = q.mean(), q.count(), q.var(ddof=1)
        se2 = (v / n).where(n >= 3)
        dev = (m - Y[s].mean())[se2.notna()]
        tau2 = max(float((dev ** 2).mean() - se2.dropna().mean()), 0.0) if len(dev) >= 2 else 0.0
        out.loc[m.index, s] += (tau2 / (tau2 + se2)).fillna(0.0) * (m - Y[s].mean())
    return out


def learn_ridge(Y: pd.DataFrame, X: pd.DataFrame):
    ok = X.notna().all(axis=1)
    Y, X = Y[ok], X[ok]
    mu, sd = X.mean(), X.std(ddof=0).replace(0.0, 1.0)
    Q = ((X - mu) / sd).to_numpy()
    B = np.linalg.solve(Q.T @ Q + len(Q) * np.eye(Q.shape[1]), Q.T @ (Y - Y.mean()).to_numpy())
    return mu, sd, Y.mean(), B


def from_map(m, x, kind) -> str:
    if kind == "grade":
        return "EW" if not isinstance(x, str) else str(m.loc[x].idxmax())
    if x.isna().any():
        return "EW"
    mu, sd, y0, B = m
    return str((y0 + pd.Series(((x - mu) / sd).to_numpy() @ B, index=y0.index)).idxmax())


def choose(cfg, use: str, rel: dict, X: pd.DataFrame, G: pd.DataFrame, frozen: dict) -> pd.Series:
    kind, sig = cfg
    ms = X.index
    if kind == "C":
        return pd.Series([LOGIC.get(G.at[a, sig], "EW") for a in ms], index=ms)
    shape = "ridge" if sig == "ALL" else "grade"
    Z = X if shape == "ridge" else G[sig]
    fit = learn_ridge if shape == "ridge" else learn_grade
    if kind[0] == "F":
        return pd.Series([from_map(frozen[(kind, sig, use)], Z.loc[a], shape) for a in ms], index=ms)
    Y, lag = rel[use], 1 if use == "M" else HOLD
    out = []
    for i, a in enumerate(ms):
        known = Y.loc[Y.index.isin(ms[: max(i - lag + 1, 0)])]
        out.append("EW" if len(known) < MIN_LEARN else from_map(fit(known, Z.loc[known.index]), Z.loc[a], shape))
    return pd.Series(out, index=ms)


def leader(R: pd.DataFrame, ms, lag: int) -> pd.Series:
    out = []
    for i, _ in enumerate(ms):
        known = R.loc[R.index.isin(ms[: max(i - lag + 1, 0)])]
        out.append("EW" if len(known) < MIN_LEARN else str(np.log1p(known).mean().idxmax()))
    return pd.Series(out, index=ms)


# ══ THE RUN ═════════════════════════════════════════════════════════════════════════════════════════════════════════
def nw_t(x: pd.Series, lag: int) -> float:
    x = x.dropna().to_numpy()
    e = x - x.mean()
    v = e @ e / len(e)
    for j in range(1, lag + 1):
        v += 2 * (1 - j / (lag + 1)) * (e[j:] @ e[:-j]) / len(e)
    return float(x.mean() / np.sqrt(max(v, 1e-18) / len(e)))


def annual(r: pd.Series, use: str) -> float:
    """%/yr: compound growth for M; the average purchase's 12-month return for H."""
    return float(((1 + r).prod() ** (12 / len(r)) - 1) * 100) if use == "M" else float(r.mean() * 100)


def analyse(DATA: dict) -> dict:
    S, rel, frozen = {}, {}, {}
    for u, D in DATA.items():
        one, yr = D.get("returns") or month_returns(D)
        ms = pd.DatetimeIndex(one.index)
        X, G = signals(D["score"], ms)
        S[u] = dict(one=one, yr=yr, ms=ms, X=X, G=G)
        rel[u] = {"M": one.sub(one.mean(axis=1), axis=0), "H": yr.sub(yr.mean(axis=1), axis=0)}
    for use in USES:
        Y, Xs, Gs = [], [], []
        for u in ("NIFTY", "DOW", "ETF"):
            y = rel[u][use]
            # a 12-month outcome must itself be over before 2020
            y = y[y.index < (SPLIT if use == "M" else SPLIT - pd.DateOffset(months=HOLD))]
            Y.append(y)
            Xs.append(S[u]["X"].loc[y.index])
            Gs.append(S[u]["G"].loc[y.index])
        Y, Xs, Gs = (pd.concat(v, ignore_index=True) for v in (Y, Xs, Gs))
        for s in SIGNALS:
            frozen[("F", s, use)] = learn_grade(Y, Gs[s])
        frozen[("FR", "ALL", use)] = learn_ridge(Y, Xs)
    out = dict(S=S, frozen=frozen, cells={}, base={}, rows=[])
    for u, D in DATA.items():
        s, cost = S[u], UNIVERSES[u]

        def series(ch, use):
            return follow(D, ch, cost) if use == "M" else hold(s["yr"], ch, cost)
        for use in USES:
            for k in STYLES + ("BLEND",):
                out["base"][(u, use, k)] = series(pd.Series(k, index=s["ms"]), use)
            out["base"][(u, use, "LEADER")] = series(leader(s["one"] if use == "M" else s["yr"], s["ms"],
                                                            1 if use == "M" else HOLD), use)
            best = (s["one"] if use == "M" else s["yr"]).idxmax(axis=1).reindex(s["ms"]).fillna("EW")
            out["base"][(u, use, "PERFECT")] = series(best, use)
            for cfg in CONFIGS:
                ch = choose(cfg, use, rel[u], s["X"], s["G"], frozen)
                out["cells"][(cfg, use, u)] = dict(choice=ch, r=series(ch, use))
    for use in USES:
        for cfg in CONFIGS:
            row, ex = dict(cfg=cfg, use=use), {"STRONG": [], "FAIR": []}
            for u in DATA:
                r = window(out["cells"][(cfg, use, u)]["r"], S[u]["ms"], cfg)
                b = {k: out["base"][(u, use, k)].reindex(r.index) for k in STYLES + ("LEADER",)}
                best = max(STYLES, key=lambda k: annual(b[k], use))
                row[u] = annual(r, use) - annual(b[best], use)
                row[u + "~"] = annual(r, use) - annual(b["LEADER"], use)
                ex["STRONG"].append(r - b[best])
                ex["FAIR"].append(r - b["LEADER"])
            for h, sfx in (("STRONG", ""), ("FAIR", "~")):
                x = pd.concat([e.set_axis(e.index.to_period("M")) for e in ex[h]], axis=1).mean(axis=1)
                row["t" + sfx] = nw_t(x, 0 if use == "M" else HOLD - 1)
                row[h] = all(row[u + sfx] > 0 for u in DATA) and row["t" + sfx] >= T_BAR
            out["rows"].append(row)
    return out


def window(r: pd.Series, ms, cfg) -> pd.Series:
    start = ms[MIN_LEARN] if cfg[0][0] != "F" else max(ms[MIN_LEARN], SPLIT)
    return r[r.index >= start]


def timing(DATA: dict, out: dict, cfg, use: str) -> dict:
    """Per universe: the share of calendar shifts of the same choices that the real order beats."""
    res = {}
    for u, D in DATA.items():
        S = out["S"][u]
        ch = window(out["cells"][(cfg, use, u)]["choice"], S["ms"], cfg)
        # no switching costs on either side: gross returns by style
        R = (S["one"] if use == "M" else S["yr"]).reindex(ch.index).dropna()
        c = ch.loc[R.index].map({k: i for i, k in enumerate(STYLES)}).to_numpy()
        V = np.log1p(R[list(STYLES)].to_numpy())
        idx = np.arange(len(c))
        real = V[idx, c].mean()
        res[u] = float(np.mean([V[idx, np.roll(c, j)].mean() < real for j in range(1, len(c))]))
    return res


def show(out: dict, DATA: dict, times: bool = True) -> None:
    us = list(DATA)
    for use in USES:
        what = "whole portfolio, monthly" if use == "M" else "each month's purchase held 12 months"
        print(f"\n══ USE {use} · {what} · %/yr from month 37")
        T = {}
        for u in us:
            i = out["S"][u]["ms"]
            T[u] = {k: round(annual(window(out["base"][(u, use, k)], i, ("W", "")), use), 2)
                    for k in STYLES + ("BLEND", "LEADER", "PERFECT")}
        print(pd.DataFrame(T).T.to_string())
        rows = [r for r in out["rows"] if r["use"] == use]
        d = pd.DataFrame([{"config": "·".join(r["cfg"]), **{u: r[u] for u in us}, "t": r["t"],
                           **{u + "~": r[u + "~"] for u in us}, "t~": r["t~"],
                           "pass": "STRONG" if r["STRONG"] else "FAIR" if r["FAIR"] else "-"} for r in rows])
        print("\nover the best fixed style (hindsight), t; then ~ over the leader so far (no hindsight), t~")
        print(d.set_index("config").round(2).to_string())
        if times:
            print("\nshare of calendar shifts of the same choices that the real timing beats")
            print(pd.DataFrame({"·".join(r["cfg"]): timing(DATA, out, r["cfg"], use) for r in rows}).T.round(2)
                  .to_string())
    n = {h: sum(r[h] for r in out["rows"]) for h in ("STRONG", "FAIR")}
    print(f"\nPASS (t bar {T_BAR:.2f}, {K} configurations): STRONG {n['STRONG']} · FAIR {n['FAIR']}")


def describe(out: dict) -> None:
    """How long a grade lasts, and what each style did after each grade."""
    for u, s in out["S"].items():
        n = []
        for c in SIGNALS:
            g = s["G"][c].dropna()
            exp = float((g.value_counts(normalize=True) ** 2).sum())
            n.append(f"{c} {float((g == g.shift(-1)).iloc[:-1].mean()):.0%} (chance {exp:.0%})")
        print(f"\n{u}: grade unchanged a month later: " + " · ".join(n))
        for use, R in (("month", s["one"]), ("12 months", s["yr"])):
            Y = R.sub(R.mean(axis=1), axis=0) * 100
            t = {}
            for c in SIGNALS:
                for g in GRADES:
                    y = Y[s["G"][c].reindex(Y.index) == g]
                    t[f"{c} {g}"] = {**{k: round(y[k].mean(), 2) for k in STYLES}, "n": len(y)}
            print(f"  next {use}, % over the four's mean\n" + pd.DataFrame(t).T.to_string())
    for k, m in out["frozen"].items():
        if k[0] == "F":
            print("frozen", k[1], k[2], {g: str(m.loc[g].idxmax()) for g in GRADES})


# ══ SYNTHETIC CHECK ═════════════════════════════════════════════════════════════════════════════════════════════════
def fake(edge: float, seed: int, real: dict) -> dict:
    """Real scores and calendars; invented books and returns. ``edge``: a month's extra return, by M63's true grade, to
    the style LOGIC names. The styles are one asset each, so the whole path (books → returns → costs) is exercised."""
    rng = np.random.default_rng(seed)
    out = {}
    for u, D in real.items():
        ms = pd.DatetimeIndex(sorted(D["books"]))
        _, G = signals(D["score"], ms)
        r = pd.DataFrame(rng.normal(0.01, 0.045, (len(ms), 1)) + rng.normal(0, 0.012, (len(ms), 4)), index=ms,
                         columns=list(STYLES))
        for a in ms:
            if isinstance(G.at[a, "M63"], str):
                r.at[a, LOGIC[G.at[a, "M63"]]] += edge
        px = (1 + r).cumprod().shift(1).fillna(1.0)
        out[u] = dict(px=px, books={a: {k: pd.Series({k: 1.0}) for k in STYLES} for a in ms}, score=D["score"])
    return out


def load() -> dict:
    return {u: pickle.load(open(INPUT.format(u), "rb")) for u in UNIVERSES}


def _syn(args):
    edge, seed = args
    o = analyse(fake(edge, seed, load()))
    return edge, [("·".join(r["cfg"]) + "·" + r["use"], r["STRONG"], r["FAIR"]) for r in o["rows"]]


def synthetic() -> None:
    with Pool(4) as p:
        res = p.map(_syn, [(e, s) for e in (0.0, 0.01) for s in range(8)], chunksize=1)
    for e in (0.0, 0.01):
        rr = [r for ee, r in res if ee == e]
        hits = {}
        for r in rr:
            for name, st, fa in r:
                hits.setdefault(name, [0, 0])
                hits[name][0] += st
                hits[name][1] += fa
        print(f"edge {e:.1%} a month · {len(rr)} worlds · worlds with any STRONG pass "
              f"{sum(any(s for _, s, _ in r) for r in rr)}, any FAIR pass {sum(any(f for *_, f in r) for r in rr)}")
        print("   " + " · ".join(f"{k} {a}/{b}" for k, (a, b) in hits.items() if a or b))


def run() -> None:
    if os.path.exists(RUN):
        out = pickle.load(open(RUN, "rb"))
    else:
        out = analyse(load())
        pickle.dump(out, open(RUN, "wb"))
    show(out, load())
    describe(out)


if __name__ == "__main__":
    {"inputs": lambda: inputs(sys.argv[2]), "synthetic": synthetic, "run": run}[sys.argv[1]]()

"""
research/style_hunt5.py — style hunt, round five: screen the forecasting signals first, then build one style.

THE QUESTION (owner, 2026-12-22, after four rounds and ~120 configurations found no winner)
    "go more deep and logical, read 1000's of literature first and then absorb, and then start ideating style for us"

WHAT THE LITERATURE SAYS, AND THE LOGIC TAKEN FROM IT
═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
•   Published predictors decay ~30-50% after publication (McLean & Pontiff 2016, 97 predictors); roughly half to
    two-thirds replicate at all (Hou, Xue & Zhang 2020, 447 anomalies: 64% with microcaps handled; Jensen, Kelly &
    Pedersen 2023, 153 factors: ~57%). A backtest's best of many trials is inflated (Bailey & López de Prado,
    deflated Sharpe; PBO). So: few signals, fixed before testing, judged out of sample.
•   What survives most broadly, and applies to a cross-section of index funds rather than single stocks:
    time-series and cross-sectional momentum (Moskowitz, Ooi & Pedersen 2012; Hurst, Ooi & Pedersen 2017, a
    century), industry momentum, strongest at one month (Moskowitz & Grinblatt 1999; Grobys & Kolari 2019),
    intermediate 12-7-month momentum (Novy-Marx 2012; disputed by Goyal & Wahal), smooth-path momentum (Da, Gurun
    & Warachka 2014), residual momentum (Blitz, Huij & Martens 2011), nearness to the 52-week high (George & Hwang
    2004), low beta / low volatility across industries (Frazzini & Pedersen 2014; Asness, Frazzini & Pedersen
    2014), avoiding lottery-like names (Bali, Cakici & Whitelaw 2011), same-month seasonality (Heston & Sadka
    2008), and the slow reaction of sectors to the market (Hong, Torous & Valkanov 2007; for India, Narayan et al.
    2014, Pacific-Basin Finance Journal: the Nifty predicts sector returns with a delay; Sehgal & Jain 2011:
    sector momentum in India).
•   The arithmetic of the owner's test. Bought at one date and held, a style's margin over a baseline b is
    Σᵢ (wᵢ − bᵢ)·gᵢ, gᵢ each fund's growth. Rounds one to four changed the RISK formula and so the tilt (w − b)
    had no reason to line up with g; where it did (HERC, BAB: toward gold and the US) it was one bet that paid
    in 2012-26 and lost from September 2024. Beating the best of three from most starts needs a tilt that is a
    FORECAST of g across funds: a positive cross-sectional information coefficient (IC) at the holding horizon.
    With 21-30 funds the breadth is small, so a usable IC must come from several independent signals combined
    (Grinold's fundamental law: IR ≈ IC·√breadth).
•   Therefore: measure each signal's IC alone, on a discovery span only; keep the ones that clear a corrected bar;
    combine the survivors into one tilt on ERC; judge the tilt only on data the screen never saw.

PRE-REGISTRATION (written and committed before the real run; the run happens once)
═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
1 · TWELVE SIGNALS, each a score per fund at a rebalance session (higher = expected to do better):
        MOM12_1   return from 12 months to 1 month back                      (Jegadeesh-Titman; MOP 2012)
        MOM12_7   return from 12 to 7 months back                            (Novy-Marx 2012)
        MOM1      return over the last month                                 (Moskowitz & Grinblatt 1999)
        TSMOM     12-month return in excess of cash, ÷ 252-session volatility (MOP 2012, scaled)
        HIGH52    price ÷ 252-session high                                   (George & Hwang 2004)
        FIP       −information discreteness over months 12 to 1              (Da, Gurun & Warachka 2014)
        RESMOM    residual momentum on the book's equal-weight return         (Blitz, Huij & Martens 2011)
        LOWBETA   −β on the book's equal-weight return, 252 sessions          (Frazzini & Pedersen 2014)
        LOWVOL    −volatility, 252 sessions                                  (Blitz & van Vliet 2007)
        LOWMAX    −largest daily return of the last month                    (Bali, Cakici & Whitelaw 2011)
        SEAS      average return in the coming calendar month, ≥ 3 past years (Heston & Sadka 2008)
        LAGMKT    β of the fund's daily return on the book's return the session before, × the book's return over
                  the last month — the move a slow-reacting sector still owes (Hong, Torous & Valkanov 2007;
                  Narayan et al. 2014)
        REV1      −MOM1 is NOT a separate signal: the screen takes each signal's sign from discovery (below).

2 · THE SCREEN — ETF book (21 index sleeves), discovery span only: the first session of each month from 2012-01
    to 2018-12 (84 starts; forward windows end by 2019-12). At each start, Spearman rank correlation across the
    funds between the signal and the fund's return over the next 252 sessions (the owner's 12-month holding).
    The monthly IC series overlap, so the t-statistic is Newey-West with 12 lags. A signal SURVIVES if |t| ≥ 2.81
    (two-sided 5%, Bonferroni over the 12) — its sign is then the sign of its mean IC. The 1-month-forward IC is
    reported beside it and decides nothing.

3 · THE STYLE — TILT. At each rebalance: each surviving signal, sign-adjusted, as a cross-sectional z-score
    (clipped at ±2); z = their average (a fund missing a signal averages the rest). Weights ∝ ERC's capped book ×
    exp(κ·z), κ = 0.5, water-filled under the 10% cap to 100%. A second strength, κ = 1.0 (TILT·1), is reported
    beside it and is judged by the same bar (Bonferroni over 2). If NO signal survives, there is no style and the
    round ends there.

4 · THE BAR — only on what the screen did not see:
        H1  ETF book, 2020-01 → 2026-12, monthly, 10 bp: CAGR, SIP XIRR, Sharpe and max drawdown each better than
            EW, ERC and HRP.
        H2  ETF point in time, starts from 2020-01 on: held 12 months (starts to 2025-12) and held to the end —
            ahead of the best of EW / ERC / HRP from at least half the starts AND a positive mean margin, both.
        H3  LIVE 30 funds, 28 starts 2024-09 → 2026-12 held to 2026-12-22 (round three's T3): the same.
        H4  FRESH 19 global ETFs 2008-26: Sharpe and CAGR above the best baseline.
        WINNER = H1-H4, and the ETF 2020-26 Sharpe over the best baseline at bootstrap p ≤ 0.05 / 2.
        ETF-BOOK WINNER = H1-H3. Otherwise —.

PRE-STATED EXPECTATION. On 21 sleeves an IC must be large to clear |t| 2.81 on 84 overlapping months; one or two
signals may (12-1 momentum or low beta are the likeliest), possibly none. If one survives, the tilt's fate on the
holdout turns on whether its 2012-19 sign held in 2020-26.

RESULT (run 2026-12-22, once; recorded after it)
═══════════════════════════════════════════════════
NO SIGNAL SURVIVES THE SCREEN, so by the rule fixed above there is no style and the round ends.

SCREEN, discovery 2012-18 (84 starts; IC with the next 252 sessions, Newey-West t; bar |t| ≥ 2.81):
        MOM1 0.070 (t 2.54) · HIGH52 0.188 (2.19) · LOWVOL 0.180 (1.73) · RESMOM 0.153 (1.60) · LOWMAX 0.107 (1.48)
        · FIP 0.062 (1.41) · LOWBETA 0.148 (0.93) · TSMOM 0.076 (0.89) · SEAS 0.009 · MOM12_1 −0.008 · LAGMKT
        −0.023 · MOM12_7 −0.047. Nearest: one-month industry momentum at t 2.54.

POST HOC — did the leanings hold? (decides nothing; it says whether the screen was right to stop)
                  discovery 2012-18      holdout starts 2020-25        live 28 starts (to 2026-12-22)
        HIGH52        +0.188                 −0.085                          +0.103
        LOWVOL        +0.180                 −0.140 (t −2.22)                −0.120
        RESMOM        +0.153                 −0.136                          +0.016
        LOWBETA       +0.148                 −0.107                          +0.033
        LOWMAX        +0.107                 −0.060                          +0.001
        TSMOM         +0.076                 −0.110                          +0.009
        MOM1          +0.070                 +0.003                          +0.022
        FIP           +0.062                 −0.066                          −0.045
        MOM12_1       −0.008                 −0.119                          +0.002
        MOM12_7       −0.047                 −0.166 (t −2.70)                −0.063
        SEAS          +0.009                 −0.061                          −0.247
        LAGMKT        −0.023                 +0.094 (t +2.13)                +0.031
    Every signal that leaned positive in 2012-18 turned negative in 2020-25; the two that were negative turned
    the other way or deepened. On this book the cross-section of 12-month returns has had no stable ordering by
    any of the twelve: a 2012-18 low-risk / near-high tilt would have lost in 2020-26 — which is what HERC and BAB
    (both leaning to the low-beta sleeves) did on the live funds. The screen was right to stop.

VERDICT: no style ships. The evidence now runs past weighting formulas to the signals themselves: across 21 index
sleeves no published cross-sectional predictor kept its sign from 2012-18 to 2020-26, so no tilt built on one can
be expected to beat the best of Equal Weight, ERC and HRP from most starts.

Run:   python research/style_hunt5.py synthetic | run | report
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
import etf_breadth_deploy as E                     # noqa: E402
import style_hunt as H1                            # noqa: E402
import style_hunt2 as H2                           # noqa: E402
import style_hunt3 as H3                           # noqa: E402

RUN = os.path.join(HERE, "style_hunt5_run{}.pkl")
SIGNALS = ("MOM12_1", "MOM12_7", "MOM1", "TSMOM", "HIGH52", "FIP", "RESMOM", "LOWBETA", "LOWVOL", "LOWMAX", "SEAS",
           "LAGMKT")
T_BAR = 2.81
DISC = ("2012-01-01", "2019-01-01")
HOLD = "2020-01-01"
KAPPA = {"TILT": 0.5, "TILT·1": 1.0}
CANDS = tuple(KAPPA)
BASES = H3.BASES
SEED = 20261225


# ══ SIGNALS: P = prices to the rebalance session inclusive, R = 252-session returns of the eligible names,
#    cash_g = growth of cash. Each returns a Series over R.columns (NaN = no reading). ═════════════════════════════
def signals(P: pd.DataFrame, R: pd.DataFrame, cash_g: pd.Series) -> pd.DataFrame:
    c = list(R.columns)
    p = P[c]
    out = {}
    if len(p) < 253:
        return pd.DataFrame(index=c, columns=SIGNALS, dtype=float)
    out["MOM12_1"] = p.iloc[-22] / p.iloc[-253] - 1
    out["MOM12_7"] = p.iloc[-148] / p.iloc[-253] - 1
    out["MOM1"] = p.iloc[-1] / p.iloc[-22] - 1
    cg = cash_g.reindex(p.index).ffill()
    out["TSMOM"] = ((p.iloc[-1] / p.iloc[-253] - 1) - (cg.iloc[-1] / cg.iloc[-253] - 1)) / (R.std() * np.sqrt(252))
    out["HIGH52"] = p.iloc[-1] / p.iloc[-252:].max()
    r = p.pct_change().iloc[-252:-21]
    m121 = out["MOM12_1"]
    out["FIP"] = -(np.sign(m121) * ((r < 0).mean() - (r > 0).mean()))
    mkt = r.mean(axis=1)
    x = mkt - mkt.mean()
    beta = r.sub(r.mean()).mul(x, axis=0).sum() / (x * x).sum()
    res = r - np.outer(mkt, beta)
    out["RESMOM"] = res.mean() / res.std()
    m = R.mean(axis=1)
    out["LOWBETA"] = -(R.apply(lambda s: np.cov(s, m)[0, 1]) / m.var())
    out["LOWVOL"] = -R.std()
    out["LOWMAX"] = -R.iloc[-21:].max()
    t = P.index[-1]
    mo = p.resample("ME").last()
    mo = mo[mo.index < t.replace(day=1)].pct_change()
    same = mo[mo.index.month == t.month]
    out["SEAS"] = same.mean().where(same.notna().sum() >= 3)
    lag = m.shift(1)
    ok = lag.notna()
    lx = lag[ok] - lag[ok].mean()
    lb = R[ok].sub(R[ok].mean()).mul(lx, axis=0).sum() / (lx * lx).sum()
    out["LAGMKT"] = lb * (m.iloc[-21:].add(1).prod() - 1)
    return pd.DataFrame(out)[list(SIGNALS)]


def zscore(s: pd.Series) -> pd.Series:
    s = s.astype(float)
    if s.notna().sum() < 3 or s.std() == 0:
        return s * np.nan
    return ((s - s.mean()) / s.std()).clip(-2, 2)


# ══ SCREEN ═════════════════════════════════════════════════════════════════════════════════════════════════════════
def newey_west_t(x: np.ndarray, lags: int = 12) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    e = x - x.mean()
    v = e @ e / n
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / np.sqrt(v / n)) if v > 0 else float("nan")


def screen(px: pd.DataFrame, days: list, cash_g: pd.Series) -> pd.DataFrame:
    rets = px.pct_change()
    a, b = pd.Timestamp(DISC[0]), pd.Timestamp(DISC[1])
    ic12, ic1 = {s: [] for s in SIGNALS}, {s: [] for s in SIGNALS}
    for i in days:
        if not (a <= px.index[i] < b) or i + 252 >= len(px):
            continue
        R = H2.full(rets, i, 252)
        S = signals(px.iloc[: i + 1], R, cash_g)
        f12 = px[R.columns].iloc[i + 252] / px[R.columns].iloc[i] - 1
        f1 = px[R.columns].iloc[i + 21] / px[R.columns].iloc[i] - 1
        for s in SIGNALS:
            v = S[s]
            ok = v.notna() & f12.notna()
            ic12[s].append(spearmanr(v[ok], f12[ok])[0] if ok.sum() >= 5 else np.nan)
            ok1 = v.notna() & f1.notna()
            ic1[s].append(spearmanr(v[ok1], f1[ok1])[0] if ok1.sum() >= 5 else np.nan)
    rows = []
    for s in SIGNALS:
        x = np.array(ic12[s], float)
        t = newey_west_t(x)
        rows.append(dict(signal=s, ic12=np.nanmean(x), t12=t, ic1=np.nanmean(ic1[s]),
                         t1=newey_west_t(np.array(ic1[s], float), 1), n=int(np.isfinite(x).sum()),
                         survives=bool(abs(t) >= T_BAR), sign=int(np.sign(np.nanmean(x)))))
    return pd.DataFrame(rows).set_index("signal")


# ══ THE STYLE ══════════════════════════════════════════════════════════════════════════════════════════════════════
SEL: dict = {}                                       # surviving signal → sign, set by the screen before any weight


def tilt_fn(kappa: float):
    def f(P, R, B, cash_g=None):
        S = signals(P, R, CASH_G if cash_g is None else cash_g)
        Z = pd.DataFrame({s: zscore(S[s] * sg) for s, sg in SEL.items()})
        z = Z.mean(axis=1).fillna(0.0)
        base = B["ERC"].reindex(R.columns).fillna(0.0)
        return H2.capfill(base * np.exp(kappa * z), 1.0).reindex(P.columns).fillna(0.0)
    return f


CASH_G = None


def run(synthetic_mode: bool = False) -> None:
    global CASH_G
    path = RUN.format("_synthetic" if synthetic_mode else "")
    if os.path.exists(path) and not synthetic_mode:
        raise SystemExit(f"{path} exists: the real run happens once.")
    R2 = pickle.load(open(H2.RUN.format(""), "rb"))
    D = pickle.load(open(E.DATA, "rb"))
    F = pickle.load(open(H2.FRESH, "rb"))
    L = pickle.load(open(H3.LIVE, "rb"))
    epx, fpx, lpx = D["px"], F["px"], L["px"]
    if synthetic_mode:
        rng = np.random.default_rng(9)

        def rw(p):
            r = rng.normal(0.0004, 0.012, p.shape) + rng.normal(0, 0.007, (len(p), 1))
            return pd.DataFrame(100 * np.exp(np.cumsum(r, 0)), index=p.index, columns=p.columns).where(p.notna())
        epx, fpx, lpx = rw(epx), rw(fpx), rw(lpx)
    t0 = time.time()
    ecash = H1.cash_returns(epx.index, H1.SPREAD)
    CASH_G = (1 + ecash).cumprod()
    edays = sorted(R2["ETF"]["weights"]["EW"])
    scr = screen(epx, edays, CASH_G)
    print(f"screen: {time.time() - t0:.0f}s\n{scr.round(3).to_string()}")
    SEL.clear()
    SEL.update({s: int(r.sign) for s, r in scr.iterrows() if r.survives})
    if synthetic_mode and not SEL:                   # exercise the style's code on random prices all the same
        SEL.update({"MOM12_1": 1, "LOWBETA": 1})
    out = dict(screen=scr, selected=dict(SEL), synthetic=synthetic_mode)
    if not SEL:
        print("NO SIGNAL SURVIVES: no style, the round ends.")
    else:
        H3.CANDS, H3.ALL = CANDS, BASES + CANDS
        H3.FN = {k: tilt_fn(v) for k, v in KAPPA.items()}
        for name, px, cash_r in (("ETF", epx, ecash), ("FRESH", fpx, H2.tbill_returns(F["irx"]))):
            CASH_G = (1 + cash_r).cumprod()
            days = sorted(R2[name]["weights"][list(BASES)[0]])
            B = {k: R2[name]["weights"][k] for k in BASES}
            if synthetic_mode:
                days = days[-30:]
                B = H1.base_weights(px, days)
            eras = H2.UNIVERSES[name]["eras"] if not synthetic_mode else (("ALL", str(px.index[days[0]].date()),
                                                                           "2027-01-01"),)
            out[name] = H3.book_tests(name, px, cash_r, days, B, eras, H2.UNIVERSES[name]["cost"])
        lpx = lpx.ffill(limit=5)
        lcash = H1.cash_returns(lpx.index, H1.SPREAD)
        CASH_G = (1 + lcash).cumprod()
        Wl, starts = H3.live_books(lpx)
        out["LIVE"] = dict(weights=Wl, pit=H3.pit(lpx, CASH_G, starts, Wl, None))
        if not synthetic_mode:
            verdict(out)
    out["at"] = dt.datetime.now().isoformat(timespec="seconds")
    pickle.dump(out, open(path, "wb"))
    report(path)


def verdict(out: dict) -> None:
    st, fs = out["ETF"]["stats"], out["FRESH"]["stats"]
    hold = pd.Timestamp(HOLD)
    p12 = out["ETF"]["pit12"][out["ETF"]["pit12"].index >= hold]
    pend = out["ETF"]["pitend"][out["ETF"]["pitend"].index >= hold]
    best_h = max(BASES, key=lambda k: st[k]["H"]["sharpe"])
    dr = {k: out["ETF"]["nav"][k].pct_change().dropna() for k in H3.ALL}
    dr = {k: v[v.index >= hold] for k, v in dr.items()}
    cash = out["ETF"]["cash_r"].reindex(dr["EW"].index)
    rng = np.random.default_rng(SEED)
    V = {}
    for k in CANDS:
        h1 = H2.strict(st, k, "H")
        a, b, c = H3.pit_pass(p12, k), H3.pit_pass(pend, k), H3.pit_pass(out["LIVE"]["pit"], k)
        h4 = (fs[k]["ALL"]["sharpe"] > max(fs[x]["ALL"]["sharpe"] for x in BASES) and
              fs[k]["ALL"]["cagr"] > max(fs[x]["ALL"]["cagr"] for x in BASES))
        p = H1.sharpe_test(dr[k], dr[best_h], cash, rng)
        core = h1 and a["ok"] and b["ok"] and c["ok"]
        V[k] = dict(h1=h1, pit12=a, pitend=b, live=c, h4=h4, p=p,
                    tag="WINNER" if core and h4 and p <= 0.05 / len(CANDS) else "ETF-BOOK WINNER" if core else "—")
    out["verdict"], out["best_h"] = V, best_h


def report(path: str = RUN.format("")) -> None:
    R = pickle.load(open(path, "rb"))
    print(f"\nSCREEN (discovery {DISC[0]} → {DISC[1]}, IC vs next 252 sessions; |t| ≥ {T_BAR} survives)")
    print(R["screen"].round(3).to_string())
    print(f"selected: {R['selected'] or 'none'}")
    if not R["selected"]:
        return
    hold = pd.Timestamp(HOLD)
    allk = BASES + CANDS
    for u, eras in (("ETF", ("H", "ALL")), ("FRESH", ("ALL",))):
        st = R[u]["stats"]
        for e in eras:
            if e not in st["EW"]:
                continue
            print(f"\n{u} {e}  {'style':<8}{'CAGR':>7}{'XIRR':>7}{'Sharpe':>8}{'MaxDD':>8}{'turn':>6}")
            for k in allk:
                s = st[k][e]
                print(f"        {k:<8}{s['cagr']:7.2f}{s['xirr']:7.2f}{s['sharpe']:8.2f}{s['mdd']:8.1f}"
                      f"{R[u]['turnover'][k]:6.2f}")
    for lab, df in (("ETF held 12 months, starts ≥ 2020", R["ETF"]["pit12"]),
                    ("ETF held to the end, starts ≥ 2020", R["ETF"]["pitend"]),
                    ("LIVE held to 2026-12-22", R["LIVE"]["pit"])):
        df = df[df.index >= hold] if "ETF" in lab else df
        print(f"\nPOINT IN TIME · {lab} · {len(df)} starts")
        for k in allk:
            m = df[k] - df["best"]
            print(f"        {k:<8} mean {df[k].mean():7.2f}  ahead of best {(m > 0).mean():5.0%}"
                  f"  margin {m.mean():+6.2f}"
                  f"  · vs EW {(df[k] > df['EW']).mean():4.0%} ERC {(df[k] > df['ERC']).mean():4.0%} "
                  f"HRP {(df[k] > df['HRP']).mean():4.0%}")
    if "verdict" in R:
        print(f"\nVERDICT (2020-26 best-Sharpe baseline {R['best_h']}; p ≤ {0.05 / len(CANDS):.3f})")
        for k, v in R["verdict"].items():
            print(f"    {k:<7} H1 {v['h1']!s:<5} H2-12m {v['pit12']['ok']!s:<5} H2-end {v['pitend']['ok']!s:<5} "
                  f"H3 live {v['live']['ok']!s:<5} H4 fresh {v['h4']!s:<5} p {v['p']:.4f} → {v['tag']}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    {"synthetic": lambda: run(True), "run": lambda: run(False), "report": lambda: report()}[cmd]()

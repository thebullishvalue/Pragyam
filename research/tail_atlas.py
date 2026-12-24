"""
research/tail_atlas.py — nine styles that aim at the right tail of a washout purchase, against the live Trend Reversal.

THE QUESTION (owner, 2026-12-24): "try a style that targets the right tail directly, and actually test multiple more
ideas based on the idea of this atlas idea of mine, and see if you can ring out a better style than existing live one".

WHERE IT COMES FROM. research/rank_atlas.py showed that Trend Reversal (−T, the app's REVERSAL) makes its money in the
right tail: held to the end, the low-trend tercile's mean return is 97 % against 80 % for the high tercile while its
median is lower (20 % vs 24 %) — it fills BOTH tails. A rank cannot see that, and a one-year label points the other
way. So the candidates below either aim at the tail directly or try to keep −T's right tail while cutting its left.

THE LITERATURE THIS LEANS ON
    · Daniel & Moskowitz (2016): after a crash the past losers behave like call options on the market — high beta,
      convex. The rebound is largest in the most volatile losers: a volatility tilt on −T aims at that convexity.
    · De Bondt & Thaler (1985): long-run reversal works on 3-5 year losers, not on recent ones — T's 252-session leg.
    · Jegadeesh (1990), Lehmann (1990): short-term reversal; Moskowitz-Ooi-Pedersen: one-year momentum — why a blend of
      horizons may be cleaner than T's mix of 63, 126 and 252 sessions.
    · Bali, Cakici & Whitelaw (2011), "Maxing out": stocks with extreme recent daily gains (lottery stocks) do worse —
      a candidate left tail inside −T.
    · Campbell, Hilscher & Szilagyi (2008), distress: the left tail of a falling stock is the one still falling; risk
      that is still rising (risk momentum) marks a panic not yet over.
    · Bryzgalova, Pelger & Zhu, and Poh et al. (2020): learning a tail-event classifier (top-decile winner) rather than
      a mean — the owner's atlas, aimed at the tail.

PRE-REGISTRATION (written and committed before the real run; the run happens once)
═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
1 · DATES, UNIVERSE, PURCHASES — as research/rank_atlas.py: tape_atlas.union_dates from 2017-07-18; on each date the
    200 most liquid stocks (point-in-time, delisted included, corporate-action rule, real crashes kept); ₹1,00,000 at
    the next close less 10 bp, held to END = 2026-12-17. S = all stocks; S−5 = without CG Power, BEL, BHEL, MCX and
    Indian Bank in any universe. 30 positions, the 10 % cap, unless a candidate says otherwise.
2 · INPUTS per stock at the trigger close: T (Anumaan's inner trend tape), T252 (its 252-session leg), σ̂ (the risk
    forecast), RMOM (log σ̂ₜ / σ̂ₜ₋₁₀), LAD, PRK (rank_atlas.prk_short), DD (close ÷ 252-session high − 1), MAX (the
    largest daily return of the last 21 sessions), R252 (the past 252-session return). POS(x) below = w ∝ max(z(x), 0)
    with z the cross-sectional z-score clipped at ±2, the 30 largest, the cap — the app's Trend Reversal rule.
3 · THE CANDIDATES
        RT-VOL     POS(−T) × σ̂ / median σ̂ (re-normalised, top 30, cap) — reversal scaled by convexity
        CONVEX     POS(z(−T) + z(σ̂)) — the same aim, additive
        DEEP       the 30 lowest T, equal weight — is −T's z-weighting needed?
        T252       POS(−T252) — the long leg alone (De Bondt-Thaler)
        CALM       POS(−T) over the stocks whose RMOM ≤ the date's median — the panic subsiding
        EX-MAX     POS(−T) over the stocks outside the top third of MAX — no lottery stocks
        REV-MIX    POS(mean of z(−T), z(−DD), z(−R252)) — three reversal readings, averaged
        TAIL-1Y    the atlas aimed at the tail: walk-forward naive Bayes, label = top tenth of the 252-session return
                   (realised: purchase + 252 sessions ≤ today), inputs the terciles of T, σ̂, RMOM, LAD and PRK; score
                   Σ log P(tercile | top tenth) − log P(tercile | rest), add-one smoothing; POS(score). Live once 12
                   dates have a realised label.
        TAIL-2Y    the same with the 504-session return.
    Every candidate holds only stocks carrying its inputs.
4 · MEASURES for each candidate and REVERSAL on the candidate's live dates: XIRR of the program; the program's
    time-weighted daily return (flows removed): Sharpe (annualised, no risk-free) and maximum drawdown; the share of
    purchases whose end value beats REVERSAL's; XIRR of the purchases before 2021-01-01 and from it (halves).
    EW, ERC and HRP are reported alongside.
5 · THE BAR (against REVERSAL, the live style): XIRR higher in S, in S−5, and in both halves of S; Sharpe ≥ REVERSAL's
    in S; maximum drawdown no deeper than REVERSAL's by more than 5 points in S. WINNER = every condition. With nine
    candidates, a single pass is read as a lead to confirm, not a proof.
SYNTHETIC CHECK (before the real run): (i) the price matrix's columns permuted (every stock's path swapped for
another's) — every book must build, and no candidate should look systematically better; (ii) TAIL-1Y on a planted label
(top tenth of −T + σ̂ rank plus noise) must find it (rank IC with the planted score > 0.3).
SYNTHETIC RESULT (2026-12-24, before the real run). Planted label: TAIL-1Y live on 73 dates, rank IC with the planted
    score +0.924. Permuted paths: every book built; candidates' XIRR within −0.8 / +1.3 of REVERSAL's for the seven
    rules (no systematic edge); the learners trail on their own (later) dates. The check found a bug, fixed before the
    freeze: the learners' scores were not restricted to the date's universe, so S−5 could still buy the five names.
    TAIL-1Y lives from 2020-04 (73 dates), TAIL-2Y from 2021-04 (63).
PRE-STATED EXPECTATION. RT-VOL and CONVEX are the most likely to raise XIRR, at a deeper drawdown and so may fail on
it; DEEP tests a detail; CALM and EX-MAX trade tail for safety; the learners, given rank_atlas, probably learn momentum.

RESULT (run 2026-12-24, once; recorded after it)
═══════════════════════════════════════════════════
NO WINNER. 97 dates; REVERSAL (the live Trend Reversal) on all of them: XIRR 15.33 (EW 10.34 · ERC 9.09 · HRP 9.75),
S−5 12.00, halves 16.49 / 11.82, Sharpe 0.57, max drawdown −65.3 %.
                XIRR S   S−5    early / late    Sharpe  max DD   ahead of REV   fails on
    RT-VOL      14.82   10.84   15.80 / 11.91   0.50    −71.7    45 %           XIRR, S−5, early, Sharpe, drawdown
    CONVEX      14.10   10.01   14.98 / 11.57   0.43    −73.8    41 %           all six
    DEEP        15.14   12.06   16.19 / 11.97   0.57    −64.7    47 %           XIRR, early, Sharpe
    T252        15.93   12.52   17.35 / 11.46   0.64    −62.6    53 %           the late half only
    CALM        14.74   11.19   15.78 / 11.69   0.60    −62.7    48 %           XIRR, S−5, both halves
    EX-MAX      15.13   12.73   16.33 / 11.48   0.62    −57.3    48 %           XIRR, both halves
    REV-MIX     15.29   11.40   16.32 / 12.22   0.55    −69.1    52 %           XIRR, S−5, early, Sharpe
    TAIL-1Y *   13.23   11.18   15.01 / 12.04   0.89    −33.9    40 %           XIRR, S−5, early, Sharpe (REV 17.64)
    TAIL-2Y *   12.82   10.77   10.30 / 13.04   1.08    −23.3    48 %           S−5, early, Sharpe (REV 12.35)
    * on their own live dates (73 and 63, from 2020-04 and 2021-04); REVERSAL measured on the same dates.
READING.
    · Aiming at the tail directly does not pay. Scaling −T by volatility (RT-VOL, CONVEX) deepens the drawdown by 6-9
      points and LOWERS the return: the most volatile losers include the ones that keep falling.
    · The learnt tail classifiers again learn the wrong thing for a long hold (rank_atlas): fine one- and two-year
      Sharpe on their dates, 4.4 and −0.5 points of XIRR against REVERSAL held to the end.
    · Trend Reversal's details hold up: its z-weighting beats equal weight on the 30 lowest (DEEP), and blending in
      drawdown and past return (REV-MIX) adds nothing.
    · The two near misses, neither a pass: T252 (the 252-session leg alone) is ahead everywhere but 2021-26 (11.46 vs
      11.82), at a higher Sharpe and a shallower drawdown; EX-MAX (no lottery stocks) cuts the worst drawdown by 8
      points at 0.2 points of XIRR. With nine candidates tested, a near miss is what chance produces; neither is
      shipped.
VERDICT. The live Trend Reversal stays. Nine variants built to keep its right tail or reach further into it, and
learners aimed at the tail, did not beat it on the pre-stated bar.

Run:   python research/tail_atlas.py build | synthetic | run
"""
from __future__ import annotations

import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import anumaan_axes as AX                          # noqa: E402
import etf_breadth_deploy as ED                    # noqa: E402
import nco                                         # noqa: E402
import rank_atlas as RA                            # noqa: E402
import tape_atlas as TA                            # noqa: E402
import tape_atlas2 as A2                           # noqa: E402
import washout_hunt as WH                          # noqa: E402
import washout_hunt3 as W3                         # noqa: E402
import washout_hunt3_checks as C3                  # noqa: E402

N_UNI, N_POS, CAP = 200, 30, 0.10
CANDS = ("RT-VOL", "CONVEX", "DEEP", "T252", "CALM", "EX-MAX", "REV-MIX", "TAIL-1Y", "TAIL-2Y")
BASES = ("EW", "ERC", "HRP", "REVERSAL")
NB_IN = ("T", "SIG", "RMOM", "LAD", "PRK")
MIN_DATES, SPLIT, DD_SLACK = 12, pd.Timestamp("2021-01-01"), 5.0
DATA = os.path.join(HERE, "tail_atlas_data.pkl")
RUN = os.path.join(HERE, "tail_atlas_run.pkl")


# ══ DATA ═════════════════════════════════════════════════════════════════════════════════════════════════════════════
def build() -> None:
    D = pickle.load(open(ED.DATA, "rb"))
    M = C3.matrices_ca()
    cal = M["level"].index
    dates = TA.union_dates(D)
    dates = dates[dates >= W3.START].intersection(cal)
    unis = {t: RA.universe(M, cal.get_loc(t)) for t in dates}
    names = sorted(set().union(*unis.values()))
    feats = {}
    for n, s in enumerate(names):
        x = M["level"][s].dropna()
        if len(x) < 300:
            continue
        a = AX.axes_of(pd.DataFrame({k: x for k in ("open", "high", "low", "close")}))
        f = pd.DataFrame({"T": a["T"], "T252": a["T252"], "SIG": a["sig"], "RMOM": a["rMom"], "LAD": a["ladX"],
                          "PRK": RA.prk_short(a["sig"])})
        feats[s] = f
        if n % 100 == 0:
            print(f"  inputs {n}/{len(names)}", flush=True)
    C = M["carry"]
    DD = C / C.rolling(252, min_periods=126).max() - 1
    MX = M["ret"].rolling(21, min_periods=15).max()
    R252 = C / C.shift(252) - 1
    e = cal.searchsorted(ED.END, side="right") - 1
    rows = []
    for t in dates:
        i = cal.get_loc(t)
        b = i + 1
        for s in unis[t]:
            r = {"date": t, "sym": s, "DD": DD.at[t, s], "MAX": MX.at[t, s], "R252P": R252.at[t, s]}
            f = feats.get(s)
            for k in ("T", "T252", "SIG", "RMOM", "LAD", "PRK"):
                v = f[k].loc[:t] if f is not None else pd.Series(dtype=float)
                r[k] = float(v.iloc[-1]) if len(v) else np.nan
            for h in (252, 504):
                r[f"R{h}"] = float(C[s].iloc[b + h] / C[s].iloc[b] - 1) if b + h <= e else np.nan
            rows.append(r)
    df = pd.DataFrame(rows)
    pickle.dump(dict(panel=df, dates=dates), open(DATA, "wb"))
    print(f"built: {len(dates)} dates, {len(names)} stocks, {len(df)} stock-dates; present: "
          + ", ".join(f"{k} {df[k].notna().mean():.0%}" for k in ("T", "T252", "SIG", "RMOM", "LAD", "PRK", "DD",
                                                                  "MAX", "R252P")))


# ══ BOOKS ════════════════════════════════════════════════════════════════════════════════════════════════════════════
def capped(w: pd.Series) -> pd.Series:
    w = w[w > 0].sort_values(ascending=False, kind="stable").head(N_POS)
    if w.empty:
        return w
    return pd.Series(nco._apply_cap((w / w.sum()).to_numpy(), CAP), w.index)


def pos(x: pd.Series) -> pd.Series:
    x = x.dropna()
    return capped(WH.zscore(x).clip(lower=0)) if len(x) > 2 else pd.Series(dtype=float)


def z(x: pd.Series) -> pd.Series:
    return WH.zscore(x.dropna())


def tercile(x: pd.Series) -> pd.Series:
    p = x.rank(pct=True)
    return np.minimum(np.ceil(p * 3) - 1, 2)


def nb_learn(tr: pd.DataFrame, lab: str) -> dict:
    top = tr[lab]
    prof = {}
    for k in NB_IN:
        a = tr.loc[top, "t" + k].value_counts().reindex(range(3), fill_value=0) + 1
        b = tr.loc[~top, "t" + k].value_counts().reindex(range(3), fill_value=0) + 1
        prof[k] = np.log(a / a.sum()) - np.log(b / b.sum())
    return prof


def nb_score(prof: dict, te: pd.DataFrame) -> pd.Series:
    return sum(prof[k].reindex(te["t" + k]).set_axis(te.index) for k in NB_IN)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    ok = df[list(NB_IN)].notna().all(axis=1)
    for k in NB_IN:
        df["t" + k] = np.nan
        df.loc[ok, "t" + k] = df[ok].groupby("date")[k].transform(tercile)
    for h in (252, 504):
        q = df.groupby("date")[f"R{h}"].rank(pct=True)
        df[f"TOP{h}"] = (q > 0.9).where(df[f"R{h}"].notna())
    return df


def learners(df: pd.DataFrame, cal: pd.DatetimeIndex, planted: bool = False) -> dict:
    """{name: {date: score Series}} for TAIL-1Y and TAIL-2Y, from past dates whose label is realised."""
    pos_ = {t: cal.get_loc(t) for t in df["date"].unique()}
    out = {"TAIL-1Y": {}, "TAIL-2Y": {}}
    full = df.dropna(subset=["t" + k for k in NB_IN])
    for name, h in (("TAIL-1Y", 252), ("TAIL-2Y", 504)):
        lab = f"TOP{h}"
        for t in sorted(pos_):
            ripe = [s for s in pos_ if pos_[s] + 1 + h <= pos_[t]]
            if len(ripe) < MIN_DATES:
                continue
            tr = full[full["date"].isin(ripe)].dropna(subset=[lab])
            tr = tr.assign(**{lab: tr[lab].astype(bool)})
            prof = nb_learn(tr, lab)
            te = full[full["date"] == t].set_index("sym")
            out[name][t] = nb_score(prof, te)
    return out


def candidate_books(te: pd.DataFrame, L: dict, t) -> dict:
    """te: the date's rows indexed by symbol. Returns {name: weights} (absent when the candidate is not live)."""
    W = {}
    T = te["T"]
    sig = te["SIG"]
    base = WH.zscore(-T.dropna()).clip(lower=0)
    W["RT-VOL"] = capped(base * (sig / sig.median()).reindex(base.index).fillna(0))
    W["CONVEX"] = pos(z(-T) + z(sig))
    low = T.dropna().sort_values(kind="stable").head(N_POS)
    W["DEEP"] = pd.Series(1.0 / len(low), low.index)
    W["T252"] = pos(-te["T252"])
    W["CALM"] = pos(-T[te["RMOM"] <= te["RMOM"].median()])
    W["EX-MAX"] = pos(-T[te["MAX"] <= te["MAX"].quantile(2 / 3)])
    W["REV-MIX"] = pos(pd.concat([z(-T), z(-te["DD"]), z(-te["R252P"])], axis=1).mean(axis=1, skipna=False))
    for k in ("TAIL-1Y", "TAIL-2Y"):
        if t in L[k]:
            W[k] = pos(L[k][t].reindex(te.index))
    return W


# ══ PROGRAMS ═════════════════════════════════════════════════════════════════════════════════════════════════════════
def programs(df: pd.DataFrame, M: dict, L: dict, drop=()) -> dict:
    W3.N_UNI, W3.N_POS = N_UNI, N_POS
    cal = M["level"].index
    C = M["carry"]
    e = cal.searchsorted(ED.END, side="right") - 1
    Mv = dict(M, value=M["value"].drop(columns=[c for c in drop if c in M["value"].columns])) if drop else M
    net = ED.AMOUNT * (1 - ED.COST_BP / 1e4)
    buys = {}                                   # name -> list of (date, buy index, units Series)
    for t in sorted(df["date"].unique()):
        i = cal.get_loc(t)
        W = W3.books_at(Mv, i)[0]
        W = {k: W[k] for k in ("EW", "ERC", "HRP")}
        te = df[(df["date"] == t) & ~df["sym"].isin(drop)].set_index("sym")
        W["REVERSAL"] = A2.minus_t_book(te["T"])
        W.update(candidate_books(te, L, t))
        px = C.iloc[i + 1]
        for k, w in W.items():
            w = w[w > 0]
            if w.empty or not np.isfinite(px[w.index]).all():
                w = w[np.isfinite(px[w.index])]
                w = w / w.sum()
            buys.setdefault(k, []).append((t, i + 1, net * w / px[w.index]))
    return dict(buys=buys, e=e)


def measure(P: dict, M: dict, k: str, dates) -> dict:
    cal = M["level"].index
    C = M["carry"]
    e = P["e"]
    lots = [b for b in P["buys"][k] if b[0] in dates]
    if not lots:
        return {}
    net = ED.AMOUNT * (1 - ED.COST_BP / 1e4)
    end_vals = np.array([float((u * C[u.index].iloc[e]).sum()) for _, _, u in lots])
    tau = np.array([(cal[j] - W3.START).days / 365.25 for _, j, _ in lots])
    tau_e = (cal[e] - W3.START).days / 365.25

    def xirr(mask):
        if mask.sum() == 0:
            return np.nan
        return ED.xirr(np.r_[tau[mask], tau_e], np.r_[-np.full(mask.sum(), ED.AMOUNT), end_vals[mask].sum()]) * 100
    first = lots[0][1]
    idx = cal[first:e + 1]
    V = pd.Series(0.0, index=idx)
    F = pd.Series(0.0, index=idx)
    for _, j, u in lots:
        V.loc[cal[j]:cal[e]] += (C[u.index].iloc[j:e + 1] * u).sum(axis=1).to_numpy()
        F.loc[cal[j]] += net
    prev = V.shift(1).fillna(0.0) + F
    r = (V / prev - 1).where(prev > 0).fillna(0.0).iloc[1:]
    nav = (1 + r).cumprod()
    d = np.array([lt[0] for lt in lots])
    return dict(n=len(lots), xirr=xirr(np.ones(len(lots), bool)), early=xirr(d < SPLIT), late=xirr(d >= SPLIT),
                sharpe=float(r.mean() / r.std() * np.sqrt(252)), mdd=float((nav / nav.cummax() - 1).min() * 100),
                end=pd.Series(end_vals, index=d))


def judge(PS: dict, P5: dict, M: dict) -> dict:
    out = {}
    for k in CANDS:
        if k not in PS["buys"]:
            continue
        dates = [b[0] for b in PS["buys"][k]]
        c, r = measure(PS, M, k, dates), measure(PS, M, "REVERSAL", dates)
        c5 = measure(P5, M, k, [b[0] for b in P5["buys"][k]])
        r5 = measure(P5, M, "REVERSAL", [b[0] for b in P5["buys"][k]])
        others = {b: measure(PS, M, b, dates)["xirr"] for b in ("EW", "ERC", "HRP")}
        ahead = float((c["end"] > r["end"]).mean())
        conds = {"xirr S": c["xirr"] > r["xirr"], "xirr S-5": c5["xirr"] > r5["xirr"],
                 "early": c["early"] > r["early"] if np.isfinite(c["early"]) else False, "late": c["late"] > r["late"],
                 "sharpe": c["sharpe"] >= r["sharpe"], "drawdown": c["mdd"] >= r["mdd"] - DD_SLACK}
        out[k] = dict(c=c, r=r, c5=c5, r5=r5, others=others, ahead=ahead, conds=conds, passed=all(conds.values()))
        print(f"{k:8s} n {c['n']:3d} · XIRR {c['xirr']:6.2f} vs REV {r['xirr']:6.2f} (EW {others['EW']:.2f} ERC "
              f"{others['ERC']:.2f} HRP {others['HRP']:.2f}) · S−5 {c5['xirr']:6.2f} vs {r5['xirr']:6.2f} · halves "
              f"{c['early']:6.2f}/{c['late']:6.2f} vs {r['early']:6.2f}/{r['late']:6.2f}", flush=True)
        print(f"         Sharpe {c['sharpe']:.2f} vs {r['sharpe']:.2f} · max DD {c['mdd']:6.1f} vs {r['mdd']:6.1f} · "
              f"ahead of REV {ahead:4.0%} → {'PASS' if out[k]['passed'] else 'fail'} "
              f"({', '.join(n for n, v in conds.items() if not v) or 'all met'})", flush=True)
    return out


def synthetic() -> None:
    B = pickle.load(open(DATA, "rb"))
    df = prepare(B["panel"])
    M = C3.matrices_ca()
    cal = M["level"].index
    rng = np.random.default_rng(5)
    # (ii) a planted tail label for the learner
    d = df.copy()
    score = -d.groupby("date")["T"].rank(pct=True) + d.groupby("date")["SIG"].rank(pct=True)
    noisy = score + rng.normal(0, 0.3, len(d))
    for h in (252, 504):
        q = d.assign(s=noisy).groupby("date")["s"].rank(pct=True)
        d[f"TOP{h}"] = (q > 0.9).where(d[f"R{h}"].notna())
    L = learners(d, cal)
    ics = [spearmanr(v, score[(d["date"] == t)].set_axis(d.loc[d["date"] == t, "sym"]).reindex(v.index))[0]
           for t, v in L["TAIL-1Y"].items()]
    print(f"planted: TAIL-1Y live on {len(ics)} dates, mean rank IC with the planted score {np.nanmean(ics):+.3f}")
    # (i) permuted price paths
    perm = rng.permutation(M["carry"].columns)
    Mp = dict(M, carry=M["carry"].set_axis(perm, axis=1)[M["carry"].columns])
    L = learners(df, cal)
    PS = programs(df, Mp, L)
    P5 = programs(df, Mp, L, drop=A2.FIVE)
    judge(PS, P5, Mp)


def run() -> None:
    if os.path.exists(RUN):
        raise SystemExit("the real run has been done")
    B = pickle.load(open(DATA, "rb"))
    df = prepare(B["panel"])
    M = C3.matrices_ca()
    cal = M["level"].index
    L = learners(df, cal)
    print(f"{df['date'].nunique()} dates · TAIL-1Y live on {len(L['TAIL-1Y'])} · TAIL-2Y on {len(L['TAIL-2Y'])}")
    PS = programs(df, M, L)
    P5 = programs(df, M, L, drop=A2.FIVE)
    out = judge(PS, P5, M)
    winners = [k for k, v in out.items() if v["passed"]]
    print("WINNERS:", winners or "none")
    pickle.dump(dict(out={k: {kk: vv for kk, vv in v.items() if kk not in ("c", "r", "c5", "r5")}
                          | {"c": {kk: vv for kk, vv in v["c"].items() if kk != "end"}} for k, v in out.items()},
                     winners=winners), open(RUN, "wb"))


if __name__ == "__main__":
    {"build": build, "synthetic": synthetic, "run": run}[sys.argv[1]]()

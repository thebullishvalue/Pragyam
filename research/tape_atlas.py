"""
research/tape_atlas.py — on every Vyapti washout, Anumaan's four tapes for every sleeve, set against what each sleeve
did next: which tape readings mark the sleeves that lead the recovery, and does a rule learnt from them weight a
washout purchase better than EW, ERC and HRP?

THE QUESTION (owner, 2026-12-24): "mark the dates of vyapti triggers and on those dates note down the all 4 tapes of
the anumaan.pine of each 30 funds. also note down the return of each funds since those trigger dates. and then do a
deep rigor analysis of those datapoints, like reverse engineering it, that lets say on particular trigger date based on
returns align those funds in hierarchy, and then do this for all trigger dates, and then analyse the 4 tapes values as
in how they were on trigger date and what pattern is there on those values to perfectly find the righ weightage and
alignment". Agreed on the plan: the 21-sleeve ETF index book (history to 2007) in place of the 30 funds (2023-), fixed
horizons, the three lines' dates in union, and a pattern found on early dates tested on later ones.

THE LITERATURE THIS LEANS ON
    · Daniel & Moskowitz (2016, JFE), "Momentum crashes": after market declines and in high volatility ("panic
      states") past losers — high-beta, option-like — rebound hardest and momentum crashes. A breadth washout is such
      a state, and research/trend_weight_deploy.py found the trend tape's rank IC on these dates at −0.16.
    · Cooper, Gutierrez & Hameed (2004, JF), "Market states and momentum": momentum pays after up markets, not down.
    · Poh, Lim, Zohren & Roberts (2020), "Building cross-sectional systematic strategies by learning to rank": a model
      fitted to the cross-sectional ORDER, not the level, of returns — the owner's "align them in hierarchy".
    · Bailey & López de Prado (PBO) and López de Prado's purged cross-validation: with a few dozen dates and four
      inputs a perfect fit is always available and always false, so the choice is made by purged CV on early dates and
      judged on later ones.

PRE-REGISTRATION (written and committed before any return of the analysis was computed; the run happens once)
═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
1 · DATES — research/etf_breadth_deploy.py's three lines (A/D < 0.3, Relative Breadth < 0.42, Custom Breadth < 0.42).
    In each calendar month, the earliest of the three lines' first sessions below their line: one date a month at most.
    DISCOVERY: dates before 2021-01-01. HOLDOUT: from 2021-01-01.

2 · THE FOUR TAPES (anumaan.pine v2.8 via research/anumaan_axes.axes_of, H = 10), per sleeve at the trigger close:
        LAD   outer trend tape — the stretch ladder ladX (l. 452)
        T     inner trend tape — the 63/126/252-bar moves in σ̂, averaged (l. 367)
        RMOM  outer risk tape  — risk momentum log(σ̂ₜ / σ̂ₜ₋₁₀) (l. 362)
        PRK   inner risk tape  — σ̂'s percentile among its last 500 bars (l. 356)
    The book holds closes only, so the engine is fed open = high = low = close (σ̂ from squared returns, its own
    fallback). Each tape is z-scored across the sleeves on the date (clip ±3) before any model sees it.

3 · OUTCOME — each sleeve's return from the next session's close (the purchase) over h = 63, 126, 252, 504 sessions,
    and to END = 2026-12-17; on each date turned into a cross-sectional percentile rank (0 worst, 1 best) — the
    hierarchy. Primary horizon 252.

4 · ANALYSIS (all reported):
    A  each tape's rank IC with the outcome per date: mean, Newey-West t (lag = h ÷ 21), share of dates positive; on
       discovery and holdout and both, every horizon.
    B  tercile tables: per date, sleeves cut into thirds on a tape; the mean outcome rank of each third; and the 3 × 3
       table for each of the six pairs of tapes (discovery and holdout).
    C  the models, fitted on discovery dates to the 252-session outcome rank:
            S-LAD, S-T, S-RMOM, S-PRK   one tape, signed by its discovery IC
            SUM                          the sum of the four z-tapes, each signed by its discovery IC
            RIDGE                        ridge regression on the four z-tapes (α = 1)
            RIDGE2                       ridge on the four, their six products and four squares (α = 10)
            GBM                          gradient boosting, depth 2, 100 trees, learning rate 0.05, subsample 0.8
       CHOICE: leave-one-year-out cross-validation over the discovery years, PURGED (a training date whose 252-session
       window reaches into the test year is dropped); score = mean IC of the prediction on the test-year dates. The
       highest score is chosen.
    D  HOLDOUT IC: the chosen model refitted on all discovery dates and applied to the holdout dates: mean IC with the
       252-session outcome, Newey-West t (lag 12). PASS: mean > 0 and t ≥ 2.0.
    E  HOLDOUT PURCHASES: on each holdout date ₹1,00,000 buys the book weighted ∝ max(z(prediction), 0) under the
       10 % cap, held to END, against EW, ERC and HRP on the same dates (etf_breadth_weights.pkl). PASS: ahead of the
       best of three on ≥ half the purchases, mean margin > 0, and the holdout program's XIRR above all three.
    F  THE CEILING, deciding nothing: the same purchases with perfect hindsight (the ten sleeves with the best
       realised 252-session return, equal weight) — what a perfect alignment would have been worth.
    WINNER = D and E.

PRE-STATED EXPECTATION. From Daniel-Moskowitz and the trend study: T and LAD negative (fallen sleeves rebound), PRK
positive (the sleeves whose risk is high relative to their own history are the panicked ones). Whether that survives
2021-26, when gold and US equity led the recoveries, is the question; round five showed signals flipping sign after
2020.

RESULT (run 2026-12-24, once; recorded after it)
═══════════════════════════════════════════════════
NO WINNER. 107 dates (46 discovery, 61 holdout), 21 sleeves; 96 with 252 sessions held.
A · rank IC with the later return rank, discovery / holdout (NW t):
                   63 sessions        252 sessions        to END
        LAD     +0.03 / −0.01      +0.10 (2.4) / +0.05 (0.9)    −0.09 (−2.5) / −0.00
        T       +0.06 / −0.01      +0.08 (0.7) / −0.04 (−0.4)   −0.26 (−3.5) / −0.12 (−1.3)
        RMOM    +0.05 / +0.03      −0.00 / +0.07 (2.4)          +0.01 / +0.07 (1.8)
        PRK     +0.04 / +0.07      −0.02 / −0.08 (−1.6)         +0.03 / −0.07 (−1.6)
    One sign holds in both halves at every reading: the inner trend tape T against the return held to the end (the
    sleeve trending least on the washout did best afterwards; positive on only 17% / 30% of dates). The stretch ladder
    is the only tape with a positive 252-session IC in both halves, too weak in the holdout to count. Risk momentum
    turns positive after 2021 only; the risk percentile helps over three months and hurts over a year.
B · terciles: the highest third of LAD ranks 0.566 / 0.548 at 252 sessions against 0.495 / 0.507 for the lowest.
    The pairs show no cell that repeats across the halves beyond what LAD alone gives.
C · purged CV (252 sessions): S-LAD +0.104 · S-T −0.086 · S-RMOM −0.081 · S-PRK −0.047 · SUM −0.050 · RIDGE −0.046
    · RIDGE2 −0.096 · GBM −0.095 → S-LAD. Every fitted model (ridge, interactions, boosting) is negative out of fold:
    with 46 dates the combinations learn noise.
D · holdout IC of S-LAD +0.052, t 0.92 → fail.
E · holdout purchases (61): XIRR EW 14.11 · ERC 14.33 · HRP 14.21 · S-LAD 14.03; ahead of the best on 44% held to
    END (mean −2.38) → fail.
F · the ceiling — perfect hindsight, the ten best sleeves of the next 252 sessions: XIRR 17.35. A perfect alignment is
    worth about 3 points a year over the best style; the tapes recover none of it.

Run:   python research/tape_atlas.py build | synthetic | run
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

TAPES = ("LAD", "T", "RMOM", "PRK")
SRC = {"LAD": "ladX", "T": "T", "RMOM": "rMom", "PRK": "prk"}
HOR = (63, 126, 252, 504)
SPLIT = pd.Timestamp("2021-01-01")
BASES = ("EW", "ERC", "HRP")
DATA = os.path.join(HERE, "tape_atlas_data.pkl")
RUN = os.path.join(HERE, "tape_atlas_run{}.pkl")
CAP = 0.10


# ══ DATA ═════════════════════════════════════════════════════════════════════════════════════════════════════════════
def union_dates(D: dict) -> pd.DatetimeIndex:
    firsts = []
    for tr in ED.TRIGGERS.values():
        a = D["ad"][tr["col"]]
        a = a[(a.index >= ED.WIN_START) & (a.index < ED.END)]
        b = a < tr["threshold"]
        f = b & (b.astype(int).groupby(pd.PeriodIndex(a.index, freq="M")).cumsum() == 1)
        firsts.append(pd.Series(a.index[f.to_numpy()]))
    s = pd.concat(firsts)
    return pd.DatetimeIndex(sorted(s.groupby(s.dt.to_period("M")).min()))


def build(D: dict | None = None, path: str = DATA) -> dict:
    D = D or pickle.load(open(ED.DATA, "rb"))
    px = D["px"].loc[:ED.END]
    tapes = {k: {} for k in TAPES}
    for c in px.columns:
        s = px[c].dropna()
        a = AX.axes_of(pd.DataFrame({k: s for k in ("open", "high", "low", "close")}))
        for k in TAPES:
            tapes[k][c] = a[SRC[k]]
    tapes = {k: pd.DataFrame(v).reindex(px.index) for k, v in tapes.items()}
    dates = union_dates(D).intersection(px.index)
    cal = px.index
    P = px.ffill(limit=5)
    rows = []
    for t in dates:
        i = cal.get_loc(t)
        b = i + 1
        for c in px.columns:
            r = {"date": t, "sleeve": c}
            for k in TAPES:
                r[k] = float(tapes[k].at[t, c])
            for h in HOR:
                r[f"R{h}"] = float(P[c].iloc[b + h] / P[c].iloc[b] - 1) if b + h < len(cal) else np.nan
            r["REND"] = float(P[c].iloc[-1] / P[c].iloc[b] - 1)
            rows.append(r)
    df = pd.DataFrame(rows)
    out = dict(panel=df, dates=dates)
    pickle.dump(out, open(path, "wb"))
    print(f"built: {len(dates)} dates ({int((dates < SPLIT).sum())} discovery, {int((dates >= SPLIT).sum())} holdout),"
          f" {df['sleeve'].nunique()} sleeves; tapes missing: "
          + ", ".join(f"{k} {int(df[k].isna().sum())}" for k in TAPES)
          + "; outcomes present: " + ", ".join(f"R{h} {int(df[f'R{h}'].notna().sum() / 21)} dates" for h in HOR))
    return out


# ══ ANALYSIS ═════════════════════════════════════════════════════════════════════════════════════════════════════════
def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    g = df.groupby("date")
    for k in TAPES:
        z = (df[k] - g[k].transform("mean")) / g[k].transform("std")
        df["z" + k] = z.clip(-3, 3).fillna(0.0)
    for h in [f"R{h}" for h in HOR] + ["REND"]:
        df["q" + h] = g[h].rank(pct=True)
    return df


def ic_series(df: pd.DataFrame, x: str, y: str) -> pd.Series:
    def f(d):
        d = d[[x, y]].dropna()
        return spearmanr(d[x], d[y])[0] if len(d) > 5 else np.nan
    return df.groupby("date").apply(f).dropna()


def summary(s: pd.Series, lag: int) -> dict:
    if len(s) < 3:
        return dict(mean=np.nan, t=np.nan, pos=np.nan, n=len(s))
    m, t, _ = ED.newey_west_t(s.to_numpy(), lag)
    return dict(mean=m, t=t, pos=float((s > 0).mean()), n=len(s))


def terciles(df: pd.DataFrame, a: str, b: str | None, y: str) -> pd.DataFrame:
    d = df.dropna(subset=[y]).copy()
    d["ta"] = d.groupby("date")["z" + a].transform(lambda v: pd.qcut(v.rank(method="first"), 3, labels=[0, 1, 2]))
    if b is None:
        return d.groupby("ta")[y].mean().to_frame().T
    d["tb"] = d.groupby("date")["z" + b].transform(lambda v: pd.qcut(v.rank(method="first"), 3, labels=[0, 1, 2]))
    return d.pivot_table(index="ta", columns="tb", values=y, aggfunc="mean")


def features(df: pd.DataFrame, kind: str) -> np.ndarray:
    Z = df[["z" + k for k in TAPES]].to_numpy()
    if kind == "RIDGE2":
        prods = [Z[:, i] * Z[:, j] for i in range(4) for j in range(i + 1, 4)]
        Z = np.column_stack([Z] + prods + [Z ** 2])
    return Z


def fit_predict(model: str, tr: pd.DataFrame, te: pd.DataFrame) -> np.ndarray:
    tr = tr.dropna(subset=["qR252"])
    if model.startswith("S-") or model == "SUM":
        sign = {k: np.sign(ic_series(tr, "z" + k, "qR252").mean()) or 1.0 for k in TAPES}
        if model == "SUM":
            return sum(sign[k] * te["z" + k].to_numpy() for k in TAPES)
        k = model[2:]
        return sign[k] * te["z" + k].to_numpy()
    if model in ("RIDGE", "RIDGE2"):
        from sklearn.linear_model import Ridge
        m = Ridge(alpha=1.0 if model == "RIDGE" else 10.0).fit(features(tr, model), tr["qR252"])
        return m.predict(features(te, model))
    from sklearn.ensemble import GradientBoostingRegressor
    m = GradientBoostingRegressor(max_depth=2, n_estimators=100, learning_rate=0.05, subsample=0.8,
                                  random_state=0).fit(features(tr, "RIDGE"), tr["qR252"])
    return m.predict(features(te, "RIDGE"))


MODELS = ("S-LAD", "S-T", "S-RMOM", "S-PRK", "SUM", "RIDGE", "RIDGE2", "GBM")


def purged_cv(disc: pd.DataFrame) -> dict:
    years = sorted(disc["date"].dt.year.unique())
    out = {}
    for mdl in MODELS:
        ics = []
        for y in years:
            te = disc[disc["date"].dt.year == y]
            start = pd.Timestamp(f"{y}-01-01")
            end = pd.Timestamp(f"{y + 1}-01-01")
            # purge: a training date's 252-session window (about 12 months) must end before the test year starts,
            # and a training date must not lie inside the test year's own windows
            tr = disc[((disc["date"] < start - pd.DateOffset(months=12)) | (disc["date"] >= end))]
            if tr["date"].nunique() < 5:
                continue
            p = te.assign(pred=fit_predict(mdl, tr, te))
            ics.extend(ic_series(p, "pred", "qR252").tolist())
        out[mdl] = float(np.mean(ics)) if ics else np.nan
    return out


def deploy(D: dict, df_hold: pd.DataFrame, pred: np.ndarray, synthetic: bool) -> dict:
    Wb = pickle.load(open(ED.WEIGHTS, "rb"))["W"]
    days = Wb["EW"].index
    cols = list(D["px"].columns)
    d = df_hold.assign(pred=pred)
    W = {k: Wb[k] for k in BASES}
    cand = Wb["EW"].copy()
    oracle = Wb["EW"].copy()
    for t, g in d.groupby("date"):
        if t not in cand.index:
            continue
        z = (g["pred"] - g["pred"].mean()) / g["pred"].std()
        w = pd.Series(z.clip(lower=0).to_numpy(), index=g["sleeve"]).reindex(cols).fillna(0.0)
        w = w[w > 0]
        cand.loc[t] = pd.Series(nco._apply_cap((w / w.sum()).to_numpy(), CAP), w.index).reindex(cols).fillna(0.0)
        best = g.dropna(subset=["R252"]).nlargest(10, "R252")["sleeve"]
        o = pd.Series(0.0, index=cols)
        if len(best):
            o[list(best)] = 1.0 / len(best)
            oracle.loc[t] = o
    W["TAPES"], W["ORACLE"] = cand, oracle
    ED.STYLES = BASES + ("TAPES", "ORACLE")
    S = ED.Setup(D, W, trigger="ad")
    hd = set(d["date"].unique())
    mask = np.array([s in hd for s in S.sess])
    idx = np.flatnonzero(mask)
    net = ED.AMOUNT * (1 - ED.COST_BP / 1e4)
    end = {k: S.G[k][idx] / net - 1 for k in ED.STYLES}
    best = np.max([end[b] for b in BASES], axis=0)
    m = (end["TAPES"] - best) * 100
    x = {k: S.program_xirr(mask, S.G[k]) * 100 for k in ED.STYLES}
    has252 = np.isfinite(S.R["TAPES"][idx, ED.HORIZONS.index(252)])
    b252 = np.max([S.R[b][idx, ED.HORIZONS.index(252)] for b in BASES], axis=0)
    m252 = (S.R["TAPES"][idx, ED.HORIZONS.index(252)] - b252)[has252] * 100
    return dict(n=len(idx), xirr=x, ahead=float((m > 0).mean()), margin=float(m.mean()), median=float(np.median(m)),
                ahead252=float((m252 > 0).mean()), margin252=float(m252.mean()),
                passed=bool((m > 0).mean() >= 0.5 and m.mean() > 0 and x["TAPES"] > max(x[b] for b in BASES)))


def run(synthetic: bool) -> None:
    path = RUN.format("_synthetic" if synthetic else "")
    if not synthetic and os.path.exists(path):
        raise SystemExit("the real run has been done")
    D = pickle.load(open(ED.DATA, "rb"))
    if synthetic:
        D = ED.synthetic(D)
        A = build(D, os.path.join(HERE, "tape_atlas_data_synthetic.pkl"))
    else:
        A = pickle.load(open(DATA, "rb"))
    df = prepare(A["panel"])
    disc, hold = df[df["date"] < SPLIT], df[df["date"] >= SPLIT]
    R = {"A": {}, "B": {}}
    for k in TAPES:
        for h in [f"R{h}" for h in HOR] + ["REND"]:
            lag = max(1, (int(h[1:]) if h != "REND" else 252) // 21)
            for name, part in (("disc", disc), ("hold", hold), ("all", df)):
                R["A"][(k, h, name)] = summary(ic_series(part, "z" + k, "q" + h), lag)
    for name, part in (("disc", disc), ("hold", hold)):
        for i, a in enumerate(TAPES):
            R["B"][(a, None, name)] = terciles(part, a, None, "qR252")
            for b in TAPES[i + 1:]:
                R["B"][(a, b, name)] = terciles(part, a, b, "qR252")
    R["cv"] = purged_cv(disc)
    chosen = max(R["cv"], key=lambda k: R["cv"][k])
    R["chosen"] = chosen
    pred = fit_predict(chosen, disc, hold)
    R["D"] = summary(ic_series(hold.assign(pred=pred), "pred", "qR252"), 12)
    R["D"]["passed"] = bool(R["D"]["mean"] > 0 and R["D"]["t"] >= 2.0)
    R["E"] = deploy(D, hold, pred, synthetic)
    R["winner"] = bool(R["D"]["passed"] and R["E"]["passed"])
    pickle.dump(R, open(path, "wb"))
    report(R)


def report(R: dict) -> None:
    print("A · rank IC of each tape with the later return rank — mean (NW t, share of dates > 0)")
    for name in ("disc", "hold", "all"):
        print(f"  {name}")
        for k in TAPES:
            cells = []
            for h in [f"R{h}" for h in HOR] + ["REND"]:
                s = R["A"][(k, h, name)]
                cells.append(f"{h:>5s} {s['mean']:+.3f} ({s['t']:+.2f},{s['pos']:.0%})")
            print(f"    {k:5s} " + "  ".join(cells))
    print("\nB · mean 252-session outcome rank by tercile of the tape (0 low tape … 2 high)")
    for name in ("disc", "hold"):
        print(f"  {name}: " + "  ".join(f"{a} " + " ".join(f"{v:.3f}" for v in R["B"][(a, None, name)].iloc[0])
                                       for a in TAPES))
    for name in ("disc", "hold"):
        for i, a in enumerate(TAPES):
            for b in TAPES[i + 1:]:
                t = R["B"][(a, b, name)]
                print(f"  {name} {a} (rows) × {b} (cols): " + " | ".join(" ".join(f"{v:.2f}" for v in row)
                                                                        for row in t.to_numpy()))
    print("\nC · purged leave-one-year-out CV on discovery, mean IC at 252 sessions: "
          + "  ".join(f"{k} {v:+.3f}" for k, v in R["cv"].items()) + f"  → chosen {R['chosen']}")
    d = R["D"]
    print(f"D · holdout IC {d['mean']:+.3f} (NW t {d['t']:+.2f}, {d['pos']:.0%} of {d['n']} dates > 0) → "
          f"{'pass' if d['passed'] else 'fail'}")
    e = R["E"]
    print(f"E · holdout purchases {e['n']}: XIRR " + " · ".join(f"{k} {v:.2f}" for k, v in e["xirr"].items())
          + f"\n    TAPES vs best of three, held to END: ahead {e['ahead']:.0%} mean {e['margin']:+.2f} median"
          f" {e['median']:+.2f} pts · 252d ahead {e['ahead252']:.0%} mean {e['margin252']:+.2f} → "
          f"{'pass' if e['passed'] else 'fail'}")
    print("WINNER:", R["winner"])


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "build":
        build()
    elif cmd == "report":
        report(pickle.load(open(RUN.format(""), "rb")))
    else:
        run(cmd == "synthetic")

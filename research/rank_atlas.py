"""
research/rank_atlas.py — the return hierarchy read backwards: on every Vyapti washout, rank the stocks by what they
did next, read the conditions each rank was in on the trigger day, and let a style learn that map as it goes.

THE QUESTION (owner, 2026-12-24): "we basically want to allocate rank to such parameter condition that enables highest
return, so do a deep data analysis, as in on each rank of the return hierarchy based, whats the parameter condition to
have performed best, and based on result we curate a dynamic style".

WHY STOCKS. research/tape_atlas.py asked the same of the 21 index sleeves and every fitted map lost out of fold: 21
names a date is too few to learn a hierarchy from. The NSE stock book (the 200 most liquid, point-in-time, delisted
companies included) gives about 200 names on each of ~95 dates. research/tape_atlas2.py found the one stable pattern
there (the weakest inner trend tape did best held for years), and the app now ships it as Trend Reversal — the bar a
dynamic style must clear.

THE LITERATURE THIS LEANS ON
    · Poh, Lim, Zohren & Roberts (2020), learning to rank: fit the cross-sectional ORDER, not the level, of returns.
    · Daniel & Moskowitz (2016), momentum crashes; De Bondt & Thaler (1985), long-run reversal: the losers of a panic
      lead the years after it.
    · Domingos & Pazzani (1997): a naive-Bayes profile ranks well even when its independence assumption is false —
      it needs only the ORDER of the posteriors right, which is the job here.
    · López de Prado (2018), purging: a label may be used only once it has been realised.

PRE-REGISTRATION (written and committed before the real run; the run happens once)
═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
1 · DATES — tape_atlas.union_dates (in each month the earliest first session below the line of A/D < 0.3, Relative
    Breadth < 0.42 or Custom Breadth < 0.42), from 2017-07-18 (washout_hunt3.START).
2 · UNIVERSE — on each date the 200 most liquid stocks (tape_atlas2: median traded value of the last 252 sessions,
    ≥ 95 % of them traded), washout_hunt3_checks' corporate-action rule (real crashes kept).
3 · CONDITIONS — Anumaan's four tapes at the trigger close (anumaan_axes.axes_of on the stock's adjusted closes,
    close-only σ̂): LAD (outer trend, ladX), T (inner trend), RMOM (risk momentum), PRK (risk percentile — see the
    AMENDMENT). On each date
    each tape becomes a percentile across the stocks carrying all four, and a TERCILE (L / M / H); a stock's condition
    is its four terciles (81 cells).
4 · OUTCOMES — return from the next close (the purchase) over 63, 126, 252, 504 sessions and to END = 2026-12-17,
    each a percentile rank across the date's stocks (1 best). QUINTILE 1 = the top fifth of the hierarchy.
5 · THE DATA ANALYSIS (on all dates; describes, decides nothing):
    A  RANK PROFILE — for each return decile (1 best … 10 worst), the mean percentile of each tape on the trigger day;
       at 252 sessions and to END; whole sample and by era (2017-19, 2020-22, 2023-26).
    B  CELLS — the 81 conditions' mean rank at 252 sessions and to END: the best and worst ten (≥ 60 stock-dates),
       and how far the cell order repeats across eras (Spearman of the cell means, era against era).
6 · THE DYNAMIC STYLES, re-learnt on every date from PAST dates only. A past date trains only once its 252-session
   outcome is realised (its purchase + 252 sessions ≤ today); learning starts when 12 such dates exist. The label is
   the 252-session rank; the purchases are held to END.
       PROFILE (primary)  naive Bayes over the hierarchy: for each tape, P(tercile | quintile 1) and
                          P(tercile | quintile 5) from the training stock-dates (add-one smoothing); a stock's score is
                          Σ_tapes log P(its tercile | Q1) − log P(its tercile | Q5) — how much more its condition looks
                          like the top fifth's than the bottom fifth's.
       CELL               the mean 252-session rank of its 81-cell condition, shrunk to 0.5 by n / (n + 100).
       ADD                Σ_tapes (mean 252-session rank of its tercile on that tape − 0.5).
   BOOK — the 30 highest scores, w ∝ max(z(score), 0) clipped at z 2, the 10 % cap: the app's Trend Reversal rule with
   the learnt score in place of −T.
7 · BOOKS COMPARED on the same dates (those the dynamic style is live on): the app's EW, ERC, HRP (30 positions on
    the same 200) and REVERSAL (Trend Reversal, −T). Each purchase ₹1,00,000 at the next close less 10 bp, held to
    END. S = all stocks; S−5 = without CG Power, BEL, BHEL, MCX and Indian Bank in any universe.
8 · THE BAR, in S and in S−5: PROFILE's XIRR above all four; ahead of the best of the four on ≥ half the purchases;
    mean margin > 0. WINNER = both. Also reported, deciding nothing: CELL and ADD on the same bar; each style's
    252-session rank IC on its live dates with a realised label (Newey-West t, lag 12); the profile learnt at the last
    date (what condition the top fifth was in).
AMENDMENT (2026-12-24, after the build, before any outcome was looked at). The build showed PRK missing on every
    2017-18 date and 65 % of 2019's: the engine reads σ̂'s percentile among 500 past σ̂ values, σ̂ itself needs 252
    bars, and the archive starts 2016-07. PRK is read instead among the last up-to-500 σ̂ values once 126 exist
    (prk_short); the other tapes are the engine's. Only tape coverage by year was inspected.
SYNTHETIC CHECK (before the real run): (i) outcomes shuffled across stocks within each date — PROFILE's IC must sit
near 0; (ii) a planted rule (the outcome rank = the rank of −T + PRK) — PROFILE must recover it (IC well above 0.3)
and its profile must show low T and high PRK in quintile 1. The book machinery runs on permuted end prices.
SYNTHETIC RESULT (2026-12-24, before the real run). Shuffled outcomes: PROFILE IC −0.001 (t −0.10), CELL +0.004,
    ADD +0.006. Planted rule: PROFILE +0.728, CELL +0.723, ADD +0.720; the profile learnt puts T low +2.53 / high −2.56
    and PRK high +2.56 / low −2.42. The styles go live on 69 of 92 dates, from 2020-04-21 (12 dates with a realised
    252-session label are needed; the 2017 dates have no PRK and drop out). The XIRRs printed there come from
    permuted end prices and mean nothing.
FIX (2026-12-24, after the first real attempt crashed). It printed A (both rank profiles) and the best and worst
    cells of B at 252 sessions, then stopped on a coding error (three era columns sharing one name), nothing saved.
    The columns are renamed; no rule changes, and the run is repeated whole.
PRE-STATED EXPECTATION. PROFILE learns "low T" (Trend Reversal) and adds whatever else marks the top fifth; with the
learning starting ~2019, it has the 2020 recovery to learn from only after 2021. Beating Trend Reversal, which was
chosen on everything, is a high bar.

RESULT (run 2026-12-24, once after the fix; recorded after it)
═══════════════════════════════════════════════════════════════
NO WINNER. 92 dates, 18,050 stock-dates with all four tapes; the dynamic styles live on 69 dates from 2020-04-21.
A · the hierarchy's profile is nearly flat. Across the ten return deciles the mean tape percentile moves between 0.46
    and 0.53 (0.50 = no difference). At 252 sessions the best decile had HIGHER trend than the worst (LAD 0.521 vs
    0.474, T 0.531 vs 0.479: one-year momentum); held to END the sign turns (T 0.489 vs 0.463, with the middle deciles
    highest). By era the 252-session gap is +0.17 on T in 2017-19, −0.02 in 2020-22, +0.04 in 2023-26.
B · no condition repeats. The best of 81 four-tape cells rank 0.57 at most against 0.44 for the worst, and the cell
    order does not carry from one era to the next: Spearman −0.02 / −0.01 / +0.23 at 252 sessions, +0.09 / −0.15 /
    −0.11 to END.
C · the dynamic styles learn noise. 252-session rank IC on their live dates: PROFILE +0.009 (t 0.33), CELL +0.009
    (t 0.55), ADD +0.009 (t 0.34). The profile learnt by 2026-12 says the top fifth had high LAD and high T (+0.13,
    +0.17 for the high tercile) — one-year momentum, the opposite of what pays held for years.
D · purchases held to END (69):
        S    XIRR EW 10.11 · ERC 9.52 · HRP 10.43 · REVERSAL 15.54 · PROFILE 12.92 · CELL 12.92 · ADD 12.14;
             PROFILE ahead of the best of four on 39% (mean −17.1) → fail
        S−5  XIRR EW 9.83 · ERC 9.14 · HRP 9.81 · REVERSAL 13.78 · PROFILE 11.43 · CELL 11.50 · ADD 10.83;
             PROFILE ahead 35% (mean −15.3) → fail
    All three beat EW, ERC and HRP, and all three lose to Trend Reversal on every count.
CHECK AFTER THE RUN (decides nothing; `python research/rank_atlas.py tails`): why −T makes money while the ranks say
    little. By T tercile, held to END: mean return low 97 % · mid 87 % · high 80 %, but median 20 % · 24 % · 24 % and
    mean rank 0.496 · 0.508 · 0.504. Low-trend stocks fill both tails (top tenth 11.0 %, bottom tenth 11.4 %). Trend
    Reversal's edge is a fatter right tail held for years, which a rank does not see and a one-year label points
    against. Over 252 sessions the high tercile leads on mean, median and rank alike.
VERDICT. The hierarchy cannot be read back into a condition map from these four tapes: the profile is flat, no cell
holds across eras, and the label a point-in-time learner can use (one year) favours momentum while the payoff held
for years favours reversal. Trend Reversal stays the style; a learnt one is worse by about 2.6 points of XIRR.

Run:   python research/rank_atlas.py build | synthetic | run | tails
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
import tape_atlas as TA                            # noqa: E402
import tape_atlas2 as A2                           # noqa: E402
import washout_hunt as WH                          # noqa: E402
import washout_hunt3 as W3                         # noqa: E402
import washout_hunt3_checks as C3                  # noqa: E402

TAPES = ("LAD", "T", "RMOM", "PRK")
SRC = {"LAD": "ladX", "T": "T", "RMOM": "rMom", "PRK": "prk"}
HOR = (63, 126, 252, 504)
N_UNI, N_POS, CAP = 200, 30, 0.10
MIN_DATES, SHRINK, LABEL_H = 12, 100.0, 252
PRK_N, PRK_MIN = 500, 126
STYLES = ("PROFILE", "CELL", "ADD")
BASES = ("EW", "ERC", "HRP", "REVERSAL")
ERAS = ((2017, 2019), (2020, 2022), (2023, 2026))
DATA = os.path.join(HERE, "rank_atlas_data.pkl")
RUN = os.path.join(HERE, "rank_atlas_run.pkl")


# ══ DATA ═════════════════════════════════════════════════════════════════════════════════════════════════════════════
def universe(M: dict, i: int, drop=()) -> list:
    win = slice(max(0, i - 251), i + 1)
    traded = M["level"].iloc[win].notna().mean()
    v = M["value"].drop(columns=[c for c in drop if c in M["value"].columns])
    med = v.iloc[win].median().where(traded.reindex(v.columns) >= 0.95).dropna()
    return list(med.sort_values(ascending=False, kind="stable").index[:N_UNI])


def prk_short(sig: pd.Series) -> pd.Series:
    """σ̂'s percentile among its last up-to-500 values (the engine's ta.percentrank(sig, 500)), read once 126 exist."""
    v = sig.to_numpy(dtype=float)
    out = np.full(len(v), np.nan)
    ok = np.flatnonzero(np.isfinite(v))
    for j in ok:
        w = v[max(0, j - PRK_N):j]
        w = w[np.isfinite(w)]
        if len(w) >= PRK_MIN:
            out[j] = (w <= v[j]).mean() * 100.0
    return pd.Series(out, index=sig.index)


def build() -> dict:
    D = pickle.load(open(ED.DATA, "rb"))
    M = C3.matrices_ca()
    cal = M["level"].index
    dates = TA.union_dates(D)
    dates = dates[dates >= W3.START].intersection(cal)
    unis = {t: universe(M, cal.get_loc(t)) for t in dates}
    names = sorted(set().union(*unis.values()))
    tapes = {}
    for n, s in enumerate(names):
        x = M["level"][s].dropna()
        if len(x) < 300:
            continue
        a = AX.axes_of(pd.DataFrame({k: x for k in ("open", "high", "low", "close")}))
        a["prk"] = prk_short(a["sig"])
        tapes[s] = a[[SRC[k] for k in TAPES]].rename(columns={v: k for k, v in SRC.items()})
        if n % 100 == 0:
            print(f"  tapes {n}/{len(names)}", flush=True)
    e = cal.searchsorted(ED.END, side="right") - 1
    C = M["carry"]
    rows = []
    for t in dates:
        i = cal.get_loc(t)
        b = i + 1
        for s in unis[t]:
            r = {"date": t, "sym": s}
            tp = tapes.get(s)
            for k in TAPES:
                r[k] = float(tp[k].loc[:t].iloc[-1]) if tp is not None and len(tp[k].loc[:t]) else np.nan
            for h in HOR:
                r[f"R{h}"] = float(C[s].iloc[b + h] / C[s].iloc[b] - 1) if b + h <= e else np.nan
            r["REND"] = float(C[s].iloc[e] / C[s].iloc[b] - 1)
            rows.append(r)
    df = pd.DataFrame(rows)
    out = dict(panel=df, dates=dates)
    pickle.dump(out, open(DATA, "wb"))
    print(f"built: {len(dates)} dates, {len(names)} stocks, {len(df)} stock-dates; all four tapes on "
          f"{int(df[list(TAPES)].notna().all(axis=1).sum())}; R252 realised on "
          f"{df.groupby('date')['R252'].count().gt(0).sum()} dates")
    return out


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=list(TAPES)).copy()
    g = df.groupby("date")
    for k in TAPES:
        df["p" + k] = g[k].rank(pct=True)
        df["t" + k] = np.minimum((df["p" + k] * 3).apply(np.ceil) - 1, 2).astype(int)
    df["cell"] = df["tLAD"] * 27 + df["tT"] * 9 + df["tRMOM"] * 3 + df["tPRK"]
    for y in [f"R{h}" for h in HOR] + ["REND"]:
        df["q" + y] = g[y].rank(pct=True)
    return df


# ══ THE DESCRIPTIVE ANALYSIS ══════════════════════════════════════════════════════════════════════════════════════════
def profile_table(df: pd.DataFrame, y: str) -> pd.DataFrame:
    d = df.dropna(subset=["q" + y]).copy()
    d["dec"] = 10 - np.minimum((d["q" + y] * 10).apply(np.ceil), 10).astype(int) + 1
    return d.groupby("dec")[["p" + k for k in TAPES]].mean().rename(columns=lambda c: c[1:])


def cell_table(df: pd.DataFrame, y: str) -> pd.DataFrame:
    d = df.dropna(subset=["q" + y])
    return d.groupby("cell")["q" + y].agg(["mean", "count"])


def cell_name(c: int) -> str:
    lab = "LMH"
    return " ".join(f"{k}{lab[(c // m) % 3]}" for k, m in zip(TAPES, (27, 9, 3, 1)))


# ══ THE DYNAMIC STYLES ════════════════════════════════════════════════════════════════════════════════════════════════
def learn(tr: pd.DataFrame) -> dict:
    q = tr["qR252"]
    top, bot = tr[q > 0.8], tr[q <= 0.2]
    prof = {}
    for k in TAPES:
        a = top["t" + k].value_counts().reindex(range(3), fill_value=0) + 1
        b = bot["t" + k].value_counts().reindex(range(3), fill_value=0) + 1
        prof[k] = np.log(a / a.sum()) - np.log(b / b.sum())
    cs = tr.groupby("cell")["qR252"].agg(["sum", "count"])
    cell = (cs["sum"] + SHRINK * 0.5) / (cs["count"] + SHRINK)
    add = {k: tr.groupby("t" + k)["qR252"].mean().reindex(range(3)).fillna(0.5) - 0.5 for k in TAPES}
    return dict(prof=prof, cell=cell, add=add)


def scores(L: dict, te: pd.DataFrame) -> dict:
    return {
        "PROFILE": sum(L["prof"][k].reindex(te["t" + k]).to_numpy() for k in TAPES),
        "CELL": L["cell"].reindex(te["cell"]).fillna(0.5).to_numpy(),
        "ADD": sum(L["add"][k].reindex(te["t" + k]).to_numpy() for k in TAPES),
    }


def book(score: pd.Series) -> pd.Series:
    w = WH.zscore(score).clip(lower=0)
    w = w[w > 0].sort_values(ascending=False, kind="stable").head(N_POS)
    if w.empty:
        return w
    return pd.Series(nco._apply_cap((w / w.sum()).to_numpy(), CAP), w.index)


def walk(df: pd.DataFrame, cal: pd.DatetimeIndex) -> tuple[dict, dict, dict]:
    """Per live date the three learnt scores (Series over the date's stocks), and the learnt profile at each date."""
    pos = {t: cal.get_loc(t) for t in df["date"].unique()}
    out, profs = {}, {}
    for t in sorted(pos):
        ripe = [s for s in pos if pos[s] + 1 + LABEL_H <= pos[t]]
        if len(ripe) < MIN_DATES:
            continue
        L = learn(df[df["date"].isin(ripe)].dropna(subset=["qR252"]))
        te = df[df["date"] == t]
        sc = scores(L, te)
        out[t] = {k: pd.Series(v, index=te["sym"].to_numpy()) for k, v in sc.items()}
        profs[t] = L
    return out, profs, pos


def rank_ic(df: pd.DataFrame, S: dict, k: str) -> pd.Series:
    v = {}
    for t, sc in S.items():
        d = df[df["date"] == t].set_index("sym")["qR252"].dropna()
        if len(d) > 20:
            v[t] = spearmanr(sc[k].reindex(d.index), d)[0]
    return pd.Series(v)


# ══ THE PURCHASES ═════════════════════════════════════════════════════════════════════════════════════════════════════
def purchases(df: pd.DataFrame, S: dict, M: dict, drop=(), permute: bool = False) -> dict:
    W3.N_UNI, W3.N_POS = N_UNI, N_POS
    cal = M["level"].index
    e = cal.searchsorted(ED.END, side="right") - 1
    end_lv = M["carry"].iloc[e]
    if permute:
        rng = np.random.default_rng(7)
        end_lv = pd.Series(rng.permutation(end_lv.to_numpy()), index=end_lv.index)
    Mv = dict(M, value=M["value"].drop(columns=[c for c in drop if c in M["value"].columns])) if drop else M
    net = ED.AMOUNT * (1 - ED.COST_BP / 1e4)
    rows = []
    for t in sorted(S):
        i = cal.get_loc(t)
        W = W3.books_at(Mv, i)[0]
        W = {k: W[k] for k in ("EW", "ERC", "HRP")}
        te = df[(df["date"] == t) & ~df["sym"].isin(drop)].set_index("sym")
        W["REVERSAL"] = A2.minus_t_book(te["T"])
        for k in STYLES:
            W[k] = book(S[t][k].reindex(te.index))
        buy = M["carry"].iloc[i + 1]
        row = {"date": t, "tau": (cal[i + 1] - W3.START).days / 365.25}
        for k, w in W.items():
            row[k] = float((net * w / buy[w.index] * end_lv[w.index]).sum())
        rows.append(row)
    P = pd.DataFrame(rows).set_index("date")
    tau_end = (cal[e] - W3.START).days / 365.25
    res = {}
    for k in BASES + STYLES:
        res[k] = ED.xirr(np.r_[P["tau"].to_numpy(), tau_end], np.r_[-np.full(len(P), ED.AMOUNT), P[k].sum()]) * 100
    best = P[list(BASES)].max(axis=1)
    verdict = {}
    for k in STYLES:
        m = (P[k] - best) / net * 100
        verdict[k] = dict(ahead=float((m > 0).mean()), margin=float(m.mean()), median=float(m.median()),
                          passed=bool((m > 0).mean() >= 0.5 and m.mean() > 0 and res[k] > max(res[b] for b in BASES)))
    return dict(n=len(P), xirr=res, verdict=verdict, P=P)


# ══ REPORT ════════════════════════════════════════════════════════════════════════════════════════════════════════════
def describe(df: pd.DataFrame) -> dict:
    out = {}
    for y in ("R252", "REND"):
        print(f"\nA · RANK PROFILE — return decile ({y}; 1 best) × mean tape percentile on the trigger day")
        tab = profile_table(df, y)
        out[f"A_{y}"] = tab
        print(tab.round(3).to_string())
        for a, b in ERAS:
            d = df[(df["date"].dt.year >= a) & (df["date"].dt.year <= b)]
            tb = profile_table(d, y)
            if len(tb) == 10:
                print(f"   {a}-{b}: decile 1 − decile 10 ·  " + " · ".join(
                    f"{k} {tb.loc[1, k] - tb.loc[10, k]:+.3f}" for k in TAPES))
    for y in ("R252", "REND"):
        c = cell_table(df, y)
        c = c[c["count"] >= 60].sort_values("mean", ascending=False)
        out[f"B_{y}"] = c
        print(f"\nB · CELLS ({y}) — best ten and worst ten of {len(c)} conditions with ≥ 60 stock-dates")
        for tag, part in (("best", c.head(10)), ("worst", c.tail(10))):
            for cell, r in part.iterrows():
                print(f"   {tag:5s} {cell_name(int(cell))}   rank {r['mean']:.3f}  n {int(r['count'])}")
        em = []
        for a, b in ERAS:
            d = df[(df["date"].dt.year >= a) & (df["date"].dt.year <= b)]
            em.append(cell_table(d, y)["mean"])
        E = pd.concat(em, axis=1, keys=range(3)).dropna()
        print("   cell order repeated across eras (Spearman): "
              f"17-19 vs 20-22 {spearmanr(E[0], E[1])[0]:+.2f} · 20-22 vs 23-26 {spearmanr(E[1], E[2])[0]:+.2f}"
              f" · 17-19 vs 23-26 {spearmanr(E[0], E[2])[0]:+.2f}  ({len(E)} cells)")
    return out


def show_profile(L: dict, when) -> None:
    print(f"\nTHE PROFILE LEARNT AT {when:%Y-%m-%d} — log P(tercile | top fifth) − log P(tercile | bottom fifth)")
    for k in TAPES:
        v = L["prof"][k]
        print(f"   {k:5s} low {v.iloc[0]:+.3f} · mid {v.iloc[1]:+.3f} · high {v.iloc[2]:+.3f}")


def line(name: str, R: dict) -> str:
    x = R["xirr"]
    s = f"{name:4s} n {R['n']:3d} · XIRR " + " ".join(f"{k} {x[k]:.2f}" for k in BASES + STYLES)
    for k in STYLES:
        v = R["verdict"][k]
        s += (f"\n       {k:8s} ahead of the best of four {v['ahead']:4.0%} · mean {v['margin']:+6.1f} · median "
              f"{v['median']:+6.1f} → {'pass' if v['passed'] else 'fail'}")
    return s


def program(df: pd.DataFrame, M: dict, synthetic: bool) -> dict:
    cal = M["level"].index
    S, profs, _ = walk(df, cal)
    print(f"\nDYNAMIC: live on {len(S)} of {df['date'].nunique()} dates, from {min(S):%Y-%m-%d}")
    out = {"live": len(S)}
    for k in STYLES:
        ic = rank_ic(df, S, k)
        m, t, _ = ED.newey_west_t(ic.to_numpy(), 12) if len(ic) > 3 else (np.nan, np.nan, None)
        out[f"IC_{k}"] = (m, t, len(ic))
        print(f"   252-session rank IC {k:8s} {m:+.3f} (NW t {t:.2f}, {len(ic)} dates, "
              f"{float((ic > 0).mean()):.0%} > 0)")
    last = max(profs)
    show_profile(profs[last], last)
    out["profile_last"] = profs[last]["prof"]
    out["S"] = purchases(df, S, M, permute=synthetic)
    print(line("S", out["S"]), flush=True)
    if not synthetic:
        out["S-5"] = purchases(df, S, M, drop=A2.FIVE)
        print(line("S-5", out["S-5"]), flush=True)
        out["winner"] = bool(out["S"]["verdict"]["PROFILE"]["passed"] and out["S-5"]["verdict"]["PROFILE"]["passed"])
        print("WINNER (PROFILE in S and S−5):", out["winner"])
    return out


def synthetic() -> None:
    B = pickle.load(open(DATA, "rb"))
    df = prepare(B["panel"])
    M = C3.matrices_ca()
    rng = np.random.default_rng(11)
    for tag in ("shuffled", "planted"):
        d = df.copy()
        for y in [f"R{h}" for h in HOR] + ["REND"]:
            if tag == "shuffled":
                d["q" + y] = d.groupby("date")["q" + y].transform(
                    lambda v: pd.Series(rng.permutation(v.to_numpy()), index=v.index))
            else:
                sig = -d["pT"] + d["pPRK"] + rng.normal(0, 0.3, len(d))
                d["q" + y] = d.assign(s=sig).groupby("date")["s"].rank(pct=True).where(d["q" + y].notna())
        print(f"\n════ SYNTHETIC: {tag} ════")
        program(d, M, synthetic=True)


def run() -> None:
    if os.path.exists(RUN):
        raise SystemExit("the real run has been done")
    B = pickle.load(open(DATA, "rb"))
    df = prepare(B["panel"])
    print(f"{df['date'].nunique()} dates · {len(df)} stock-dates with all four tapes")
    out = describe(df)
    M = C3.matrices_ca()
    out.update(program(df, M, synthetic=False))
    pickle.dump(out, open(RUN, "wb"))


def tails() -> None:
    df = prepare(pickle.load(open(DATA, "rb"))["panel"])
    for y in ("R252", "REND"):
        g = df.dropna(subset=[y]).groupby("tT")
        print(f"{y} by T tercile (0 low)")
        print(pd.DataFrame({"mean": g[y].mean(), "median": g[y].median(), "rank": g["q" + y].mean(),
                            "top10": g["q" + y].apply(lambda v: (v > 0.9).mean()),
                            "bottom10": g["q" + y].apply(lambda v: (v <= 0.1).mean())}).round(3).to_string())


if __name__ == "__main__":
    {"build": build, "synthetic": synthetic, "run": run, "tails": tails}[sys.argv[1]]()

"""
research/washout_hunt.py — a style for the washout buys: 32 contrarian weightings, chosen on 2016-20, judged on 2021-26.

THE QUESTION (owner, 2026-12-24): "Okay if we are to explore on this direction and identify a style that beats current
ones, go all exhaustive on loop Sherlock" — the direction being research/trend_weight_deploy.py's finding: on a
Vyapti washout the sleeves trending least recovered most (trend's rank IC against the return to END −0.16), so a
trend tilt lost to EW, ERC and HRP. The reverse — lean into what fell — is the hypothesis here.

WHAT IS ALREADY SEEN. That −0.16 was measured on every AD tranche 2016-26, after the run, so the trend tape's sign is
known for the holdout years too. Every other signal below is unseen on these tranches. The time split is what makes
the choice honest for them; for T it is weaker, and that is said again in the result.

PRE-REGISTRATION (written and committed before the real run; the run happens once)
═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
1 · BOOK, TRIGGERS, PROGRAM, BASELINES — research/trend_weight_deploy.py §1, unchanged (AD 99, RB 73, CB 94
    tranches; EW, ERC, HRP from etf_breadth_weights.pkl).

2 · EIGHT SIGNALS at the trigger close, each signed so HIGHER = MORE REBOUND EXPECTED:
        −T        Anumaan's trend tape (trend_weight_deploy.trend_tape), reversed
        −DD       the close against its 252-session high, reversed (deeper drawdown higher)
        −R21      the 21-session return, reversed (short-term reversal)
        −R63      the 63-session return, reversed
        −D200     log(close ÷ its 200-session mean), reversed
        +VOL      63-session daily volatility (riskier sleeves rebound harder)
        +BETA     252-session beta of daily log returns to Nifty 50
        COMBO     the equal-weight mean of the seven z-scores above
    Each a cross-sectional z-score clipped at ±2 (a sleeve without a value: z = 0).

3 · FOUR FORMS per signal (32 candidates), all under the app's 10 % cap (nco._apply_cap):
        POS   w ∝ max(z, 0) — only the sleeves on the rebound side
        RANK  w ∝ rank(z) (1 … n) — every sleeve, linear in rank
        T.5   ERC's book × exp(0.5·z), renormalised — ERC tilted
        T1    ERC's book × exp(1.0·z)

4 · THE CHOICE — on DISCOVERY tranches only (trigger session before 2021-01-01; AD 47, RB 33, CB 44, every one with
    504 sessions held). For each candidate and trigger, each tranche's 504-session return minus the best of EW / ERC /
    HRP's same tranche. Score = the mean margin pooled over the three triggers' discovery tranches. Eligible: ahead of
    the best on ≥ half the pooled tranches. The candidate chosen is the eligible one with the highest score (none
    eligible: the highest score, and discovery is recorded as failed).

5 · THE VERDICT — on HOLDOUT tranches (trigger session 2021-01-01 onward), for the chosen candidate, per trigger:
        H1  held 252 sessions (tranches through 2025-12): ahead of the best of three on ≥ half, mean margin > 0;
        H2  held to END: the same;
        H3  the whole program (all tranches): XIRR above EW, ERC and HRP.
    WINNER = H1-H3 on all three triggers. Every candidate's holdout row is reported beside it and decides nothing.

PRE-STATED EXPECTATION. Contrarian tilts should lead in discovery (2016-20 includes the 2020 crash and rebound). The
holdout's 2023-26 tranches recovered with US equity and gold leading (the trend tilt held those and lost anyway), so
a holdout pass is unlikely but possible.

RESULT (run 2026-12-24, once; recorded after it)
═══════════════════════════════════════════════════
NO WINNER, and discovery failed: none of the 32 was ahead of the best of EW / ERC / HRP on half the 2016-20 tranches
held 504 sessions (best share 47%, −D200/POS; best score −0.98 pts, −D200/T.5, chosen by the rule and failed on the
holdout: 33-38% ahead at 252 sessions).
    Discovery had 114 tranches with 504 sessions held, not the 124 written in §4 (ten 2020 tranches end after END).

WHAT THE TABLES SHOW (read after the run, decides nothing). The weightings that lose at one and two years win held to
the end. +VOL/POS: in 2016-20 ahead of the best on 25% of tranches at 252 sessions and 32% at 504, but on 76% held to
END (+26.0 pts); in 2021-26 ahead on 68-69% at 252 and 56-58% to END; whole-program XIRR above the best on every
trigger (+1.29 to +1.40). −DD/POS: 63% held to END in 2016-20, XIRR +1.23 to +1.28. 28 of the 32 have a whole-program
XIRR above the best baseline. Chosen after seeing this, they go to round two (research/washout_hunt2.py).

Run:   python research/washout_hunt.py synthetic | run | report
"""
from __future__ import annotations

import os
import pickle
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import etf_breadth_deploy as ED                    # noqa: E402
import nco                                         # noqa: E402
import trend_weight_deploy as TW                   # noqa: E402

BASES = ("EW", "ERC", "HRP")
SIGNALS = ("-T", "-DD", "-R21", "-R63", "-D200", "+VOL", "+BETA", "COMBO")
FORMS = ("POS", "RANK", "T.5", "T1")
CANDS = tuple(f"{s}/{f}" for s in SIGNALS for f in FORMS)
SPLIT = pd.Timestamp("2021-01-01")
CAP = 0.10
RUN = os.path.join(HERE, "washout_hunt_run{}.pkl")


def zscore(s: pd.Series) -> pd.Series:
    s = s.astype(float)
    sd = s.std()
    z = (s - s.mean()) / sd if sd and np.isfinite(sd) and sd > 0 else s * 0.0
    return z.clip(-2, 2).fillna(0.0)


def signal_panels(px: pd.DataFrame, n50: pd.Series) -> dict:
    lp = np.log(px.ffill(limit=5))
    r = lp.diff()
    m = np.log(n50.reindex(px.index).ffill()).diff()
    beta = r.rolling(252, min_periods=200).cov(m).div(m.rolling(252, min_periods=200).var(), axis=0)
    return {"-T": -TW.trend_tape(px),
            "-DD": -(px / px.rolling(252, min_periods=200).max() - 1),
            "-R21": -(lp - lp.shift(21)),
            "-R63": -(lp - lp.shift(63)),
            "-D200": -(lp - np.log(px.rolling(200, min_periods=180).mean())),
            "+VOL": r.rolling(63, min_periods=50).std(),
            "+BETA": beta}


def capped(w: pd.Series) -> pd.Series:
    w = w[w > 0]
    return pd.Series(nco._apply_cap((w / w.sum()).to_numpy(), CAP), w.index)


def candidate_books(P: dict, erc: pd.DataFrame, days, cols) -> dict:
    W = {k: [] for k in CANDS}
    for d in days:
        Z = {s: zscore(P[s].loc[d]) for s in SIGNALS[:-1]}
        Z["COMBO"] = zscore(pd.DataFrame(Z).mean(axis=1))
        e = erc.loc[d].reindex(cols).fillna(0.0)
        for s in SIGNALS:
            z = Z[s].reindex(cols).fillna(0.0)
            pos = z.clip(lower=0)
            forms = {"POS": pos if pos.sum() > 0 else e,
                     "RANK": z.rank(method="average"),
                     "T.5": e * np.exp(0.5 * z),
                     "T1": e * np.exp(1.0 * z)}
            for f, w in forms.items():
                W[f"{s}/{f}"].append(capped(w).reindex(cols).fillna(0.0))
    return {k: pd.DataFrame(v, index=days) for k, v in W.items()}


def tranche_table(S, k: str) -> pd.DataFrame:
    idx = np.flatnonzero(S.flags)
    net = ED.AMOUNT * (1 - ED.COST_BP / 1e4)
    return pd.DataFrame({"h252": S.R[k][idx, ED.HORIZONS.index(252)], "h504": S.R[k][idx, ED.HORIZONS.index(504)],
                         "end": S.G[k][idx] / net - 1.0}, index=S.sess[idx])


def run(synthetic: bool) -> None:
    path = RUN.format("_synthetic" if synthetic else "")
    if not synthetic and os.path.exists(path):
        raise SystemExit("the real run has been done; report from its file")
    D = pickle.load(open(ED.DATA, "rb"))
    if synthetic:
        D = ED.synthetic(D)
    Wb = pickle.load(open(ED.WEIGHTS, "rb"))["W"]
    days = Wb["EW"].index
    px = D["px"]
    P = signal_panels(px, D["bench"]["NIFTY50"])
    # Candidate books are needed only on trigger sessions; every other session carries EW (never bought).
    trig = set()
    for tr in ED.TRIGGERS:
        a = D["ad"][ED.TRIGGERS[tr]["col"]].reindex(days)
        b = a < ED.TRIGGERS[tr]["threshold"]
        f = b & (b.astype(int).groupby(pd.PeriodIndex(days, freq="M")).cumsum() == 1)
        trig |= set(days[f.to_numpy()])
    tdays = pd.DatetimeIndex(sorted(trig))
    C = candidate_books(P, Wb["ERC"], tdays, px.columns)
    W = {k: Wb[k] for k in BASES}
    for k, v in C.items():
        full = Wb["EW"].copy()
        full.loc[tdays] = v.to_numpy()
        W[k] = full
    ED.STYLES = BASES + CANDS
    out = {}
    for tr in ED.TRIGGERS:
        S = ED.Setup(D, W, trigger=tr)
        tabs = {k: tranche_table(S, k) for k in BASES + CANDS}
        xirr = {k: S.program_xirr(S.flags, S.G[k]) * 100 for k in BASES + CANDS}
        out[tr] = dict(tabs=tabs, xirr=xirr)
    res = decide(out)
    pickle.dump(dict(out=out, res=res), open(path, "wb"))
    report(out, res)


def margins(out: dict, tr: str, k: str, col: str, mask) -> tuple:
    tabs = out[tr]["tabs"]
    best = pd.concat([tabs[b][col] for b in BASES], axis=1).max(axis=1)
    d = (tabs[k][col] - best)[mask(tabs[k].index)].dropna()
    return d


def decide(out: dict) -> dict:
    disc = (lambda ix: ix < SPLIT)
    hold = (lambda ix: ix >= SPLIT)
    score = {}
    for k in CANDS:
        d = pd.concat([margins(out, tr, k, "h504", disc) for tr in out])
        score[k] = dict(score=float(d.mean() * 100), ahead=float((d > 0).mean()), n=int(len(d)))
    elig = [k for k in CANDS if score[k]["ahead"] >= 0.5]
    pool = elig or list(CANDS)
    chosen = max(pool, key=lambda k: score[k]["score"])
    hold_rows = {}
    for k in CANDS:
        row = {}
        for tr in out:
            h1 = margins(out, tr, k, "h252", hold)
            h2 = margins(out, tr, k, "end", hold)
            bx = max(out[tr]["xirr"][b] for b in BASES)
            row[tr] = dict(a252=float((h1 > 0).mean()), m252=float(h1.mean() * 100),
                           aend=float((h2 > 0).mean()), mend=float(h2.mean() * 100),
                           xirr=out[tr]["xirr"][k], best_xirr=bx, n252=int(len(h1)), nend=int(len(h2)))
            r = row[tr]
            r["pass"] = bool(r["a252"] >= 0.5 and r["m252"] > 0 and r["aend"] >= 0.5 and r["mend"] > 0
                             and r["xirr"] > bx)
        hold_rows[k] = row
    return dict(score=score, eligible=elig, chosen=chosen, discovery_failed=not elig, hold=hold_rows,
                winner=all(hold_rows[chosen][tr]["pass"] for tr in out))


def report(out: dict, res: dict) -> None:
    print("DISCOVERY (before 2021): 504-session margin over the best of EW/ERC/HRP, pooled over the three triggers")
    for k in sorted(CANDS, key=lambda k: -res["score"][k]["score"]):
        s = res["score"][k]
        h = res["hold"][k]
        hs = "  ".join(f"{tr.upper()} {h[tr]['a252']:4.0%}/{h[tr]['m252']:+5.1f} {h[tr]['aend']:4.0%}/"
                       f"{h[tr]['mend']:+5.1f} x{h[tr]['xirr'] - h[tr]['best_xirr']:+5.2f}" for tr in h)
        print(f"  {k:12s} disc {s['score']:+6.2f} pts ahead {s['ahead']:4.0%} (n {s['n']})  | holdout {hs}")
    print(f"\nbase XIRR: " + "  ".join(f"{tr.upper()} " + " ".join(f"{b} {out[tr]['xirr'][b]:.2f}" for b in BASES)
                                     for tr in out))
    c = res["chosen"]
    print(f"\nCHOSEN {c} (discovery {'FAILED' if res['discovery_failed'] else 'passed'};"
          f" {len(res['eligible'])} of {len(CANDS)} eligible)")
    for tr, r in res["hold"][c].items():
        print(f"  {tr.upper()} holdout: 252d ahead {r['a252']:.0%} margin {r['m252']:+.2f} (n {r['n252']}) · END ahead"
              f" {r['aend']:.0%} margin {r['mend']:+.2f} (n {r['nend']}) · XIRR {r['xirr']:.2f} vs best"
              f" {r['best_xirr']:.2f} → {'pass' if r['pass'] else 'fail'}")
    print("VERDICT:", "WINNER" if res["winner"] else "no winner")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "report":
        R = pickle.load(open(RUN.format(""), "rb"))
        report(R["out"], R["res"])
    else:
        run(cmd == "synthetic")

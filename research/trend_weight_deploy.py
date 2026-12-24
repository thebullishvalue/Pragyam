"""
research/trend_weight_deploy.py — Vyapti's breadth washouts buy the ETF book weighted by Anumaan's trend tape.

THE QUESTION (owner, 2026-12-24): "Test this for me, the buy triggers happen as per vyapti triggers as done earlier,
and we use trend tape from anumaan.pine, weight applied to ETFs as each ETFs trend value divided by total trend value
of the selected universe. Logically think of it for negative values, but test this idealogy."

PRE-REGISTRATION (written and committed before the real run; the run happens once)
═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
1 · BOOK, TRIGGERS AND PROGRAM — research/etf_breadth_deploy.py, unchanged: its 21-sleeve ETF index book to
    END = 2026-12-17; its three Vyapti lines on India Market · NSE ALL (A/D < 0.3, Relative Breadth < 0.42, Custom
    Breadth < 0.42); the first session below the line in each calendar month curates at its close, and ₹1,00,000 buys
    at the next close less 10 bp; every tranche held to END. AD 99 tranches, RB 73, CB 94. Its EW, ERC and HRP books
    (etf_breadth_weights.pkl, the app's 10 % cap) are the baselines.

2 · THE TREND TAPE — anumaan.pine's T (l. 367; research/pragyam_engine.py l. 33), per sleeve at the trigger close:
        T = mean over j ∈ {63, 126, 252} of log(Cₜ / Cₜ₋ⱼ) ÷ (σ̂ₜ · √j)
    σ̂ the script's risk forecast. The book holds closes only (the US and silver sleeves are converted to rupees), so
    σ̂ is fed close-to-close squared returns for every sleeve — the engine's own fallback when a bar has no range.
    Known before the run (no return looked at): every sleeve has T on every window session; on the trigger sessions a
    median 16 of 21 sleeves have T > 0, never none, fewer than 5 on 6 AD, 2 RB and 3 CB triggers.

3 · NEGATIVE VALUES. The literal rule wᵢ = Tᵢ ÷ ΣT is not a portfolio once any T is negative: a negative weight is a
    short sale (not available in an ETF book), and when positive and negative trends roughly cancel, ΣT nears zero and
    every weight explodes (ΣT = 0.01 with T = 1 gives a 100× position). Three readings, fixed here:
        TR+   wᵢ = max(Tᵢ, 0) ÷ Σ max(T, 0) — the owner's rule on the positive-trend sleeves; a falling sleeve gets
              nothing. Uncapped: the idea as stated.
        TR+C  TR+ under the app's 10 % cap (nco._apply_cap; with fewer than 10 positive sleeves the cap relaxes to
              1/n, as the app does).
        TRΔ   wᵢ ∝ Tᵢ − min T, 10 % cap — every sleeve kept and ranked by trend, the weakest at zero: negatives are
              underweighted, not dropped.

4 · THE BAR, per trigger and reading (9 programs; Holm over the 9 for the t-test):
    (a) XIRR above EW, ERC and HRP on the same trigger;
    (b) THE POINT-IN-TIME TEST: each tranche's value at END over its cost, against the best of the three baselines'
        same tranche — ahead from ≥ half the tranches and a positive mean margin; the same at 252 sessions held;
    (c) the daily time-weighted return of the holding minus that of the best baseline (by XIRR): Newey-West t (lag
        10), Holm-adjusted two-sided p ≤ 0.05.
    WINNER = (a) + (b) at END + (c). Reported, deciding nothing: multiple of money, the holding's max drawdown,
    volatility and Sharpe, XIRR by era of purchase (2016-19, 2020-22, 2023-26), the 252-session tranche test.

PRE-STATED EXPECTATION. Round five measured trend signals on this book (MOM12_1, TSMOM, HIGH52: T is a
volatility-scaled blend of the same 3-, 6- and 12-month moves) with a positive cross-sectional IC in 2012-18 that
turned negative in 2020-25. Bought on washouts and held, a trend tilt likely helps the older tranches and hurts the
recent ones.

RESULT (run 2026-12-24, once; recorded after it)
═══════════════════════════════════════════════════
NO WINNER. On every trigger all three readings trail EW, ERC and HRP on XIRR, and lose the point-in-time test badly.
                        XIRR (TR+ · TR+C · TRΔ)      best baseline     tranches ahead of the best, to END
        A/D < 0.3       14.12 · 14.25 · 14.31        ERC 14.95         21% · 23% · 17%   (margins −10 to −13 pts)
        RB < 0.42       14.00 · 13.95 · 14.16        ERC 14.90         26% · 27% · 21%
        CB < 0.42       14.02 · 14.01 · 14.20        ERC 14.93         22% · 22% · 17%
    Held 252 sessions, 35-46% of tranches ahead. Behind ERC in every era of purchase except TR+ on RB 2023-26 (12.00
    against 12.25 — still behind). Sharpe 0.98-1.03 against ERC's 1.09-1.12; max drawdown −31 to −33% against −30%.
    No t-statistic is positive (vs ERC: −0.25 to −0.71).

WHY (post hoc, decides nothing). On the A/D trigger sessions the trend tape's rank against each sleeve's return to END
averages −0.16 (by year of purchase: 2016 +0.10, 2017-24 −0.06 to −0.42, 2025 +0.35, 2026 −0.41). Bought at a breadth
washout and held for years, the sleeves that were trending least recovered most: TR+ held gold 11.7%, Nasdaq 8.0%,
S&P 7.7%, energy 5.3%, metal 4.7% on average, and cut FMCG, pharma, Midcap 50, PSU banks and realty — the last three
among the book's best from those dates (+163%, +182%, +158%). A washout is when trend and the later recovery point
opposite ways, so a trend tilt there buys what fell least and skips the rebound.

Run:   python research/trend_weight_deploy.py synthetic | run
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
import pragyam_engine as eng                       # noqa: E402

BASES = ("EW", "ERC", "HRP")
CANDS = ("TR+", "TR+C", "TRΔ")
RUN = os.path.join(HERE, "trend_weight_run{}.pkl")
CAP = 0.10


def trend_tape(px: pd.DataFrame) -> pd.DataFrame:
    out = {}
    for c in px.columns:
        s = px[c].dropna()
        r = eng.run(pd.DataFrame({k: s for k in ("open", "high", "low", "close")}), H=10)
        out[c] = pd.Series(np.asarray(r["T"], dtype=float), index=s.index)
    return pd.DataFrame(out).reindex(px.index)


def books(T: pd.DataFrame, days: pd.DatetimeIndex) -> dict:
    W = {k: [] for k in CANDS}
    for d in days:
        t = T.loc[d].astype(float)
        ok = t.notna()
        pos = t.where(ok, 0.0).clip(lower=0.0)
        a = pos / pos.sum() if pos.sum() > 0 else ok.astype(float) / ok.sum()
        W["TR+"].append(a)
        nz = a[a > 0]
        W["TR+C"].append(pd.Series(nco._apply_cap(nz.to_numpy(), CAP), nz.index).reindex(t.index).fillna(0.0))
        sh = (t - t[ok].min()).where(ok, 0.0)
        sh = sh[sh > 0]
        W["TRΔ"].append(pd.Series(nco._apply_cap((sh / sh.sum()).to_numpy(), CAP), sh.index)
                        .reindex(t.index).fillna(0.0))
    return {k: pd.DataFrame(v, index=days) for k, v in W.items()}


def holding_stats(S, k: str) -> dict:
    p = S.path(S.U[k], S.flags, S.P)
    r = p["ret"].dropna()
    twr = p["twr"]
    return dict(mdd=float((twr / twr.cummax() - 1).min() * 100), vol=float(r.std() * np.sqrt(252) * 100),
                sharpe=float(r.mean() / r.std() * np.sqrt(252)), ret=r)


def evaluate(D: dict, W: dict, trigger: str) -> dict:
    S = ED.Setup(D, W, trigger=trigger)
    f = S.flags
    idx = np.flatnonzero(f)
    net = ED.AMOUNT * (1 - ED.COST_BP / 1e4)
    res = {}
    for k in BASES + CANDS:
        h = holding_stats(S, k)
        eras = {}
        for name, a, b in ED.ERAS:
            m = f & (S.sess >= pd.Timestamp(a)) & (S.sess < pd.Timestamp(b))
            eras[name] = S.program_xirr(m, S.G[k]) * 100
        res[k] = dict(xirr=S.program_xirr(f, S.G[k]) * 100, multiple=float(S.G[k][idx].sum() / (ED.AMOUNT * len(idx))),
                      tr_end=S.G[k][idx] / net - 1.0, tr_252=S.R[k][idx, ED.HORIZONS.index(252)], eras=eras, **h)
    best = max(BASES, key=lambda k: res[k]["xirr"])
    for k in CANDS:
        r = res[k]
        be = np.max([res[b]["tr_end"] for b in BASES], axis=0)
        b2 = np.max([res[b]["tr_252"] for b in BASES], axis=0)
        ok2 = np.isfinite(b2) & np.isfinite(r["tr_252"])
        diff = (r["ret"] - res[best]["ret"]).dropna().to_numpy()
        mean, t, p = ED.newey_west_t(diff)
        r.update(ahead_end=float((r["tr_end"] > be).mean()), margin_end=float((r["tr_end"] - be).mean() * 100),
                 ahead_252=float((r["tr_252"][ok2] > b2[ok2]).mean()),
                 margin_252=float((r["tr_252"][ok2] - b2[ok2]).mean() * 100),
                 vs=best, t=t, p=p, n=int(len(idx)))
    return res


def run(synthetic: bool) -> None:
    path = RUN.format("_synthetic" if synthetic else "")
    if not synthetic and os.path.exists(path):
        raise SystemExit("the real run has been done; report from its file")
    D = pickle.load(open(ED.DATA, "rb"))
    if synthetic:
        D = ED.synthetic(D)
    Wb = pickle.load(open(ED.WEIGHTS, "rb"))["W"]
    days = Wb["EW"].index
    T = trend_tape(D["px"])
    W = {**{k: Wb[k] for k in BASES}, **books(T, days)}
    ED.STYLES = BASES + CANDS
    out = {tr: evaluate(D, W, tr) for tr in ED.TRIGGERS}
    ps = {(tr, k): out[tr][k]["p"] for tr in out for k in CANDS}
    adj = ED.holm(ps)
    for (tr, k), v in adj.items():
        out[tr][k]["p_holm"] = v
    for tr in out:
        for k in out[tr]:
            out[tr][k].pop("ret", None)
    pickle.dump(out, open(path, "wb"))
    report(out)


def report(out: dict) -> None:
    for tr, res in out.items():
        print(f"\n{ED.TRIGGERS[tr]['label']} · {res['TR+']['n']} tranches")
        print("  style   XIRR  multiple  MaxDD   vol  Sharpe   2016-19 2020-22 2023-26")
        for k, r in res.items():
            e = r["eras"]
            print(f"  {k:5s} {r['xirr']:6.2f}  {r['multiple']:6.3f}  {r['mdd']:6.1f}  {r['vol']:4.1f}"
                  f"  {r['sharpe']:5.2f}"
                  f"   {e['2016-19']:6.2f}  {e['2020-22']:6.2f}  {e['2023-26']:6.2f}")
        bx = max(res[b]["xirr"] for b in BASES)
        for k in CANDS:
            r = res[k]
            win = (r["xirr"] > bx and r["ahead_end"] >= 0.5 and r["margin_end"] > 0
                   and r["t"] > 0 and r["p_holm"] <= 0.05)
            print(f"  {k:5s} tranches ahead of best: to END {r['ahead_end']:4.0%} (margin {r['margin_end']:+6.2f} pts)"
                  f" · 252d {r['ahead_252']:4.0%} ({r['margin_252']:+5.2f}) · vs {r['vs']} t {r['t']:+.2f}"
                  f" p_holm {r['p_holm']:.3f} → {'WINNER' if win else '—'}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "report":
        report(pickle.load(open(RUN.format(""), "rb")))
    else:
        run(cmd == "synthetic")

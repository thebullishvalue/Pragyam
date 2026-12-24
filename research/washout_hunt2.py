"""
research/washout_hunt2.py — washout hunt, round two: the two contrarian weightings round one pointed to, judged on the
owner's real 30-fund book and against the loss of any single selloff.

WHY A ROUND TWO. Round one (research/washout_hunt.py) chose on 504-session margins and found nothing in 2016-20. Its
own tables, read after the run, show what the owner's test (each purchase held to the end) would have picked: two
weightings ahead of the best of EW / ERC / HRP on whole-program XIRR on all three triggers, and on most tranches held
to the end in BOTH halves —
                    XIRR over the best   tranches ahead, held to END: 2016-20      2021-26 (AD · RB · CB)
        +VOL/POS        +1.29 to +1.40              76% (+26.0 pts)            56% · 58% · 56%
        −DD/POS         +1.23 to +1.28              63% (+24.2 pts)            44% · 44% · 42%
    +VOL/POS: the sleeves with above-average 63-session volatility, weighted by how far above (10 % cap). −DD/POS: the
    sleeves deeper than average below their 252-session high, weighted by how far. Both are post hoc — chosen from
    tables already seen on every ETF-book tranche — so the ETF book can no longer test them. This round asks what it
    still can.

PRE-REGISTRATION (written and committed before the real run; the run happens once)
═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
1 · CANDIDATES — +VOL/POS and −DD/POS exactly as washout_hunt.py §2-3 defines them (z clipped ±2, POS form, 10 %
    cap), read on the eligible funds' prices.

2 · T1 · THE OWNER'S 30 FUNDS (research/style_hunt3_live.pkl, universe.ETF_UNIVERSE, Yahoo closes 2023-01 →
    2026-12-22). Different instruments from the index book (real funds, including defence, EV, power, CPSE, MNC,
    healthcare). The same three Vyapti triggers, first session below the line each calendar month, from 2024-01-01
    (a year of history first) to 2026-12-16; ₹1,00,000 at the next close less 10 bp; held to END = 2026-12-17.
    Baselines: the app's own EW, ERC and HRP (nco.compute_nco_portfolio, 30 positions, 10 % cap, its 252-session
    eligibility), as style_hunt3.live_books builds them; the candidates read the same eligible funds.
    PASS per trigger: ahead of the best of three on ≥ half the tranches held to END, mean margin > 0, and program XIRR
    above all three.
    LIMIT: these trigger dates (2024-26) lie inside round one's holdout, already seen on the index book; the funds and
    their weights are new.

3 · T2 · NO SINGLE SELLOFF CARRIES IT (index book, round one's programs). Drop every tranche of one selloff (the
    breadth study's episodes) at a time, from candidate and baselines alike; recompute each program's XIRR.
    PASS per trigger: the candidate's XIRR is above the best baseline's in every drop.

4 · WINNER = T1 and T2 passed on all three triggers. Two candidates, either may win; with two looks the bar is not
    loosened, and both are reported.

PRE-STATED EXPECTATION. 2024-26 on the live funds was HRP's period (it was the best of three from 79 % of style_hunt3's
live starts). A volatility tilt holds silver, metal, PSU banks, defence and realty; silver's 2025-26 run helps it,
the 2024-25 smallcap fall hurts. Uncertain.

RESULT (run 2026-12-24, once; recorded after it)
═══════════════════════════════════════════════════
NO WINNER. Robust on the index book it was chosen on; mixed on the owner's real funds.
T1 · LIVE 30 funds (AD 32, RB 25, CB 33 tranches, 2024-01 → 2026-12):
                        XIRR: EW · ERC · HRP · +VOL/POS · −DD/POS      +VOL/POS ahead / margin   −DD/POS
        A/D < 0.3       10.11 · 11.19 · 11.53 · 11.12 · 10.68          59% / −0.94 pts  fail     38% / −1.71  fail
        RB < 0.42        9.48 · 10.31 · 10.71 · 11.41 · 12.33          68% / +0.91      pass     36% / +2.38  fail
        CB < 0.42       10.11 · 10.98 · 11.34 · 11.20 · 12.06          64% / −0.50      fail     42% / +0.92  fail
    +VOL/POS was ahead of the best of three on most live purchases on every trigger, but behind on the average on
    A/D and CB: its losing tranches lost more than its winners won. −DD/POS lost on most purchases.
T2 · index book, any one selloff dropped: +VOL/POS stays 1.16 to 1.74 points of XIRR above the best baseline on every
    trigger, −DD/POS 0.99 to 1.76 — both pass. In-sample: this is where they were chosen.

VERDICT. +VOL/POS is the strongest lead of the series for washout buys: +1.4 %/yr of XIRR on the index book with no
single selloff responsible, and ahead on 59-68% of live purchases. It is not proven: chosen after seeing the index
book, and on the only fresh data it misses the bar on two of three triggers. The only clean test left is forward.

Run:   python research/washout_hunt2.py synthetic | run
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
import style_blends as sb                          # noqa: E402
import style_hunt3 as H3                           # noqa: E402
import washout_hunt as WH                          # noqa: E402

BASES = ("EW", "ERC", "HRP")
CANDS = ("+VOL/POS", "-DD/POS")
LIVE_START = pd.Timestamp("2024-01-01")
RUN = os.path.join(HERE, "washout_hunt2_run{}.pkl")


def pos_book(z: pd.Series) -> pd.Series:
    return WH.capped(WH.zscore(z).clip(lower=0))


def cand_from_prices(P: pd.DataFrame, elig: list) -> dict:
    """P: closes through the trigger session; elig: the funds the app would consider."""
    Q = P[elig].ffill(limit=5)
    r = np.log(Q).diff()
    vol = r.iloc[-63:].std()
    dd = -(Q.iloc[-1] / Q.iloc[-252:].max() - 1)
    return {"+VOL/POS": pos_book(vol), "-DD/POS": pos_book(dd)}


def triggers(D: dict, cal: pd.DatetimeIndex, tr: str, start, end) -> pd.DatetimeIndex:
    a = D["ad"][ED.TRIGGERS[tr]["col"]]
    a = a[(a.index >= start) & (a.index < end)]
    b = a < ED.TRIGGERS[tr]["threshold"]
    f = b & (b.astype(int).groupby(pd.PeriodIndex(a.index, freq="M")).cumsum() == 1)
    return a.index[f.to_numpy()]


def live_test(D: dict, px: pd.DataFrame) -> dict:
    px = px.loc[:ED.END]
    cal = px.index
    cols = np.array(px.columns)
    snaps = [(t, pd.DataFrame({"symbol": cols, "price": px.loc[t].to_numpy()})) for t in cal]
    net = ED.AMOUNT * (1 - ED.COST_BP / 1e4)
    end_p = px.ffill().iloc[-1]
    out = {}
    cache = {}
    for tr in ED.TRIGGERS:
        rows = []
        for t in triggers(D, cal, tr, LIVE_START, ED.END):
            i = cal.searchsorted(t, side="right") - 1          # the last live session at or before the trigger
            if i + 1 >= len(cal):
                continue
            if i not in cache:
                hist = snaps[max(0, i - sb.PANEL + 1): i + 1]
                prices = {s: float(p) for s, p in zip(cols, px.iloc[i]) if np.isfinite(p)}
                W = {}
                for k in BASES:
                    b = nco.compute_nco_portfolio(hist, prices, 2.5e6, H3.LIVE_POS, method=sb.METHOD[k],
                                                  max_pos_pct=H3.CAP)
                    w = pd.Series(b["weightage_pct"].to_numpy() / 100.0, index=b["symbol"].astype(str))
                    W[k] = (w / w.sum()).reindex(cols).fillna(0.0)
                R = nco.build_returns_matrix(hist, symbols=list(prices), lookback=252)
                W.update({k: v.reindex(cols).fillna(0.0) for k, v in cand_from_prices(px.iloc[: i + 1],
                                                                                      list(R.columns)).items()})
                cache[i] = W
            W = cache[i]
            buy = px.iloc[i + 1]
            row = {"date": cal[i], "tau": (cal[i + 1] - LIVE_START).days / 365.25}
            for k, w in W.items():
                ok = w[(w > 0) & buy.notna()]
                ok = ok / ok.sum()
                units = net * ok / buy[ok.index]
                row[k] = float((units * end_p[ok.index]).sum())
            rows.append(row)
        df = pd.DataFrame(rows).set_index("date")
        tau_end = (cal[-1] - LIVE_START).days / 365.25
        xirr = {k: ED.xirr(np.r_[df["tau"].to_numpy(), tau_end],
                           np.r_[-np.full(len(df), ED.AMOUNT), df[k].sum()]) * 100 for k in BASES + CANDS}
        best = df[list(BASES)].max(axis=1)
        res = {"n": len(df), "xirr": xirr}
        for k in CANDS:
            m = (df[k] - best) / net * 100
            res[k] = dict(ahead=float((m > 0).mean()), margin=float(m.mean()),
                          passed=bool((m > 0).mean() >= 0.5 and m.mean() > 0
                                      and xirr[k] > max(xirr[b] for b in BASES)))
        out[tr] = res
    return out


def jackknife(D: dict) -> dict:
    Wb = pickle.load(open(ED.WEIGHTS, "rb"))["W"]
    days = Wb["EW"].index
    px = D["px"]
    trig = sorted(set().union(*[set(triggers(D, days, tr, ED.WIN_START, ED.END)) for tr in ED.TRIGGERS]))
    W = {k: Wb[k] for k in BASES}
    books = {k: [] for k in CANDS}
    for t in trig:
        i = px.index.get_loc(t)
        elig = [c for c in px.columns if px[c].iloc[max(0, i - 251): i + 1].notna().mean() >= 0.95]
        for k, w in cand_from_prices(px.iloc[: i + 1], elig).items():
            books[k].append(w.reindex(px.columns).fillna(0.0))
    for k in CANDS:
        full = Wb["EW"].copy()
        full.loc[pd.DatetimeIndex(trig)] = pd.DataFrame(books[k], index=trig).to_numpy()
        W[k] = full
    ED.STYLES = BASES + CANDS
    out = {}
    for tr in ED.TRIGGERS:
        S = ED.Setup(D, W, trigger=tr)
        eps = sorted(set(S.episode[S.flags]))
        res = {"n_selloffs": len(eps), "full": {k: S.program_xirr(S.flags, S.G[k]) * 100 for k in BASES + CANDS}}
        for k in CANDS:
            gaps = []
            for e in eps:
                m = S.flags & (S.episode != e)
                x = {j: S.program_xirr(m, S.G[j]) * 100 for j in BASES + (k,)}
                gaps.append(x[k] - max(x[b] for b in BASES))
            res[k] = dict(min_gap=float(np.min(gaps)), max_gap=float(np.max(gaps)),
                          worst=eps[int(np.argmin(gaps))], passed=bool(np.min(gaps) > 0))
        out[tr] = res
    return out


def run(synthetic: bool) -> None:
    path = RUN.format("_synthetic" if synthetic else "")
    if not synthetic and os.path.exists(path):
        raise SystemExit("the real run has been done")
    D = pickle.load(open(ED.DATA, "rb"))
    live = pickle.load(open(H3.LIVE, "rb"))["px"]
    if synthetic:
        D = ED.synthetic(D)
        rng = np.random.default_rng(3)
        live = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, live.shape), 0)),
                            index=live.index, columns=live.columns).where(live.notna())
    out = dict(T1=live_test(D, live), T2=jackknife(D))
    out["winner"] = {k: all(out["T1"][tr][k]["passed"] and out["T2"][tr][k]["passed"] for tr in ED.TRIGGERS)
                     for k in CANDS}
    pickle.dump(out, open(path, "wb"))
    report(out)


def report(out: dict) -> None:
    print("T1 · LIVE 30 funds, triggers 2024-01 → 2026-12, held to 2026-12-17")
    for tr, r in out["T1"].items():
        x = r["xirr"]
        print(f"  {tr.upper()} {r['n']} tranches · XIRR " + " ".join(f"{k} {x[k]:.2f}" for k in BASES + CANDS))
        for k in CANDS:
            c = r[k]
            print(f"      {k:9s} ahead of best {c['ahead']:4.0%} margin {c['margin']:+6.2f} pts → "
                  f"{'pass' if c['passed'] else 'fail'}")
    print("T2 · index book, one selloff dropped at a time: candidate XIRR minus the best baseline's")
    for tr, r in out["T2"].items():
        full = " ".join(f"{k} {v:.2f}" for k, v in r["full"].items())
        print(f"  {tr.upper()} {r['n_selloffs']} selloffs · full {full}")
        for k in CANDS:
            c = r[k]
            print(f"      {k:9s} gap min {c['min_gap']:+.2f} max {c['max_gap']:+.2f} (worst drop: selloff {c['worst']})"
                  f" → {'pass' if c['passed'] else 'fail'}")
    print("WINNER:", {k: v for k, v in out["winner"].items()})


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "report":
        report(pickle.load(open(RUN.format(""), "rb")))
    else:
        run(cmd == "synthetic")

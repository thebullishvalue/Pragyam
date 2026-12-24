"""
research/washout_hunt3.py — washout hunt, round three: the volatility tilt on Indian STOCKS, point-in-time, delisted
companies included — data the lead has never been near.

WHY. Round two (research/washout_hunt2.py) left +VOL/POS as a lead chosen on the ETF index book and mixed on the
owner's 30 funds. Its idea — after a market-wide washout, the names that swing most rebound most, given time — is a
claim about the cross-section, so it should hold among stocks too. No stock cross-section has been looked at in this
series of washout studies: that makes this the first clean test.

PRE-REGISTRATION (written and committed before the real run; the run happens once)
═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
1 · DATA — Vyapti's bhavcopy archive (thebullishvalue/vyapti-data, merged in research/.cache/vyapti), every main-board
    share (ISIN INE…, series EQ or BE) as NSE recorded it, 2016-07-18 → 2026-12-18, delisted companies included.
    Keyed by SYMBOL (an ISIN changes at a face-value split; the symbol does not). Daily return = close ÷ previous
    close − 1. The archive's previous close is NOT adjusted for splits and bonuses, so a move beyond ±35 % is set to
    zero, Vyapti's own rule (bhavcopy.ACTION_MOVE): it removes corporate actions and, with them, the rare genuine
    one-day move that large (counted and reported for the names each style holds). Prices are a level chained from
    those returns (no dividends). A company that stops trading is held at its last level.

2 · UNIVERSE at each trigger close t — the 200 shares with the highest median traded value (close × volume) over
    the 252 sessions ending t, among those that traded on ≥ 95 % of them. Point-in-time.

3 · TRIGGERS AND PROGRAM — the three Vyapti lines of research/etf_breadth_deploy.py, first session below the line in
    each calendar month, from 2017-07-18 (a year of history first) to 2026-12-16; ₹1,00,000 at the next session's
    level less 10 bp; held to END = 2026-12-17.

4 · STYLES — 30 positions each, the app's 10 % cap:
        EW, ERC, HRP   nco.compute_nco_portfolio on the 200 (the app's own selection: weights over every eligible
                       name, top 30 by weight). The 200 are passed most liquid first, so Equal Weight's ties keep the
                       30 most liquid.
        +VOL/POS       63-session volatility z-scored across the 200 (clip ±2), w ∝ max(z, 0), top 30, cap.
        −DD/POS        depth below the 252-session high, the same way.

5 · THE BAR per trigger: each tranche's value at END over its cost, against the best of EW / ERC / HRP's same
    tranche — ahead on ≥ half, mean margin > 0 — and program XIRR above all three. WINNER = all three triggers.
    Reported, deciding nothing: tranches held 252 sessions; XIRR by era of purchase; the moves set aside.

PRE-STATED EXPECTATION. Volatile Indian stocks include the names that fell hardest and never came back (Yes Bank,
DHFL, Jet, Vakrangee); held to the end, they can sink a volatility tilt the way sleeves cannot. A pass here would be
real evidence; a fail would mean the ETF-book lead was about which sleeves, not about volatility.

RESULT (run 2026-12-24, once; recorded after it)
═══════════════════════════════════════════════════
PASSED THE BAR AS WRITTEN — and the checks run after it (research/washout_hunt3_checks.py) show most of the pass was
the ±35 % rule.
                XIRR: EW · ERC · HRP · +VOL/POS · −DD/POS      held to END, ahead of the best / mean margin
        A/D     11.57 · 9.33 · 9.79 · 15.75 · 17.32          +VOL 69% / +34.6   −DD 70% / +51.5
        RB      11.00 · 9.08 · 9.75 · 15.15 · 16.64          +VOL 72% / +34.7   −DD 71% / +51.1
        CB      11.43 · 9.23 · 9.89 · 15.10 · 16.87          +VOL 67% / +30.3   −DD 69% / +49.6
    Held 252 sessions both were behind (40-50% ahead, margins −6 to −10).
CHECKS (after the run). Of 1,732 moves beyond 35 %, only 548 are corporate-action ratios. Keeping the other 1,184 as
real returns: +VOL/POS falls to XIRR 11.3-12.0 (49-55% ahead, median −0.9 to +2.7) — the rule had erased the crash
days it holds most of. −DD/POS stays at 13.8-14.5 against EW's 9.9-10.3 (70-75% ahead, median +11 to +14). Bought
on every month's first session with no trigger, the same (−DD 14.18 against 10.28): the effect is not the washout.
Five names (CG Power, BEL, BHEL, MCX, Indian Bank) add about 36 of −DD's 99 points.

Run:   python research/washout_hunt3.py synthetic | run
"""
from __future__ import annotations

import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import etf_breadth_deploy as ED                    # noqa: E402
import nco                                         # noqa: E402
import style_blends as sb                          # noqa: E402
import washout_hunt as WH                          # noqa: E402

BASES = ("EW", "ERC", "HRP")
CANDS = ("+VOL/POS", "-DD/POS")
ALL = BASES + CANDS
ARCHIVE = os.path.join(HERE, ".cache", "vyapti", "nse_bhavcopy", "sessions_v2.parquet")
START = pd.Timestamp("2017-07-18")
N_UNI, N_POS, CAP, MOVE = 200, 30, 0.10, 0.35
RUN = os.path.join(HERE, "washout_hunt3_run{}.pkl")


def matrices(synthetic: bool) -> dict:
    d = pd.read_parquet(ARCHIVE)
    d = d[d["isin"].astype(str).str.startswith("INE")]
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values(["date", "symbol", "series"]).drop_duplicates(["date", "symbol"], keep="first")   # EQ before BE
    close = d.pivot(index="date", columns="symbol", values="close")
    prev = d.pivot(index="date", columns="symbol", values="prev_close").reindex_like(close)
    vol = d.pivot(index="date", columns="symbol", values="volume").reindex_like(close)
    ret = close / prev - 1
    big = ret.abs() > MOVE
    ret = ret.mask(big, 0.0)
    if synthetic:
        rng = np.random.default_rng(11)
        ret = pd.DataFrame(rng.normal(0.0004, 0.02, ret.shape), index=ret.index, columns=ret.columns).where(ret.notna())
    level = (1 + ret.fillna(0.0)).cumprod().where(close.notna())
    return dict(ret=ret, big=big, level=level, carry=level.ffill(), value=close * vol)


def trigger_days(D: dict, cal: pd.DatetimeIndex, tr: str) -> pd.DatetimeIndex:
    a = D["ad"][ED.TRIGGERS[tr]["col"]]
    a = a[(a.index >= START) & (a.index < ED.END)]
    b = a < ED.TRIGGERS[tr]["threshold"]
    f = b & (b.astype(int).groupby(pd.PeriodIndex(a.index, freq="M")).cumsum() == 1)
    return a.index[f.to_numpy()].intersection(cal)


def top_n(w: pd.Series) -> pd.Series:
    w = w[w > 0].sort_values(ascending=False, kind="stable").head(N_POS)
    return pd.Series(nco._apply_cap((w / w.sum()).to_numpy(), CAP), w.index)


def books_at(M: dict, i: int) -> dict:
    cal = M["level"].index
    win = slice(max(0, i - 251), i + 1)
    traded = M["level"].iloc[win].notna().mean()
    med = M["value"].iloc[win].median().where(traded >= 0.95).dropna()
    uni = list(med.sort_values(ascending=False, kind="stable").index[:N_UNI])
    lv = M["carry"][uni].iloc[max(0, i - sb.PANEL + 1): i + 1]
    hist = [(t, pd.DataFrame({"symbol": uni, "price": lv.loc[t].to_numpy()})) for t in lv.index]
    prices = {s: float(lv[s].iloc[-1]) for s in uni}
    W = {}
    for k in BASES:
        b = nco.compute_nco_portfolio(hist, prices, 2.5e6, N_POS, method=sb.METHOD[k], max_pos_pct=CAP)
        w = pd.Series(b["weightage_pct"].to_numpy() / 100.0, index=b["symbol"].astype(str))
        W[k] = w / w.sum()
    r = M["ret"][uni].iloc[max(0, i - 62): i + 1]
    W["+VOL/POS"] = top_n(WH.zscore(r.std()).clip(lower=0))
    c = M["carry"][uni].iloc[win]
    W["-DD/POS"] = top_n(WH.zscore(-(c.iloc[-1] / c.max() - 1)).clip(lower=0))
    return W, cal[i]


def run(synthetic: bool) -> None:
    path = RUN.format("_synthetic" if synthetic else "")
    if not synthetic and os.path.exists(path):
        raise SystemExit("the real run has been done")
    t0 = time.time()
    D = pickle.load(open(ED.DATA, "rb"))
    M = matrices(synthetic)
    cal = M["level"].index
    e = cal.searchsorted(ED.END, side="right") - 1
    end_lv = M["carry"].iloc[e]
    net = ED.AMOUNT * (1 - ED.COST_BP / 1e4)
    cache, out = {}, {}
    for tr in ED.TRIGGERS:
        rows = []
        for t in trigger_days(D, cal, tr):
            i = cal.get_loc(t)
            if i not in cache:
                cache[i] = books_at(M, i)[0]
            W = cache[i]
            buy = M["carry"].iloc[i + 1]
            h = min(i + 1 + 252, e)
            row = {"date": t, "tau": (cal[i + 1] - START).days / 365.25, "full252": i + 1 + 252 <= e}
            for k, w in W.items():
                units = net * w / buy[w.index]
                row[k] = float((units * end_lv[w.index]).sum())
                row[k + "@252"] = float((units * M["carry"].iloc[h][w.index]).sum())
                row[k + "#big"] = int(M["big"][w.index].iloc[i + 1: e + 1].sum().sum())
            rows.append(row)
        df = pd.DataFrame(rows).set_index("date")
        tau_end = (cal[e] - START).days / 365.25

        def xirr(k, m=None):
            x = df if m is None else df[m]
            return ED.xirr(np.r_[x["tau"].to_numpy(), tau_end], np.r_[-np.full(len(x), ED.AMOUNT), x[k].sum()]) * 100
        res = {"n": len(df), "xirr": {k: xirr(k) for k in ALL}, "big": {k: int(df[k + "#big"].sum()) for k in ALL},
               "eras": {name: {k: xirr(k, (df.index >= a) & (df.index < b)) for k in ALL}
                        for name, a, b in ED.ERAS}}
        best = df[list(BASES)].max(axis=1)
        b252 = df[[k + "@252" for k in BASES]].max(axis=1)
        for k in CANDS:
            m = (df[k] - best) / net * 100
            m2 = ((df[k + "@252"] - b252) / net * 100)[df["full252"]]
            res[k] = dict(ahead=float((m > 0).mean()), margin=float(m.mean()), ahead252=float((m2 > 0).mean()),
                          margin252=float(m2.mean()),
                          passed=bool((m > 0).mean() >= 0.5 and m.mean() > 0
                                      and res["xirr"][k] > max(res["xirr"][b] for b in BASES)))
        out[tr] = res
        print(f"{tr}: {len(df)} tranches, {time.time() - t0:.0f}s", flush=True)
    out["winner"] = {k: all(out[tr][k]["passed"] for tr in ED.TRIGGERS) for k in CANDS}
    out["sample"] = {str(cal[i].date()): {k: list(v.index) for k, v in W.items()} for i, W in list(cache.items())[-2:]}
    pickle.dump(out, open(path, "wb"))
    report(out)


def report(out: dict) -> None:
    for tr in ED.TRIGGERS:
        r = out[tr]
        print(f"\n{ED.TRIGGERS[tr]['label']} · {r['n']} tranches · XIRR "
              + " · ".join(f"{k} {r['xirr'][k]:.2f}" for k in ALL))
        for name, x in r["eras"].items():
            print(f"    {name}: " + " · ".join(f"{k} {x[k]:.2f}" for k in ALL))
        print("    moves set aside in held names: " + " · ".join(f"{k} {r['big'][k]}" for k in ALL))
        for k in CANDS:
            c = r[k]
            print(f"  {k:9s} to END ahead {c['ahead']:4.0%} margin {c['margin']:+7.2f} pts · 252d ahead"
                  f" {c['ahead252']:4.0%} margin {c['margin252']:+6.2f} → {'pass' if c['passed'] else 'fail'}")
    print("\nWINNER:", out["winner"])


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "report":
        report(pickle.load(open(RUN.format(""), "rb")))
    else:
        run(cmd == "synthetic")

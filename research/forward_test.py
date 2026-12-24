"""
research/forward_test.py — the forward test of the weak-trend washout rule on NSE stocks: every Vyapti washout from
here on, the four books recorded on the day, never edited, and scored as they age.

THE QUESTION (owner, 2026-12-24): "do a forward test" — of research/tape_atlas2.py's rule, the first candidate of the
series that beat EW, ERC and HRP without leaning on a handful of names (NSE stocks 2017-26: XIRR 15.34 against
10.34; 11.98 against 10.22 without its five largest winners), but whose evidence is all history. A forward test is
the one test no choice made here can have seen.

PRE-REGISTRATION (frozen 2026-12-24, before any forward date exists)
═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
1 · DATES — Vyapti's three lines on its whole-market universe (India Market · NSE ALL, bhavcopy.to_matrices
    shares only → indicators.compute_panel), as etf_breadth_deploy.py reads them: A/D < 0.3, Relative Breadth < 0.42,
    Custom Breadth < 0.42. In each calendar month the earliest of the three lines' first sessions below its line;
    only months from 2027-01 count (2026-12 had its washout before the freeze). One purchase a month at most.

2 · THE BOOKS, computed at the trigger close and written to research/forward_ledger.json on the day they are first
    computable (the purchase is the next session's close, so an entry is written once that session exists):
        −T     the 200 most liquid shares (median traded value over 252 sessions, traded on ≥ 95 % of them), z of
               minus Anumaan's trend tape T, w ∝ max(z, 0), top 30, the 10 % cap (tape_atlas2.minus_t_book).
        EW, ERC, HRP   the app's own (nco.compute_nco_portfolio, 30 positions, 10 % cap) on the same 200.
    Returns: washout_hunt3_checks' rule (a fall beyond 35 % set aside only at a bonus or split ratio). An entry
    already in the ledger is never changed; `record` only appends.

3 · THE VERDICT — read on 2028-12-31, and only if the ledger then holds at least 12 purchases (otherwise a year later,
    and so on): each purchase ₹1,00,000 at its buy close less 10 bp, valued at the latest close. −T PASSES if it is
    ahead of the best of EW / ERC / HRP on ≥ half the purchases, its mean margin is > 0, and its XIRR is above all
    three — tape_atlas2's bar. Readings before then are reported and decide nothing.

PRE-STATED EXPECTATION. On history −T led most in the two years after a crash (2020-22) and was level in 2017-19; two
years of forward data may land in either kind of period. A fail at the first reading would weigh heavily against it;
a pass would be the first out-of-sample evidence of the series.

Run:   python research/forward_test.py record      update the archive from NSE, append any new purchase
       python research/forward_test.py evaluate    score every purchase so far
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import etf_breadth_deploy as ED                    # noqa: E402
import tape_atlas2 as A2                           # noqa: E402
import washout_hunt3 as W3                         # noqa: E402
import washout_hunt3_checks as C3                  # noqa: E402

LEDGER = os.path.join(HERE, "forward_ledger.json")
FIRST_MONTH = pd.Period("2027-01", freq="M")
VERDICT_ON, MIN_ENTRIES = pd.Timestamp("2028-12-31"), 12
STYLES = ("EW", "ERC", "HRP", "-T")


def lines(today: dt.date) -> pd.DataFrame:
    bhav, ind = ED._vyapti()
    long = bhav.load_archive(dt.date(2016, 7, 8), today)        # fetches any missing session from NSE
    m = bhav.to_matrices(long, shares_only=True)
    return ind.compute_panel(m.index, m.returns)


def forward_dates(panel: pd.DataFrame) -> pd.DatetimeIndex:
    firsts = []
    for tr in ED.TRIGGERS.values():
        a = panel[tr["col"]]
        b = a < tr["threshold"]
        f = b & (b.astype(int).groupby(pd.PeriodIndex(a.index, freq="M")).cumsum() == 1)
        firsts.append(pd.Series(a.index[f.to_numpy()]))
    s = pd.concat(firsts)
    s = s.groupby(s.dt.to_period("M")).min()
    return pd.DatetimeIndex(sorted(s[s.index >= FIRST_MONTH]))


def load_ledger() -> list:
    return json.load(open(LEDGER)) if os.path.exists(LEDGER) else []


def record() -> None:
    panel = lines(dt.date.today())
    ledger = load_ledger()
    done = {e["trigger"] for e in ledger}
    M = C3.matrices_ca()
    cal = M["level"].index
    print(f"archive to {cal[-1]:%Y-%m-%d}; lines to {panel.index[-1]:%Y-%m-%d}")
    added = 0
    for t in forward_dates(panel):
        key = f"{t:%Y-%m-%d}"
        if key in done or t not in cal:
            continue
        i = cal.get_loc(t)
        if i + 1 >= len(cal):
            print(f"{key}: washout recorded by the lines; its purchase session has not closed yet")
            continue
        W3.N_UNI, W3.N_POS = 200, 30
        W = W3.books_at(M, i)[0]
        win = slice(max(0, i - 251), i + 1)
        med = M["value"].iloc[win].median().where(M["level"].iloc[win].notna().mean() >= 0.95).dropna()
        uni = list(med.sort_values(ascending=False, kind="stable").index[:200])
        W["-T"] = A2.minus_t_book(pd.Series({s: A2.t_at("S:" + s, M["level"][s], t) for s in uni}))
        below = [k for k, tr in ED.TRIGGERS.items() if panel.at[t, tr["col"]] < tr["threshold"]]
        entry = dict(trigger=key, buy=f"{cal[i + 1]:%Y-%m-%d}", lines_below=below,
                     readings={k: round(float(panel.at[t, tr["col"]]), 4) for k, tr in ED.TRIGGERS.items()},
                     books={k: {s: round(float(v), 6) for s, v in W[k].items()} for k in STYLES},
                     written=dt.datetime.now().isoformat(timespec="seconds"))
        ledger.append(entry)
        added += 1
        print(f"{key}: purchase {entry['buy']} recorded ({', '.join(below)} below the line)")
    if added:
        json.dump(ledger, open(LEDGER, "w"), indent=1)
    print(f"{added} new purchase(s); the ledger holds {len(ledger)}")


def evaluate() -> None:
    ledger = load_ledger()
    if not ledger:
        print("the ledger is empty: no washout since the freeze")
        return
    M = C3.matrices_ca()
    cal = M["level"].index
    now = M["carry"].iloc[-1]
    net = ED.AMOUNT * (1 - ED.COST_BP / 1e4)
    t0 = pd.Timestamp(ledger[0]["buy"])
    rows = []
    for e in ledger:
        b = pd.Timestamp(e["buy"])
        lv = M["carry"].loc[b]
        row = {"trigger": e["trigger"], "tau": (b - t0).days / 365.25}
        for k in STYLES:
            w = pd.Series(e["books"][k])
            row[k] = float((net * w / lv[w.index] * now[w.index]).sum())
        rows.append(row)
    df = pd.DataFrame(rows).set_index("trigger")
    tau = (cal[-1] - t0).days / 365.25
    x = {k: ED.xirr(np.r_[df["tau"].to_numpy(), tau], np.r_[-np.full(len(df), ED.AMOUNT), df[k].sum()]) * 100
         if tau >= 1.0 else np.nan for k in STYLES}          # annualised over less than a year means little
    m = (df["-T"] - df[["EW", "ERC", "HRP"]].max(axis=1)) / net * 100
    print(f"{len(df)} purchases, valued at {cal[-1]:%Y-%m-%d}")
    print((df[list(STYLES)] / net * 100 - 100).round(2).to_string())
    print("XIRR " + " · ".join(f"{k} {v:.2f}" for k, v in x.items()))
    print(f"−T ahead of the best of three on {float((m > 0).mean()):.0%}, mean margin {m.mean():+.2f} pts")
    due = cal[-1] >= VERDICT_ON and len(df) >= MIN_ENTRIES
    print("VERDICT DUE" if due else f"interim reading (decides nothing): verdict on {VERDICT_ON:%Y-%m-%d} with "
          f"≥ {MIN_ENTRIES} purchases")


if __name__ == "__main__":
    {"record": record, "evaluate": evaluate}[sys.argv[1] if len(sys.argv) > 1 else "evaluate"]()

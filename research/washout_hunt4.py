"""
research/washout_hunt4.py — round four: is −DD/POS on Indian stocks robust, or five lucky names?

WHERE ROUND THREE LEFT IT. research/washout_hunt3.py passed both weightings on NSE stocks, and its checks
(research/washout_hunt3_checks.py, after the run) took most of +VOL/POS's lead away: the ±35 % rule had erased real
crash days. With real crashes kept (a big fall set aside only when it is a bonus or split ratio), −DD/POS — the
stocks deepest below their 252-session high, weighted by how deep — stayed ahead of the best of EW / ERC / HRP on
70-75 % of washout purchases (median +11 to +14 pts held to the end, XIRR 14.5 against EW's 10.3), and as much
without any trigger (every month's first session: 64 %, XIRR 14.18 against 10.28). Five names (CG Power, BEL, BHEL,
MCX, Indian Bank) added about 36 of its 99 points. Everything here is on data already seen: this round tests
robustness, not novelty.

PRE-REGISTRATION (written and committed before the real run; the run happens once)
═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
1 · DATA — washout_hunt3_checks.matrices_ca: the bhavcopy archive by symbol, a fall beyond 35 % set aside only when
    it is a corporate-action ratio (1/k, k ∈ 1.25 … 20, within 3 %), every other move kept.
2 · PROGRAMS — −DD/POS against the app's EW, ERC and HRP (washout_hunt3 §4), ₹1,00,000 a purchase held to END:
        G   the A/D < 0.3 monthly trigger, on a grid: universe N ∈ {100, 200, 230} × positions {20, 30}.
        X   A/D trigger, N 200, 30 positions, with CG Power, BEL, BHEL, MCX and Indian Bank removed from every
            universe (all styles).
        M   no trigger — the first session of every month — N 200, 30 positions.
3 · THE BAR — in each program: ahead of the best of three on ≥ half the purchases held to END, mean margin > 0,
    XIRR above all three. ROBUST = G passes in ≥ 5 of its 6 cells, X passes, M passes, and in G's N 200 / 30 cell the
    XIRR of each era's purchases (2017-19, 2020-22, 2023-26) is above all three.
AMENDMENT (2026-12-24, after a first attempt crashed). The grid first had N 400: the app's ERC cannot weight 400
    names from 242 daily returns (its covariance is singular), and the run stopped there, nothing saved. Its first four
    cells (N 100 and 200) had printed and were seen: N 100 / 20 pass, 100 / 30 fail (47 %), 200 / 20 pass, 200 / 30
    pass. 400 is replaced by 230, the largest universe ERC can take; nothing else changes.
PRE-STATED EXPECTATION. The removal of the five names (X) is the hard one; the 2023-26 purchases have the least time.

RESULT (run 2026-12-24, once after the amendment; recorded after it)
═══════════════════════════════════════════════════════════════════════
NOT ROBUST — it fails the five-name removal.
        G (A/D)   N 100: 20 pos pass (52%, XIRR 10.98 vs EW 10.11) · 30 pos FAIL (47%, median −2.0)
                  N 200: 20 pass (61%, 14.04 vs 10.11) · 30 pass (70%, 14.50 vs 10.33)
                  N 230: 20 pass (55%, 13.98 vs 10.11) · 30 pass (61%, 14.19 vs 10.33)       → 5 of 6
        X  without CG Power, BEL, BHEL, MCX, Indian Bank: XIRR 10.65 vs EW 10.22, ahead 57%, but mean margin −2.9
           (median +3.6) → FAIL
        M  every month, no trigger: 14.18 vs 10.28, ahead 64% → pass
        eras (N 200 / 30): 2017-19 13.30 vs 10.19 · 2020-22 17.63 vs 11.69 · 2023-26 9.81 vs 6.89 → all above
    The lead is real in the sense that it is not a data artefact and holds in every era of purchase. But without five
    stocks — the 2020-24 PSU, defence and capital-goods rerating, which a drawdown tilt bought cheap — it shrinks to
    +0.4 points of XIRR and its average purchase is behind. On the 100 most liquid stocks it is near zero.

Run:   python research/washout_hunt4.py run
"""
from __future__ import annotations

import os
import pickle
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import etf_breadth_deploy as ED                    # noqa: E402
import washout_hunt3 as W3                         # noqa: E402
import washout_hunt3_checks as C3                  # noqa: E402

FIVE = ("CGPOWER", "BEL", "BHEL", "MCX", "INDIANB")
RUN = os.path.join(HERE, "washout_hunt4_run.pkl")
ERAS = (("2017-19", "2017-01-01", "2020-01-01"), ("2020-22", "2020-01-01", "2023-01-01"),
        ("2023-26", "2023-01-01", "2027-01-01"))
BASES = W3.BASES


def program(M, days, n_uni, n_pos, drop=()) -> dict:
    W3.N_UNI, W3.N_POS = n_uni, n_pos
    if drop:
        M = dict(M, value=M["value"].drop(columns=[c for c in drop if c in M["value"].columns]))
    cal = M["level"].index
    e = cal.searchsorted(ED.END, side="right") - 1
    end_lv = M["carry"].iloc[e]
    net = ED.AMOUNT * (1 - ED.COST_BP / 1e4)
    rows = []
    for t in days:
        i = cal.get_loc(t)
        W = W3.books_at(M, i)[0]
        buy = M["carry"].iloc[i + 1]
        row = {"date": t, "tau": (cal[i + 1] - W3.START).days / 365.25}
        for k in BASES + ("-DD/POS",):
            w = W[k]
            row[k] = float((net * w / buy[w.index] * end_lv[w.index]).sum())
        rows.append(row)
    df = pd.DataFrame(rows).set_index("date")
    tau_end = (cal[e] - W3.START).days / 365.25

    def xirr(k, m=None):
        x = df if m is None else df[m]
        return ED.xirr(np.r_[x["tau"].to_numpy(), tau_end], np.r_[-np.full(len(x), ED.AMOUNT), x[k].sum()]) * 100
    ks = BASES + ("-DD/POS",)
    x = {k: xirr(k) for k in ks}
    m = (df["-DD/POS"] - df[list(BASES)].max(axis=1)) / net * 100
    eras = {n: {k: xirr(k, (df.index >= a) & (df.index < b)) for k in ks} for n, a, b in ERAS}
    return dict(n=len(df), xirr=x, ahead=float((m > 0).mean()), margin=float(m.mean()), median=float(m.median()),
                eras=eras, passed=bool((m > 0).mean() >= 0.5 and m.mean() > 0
                                       and x["-DD/POS"] > max(x[b] for b in BASES)))


def line(name, r):
    x = r["xirr"]
    return (f"{name:28s} n {r['n']:3d} · XIRR EW {x['EW']:.2f} ERC {x['ERC']:.2f} HRP {x['HRP']:.2f}"
            f" −DD {x['-DD/POS']:.2f}"
            f" · ahead {r['ahead']:4.0%} mean {r['margin']:+6.1f} median {r['median']:+6.1f} → "
            f"{'pass' if r['passed'] else 'fail'}")


def run() -> None:
    if os.path.exists(RUN):
        raise SystemExit("the real run has been done")
    D = pickle.load(open(ED.DATA, "rb"))
    M = C3.matrices_ca()
    cal = M["level"].index
    ad = W3.trigger_days(D, cal, "ad")
    out = {"G": {}}
    for n in (100, 200, 230):
        for p in (20, 30):
            out["G"][(n, p)] = program(M, ad, n, p)
            print(line(f"G A/D N {n} pos {p}", out["G"][(n, p)]), flush=True)
    out["X"] = program(M, ad, 200, 30, drop=FIVE)
    print(line("X A/D without the five", out["X"]), flush=True)
    s = pd.Series(cal, index=cal)
    s = s[(s >= W3.START) & (s < ED.END)]
    months = pd.DatetimeIndex(s.groupby([s.index.year, s.index.month]).first().to_list())
    out["M"] = program(M, months, 200, 30)
    print(line("M every month", out["M"]), flush=True)
    base = out["G"][(200, 30)]["eras"]
    out["eras_ok"] = {n: bool(v["-DD/POS"] > max(v[b] for b in BASES)) for n, v in base.items()}
    for n, v in base.items():
        print(f"   era {n}: " + " · ".join(f"{k} {v[k]:.2f}" for k in v))
    out["robust"] = bool(sum(r["passed"] for r in out["G"].values()) >= 5 and out["X"]["passed"]
                         and out["M"]["passed"] and all(out["eras_ok"].values()))
    print("ROBUST:", out["robust"])
    pickle.dump(out, open(RUN, "wb"))


if __name__ == "__main__":
    run()

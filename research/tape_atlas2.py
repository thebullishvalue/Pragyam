"""
research/tape_atlas2.py — the tape atlas's one stable pattern, tested where it has not been seen: NSE stocks and the
owner's 30 funds.

WHERE IT COMES FROM. research/tape_atlas.py found a single relationship with the same sign in both halves at every
reading: on a washout, the sleeve with the weakest inner trend tape T did best held to the end (rank IC −0.26 in
2016-20, −0.12 in 2021-26). It is the momentum-crash pattern (Daniel & Moskowitz 2016) held for years: the long-run
reversal of De Bondt & Thaler (1985). It was seen on the index sleeves, so it is tested here on other instruments.
Round three of the washout hunt showed a related tilt (depth below the 1-year high) leaning on five stocks, so the
bar includes their removal.

PRE-REGISTRATION (written and committed before the real run; the run happens once)
═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
1 · DATES — tape_atlas.union_dates: in each calendar month the earliest first session below the line of A/D < 0.3,
    Relative Breadth < 0.42 or Custom Breadth < 0.42.
2 · THE RULE −T/POS — T (anumaan.pine l. 367, close-only σ̂) at the trigger close; z = z-score of −T across the
    universe, clipped ±2; w ∝ max(z, 0); top 30; the 10 % cap.
3 · BOOKS
        S   NSE stocks (washout_hunt3: point-in-time, delisted included; washout_hunt3_checks' corporate-action rule,
            real crashes kept), the 200 most liquid, 30 positions, dates from 2017-07-18. Baselines the app's EW, ERC
            and HRP on the same 200.
        S−5 the same without CG Power, BEL, BHEL, MCX and Indian Bank in any universe.
        L   the owner's 30 funds (style_hunt3_live.pkl), dates from 2024-01-01 on which at least 10 funds have a T
            reading (T needs about two years of a fund's closes: 8 funds have one in 2024-03, 10 by 2024-10, 22 by
            2026-01 — counted before the run, no return looked at); −T reads those funds, the baselines the app's
            EW, ERC, HRP over all 30 (30 positions, as washout_hunt2 T1).
    Every purchase ₹1,00,000 at the next close less 10 bp, held to END = 2026-12-17.
4 · THE BAR in each book: ahead of the best of EW / ERC / HRP on ≥ half the purchases, mean margin > 0, XIRR above
    all three. WINNER = S, S−5 and L.
FIX (2026-12-24, after a first attempt crashed). The first run printed S and S−5 (both pass: XIRR 15.34 and 11.98
    against EW's 10.34 and 10.22) and stopped in L on a coding error (a date filter pandas rejects), nothing saved.
    The filter is rewritten; no rule changes, and the run is repeated whole.
PRE-STATED EXPECTATION. −T and depth below the high are correlated, so S may pass and S−5 fail as before; on the live
funds, 2024-26 is short for a rule that pays over years.

RESULT (run 2026-12-24, once after the fix; recorded after it)
═══════════════════════════════════════════════════════════════
NO WINNER by the bar — it passes both stock books and narrowly fails the live funds.
        S    NSE stocks, 97 purchases: XIRR −T 15.34 · EW 10.34 · ERC 9.09 · HRP 9.75; ahead 69%, median +8.6 → pass
        S−5  without the five:         XIRR −T 11.98 · EW 10.22 · ERC 8.92 · HRP 9.41; ahead 62%, median +4.8 → pass
        L    the 30 funds, 27 purchases (2024-10 →): XIRR −T 10.76 · EW 9.10 · ERC 9.86 · HRP 10.46; ahead 44%,
             mean +0.1, median −0.1 → fail (on the share ahead)
CHECKS (research/tape_atlas2_checks.py, after the run, decide nothing) on S−5:
        by era of purchase: 2017-19 −T 10.24 vs EW 10.22 (44% ahead) · 2020-22 15.33 vs 11.73 (77%) · 2023-26 9.30
        vs HRP 6.49 (62%).
        breadth: −T's ten best stocks add 23.7 of its 76.8 points (Glenmark, Arvind, Union Bank, Balrampur Chini,
        Wockhardt lead); Equal Weight's ten add 43.5 of 62.3. Without its ten best names −T still gains 53.1 points
        against EW's 18.8 without its own.
VERDICT. The first candidate of the series that is not carried by a handful of names: on Indian stocks, buying the
weakest-trend liquid stocks on a washout beat all three styles in two of three eras and tied in the third. It is a
stock-universe rule — on the ETF books and the live funds it does not beat the best style. Its pattern came from the
index sleeves, so the stock book is fresh evidence, but one market and one decade.

Run:   python research/tape_atlas2.py run
"""
from __future__ import annotations

import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import etf_breadth_deploy as ED                    # noqa: E402
import nco                                         # noqa: E402
import pragyam_engine as eng                       # noqa: E402
import style_blends as sb                          # noqa: E402
import style_hunt3 as H3                           # noqa: E402
import tape_atlas as TA                            # noqa: E402
import washout_hunt as WH                          # noqa: E402
import washout_hunt3 as W3                         # noqa: E402
import washout_hunt3_checks as C3                  # noqa: E402

BASES = ("EW", "ERC", "HRP")
FIVE = ("CGPOWER", "BEL", "BHEL", "MCX", "INDIANB")
RUN = os.path.join(HERE, "tape_atlas2_run.pkl")
_T: dict = {}


def t_of(series: pd.Series) -> pd.Series:
    s = series.dropna()
    if len(s) < eng.WARM + 30:
        return pd.Series(dtype=float)
    r = eng.run(pd.DataFrame({k: s for k in ("open", "high", "low", "close")}), H=10)
    return pd.Series(np.asarray(r["T"], dtype=float), index=s.index)


def t_at(key: str, series: pd.Series, t: pd.Timestamp) -> float:
    if key not in _T:
        _T[key] = t_of(series)
    v = _T[key].loc[:t]
    return float(v.iloc[-1]) if len(v) and np.isfinite(v.iloc[-1]) else np.nan


def minus_t_book(Tv: pd.Series) -> pd.Series:
    Tv = Tv.dropna()
    w = WH.zscore(-Tv).clip(lower=0)
    w = w[w > 0].sort_values(ascending=False, kind="stable").head(30)
    return pd.Series(nco._apply_cap((w / w.sum()).to_numpy(), 0.10), w.index)


def score(df: pd.DataFrame, tau_end: float, net: float) -> dict:
    ks = BASES + ("-T",)
    x = {k: ED.xirr(np.r_[df["tau"].to_numpy(), tau_end], np.r_[-np.full(len(df), ED.AMOUNT), df[k].sum()]) * 100
         for k in ks}
    m = (df["-T"] - df[list(BASES)].max(axis=1)) / net * 100
    return dict(n=len(df), xirr=x, ahead=float((m > 0).mean()), margin=float(m.mean()), median=float(m.median()),
                passed=bool((m > 0).mean() >= 0.5 and m.mean() > 0 and x["-T"] > max(x[b] for b in BASES)))


def stocks(D: dict, M: dict, drop=()) -> dict:
    W3.N_UNI, W3.N_POS = 200, 30
    if drop:
        M = dict(M, value=M["value"].drop(columns=[c for c in drop if c in M["value"].columns]))
    cal = M["level"].index
    e = cal.searchsorted(ED.END, side="right") - 1
    end_lv = M["carry"].iloc[e]
    net = ED.AMOUNT * (1 - ED.COST_BP / 1e4)
    dates = TA.union_dates(D)
    dates = dates[(dates >= W3.START)].intersection(cal)
    rows = []
    for t in dates:
        i = cal.get_loc(t)
        W = W3.books_at(M, i)[0]
        win = slice(max(0, i - 251), i + 1)
        traded = M["level"].iloc[win].notna().mean()
        med = M["value"].iloc[win].median().where(traded >= 0.95).dropna()
        uni = list(med.sort_values(ascending=False, kind="stable").index[:200])
        Tv = pd.Series({s: t_at("S:" + s, M["level"][s], t) for s in uni})
        W["-T"] = minus_t_book(Tv)
        buy = M["carry"].iloc[i + 1]
        row = {"date": t, "tau": (cal[i + 1] - W3.START).days / 365.25}
        for k in BASES + ("-T",):
            w = W[k]
            row[k] = float((net * w / buy[w.index] * end_lv[w.index]).sum())
        rows.append(row)
    return score(pd.DataFrame(rows).set_index("date"), (cal[e] - W3.START).days / 365.25, net)


def live(D: dict) -> dict:
    px = pickle.load(open(H3.LIVE, "rb"))["px"].loc[:ED.END]
    cal = px.index
    cols = np.array(px.columns)
    snaps = [(t, pd.DataFrame({"symbol": cols, "price": px.loc[t].to_numpy()})) for t in cal]
    net = ED.AMOUNT * (1 - ED.COST_BP / 1e4)
    end_p = px.ffill().iloc[-1]
    start = pd.Timestamp("2024-01-01")
    rows = []
    dates = TA.union_dates(D)
    for t in dates[dates >= start]:
        i = cal.searchsorted(t, side="right") - 1
        if i + 1 >= len(cal):
            continue
        hist = snaps[max(0, i - sb.PANEL + 1): i + 1]
        prices = {s: float(p) for s, p in zip(cols, px.iloc[i]) if np.isfinite(p)}
        W = {}
        for k in BASES:
            b = nco.compute_nco_portfolio(hist, prices, 2.5e6, H3.LIVE_POS, method=sb.METHOD[k], max_pos_pct=H3.CAP)
            w = pd.Series(b["weightage_pct"].to_numpy() / 100.0, index=b["symbol"].astype(str))
            W[k] = w / w.sum()
        Tv = pd.Series({s: t_at("L:" + s, px[s], cal[i]) for s in prices})
        if Tv.notna().sum() < 10:
            continue
        W["-T"] = minus_t_book(Tv)
        buy = px.iloc[i + 1]
        row = {"date": cal[i], "tau": (cal[i + 1] - start).days / 365.25}
        for k, w in W.items():
            ok = w[(w > 0) & buy[w.index].notna()]
            ok = ok / ok.sum()
            row[k] = float((net * ok / buy[ok.index] * end_p[ok.index]).sum())
        rows.append(row)
    return score(pd.DataFrame(rows).set_index("date"), (cal[-1] - start).days / 365.25, net)


def line(name, r):
    x = r["xirr"]
    return (f"{name:4s} n {r['n']:3d} · XIRR EW {x['EW']:.2f} ERC {x['ERC']:.2f} HRP {x['HRP']:.2f} −T {x['-T']:.2f}"
            f" · ahead {r['ahead']:4.0%} mean {r['margin']:+6.1f} median {r['median']:+6.1f} → "
            f"{'pass' if r['passed'] else 'fail'}")


def run() -> None:
    if os.path.exists(RUN):
        raise SystemExit("the real run has been done")
    D = pickle.load(open(ED.DATA, "rb"))
    M = C3.matrices_ca()
    out = {"S": stocks(D, M)}
    print(line("S", out["S"]), flush=True)
    out["S-5"] = stocks(D, M, FIVE)
    print(line("S-5", out["S-5"]), flush=True)
    out["L"] = live(D)
    print(line("L", out["L"]), flush=True)
    out["winner"] = all(out[k]["passed"] for k in ("S", "S-5", "L"))
    print("WINNER:", out["winner"])
    pickle.dump(out, open(RUN, "wb"))


if __name__ == "__main__":
    run()

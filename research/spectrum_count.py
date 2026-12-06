"""
research/spectrum_count.py — the spectrum count: every Anumaan tape, the histogram included, counted on its own
negative-to-positive scale; each name weighted by its composite over the total. The series' last idea.

THE IDEA (owner, 2026-12-06)
    "Ladder, trend tapes, histogram and risk tapes all get a count number from their value, by their own logic,
    on a positive-to-negative spectrum, so every symbol has a composite count. Weight each symbol by its
    composite count divided by the total of all symbols' composite counts."

WHAT IS NEW. research/daily_count.py's P·C already weighted the rung count C (ladder, trend, risk, risk momentum)
over the total of the positive counts, at 15 and 30 names, and failed. Two things differ here: the histogram is
counted (it was only the pulse in research/count_pulse.py), and the spectrum is used whole.

PRE-REGISTRATION (written and committed before any number below was run)
═════════════════════════════════════════════════════════════════════════

1 · THE COUNTS — each tape on its own scale, every threshold the one anumaan.pine v2.8 draws, read on each name's
    own bars at the rebalance close; a tape still warming counts 0, as the script draws it neutral grey.
        STRETCH LADDER   4 rungs; a rung closed above its learned band +1, below −1, inside 0      L  ∈ [−4, 4]
        TREND TAPE       the 63-, 126-, 252-bar moves in σ; each +1 above +0.5, −1 below −0.5     Tc ∈ [−3, 3]
        HISTOGRAM        the surprise column, by its colour (l. 1313-1320): hue only when the trend backs the
                         move, solid only when the close left the landing band —
                             solid green (u ≥ 0, trend up, above the band)          +2
                             faint green (u ≥ 0, trend up, inside)                  +1
                             neutral (the trend does not back the move, or a miss it does not back)   0
                             faint red   (u < 0, trend down, inside)                −1
                             solid red   (u < 0, trend down, below the band)        −2      Hc ∈ [−2, 2]
        RISK TAPE        calm (lowest third of its last 500 bars) +1, normal 0, stressed −1      R  ∈ [−1, 1]
        RISK MOMENTUM    log σ̂ down more than 0.10 over H bars +1, steady 0, up more than 0.10 −1   M ∈ [−1, 1]
    COMPOSITE  C = L + Tc + Hc + R + M ∈ [−11, 11]. L, Tc, R, M exactly as research/count_pulse.tape_counts;
    Hc from the engine's own outputs (u, mU, mD, trs, nF of research/pragyam_engine.run at H = 10).

2 · THE WEIGHT — "composite over the total". With counts on both sides of zero, C_i / Σ C is not a weight (the sum
    can be zero, the signs mixed), so both honest readings are run:
        SPEC   THE WHOLE SPECTRUM   the count measured from the spectrum's floor: w_i = (C_i + 11) / Σ (C_j + 11).
               −11 holds nothing, 0 holds half of +11. Every name held, always fully invested.
        POS    THE POSITIVE SIDE    w_i = max(C_i, 0) / Σ max(C_j, 0): a name at or below zero holds nothing; no
               name positive → Equal Weight that month. (This is daily_count's P·C with the histogram added.)
    Both at the app's default position count, 30: the 30 largest weights kept (ties in the universe's order),
    renormalised, capped at 10% (relaxed to 1/N), the harness's costs. Dow 30 and the ETF book (21) hold every name.

3 · THE TESTS — run once, each against EW / ERC / HRP at the same 30 names:
    STOCKS   Nifty 50 and Dow 30 (today's constituents), eras E1 < 2014, E2 2014-19, E3 2020+; the Dow's actual
             members (2019-26). THE BAR, the series' own: ahead of the best of EW / ERC / HRP in all six cells,
             not behind it on the Dow's actual members from 2020 (as every study read it), and t ≥ 1.96 for the monthly excess over each universe's
             full-span best, Nifty and Dow averaged by month (one-sided 5%, Bonferroni over two).
    ETF      the ETF book through its indices (research/sip_test.py, 2011-26): research/etf_all.py's rule — t ≥ 1.96
             against the full span's best, ahead in two of three eras, the SIP ahead of Equal Weight's in most
             5- and 10-year windows. A pass here alone would be a style for multi-asset ETF books only.
    SIP      research/sip_test.py's, on all six universes (Nifty 50, Dow 30, the Dow's actual members, Nifty Next
             50, S&P 60, the ETF book through its indices): XIRR against the index fund and Equal Weight, and the
             share of 5- and 10-year SIPs won. Today's-constituent universes ride survivorship; Equal Weight is the
             control there.
    Also reported: names held (POS can shrink), turnover, volatility against Equal Weight.

PRE-STATED EXPECTATION. Every reading these counts are built from showed no cross-sectional predictability (rank IC
−0.03 to +0.03, research/count_pulse.py); the histogram's one measured edge is a pull-back in a strong trend — a
NEGATIVE surprise with an up trend, which this count scores −1 or 0, not +. SPEC is a mild tilt (weights 0.4 to 1.6
× the average for counts of −6 to +6) and will sit near Equal Weight. POS will shrink to a handful of names in
sell-offs and fail as P·C did. Neither clears the bar.

RESULT (run 2026-12-06 17:33; recorded after it)
═══════════════════════════════════════════════════
The histogram count over all name-days: 0 about 61%, +1 23-26%, +2 6%, −1 5-7%, −2 2-3% (every universe alike).
Margin over the best of EW / ERC / HRP at 30 names, %/yr:
                   E1      E2      E3      ALL     t      names held
    SPEC Nifty 50  −2.90   −0.58   −2.37   −1.54   −1.37   30
         Dow 30    −0.50   −0.13   −0.02   −0.22   −0.72   26-30
         Dow, actual members 2019-26 −0.29, from 2020 −0.02
         ETF book  −3.66   −1.15   −1.12   −1.43   −1.51   19-21
    POS  Nifty 50  −3.57   −1.67   −5.12   −3.04   −1.52   1-30
         Dow 30    −0.09   −0.72   +1.43   +0.25   +0.15   1-29
         Dow, actual members 2019-26 −2.16, from 2020 −1.33
         ETF book  +1.56   −3.96   −4.07   −3.00   −0.91   1-21
    Stock bar (six cells, the actual Dow, Nifty + Dow t ≥ 1.96): SPEC t −1.47, POS t −1.20 — BOTH FAIL.
    ETF rule: SPEC t −1.51, ahead in 0 of 3 eras; POS t −0.91, 1 of 3 — BOTH FAIL.
    (Nifty Next 50 and S&P 60, today's constituents: SPEC −0.92 and −2.23 over the full span; POS +0.34 and −2.98.)
SIP, XIRR %/yr (EW / SPEC / POS / index fund):
    Nifty 50 21.37 / 19.89 / 17.75 / 10.86 · Dow 30 16.71 / 16.52 / 17.15 / 11.81 · the Dow's actual members
    12.87 / 12.22 / 10.47 / 12.16 · Nifty Next 50 26.18 / 27.33 / 30.88 / 13.92 · S&P 60 18.90 / 16.22 / 14.62 / 13.19
    · ETF book via its indices 14.18 / 13.54 / 10.54 / 9.75 (ERC 14.86).
    SPEC beats Equal Weight's SIP in 20-55% of 5-year windows; on the ETF book in 20% of 5-year and none of the
    10-year. On the Dow's actual members POS's SIP trails DIA (10.47 against 12.16; 12% of 5-year windows won).
    Every SIP that beats its index fund on today's constituents does so by less than Equal Weight's, except
    Nifty Next 50 (survivorship: research/fresh_test.py) and POS on the Dow 30.

VERDICT. The spectrum count has no edge. Read whole (SPEC), it is a mild tilt toward names whose tapes are green,
and it trails Equal Weight on every universe — the tapes, as before, carry no cross-sectional information about
next month, and leaning on them costs. Read on the positive side (POS), it shrinks to a handful of names in
sell-offs and loses more. The histogram, counted, changed nothing. The series stays closed: no style ships.


Run:   python research/spectrum_count.py hist | run | report
"""
from __future__ import annotations

import os
import pickle
import sys
import time
import warnings
from datetime import datetime
from multiprocessing import Pool

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "candidates"))
sys.path.insert(0, os.path.dirname(HERE))

import style_search as ss                         # noqa: E402
import style_search_v14 as V                      # noqa: E402
import style_search_pit as PIT                    # noqa: E402
import f_pragyam as F                             # noqa: E402
import pragyam_panels as pp                       # noqa: E402
import pragyam_engine as eng                      # noqa: E402
import anumaan_axes as A                          # noqa: E402
import count_pulse as CP                          # noqa: E402
import fresh_test as FT                           # noqa: E402
import sip_test as S                              # noqa: E402

N = 30
FLOOR = 11.0
T_BAR = 1.96
CONFIGS = ("SPEC", "POS")
UNIVERSES = ("nifty_50", "dow_30", "dow_pit", "nn50", "sp60", S.IDX)
for _u in ("nn50", "sp60", S.IDX):
    F.ENGINE_KEY[_u] = _u
OUT = os.path.join(HERE, "spectrum_count.pkl")


# ── the histogram count ────────────────────────────────────────────────────────────────────────────
def hist_count(r: pd.DataFrame) -> pd.Series:
    """Hc from one name's engine run: ±2 solid (a miss the trend backs), ±1 faint (backed, inside), 0 otherwise."""
    u, trs = r["u"], r["trs"]
    up = (u >= 0) & (trs == 2)
    dn = (u < 0) & (trs == 0)
    h = np.where(up, np.where(r["mU"] > 0, 2.0, 1.0), np.where(dn, np.where(r["mD"] > 0, -2.0, -1.0), 0.0))
    return pd.Series(h, index=r.index).where(u.notna() & (r["nF"] > 0), 0.0)


def _bars(key: str) -> dict:
    """{name: cleaned OHLC} on the bars each universe's Anumaan panels were built from."""
    if key == S.IDX:
        frames = pp.fetch(sorted(set(S.SLEEVES.values()) | {"INR=X"}))
        fx = frames.pop("INR=X")["close"]
        hol = pp.holiday_dates(frames)
        out = {}
        for name, t in S.SLEEVES.items():
            d = pp.clean(t, frames[t], hol)
            jump = d["close"].pct_change().abs().iloc[:20]
            if (jump >= 0.6).any():
                d = d.loc[jump[jump >= 0.6].index[-1]:]
            if name in S.IN_USD:
                f = fx.reindex(d.index).ffill(limit=5)
                d = d[f.notna()].copy()
                for c in ("open", "high", "low", "close"):
                    d[c] = d[c] * f[f.notna()]
            out[name] = d
        return out
    tk = FT.tickers(key) if key in ("nn50", "sp60") else pp.tickers(key)
    frames = pp.fetch(tk)
    hol = pp.holiday_dates(frames)
    out = {}
    for t, d in frames.items():
        d = pp.clean(t, d, hol)
        if len(d) < (252 + 20 if key in ("nn50", "sp60") else eng.WARM + 20):
            continue
        out[t.replace(".NS", "")] = d
    return out


def hist() -> None:
    for key in ("nifty_50", "dow_35", "nn50", "sp60", S.IDX):
        t0 = time.time()
        hc = {name: hist_count(eng.run(d[["open", "high", "low", "close"]], H=A.H)) for name, d in _bars(key).items()}
        P = pd.DataFrame(hc).sort_index()
        pickle.dump({"Hc": P, "at": datetime.now().isoformat(timespec="seconds")}, open(os.path.join(HERE, f"anumaan_hist_{key}.pkl"), "wb"))
        share = {k: f"{float((P == k).sum().sum()) / float(P.notna().sum().sum()):.0%}" for k in (-2, -1, 0, 1, 2)}
        print(f"  Hc {key}: {P.shape[1]} names · share of name-days {share} · {time.time() - t0:.0f}s", flush=True)


# ── the composite and the two weights ─────────────────────────────────────────────────────────────
_CACHE: dict = {}


def composite(d: dict) -> pd.DataFrame:
    key = (d["u"], len(d["px"].index))
    if key not in _CACHE:
        ek = F.ENGINE_KEY[d["u"]]
        tc = CP.tape_counts(A.load(ek))
        hc = pickle.load(open(os.path.join(HERE, f"anumaan_hist_{ek}.pkl"), "rb"))["Hc"]
        cal = d["px"].index
        parts = [tc["L"], tc["Tc"], tc["R"], tc["M"], hc]
        al = [p.reindex(p.index.union(cal)).ffill(limit=5).reindex(cal) for p in parts]
        cols = sorted(set().union(*[set(p.columns) for p in al]))
        _CACHE[key] = sum(p.reindex(columns=cols).fillna(0.0) for p in al)
    return _CACHE[key]


def style(ctx, k: str) -> pd.Series:
    C = composite(ctx._d).loc[ctx.date].reindex(ctx.priced).fillna(0.0)
    if k == "SPEC":
        return C + FLOOR
    w = C.clip(lower=0.0)
    return w if w.sum() > 0 else pd.Series(1.0, index=ctx.priced)


# ── the run ────────────────────────────────────────────────────────────────────────────────────────
_DATA: dict = {}


def _pit(fn):
    init = ss.Ctx.__init__

    def pit_init(self, data, a):
        init(self, data, a)
        self.priced = pd.Index([s for s in self.priced if PIT.member(s, a)])
    ss.Ctx.__init__ = pit_init
    try:
        return fn()
    finally:
        ss.Ctx.__init__ = init


def _job(args):
    k, u = args
    d = _DATA[u]
    fns = {kk: (lambda c, kk=kk: c.raw[kk]) for kk in V.EXISTING} if k == "BASE" else {k: (lambda c: style(c, k))}
    go = (lambda: {kk: ss.run(f, d, N) for kk, f in fns.items()})
    t0 = time.time()
    return (k, u), (_pit(go) if u == "dow_pit" else go()), time.time() - t0


def run() -> None:
    if os.path.exists(OUT):
        raise SystemExit("the run has been done once already — see " + OUT)
    for u in UNIVERSES:
        _DATA[u] = pickle.load(open(PIT.PKL, "rb")) if u == "dow_pit" else ss.load(u, holdout=True)
    jobs = [(k, u) for u in UNIVERSES for k in CONFIGS + ("BASE",)]
    runs, base = {}, {}
    with Pool(4) as pool:
        for (k, u), r, secs in pool.imap_unordered(_job, jobs):
            if k == "BASE":
                base[u] = r
            else:
                runs[(k, u)] = r[k]
            print(f"  {u:9s} {k:5s} {secs:5.0f}s", flush=True)
    pickle.dump(dict(runs=runs, base=base, at=datetime.now().isoformat(timespec="seconds")), open(OUT, "wb"))
    report()


# ── the report ─────────────────────────────────────────────────────────────────────────────────────
def _tstat(x: pd.Series) -> float:
    x = x.dropna()
    return float(x.mean() / x.std() * np.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else np.nan


def _excess(r, base) -> pd.Series:
    best = max(V.EXISTING, key=lambda k: V.cagr(base[k]))
    e = (r["ret"] - base[best]["ret"].reindex(r.index)).dropna()
    e.index = pd.PeriodIndex(e.index, freq="M")
    return e


def report() -> None:
    R = pickle.load(open(OUT, "rb"))
    runs, base = R["runs"], R["base"]
    print(f"══ SPECTRUM COUNT · N = {N} · run {R['at']}")
    verdict = {}
    for k in CONFIGS:
        print(f"\n── {k} ({'(C + 11) / Σ' if k == 'SPEC' else 'max(C, 0) / Σ'})")
        cells_ok = True
        for u in UNIVERSES:
            r, b = runs[(k, u)], base[u]
            eras = V.ALL_ERAS if u not in ("dow_pit",) else (("2019-26", None, None),)
            parts = []
            for era, a, bb in eras + (("ALL", None, None),) if u != "dow_pit" else eras:
                x = ss._era(r, a, bb)
                if len(x) == 0:
                    continue
                bs = {kk: V.cagr(ss._era(b[kk], a, bb)) for kk in V.EXISTING}
                best = max(bs, key=bs.get)
                m = V.cagr(x) - bs[best]
                parts.append(f"{era} {V.cagr(x):6.2f} ({m:+.2f} vs {best})")
                if u in V.STOCKS and era != "ALL":
                    cells_ok &= m > 0
                if u == "dow_pit":
                    x3 = ss._era(r, "2020-01-01", None)
                    m3 = V.cagr(x3) - max(V.cagr(ss._era(b[kk], "2020-01-01", None)) for kk in V.EXISTING)
                    parts.append(f"from 2020 {m3:+.2f}")
                    cells_ok &= m3 >= 0
            t = _tstat(_excess(r, b))
            vol = r["ret"].std() / b["EW"]["ret"].reindex(r.index).std()
            print(f"  {u:9s} " + " · ".join(parts) + f" · t {t:.2f} · vol ÷ EW {vol:.2f} · names {int(r['names'].min())}-{int(r['names'].max())}"
                  f" · turnover {r['to'].mean():.2f}")
        X = pd.concat([_excess(runs[(k, u)], base[u]) for u in V.STOCKS], axis=1).dropna().mean(axis=1)
        t_st = _tstat(X)
        e = _excess(runs[(k, S.IDX)], base[S.IDX])
        ahead = sum((V.cagr(ss._era(runs[(k, S.IDX)], a, bb)) - max(V.cagr(ss._era(base[S.IDX][kk], a, bb)) for kk in V.EXISTING)) > 0
                    for _, a, bb in V.ALL_ERAS)
        verdict[k] = dict(stock_cells=cells_ok, stock_t=t_st, etf_t=_tstat(e), etf_eras_ahead=ahead)
        print(f"  STOCK BAR: six cells + actual Dow {'met' if cells_ok else 'NOT met'} · Nifty+Dow t {t_st:.2f} (bar {T_BAR})"
              f" → {'PASS' if cells_ok and t_st >= T_BAR else 'FAIL'}")
    sip_table(R, verdict)


def sip_table(R, verdict) -> None:
    B = S.bench_prices()
    rows = []
    for u in UNIVERSES:
        b = R["base"][u]
        d = pickle.load(open(PIT.PKL, "rb")) if u == "dow_pit" else ss.load(u, holdout=True)
        nxt = dict(zip(d["months"][:-1], d["months"][1:]))
        idx = b["EW"].index
        ends = pd.Series([nxt[a] for a in idx], index=idx)
        bp = B[S.BENCH[u]].dropna()
        px = lambda t: float(bp.loc[:t].iloc[-1]) if len(bp.loc[:t]) else np.nan      # noqa: E731
        br = pd.Series([px(e) / px(a) - 1.0 for a, e in zip(idx, ends)], index=idx)
        ok = br.notna()
        ser = {"EW": b["EW"]["ret"], "ERC": b["ERC"]["ret"], "HRP": b["HRP"]["ret"],
               **{k: R["runs"][(k, u)]["ret"] for k in CONFIGS}, "bench": br}
        ser = {k: v.reindex(idx)[ok] for k, v in ser.items()}
        en = ends[ok]
        row = dict(universe=S.LABEL[u], bench=S.BENCH[u], start=f"{en.index[0]:%Y-%m}", months=int(ok.sum()),
                   **{f"XIRR_{k}": round(100 * S.sip(v, en.iloc[-1]), 2) for k, v in ser.items()})
        for L in S.HORIZONS:
            n = len(en) - L + 1
            if n <= 0:
                continue
            x = {k: np.array([S.sip(v.iloc[s:s + L], en.iloc[s + L - 1]) for s in range(n)]) for k, v in ser.items()}
            for k in CONFIGS:
                row[f"{L // 12}y_{k}>bench"] = f"{np.mean(x[k] > x['bench']):.0%}"
                row[f"{L // 12}y_{k}>EW"] = f"{np.mean(x[k] > x['EW']):.0%}"
            row[f"{L // 12}y_EW>bench"] = f"{np.mean(x['EW'] > x['bench']):.0%}"
            row[f"{L // 12}y_n"] = n
        rows.append(row)
    T = pd.DataFrame(rows).set_index("universe")
    pd.set_option("display.width", 260)
    print("\n══ SIP · one unit a month · XIRR %/yr and the share of rolling SIPs won")
    print(T.T.to_string())
    for k in CONFIGS:
        r = T.loc[S.LABEL[S.IDX]]
        win = all(float(str(r[f"{L // 12}y_{k}>EW"]).rstrip("%")) > 50 for L in S.HORIZONS)
        v = verdict[k]
        etf_pass = v["etf_t"] >= T_BAR and v["etf_eras_ahead"] >= 2 and win
        print(f"  {k}: ETF book — t {v['etf_t']:.2f}, ahead in {v['etf_eras_ahead']} of 3 eras, SIP beats EW in most "
              f"5- and 10-year windows: {win} → {'PASS' if etf_pass else 'FAIL'}")
    pickle.dump(dict(sip=T, verdict=verdict, at=datetime.now().isoformat(timespec="seconds")),
                open(os.path.join(HERE, "spectrum_count_result.pkl"), "wb"))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    {"hist": hist, "run": run, "report": report}[cmd]()

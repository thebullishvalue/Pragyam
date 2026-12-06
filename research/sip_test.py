"""
research/sip_test.py — Anumaan Tree on the ETF universe, and as a monthly SIP against each universe's benchmark.

THE QUESTIONS (owner, 2026-12-06)
    "Test it on the ETF universe; also test, if you did a SIP with this style, does it eat the benchmark?"

PRE-REGISTRATION (written and committed before the ETF run or any SIP figure)
═══════════════════════════════════════════════════════════════════════════════

1 · THE STYLE. Anumaan Tree = research/anumaan_custom_hrp.py's A0, frozen, as in research/fresh_test.py.

2 · THE ETF UNIVERSE, LONG. The research ETF book (etf_27) starts only when all 27 funds are priced: 19 months,
    2025-03 → 2026-10. Here the app's ETF_UNIVERSE (30 funds) is rebuilt as the fresh universes were
    (research/fresh_test.build: research/pragyam_panels.fetch / clean, Anumaan readings, nco's EW / ERC / HRP),
    each fund entering when it has a year of bars, from the first month with ten priced; India's costs, 10 bp.
    Run once. Reported per era as before, with the margin over the best of EW / ERC / HRP, Equal Weight and HRP.
    The fund list is today's, chosen with today's knowledge (gold, silver, defence, Nasdaq): it is not free of
    hindsight, but a fund does not join a list by running up the way a stock joins an index.

3 · THE SIP. One unit invested at the close of each rebalance day (the first trading day of the month) into the
    book, the whole book carried at the style's net monthly returns: V ← (V + 1)(1 + r). The benchmark SIP does
    the same into the universe's index fund, from its dividend-adjusted close on the same dates:
        Nifty 50 → NIFTYBEES.NS · Nifty Next 50 → JUNIORBEES.NS · Dow 30, and its point-in-time members → DIA
        S&P 60 → SPY · ETF book → NIFTYBEES.NS
    Purchase costs on the contributions are left out of both sides alike. Measured:
        FULL      XIRR of the SIP over the universe's whole run, style against benchmark
        ROLLING   every SIP of 60 and of 120 consecutive months: the median XIRR difference and the share of
                  windows the style beats the benchmark; the same for Equal Weight, to separate what the style
                  adds from what the universe adds.
    The style's series are the ones already run (research/custom_hrp_hold.pkl, research/fresh_test.pkl) and the
    ETF run above. "EATS THE BENCHMARK" means: full-period XIRR above the benchmark's AND a majority of rolling
    windows won at both horizons — reported per universe, with the survivorship of each stated:
        today's constituents (Nifty 50, Dow 30, Nifty Next 50, S&P 60): every style rides the survivors, and the
        index fund holds the names that fell out — Equal Weight is the control; the Dow's point-in-time members
        and the ETF book carry no such bias.

PRE-STATED EXPECTATION. On today's constituents, Equal Weight and the style will both beat their index funds by a
wide margin — survivorship. On the Dow's actual members the style was +0.31%/yr over Equal Weight from 2020 and
Equal Weight's lead over DIA (a price-weighted index) is unknown. On the ETF book the trend tilt will lean to
whatever trended — recently gold and silver. A SIP weights later years more, so 2020+ (the style's best era
everywhere) counts more than in a lump sum.

RESULT — recorded below after the runs, never before.

Run:   python research/sip_test.py build | etf | sip
"""
from __future__ import annotations

import os
import pickle
import sys
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.optimize import brentq

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "candidates"))
sys.path.insert(0, os.path.dirname(HERE))

import style_search as ss                         # noqa: E402
import style_search_v14 as V                      # noqa: E402
import f_pragyam as F                             # noqa: E402
import pragyam_panels as pp                       # noqa: E402
import anumaan_custom_hrp as H                    # noqa: E402
import fresh_test as FT                           # noqa: E402

ETF = "etf_long"
BENCH = {"nifty_50": "NIFTYBEES.NS", "nn50": "JUNIORBEES.NS", "dow_30": "DIA", "dow_pit": "DIA",
         "sp60": "SPY", ETF: "NIFTYBEES.NS"}
LABEL = {"nifty_50": "Nifty 50 (today's)", "nn50": "Nifty Next 50 (today's)", "dow_30": "Dow 30 (today's)",
         "dow_pit": "Dow 30 (actual members)", "sp60": "S&P 60 (today's)", ETF: "ETF book (30 funds, as listed)"}
HORIZONS = (60, 120)


# ── the ETF universe, long ─────────────────────────────────────────────────────────────────────────
def build() -> None:
    FT.FRESH[ETF] = ("ETF book, each fund from its listing", 10.0)
    orig = FT.tickers
    FT.tickers = lambda u: pp.tickers("etf_book") if u == ETF else orig(u)
    FT.build(ETF)


def etf() -> None:
    out = os.path.join(HERE, "sip_etf.pkl")
    if os.path.exists(out):
        raise SystemExit("the ETF run has been done once already — see " + out)
    F.ENGINE_KEY[ETF] = ETF
    d = ss.load(ETF, holdout=True)
    r = ss.run(lambda c: H.style(c, "A0"), d)
    base = V._existing(d)
    pickle.dump(dict(run=r, base=base, at=datetime.now().isoformat(timespec="seconds")), open(out, "wb"))
    etf_report()


def etf_report() -> None:
    R = pickle.load(open(os.path.join(HERE, "sip_etf.pkl"), "rb"))
    r, base = R["run"], R["base"]
    print(f"══ ANUMAAN TREE on the ETF book, each fund from its listing (run {R['at']}) · {r.index[0]:%Y-%m} → "
          f"{r.index[-1]:%Y-%m}, {len(r)} months · names held {int(r['names'].min())}-{int(r['names'].max())}")
    for era, a, b in V.ALL_ERAS + (("ALL", None, None),):
        x = ss._era(r, a, b)
        if len(x) == 0:
            continue
        bs = {k: V.cagr(ss._era(v, a, b)) for k, v in base.items()}
        best = max(bs, key=bs.get)
        print(f"  {era} ({len(x)} months): tree {V.cagr(x):6.2f} · EW {bs['EW']:6.2f} ERC {bs['ERC']:6.2f} HRP {bs['HRP']:6.2f}"
              f" · over best ({best}) {V.cagr(x) - bs[best]:+.2f} · vol ÷ EW {x['ret'].std() / ss._era(base['EW'], a, b)['ret'].std():.2f}")


# ── the SIP ────────────────────────────────────────────────────────────────────────────────────────
def xirr(dates, flows) -> float:
    t = np.array([(d - dates[0]).days / 365.25 for d in dates])
    f = np.array(flows, dtype=float)
    return brentq(lambda x: float(np.sum(f / (1.0 + x) ** t)), -0.99, 10.0)


def sip(rets: pd.Series, end: pd.Timestamp) -> float:
    """XIRR of one unit a month into a book earning `rets` (indexed by contribution date), valued at `end`."""
    v = 0.0
    for r in rets.to_numpy(dtype=float):
        v = (v + 1.0) * (1.0 + r)
    dates = list(rets.index) + [end]
    return xirr(dates, [-1.0] * len(rets) + [v])


def series() -> dict:
    """Per universe: (style, EW, HRP) monthly net returns indexed by the rebalance date, and the period ends."""
    C = pickle.load(open(os.path.join(HERE, "custom_hrp_hold.pkl"), "rb"))
    FR = pickle.load(open(os.path.join(HERE, "fresh_test.pkl"), "rb"))
    E = pickle.load(open(os.path.join(HERE, "sip_etf.pkl"), "rb"))
    out = {}
    for u in ("nifty_50", "dow_30"):
        out[u] = (C["runs"][("A0", u)], C["base"][u]["EW"], C["base"][u]["HRP"], ss.load(u, holdout=True)["months"])
    import style_search_pit as P
    out["dow_pit"] = (C["runs"][("A0", "dow_pit")], C["base_pit"]["EW"], C["base_pit"]["HRP"],
                      pickle.load(open(P.PKL, "rb"))["months"])
    for u in ("nn50", "sp60"):
        out[u] = (FR["runs"][u], FR["base"][u]["EW"], FR["base"][u]["HRP"], ss.load(u, holdout=True)["months"])
    out[ETF] = (E["run"], E["base"]["EW"], E["base"]["HRP"], ss.load(ETF, holdout=True)["months"])
    return out


def bench_prices() -> pd.DataFrame:
    p = os.path.join(HERE, "sip_bench.pkl")
    if not os.path.exists(p):
        import yfinance as yf
        tk = sorted(set(BENCH.values()))
        raw = yf.download(tk, start=pp.START, end=pp.END, auto_adjust=True, progress=False, threads=True)["Close"]
        raw.index = pd.DatetimeIndex(raw.index).tz_localize(None).normalize()
        pickle.dump(raw, open(p, "wb"))
    return pickle.load(open(p, "rb"))


def run_sip() -> None:
    S, B = series(), bench_prices()
    print(f"══ SIP · one unit on the first trading day of each month · XIRR, %/yr · {datetime.now():%Y-%m-%d %H:%M}")
    rows = []
    for u, (st, ew, hrp, months) in S.items():
        idx = st.index
        nxt = dict(zip(months[:-1], months[1:]))
        ends = pd.Series([nxt[a] for a in idx], index=idx)                  # each period's end
        bp = B[BENCH[u]].dropna()
        px = lambda t: float(bp.loc[:t].iloc[-1]) if len(bp.loc[:t]) else np.nan      # noqa: E731
        br = pd.Series([px(e) / px(a) - 1.0 for a, e in zip(idx, ends)], index=idx)
        ok = br.notna() & np.isfinite(br)
        st, ew, hrp, br, ends = st["ret"][ok], ew["ret"].reindex(idx)[ok], hrp["ret"].reindex(idx)[ok], br[ok], ends[ok]
        full = {k: sip(s, ends.iloc[-1]) for k, s in (("tree", st), ("EW", ew), ("HRP", hrp), ("bench", br))}
        row = dict(universe=LABEL[u], bench=BENCH[u], start=f"{st.index[0]:%Y-%m}", months=len(st),
                   **{f"XIRR_{k}": round(100 * v, 2) for k, v in full.items()})
        for L in HORIZONS:
            dt, de = [], []
            for s0 in range(0, len(st) - L + 1):
                sl = slice(s0, s0 + L)
                e = ends.iloc[s0 + L - 1]
                xb = sip(br.iloc[sl], e)
                dt.append(sip(st.iloc[sl], e) - xb)
                de.append(sip(ew.iloc[sl], e) - xb)
            if dt:
                row[f"{L // 12}y_n"] = len(dt)
                row[f"{L // 12}y_tree−bench_median"] = round(100 * float(np.median(dt)), 2)
                row[f"{L // 12}y_tree_wins"] = f"{np.mean(np.array(dt) > 0):.0%}"
                row[f"{L // 12}y_EW−bench_median"] = round(100 * float(np.median(de)), 2)
                row[f"{L // 12}y_EW_wins"] = f"{np.mean(np.array(de) > 0):.0%}"
                row[f"{L // 12}y_tree−EW_median"] = round(100 * float(np.median(np.array(dt) - np.array(de))), 2)
        row["EATS"] = bool(full["tree"] > full["bench"] and all(
            float(str(row.get(f"{L // 12}y_tree_wins", "0%")).rstrip("%")) > 50 for L in HORIZONS if f"{L // 12}y_n" in row))
        rows.append(row)
    df = pd.DataFrame(rows).set_index("universe")
    pd.set_option("display.width", 250)
    print(df.T.to_string())
    pickle.dump(dict(table=df, at=datetime.now().isoformat(timespec="seconds")), open(os.path.join(HERE, "sip_result.pkl"), "wb"))


def check() -> None:
    d = [pd.Timestamp("2020-01-01") + pd.DateOffset(months=k) for k in range(13)]
    r = pd.Series(0.01, index=d[:-1])
    x = sip(r, d[-1])
    print(f"SIP at 1%/month for 12 months: XIRR {100 * x:.2f}%/yr (≈ (1.01^12 − 1) = 12.68%)")
    print(f"flat: {100 * sip(pd.Series(0.0, index=d[:-1]), d[-1]):.4f}%")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    {"build": build, "etf": etf, "sip": run_sip, "check": check, "etf_report": etf_report}[cmd]()

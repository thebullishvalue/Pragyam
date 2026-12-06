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

2b · THE ETF BOOK THROUGH ITS INDICES (added before either ETF run, once the build in 2 showed Yahoo prices most
    funds only from 2021-25: 27 funds, 26 rebalances from 2024-09). The funds stand in for indices with longer
    histories; each sleeve is the index a fund tracks, or the nearest one Yahoo carries. The seven funds with no
    such index are left out (MAKEINDIA, COMMOIETF, MODEFENCE, EVINDIA, ECAPINSURE, MOSMALL250, CHEMICAL); funds on
    near-identical indices share a sleeve (ITIETF, TNIDETF → IT · GROWWPOWER, OILIETF → Energy · PVTBANIETF → Bank ·
    HEALTHIETF → Pharma · MIDCAPIETF → Midcap 50 · MASPTOP50 → S&P 500): 21 sleeves —
        Nifty 50 ^NSEI · Nifty 500 ^CRSLDX · Midcap 50 ^NSEMDCP50 · Bank ^NSEBANK · PSU Bank ^CNXPSUBANK ·
        Financial Services NIFTY_FIN_SERVICE.NS · IT ^CNXIT · FMCG ^CNXFMCG · Auto ^CNXAUTO · Pharma ^CNXPHARMA ·
        Metal ^CNXMETAL · Energy ^CNXENERGY · Infra ^CNXINFRA · Realty ^CNXREALTY · MNC ^CNXMNC ·
        Consumption ^CNXCONSUM · PSE ^CNXPSE · Gold GOLDBEES.NS · Silver SI=F × INR=X ·
        Nasdaq 100 ^NDX × INR=X · S&P 500 ^GSPC × INR=X
    on the NSE calendar (the US and silver sleeves carried to it), Anumaan readings on each sleeve's own bars, the
    same build otherwise, 10 bp. The Indian sleeves are price indices — no dividends — so this universe's benchmark
    is the Nifty 50 price index ^NSEI (NIFTYBEES, with dividends, shown beside it). Run once, reported as in 2.
    Data fix before the run: ^NSEMDCP50 opens with two bars at its base value 1000 then jumps to 2804; a series is
    started after any ≥60% one-day move in its first 20 bars. It is not investable as it stands (it holds indices, not funds); it asks whether the style rotates such a book
    better than holding it equally, over 2012-26 rather than two years.

3 · THE SIP. One unit invested at the close of each rebalance day (the first trading day of the month) into the
    book, the whole book carried at the style's net monthly returns: V ← (V + 1)(1 + r). The benchmark SIP does
    the same into the universe's index fund, from its dividend-adjusted close on the same dates:
        Nifty 50 → NIFTYBEES.NS · Nifty Next 50 → JUNIORBEES.NS · Dow 30, and its point-in-time members → DIA
        S&P 60 → SPY · ETF book → NIFTYBEES.NS · ETF book through its indices → ^NSEI
    Purchase costs on the contributions are left out of both sides alike. Measured:
        FULL      XIRR of the SIP over the universe's whole run, style against benchmark
        ROLLING   every SIP of 60 and of 120 consecutive months: the median XIRR difference and the share of
                  windows the style beats the benchmark; the same for Equal Weight, to separate what the style
                  adds from what the universe adds.
    The style's series are the ones already run (research/custom_hrp_hold.pkl, research/fresh_test.pkl) and the
    two ETF runs above. "EATS THE BENCHMARK" means: full-period XIRR above the benchmark's AND a majority of rolling
    windows won at both horizons — reported per universe, with the survivorship of each stated:
        today's constituents (Nifty 50, Dow 30, Nifty Next 50, S&P 60): every style rides the survivors, and the
        index fund holds the names that fell out — Equal Weight is the control; the Dow's point-in-time members
        and the ETF book (both forms) carry no such bias.

PRE-STATED EXPECTATION. On today's constituents, Equal Weight and the style will both beat their index funds by a
wide margin — survivorship. On the Dow's actual members the style was +0.31%/yr over Equal Weight from 2020 and
Equal Weight's lead over DIA (a price-weighted index) is unknown. On the ETF book the trend tilt will lean to
whatever trended — recently gold and silver. A SIP weights later years more, so 2020+ (the style's best era
everywhere) counts more than in a lump sum.

RESULT (runs 2026-12-06; recorded after them)
═══════════════════════════════════════════════
ETF BOOK, FUNDS AS LISTED (2): Yahoo carries most funds only from 2021-25, so 27 funds, 25 months, 2024-09 → 2026-09.
    tree 6.15%/yr · EW 5.20 · ERC 6.80 · HRP 7.56 → −1.41 behind HRP, the best; vol ÷ EW 0.92. Too short to judge.
ETF BOOK THROUGH ITS INDICES (2b): 21 sleeves, 182 months, 2011-08 → 2026-09.
            tree    EW     ERC    HRP    over best
    E1      10.49   5.87  10.06  10.81   −0.32 (HRP)      29 months to 2013
    E2      10.39  10.67  10.73  10.37   −0.33 (ERC)      2014-19
    E3      19.55  17.20  17.91  17.07   +1.64 (ERC)      2020-26
    ALL     14.40  12.73  13.76  13.37   +0.64 (ERC)      vol ÷ EW 0.90
    Monthly differences, full span: over EW +1.26%/yr t 1.24 · over ERC +0.66 t 1.02 · over HRP +1.04 t 1.35 — none
    significant. Behind the best in both pre-2020 eras, ahead after, as on every universe before. Where it came from
    (active weight against EW × sleeve return, gross): the tree puts the four sleeves outside Indian equities on
    their own branches — Nasdaq 100, S&P 500, gold, silver, 27-28% of the book against EW's 19% — and they paid
    +1.6 of the +0.9%/yr in 2011-19 and +2.5 of the +2.0%/yr in 2020-26; the seventeen Indian sleeves, one tight
    cluster, cost. The lift is mostly an asset-class split the cluster tree makes — and gold, silver and the Nasdaq
    in rupees had an exceptional 2020-26 — not a trend skill inside the Indian sectors.

SIP (3) — XIRR %/yr, one unit a month                   tree   EW     HRP    bench  │ 5y: tree beats bench / EW │ 10y
    Nifty 50, today's        2009-26 vs NIFTYBEES       21.99  20.99  19.84  10.86  │ 100% / 86%   (154)        │ 100% / 97%
    Dow 30, today's          2007-26 vs DIA             18.48  16.71  14.07  11.81  │ 100% / 82%   (177)        │ 100% / 100%
    Nifty Next 50, today's   2009-26 vs JUNIORBEES      30.39  25.05  27.35  13.92  │ 100% / 97%   (154)        │ 100% / 100%
    S&P 60, today's          2005-26 vs SPY             20.66  19.20  15.09  13.19  │  99% / 60%   (199)        │ 100% / 88%
    Dow 30, actual members   2019-26 vs DIA             12.06  12.87  11.74  12.16  │  18% / 9%    (34)         │ —
    ETF book, as listed      2024-26 vs NIFTYBEES        7.11   7.12   8.61  −6.34  │ — too short
    ETF book via indices     2011-26 vs ^NSEI           15.71  14.18  14.17   9.75  │  85% / 85%   (123)        │ 100% / 100%
                                     vs NIFTYBEES       15.71  14.18  14.17  10.91  │  74% / 85%                │  94% / 100%
    (Nifty and Nifty Next 50 SIPs start 2009-01, when NIFTYBEES and JUNIORBEES prices begin on Yahoo.)

VERDICT
    On today's constituents the SIP "eats" every index fund by 7-16 points of XIRR — and so does Equal Weight of the
    same names (5-11 points): that gap is survivorship and equal weighting, which the index fund cannot have; the
    style's own share is the tree-over-EW column, +1.0 to +1.8 points (Nifty Next 50 +5.3, where one name, Adani
    Green, made most of it). On the Dow's actual members — the one stock test free of survivorship — the SIP does
    NOT eat DIA: 12.06 against 12.16, and trails Equal Weight (12.87); it wins 18% of 5-year SIPs against DIA and 9%
    against EW. Its lump-sum lead there (+0.17%/yr over EW, 2019-26) is one year, 2020 (+9.4 points), and a SIP puts
    more money into the later years, where it lagged (2023 −6.3, 2025 −4.2). On the ETF book through its indices the
    SIP does eat the Nifty — 15.71 against 9.75 (price index) and 10.91 (NIFTYBEES, with dividends the sleeves do not
    have), 85% / 100% of 5- / 10-year windows — and beats Equal Weight in 85% / 100%; but Equal Weight of the same 21
    sleeves also beats the Nifty, the style's own margin is +1.5 XIRR points and not significant (t 1.24), and it
    comes from holding more of the foreign and precious-metal sleeves during their best years. As listed, the ETF book has
    two years of prices and the style trailed HRP there.


Run:   python research/sip_test.py build | build_index | etf | etf_index | sip
"""
from __future__ import annotations

import os
import pickle
import sys
import time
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
import anumaan_axes as A                          # noqa: E402
import style_blends as sb                         # noqa: E402
import fresh_test as FT                           # noqa: E402

ETF, IDX = "etf_long", "etf_index"
BENCH = {"nifty_50": "NIFTYBEES.NS", "nn50": "JUNIORBEES.NS", "dow_30": "DIA", "dow_pit": "DIA",
         "sp60": "SPY", ETF: "NIFTYBEES.NS", IDX: "^NSEI"}
LABEL = {"nifty_50": "Nifty 50 (today's)", "nn50": "Nifty Next 50 (today's)", "dow_30": "Dow 30 (today's)",
         "dow_pit": "Dow 30 (actual members)", "sp60": "S&P 60 (today's)", ETF: "ETF book (funds as listed)",
         IDX: "ETF book via its indices"}
SLEEVES = {"NIFTY50": "^NSEI", "NIFTY500": "^CRSLDX", "MIDCAP50": "^NSEMDCP50", "BANK": "^NSEBANK",
           "PSUBANK": "^CNXPSUBANK", "FINSERV": "NIFTY_FIN_SERVICE.NS", "IT": "^CNXIT", "FMCG": "^CNXFMCG",
           "AUTO": "^CNXAUTO", "PHARMA": "^CNXPHARMA", "METAL": "^CNXMETAL", "ENERGY": "^CNXENERGY",
           "INFRA": "^CNXINFRA", "REALTY": "^CNXREALTY", "MNC": "^CNXMNC", "CONSUMPTION": "^CNXCONSUM",
           "PSE": "^CNXPSE", "GOLD": "GOLDBEES.NS", "SILVER_INR": "SI=F", "NDX_INR": "^NDX", "SPX_INR": "^GSPC"}
IN_USD = ("SILVER_INR", "NDX_INR", "SPX_INR")
HORIZONS = (60, 120)


# ── the ETF universe, long ─────────────────────────────────────────────────────────────────────────
def build() -> None:
    FT.FRESH[ETF] = ("ETF book, each fund from its listing", 10.0)
    orig = FT.tickers
    FT.tickers = lambda u: pp.tickers("etf_book") if u == ETF else orig(u)
    FT.build(ETF)


def build_index() -> None:
    """The ETF book through its indices (pre-registration 2b): research/fresh_test.build on the NSE calendar."""
    t0 = time.time()
    frames = pp.fetch(sorted(set(SLEEVES.values()) | {"INR=X"}))
    fx = frames.pop("INR=X")["close"]
    hol = pp.holiday_dates(frames)
    cal = frames["^NSEI"].index
    axes, closes = {k: {} for k in A.KEEP}, {}
    for name, t in SLEEVES.items():
        d = pp.clean(t, frames[t], hol)
        jump = d["close"].pct_change().abs().iloc[:20]
        if (jump >= 0.6).any():                          # a placeholder price at the head of the series (^NSEMDCP50)
            d = d.loc[jump[jump >= 0.6].index[-1]:]
        if name in IN_USD:
            f = fx.reindex(d.index).ffill(limit=5)
            d = d[f.notna()].copy()
            for c in ("open", "high", "low", "close"):
                d[c] = d[c] * f[f.notna()]
        a = A.axes_of(d)
        for k in A.KEEP:
            axes[k][name] = a[k]
        closes[name] = d["close"]
    panels = {k: pd.DataFrame(v).sort_index() for k, v in axes.items()}
    pickle.dump({"panels": panels, "meta": dict(universe=IDX, sleeves=SLEEVES, at=datetime.now().isoformat(timespec="seconds"))},
                open(os.path.join(HERE, f"anumaan_{IDX}.pkl"), "wb"))
    px = pd.DataFrame({k: v.reindex(v.index.union(cal)).ffill(limit=5).reindex(cal) for k, v in closes.items()})
    cols = np.array(px.columns)
    snaps = [(t, pd.DataFrame({"symbol": cols, "price": px.loc[t].to_numpy()})) for t in px.index]
    months = list(pd.Series(cal, index=cal).groupby([cal.year, cal.month]).first())
    pos = {d: i for i, d in enumerate(cal)}
    raw, snap, used, started = {k: {} for k in V.EXISTING}, {}, [], False
    for a in months:
        hist = snaps[max(0, pos[a] - (sb.PANEL - 1)): pos[a] + 1]
        w = {k: sb.raw(hist, sb.METHOD[k]) for k in V.EXISTING}
        if not started:
            if min(len(v) for v in w.values()) < sb.MIN_NAMES:
                continue
            started = True
        for k in w:
            raw[k][a] = w[k]
        snap[a] = snaps[pos[a]][1].set_index("symbol")
        used.append(a)
    full = dict(u=IDX, name="ETF book via its indices", cost=10.0, px=px, panels={}, months=used, raw=raw, snap=snap)
    pickle.dump(full, open(os.path.join(HERE, f"search_{IDX}_full.pkl"), "wb"))
    first = {k: f"{v.index[0]:%Y-%m}" for k, v in closes.items()}
    print(f"built {IDX}: {len(closes)} sleeves · {len(used)} rebalances {used[0]:%Y-%m-%d} → {used[-1]:%Y-%m-%d} · {time.time() - t0:.0f}s")
    print("  first bars:", first)


def etf(u: str = ETF) -> None:
    out = os.path.join(HERE, f"sip_{u}.pkl")
    if os.path.exists(out):
        raise SystemExit("this run has been done once already — see " + out)
    F.ENGINE_KEY[u] = u
    d = ss.load(u, holdout=True)
    r = ss.run(lambda c: H.style(c, "A0"), d)
    base = V._existing(d)
    pickle.dump(dict(run=r, base=base, at=datetime.now().isoformat(timespec="seconds")), open(out, "wb"))
    etf_report(u)


def etf_report(u: str = ETF) -> None:
    R = pickle.load(open(os.path.join(HERE, f"sip_{u}.pkl"), "rb"))
    r, base = R["run"], R["base"]
    print(f"══ ANUMAAN TREE on the {LABEL[u]} (run {R['at']}) · {r.index[0]:%Y-%m} → "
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

    out = {}
    for u in ("nifty_50", "dow_30"):
        out[u] = (C["runs"][("A0", u)], C["base"][u]["EW"], C["base"][u]["HRP"], ss.load(u, holdout=True)["months"])
    import style_search_pit as P
    out["dow_pit"] = (C["runs"][("A0", "dow_pit")], C["base_pit"]["EW"], C["base_pit"]["HRP"],
                      pickle.load(open(P.PKL, "rb"))["months"])
    for u in ("nn50", "sp60"):
        out[u] = (FR["runs"][u], FR["base"][u]["EW"], FR["base"][u]["HRP"], ss.load(u, holdout=True)["months"])
    for u in (ETF, IDX):
        E = pickle.load(open(os.path.join(HERE, f"sip_{u}.pkl"), "rb"))
        out[u] = (E["run"], E["base"]["EW"], E["base"]["HRP"], ss.load(u, holdout=True)["months"])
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
    pairs = [(u, BENCH[u]) for u in S] + [(IDX, "NIFTYBEES.NS")]     # the index book also against the fund
    for u, bt in pairs:
        st, ew, hrp, months = S[u]
        idx = st.index
        nxt = dict(zip(months[:-1], months[1:]))
        ends = pd.Series([nxt[a] for a in idx], index=idx)                  # each period's end
        bp = B[bt].dropna()
        px = lambda t: float(bp.loc[:t].iloc[-1]) if len(bp.loc[:t]) else np.nan      # noqa: E731
        br = pd.Series([px(e) / px(a) - 1.0 for a, e in zip(idx, ends)], index=idx)
        ok = br.notna() & np.isfinite(br)
        st, ew, hrp, br, ends = st["ret"][ok], ew["ret"].reindex(idx)[ok], hrp["ret"].reindex(idx)[ok], br[ok], ends[ok]
        full = {k: sip(s, ends.iloc[-1]) for k, s in (("tree", st), ("EW", ew), ("HRP", hrp), ("bench", br))}
        row = dict(universe=LABEL[u] + ("" if bt == BENCH[u] else " · vs " + bt), bench=bt, start=f"{st.index[0]:%Y-%m}", months=len(st),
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
                row[f"{L // 12}y_tree_beats_EW"] = f"{np.mean(np.array(dt) > np.array(de)):.0%}"
        wins = [float(str(row[f"{L // 12}y_tree_wins"]).rstrip("%")) for L in HORIZONS if f"{L // 12}y_n" in row]
        row["EATS"] = ("too short" if not wins else
                       "yes" if full["tree"] > full["bench"] and all(w > 50 for w in wins) else "no")
        rows.append(row)
    df = pd.DataFrame(rows).set_index("universe")
    pd.set_option("display.width", 250)
    print(df.T.to_string())
    pickle.dump(dict(table=df, at=datetime.now().isoformat(timespec="seconds")), open(os.path.join(HERE, "sip_result.pkl"), "wb"))


def explain() -> None:
    """After the runs: what the style did in the index book — monthly t against EW and ERC, and which sleeves paid."""
    R = pickle.load(open(os.path.join(HERE, f"sip_{IDX}.pkl"), "rb"))
    r, base = R["run"]["ret"], {k: v["ret"] for k, v in R["base"].items()}
    for k in ("EW", "ERC", "HRP"):
        x = (r - base[k]).dropna()
        print(f"  tree − {k}: {1200 * x.mean():+.2f}%/yr (monthly mean ×12) · t {x.mean() / x.std() * np.sqrt(len(x)):.2f} · {len(x)} months")
    F.ENGINE_KEY[IDX] = IDX
    d = ss.load(IDX, holdout=True)
    px, months = d["px"], d["months"]
    rows = []
    for a, b in zip(months[:-1], months[1:]):
        c = ss.Ctx(d, a)
        w = pd.Series(H.style(c, "A0"), dtype=float)
        w = sb.cut(w[w.index.isin(c.priced)].clip(lower=0).sort_values(ascending=False, kind="stable"), None)
        e = pd.Series(1.0 / len(c.priced), index=list(c.priced))
        ret = px.loc[b] / px.loc[a] - 1.0
        act = w.reindex(px.columns, fill_value=0.0) - e.reindex(px.columns, fill_value=0.0)
        rows.append(dict(date=a, **{f"w_{k}": v for k, v in w.reindex(px.columns, fill_value=0.0).items()},
                         **{f"c_{k}": v for k, v in (act * ret.fillna(0.0)).items()}))
    D = pd.DataFrame(rows).set_index("date")
    for era, a0, b0 in (("2011-19", None, "2020-01-01"), ("2020-26", "2020-01-01", None)):
        x = ss._era(D, a0, b0)
        yrs = len(x) / 12
        c = x.filter(like="c_").sum() / yrs * 100
        w = x.filter(like="w_").mean() * 100
        t = pd.DataFrame({"avg_weight_%": w.values, "active_contrib_%/yr": c.values},
                         index=[k[2:] for k in w.index]).sort_values("active_contrib_%/yr")
        print(f"  {era}: active contribution against Equal Weight by sleeve (sum {c.sum():+.2f}%/yr, gross)")
        print(t.round(2).to_string())


def check() -> None:
    d = [pd.Timestamp("2020-01-01") + pd.DateOffset(months=k) for k in range(13)]
    r = pd.Series(0.01, index=d[:-1])
    x = sip(r, d[-1])
    print(f"SIP at 1%/month for 12 months: XIRR {100 * x:.2f}%/yr (≈ (1.01^12 − 1) = 12.68%)")
    print(f"flat: {100 * sip(pd.Series(0.0, index=d[:-1]), d[-1]):.4f}%")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    {"build": build, "build_index": build_index, "etf": etf, "etf_index": lambda: etf(IDX), "sip": run_sip,
     "check": check, "explain": explain, "etf_report": etf_report, "etf_index_report": lambda: etf_report(IDX)}[cmd]()

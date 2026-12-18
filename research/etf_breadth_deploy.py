"""
research/etf_breadth_deploy.py — buying the ETF book on breadth washouts: a fixed sum into every style each time the
whole market's A/D ratio closes below 0.3, every purchase held, and the holding taken apart.

THE QUESTION (owner, 2026-12-18)
    "Do a study analysis on ETF for me, using the index data of etf we have, we deploy a fixed sum using all the
    portfolio styles whenever on the day the ad ratio from vyapti data (total market) is below 0.3, and as such curate
    a portfolio holding and then do an intense portfolio holding analysis of advanced mathematical and statistical
    rigour." Then, on the plan: "on top of your analysis metrics also do the below if missing" — the eight metric
    families of section 5, all of which are measured.

PRE-REGISTRATION (written and committed before any return of the program, of its controls or of the holding is
computed; the data build below computes none)
═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════

1 · DATA
    BOOK      research/sip_test.py's ETF book through its indices (its pre-registration 2b): the same 21 sleeves and
              the same build — research/pragyam_panels clean, the ^NSEMDCP50 head fix, silver and the two US indices
              in rupees (× INR=X), the NSE calendar (^NSEI's sessions), a sleeve carried at most 5 sessions — fetched
              afresh to 2026-12-17. The Indian sleeves are price indices (no dividends); gold is GOLDBEES. It holds
              indices, not funds: not investable as it stands, as in sip_test.
    TRIGGER   Vyapti's A/D Ratio (advances ÷ declines, Vyapti breadth/indicators.oscillators) on its whole-market
              universe, India Market · NSE ALL: every main-board company's session as NSE's bhavcopy recorded it,
              point-in-time, delisted companies included, read from the archive kept in thebullishvalue/vyapti-data
              by Vyapti's own code (bhavcopy.load_archive → to_matrices(shares_only=True) → indicators.compute_panel).
              2016-07-19 → 2026-12-17, 2,571 sessions, a median 1,686 companies a session. Known before this was
              written, because the count decides what can be tested (no return was looked at): 266 sessions below
              0.3, in every calendar year, falling in 38 selloffs when a trigger more than 20 sessions after the
              previous one starts a new selloff. A/D < 0.3 means decliners were more than 77 % of the companies that
              moved.
    WINDOW    Trigger sessions 2016-07-19 → 2026-12-16 (each needs a next session to buy on); every value is read at
              the close of END = 2026-12-17, the last session both the archive and the book have.
    OTHER     Nifty 50 (^NSEI) and Nifty 500 (^CRSLDX), price indices like the book. NSE's own index closes (the
              vyapti-data index archive) for the factors of 5.7. NSE's bhavcopy volumes and Yahoo's daily highs and
              lows of the funds for 5.8.

2 · THE PROGRAM — one per style: Equal Weight, ERC, HRP
    At the close of every session t with A/D < 0.3 the style curates the book from the 400 sessions ending t
    (research/style_blends.raw, then cut(·, None): the whole book, the app's 10 % cap per position), and ₹1,00,000
    buys it at the close of the next session (the A/D figure exists only after t's close), less 10 bp. Every tranche
    is held to END: never sold, never rebalanced. The holding is the sum of all tranches' units: 266 tranches,
    ₹2.66 crore per style. The same with only the first trigger of each of the 38 selloffs ("once per selloff") is
    reported beside it and decides nothing.

3 · CONTROLS
    C1 RANDOM DAYS        the same style and the same number of tranches, on sessions drawn uniformly without
                          replacement from the window's sessions: 10,000 draws.
    C2 SHIFTED CALENDAR   the trigger calendar shifted circularly by every offset 1 … n−1 over the window's n
                          sessions — all of them, an exact permutation distribution that keeps the triggers' count,
                          clustering and spacing and moves only their dates.
    C3 SAME DAYS, INDEX   the same flows on the same dates into Nifty 50 and into Nifty 500.
    C4 MONTHLY SIP        the same ₹2.66 crore in equal parts on the first session of each month after the window
                          opens (2016-08 → 2026-12), into the same style.
    C5 EQUAL WEIGHT       the baseline style (H3, and the benchmark of Brinson-Fachler).
    Each style's weights are computed once for every session of the window; C1, C2 and the event study read them.

4 · HYPOTHESES (α = 5 %; Holm across the three styles within each hypothesis)
    H1 TIMING   The program's XIRR beats the shifted calendars': one-sided p = the share of C2's n−1 programs whose
                XIRR is at least the program's. C1 reported beside it. Event study, the same test on the mean forward
                return of the tranches at 21, 63, 126, 252 and 504 sessions against the mean over every session of the
                window (only tranches whose horizon is complete count), with a 95 % interval for the difference from a
                stationary block bootstrap (Politis-Romano, mean block 63 sessions, 5,000 draws). XIRR and 252 sessions
                are the primary readings; the other horizons are reported.
    H2 OVER THE INDEX   Each program against C3 Nifty 50 on the same flows: the daily difference of the two
                time-weighted returns, Newey-West t (lag 10), two-sided.
    H3 STYLE    ERC and HRP against Equal Weight on the same flows: the H2 test.
    H4 DOSE     Deeper washouts pay more: Spearman ρ between a tranche's A/D and its 252-session forward return is
                below 0, one-sided, its 95 % interval from resampling the 38 selloffs whole (cluster bootstrap,
                5,000 draws); the mean by bin (≤ 0.1, 0.1-0.2, 0.2-0.3) shown.
    ROBUSTNESS (decides nothing): eras 2016-19, 2020-22, 2023-26; the program without March 2020; once per selloff.

5 · THE HOLDING — every measure per style at END, and month by month along the way where a measure has a path.
    Risk geometry reads the sleeves' weekly (Friday) log returns over the 156 weeks to END, Ledoit-Wolf shrunk, with the
    whole window (2016-07 → END) beside it: weekly, because silver and the US sleeves close after India and daily
    correlations understate their co-movement. Measures about days (VaR, drawdowns, tracking error, variance ratios,
    Hurst, transfer entropy) read daily returns. The holding's return path is its time-weighted return from the first
    purchase (purchases are flows, not returns). GROUPS (Theil, Brinson-Fachler, group HHI): Indian broad — Nifty 50,
    Nifty 500, Midcap 50 · Indian sectors — the 14 sector and theme indices · precious metals — gold, silver · US
    equity — Nasdaq 100, S&P 500.

    5.1 WEIGHT GEOMETRY & CONCENTRATION
        HHI · effective N = 1/HHI · Shannon H, efficiency H/ln N, entropy effective N exp(H) (Hill number of order 1)
        · Gini and the Lorenz curve · KL divergence of the weights from 1/N and from inverse volatility · Theil index,
        split into within- and between-group · top 1, 3 and 5 share, bottom-half share.
    5.2 VOLATILITY, COVARIANCE & TRUE DIVERSIFICATION
        Diversification ratio (Choueifaty-Coignard) · MCTR, CTR and %CTR · risk-based effective N (1/HHI and exp(H)
        of %CTR) · effective number of bets (Meucci: entropy of the variance shares on the principal components) ·
        absorption ratio (Kritzman: the top ⌈N/5⌉ = 5 eigenvalues' share of variance), rolling 252 sessions, and its
        standardised shift (15-session mean less the 252-session mean, over the 252-session s.d.), read also on the
        trigger sessions against the rest · average pairwise correlation — all weeks, weeks the holding rose, weeks
        it fell; equal- and weight-weighted · correlation dispersion (s.d. of the pairwise correlations).
    5.3 CROSS-SECTIONAL RETURN & ATTRIBUTION — across the 21 sleeves, each sleeve's return on its own cost
        Mean, median, s.d., min, max, skewness, excess kurtosis · Spearman ρ between weight (cost share; END weight)
        and return · hit rate: share of sleeves above 0, and above Nifty 50 bought with that sleeve's own flows ·
        payoff ratio (mean winner ÷ |mean loser|) · cross-sectional Omega at 0 and at Nifty 50's same-flow return ·
        contribution to return against %CTR · Brinson-Fachler on the four groups against Equal Weight's holding
        (same flows, on cost: allocation + selection + interaction = the gap exactly).
    5.4 TAIL RISK, ASYMMETRY & DRAWDOWN
        VaR at 95 and 99 %: historical, normal and Cornish-Fisher · CVaR / expected shortfall at 95 and 99 % and
        component CVaR (END weights on the sleeves' daily returns over the window; components sum to the CVaR) ·
        Ulcer index and Pain index · maximum drawdown and its recovery (sessions to the trough, to the old peak) ·
        downside beta (weeks Nifty 50 fell) · up- and down-capture (months, geometric) · lower-tail dependence: the
        chance the holding is in its worst 10 % (and 5 %) of weeks when Nifty 50 is in its own.
    5.5 NETWORK THEORY & TOPOLOGY — on the sleeves' correlation, d = √(2(1 − ρ))
        Minimum spanning tree (edges, length, hubs) · HRP's single-linkage tree: quasi-diagonal order and clusters,
        the holding's weight by cluster · eigenvector centrality (|ρ|) and betweenness (on the MST), and the holding's
        weight-averaged centrality · persistent homology of the Vietoris-Rips filtration: β0 and β1 bars (ripser).
    5.6 INFORMATION THEORY & TIME-SERIES DYNAMICS
        Mutual information (quantile-binned, Miller-Madow corrected, against 200 shuffles; beside the Gaussian
        −½ ln(1 − ρ²), so the non-linear part shows) between the holding and Nifty 50 and between sleeves · transfer
        entropy (3 quantile bins, lag 1, daily, 200 shuffled-source surrogates): net flow per sleeve; A/D → Nifty 50
        and A/D → the holding · Lo-MacKinlay variance ratios at q = 2, 5, 10, 20, heteroskedasticity-robust z ·
        Hurst exponent, Anis-Lloyd corrected R/S and DFA.
    5.7 FACTOR EXPOSURE & BENCHMARK OVERLAP
        Active share against 1/N, Equal Weight's holding and Nifty 50 · tracking error and information ratio against
        C3 Nifty 50 (daily time-weighted) · weekly loadings, Newey-West, on Market (Nifty 500), Size (Smallcap 250 −
        Nifty 100), Value (Nifty50 Value 20 − Nifty 50), Momentum (Alpha 50 − Nifty 100) and Quality (Quality 30,
        renamed Nifty100 Quality 30 in July 2018, chained; − Nifty 100), from NSE's index archive — the longest NSE
        series of each kind that covers the window — and again with Gold and US equity (S&P 500 in ₹) added, since
        the book holds both · variance decomposition β_k·cov(f_k, r)/var(r), summing to R² · effective factor count
        (1/HHI of those shares) and the group HHI.
    5.8 OPERATIONAL, LIQUIDITY & SIZING HYGIENE
        Days to liquidate each sleeve through its most liquid mapped fund (sip_test 2b's map; FUNDS below) at 20 % of
        its 20-session average traded value from NSE's bhavcopy · liquidity-adjusted VaR (Bangia et al.: VaR + ½ Σ
        V_i(μ_s,i + 2.33 σ_s,i), spreads by Corwin-Schultz from the fund's daily highs and lows over 60 sessions) ·
        annual turnover (purchases ÷ average holding; nothing is sold) against marginal alpha (XIRR over C2's median
        and over C3 Nifty 50) · deviation of the END weights from Equal Weight, inverse volatility, ERC and half-Kelly
        (long-only, fully invested, μ shrunk to the grand mean, James-Stein): L1/2 (active share), L2, KL.

PRE-STATED EXPECTATION. A session when more than three in four moving companies fell is usually inside a selloff, and
a year after one the market has more often been higher than a year after an average day — but ten years hold only 38
selloffs, so intervals will be wide, and 2016-26 was a strong decade for Indian equities, so most of any program's gain
is the market's. Held to one end date, every tranche's timing edge is diluted by the years it sits: H1 on XIRR is likely
weak even if 252-session returns lean positive. H2: the gold, silver and US sleeves lifted every style in 2020-26
(sip_test), so the styles likely lead Nifty 50, not significantly. H3: ERC and HRP within noise of Equal Weight, with
shallower drawdowns. H4: no view.

RESULT — recorded after the single run.
"""
from __future__ import annotations

import datetime as dt
import glob
import os
import pickle
import shutil
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "candidates"))
sys.path.insert(0, os.path.dirname(HERE))

import pragyam_panels as pp                       # noqa: E402
import style_blends as sb                         # noqa: E402
from sip_test import IN_USD, SLEEVES              # noqa: E402

VYAPTI_SRC = os.environ.get("VYAPTI_SRC", "/home/user/thebullishvalue/vyapti")
VYAPTI_DATA = os.environ.get("VYAPTI_DATA", "/home/user/vyapti-data")
CACHE = os.path.join(HERE, ".cache", "vyapti")              # the merged archive Vyapti reads (git-ignored)
DATA = os.path.join(HERE, "etf_breadth_data.pkl")
WEIGHTS = os.path.join(HERE, "etf_breadth_weights.pkl")
RUN = os.path.join(HERE, "etf_breadth_run.pkl")

FETCH_START, END = "2005-01-01", pd.Timestamp("2026-12-17")
WIN_START = pd.Timestamp("2016-07-19")
THRESHOLD, AMOUNT, COST_BP = 0.3, 100_000.0, 10.0
SELLOFF_GAP = 20
STYLES = ("EW", "ERC", "HRP")
GROUPS = {"Indian broad": ("NIFTY50", "NIFTY500", "MIDCAP50"),
          "Indian sectors": ("BANK", "PSUBANK", "FINSERV", "IT", "FMCG", "AUTO", "PHARMA", "METAL", "ENERGY",
                             "INFRA", "REALTY", "MNC", "CONSUMPTION", "PSE"),
          "Precious metals": ("GOLD", "SILVER_INR"),
          "US equity": ("NDX_INR", "SPX_INR")}
# Each sleeve's funds (sip_test 2b's map from the app's ETF_UNIVERSE; CPSEETF is the nearest fund to the PSE index).
FUNDS = {"NIFTY50": ("NIFTYIETF",), "NIFTY500": ("MONIFTY500",), "MIDCAP50": ("MIDCAPIETF",), "BANK": ("PVTBANIETF",),
         "PSUBANK": ("PSUBNKIETF",), "FINSERV": ("FINIETF",), "IT": ("ITIETF", "TNIDETF"), "FMCG": ("FMCGIETF",),
         "AUTO": ("AUTOIETF",), "PHARMA": ("HEALTHIETF",), "METAL": ("METALIETF",),
         "ENERGY": ("OILIETF", "GROWWPOWER"), "INFRA": ("INFRAIETF",), "REALTY": ("MOREALTY",), "MNC": ("MNC",),
         "CONSUMPTION": ("CONSUMIETF",), "PSE": ("CPSEETF",), "GOLD": ("GOLDIETF",), "SILVER_INR": ("SILVERIETF",),
         "NDX_INR": ("MON100",), "SPX_INR": ("MASPTOP50",)}
FACTOR_INDICES = ("NIFTY 50", "NIFTY 100", "NIFTY 500", "NIFTY SMALLCAP 250", "NIFTY50 VALUE 20", "NIFTY ALPHA 50",
                  "NIFTY QUALITY 30", "NIFTY100 QUALITY 30", "NIFTY TOTAL MARKET")


# ══ DATA ═════════════════════════════════════════════════════════════════════════════════════════════════════════════
def _yahoo(tickers: list, start: str, end: str) -> dict:
    """pragyam_panels.fetch, one ticker at a time (Yahoo refuses threaded batches from here)."""
    import yfinance as yf
    out = {}
    for t in tickers:
        for attempt in range(4):
            raw = yf.download(t, start=start, end=end, auto_adjust=False, progress=False, threads=False)
            if raw is not None and len(raw):
                break
            time.sleep(2 ** attempt)
        if raw is None or not len(raw):
            raise RuntimeError(f"Yahoo returned nothing for {t}")
        if isinstance(raw.columns, pd.MultiIndex):
            raw = raw.xs(t, axis=1, level=1)
        d = pd.DataFrame({k.lower().replace(" ", "_"): pd.to_numeric(raw[k], errors="coerce")
                          for k in ("Open", "High", "Low", "Close", "Adj Close", "Volume")})
        d.index = pd.DatetimeIndex(d.index).tz_localize(None).normalize()
        out[t] = d[~d.index.duplicated(keep="last")].dropna(subset=["close"]).sort_index()
    return out


def _vyapti():
    """Vyapti's modules, reading the vyapti-data archive merged into the one store each of its loaders keeps."""
    root = os.path.join(CACHE, "nse_bhavcopy")
    os.makedirs(root, exist_ok=True)
    for store, holidays in (("sessions_v2", "holidays.txt"), ("indices", "index_holidays.txt")):
        f = os.path.join(root, f"{store}.parquet")
        if not os.path.exists(f):
            shards = sorted(glob.glob(os.path.join(VYAPTI_DATA, "archive", store, "*.parquet")))
            if not shards:
                raise SystemExit(f"no {store} shards under {VYAPTI_DATA}/archive — clone thebullishvalue/vyapti-data")
            df = pd.concat([pd.read_parquet(s) for s in shards], ignore_index=True).drop_duplicates()
            key = ["date", "isin"] if "isin" in df.columns else ["date", "index"]
            df.sort_values(key).reset_index(drop=True).to_parquet(f, index=False)
            shutil.copy(os.path.join(VYAPTI_DATA, "archive", store, "holidays.txt"), os.path.join(root, holidays))
    os.environ["VYAPTI_CACHE"] = CACHE
    sys.path.insert(0, VYAPTI_SRC)
    from breadth import bhavcopy, indicators
    return bhavcopy, indicators


def build() -> None:
    """Everything the study reads, before any return of it is computed: the book, the A/D panel, the factor indices
    and the funds' liquidity."""
    t0 = time.time()
    bhav, ind = _vyapti()
    nothing = (lambda *a, **k: None)                    # read the archive only; never fetch from NSE here
    long = bhav.load_archive((WIN_START - dt.timedelta(days=10)).date(), END.date(), fetch=nothing, workers=1)
    m = bhav.to_matrices(long, shares_only=True)
    panel = ind.compute_panel(m.index, m.returns)
    panel = panel.loc[WIN_START:END]
    idx_long = bhav.load_index_archive((WIN_START - dt.timedelta(days=10)).date(), END.date(), fetch=nothing, workers=1)
    nse_idx = pd.DataFrame({n: bhav.index_series(idx_long, n) for n in FACTOR_INDICES}).loc[:END]

    # Funds: NSE's own volumes for the last 60 sessions; Yahoo's highs and lows for the spread estimate.
    etf = long[~long["isin"].astype(str).str.startswith("INE")].copy()
    etf["date"] = pd.to_datetime(etf["date"])
    syms = sorted({f for v in FUNDS.values() for f in v})
    etf = etf[etf["symbol"].isin(syms) & (etf["date"] > END - pd.Timedelta(days=120))]
    fund_bhav = {s: g.set_index("date")[["close", "volume"]].sort_index() for s, g in etf.groupby("symbol")}
    fund_ohlc = _yahoo([f"{s}.NS" for s in syms], (END - pd.Timedelta(days=150)).strftime("%Y-%m-%d"),
                       (END + pd.Timedelta(days=1)).strftime("%Y-%m-%d"))

    # The book, as research/sip_test.build_index builds it, to END.
    frames = _yahoo(sorted(set(SLEEVES.values()) | {"INR=X"}), FETCH_START, (END + pd.Timedelta(days=1)).strftime("%Y-%m-%d"))
    fx = frames.pop("INR=X")["close"]
    hol = pp.holiday_dates(frames)
    cal = frames["^NSEI"].index[frames["^NSEI"].index <= END]
    closes, ohlc = {}, {}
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
        closes[name] = d["close"]
        ohlc[name] = d
    px = pd.DataFrame({k: v.reindex(v.index.union(cal)).ffill(limit=5).reindex(cal) for k, v in closes.items()})
    bench = pd.DataFrame({k: frames[t]["close"].reindex(cal) for k, t in (("NIFTY50", "^NSEI"), ("NIFTY500", "^CRSLDX"))})
    pickle.dump(dict(px=px, bench=bench, ad=panel, nse_idx=nse_idx, fund_bhav=fund_bhav, fund_ohlc=fund_ohlc,
                     raw_frames={k: v for k, v in frames.items()}, fx=fx, set_aside=m.set_aside,
                     at=dt.datetime.now().isoformat(timespec="seconds")), open(DATA, "wb"))
    ad = panel["AD_Ratio"]
    print(f"book: {px.shape[1]} sleeves, {len(px)} sessions {px.index[0]:%Y-%m-%d} → {px.index[-1]:%Y-%m-%d}; "
          f"first priced {px.apply(lambda s: s.first_valid_index()).max():%Y-%m-%d}")
    print(f"A/D: {len(ad)} sessions {ad.index[0]:%Y-%m-%d} → {ad.index[-1]:%Y-%m-%d}; below {THRESHOLD}: "
          f"{int((ad < THRESHOLD).sum())}; median companies {int(panel['Total'].median())}")
    print("NSE indices:", {k: f"{v.first_valid_index():%Y-%m-%d}" for k, v in nse_idx.items()})
    print("funds on the bhavcopy:", {k: len(v) for k, v in fund_bhav.items()})
    print(f"built in {time.time() - t0:.0f}s → {DATA}")


# ══ WEIGHTS — every style, every session of the window ═══════════════════════════════════════════════════════════════
_SNAPS: list = []


def _weights_at(i: int) -> dict:
    hist = _SNAPS[max(0, i - (sb.PANEL - 1)): i + 1]
    return {k: sb.cut(sb.raw(hist, sb.METHOD[k]).sort_values(ascending=False, kind="stable"), None) for k in STYLES}


def weights() -> None:
    """Each style's curated book at the close of every session of the window (C1, C2 and the event study draw from
    these; the program reads the trigger sessions')."""
    import multiprocessing as mp
    global _SNAPS
    D = pickle.load(open(DATA, "rb"))
    px = D["px"]
    cols = np.array(px.columns)
    _SNAPS = [(t, pd.DataFrame({"symbol": cols, "price": px.loc[t].to_numpy()})) for t in px.index]
    days = [i for i, t in enumerate(px.index) if WIN_START <= t < END]
    t0 = time.time()
    with mp.get_context("fork").Pool(os.cpu_count()) as pool:
        out = pool.map(_weights_at, days, chunksize=16)
    W = {k: pd.DataFrame({px.index[i]: o[k] for i, o in zip(days, out)}).T.reindex(columns=cols).fillna(0.0)
         for k in STYLES}
    pickle.dump(dict(W=W, at=dt.datetime.now().isoformat(timespec="seconds")), open(WEIGHTS, "wb"))
    print(f"weights: {len(days)} sessions × {len(STYLES)} styles in {time.time() - t0:.0f}s; "
          + " · ".join(f"{k} names/day {float((v > 0).sum(axis=1).mean()):.1f} max {float(v.max().max()):.3f}"
                       for k, v in W.items()))


if __name__ == "__main__":
    {"build": build, "weights": weights}[sys.argv[1]]()

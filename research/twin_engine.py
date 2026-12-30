"""
research/twin_engine.py — a style learned from the funds' own data: half strong funds that move apart, half the most
diversified mix.

THE QUESTION (owner, 2026-12-30): "let's reverse engineer a style from the raw data analysis, you have funds indices
history ... find me style that beats the current. Understand and absorb the fund data ... Iterate until you find one"

NEW DATA. The index behind each of the 30 ETFs of the app's list, TOTAL RETURN (dividends in), from NSE's index site:
26 Indian indices, 23 of them from 2006 or earlier; gold, silver, Nasdaq 100 (QQQ) and the S&P top 50 (XLG, before it
SPY) in rupees, the US close taken the next Indian session. Earlier hunts used 21 price indices, mostly from 2011.
And 49 US industries, daily, 1926 → 2026-10 (Kenneth French's library), used by no study here. One fault removed: NSE's
Metal index steps +32 % on 2006-11-21 alone.

THE SPLIT, fixed before any reading
    STUDY  LIST30 2006-05 → 2016-12 and US49 1927-08 → 1969-12: explored freely, about 60 designs in three rounds
    EXAM   LIST30 2017-01 → 2026-12, US49 1970-01 → 2026-10, and the ETFs' own closes from 2023-02 (ranked_funds.py)

WHAT THE STUDY PERIOD TAUGHT
    · Trend carries on. Ten trend readings rank next month's returns: mean rank correlation 0.06-0.09 on LIST30
      (t 1.6-2.7), 0.045-0.073 on US49 (t 4-7), there still 0.09-0.14 a year ahead. Buying the fallen lost on both.
    · Timing the whole book did not work: no reading of its trend, breadth or volatility sorted its next month alike on
      both sets.
    · One force moves 65 % of LIST30; only gold, silver and the two US funds stand apart (correlation 0.06-0.23).
    · All 22 trend designs beat ERC's return on both sets. Taking strong funds that also move apart did best on LIST30
      (14.8 % against HRP's 13.4). The most diversified mix had the smallest fall (−35 % against −42 %).

THE STYLE, TWIN ENGINE — one design, frozen; the middle of a plateau (10-15 funds, a third to two thirds), not its peak
    A  strong and apart: score each fund by the mean of its ranks on ten trend readings (3, 6, 12, 6-1, 12-1 month
       returns, market-adjusted trend with and without the last month, nearness to the 52-week high, price over its
       200-day mean, return per unit of risk). Take the best; then, eleven times, the fund with the highest score rank
       less its mean correlation with those already taken. Weight the twelve by equal risk.
    B  most diversified: the long-only weights with the highest ratio of the funds' average risk to the mix's risk
       (Choueifaty & Coignard 2008), the covariance shrunk a tenth to its diagonal.
    Half in each, 252 sessions, 10 % at most a fund in each half, re-formed each month.
    STUDY, 20 bp:           CAGR   XIRR  Sharpe  maxDD   12m held       US49: CAGR  Sharpe
        Twin Engine         14.5   15.2   0.89   −40.1     17.0               12.7    0.65
        best live (HRP)     13.4   14.6   0.79   −42.4     17.5   (ERC)       10.5    0.56

PRE-REGISTRATION (committed before the exam is opened; one style, one run)
    E1  LIST30: ahead of the best of EW, ERC, HRP and REVERSAL on each of CAGR, SIP XIRR, Sharpe and maximum drawdown
    E2  US49: ahead of the best on CAGR, SIP XIRR and Sharpe, and a t of the monthly excess over the best by CAGR ≥ 1.65
        (Newey-West, 3 lags)
    E3  the ETFs' own closes: ahead of the best on CAGR
    WINNER = E1, E2 and E3 · 20 bp a side for every style.
    DESCRIBED: each engine alone, halves, 40 bp, bought once and held 12 months, what it holds now.
    NOT FRESH: which families did well on Indian indices in 2011-26 is known from earlier hunts here (trend alone did
    not beat ERC). US49 after 1969 has not been read here, though momentum in US industries is well documented to 1998.
    WARNING FROM THE STUDY: against HRP on LIST30 it led by 3.5 points a year to 2011 and trailed by 1.8 after; t +0.61.
EXPECTATION, stated now: E2 passes on return; E1 on all four measures at once is a high bar, and drawdown or 2020-25,
where trend readings faltered, is the likeliest place to fail.

RESULT (run once 2026-12-30) — E1 PASS, E2 FAIL, E3 PASS: NO WINNER by the rule above
    20 bp, month-end        CAGR   XIRR  Sharpe  maxDD   12m held
    LIST30 2017-01 on
        Twin Engine         19.6   20.4   1.43   −19.3     21.8
        ERC / HRP           18.2   18.9   1.28   −22.2     20.0   /  18.0 · 18.5 · 1.31 · −20.0 · 19.9
    ETFs 2023-02 on
        Twin Engine         23.1   20.3   2.01    −7.3     26.5
        ERC / HRP           21.4   18.4   1.85   −10.2     23.2   /  21.3 · 17.9 · 1.81 · −10.0 · 23.1
    US49 1970-01 on
        Twin Engine         11.6   11.8   0.77   −49.6     13.6   (engine A alone 13.3 · 13.5 · 0.85 · −48.6)
        EW / ERC            11.5   12.1   0.70   −54.7     13.8   /  11.0 · 11.3 · 0.77 · −49.0
    Over the best live style: LIST30 +1.4 points a year (t 0.94), ETFs +1.7 (0.64), US49 +0.1 (−0.37).
    First style here ahead of all four live ones on all four measures, on LIST30's held-out decade and on the ETFs.
    On US49 the diversified half cost return: 49 industries of one stock market hold nothing like gold to spread into.
AFTER THE RUN (decides nothing)
    · 2006-26 whole, over ERC +1.3 a year (t 1.38), HRP +1.1 (1.17), EW +1.5 (0.84). Years ahead of ERC 13 of 21, HRP
      12, every live style 8. It lags in sharp rebounds (2009: 68 against EW's 90) and led most in 2010-11.
    · Any start in the exam, held to the end: ahead of the best live style from 93 %, median +1.6, worst −0.5.
    · Traded five sessions late it keeps its lead (19.3 against ERC 18.0). Without gold and silver 19.0 against 17.8;
      with Indian funds alone 17.8 against 17.0.
    · Bought once and held 12 months: ahead of every live style from 58 % of exam starts and 54 % of ETF starts, but in
      the study behind HRP by 0.6. Held 24 or 36 months it is level with Trend Reversal: 47 v 47, 81 v 83 in the exam.
READING. A steady small lead of 1-1.5 points a year with a smaller fall, not proven: a lead this size needs far more than
    20 years to be told from chance. It is a style to re-form monthly (turnover 1.25 a year against ERC's 0.32).

Run:   python research/twin_engine.py fetch · build · study · exam
"""
from __future__ import annotations

import io
import json
import os
import pickle
import sys
import time
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import green_books as GB                    # noqa: E402
import ranked_funds as RF                   # noqa: E402

RAW, OUT = os.path.join(HERE, "twin_engine_raw.pkl"), os.path.join(HERE, "twin_engine_{}.pkl")
NSE_SITE = "https://www.niftyindices.com/BackPage/getTotalReturnIndexString"
FRENCH = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_daily_CSV.zip"
INDEX = {
    "NIFTYIETF": "NIFTY 50", "MAKEINDIA": "NIFTY INDIA MANUFACTURING", "HEALTHIETF": "NIFTY HEALTHCARE",
    "CONSUMIETF": "NIFTY INDIA CONSUMPTION", "INFRAIETF": "NIFTY INFRASTRUCTURE", "CPSEETF": "NIFTY CPSE",
    "TNIDETF": "NIFTY INDIA DIGITAL", "COMMOIETF": "NIFTY COMMODITIES", "MODEFENCE": "NIFTY INDIA DEFENCE",
    "MOREALTY": "NIFTY REALTY", "PSUBNKIETF": "NIFTY PSU BANK", "FMCGIETF": "NIFTY FMCG", "ITIETF": "NIFTY IT",
    "EVINDIA": "NIFTY EV & NEW AGE AUTOMOTIVE", "MNC": "NIFTY MNC", "FINIETF": "NIFTY FINANCIAL SERVICES EX-BANK",
    "AUTOIETF": "NIFTY AUTO", "PVTBANIETF": "NIFTY PRIVATE BANK", "MONIFTY500": "NIFTY 500",
    "ECAPINSURE": "NIFTY CAPITAL MARKETS", "MIDCAPIETF": "NIFTY MIDCAP 150", "MOSMALL250": "NIFTY SMALLCAP 250",
    "OILIETF": "NIFTY OIL & GAS", "METALIETF": "NIFTY METAL", "CHEMICAL": "NIFTY CHEMICALS",
    "GROWWPOWER": "NIFTY POWER"}
YAHOO = {"GOLDIETF": "GC=F", "SILVERIETF": "SI=F", "MON100": "QQQ", "SPY": "SPY", "XLG": "XLG"}
LIVE, COST, PICKS, CAP = ("EW", "ERC", "HRP", "REVERSAL"), 20.0, 12, 0.10
SPAN = {"LIST30": ("2006-05", "2017-01"), "US49": ("1927-08", "1970-01")}         # study: first month, first exam month


# ══ DATA ════════════════════════════════════════════════════════════════════════════════════════════════════════════
def fetch() -> None:
    import requests
    s = requests.Session()
    s.headers.update({"User-Agent": "Mozilla/5.0"})

    def index(item):
        name, n, out = *item, {}
        for y in range(2003, pd.Timestamp.now().year + 1):
            info = dict(name=n, startDate=f"01-Jan-{y}", endDate=f"31-Dec-{y}", indexName=n)
            info = json.dumps(info).replace('"', "'")
            for k in range(5):
                try:
                    j = s.post(NSE_SITE, json={"cinfo": info}, timeout=60).json()
                    j = j.get("d", j) if isinstance(j, dict) else j
                    for q in json.loads(j) if isinstance(j, str) else j:
                        out[pd.Timestamp(q["Date"])] = float(q["TotalReturnsIndex"])
                    break
                except (ValueError, requests.RequestException):
                    if k == 4:
                        raise
                    time.sleep(2 * (k + 1))
        return name, pd.Series(out).sort_index()

    def yahoo(sym):
        r = s.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}", timeout=60,
                  params=dict(period1=0, period2=int(time.time()), interval="1d")).json()["chart"]["result"][0]
        x = pd.Series(r["indicators"]["adjclose"][0]["adjclose"], pd.to_datetime(r["timestamp"], unit="s").normalize())
        return x.dropna().groupby(level=0).last()
    with ThreadPoolExecutor(4) as ex:
        nse = dict(ex.map(index, INDEX.items()))
    fx = pd.read_csv("https://fred.stlouisfed.org/graph/fredgraph.csv?id=DEXINUS", index_col=0, parse_dates=[0])
    fx = pd.to_numeric(fx.iloc[:, 0], errors="coerce").dropna()
    z = zipfile.ZipFile(io.BytesIO(s.get(FRENCH, timeout=120).content))
    pickle.dump(dict(nse=nse, yahoo={k: yahoo(v) for k, v in YAHOO.items()}, fx=fx,
                     french=z.read(z.namelist()[0]).decode("latin1")), open(RAW, "wb"))


def list30() -> pd.DataFrame:
    d = pickle.load(open(RAW, "rb"))
    cal, us, fx = d["nse"]["MONIFTY500"].loc["2003-12-01":].index, d["yahoo"], d["fx"]

    def rupees(x):
        x = pd.concat([x, fx], axis=1).sort_index().ffill().prod(axis=1, skipna=False).dropna()
        x.index += pd.Timedelta(days=1)
        return x.reindex(x.index.union(cal)).ffill().reindex(cal)
    px = {k: v.reindex(cal).ffill(limit=5) for k, v in d["nse"].items()}
    px.update({k: rupees(us[k]) for k in ("GOLDIETF", "SILVERIETF", "MON100")})
    r, top = us["SPY"].pct_change(), us["XLG"].pct_change().dropna()
    r.update(top)
    px["MASPTOP50"] = rupees((1 + r.fillna(0)).cumprod())
    px, day = pd.DataFrame(px), pd.Timestamp("2006-11-21")
    before = px.index < day
    px.loc[before, "METALIETF"] *= px.at[day, "METALIETF"] / px.loc[before, "METALIETF"].iloc[-1]
    return px


def us49() -> pd.DataFrame:
    lines = pickle.load(open(RAW, "rb"))["french"].splitlines()
    i = next(k for k, x in enumerate(lines) if x.startswith(","))
    j = next(k for k in range(i + 1, len(lines)) if lines[k].count(",") < 49)
    r = pd.read_csv(io.StringIO("\n".join(lines[i:j])), index_col=0, skipinitialspace=True)
    r.index = pd.to_datetime(r.index.astype(str))
    r = r.where(r > -99) / 100
    return (1 + r.fillna(0)).cumprod().where(r.notna())


# ══ THE STYLE ═══════════════════════════════════════════════════════════════════════════════════════════════════════
def capped(w: pd.Series, cap: float = CAP) -> pd.Series:
    w = w[w > 0] / w[w > 0].sum()
    cap = max(cap, 1 / len(w) + 1e-12)
    for _ in range(60):
        over = w > cap + 1e-12
        if not over.any():
            break
        spare = (w[over] - cap).sum()
        w[over] = cap
        free = w[w < cap - 1e-12]
        if not len(free):
            break
        w[free.index] = free + spare * free / free.sum()
    return w


def trend(px: pd.DataFrame, r: pd.DataFrame) -> pd.Series:
    """Mean rank on ten trend readings. px: the funds' closes to today; r: their last 252 returns."""
    def back(n):
        return px.iloc[-1 - n]
    m = r.mean(axis=1)
    beta = r.apply(lambda s: s.cov(m)) / m.var()
    e, now = r - np.outer(m, beta), px.iloc[-1]
    x = pd.DataFrame(dict(
        m3=now / back(63), m6=now / back(126), m12=now / back(252), m61=back(21) / back(126), m121=back(21) / back(252),
        own=e.sum() / e.std(), own1=e.iloc[:231].sum() / e.iloc[:231].std(), high=now / px.iloc[-252:].max(),
        mean200=now / px.iloc[-200:].mean(), per_risk=(now / back(252) - 1) / r.std()))
    return x.rank(pct=True).mean(axis=1).rank(pct=True)


def equal_risk(C: np.ndarray) -> np.ndarray:
    C = C + np.eye(len(C)) * np.trace(C) / len(C) * 1e-4
    x = 1 / np.sqrt(np.diag(C))
    for _ in range(300):
        y = x.copy()
        for i in range(len(x)):
            b = C[i] @ x - C[i, i] * x[i]
            x[i] = (-b + np.sqrt(b * b + 4 * C[i, i])) / (2 * C[i, i])
        if abs(x / y - 1).max() < 1e-6:
            break
    return x / x.sum()


def strong_apart(z: pd.Series, C: pd.DataFrame, n: int = PICKS) -> pd.Series:
    d = np.sqrt(np.diag(C))
    R, pick = pd.DataFrame(C.to_numpy() / np.outer(d, d), C.index, C.index), [z.idxmax()]
    while len(pick) < min(n, len(z)):
        pick.append((z - R[pick].mean(axis=1)).drop(pick).idxmax())
    return capped(pd.Series(equal_risk(C.loc[pick, pick].to_numpy()), pick))


def most_diversified(C: pd.DataFrame) -> pd.Series:
    from scipy.optimize import minimize
    n, d = len(C), np.sqrt(np.diag(C))
    mu, S = d / d.mean(), C.to_numpy() / d.mean() ** 2
    S = 0.9 * S + 0.1 * np.diag(np.diag(S))

    def ratio(w):
        v = w @ S @ w
        return -(mu @ w) / v ** 0.5, -mu / v ** 0.5 + (mu @ w) * (S @ w) / v ** 1.5
    w = minimize(ratio, np.ones(n) / n, jac=True, bounds=[(0, max(CAP, 1 / n))] * n, method="SLSQP",
                 constraints=dict(type="eq", fun=lambda w: w.sum() - 1, jac=lambda w: np.ones(n)),
                 options=dict(maxiter=60, ftol=1e-7)).x
    return capped(pd.Series(w, C.index)[w > 0.005])


def twin(px: pd.DataFrame) -> dict:
    """The style and its two engines from the closes to today. Funds with 200 returns in the last 252 sessions."""
    r = px.pct_change(fill_method=None).iloc[-252:]
    names = [c for c in px if r[c].notna().sum() >= 200 and np.isfinite(px[c].iloc[-1])]
    px, r = px[names], r[names]
    C = r.fillna(0.0).cov()
    a, b = strong_apart(trend(px, r), C), most_diversified(C)
    return {"TWIN": (a * 0.5).add(b * 0.5, fill_value=0.0), "A": a, "B": b}


# ══ THE TEST ════════════════════════════════════════════════════════════════════════════════════════════════════════
def _job(args):
    a, px, live = args
    out = twin(px)
    if live:
        out.update(RF._live((a, px.loc[:, px.iloc[-1].notna()].iloc[-RF.PANEL:]))[1])
    return a, out


def books(px, ms, live=True) -> dict:
    with Pool(4) as pool:
        return dict(pool.imap(_job, [(a, px.loc[:a].iloc[-800:], live) for a in ms], chunksize=4))


def month_starts(px, first, last) -> list:
    ms = pd.Series(px.index, px.index).groupby([px.index.year, px.index.month]).first()
    return [a for a in ms if first <= f"{a:%Y-%m}" <= last]


def build() -> None:
    for u, f in (("LIST30", list30), ("US49", us49)):
        px, (first, exam) = f(), SPAN[u]
        pickle.dump(px, open(OUT.format(u), "wb"))
        for part, ms in (("study", month_starts(px, first, exam)), ("exam", month_starts(px, exam, "2099"))):
            pickle.dump(books(px, ms), open(OUT.format(f"{u}_{part}"), "wb"))
            print(u, part, len(ms), flush=True)
    px = RF.funds()
    old = pickle.load(open(RF.OUT.format("LIST"), "rb"))
    B = books(px, list(old["order"]), live=False)
    pickle.dump(px, open(OUT.format("ETF"), "wb"))
    pickle.dump({a: {**B[a], **old["live"][a]} for a in B}, open(OUT.format("ETF_exam"), "wb"))


def xirr(r: pd.Series) -> float:
    value = 0.0
    for x in r:
        value = (value + 1) * (1 + x)
    lo, hi = -0.05, 0.08
    for _ in range(70):
        m = (lo + hi) / 2
        due = ((1 + m) ** len(r) - 1) / m * (1 + m) if abs(m) > 1e-12 else len(r)
        lo, hi = (m, hi) if due < value else (lo, m)
    return ((1 + m) ** 12 - 1) * 100


def read(u: str, part: str, cost: float = COST) -> tuple:
    px, B = (pickle.load(open(OUT.format(x), "rb")) for x in (u, f"{u}_{part}"))
    ms, R, rows = list(B), {}, {}
    for k in ("TWIN", "A", "B", *LIVE):
        if not all(k in B[a] for a in ms):
            continue
        W = {a: B[a][k] for a in ms}
        R[k], turn = GB.path(px, W, ms, cost)
        held = [float((W[a] * (px.loc[b, W[a].index] / px.loc[a, W[a].index]).fillna(1)).sum() - 1) * 100
                for a, b in zip(ms[:-12], ms[12:])]
        t = RF.table(R[k].to_frame()).iloc[0]
        rows[k] = dict(CAGR=t["CAGR"], XIRR=xirr(R[k]), Sharpe=t["Sharpe"], maxDD=t["maxDD"], turn=turn,
                       held12=np.mean(held), bad12=np.percentile(held, 10))
    return pd.DataFrame(R), pd.DataFrame(rows).T


def show(u: str, part: str) -> tuple:
    R, t = read(u, part)
    live = [k for k in LIVE if k in t.index]
    best = t.loc[live, "CAGR"].idxmax()
    ex, h = R["TWIN"] - R[best], len(R) // 2
    print(f"\n{u} {part} · {len(R)} months {R.index[0]:%Y-%m} → {R.index[-1]:%Y-%m}\n{t.round(2).to_string()}")
    print(f"   over {best}: t {GB.nw_t(ex, 3):+.2f} · halves {ex[:h].mean() * 1200:+.1f} {ex[h:].mean() * 1200:+.1f} "
          f"points a year · ahead in {(ex > 0).mean() * 100:.0f}% of months · at 40 bp "
          + " ".join(f"{k} {v:.1f}" for k, v in read(u, part, 40.0)[1].loc[["TWIN", best], "CAGR"].items()))
    ahead = {m: t.loc["TWIN", m] - t.loc[live, m].max() for m in ("CAGR", "XIRR", "Sharpe", "maxDD")}
    print("   over the best live style on each: " + " · ".join(f"{m} {v:+.2f}" for m, v in ahead.items()))
    return ahead, GB.nw_t(ex, 3)


def exam() -> None:
    a, _ = show("LIST30", "exam")
    b, t = show("US49", "exam")
    c, _ = show("ETF", "exam")
    e = dict(E1=min(a.values()) > 0, E2=min(b[m] for m in ("CAGR", "XIRR", "Sharpe")) > 0 and t >= 1.65,
             E3=c["CAGR"] > 0)
    print("\n" + " · ".join(f"{k} {'PASS' if v else 'fail'}" for k, v in e.items()), "→",
          "WINNER" if all(e.values()) else "NO WINNER")


if __name__ == "__main__":
    dict(fetch=fetch, build=build, study=lambda: [show(u, "study") for u in SPAN], exam=exam)[sys.argv[1]]()

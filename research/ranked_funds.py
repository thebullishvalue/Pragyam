"""
research/ranked_funds.py — Sanket's Ranked Book method on the funds of Pragyam's current ETF list.

THE QUESTION (owner, 2026-12-30): "The ranked book in Sanket system claims that it has edge, can that be utilised to
create a style for our system?", then "We want to developing something using this method for funds" and "No on current
list": the 30 ETFs the app offers today, not every listed fund.

THE METHOD (Sanket ranks.py). Each month rank by the mean of two ranks: the return from 126 to 21 sessions ago, and
residual momentum, the sum of daily returns net of beta x the equal-weight market from 252 to 21 sessions ago over
their variability. Hold the best, sell a name only when its rank falls past a wider limit, never re-weight. Sanket
measured it on 500 stocks (+16.3 % a year over them in 2017-26, t 3.2; +5.6 %, t 0.8 in 2007-16) and leaves funds out.

PRE-REGISTRATION (committed before any of its returns is computed on funds)
══════════════════════════════════════════════════════════════════════════
KNOWN BEFORE. Residual momentum alone failed on the ETF book's indices (style_hunt4.py), as did the 6-1-like trend and
industry momentum styles (style_hunt3, 7). The composite with a holding band has not been run on either book.
1 · TWO BOOKS, first session of each month, 20 bp on each rupee traded for every style.
        LIST     the 30 ETFs' own NSE closes, each followed by ISIN through its renames, from the first month with 15
                 of them ranked (2023-02) to 2026-12. A fund needs 200 returns in 252 sessions to be ranked; its first
                 two sessions are left out (listing-day prices).
        INDICES  the 21 indices the list tracks (regime_select2's ETF book), 2010-08 → 2026-12: the long test.
    The ranking reads closes to the session before the purchase. Live styles are the app's own code on every priced
    name, 30 holdings, 10 % limit. The list was chosen recently, so LIST flatters every style, momentum most.
2 · TWO SIZES     TEN  10 names, sold when ranked below 15: fits the app's 10 % limit
                  SIX  6 names (Sanket's top fifth of 30), sold when ranked below 10: needs a 17 % limit
3 · TWO USES      MONTHLY  Sanket's book, traded each month
                  ONE-SHOT the best names bought once, equally, and held 12 months: how Pragyam is used
4 · PASS, for each of the four: above the best live style (CAGR, or mean 12-month return) on BOTH books, and on INDICES
    a t of the excess over it ≥ 2.24 (one-sided 5 %, Bonferroni over 4; Newey-West 3 lags, 11 for ONE-SHOT).
5 · DESCRIBED: Sharpe, worst fall, halves, 40 bp costs, the three funds that added most left out, share of starts ahead
    of every live style, and the book today.
CHECK DONE: on an invented panel the ranking equals Sanket's Engine.rank to the last digit.
EXPECTATION, stated now: ahead on LIST, not on INDICES by enough; no pass. With 20-30 names, many near-duplicates of
one market, there is less for a ranking to separate than among 500 stocks.

RESULT (run once 2026-12-30) — NO PASS, 0 of 4. SIX traded monthly is ahead on both books, short of the bar.
    %/yr, 20 bp         LIST CAGR  Sharpe  maxDD  12m held     INDICES CAGR  Sharpe  maxDD  12m held
        ERC (best live)     21.4    1.85  −10.2      23.2             13.7    1.06  −23.6      15.4
        TEN                 23.6    1.59  −10.5      25.0             12.5    0.89  −26.6      15.5
        SIX                 23.4    1.42  −14.5      28.2             16.5    1.11  −19.3      15.9
    Over ERC: TEN MONTHLY +2.2 / −1.1 (t −0.53) · TEN ONE-SHOT +1.9 / +0.1 (0.08) · SIX MONTHLY +1.9 / +2.8 (1.28) ·
    SIX ONE-SHOT +5.1 / +0.5 (0.36). LIST is 47 months from 2023-02, INDICES 187 from 2011-06.
    SIX at 40 bp: 22.6 and 15.9. Without the three funds that added most: 16.9 and 13.2 (ERC keeps all of its own).
AFTER THE RUN (decides nothing). INDICES: 4-8 names sold when ranked below 8-10 are ahead of ERC in 9 of 10 settings
    (−0.4 to +3.3), but every size is behind with a limit of 15. LIST: the same ten run −2.3 to +2.2. SIX is
    ahead of ERC from each of the first 24 (INDICES) and 12 (LIST) start months, by 1.1 to 3.0. By year on INDICES it
    leads in 11 of 16; 2011, 2021 and 2025 (+13, +12, +20 points) make most of the lead; 2026 is −6.
READING. The method carries over to funds in direction, weakly: on 30 funds the lead over ERC is 2-3 points a year,
    against 16 over the market on 500 stocks, and is not distinguishable from chance. It needs few names, monthly
    trades and a limit above 10 % a fund; spread over ten, or bought once and held, the lead goes.

Run:   python research/ranked_funds.py build · report      (SANKET = a clone of the Sanket repository, for its splits)
"""
from __future__ import annotations

import os
import pickle
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import green_books as GB                    # noqa: E402

SANKET = os.environ.get("SANKET", "/home/user/thebullishvalue/sanket")
OUT = os.path.join(HERE, "ranked_funds_{}.pkl")
LIVE = {"EW": "EQUAL", "ERC": "ERC", "HRP": "HRP", "REVERSAL": "REVERSAL"}
JUMP, PANEL, COST, BAR = 0.40, 760, 20.0, 2.24
SIZES = {"TEN": (10, 15), "SIX": (6, 10)}


# ══ DATA ════════════════════════════════════════════════════════════════════════════════════════════════════════════
def archive(kind: str = "INE") -> dict:
    """NSE closes, traded value and returns by company: one key for every symbol and ISIN a stock has had."""
    import washout_hunt3 as W3
    d = pd.read_parquet(W3.ARCHIVE)
    d["isin"], d["symbol"], d["date"] = d["isin"].astype(str), d["symbol"].astype(str), pd.to_datetime(d["date"])
    d = d[d["isin"].str.startswith(kind)]
    up = {}

    def root(x):
        while up.setdefault(x, x) != x:
            up[x] = up[up[x]]
            x = up[x]
        return x
    for s, i in d[["symbol", "isin"]].drop_duplicates().itertuples(index=False):
        up[root("S:" + s)] = root("I:" + i)
    keys = {s: root("S:" + s) for s in d["symbol"].unique()}
    d["value"] = d["close"] * d["volume"]
    d["id"] = d["symbol"].map(keys)
    A = pd.read_csv(os.path.join(SANKET, "studies", "v35_splits", "out", "actions.csv"), parse_dates=["ex_date"])
    A = A.drop_duplicates(["ex_date", "symbol", "subject"])
    f = pd.Series(np.nan, index=d.index)
    for col in ("symbol", "isin"):
        m = A.groupby(["ex_date", col])["factor"].prod()
        f = f.fillna(pd.Series(m.reindex(pd.MultiIndex.from_arrays([d["date"], d[col]])).to_numpy(), index=d.index))
    d["factor"] = f.fillna(1.0)
    d = d.sort_values(["id", "date", "value"]).drop_duplicates(["id", "date"], keep="last")
    last, gap = d.groupby("id")["close"].shift(1), d.groupby("id")["date"].diff().dt.days
    stale = (gap > 60) & ((d["prev_close"] / last - 1).abs() > 0.35)       # relisted against an exchange base price
    d.loc[stale, "prev_close"] = last[stale]
    raw, adj = d["close"] / d["prev_close"] - 1, d["close"] / (d["prev_close"] * d["factor"]) - 1
    ret = adj.where((d["factor"] != 1.0) & (adj.abs() <= JUMP), raw)
    ratios = np.array([1.5, 5 / 3, 2, 2.5, 3, 4, 5, 6, 8, 10, 20, 50, 100])
    k = (d["prev_close"] / d["close"]).to_numpy()[:, None]
    split = (ret < -JUMP) & (np.abs(k / ratios - 1) < 0.03).any(1)         # a split the list does not have
    d["held"] = ret.mask(split, 0.0)                                       # what a holder earned: real crashes stay
    d["read"] = ret.where(ret.abs() <= JUMP)                               # what Sanket's ranking reads

    def wide(c):
        return d.pivot(index="date", columns="id", values=c)
    close = wide("close")
    level = (1 + wide("held").fillna(0.0)).cumprod()
    return dict(read=wide("read"), close=close, level=level.where(close.notna()).ffill(), value=wide("value"),
                name=d.groupby("id")["symbol"].last())


def funds() -> pd.DataFrame:
    """Price levels of the app's ETF list, by today's symbol; a fund's first two sessions left out."""
    from universe import ETF_UNIVERSE
    A = archive("INF")
    now = {v: k for k, v in A["name"].items()}
    names = [s.removesuffix(".NS") for s in ETF_UNIVERSE]
    ids = [now[s] for s in names]
    level = A["level"][ids].where(A["close"][ids].notna().cumsum() > 2)
    return level.set_axis(names, axis=1)


def rank(r: np.ndarray, market: np.ndarray) -> tuple:
    """Sanket's two readings from 252 sessions of returns (names in columns) and the market's; ranks.py Engine.rank."""
    ok = np.isfinite(r) & np.isfinite(market)[:, None]
    n = np.maximum(ok.sum(0), 1)
    x, m = np.where(ok, r, 0.0), np.where(ok, market[:, None], 0.0)
    mx, mm = x.sum(0) / n, m.sum(0) / n
    beta = ((x * m).sum(0) / n - mx * mm) / ((m * m).sum(0) / n - mm * mm)
    e = np.where(ok, r - beta * market[:, None], np.nan)[:231]
    res = np.nansum(e, 0) / (np.nanstd(e, 0) * np.sqrt(np.maximum(np.isfinite(e).sum(0), 1)))
    res[ok.sum(0) < 200] = np.nan
    mom = np.exp(np.log1p(np.nan_to_num(r[-126:-21])).sum(0)) - 1
    return mom, res


def ranking(r: pd.DataFrame, market: pd.Series) -> pd.Series:
    """Names, best first."""
    mom, res = rank(r.to_numpy(dtype=float), market.to_numpy(dtype=float))
    q = pd.DataFrame({"mom": mom, "res": res}, index=r.columns)
    return q.rank(pct=True).mean(axis=1).dropna().sort_values(ascending=False, kind="stable")


def _live(args):
    import nco
    a, hist = args
    hist = [(t, pd.DataFrame({"symbol": hist.columns, "price": p})) for t, p in zip(hist.index, hist.to_numpy())]
    prices = {s: float(p) for s, p in zip(hist[-1][1]["symbol"], hist[-1][1]["price"]) if np.isfinite(p)}
    out = {}
    for k, m in LIVE.items():
        b = nco.compute_nco_portfolio(hist, prices, 2.5e7, 30, method=m, max_pos_pct=0.10)
        if len(b):
            w = pd.Series(b["weightage_pct"].to_numpy() / 100.0, index=b["symbol"].astype(str))
            out[k] = w / w.sum()
    return a, out


def build() -> None:
    D = pickle.load(open(os.path.join(HERE, "regime_select2_ETF.pkl"), "rb"))
    for u, px, first in (("LIST", funds(), 15), ("INDICES", D["px"], 10)):
        r, order = px.pct_change(fill_method=None), {}
        for a in pd.Series(px.index, index=px.index).groupby([px.index.year, px.index.month]).first():
            i = px.index.get_loc(a)
            w = r.iloc[max(0, i - 252): i]
            names = [c for c in px.columns if w[c].notna().sum() >= 200 and np.isfinite(px[c].iloc[i])]
            if len(w) == 252 and len(names) >= first and (u == "LIST" or a in D["books"]):
                order[a] = ranking(w[names], w[names].mean(axis=1))
        if u == "LIST":
            jobs = [(a, px.loc[:a, px.loc[a].notna()].iloc[-PANEL:]) for a in order]
            with Pool(4) as pool:
                books = dict(pool.imap(_live, jobs))
        else:
            books = {a: D["books"][a] for a in order}
        pickle.dump(dict(px=px, order=order, live=books), open(OUT.format(u), "wb"))
        print(u, len(order), "months from", f"{min(order):%Y-%m}", "· names ranked",
              min(map(len, order.values())), "to", max(map(len, order.values())), flush=True)


# ══ BOOKS ═══════════════════════════════════════════════════════════════════════════════════════════════════════════
def book(D: dict, n: int, keep: int, cost: float, leave=()) -> tuple:
    """Sanket's book: (net monthly returns, turnover a year, what each name added). Costs on each rupee traded."""
    ms, c, held, out, traded, added = list(D["order"]), cost / 1e4, {}, {}, 0.0, {}
    for a, b in zip(ms[:-1], ms[1:]):
        o = [s for s in D["order"][a].index if s not in leave]
        place = {s: j + 1 for j, s in enumerate(o)}
        v0 = sum(held.values()) or 1.0
        sell = [s for s in held if place.get(s, np.inf) > keep]
        cash = sum(held.pop(s) for s in sell) * (1 - c) if out else 1.0
        sold = cash / (1 - c) if out else 0.0
        buy = [s for s in o if s not in held][: n - len(held)]
        traded += (sold + (cash if buy else 0)) / v0 / 2
        held.update({s: cash * (1 - c) / len(buy) for s in buy})
        g = (D["px"].loc[b, list(held)] / D["px"].loc[a, list(held)]).fillna(1.0)
        for s in held:
            added[s] = added.get(s, 0.0) + held[s] * (g[s] - 1) / v0
        held = {s: held[s] * g[s] for s in held}
        out[a] = sum(held.values()) / v0 - 1
    return pd.Series(out), traded / (len(out) / 12), pd.Series(added).sort_values(ascending=False)


def table(R: pd.DataFrame) -> pd.DataFrame:
    nav = (1 + R).cumprod()
    return pd.DataFrame({"CAGR": (nav.iloc[-1] ** (12 / len(R)) - 1) * 100, "vol": R.std() * 12 ** 0.5 * 100,
                         "Sharpe": R.mean() / R.std() * 12 ** 0.5,
                         "maxDD": (nav / nav.cummax().clip(lower=1) - 1).min() * 100})


def cohorts(D: dict, books: dict, months_held: int) -> pd.Series:
    ms, out = list(D["order"]), {}
    for j, a in enumerate(ms[:-months_held]):
        w = books[a]
        out[a] = float(w @ (D["px"].loc[ms[j + months_held], w.index] / D["px"].loc[a, w.index]).fillna(1.0)) - 1
    return pd.Series(out)


def report() -> None:
    R, H, lifts = {}, {}, {}
    for u in ("LIST", "INDICES"):
        D = pickle.load(open(OUT.format(u), "rb"))
        ms = list(D["order"])
        live = [k for k in LIVE if all(k in D["live"][a] for a in ms)]
        r, to, H[u] = {}, {}, {}
        for k in live:
            books = {a: D["live"][a][k] for a in ms}
            r[k], to[k] = GB.path(D["px"], books, ms, COST)
            H[u][k] = cohorts(D, books, 12)
        for k, (n, keep) in SIZES.items():
            r[k], to[k], added = book(D, n, keep, COST)
            H[u][k] = cohorts(D, {a: pd.Series(1 / n, D["order"][a].index[:n]) for a in ms}, 12)
            top = list(added.index[:3])
            cg = [table(pd.DataFrame({"x": book(D, n, keep, c, out)[0]})).loc["x", "CAGR"]
                  for c, out in ((40.0, ()), (COST, top))]
            print(f"{u} {k}: at 40 bp {cg[0]:.1f} % a year · without {', '.join(top)} {cg[1]:.1f}")
        R[u], H[u] = pd.DataFrame(r), pd.DataFrame(H[u])
        t = table(R[u]).assign(turn=pd.Series(to), held12=H[u].mean() * 100)
        print(f"\n{u} · {len(ms)} months from {ms[0]:%Y-%m}\n{t.round(2).to_string()}\n")
        for k in SIZES:
            for use, X, val in (("MONTHLY", R[u], t["CAGR"]), ("ONE-SHOT", H[u], t["held12"])):
                b, half = val[live].idxmax(), len(X) // 2
                ex = X[k] - X[b]
                lifts[u, k, use] = (val[k] - val[b], GB.nw_t(ex, 3 if use == "MONTHLY" else 11))
                print(f"   {k} {use:8s} over {b}: {val[k] - val[b]:+.1f} points · t {lifts[u, k, use][1]:+.2f} · "
                      f"halves {ex[:half].mean() * 100:+.2f} {ex[half:].mean() * 100:+.2f} each time · ahead of all "
                      f"live {(X[k] > X[live].max(axis=1)).mean() * 100:.0f}%")
        last = D["order"][ms[-1]]
        print(f"\n{u} ranking {ms[-1]:%Y-%m-%d}: " + " ".join(f"{s} {v:.2f}" for s, v in last.items()) + "\n")
    print(f"PASS (both books, t on INDICES ≥ {BAR})")
    for k in SIZES:
        for use in ("MONTHLY", "ONE-SHOT"):
            (a, _), (b, t) = lifts["LIST", k, use], lifts["INDICES", k, use]
            print(f"   {k} {use:8s} LIST {a:+.1f} · INDICES {b:+.1f}, t {t:+.2f} · "
                  f"{'PASS' if min(a, b) > 0 and t >= BAR else 'no'}")


if __name__ == "__main__":
    dict(build=build, report=report)[sys.argv[1]]()

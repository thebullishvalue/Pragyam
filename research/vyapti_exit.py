"""
research/vyapti_exit.py — buy on a Vyapti breadth washout, sell when breadth recovers to 0.55: does Trend Reversal have
an edge over Equal Weight, ERC and HRP on that round trip?

THE QUESTION (owner, 2026-12-24): "when the trend reversal portfolios are deployed when vyapti triggers happen and are
held until the vyapti triggers reach 0.55, only breadth triggers not ad ratio. does trend reversal have any edge there
against other styles".

WHAT WAS KNOWN BEFORE (breadth only, no return looked at). The two breadth lines climb back to 0.55 quickly: from a
Relative Breadth trigger a median 46 sessions (10th-90th percentile 18-119, longest 197, 4 never), from a Custom Breadth
trigger 25 (9-70, longest 157, 2 never). Trend Reversal's evidence is for holds of years; its one-year edge was nil
(rank_atlas: over 252 sessions the strongest trend led). Daniel & Moskowitz (2016) put the losers' rebound in the
first months after a panic — the one reason to expect an edge on a short round trip.

PRE-REGISTRATION (written and committed before the real run; the run happens once)
═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
1 · TRADES — for each of Relative Breadth and Custom Breadth separately (no A/D): in each calendar month, the first
    session below 0.42 (etf_breadth_deploy's monthly rule) is a trigger. BUY ₹1,00,000 at the next close, less 10 bp.
    SELL at the next close after the first session on which the SAME line closes at or above 0.55, less 10 bp. A trade
    still open at END = 2026-12-17 is valued at END. Trades overlap when a new month triggers before the exit.
2 · BOOKS AND STYLES — at the trigger close, each style built by the app's own nco.compute_nco_portfolio:
        I   the ETF book through its indices (etf_breadth_deploy's 21 sleeves; the breadth lines start 2016-07): every
            sleeve, the 10 % cap, as research/sip_four.py.
        S   NSE stocks (washout_hunt3 / tape_atlas2: the 200 most liquid, point-in-time, delisted included, the
            corporate-action rule), 30 positions, 10 % cap, from 2017-07-18.
        L   the owner's 30 funds (style_hunt3_live.pkl), 30 positions, triggers on which ≥ 10 funds have a T reading
            (tape_atlas2's rule; in practice from 2024-10).
    EW, ERC, HRP and REVERSAL (Trend Reversal; −T read as tape_atlas2.t_at, the app's rule in tape_atlas2.minus_t_book).
3 · MEASURES per book and line: the program's XIRR (each buy an outflow, each sale an inflow); mean and median trade
    return; the share of trades on which REVERSAL's return beats the best of EW / ERC / HRP, and the mean margin in
    points; median days held.
4 · THE BAR — REVERSAL has an edge in a book when, on BOTH lines: its XIRR is above all three; it beats the best of the
    three on ≥ half the trades; mean margin > 0. Reported for I, S and L; L is short (a handful of trades) and is read
    as an indication only.
SYNTHETIC CHECK (before the real run): every book's price columns permuted (each name given another's path): the
trades and exits must build, and REVERSAL must show no systematic edge.
AMENDMENTS (2026-12-24, after the first synthetic run, before the real run). (a) The first synthetic run gave the stock
book a mean REVERSAL trade of +394,036 %: the permutation handed liquid names the paths of untraded stocks, among them
one-day "gains" of +38,000 % (NIRLON) that are data errors. Looking for those found one inside the 200-name universe:
BCG, relisted on 2025-07-14 after 445 days suspended, against the exchange's base price of 2.00 for its previous close
(last traded 14.70), +935 % in place of +41 %. The stock book now uses washout_hunt3_checks.matrices_clean, which
repairs a previous close after a gap of more than 60 days; re-measured, tape_atlas2's result barely moves (−T 15.33 →
15.30, S−5 11.97 → 11.93; EW, ERC, HRP unchanged). (b) The synthetic permutation now uses one permutation for every
stock matrix, among the stocks ever in the universe (it had permuted the price and level matrices differently).
No return of the real round trip was seen.
SYNTHETIC RESULT (after the amendments): trades I 73 RB / 94 CB, S 69 / 86, L 20 / 26 built; on permuted paths
REVERSAL beat the best of three on 42-54 % of trades with mean margins −0.5 to −2.1 points: no edge, as it should be.
PRE-STATED EXPECTATION. No edge: the hold is one to three months, where the reversal has not yet paid (and one-year
momentum points the other way). If anywhere, on S, the book where the pattern is strongest.

RESULT (run 2026-12-24, once; recorded after it)
═══════════════════════════════════════════════════
NO EDGE, in any book, on either line. Program XIRR (the capital while it is invested) · REVERSAL beats the best of three:
                         EW      ERC     HRP     REVERSAL   ahead   mean margin   median hold
    I  ETF index  RB     11.02   11.93   10.63    9.74      44 %    −1.09 pts     67 days
                  CB      9.18   10.26    9.00    9.79      53 %    −0.56         36
    S  stocks     RB      0.20    0.41    3.36    1.15      46 %    −2.14         67
                  CB      0.32   −0.28    1.86   −0.40      42 %    −2.04         36
    L  30 funds   RB      5.21    3.22    3.59   −0.18      50 %    −1.87         82   (20 trades)
                  CB     11.71    8.99    9.02    8.75      58 %    −0.84         41   (26 trades)
    On the round trip ERC leads the ETF book, HRP the stocks and Equal Weight the live funds; Trend Reversal is
    behind the best in all six. On stocks the round trip itself barely pays (−0.3 to +3.4 % a year while invested):
    the breadth recovery to 0.55 comes before the stocks' recovery does.
THE SYNTHETIC CHECK DID NOT TEST WHAT IT CLAIMED (found after the run, from its numbers matching the real ones).
    Permuting every column of a book only renames the assets, and the styles are blind to names, so the "permuted"
    run rebuilt the same portfolios under other names and returned the real figures (the first synthetic run differed
    only because it permuted two stock matrices differently). The right null — books built from the real data, each
    name valued on another name's later path — was run after the real run (`null`, decides nothing): I and S show no
    edge for REVERSAL (ahead 29-39 %), and L passes on both lines by chance (ahead 58-60 %, margins +2.6 / +2.9):
    20-26 trades can produce a pass from noise, so a pass on L would not have meant much, and the machinery can pass.
VERDICT. Trend Reversal's edge needs a hold of years. Sold when breadth recovers to 0.55 (one to three months), it has
none: the other styles do better on every book.

Run:   python research/vyapti_exit.py synthetic | run | null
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
import style_blends as sb                          # noqa: E402
import style_hunt3 as H3                           # noqa: E402
import tape_atlas2 as A2                           # noqa: E402
import washout_hunt3 as W3                         # noqa: E402
import washout_hunt3_checks as C3                  # noqa: E402

LINES = {"RB": "Relative_Breadth", "CB": "Custom_Breadth"}
ENTRY, EXIT = 0.42, 0.55
STYLES = ("EW", "ERC", "HRP", "REVERSAL")
BASES = ("EW", "ERC", "HRP")
RUN = os.path.join(HERE, "vyapti_exit_run.pkl")


def trades(ad: pd.DataFrame, line: str) -> list:
    """(trigger session, exit signal session or None) for each monthly first session below ENTRY."""
    a = ad[LINES[line]]
    a = a[(a.index >= ED.WIN_START) & (a.index < ED.END)].dropna()
    b = a < ENTRY
    f = b & (b.astype(int).groupby(pd.PeriodIndex(a.index, freq="M")).cumsum() == 1)
    out = []
    for t in a.index[f.to_numpy()]:
        later = a.loc[t:]
        hit = later[later >= EXIT]
        out.append((t, hit.index[0] if len(hit) else None))
    return out


def settle(cal: pd.DatetimeIndex, t, x) -> tuple[int, int]:
    """Calendar positions of the buy (next close after t) and the sale (next close after x, or the last bar)."""
    i = cal.searchsorted(t, side="right")
    j = len(cal) - 1 if x is None else min(cal.searchsorted(x, side="right"), len(cal) - 1)
    return i, max(j, i)


# ══ BOOKS ════════════════════════════════════════════════════════════════════════════════════════════════════════════
def index_books(px: pd.DataFrame, i: int, prefix: str) -> dict:
    cal = px.index
    cols = np.array(px.columns)
    lo = max(0, i - sb.PANEL + 1)
    hist = [(t, pd.DataFrame({"symbol": cols, "price": px.iloc[k].to_numpy()}))
            for k, t in enumerate(cal[lo:i + 1], lo)]
    W = {k: sb.cut(sb.raw(hist, sb.METHOD[k]), None) for k in BASES}
    W["REVERSAL"] = sb.cut(sb.raw(hist, "REVERSAL"), None)
    return W


def stock_books(M: dict, i: int) -> dict:
    W3.N_UNI, W3.N_POS = 200, 30
    W = W3.books_at(M, i)[0]
    W = {k: W[k] for k in BASES}
    cal = M["level"].index
    win = slice(max(0, i - 251), i + 1)
    traded = M["level"].iloc[win].notna().mean()
    med = M["value"].iloc[win].median().where(traded >= 0.95).dropna()
    uni = list(med.sort_values(ascending=False, kind="stable").index[:200])
    W["REVERSAL"] = A2.minus_t_book(pd.Series({s: A2.t_at("S:" + s, M["level"][s], cal[i]) for s in uni}))
    return W


def live_books(px: pd.DataFrame, i: int) -> dict | None:
    cal = px.index
    cols = np.array(px.columns)
    lo = max(0, i - sb.PANEL + 1)
    hist = [(t, pd.DataFrame({"symbol": cols, "price": px.iloc[k].to_numpy()}))
            for k, t in enumerate(cal[lo:i + 1], lo)]
    prices = {s: float(p) for s, p in zip(cols, px.iloc[i]) if np.isfinite(p)}
    Tv = pd.Series({s: A2.t_at("L:" + s, px[s], cal[i]) for s in prices})
    if Tv.notna().sum() < 10:
        return None
    W = {}
    for k in BASES:
        b = nco.compute_nco_portfolio(hist, prices, 2.5e6, H3.LIVE_POS, method=sb.METHOD[k], max_pos_pct=H3.CAP)
        w = pd.Series(b["weightage_pct"].to_numpy() / 100.0, index=b["symbol"].astype(str))
        W[k] = w / w.sum()
    W["REVERSAL"] = A2.minus_t_book(Tv)
    return W


# ══ THE PROGRAM ══════════════════════════════════════════════════════════════════════════════════════════════════════
def program(ad: pd.DataFrame, line: str, price: pd.DataFrame, books, start=None, value=None) -> dict:
    """value: the price matrix the trades are VALUED on (default: price). null() passes a permuted one, so the books
    are built from real data and paid by another name's path."""
    cal = price.index
    P = (price if value is None else value).ffill(limit=5)
    rows = []
    for t, x in trades(ad, line):
        if start is not None and t < start:
            continue
        if t not in cal:
            t = cal[cal.searchsorted(t, side="right") - 1]
        i0 = cal.get_loc(t)
        i, j = settle(cal, t, x)
        if i >= len(cal):
            continue
        W = books(i0)
        if W is None:
            continue
        row = {"date": t, "buy": cal[i], "sell": cal[j], "open": x is None}
        for k in STYLES:
            w = W[k]
            w = w[(w > 0) & np.isfinite(P[w.index].iloc[i])]
            w = w / w.sum()
            r = (P[w.index].iloc[j] / P[w.index].iloc[i]).fillna(1.0)
            row[k] = float((w * r).sum()) * (1 - ED.COST_BP / 1e4) ** 2 - 1
        rows.append(row)
    return score(pd.DataFrame(rows))


def score(df: pd.DataFrame) -> dict:
    if df.empty:
        return dict(n=0)
    t0 = df["buy"].min()

    def xirr(k):
        tau = np.r_[((df["buy"] - t0).dt.days / 365.25).to_numpy(), ((df["sell"] - t0).dt.days / 365.25).to_numpy()]
        flows = np.r_[-np.full(len(df), ED.AMOUNT), ED.AMOUNT * (1 + df[k].to_numpy())]
        o = np.argsort(tau, kind="stable")
        return ED.xirr(tau[o] - tau[o][0], flows[o]) * 100
    m = (df["REVERSAL"] - df[list(BASES)].max(axis=1)) * 100
    x = {k: xirr(k) for k in STYLES}
    return dict(n=len(df), xirr=x, mean={k: df[k].mean() * 100 for k in STYLES},
                median={k: df[k].median() * 100 for k in STYLES}, ahead=float((m > 0).mean()),
                margin=float(m.mean()), days=float((df["sell"] - df["buy"]).dt.days.median()),
                passed=bool(x["REVERSAL"] > max(x[b] for b in BASES) and (m > 0).mean() >= 0.5 and m.mean() > 0),
                df=df)


def line_text(book: str, line: str, r: dict) -> str:
    if not r.get("n"):
        return f"{book} {line}: no trades"
    x, mu = r["xirr"], r["mean"]
    return (f"{book} {line}  n {r['n']:3d} · median hold {r['days']:.0f} days · XIRR " +
            " ".join(f"{k} {x[k]:6.2f}" for k in STYLES) + "\n          mean trade " +
            " ".join(f"{k} {mu[k]:+5.2f}%" for k in STYLES) +
            f" · REVERSAL beats the best of three {r['ahead']:4.0%}, mean margin {r['margin']:+.2f} pts → "
            f"{'pass' if r['passed'] else 'fail'}")


def all_books(permute: bool) -> dict:
    D = pickle.load(open(ED.DATA, "rb"))
    rng = np.random.default_rng(3)

    def perm(df, cols=None):
        if not permute:
            return df
        cols = list(df.columns) if cols is None else [c for c in cols if c in df.columns]
        m = dict(zip(cols, rng.permutation(cols)))
        return df.rename(columns=m)[df.columns]
    ipx = perm(D["px"])
    M = C3.matrices_clean()
    if permute:
        # one permutation for every matrix, among the stocks ever in the 200-name universe (rank_atlas's panel), so a
        # liquid name is never handed an untraded stock's path
        uni = sorted(set(pickle.load(open(os.path.join(HERE, "rank_atlas_data.pkl"), "rb"))["panel"]["sym"]))
        m = dict(zip(uni, rng.permutation(uni)))
        M = {k: (v.rename(columns=m)[v.columns] if isinstance(v, pd.DataFrame) else v) for k, v in M.items()}
    lpx = perm(pickle.load(open(H3.LIVE, "rb"))["px"])
    return dict(
        I=(ipx, lambda i: index_books(ipx, i, "I:"), None),
        S=(M["carry"], lambda i: stock_books(M, i), W3.START),
        L=(lpx, lambda i: live_books(lpx, i), pd.Timestamp("2024-01-01")),
    )


def go(permute: bool) -> dict:
    D = pickle.load(open(ED.DATA, "rb"))
    out = {}
    for book, (price, fn, start) in all_books(permute).items():
        A2._T.clear()
        for line in LINES:
            r = program(D["ad"], line, price, fn, start)
            out[(book, line)] = r
            print(line_text(book, line, r), flush=True)
        if book in ("I", "S", "L"):
            ok = all(out[(book, ln)].get("passed", False) for ln in LINES)
            print(f"   {book}: REVERSAL edge on both lines → {'YES' if ok else 'no'}", flush=True)
    return out


def null() -> None:
    """After the run (decides nothing): books from the real data, each name paid by another name's later path."""
    D = pickle.load(open(ED.DATA, "rb"))
    rng = np.random.default_rng(3)
    uni = sorted(set(pickle.load(open(os.path.join(HERE, "rank_atlas_data.pkl"), "rb"))["panel"]["sym"]))
    for book, (price, fn, start) in all_books(False).items():
        cols = uni if book == "S" else list(price.columns)
        cols = [c for c in cols if c in price.columns]
        val = price.rename(columns=dict(zip(cols, rng.permutation(cols))))[price.columns]
        A2._T.clear()
        for line in LINES:
            print(line_text(book, line, program(D["ad"], line, price, fn, start, value=val)), flush=True)


def synthetic() -> None:
    go(permute=True)


def run() -> None:
    if os.path.exists(RUN):
        raise SystemExit("the real run has been done")
    out = go(permute=False)
    pickle.dump({k: {kk: vv for kk, vv in v.items() if kk != "df"} for k, v in out.items()}, open(RUN, "wb"))


if __name__ == "__main__":
    {"synthetic": synthetic, "run": run, "null": null}[sys.argv[1]]()

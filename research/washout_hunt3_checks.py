"""
research/washout_hunt3_checks.py — checks on round three's pass, written after it (they decide nothing).

C1 THE ±35 % RULE. Setting every move beyond ±35 % to zero removes splits and bonuses but also genuine crashes, and a
   volatility or drawdown tilt holds more crash candidates. Here a big move is set aside only when it looks like a
   corporate action — a fall to 1/k of the price, k one of 1.25 … 10 (bonus and split ratios), within 3 % — and every
   other big move is kept as a real return.
C2 CONCENTRATION. Median tranche margin, and the margin with the five names that added most to the candidate removed.
C3 IS IT THE TRIGGER? The same styles bought on the first session of every month 2017-07 → 2026-12 (no trigger).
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

RATIOS = np.array([1.25, 4 / 3, 1.5, 5 / 3, 2, 2.5, 3, 4, 5, 6, 8, 10, 20])


def matrices_ca() -> dict:
    d = pd.read_parquet(W3.ARCHIVE)
    d = d[d["isin"].astype(str).str.startswith("INE")]
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values(["date", "symbol", "series"]).drop_duplicates(["date", "symbol"], keep="first")
    close = d.pivot(index="date", columns="symbol", values="close")
    prev = d.pivot(index="date", columns="symbol", values="prev_close").reindex_like(close)
    vol = d.pivot(index="date", columns="symbol", values="volume").reindex_like(close)
    ret = close / prev - 1
    k = prev / close
    near = np.zeros(k.shape, dtype=bool)
    kv = k.to_numpy()
    for r in RATIOS:
        near |= np.abs(kv / r - 1) < 0.03
    ca = (ret < -W3.MOVE) & pd.DataFrame(near, index=k.index, columns=k.columns)
    ret = ret.mask(ca, 0.0)
    print(f"C1: big moves {int((close / prev - 1).abs().gt(W3.MOVE).sum().sum())}, set aside as corporate actions"
          f" {int(ca.sum().sum())}, kept as real"
          f" {int(((close / prev - 1).abs() > W3.MOVE).sum().sum() - ca.sum().sum())}")
    level = (1 + ret.fillna(0.0)).cumprod().where(close.notna())
    return dict(ret=ret, big=ca, level=level, carry=level.ffill(), value=close * vol)


def program(M, D, days, label):
    cal = M["level"].index
    e = cal.searchsorted(ED.END, side="right") - 1
    end_lv = M["carry"].iloc[e]
    net = ED.AMOUNT * (1 - ED.COST_BP / 1e4)
    rows, contrib = [], {}
    for t in days:
        i = cal.get_loc(t)
        W = W3.books_at(M, i)[0]
        buy = M["carry"].iloc[i + 1]
        row = {"date": t, "tau": (cal[i + 1] - W3.START).days / 365.25}
        for k, w in W.items():
            v = net * w / buy[w.index] * end_lv[w.index]
            row[k] = float(v.sum())
            contrib.setdefault(k, pd.Series(dtype=float))
            contrib[k] = contrib[k].add(v - net * w, fill_value=0.0)
        rows.append(row)
    df = pd.DataFrame(rows).set_index("date")
    tau_end = (cal[e] - W3.START).days / 365.25
    x = {k: ED.xirr(np.r_[df["tau"].to_numpy(), tau_end], np.r_[-np.full(len(df), ED.AMOUNT), df[k].sum()]) * 100
         for k in W3.ALL}
    best = df[list(W3.BASES)].max(axis=1)
    print(f"\n{label} · {len(df)} purchases · XIRR " + " · ".join(f"{k} {v:.2f}" for k, v in x.items()))
    for k in W3.CANDS:
        m = (df[k] - best) / net * 100
        top = contrib[k].sort_values(ascending=False)
        print(f"   {k:9s} ahead {float((m > 0).mean()):4.0%} mean {m.mean():+6.1f} median {m.median():+6.1f} pts ·"
              f" top 5 names {', '.join(top.index[:5])} add {top.iloc[:5].sum() / (net * len(df)) * 100:.1f} pts of"
              f" {(df[k].sum() / (net * len(df)) - 1) * 100:.1f}")
    return df, contrib


if __name__ == "__main__":
    D = pickle.load(open(ED.DATA, "rb"))
    M = matrices_ca()
    cal = M["level"].index
    for tr in ED.TRIGGERS:
        program(M, D, W3.trigger_days(D, cal, tr), f"C1 {ED.TRIGGERS[tr]['label']} (real crashes kept)")
    s = pd.Series(cal, index=cal)
    s = s[(s >= W3.START) & (s < ED.END)]
    months = pd.DatetimeIndex(s.groupby([s.index.year, s.index.month]).first().to_list())
    program(M, D, months, "C3 every month's first session (no trigger)")

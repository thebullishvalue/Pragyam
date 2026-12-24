"""
research/tape_atlas2_checks.py — after tape_atlas2's run (decides nothing): in the stock book without the five names,
which stocks carry −T, and does it lead in each era of purchase?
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
import etf_breadth_deploy as ED                    # noqa: E402
import tape_atlas as TA                            # noqa: E402
import tape_atlas2 as A2                           # noqa: E402
import washout_hunt3 as W3                         # noqa: E402
import washout_hunt3_checks as C3                  # noqa: E402

D = pickle.load(open(ED.DATA, "rb"))
M = C3.matrices_ca()
M = dict(M, value=M["value"].drop(columns=[c for c in A2.FIVE if c in M["value"].columns]))
cal = M["level"].index
e = cal.searchsorted(ED.END, side="right") - 1
end_lv = M["carry"].iloc[e]
net = ED.AMOUNT * (1 - ED.COST_BP / 1e4)
dates = TA.union_dates(D)
dates = dates[dates >= W3.START].intersection(cal)
rows, gain = [], {}
for t in dates:
    i = cal.get_loc(t)
    W = W3.books_at(M, i)[0]
    win = slice(max(0, i - 251), i + 1)
    med = M["value"].iloc[win].median().where(M["level"].iloc[win].notna().mean() >= 0.95).dropna()
    uni = list(med.sort_values(ascending=False, kind="stable").index[:200])
    W["-T"] = A2.minus_t_book(pd.Series({s: A2.t_at("S:" + s, M["level"][s], t) for s in uni}))
    buy = M["carry"].iloc[i + 1]
    row = {"date": t, "tau": (cal[i + 1] - W3.START).days / 365.25}
    for k in A2.BASES + ("-T",):
        w = W[k]
        v = net * w / buy[w.index] * end_lv[w.index]
        row[k] = float(v.sum())
        gain[k] = gain.get(k, pd.Series(dtype=float)).add(v - net * w, fill_value=0.0)
    rows.append(row)
df = pd.DataFrame(rows).set_index("date")
tau_end = (cal[e] - W3.START).days / 365.25
ERAS = (("2017-19", "2017", "2020"), ("2020-22", "2020", "2023"), ("2023-26", "2023", "2027"), ("all", "2017", "2027"))
for name, a, b in ERAS:
    x = df[(df.index >= pd.Timestamp(a)) & (df.index < pd.Timestamp(b))]
    xi = {k: ED.xirr(np.r_[x["tau"].to_numpy(), tau_end], np.r_[-np.full(len(x), ED.AMOUNT), x[k].sum()]) * 100
          for k in A2.BASES + ("-T",)}
    m = (x["-T"] - x[list(A2.BASES)].max(axis=1)) / net * 100
    print(f"{name}: n {len(x)} · " + " · ".join(f"{k} {v:.2f}" for k, v in xi.items())
          + f" · ahead {float((m > 0).mean()):.0%} median {m.median():+.1f}")
tot = net * len(df)
for k in ("-T", "EW"):
    g = gain[k].sort_values(ascending=False)
    print(f"{k}: total gain {g.sum() / tot * 100:.1f} pts; top 5 {', '.join(g.index[:5])} add"
          f" {g.iloc[:5].sum() / tot * 100:.1f}; top 10 add {g.iloc[:10].sum() / tot * 100:.1f};"
          f" without its top 10: {(g.sum() - g.iloc[:10].sum()) / tot * 100:.1f}")

"""
research/anumaan_axes.py — the six Anumaan readings the owner named as axes, per symbol per day.

anumaan.pine (thebullishvalue/Indicator, v2.8) is pragyam.pine renamed; its Python reference,
research/anumaan.py, is byte-for-byte the engine vendored here as research/pragyam_engine.py. The axes, in
the owner's words (2026-12-06) and in the script's own definitions:

    x        the OUTER trend tape   the stretch ladder: ladX, the mean surprise of the H/2, H, 2H, 4H rungs,
                                    each as a fraction of its own learned band (anumaan.pine l. 452)
    θx       the INNER trend tape   T, the 63-, 126- and 252-bar moves in σ, averaged (l. 367)
    y        the OUTER risk tape    risk momentum, log(σ̂ₜ / σ̂ₜ₋H) (l. 362; the Python reference's `slope`
                                    is a different ratio, so this is computed here from σ̂ as the script does)
    θy       the INNER risk tape    prk, σ̂'s percentile rank among its last 500 bars (l. 356)
    z        the midline            where the close stands against midL = (upperₜ₋H + lowerₜ₋H) / 2, the
                                    middle of the cone drawn H bars ago (l. 637), in that cone's σ:
                                    zMid = log(close / midL) / (σ̂ₜ₋H · √H)
    θz       the histogram          u, the surprise column: the H-bar move over its forecast σ (l. 443)

Also kept: σ̂ (sig) and the pull-back mark (l. 541: T ≥ 1 and u crossing below zero), which Sanket's study
found to beat the equal-weight market over the next 21 sessions on the NSE 500 (+1.4% 2007-16, t 3.8;
+0.9% 2017-26, t 3.7) — read here as a diagnostic.

The data and its cleaning are research/pragyam_panels.py's, unchanged (same fetch, same repairs, same END);
only the columns kept differ, so the v14 files are untouched.

Run:   python research/anumaan_axes.py [nifty_50|dow_35|etf_book]      (all three by default)
Out:   research/anumaan_<universe>.pkl  {"panels": {axis: date × symbol}, "meta": {...}}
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

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import pragyam_engine as eng                      # noqa: E402
import pragyam_panels as pp                       # noqa: E402

H = 10
AXES = ("ladX", "T", "rMom", "prk", "zMid", "u")
KEEP = AXES + ("sig", "pull", "ladUp", "ladDn",    # ladUp / ladDn: rungs closed above / below (l. 450-451)
               "T63", "T126", "T252")             # the trend tape's three horizons, each in σ (l. 367)


def axes_of(d: pd.DataFrame) -> pd.DataFrame:
    """The six axes, σ̂ and the pull-back mark for one symbol, on its own trading days."""
    r = eng.run(d[["open", "high", "low", "close"]], H=H)
    sig = r["sig"]
    out = pd.DataFrame(index=r.index)
    out["ladX"] = r["ladX"]
    out["T"] = r["T"]
    out["rMom"] = np.log(sig / sig.shift(H))
    out["prk"] = r["prk"]
    mid = (r["upper"].shift(H) + r["lower"].shift(H)) / 2.0
    out["zMid"] = np.log(d["close"] / mid) / (sig.shift(H) * np.sqrt(H))
    out["u"] = r["u"]
    out["sig"] = sig
    out["ladUp"] = r["ladUp"]
    out["ladDn"] = r["ladDn"]
    lc = np.log(d["close"])
    for j in (63, 126, 252):
        out[f"T{j}"] = (lc - lc.shift(j)) / (sig * np.sqrt(j))
    out["pull"] = ((r["T"] >= 1.0) & (r["u"] < 0.0) & (r["u"].shift(1) >= 0.0)).astype(float)
    out.loc[r["T"].isna() | r["u"].isna() | r["u"].shift(1).isna(), "pull"] = np.nan
    return out


def build(key: str) -> None:
    t0 = time.time()
    tk = pp.tickers(key)
    frames = pp.fetch(tk)
    hol = pp.holiday_dates(frames)
    cols = {k: {} for k in KEEP}
    for t, d in frames.items():
        d = pp.clean(t, d, hol)
        if len(d) < eng.WARM + 20:
            continue
        a = axes_of(d)
        name = t.replace(".NS", "")
        for k in KEEP:
            cols[k][name] = a[k]
    panels = {k: pd.DataFrame(v).sort_index() for k, v in cols.items()}
    meta = dict(universe=key, built=len(cols["T"]), H=H, at=datetime.now().isoformat(timespec="seconds"))
    pickle.dump({"panels": panels, "meta": meta}, open(os.path.join(HERE, f"anumaan_{key}.pkl"), "wb"))
    print(f"built anumaan_{key}: {meta['built']} symbols · {time.time() - t0:.0f}s", flush=True)


def load(key: str) -> dict:
    return pickle.load(open(os.path.join(HERE, f"anumaan_{key}.pkl"), "rb"))["panels"]


if __name__ == "__main__":
    for k in (sys.argv[1:] or pp.UNIVERSES):
        build(k)

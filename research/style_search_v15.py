"""
research/style_search_v15.py — the v15 style search: five dynamical ideas (research/candidates/
h_dynamics.py) against the three shipped styles.

PROTOCOL — research/style_search_v14.py's, unchanged except for the family and the count:
    EXISTING    Equal Weight, ERC, HRP, as nco builds them; the same book, costs and panels.
    MECHANISM   on the 2007-19 discovery panels only, reported and never used to choose: each forecast's
                monthly rank IC with the next month's return (per era, Fama-MacBeth t); for the fragility
                switch, what high fragility was followed by (the market's next month; the defensive book
                against the growth book); for Kuramoto, the coupling K and its t on all of 2007-19.
    DISCOVERY   all twelve configurations on E1 (< 2014) and E2 (2014-19), Nifty 50 and Dow 30.
    FINALISTS   one per idea (five): the largest smallest margin over the four discovery cells; ties →
                the declared default.
    HOLDOUT     once, on the five finalists: E3 (≥ 2020), the point-in-time Dow, the ETF window, top-30.
    THE BAR     1. CELLS above the best of EW / ERC / HRP in all six. 2. SURVIVORSHIP: not behind it on the
                point-in-time Dow, E3. 3. SIGNIFICANCE: full-span t ≥ 2.638 (one-sided 5%, Bonferroni over
                the twelve configurations). 1 and 2 without 3 → UNPROVEN, not shipped; the owner decides.

Run:   python research/style_search_v15.py mechanism | discovery | holdout | report
"""
from __future__ import annotations

import itertools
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
import h_dynamics as Hd                           # noqa: E402

T_BAR = 2.638
DISC_PKL = os.path.join(HERE, "v15_discovery.pkl")
HOLD_PKL = os.path.join(HERE, "v15_holdout.pkl")
_DATA: dict = {}


def configs():
    for name, (_fn, grid) in Hd.CANDIDATES.items():
        keys = list(grid)
        for vals in itertools.product(*[grid[k] for k in keys]):
            yield name, dict(zip(keys, vals))


def label(name: str, params: dict) -> str:
    return name + "(" + ", ".join(f"{k}={v}" for k, v in params.items()) + ")"


def key_of(name, params):
    return (name, tuple(sorted(params.items())))


def _fn(name, params):
    f = Hd.CANDIDATES[name][0]
    return lambda ctx: f(ctx, **params)


def _job(args):
    name, params, u, n = args
    t0 = time.time()
    return (key_of(name, params), u, n), ss.run(_fn(name, params), _DATA[u], n), time.time() - t0


# ── mechanism ──────────────────────────────────────────────────────────────────────────────────────
def _fm(x):
    x = np.asarray([v for v in x if np.isfinite(v)], dtype=float)
    return (float(x.mean()), float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))), len(x)) if len(x) > 2 \
        else (np.nan, np.nan, len(x))


def _mech_universe(u):
    from scipy.stats import spearmanr
    d = ss.load(u, holdout=False)
    px, months = d["px"], d["months"]
    ic, frag = {}, []
    for i, a in enumerate(months[:-1]):
        b = months[i + 1]
        ctx = ss.Ctx(d, a)
        r = (px.loc[b] / px.loc[a] - 1.0).reindex(ctx.priced)
        era = "E1" if a < pd.Timestamp("2014-01-01") else "E2"
        for name, params in configs():
            if name not in Hd.SCORES:
                continue
            s = Hd.SCORES[name](ctx, **params).reindex(ctx.priced)
            m = np.isfinite(s) & r.notna()
            if m.sum() >= 10 and s[m].nunique() > 2:
                ic.setdefault((label(name, params), era), []).append(spearmanr(s[m], r[m])[0])
        fz = {h: Hd.fragility(d, a, h) for h in ("H0", "H0H1")}
        wh = pd.Series(ctx.raw["HRP"], dtype=float).reindex(ctx.priced).fillna(0.0)
        wg = Hd.C.kelly_egr(ctx, lam=1.0).reindex(ctx.priced).fillna(0.0)
        rr = r.fillna(0.0)
        frag.append(dict(date=a, **fz, ew=float(r.mean()), hrp=float((wh / wh.sum() * rr).sum()),
                         growth=float((wg / wg.sum() * rr).sum())))
    phi, _ = Hd.phase_table(d)
    K = Hd.coupling_k(phi, months[-1])
    return u, ic, pd.DataFrame(frag).set_index("date"), K


def mechanism() -> None:
    print(f"══ MECHANISM (2007-19 discovery panels) · {datetime.now():%Y-%m-%d %H:%M}", flush=True)
    with Pool(2) as pool:
        out = pool.map(_mech_universe, V.STOCKS)
    for u, ic, frag, K in out:
        print(f"\n── {u}")
        print("rank IC with next month's return (mean, t), E1 · E2:")
        for lab in dict.fromkeys(k[0] for k in ic):
            e1, e2 = _fm(ic.get((lab, "E1"), [])), _fm(ic.get((lab, "E2"), []))
            print(f"   {lab:40s} E1 {e1[0]:+.3f} (t {e1[1]:+.2f})   E2 {e2[0]:+.3f} (t {e2[1]:+.2f})")
        print(f"Kuramoto coupling K on 2007-19: {K[0]:+.3f} (t {K[1]:+.2f}) — positive = names pulled toward the crowd's phase")
        frag = frag.copy()
        frag["spread"] = frag["hrp"] - frag["growth"]
        for h in ("H0", "H0H1"):
            f = frag[h]
            ok = f.notna()
            c_ew = np.corrcoef(f[ok], frag.loc[ok, "ew"])[0, 1]
            print(f"fragility {h:4s}: corr with next month's EW return {c_ew:+.3f} · months flagged ≥0.5 / ≥1.0: "
                  f"{int((f >= 0.5).sum())} / {int((f >= 1.0).sum())} of {int(ok.sum())}")
            for thr in (0.5, 1.0):
                hi, lo = frag.loc[f >= thr, "spread"], frag.loc[ok & (f < thr), "spread"]
                print(f"   HRP − growth next month, fragility ≥ {thr}: {hi.mean() * 100:+.2f}% "
                      f"(t {_fm(hi)[1]:+.2f}, n {len(hi)}) · below: {lo.mean() * 100:+.2f}% (t {_fm(lo)[1]:+.2f}, n {len(lo)})")
            flagged = f[(f >= 1.0) & (f.index >= "2007-06-01") & (f.index < "2009-07-01")]
            print(f"   2007-06 → 2009-06 months flagged ≥1.0: {', '.join(d.strftime('%Y-%m') for d in flagged.index) or 'none'}")


# ── discovery / holdout ────────────────────────────────────────────────────────────────────────────
def margins(runs, base, eras) -> pd.DataFrame:
    rows = []
    for name, params in configs():
        k = key_of(name, params)
        row = dict(idea=name, config=label(name, params), key=k, default=params == Hd.DEFAULTS[name])
        for u in V.STOCKS:
            for _, x in V.era_table({k: runs[(k, u, None)]}, base[u], eras).iterrows():
                row[f"{u}:{x['era']}"] = x["margin"]
        cells = [c for c in row if ":" in str(c)]
        row["min_margin"] = min(row[c] for c in cells)
        row["cells_beaten"] = sum(row[c] > 0 for c in cells)
        rows.append(row)
    return pd.DataFrame(rows)


def finalists(disc) -> pd.DataFrame:
    m = margins(disc["runs"], disc["base"], V.DISC_ERAS)
    m = m.sort_values(["idea", "min_margin", "default"], ascending=[True, False, False], kind="stable")
    return m.groupby("idea", sort=False).head(1)


def discovery() -> None:
    for u in V.STOCKS:
        _DATA[u] = ss.load(u, holdout=False)
    base = {u: V._existing(_DATA[u]) for u in V.STOCKS}
    jobs = [(n, p, u, None) for n, p in configs() for u in V.STOCKS]
    runs = {}
    with Pool(4) as pool:
        for key, r, secs in pool.imap_unordered(_job, jobs):
            runs[key] = r
            print(f"  {key[1]:9s} {label(key[0][0], dict(key[0][1])):48s} {secs:5.0f}s", flush=True)
    pickle.dump(dict(runs=runs, base=base, at=datetime.now().isoformat(timespec="seconds")), open(DISC_PKL, "wb"))
    report_discovery()


def report_discovery() -> None:
    disc = pickle.load(open(DISC_PKL, "rb"))
    pd.set_option("display.width", 250)
    print(f"\n══ DISCOVERY (run {disc['at']}) · net CAGR margin over the best of EW/ERC/HRP per cell, %/yr")
    m = margins(disc["runs"], disc["base"], V.DISC_ERAS)
    print(m.drop(columns=["key", "default"]).round(2).to_string(index=False))
    print("\nFINALISTS:")
    print(finalists(disc)[["idea", "config", "min_margin", "cells_beaten"]].round(2).to_string(index=False))


def holdout() -> None:
    if os.path.exists(HOLD_PKL):
        raise SystemExit("the holdout has been run once already — see " + HOLD_PKL)
    fin = finalists(pickle.load(open(DISC_PKL, "rb")))
    picks = [(r["idea"], dict(r["key"][1])) for _, r in fin.iterrows()]
    import style_search_pit as P
    for u in V.STOCKS + ("etf_27",):
        _DATA[u] = ss.load(u, holdout=True)
    _DATA["dow_pit"] = pickle.load(open(P.PKL, "rb"))
    jobs = [(n, p, u, None) for n, p in picks for u in V.STOCKS + ("etf_27",)]
    jobs += [(n, p, u, 30) for n, p in picks for u in V.STOCKS]
    runs = {}
    with Pool(4) as pool:
        for key, r, secs in pool.imap_unordered(_job, jobs):
            runs[key] = r
            print(f"  {key[1]:9s} n={str(key[2]):4s} {label(key[0][0], dict(key[0][1])):48s} {secs:5.0f}s", flush=True)
    init = ss.Ctx.__init__

    def pit_init(self, data, a):
        init(self, data, a)
        self.priced = pd.Index([s for s in self.priced if P.member(s, a)])
    ss.Ctx.__init__ = pit_init
    try:
        base_pit = {k: ss.run(lambda c, k=k: c.raw[k], _DATA["dow_pit"]) for k in V.EXISTING}
        for n, p in picks:
            runs[(key_of(n, p), "dow_pit", None)] = ss.run(_fn(n, p), _DATA["dow_pit"])
    finally:
        ss.Ctx.__init__ = init
    base = {u: V._existing(_DATA[u]) for u in V.STOCKS + ("etf_27",)}
    base30 = {u: V._existing(_DATA[u], 30) for u in V.STOCKS}
    pickle.dump(dict(runs=runs, base=base, base30=base30, base_pit=base_pit, picks=picks,
                     at=datetime.now().isoformat(timespec="seconds")), open(HOLD_PKL, "wb"))
    report_holdout()


def report_holdout() -> None:
    H = pickle.load(open(HOLD_PKL, "rb"))
    runs, base = H["runs"], H["base"]
    pd.set_option("display.width", 250)
    e3 = lambda r: ss._era(r, "2020-01-01", None)      # noqa: E731
    rows = []
    for n, p in H["picks"]:
        k = key_of(n, p)
        row, ok = dict(style=label(n, p)), True
        for u in V.STOCKS:
            for _, x in V.era_table({k: runs[(k, u, None)]}, base[u], V.ALL_ERAS).iterrows():
                row[f"{u[:4]}:{x['era']}"] = x["margin"]
                ok &= x["margin"] > 0
        row["pit_E3"] = V.cagr(e3(runs[(k, "dow_pit", None)])) - max(V.cagr(e3(v)) for v in H["base_pit"].values())
        ex = [(runs[(k, u, None)]["ret"] - base[u][max(V.EXISTING, key=lambda q: V.cagr(base[u][q]))]["ret"]).rename(u)
              for u in V.STOCKS]
        X = pd.concat(ex, axis=1).dropna().mean(axis=1)
        row["t_full"] = float(X.mean() / (X.std(ddof=1) / np.sqrt(len(X))))
        row["excess_pa"] = float(X.mean() * 1200)
        row["etf"] = V.cagr(runs[(k, "etf_27", None)]) - max(V.cagr(v) for v in base["etf_27"].values())
        for u in V.STOCKS:
            row[f"top30_{u[:4]}"] = V.cagr(runs[(k, u, 30)]) - max(V.cagr(v) for v in H["base30"][u].values())
        row["VERDICT"] = ("ACCEPTED" if ok and row["pit_E3"] >= 0 and row["t_full"] >= T_BAR else
                          "UNPROVEN" if ok and row["pit_E3"] >= 0 else "REJECTED")
        rows.append(row)
    print(f"\n══ HOLDOUT (run {H['at']}) · margins over the best of EW/ERC/HRP, %/yr net")
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    for u in V.STOCKS:
        t = {q: ss.metrics(v) for q, v in base[u].items()}
        for n, p in H["picks"]:
            t[label(n, p)] = ss.metrics(runs[(key_of(n, p), u, None)])
        print(f"\n{u} full span:\n" + pd.DataFrame(t).T[["cagr", "vol", "ret_vol", "maxdd", "turnover"]].round(2).to_string())


if __name__ == "__main__":
    {"mechanism": mechanism, "discovery": discovery, "holdout": holdout,
     "report": lambda: (report_discovery(), os.path.exists(HOLD_PKL) and report_holdout())}[
        sys.argv[1] if len(sys.argv) > 1 else "report"]()

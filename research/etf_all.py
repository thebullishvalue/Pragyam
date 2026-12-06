"""
research/etf_all.py — every idea of the style-research series on the ETF book, lump sum and SIP; the series' close.

THE QUESTION (owner, 2026-12-06)
    "Run all the ideas we tested until now on this ETF book, and SIP mode. Analyse the verdict and let's finalise
    this style-research series."

PRE-REGISTRATION (written and committed before any configuration below is run on this book, but one: A0)
═══════════════════════════════════════════════════════════════════════════════════════════════════════════

1 · THE BOOK. research/sip_test.py's ETF book through its indices: 21 sleeves (17 Indian indices, gold, silver,
    Nasdaq 100 and S&P 500 in rupees), 182 months, 2011-08 → 2026-09, 10 bp. Anumaan readings as built there; the
    Pragyam risk-engine panels (pragyam_panels' engine at its defaults), which the v14 family F reads, are built
    here from the same cleaned bars. A supplementary run on the funds as listed (27 funds, 25 months) is reported
    beside it and decides nothing: 25 months judge nothing, and learned maps need 36.

2 · THE IDEAS — every configuration each study declared, unchanged, 66 in all:
        v14 ten-style search, families F and G (style_search_v14.configs)                        22
        Anumaan-HRP, three geometries × two blends (anumaan_hrp.configs)                          6
        v15 five dynamical ideas (style_search_v15.configs)                                       12
        midline regime: standalone ×2, monthly layer ×3, daily layer ×3 (midline_layer.configs)   8
        rung count K1-K5 (count_pulse.CONFIGS)                                                     5
        daily count D1, D2 and composite-proportional ×6 (daily_count.CONFIGS)                     8
        custom HRP from the tapes A0-A4 (anumaan_custom_hrp.CONFIGS) — A0 is Anumaan Tree          5
    A0's result on this book is already known (sip_test.py: +0.64%/yr over ERC, t 1.02); it is run again here
    unchanged, as one of the 66. Baselines: Equal Weight, ERC and HRP (sip_test's runs). All at the full book
    (no top-N cut), as each study ran its configurations.

3 · MEASURED, per configuration
    LUMP SUM   CAGR per era (E1 to 2013, E2 2014-19, E3 2020-26) and over the full span; the margin over the best
               of EW / ERC / HRP per era; t of the monthly difference against the full span's best (ERC).
    SIP        one unit a month (sip_test.sip): full-span XIRR against ^NSEI, NIFTYBEES and Equal Weight's SIP;
               the share of the 123 five-year and 63 ten-year SIPs that beat Equal Weight's, and ^NSEI's.

4 · THE FINAL RULE. An idea is put forward as a Pragyam style only if one of its configurations, on this book,
        (a) beats the best of EW / ERC / HRP over the full span with t ≥ 3.17 (one-sided 5%, Bonferroni over 66);
        (b) is ahead of the best in at least two of the three eras; and
        (c) its SIP beats Equal Weight's in a majority of both the 5- and the 10-year windows.
    Every idea has already failed its stock tests (Nifty 50, Dow 30, the Dow's actual members, and for A0 two
    fresh universes), so a pass here would make a style for multi-asset ETF books only — and would be stated so.
    If none passes, the series closes: no new style ships, Pragyam keeps its styles as they are, and the record
    stands in research/.

PRE-STATED EXPECTATION. Most ideas sit within a point or two of Equal Weight / ERC. The tree-based ones (Anumaan-HRP,
the custom HRP) gain from splitting the foreign and precious-metal sleeves off the Indian cluster; trend tilts gain
from 2020-26, when gold, silver and the Nasdaq ran. Nothing reaches t 3.17 on 182 months.

RESULT (run 2026-12-06 17:22; recorded after it)
═══════════════════════════════════════════════════
All 66 ran on both books, no errors. One correction, after the run and disclosed: daily_count's three P·…·15
configurations carry their position count; the driver had run them on the full book (identical to P·…·30). They
were rerun at 15 names against EW / ERC / HRP at 15 (fix(); the as-run series are kept in etf_all.pkl). Neither
version is near the bar.

ETF BOOK THROUGH ITS INDICES, 2011-08 → 2026-09, 182 months. Baselines: EW 12.73%/yr · ERC 13.76 · HRP 13.37 —
ERC the best over the full span; Equal Weight, 17 of whose 21 sleeves are one Indian cluster, the worst.
    NONE OF THE 66 PASSES. Highest t against ERC: 1.02 (A0) — none reaches even the uncorrected 1.645.
    Ahead of the best over the full span: 5 of 66 —
        A0 custom HRP, all four roles     14.40  +0.64  t 1.02   ahead in E3 only
        A2 volatility ← trend tape         14.32  +0.56  t 0.90   E3 only
        spectral_parity (v14)              14.26  +0.50  t 0.73   E2, E3
        moving_frame(c=1) (v15)            14.13  +0.37  t 0.67   E2, E3
        A1 structure ← risk tapes          14.00  +0.25  t 0.61   E2, E3
    Mean margin over the best, by study: custom HRP +0.12 · Anumaan-HRP −0.29 · v15 −0.74 · v14 −0.77 ·
    midline −1.74 · rung count −2.11 · daily count −3.63. Ahead of the best: E1 7 of 66, E2 15, E3 12.
SIP (one unit a month, XIRR): ^NSEI 9.75 · NIFTYBEES 10.91 · EW 14.18 · ERC 14.86 · HRP 14.17.
    64 of 66 beat ^NSEI and 61 beat NIFTYBEES; 27 beat Equal Weight's SIP and 10 beat ERC's. The best SIPs —
    topological_switch(1, H0H1) 15.82, spectral_parity 15.74, A0 15.71 — are 0.9-1.0 above ERC's. 25 of 66 beat
    EW in most 5- and 10-year windows, as ERC itself does (62% / 86%).
FUNDS AS LISTED, 25 months (decides nothing): HRP 7.56 the best baseline; NIFTYBEES SIP −6.34. Highest: daily
    count P·D·30 12.58 (+5.02, t 0.75), topological_switch 9.35; A0 6.15.

VERDICT — the series closes. By the rule fixed before the run, no idea becomes a Pragyam style: none clears the
bar on the ETF book, as none cleared it on Nifty 50, Dow 30 or the Dow's actual members. What beats the Nifty in
an ETF SIP is the book — gold, silver and US equity beside the Indian sectors — and the shipped ERC already holds
it well: SIP 14.86 against NIFTYBEES 10.91, ahead of ^NSEI in 84% of 5-year and 100% of 10-year SIPs. The best
Anumaan-built allocations add under a point of XIRR to that, at t ≈ 1, all of it after 2020.


Run:   python research/etf_all.py build | run | report
"""
from __future__ import annotations

import os
import pickle
import shutil
import sys
import time
import warnings
from datetime import datetime
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import norm

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "candidates"))
sys.path.insert(0, os.path.dirname(HERE))

import style_search as ss                         # noqa: E402
import style_search_v14 as V                      # noqa: E402
import style_search_v15 as V15                    # noqa: E402
import f_pragyam as F                             # noqa: E402
import pragyam_panels as pp                       # noqa: E402
import pragyam_engine as eng                      # noqa: E402
import anumaan_hrp as AH                          # noqa: E402
import midline_layer as ML                        # noqa: E402
import count_pulse as CP                          # noqa: E402
import daily_count as DC                          # noqa: E402
import anumaan_custom_hrp as H                    # noqa: E402
import sip_test as S                              # noqa: E402

IDX, ETF = S.IDX, S.ETF
for _u in (IDX, ETF):
    F.ENGINE_KEY[_u] = _u
K = 66
T_BAR = float(norm.ppf(1.0 - 0.05 / K))
OUT = os.path.join(HERE, "etf_all.pkl")


# ── the risk-engine panels for the two books ───────────────────────────────────────────────────────
def build() -> None:
    t0 = time.time()
    frames = pp.fetch(sorted(set(S.SLEEVES.values()) | {"INR=X"}))
    fx = frames.pop("INR=X")["close"]
    hol = pp.holiday_dates(frames)
    cols = {k: {} for k in pp.KEEP}
    for name, t in S.SLEEVES.items():                 # exactly sip_test.build_index's bars
        d = pp.clean(t, frames[t], hol)
        jump = d["close"].pct_change().abs().iloc[:20]
        if (jump >= 0.6).any():
            d = d.loc[jump[jump >= 0.6].index[-1]:]
        if name in S.IN_USD:
            f = fx.reindex(d.index).ffill(limit=5)
            d = d[f.notna()].copy()
            for c in ("open", "high", "low", "close"):
                d[c] = d[c] * f[f.notna()]
        r = eng.run(d[["open", "high", "low", "close"]])
        for k in pp.KEEP:
            cols[k][name] = r[k]
    panels = {k: pd.DataFrame(v).sort_index() for k, v in cols.items()}
    pickle.dump({"panels": panels, "meta": dict(universe=IDX, at=datetime.now().isoformat(timespec="seconds"))},
                open(os.path.join(HERE, f"pragyam_{IDX}.pkl"), "wb"))
    # the funds as listed: the same tickers, fetch, clean and engine as research/pragyam_etf_book.pkl
    shutil.copyfile(os.path.join(HERE, "pragyam_etf_book.pkl"), os.path.join(HERE, f"pragyam_{ETF}.pkl"))
    print(f"engine panels: {IDX} {len(panels['sig'].columns)} sleeves · {ETF} from pragyam_etf_book · {time.time() - t0:.0f}s")


# ── the 66 ─────────────────────────────────────────────────────────────────────────────────────────
def configs() -> list:
    out = []
    for fam, name, p in V.configs():
        out.append(("v14", V.label(name, p), ("m", ("v14", fam, name, tuple(p.items())))))
    for g, a in AH.configs():
        out.append(("Anumaan-HRP", AH.label(g, a), ("m", ("ah", g, a))))
    for name, p in V15.configs():
        out.append(("v15", V15.label(name, p), ("m", ("v15", name, tuple(p.items())))))
    for c in ML.configs():
        out.append(("midline", ML.label(c), ("d", c) if c[0] == "P3" else ("m", ("ml",) + tuple(c))))
    for k in CP.CONFIGS:
        out.append(("rung count", f"{k} {CP.NAMES[k]}", ("m", ("cp", k))))
    for c in DC.CONFIGS:
        out.append(("daily count", DC.label(c), ("m", ("dc",) + tuple(c))))
    for k in H.CONFIGS:
        out.append(("custom HRP", f"{k} {H.NAMES[k]}", ("m", ("h", k))))
    assert len(out) == K, len(out)
    return out


def fn_of(spec):
    tag = spec[0]
    if tag == "v14":
        return V.fn_of(spec[1], spec[2], dict(spec[3]))
    if tag == "ah":
        return lambda c: AH.anumaan_hrp(c, spec[1], spec[2])
    if tag == "v15":
        return V15._fn(spec[1], dict(spec[2]))
    if tag == "ml":
        return (lambda c: ML.standalone(c, spec[2])) if spec[1] == "P1" else (lambda c: ML.layer_monthly(c, spec[2]))
    if tag == "cp":
        return lambda c: CP.style(c, spec[1])
    if tag == "dc":
        return lambda c: DC.style(c, tuple(spec[1:]))
    if tag == "h":
        return lambda c: H.style(c, spec[1])
    raise KeyError(tag)


_DATA: dict = {}


def _job(args):
    i, u = args
    study, label, (kind, spec) = configs()[i]
    d = _DATA[u]
    t0 = time.time()
    try:
        r = ML.run_daily(d, spec[1], ML.M_LAYER) if kind == "d" else ss.run(fn_of(spec), d)
        err = None
    except Exception as e:                            # a configuration that cannot run on a book is recorded so
        r, err = None, f"{type(e).__name__}: {e}"
    return (i, u), r, err, time.time() - t0


def run() -> None:
    if os.path.exists(OUT):
        raise SystemExit("the run has been done once already — see " + OUT)
    for u in (IDX, ETF):
        _DATA[u] = ss.load(u, holdout=True)
    jobs = [(i, u) for u in (IDX, ETF) for i in range(K)]
    res, errs = {}, {}
    t0 = time.time()
    with Pool(4) as pool:
        for n, (key, r, err, dt) in enumerate(pool.imap_unordered(_job, jobs), 1):
            res[key] = r
            if err:
                errs[key] = err
            if n % 12 == 0 or err:
                print(f"  {n}/{len(jobs)} · {time.time() - t0:.0f}s" + (f" · {configs()[key[0]][1]} on {key[1]}: {err}" if err else ""), flush=True)
    base = {u: pickle.load(open(os.path.join(HERE, f"sip_{u}.pkl"), "rb"))["base"] for u in (IDX, ETF)}
    pickle.dump(dict(runs=res, errors=errs, base=base, labels=[(s, l) for s, l, _ in configs()],
                     at=datetime.now().isoformat(timespec="seconds")), open(OUT, "wb"))
    print(f"done · {len(res)} runs · {len(errs)} errors · {time.time() - t0:.0f}s")


def fix() -> None:
    """Correction after the run: daily_count's P·…·15 configurations carry their position count (15) as part of
    the configuration — daily_count ran them through ss.run(…, n=15) against baselines cut to 15 — and the driver
    above ran them on the full book. They are rerun at 15 against EW / ERC / HRP at 15; the as-run series are kept."""
    R = pickle.load(open(OUT, "rb"))
    if "fixed_at" in R:
        raise SystemExit("already corrected")
    R["as_registered"], R["base15"] = {}, {}
    for u in (IDX, ETF):
        d = ss.load(u, holdout=True)
        R["base15"][u] = V._existing(d, 15)
        for i, (study, label, (kind, spec)) in enumerate(configs()):
            if spec[0] == "dc" and spec[3] == 15:
                R["as_registered"][(i, u)] = R["runs"][(i, u)]
                R["runs"][(i, u)] = ss.run(fn_of(spec), d, 15)
    R["fixed_at"] = datetime.now().isoformat(timespec="seconds")
    pickle.dump(R, open(OUT, "wb"))
    print("corrected", sorted(R["as_registered"]))


# ── the report ─────────────────────────────────────────────────────────────────────────────────────
def _sip_stats(st: pd.Series, ew: pd.Series, bench: dict, ends: pd.Series) -> dict:
    out = {"XIRR": 100 * S.sip(st, ends.iloc[-1]), "XIRR_EW": 100 * S.sip(ew, ends.iloc[-1])}
    for k, b in bench.items():
        out[f"XIRR_{k}"] = 100 * S.sip(b, ends.iloc[-1])
    for L in S.HORIZONS:
        de, dn = [], []
        for s0 in range(0, len(st) - L + 1):
            sl, e = slice(s0, s0 + L), ends.iloc[s0 + L - 1]
            x = S.sip(st.iloc[sl], e)
            de.append(x - S.sip(ew.iloc[sl], e))
            dn.append(x - S.sip(bench["NSEI"].iloc[sl], e))
        if de:
            out[f"{L // 12}y_vs_EW"] = 100 * float(np.mean(np.array(de) > 0))
            out[f"{L // 12}y_vs_NSEI"] = 100 * float(np.mean(np.array(dn) > 0))
            out[f"{L // 12}y_med_vs_EW"] = 100 * float(np.median(de))
    return out


def report() -> None:
    R = pickle.load(open(OUT, "rb"))
    B = S.bench_prices()
    rows = {}
    for u in (IDX, ETF):
        d = ss.load(u, holdout=True)
        months = d["months"]
        nxt = dict(zip(months[:-1], months[1:]))
        idx = R["base"][u]["EW"].index
        ends = pd.Series([nxt[a] for a in idx], index=idx)
        bench = {}
        for k, tk in (("NSEI", "^NSEI"), ("NIFTYBEES", "NIFTYBEES.NS")):
            bp = B[tk].dropna()
            bench[k] = pd.Series([float(bp.loc[:e].iloc[-1]) / float(bp.loc[:a].iloc[-1]) - 1.0 for a, e in zip(idx, ends)], index=idx)
        b15 = R.get("base15", {}).get(u)
        labels = R["labels"] + [("baseline", k) for k in ("EW", "ERC", "HRP")] + \
            ([("baseline at 15", k) for k in ("EW", "ERC", "HRP")] if b15 else [])
        for i, (study, label) in enumerate(labels):
            base = b15 if (study == "baseline at 15" or ((i, u) in R.get("as_registered", {}))) else R["base"][u]
            full_best = max(("EW", "ERC", "HRP"), key=lambda k: V.cagr(base[k]))
            ew = base["EW"]["ret"]
            r = R["runs"].get((i, u)) if not study.startswith("baseline") else base[label]
            if r is None:
                rows[(u, study, label)] = dict(error=R["errors"].get((i, u), "missing"))
                continue
            row = {}
            ahead = 0
            for era, a, b in V.ALL_ERAS:
                x = ss._era(r, a, b)
                bs = {k: V.cagr(ss._era(base[k], a, b)) for k in ("EW", "ERC", "HRP")}
                row[era] = V.cagr(x)
                row[f"{era}±best"] = row[era] - max(bs.values())
                ahead += row[f"{era}±best"] > 0
            row["ALL"] = V.cagr(r)
            row["ALL±best"] = row["ALL"] - max(V.cagr(base[k]) for k in ("EW", "ERC", "HRP"))
            x = (r["ret"] - base[full_best]["ret"].reindex(r.index)).dropna()
            row["t"] = float(x.mean() / x.std() * np.sqrt(len(x))) if x.std() > 0 else 0.0
            row["eras_ahead"] = ahead
            row.update(_sip_stats(r["ret"].reindex(idx), ew, bench, ends))
            row["PASS"] = bool(row["t"] >= T_BAR and ahead >= 2 and row.get("5y_vs_EW", 0) > 50 and row.get("10y_vs_EW", 0) > 50)
            rows[(u, study, label + (" (at 15, corrected)" if (i, u) in R.get("as_registered", {}) else ""))] = row
    T = pd.DataFrame.from_dict(rows, orient="index")
    pickle.dump(dict(table=T, at=datetime.now().isoformat(timespec="seconds")), open(os.path.join(HERE, "etf_all_result.pkl"), "wb"))
    pd.set_option("display.width", 260)
    pd.set_option("display.max_rows", 200)
    print(f"══ ALL {K} CONFIGURATIONS · bar t ≥ {T_BAR:.2f} · run {R['at']} · errors {len(R['errors'])}")
    for u, title in ((IDX, "ETF book through its indices · 2011-08 → 2026-09 · 182 months"),
                     (ETF, "ETF book, funds as listed · 2024-09 → 2026-09 · 25 months (decides nothing)")):
        t = T.loc[u]
        print(f"\n── {title}")
        if u == IDX:
            cols = ["E1±best", "E2±best", "E3±best", "ALL", "ALL±best", "t", "eras_ahead", "XIRR", "XIRR_EW",
                    "5y_vs_EW", "10y_vs_EW", "5y_med_vs_EW", "5y_vs_NSEI", "10y_vs_NSEI", "PASS"]
        else:
            cols = ["ALL", "ALL±best", "t", "XIRR", "XIRR_EW"]
        print(t[[c for c in cols if c in t.columns]].round(2).to_string())
        print(f"   benchmarks: ^NSEI SIP {t['XIRR_NSEI'].dropna().iloc[0]:.2f} · NIFTYBEES SIP {t['XIRR_NIFTYBEES'].dropna().iloc[0]:.2f}")
    if "error" in T.columns:
        print("\nerrors:", T["error"].dropna().to_dict())


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    {"build": build, "run": run, "fix": fix, "report": report}[cmd]()

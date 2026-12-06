"""
research/midline_layer.py — the midline regime: Anumaan's midline cross, read as continuation, tested on its own
and as a layer on the shipped styles.

THE CLAIM (owner, 2026-12-06)
    "When price crosses below the midline it continues to go down, and when it crosses above the midline it
    continues to go up, provided the ladder tape is green." Make the current styles conscious of it.

PRE-REGISTRATION (written and committed before any number below was run)
═════════════════════════════════════════════════════════════════════════

1 · THE PRIMITIVES, from anumaan.pine v2.8 (research/anumaan_axes.py runs its own engine):
    midline     midL_t = (upper_{t−H} + lower_{t−H}) / 2, the centre of the cone drawn H = 10 bars ago (l. 637)
    side        s_t = +1 when the close is above it, −1 below (l. 638); sign(zMid) is the same reading
    crosses     up: s_{t−1} = −1, s_t = +1;  down: s_{t−1} = +1, s_t = −1, on each name's own bars (l. 639-640)
    ladder      the stretch ladder's hue: GREEN when ladX ≥ 0 (l. 1349); clearly green with one or more rungs
                closed above their bands (ladUp ≥ 1), solid with three or more (ladUp ≥ 3) (l. 1350)

2 · THE MIDLINE REGIME — a three-state machine per name, read on each close, causal:
        UP    (+1)  from an up-cross made while the ladder is green, until the next cross either way
        DOWN  (−1)  from a down-cross, until the next cross either way
        NEUTRAL (0) from an up-cross made while the ladder is red, and before a name's first cross
    That is the claim read literally — the ladder qualifies the up-cross. The SYMMETRIC reading also asks the
    down-cross to be confirmed: DOWN only from a down-cross made while the ladder is red; a down-cross with the
    ladder green → NEUTRAL. "Continues" is read as persistence: the state holds until price crosses back.

3 · WHAT THE CLAIM IMPLIES, testably (Part A, an event study on the daily panels; no portfolio involved):
    A1  EVENT CONTINUATION  after a qualified up-cross, the next h sessions' return beats the universe's equal-
                            weighted return over the same h; after a down-cross it trails it. h ∈ {1, 5, 10, 21}.
                            Relative to the universe so the market's own move is not read as continuation.
    A2  STATE PERSISTENCE   on any day, names in UP beat names in DOWN over the next session (the regime, not
                            only the cross bar): the daily spread, Newey-West t, annualised.
    A3  THE LADDER'S ROLE   qualified up-crosses (green, clearly green, solid) against unqualified ones (red).
    Units: % relative return; t from the per-date mean (events on one date are one observation), Newey-West
    with h − 1 lags. Reported for literal and symmetric readings; nothing is chosen from it.

4 · THE PORTFOLIO FORMS (Part B; each a configuration under the bar):
    P1  STANDALONE, monthly            Equal Weight × m(state), m = (UP 2, NEUTRAL 1, DOWN 0): hold the names
                                       continuing up at double weight, drop the ones continuing down.
                                       readings ∈ {literal*, symmetric}.                         2 configurations
    P2  LAYER, monthly                 each shipped style × m(state), m = (UP 1.5, NEUTRAL 1, DOWN 0.5), read
                                       at the rebalance close and held for the month — what the app could do.
                                       style ∈ {EW, ERC, HRP}, literal reading.                  3 configurations
    P3  LAYER, daily                   the same m on the same monthly style target, the book reset at EVERY
                                       close to (target × m(today's state)) and charged costs every day — the
                                       claim at its own speed. style ∈ {EW, ERC, HRP}.            3 configurations
    Shown beside P3, not ruled on: the same daily engine with m ≡ 1 (each style rebalanced daily to its own
    target), so the layer's effect can be read apart from daily rebalancing. If every state's multiplier is
    zero (all names DOWN under P1), the month or day holds the style's own weights.

5 · THE BAR — research/style_search_v14.py's, on these eight configurations:
    1. CELLS        net CAGR above the best of EW / ERC / HRP (as shipped, monthly) in all six cells.
    2. SURVIVORSHIP not behind them on the point-in-time Dow, E3.
    3. SIGNIFICANCE full-span t ≥ 2.498 (one-sided 5%, Bonferroni over eight).
    No selection: all eight go through. And for "what happens as a layer": each layer against ITS OWN style,
    per cell, with the full-span t of the monthly difference.
    ORDER: Part A and Part B on 2007-19 first, recorded and committed; then 2020+ and the point-in-time Dow,
    once.

PRE-STATED EXPECTATION. Against the claim: Anumaan's own study found the 10 bars after a midline cross no
different from any other (151 instruments, 2001-26; "long above, flat below" Sharpe 0.24 against 0.48), and a
column flip — the same event — with the ladder leaning its way followed through by 0.2 σ×100 (t 0.3). Across
names, the distance above the midline predicted LOWER next-month returns (rank IC −0.055, t −2.5, Nifty
2014-19; research/anumaan_hrp.py M3): one-month reversal, the opposite of continuation. If the claim holds
anywhere it is likeliest at h = 1-5 sessions, where daily costs then take it.

RESULT — recorded below after the runs, never before.

DISCOVERY, 2007-19 (run 2026-12-06, recorded and committed before the holdout)
    Sanity: the midline runs reproduce Anumaan's guide (median 4 bars; 8% last 20+ bars, the guide says one in
    eleven). On Nifty, 2007-19, names spend 32% of days UP, 44% DOWN and 9% NEUTRAL; the rest are before a
    name's first cross.

    PART A, relative to the universe's equal-weighted return (% over h sessions, Newey-West t):
                                     Nifty 50                              Dow 30
                          h=1          h=5          h=21         h=1          h=5          h=21
      up-cross, green    +0.03 (1.0)  −0.02 (−0.3) −0.11 (−0.9)  −0.00 (−0.1) −0.04 (−0.8) −0.13 (−1.2)
      up-cross, red      +0.03 (0.6)  −0.11 (−1.1) −0.25 (−1.1)  +0.04 (1.0)  +0.06 (0.7)  −0.18 (−0.8)
      down-cross, any    −0.04 (−1.6) −0.04 (−0.8) −0.01 (−0.1)  −0.01 (−0.4) −0.01 (−0.3) −0.01 (−0.1)
      down-cross, red    −0.08 (−2.5) −0.14 (−1.9) −0.29 (−2.0)  −0.04 (−1.2) −0.08 (−1.2) −0.08 (−0.6)
    A1  Up-crosses do not continue. With the ladder green the next 21 sessions are −0.11% (Nifty) and −0.13%
        (Dow) against the universe — flat to slightly behind; clearly green (one rung above) and solid (three)
        are no better (solid: 48 and 43 events, −1.18% t −2.0 at h=5 on Nifty, +1.17% t 2.5 at h=21 on the
        Dow; opposite signs on too few events to read).
    A3  The ladder does separate up-crosses a little: green-ladder up-crosses trail red-ladder ones by less
        (Nifty h=10: +0.02 against −0.25), but the green ones still do not beat the universe.
        The one leg with continuation is the SYMMETRIC down-cross — below the midline with the ladder red —
        on Nifty: −0.08% next session (t −2.5), −0.29% over 21 (t −2.0). On the Dow the same leg is −0.04 to
        −0.08% with |t| ≤ 1.2.
    A2  The regime, held day to day, runs the other way: names in UP trail names in DOWN over the next session
        by 5.7 bp/day on Nifty (−14%/yr, t −3.3) and 1.2 bp/day on the Dow (−3%/yr, t −0.9); symmetric
        −11%/yr (t −2.3) and −5%/yr (t −1.3). Short-term reversal, as M3 of research/anumaan_hrp.py found
        across months. (Part of a close-to-close one-session spread is bid-ask bounce; it is not a return a
        book trading at the close keeps after costs.)

    PART B, net CAGR margin over the best of EW/ERC/HRP, %/yr (E1 to 2014, E2 2014-19):
                                       Nifty E1  Nifty E2  Dow E1  Dow E2   vs own style, t (full 2007-19)
      standalone(literal)               −6.40     −7.44    −1.51   −2.39       —
      standalone(symmetric)             −6.76     −2.71    −2.42   −0.48       —
      layer_monthly(EW / ERC / HRP)     −3.2/−2.8/−1.3  −2.1/−2.6/−3.4  −0.8/−1.9/−2.5  −1.2/−2.6/−3.7   −2.1 / −2.3 / −2.2
      layer_daily(EW / ERC / HRP)       −6.8/−6.2/−4.8  −3.9/−4.7/−5.4  −1.2/−2.2/−2.9  −1.0/−2.4/−3.2   −6.1 / −6.7 / −6.2
      (shown) daily rebalanced, m ≡ 1   −1.4/−0.9/+0.2  +0.2/−0.1/−0.8  +0.4/−0.7/−1.6  +0.1/−1.4/−2.7   +3.7 / +3.9 / +3.6
    All eight configurations trail the shipped styles in all four discovery cells, and every layer trails its
    own style in every cell. It is the signal, not the costs: on Nifty the monthly layer is 1.5%/yr behind its
    own style before costs (EW 17.39% gross against 18.87%) and the daily layer 2.4%/yr behind the same book
    rebalanced daily without it (16.92% against 19.28%), before the 2.6%/yr its turnover (1.9 a month against
    0.14) then costs. Dow: −0.9%/yr and −0.6%/yr gross, −0.8%/yr more in costs for the daily form.
    Rebalancing daily to the style's own target (m ≡ 1, not ruled on) adds 0.2-0.4%/yr net over monthly —
    the same short-term reversal, harvested by trimming whatever rose and topping up whatever fell.
    All eight go to the holdout, as pre-registered.

HOLDOUT, 2020-26 and the point-in-time Dow (run once, 2026-12-06) — ALL EIGHT REJECTED
    PART A, 2020+ (% over h sessions against the universe, Newey-West t):
                                     Nifty 50                              Dow 30
                          h=1          h=5          h=21         h=1          h=5          h=21
      up-cross, green    −0.02 (−0.7) −0.04 (−0.5) −0.28 (−1.9)  −0.02 (−0.6) −0.10 (−1.1) −0.24 (−1.3)
      up-cross, red      +0.08 (1.5)  +0.15 (1.2)  +0.23 (0.8)   −0.02 (−0.4) −0.03 (−0.3) +0.33 (1.1)
      down-cross, any    −0.06 (−2.1) −0.04 (−0.6) −0.26 (−1.6)  −0.01 (−0.3) −0.11 (−1.4) −0.25 (−1.8)
      down-cross, red    −0.04 (−1.1) −0.04 (−0.5) −0.21 (−1.2)  −0.00 (−0.0) −0.10 (−1.0) −0.05 (−0.2)
    The green-ladder up-cross again trails the universe (−0.28% over 21 sessions on Nifty, −0.24% on the
    Dow) and now trails the red-ladder up-cross — the ladder's qualification points the wrong way out of
    sample, though neither leg is significant. The red-ladder down-cross's continuation on Nifty halves (h=1 −0.04%, t −1.1). Solid-ladder
    up-crosses: 26 and 23 events, too few to read. The held regime's spread is flat (Nifty −1.1%/yr, t −0.2;
    Dow −0.4%/yr, t −0.1): the 2007-19 reversal did not carry into 2020+ either.
    The largest continuation anywhere, −0.04% to −0.08% the session after a down-cross, is less than half
    the 0.20% it costs to sell a name and buy it back at the harness's 10 bp a side.

    PART B, net CAGR margin over the best of EW/ERC/HRP, %/yr:
                                      Nifty E1/E2/E3       Dow E1/E2/E3       PIT Dow E3  full t   ETF   vs own t
      standalone(literal)             −6.4 / −7.4 / −6.0   −1.5 / −2.4 / −8.5    −7.47    −2.45   +0.17     —
      standalone(symmetric)           −6.8 / −2.7 / −1.9   −2.4 / −0.5 / −4.1    −3.69    −2.51   −2.06     —
      layer_monthly(EW)               −3.2 / −2.1 / −0.5   −0.8 / −1.2 / −2.0    −1.77    −2.42   −0.24   −2.42
      layer_monthly(ERC)              −2.8 / −2.6 / −2.6   −1.9 / −2.6 / −3.0    −1.97    −2.79   −4.16   −2.76
      layer_monthly(HRP)              −1.3 / −3.4 / −3.2   −2.5 / −3.7 / −4.1    −2.30    −2.12   −3.27   −2.62
      layer_daily(EW)                 −6.8 / −3.9 / −2.7   −1.2 / −1.0 / −0.1    −0.27    −6.14   +1.35   −6.14
      layer_daily(ERC)                −6.2 / −4.7 / −4.4   −2.2 / −2.4 / −1.5    −0.39    −5.58   −3.01   −6.66
      layer_daily(HRP)                −4.8 / −5.4 / −4.8   −2.9 / −3.2 / −2.6    −0.75    −3.64   −2.48   −6.18
    No configuration clears a single cell of the six. The six layers trail their own style in 35 of 36
    cells (the exception: the daily layer on HRP, Dow E3, +0.20%/yr), significantly over the full span
    (t −2.4 to −2.8 monthly, −6.1 to −6.7 daily). Daily rebalancing to the style's own target (m ≡ 1,
    shown) adds 0.2-0.4%/yr over 2007-19 but −0.1 to −0.2%/yr on Nifty since 2020: not proposed.

VERDICT. The midline cross is not a continuation signal in these universes, with the ladder green or not,
read literally or symmetrically, standalone or as a layer, monthly or daily. Up-crosses trail the market;
down-crosses lead lower by less than a round trip costs; the regime held between crosses reverses or does
nothing. Layering it on EW, ERC or HRP costs 0.5-2.4%/yr applied monthly, mostly before costs; applied
daily, 2.4-5.1%/yr on Nifty and up to 1.2%/yr on the Dow, about half of it signal and half costs.
Nothing ships.

Run:   python research/midline_layer.py check | events <disc|hold> | portfolio <disc|hold>
"""
from __future__ import annotations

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

import style_blends as sb                         # noqa: E402
import style_search as ss                         # noqa: E402
import style_search_v14 as V                      # noqa: E402
import f_pragyam as F                             # noqa: E402
import anumaan_axes as A                          # noqa: E402

HORIZONS = (1, 5, 10, 21)
READINGS = ("literal", "symmetric")
GREEN = {"green": lambda lad, up: lad >= 0.0, "clear": lambda lad, up: up >= 1.0, "solid": lambda lad, up: up >= 3.0}
M_STANDALONE = {1.0: 2.0, 0.0: 1.0, -1.0: 0.0}
M_LAYER = {1.0: 1.5, 0.0: 1.0, -1.0: 0.5}
STYLES = ("EW", "ERC", "HRP")
T_BAR = 2.498
SPLIT = pd.Timestamp("2020-01-01")
_CACHE: dict = {}
_DATA: dict = {}


# ── the regime ─────────────────────────────────────────────────────────────────────────────────────
def regime_one(z: pd.Series, lad: pd.Series, up: pd.Series, reading: str = "literal", green: str = "green"):
    """(state, up-crosses with their qualification, down-crosses with theirs) on one name's own bars."""
    z = z.dropna()
    s = np.sign(z).replace(0.0, np.nan).ffill()
    prev = s.shift()
    cu, cd = (s > 0) & (prev < 0), (s < 0) & (prev > 0)
    L, U = lad.reindex(z.index), up.reindex(z.index)
    g = GREEN[green](L, U).fillna(False).astype(bool)
    red = (L < 0.0).fillna(False)
    st = pd.Series(np.nan, index=z.index)
    st[cu] = np.where(g[cu], 1.0, 0.0)
    st[cd] = -1.0 if reading == "literal" else np.where(red[cd], -1.0, 0.0)
    return st.ffill().fillna(0.0), g[cu], red[cd]


def engine_panels(u: str) -> dict:
    key = ("eng", F.ENGINE_KEY[u])
    if key not in _CACHE:
        _CACHE[key] = A.load(F.ENGINE_KEY[u])
    return _CACHE[key]


def state_panel(d: dict, reading: str = "literal", green: str = "green") -> pd.DataFrame:
    """Each name's regime on the universe's own calendar (carried ≤ 5 sessions, as prices are)."""
    key = ("state", d["u"], reading, green, len(d["px"].index))
    if key not in _CACHE:
        P = engine_panels(d["u"])
        cols = {}
        for nm in P["zMid"].columns:
            st, _, _ = regime_one(P["zMid"][nm], P["ladX"][nm], P["ladUp"][nm], reading, green)
            cols[nm] = st
        S = pd.DataFrame(cols)
        cal = d["px"].index
        _CACHE[key] = S.reindex(S.index.union(cal)).ffill(limit=5).reindex(cal)
    return _CACHE[key]


# ── Part A: the event study ────────────────────────────────────────────────────────────────────────
def nw_t(x: pd.Series, lags: int) -> tuple:
    x = x.dropna().to_numpy(dtype=float)
    n = len(x)
    if n < 20:
        return np.nan, np.nan, n
    e = x - x.mean()
    v = e @ e / n
    for L in range(1, lags + 1):
        v += 2.0 * (1.0 - L / (lags + 1)) * (e[L:] @ e[:-L]) / n
    return float(x.mean()), float(x.mean() / np.sqrt(v / n)), n


def events(which: str) -> None:
    lo, hi = (None, SPLIT) if which == "disc" else (SPLIT, None)
    print(f"══ PART A · the event study · {'2007-19' if which == 'disc' else '2020+'} · "
          f"{datetime.now():%Y-%m-%d %H:%M}", flush=True)
    for u in V.STOCKS:
        d = ss.load(u, holdout=(which == "hold"))
        px = d["px"].ffill(limit=5)
        P = engine_panels(u)
        cal = px.index
        win = (cal >= (lo or cal[0])) & (cal < (hi or cal[-1] + pd.Timedelta(days=1)))
        rel = {}
        for h in HORIZONS:
            R = px.shift(-h) / px - 1.0
            rel[h] = R.sub(R.mean(axis=1), axis=0)
        print(f"\n── {u} (relative to the universe's equal-weighted return, %)")
        for reading in READINGS:
            for green in (("green", "clear", "solid") if reading == "literal" else ("green",)):
                ups, upq, dns = {h: [] for h in HORIZONS}, {h: [] for h in HORIZONS}, {h: [] for h in HORIZONS}
                n_up = n_upq = n_dn = 0
                for nm in P["zMid"].columns:
                    if nm not in px.columns:
                        continue
                    _, gq, rd = regime_one(P["zMid"][nm], P["ladX"][nm], P["ladUp"][nm], reading, green)
                    qd = rd if reading == "symmetric" else rd | ~rd
                    for h in HORIZONS:
                        r = rel[h][nm]
                        for evs, bucket in ((gq[gq].index, upq), (gq[~gq].index, ups), (qd[qd].index, dns)):
                            t = evs[evs.isin(cal[win])]
                            bucket[h].append(r.reindex(t).rename(nm))
                    n_upq += int(gq[gq].index.isin(cal[win]).sum())
                    n_up += int(gq[~gq].index.isin(cal[win]).sum())
                    n_dn += int(qd[qd].index.isin(cal[win]).sum())
                line = []
                for h in HORIZONS:
                    def per_date(parts):
                        s = pd.concat(parts) if parts else pd.Series(dtype=float)
                        return s.groupby(level=0).mean()
                    a, b, c = per_date(upq[h]), per_date(ups[h]), per_date(dns[h])
                    m1, m2, m3 = nw_t(a, h - 1), nw_t(b, h - 1), nw_t(c, h - 1)
                    line.append(f"h={h:2d}: up✓ {m1[0] * 100:+.2f} (t {m1[1]:+.1f}) · up✗ {m2[0] * 100:+.2f} (t {m2[1]:+.1f}) · "
                                f"down {m3[0] * 100:+.2f} (t {m3[1]:+.1f})")
                print(f"  {reading:9s} ladder {green:5s} · events up✓ {n_upq} up✗ {n_up} down {n_dn}")
                for ln in line:
                    print("     " + ln)
        # A2: the state's next-session spread, literal and symmetric, green
        r1 = rel[1]
        for reading in READINGS:
            S = state_panel(d, reading, "green")
            spread = []
            for t in cal[win][:-1]:
                st, rr = S.loc[t], r1.loc[t]
                upn, dnn = st[st == 1.0].index, st[st == -1.0].index
                if len(upn) and len(dnn):
                    spread.append((t, rr.reindex(upn).mean() - rr.reindex(dnn).mean()))
            sp = pd.Series(dict(spread))
            m = nw_t(sp, 5)
            share = (S.loc[win] == 1.0).mean().mean(), (S.loc[win] == -1.0).mean().mean()
            print(f"  A2 {reading:9s}: UP − DOWN next session {m[0] * 1e4:+.2f} bp/day = {m[0] * 252 * 100:+.1f} %/yr "
                  f"(t {m[1]:+.2f}, {m[2]} days) · time in UP {share[0]:.0%}, DOWN {share[1]:.0%}")


# ── Part B: the portfolios ─────────────────────────────────────────────────────────────────────────
def _mult(ctx_d, date, names, reading, table) -> pd.Series:
    st = state_panel(ctx_d, reading, "green").loc[date].reindex(names).fillna(0.0)
    return st.map(table).astype(float)


def standalone(ctx, reading: str = "literal") -> pd.Series:
    base = pd.Series(1.0 / len(ctx.priced), index=ctx.priced)
    w = base * _mult(ctx._d, ctx.date, ctx.priced, reading, M_STANDALONE)
    return w if w.sum() > 0 else base


def layer_monthly(ctx, style: str = "EW") -> pd.Series:
    base = pd.Series(ctx.raw[style], dtype=float).reindex(ctx.priced).fillna(0.0)
    w = base * _mult(ctx._d, ctx.date, ctx.priced, "literal", M_LAYER)
    return w if w.sum() > 0 else base


def run_daily(d: dict, style: str, table, members=None, n=None) -> pd.DataFrame:
    """Each month's style target (top-N, cap), reset at every close to target × m(state), held to the next
    close; costs on the daily turnover against the drifted book. Monthly rows, as style_search.run."""
    px, months, cost = d["px"], d["months"], d["cost"]
    idx = px.index
    pos = {t: i for i, t in enumerate(idx)}
    S = state_panel(d, "literal", "green") if table is not None else None
    rows, prev = [], None
    for a, b in zip(months[:-1], months[1:]):
        raw = pd.Series(d["raw"][style][a], dtype=float)
        if members is not None:
            raw = raw[[s for s in raw.index if members(s, a)]]
        base = sb.cut(raw[raw > 0].sort_values(ascending=False, kind="stable"), n)
        g, net, to_m = 1.0, 1.0, 0.0
        for t in idx[pos[a]: pos[b]]:
            w = base
            if table is not None:
                m = S.loc[t].reindex(base.index).fillna(0.0).map(table).astype(float)
                w2 = base * m
                if w2.sum() > 0:
                    w = sb.cut(w2.sort_values(ascending=False, kind="stable"), None)
            t1 = idx[pos[t] + 1]
            r = (px.loc[t1].reindex(w.index) / px.loc[t].reindex(w.index) - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            if prev is not None:
                u_ = w.index.union(prev.index)
                to = 0.5 * float((w.reindex(u_, fill_value=0.0) - prev.reindex(u_, fill_value=0.0)).abs().sum())
            else:
                to = 0.0
            gross = float((w * r).sum())
            g *= 1.0 + gross
            net *= 1.0 + gross - to * cost / 1e4
            to_m += to
            dr = w * (1.0 + r)
            prev = dr / dr.sum() if dr.sum() > 0 else w
        rows.append(dict(date=a, gross=g - 1.0, ret=net - 1.0, to=to_m, names=len(base), top=float(base.max())))
    return pd.DataFrame(rows).set_index("date")


def configs():
    for r in READINGS:
        yield ("P1", r)
    for s in STYLES:
        yield ("P2", s)
    for s in STYLES:
        yield ("P3", s)


def label(c) -> str:
    return {"P1": f"standalone({c[1]})", "P2": f"layer_monthly({c[1]})", "P3": f"layer_daily({c[1]})",
            "P3ref": f"daily_rebalanced({c[1]}, m≡1)"}[c[0]]


def _job(args):
    c, u, pit = args
    t0 = time.time()
    d = _DATA[u]
    members = None
    if pit:
        import style_search_pit as P
        members = P.member
    if c[0] in ("P3", "P3ref"):
        r = run_daily(d, c[1], M_LAYER if c[0] == "P3" else None, members=members)
    else:
        fn = (lambda x, rd=c[1]: standalone(x, rd)) if c[0] == "P1" else (lambda x, s=c[1]: layer_monthly(x, s))
        if pit:
            import style_search_pit as P
            init = ss.Ctx.__init__

            def pit_init(self, data, a):
                init(self, data, a)
                self.priced = pd.Index([s for s in self.priced if P.member(s, a)])
            ss.Ctx.__init__ = pit_init
            try:
                r = ss.run(fn, d)
            finally:
                ss.Ctx.__init__ = init
        else:
            r = ss.run(fn, d)
    return (c, u), r, time.time() - t0


def portfolio(which: str) -> None:
    hold = which == "hold"
    out_pkl = os.path.join(HERE, f"midline_{which}.pkl")
    if hold and os.path.exists(out_pkl):
        raise SystemExit("the holdout has been run once already — see " + out_pkl)
    us = V.STOCKS + (("etf_27",) if hold else ())
    for u in us:
        _DATA[u] = ss.load(u, holdout=hold)
    if hold:
        import style_search_pit as P
        _DATA["dow_pit"] = pickle.load(open(P.PKL, "rb"))
    cfgs = list(configs()) + [("P3ref", s) for s in STYLES]
    jobs = [(c, u, False) for c in cfgs for u in us]
    if hold:
        jobs += [(c, "dow_pit", True) for c in cfgs]
    runs = {}
    with Pool(4) as pool:
        for key, r, secs in pool.imap_unordered(_job, jobs):
            runs[key] = r
            print(f"  {key[1]:9s} {label(key[0]):32s} {secs:5.0f}s", flush=True)
    base = {u: V._existing(_DATA[u]) for u in us}
    extra = {}
    if hold:
        import style_search_pit as P
        init = ss.Ctx.__init__

        def pit_init(self, data, a):
            init(self, data, a)
            self.priced = pd.Index([s for s in self.priced if P.member(s, a)])
        ss.Ctx.__init__ = pit_init
        try:
            extra["base_pit"] = {k: ss.run(lambda c, k=k: c.raw[k], _DATA["dow_pit"]) for k in V.EXISTING}
        finally:
            ss.Ctx.__init__ = init
    pickle.dump(dict(runs=runs, base=base, at=datetime.now().isoformat(timespec="seconds"), **extra), open(out_pkl, "wb"))
    report(which)


def report(which: str) -> None:
    R = pickle.load(open(os.path.join(HERE, f"midline_{which}.pkl"), "rb"))
    runs, base = R["runs"], R["base"]
    eras = V.DISC_ERAS if which == "disc" else V.ALL_ERAS
    pd.set_option("display.width", 260)
    rows = []
    for c in list(configs()) + [("P3ref", s) for s in STYLES]:
        row, ok = {"config": label(c) + ("  (shown)" if c[0] == "P3ref" else "")}, True
        for u in V.STOCKS:
            for _, x in V.era_table({c: runs[(c, u)]}, base[u], eras).iterrows():
                row[f"{u[:4]}:{x['era']}"] = x["margin"]
                ok &= x["margin"] > 0
        own = None if c[0] == "P1" else c[1]
        if own:                                             # the layer against its own style, per cell
            for u in V.STOCKS:
                for era, a, b in eras:
                    row[f"vs_own_{u[:4]}:{era}"] = V.cagr(ss._era(runs[(c, u)], a, b)) - V.cagr(ss._era(base[u][own], a, b))
            dif = pd.concat([(runs[(c, u)]["ret"] - base[u][own]["ret"]).rename(u) for u in V.STOCKS], axis=1).dropna().mean(axis=1)
            row["t_vs_own"] = float(dif.mean() / (dif.std(ddof=1) / np.sqrt(len(dif))))
        if which == "hold":
            e3 = lambda r: ss._era(r, "2020-01-01", None)      # noqa: E731
            row["pit_E3"] = V.cagr(e3(runs[(c, "dow_pit")])) - max(V.cagr(e3(v)) for v in R["base_pit"].values())
            ex = [(runs[(c, u)]["ret"] - base[u][max(V.EXISTING, key=lambda q: V.cagr(base[u][q]))]["ret"]).rename(u)
                  for u in V.STOCKS]
            X = pd.concat(ex, axis=1).dropna().mean(axis=1)
            row["t_full"] = float(X.mean() / (X.std(ddof=1) / np.sqrt(len(X))))
            row["etf"] = V.cagr(runs[(c, "etf_27")]) - max(V.cagr(v) for v in base["etf_27"].values())
            if c[0] != "P3ref":
                row["VERDICT"] = ("ACCEPTED" if ok and row["pit_E3"] >= 0 and row["t_full"] >= T_BAR else
                                  "UNPROVEN" if ok and row["pit_E3"] >= 0 else "REJECTED")
        for u in V.STOCKS:
            row[f"turn_{u[:4]}"] = ss.metrics(runs[(c, u)])["turnover"]
        rows.append(row)
    print(f"\n══ PART B · portfolios ({'2007-19' if which == 'disc' else 'full, holdout'}, run {R['at']}) · "
          "margin over the best of EW/ERC/HRP per cell, and against the layer's own style, %/yr net")
    print(pd.DataFrame(rows).round(2).to_string(index=False))


def check() -> None:
    z = pd.Series([-1, -1, 1, 1, -1, 1, 1, -1.0], index=pd.date_range("2020-01-01", periods=8))
    lad = pd.Series([0, 0, 0.5, 0.5, 0, -0.2, -0.2, 0.3], index=z.index)
    up = pd.Series(0.0, index=z.index)
    for rd in READINGS:
        st, gq, rq = regime_one(z, lad, up, rd)
        print(f"{rd:9s}: state {st.astype(int).tolist()} · up-crosses qualified {gq.astype(int).tolist()} · down red {rq.astype(int).tolist()}")
    d = ss.load("nifty_50", holdout=False)
    S = state_panel(d)
    print(f"Nifty 50 2007-19 state shares: UP {(S == 1).mean().mean():.0%} · NEUTRAL {(S == 0).mean().mean():.0%} · DOWN {(S == -1).mean().mean():.0%}")
    P = engine_panels("nifty_50")
    runs = []
    for nm in P["zMid"].columns:
        s = np.sign(P["zMid"][nm].dropna())
        g = (s != s.shift()).cumsum()
        runs += s.groupby(g).size().tolist()[1:-1]
    runs = np.array(runs)
    print(f"midline runs: median {np.median(runs):.0f} bars, {np.mean(runs >= 20):.0%} last 20+ bars "
          "(Anumaan guide: median 4, one in eleven)")
    ctx = ss.Ctx(d, d["months"][100])
    for c in configs():
        if c[0] == "P3":
            continue
        w = (standalone(ctx, c[1]) if c[0] == "P1" else layer_monthly(ctx, c[1])).reindex(ctx.priced)
        print(f"  {label(c):26s} ok={bool(np.isfinite(w).all() and (w >= 0).all() and w.sum() > 0)} names>0 {int((w > 1e-9).sum())}")
    t0 = time.time()
    r = run_daily(d, "EW", None)
    m = ss.run(lambda c: c.raw["EW"], d)
    print(f"daily engine, m ≡ 1 on EW: CAGR {V.cagr(r):.2f} vs monthly EW {V.cagr(m):.2f} ({time.time() - t0:.0f}s) — "
          "close but not equal: daily rebalancing to 1/N against monthly drift")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    arg = sys.argv[2] if len(sys.argv) > 2 else "disc"
    {"check": check, "events": lambda: events(arg), "portfolio": lambda: portfolio(arg),
     "report": lambda: report(arg)}[cmd]()

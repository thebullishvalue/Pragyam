"""
research/candidates/h_dynamics.py — FAMILY H: FIVE DYNAMICAL IDEAS (v15 style search)

PRE-REGISTRATION (written 2026-12-06, committed before any configuration below was run for performance)
═══════════════════════════════════════════════════════════════════════════════════════════════════════

THE BRIEF. The owner's Anumaan-HRP idea — the tapes as axes and rotations, a geometry of states — asked
for five more of the same girth: unique, varied, mathematically structured, aimed at beating the shipped
styles. Two lessons from the searches so far set the aim:
    * A risk allocator cannot beat Equal Weight on return here (v11, v14, Anumaan-HRP: every HRP / risk-
      parity variant trades return for volatility). An idea needs RETURN information, or a way to be
      defensive only when defence pays.
    * The one durable tension (v12.1, candidate C): the high-σ, growth-harvesting end wins the calm eras
      (Dow E1/E2, Nifty E2) and loses the 2008 crash era; the low-risk end wins the crash and loses the rest.
So four ideas below are cross-sectional RETURN forecasts, each from a different branch of mathematics,
and one is a REGIME detector built to resolve that tension. Every forecast enters the book the same way:
wᵢ ∝ exp(λ·zᵢ), z = nco.rank_z(score) (centred ranks, unit spread), λ = 0.5 for all — the top-ranked
name gets e^(0.5·√3) ≈ 2.4x a median name's weight and ≈ 5.6x the bottom-ranked's; a name with no score
sits at the median. No λ is tuned.

H1  MOVING-FRAME OSCILLATOR — the owner's geometry, read as mechanics
    Each name is a mass on a spring whose anchor moves. The anchor (frame) drifts with velocity v = T, the
    trend tape (the owner's θx); the mass sits at displacement q = ladX from it, the stretch ladder (the
    owner's x axis), and is pulled back as an Ornstein-Uhlenbeck process, dq = −κq dt + σ dW. Over the next
    month (h = 21 sessions) the expected move, in σ, is
            E = c·s·v  −  (1 − e^{−κh})·q,
    and e^{−κh} is read off each name's own history: the lag-21 autocorrelation of its ladX over the last
    three years (clipped to [0, 1]; under 252 pairs → the median). s = median|restoring| / median|v| puts the
    drift and the restoring force on one scale. c ∈ {0, 1*}: c = 0 is the restoring force alone; c = 1 the
    full moving frame, where a dip in a strong uptrend — the pull-back mark, made continuous — scores highest.
    Evidence going in: ladX's rank IC with next month's return was −0.047 (Nifty E1), −0.037 (Dow E2) —
    mild reversal; the pull-back mark +0.66 % on Nifty 50, −0.33 % on the Dow (research/anumaan_hrp.py, M3).

H2  FRACTAL MEMORY — fractional Brownian motion
    For fBm with Hurst exponent H, two adjacent increments of equal length correlate exactly
            ρ(H) = 2^{2H−1} − 1        (0 at H = ½; persistent above, anti-persistent below),
    and by self-similarity the same holds for monthly increments. H is estimated per name by detrended
    fluctuation analysis (DFA-1, scales 8-128 sessions, log-log slope) on its last L daily log returns. The
    forecast of next month's move, in σ, is ρ(Hᵢ) × last month's move in σ: continuation where a name's own
    memory is persistent, reversal where it is anti-persistent — momentum and reversal chosen per name by
    its fractal geometry, not by a global rule. L ∈ {504*, 1008}.

H3  KOOPMAN MODES — operator theory of the cross-section
    Koopman's theorem: a nonlinear dynamical system acts linearly on observables; dynamic mode decomposition
    (Schmid 2010; Mann & Kutz 2016 applied it to trading) finds that operator's leading modes from data. The
    observable: weekly log returns over two years, each name scaled by its own σ and demeaned across names
    (relative returns), delay-embedded four weeks deep (a Hankel state of 4N, so lead-lag between names is
    inside it). Exact DMD at rank r gives modes Φ and eigenvalues Λ (|λ| > 1 projected onto the unit
    circle: no explosive mode); the state is projected and run four weeks ahead, and the sum of the predicted
    relative returns is the score. Names without 95% of the window score at the median. r ∈ {4, 10*}.

H4  TOPOLOGICAL FRAGILITY SWITCH — persistent homology
    As a market synchronises before a crash its correlation network contracts: the minimum spanning tree's
    edges shorten (H0, connected components, die earlier in the Vietoris-Rips filtration) and loops (H1)
    vanish (Gidea & Katz 2018 read crashes in persistence landscapes; Onnela et al. 2003 in tree length). On
    d = √(2(1 − ρ)) over the last 63 sessions: total H0 persistence = the MST's length; total H1 persistence
    = Σ (death − birth) of the 1-cycles (ripser). Fragility F = −z(H0), or −½(z(H0) + z(H1)), each z against
    the measure's own previous three years on a weekly grid (≥ 26 points; fewer → not fragile). F ≥ θ →
    the DEFENSIVE book (HRP, as shipped); otherwise the GROWTH book, the full-Kelly excess-growth portfolio
    (candidate C2 at λ = 1: max ½w·σ² − ½wᵀΣw, 1/(2N) ≤ w ≤ 10%) — the configuration that won Dow E1 (+2.70),
    Dow E2 (+5.61) and Nifty E2 (+8.68) and lost only Nifty E1 (−2.69), the crash. θ ∈ {0.5, 1.0*} ×
    homology ∈ {H0, H0+H1*}: four. The fragility series reads all the panel's names (a market-level measure).

H5  KURAMOTO SYNCHRONISATION — the owner's phase plane, set in motion
    On the trend plane of the owner's geometry (x = ladX, θx = T, each standardised across names), a name's
    phase φ = atan2(T, ladX) is where it stands in its cycle. Kuramoto (1975): coupled oscillators obey
            dφᵢ/dt = ωᵢ + K·R·sin(ψ − φᵢ),     R·e^{iψ} = mean of e^{iφⱼ} (the market's mean field),
    each pulled toward the crowd's phase in proportion to the crowd's coherence R. K is estimated by least
    squares with a per-name intercept (each name's own natural frequency, fixed effects) on every past
    month's (name, step) pair ONLY — never the month it forecasts (≥ 24 months, else K = 0); ωᵢ is then the
    name's mean step over the last six months net of the coupling. (Estimating ω first from raw past steps
    lets it absorb the pull on names already locked to the crowd and biases K toward zero — on simulated
    oscillators with K = 0.8 that estimator returned 0.16; this one is checked against the truth.)
    The predicted step Δφ̂ turns the point on its circle, and the change it implies in x — the short-term
    move — is the score: Δx̂ = r·(cos(φ + Δφ̂) − cos φ). coupled ∈ {False, True*} (False: K = 0, free
    rotation at each name's own frequency).

CONFIGURATIONS 12 (H1 2, H2 2, H3 2, H4 4, H5 2). Finalists five, one per idea. THE BAR (research/
style_search_v15.py): the v14 bar with the count at twelve — six cells, the point-in-time Dow, and a
full-span t ≥ 2.638 (one-sided 5%, Bonferroni over the twelve configurations).

PRE-STATED EXPECTATION. Monthly cross-sectional ICs in these universes have run at |0.02-0.05| for every
signal measured here; a tilt at λ = 0.5 on an IC that size moves the book a fraction of a percent a year,
inside its era-to-era noise. H1-H3 and H5 will most likely land within ±1 %/yr of Equal Weight and fail a
cell somewhere. H4 has the largest stakes: if fragility flags 2008 in time it can win Nifty E1 while keeping
the growth book's calm-era wins — but those wins were mostly late index entrants (survivorship, C2's own
attribution), so the point-in-time Dow is where it is most likely to fail.

RESULT — recorded below by research/style_search_v15.py after the runs, never before.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))                    # research/
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))   # repo root

import nco                                                   # noqa: E402
import c_weighting as C                                      # noqa: E402
from anumaan_hrp import aligned, robust_z                    # noqa: E402

LAM = 0.5
HM = 21                       # one month of sessions
_CACHE: dict = {}


def tilt(ctx, score) -> pd.Series:
    s = pd.Series(score, dtype=float).reindex(ctx.priced)
    return np.exp(LAM * nco.rank_z(s.where(np.isfinite(s))))


def wrap(x):
    return (x + np.pi) % (2.0 * np.pi) - np.pi


# ── H1 · moving-frame oscillator ─────────────────────────────────────────────────────────────────────
def restoring(d, date, names, window: int = 756) -> pd.Series:
    """1 − e^{−κh} per name: one minus the lag-21 autocorrelation of its own ladX, last three years."""
    X = aligned(d, "ladX").loc[:date].tail(window).reindex(columns=names)
    a, b = X.iloc[:-HM].to_numpy(dtype=float), X.iloc[HM:].to_numpy(dtype=float)
    out = {}
    for j, nm in enumerate(names):
        m = np.isfinite(a[:, j]) & np.isfinite(b[:, j])
        out[nm] = np.corrcoef(a[m, j], b[m, j])[0, 1] if m.sum() >= 252 else np.nan
    rho = pd.Series(out, dtype=float).clip(0.0, 1.0)
    k = 1.0 - rho
    return k.fillna(k.median() if k.notna().any() else 0.5)


def moving_frame_score(ctx, c: float = 1.0) -> pd.Series:
    d = ctx._d
    q = aligned(d, "ladX").loc[ctx.date].reindex(ctx.priced).astype(float)
    v = aligned(d, "T").loc[ctx.date].reindex(ctx.priced).astype(float)
    rest = -restoring(d, ctx.date, list(ctx.priced)) * q
    if not (np.isfinite(rest).any() and np.isfinite(v).any()):
        return pd.Series(np.nan, index=ctx.priced)
    s = np.nanmedian(np.abs(rest)) / max(np.nanmedian(np.abs(v)), 1e-12)
    return c * s * v + rest


def moving_frame(ctx, c: float = 1.0) -> pd.Series:
    return tilt(ctx, moving_frame_score(ctx, c))


# ── H2 · fractal memory ──────────────────────────────────────────────────────────────────────────────
SCALES = np.unique(np.round(np.geomspace(8, 128, 9)).astype(int))


def dfa_hurst(r: np.ndarray) -> float:
    y = np.cumsum(r - r.mean())
    pts = []
    for n in SCALES:
        k = len(y) // n
        if k < 4:
            continue
        seg = y[: k * n].reshape(k, n)
        t = np.arange(n, dtype=float) - (n - 1) / 2.0
        mu = seg.mean(axis=1, keepdims=True)
        slope = (seg - mu) @ t / (t @ t)
        resid = seg - mu - np.outer(slope, t)
        f = np.sqrt((resid ** 2).mean())
        if f > 0:
            pts.append((np.log(n), np.log(f)))
    if len(pts) < 4:
        return np.nan
    x, z = np.array(pts).T
    return float(np.polyfit(x, z, 1)[0])


def fractal_score(ctx, lookback: int = 504) -> pd.Series:
    lp = np.log(ctx.px[ctx.priced].ffill(limit=5)).tail(lookback + 1)
    out = {}
    for nm in ctx.priced:
        x = lp[nm].diff().iloc[1:].dropna()
        if len(x) < 0.8 * lookback or x.std() <= 0 or not np.isfinite(lp[nm].iloc[-1]) \
                or not np.isfinite(lp[nm].iloc[-1 - HM]):
            out[nm] = np.nan
            continue
        hurst = dfa_hurst(x.to_numpy(dtype=float))
        rho = 2.0 ** (2.0 * hurst - 1.0) - 1.0
        move = (lp[nm].iloc[-1] - lp[nm].iloc[-1 - HM]) / (x.std() * np.sqrt(HM))
        out[nm] = rho * move
    return pd.Series(out, dtype=float)


def fractal_memory(ctx, lookback: int = 504) -> pd.Series:
    return tilt(ctx, fractal_score(ctx, lookback))


# ── H3 · Koopman modes ───────────────────────────────────────────────────────────────────────────────
def koopman_score(ctx, rank: int = 10, weeks: int = 104, depth: int = 4, ahead: int = 4) -> pd.Series:
    px = ctx.px[ctx.priced].ffill(limit=5)
    wk = px.iloc[::-1].iloc[::5].iloc[::-1].tail(weeks + 1)
    R = np.log(wk).diff().iloc[1:]
    keep = [c for c in R.columns if R[c].notna().mean() >= 0.95]
    if len(keep) < 10 or len(R) < 3 * depth:
        return pd.Series(np.nan, index=ctx.priced)
    R = R[keep].fillna(0.0)
    sd = R.std().replace(0.0, np.nan)
    X = (R / sd).fillna(0.0)
    X = X.sub(X.mean(axis=1), axis=0).to_numpy(dtype=float).T           # N × T, relative
    N, T = X.shape
    Z = np.vstack([X[:, depth - 1 - k: T - k] for k in range(depth)])  # (depth·N) × (T − depth + 1)
    Z1, Z2 = Z[:, :-1], Z[:, 1:]
    U, S, Vh = np.linalg.svd(Z1, full_matrices=False)
    r = int(min(rank, (S > 1e-10 * S[0]).sum()))
    U, S, V = U[:, :r], S[:r], Vh[:r].conj().T
    At = U.conj().T @ Z2 @ V / S
    lam, W = np.linalg.eig(At)
    Phi = Z2 @ (V / S) @ W
    lam = np.where(np.abs(lam) > 1.0, lam / np.abs(lam), lam)
    b = np.linalg.lstsq(Phi, Z[:, -1], rcond=None)[0]
    pred = sum((Phi @ (lam ** k * b)).real[:N] for k in range(1, ahead + 1))
    return pd.Series(pred, index=keep).reindex(ctx.priced)


def koopman_modes(ctx, rank: int = 10) -> pd.Series:
    return tilt(ctx, koopman_score(ctx, rank))


# ── H4 · topological fragility switch ────────────────────────────────────────────────────────────────
def _topology(D: np.ndarray, h1: bool) -> tuple:
    from scipy.sparse.csgraph import minimum_spanning_tree
    n = D.shape[0]
    Dm = np.where((D <= 0) & ~np.eye(n, dtype=bool), 1e-9, D)
    h0 = float(minimum_spanning_tree(Dm).sum())
    if not h1:
        return h0, np.nan
    from ripser import ripser
    dg = ripser(D, maxdim=1, distance_matrix=True)["dgms"][1]
    life = dg[:, 1] - dg[:, 0] if len(dg) else np.zeros(0)
    return h0, float(life[np.isfinite(life)].sum())


def topology_series(d: dict, h1: bool) -> pd.DataFrame:
    """H0 (and H1) total persistence on a weekly grid plus every rebalance date, from 63-session windows."""
    key = ("topo", d["u"], h1, len(d["px"].index))
    if key in _CACHE:
        return _CACHE[key]
    px = d["px"]
    idx = px.index
    pos = sorted(set(range(63, len(idx), 5)) | {idx.get_loc(m) for m in d["months"] if idx.get_loc(m) >= 63})
    rows = {}
    for e in pos:
        r = px.iloc[e - 63: e + 1].pct_change(fill_method=None).iloc[1:]
        keep = [c for c in r.columns if r[c].notna().sum() >= 0.95 * len(r)]
        R = r[keep].dropna()
        if len(keep) < 10 or len(R) < 40:
            continue
        Cm = np.nan_to_num(np.corrcoef(R.to_numpy(dtype=float), rowvar=False), nan=0.0)
        D = np.sqrt(np.clip(2.0 * (1.0 - Cm), 0.0, None))
        np.fill_diagonal(D, 0.0)
        rows[idx[e]] = _topology((D + D.T) / 2.0, h1)
    out = pd.DataFrame(rows, index=["h0", "h1"]).T.sort_index()
    _CACHE[key] = out
    return out


def fragility(d: dict, date, homology: str = "H0H1") -> float:
    S = topology_series(d, homology == "H0H1")
    if date not in S.index:
        return np.nan
    hist = S.loc[S.index < date].tail(156)
    if len(hist) < 26:
        return np.nan
    z = (S.loc[date] - hist.mean()) / hist.std(ddof=1)
    return float(-z["h0"]) if homology == "H0" else float(-(z["h0"] + z["h1"]) / 2.0)


def topological_switch(ctx, thr: float = 1.0, homology: str = "H0H1") -> pd.Series:
    f = fragility(ctx._d, ctx.date, homology)
    if np.isfinite(f) and f >= thr:
        return ctx.raw["HRP"]
    return C.kelly_egr(ctx, lam=1.0)


# ── H5 · Kuramoto synchronisation ────────────────────────────────────────────────────────────────────
def phase_table(d: dict):
    key = ("phase", d["u"], len(d["months"]))
    if key in _CACHE:
        return _CACHE[key]
    px = d["px"]
    phi, rad = {}, {}
    for m in d["months"]:
        names = px.columns[px.loc[m].notna()]
        x = robust_z(aligned(d, "ladX").loc[m].reindex(names))
        y = robust_z(aligned(d, "T").loc[m].reindex(names))
        have = aligned(d, "ladX").loc[m].reindex(names).notna() & aligned(d, "T").loc[m].reindex(names).notna()
        x, y = x[have], y[have]
        phi[m], rad[m] = np.arctan2(y, x), np.hypot(x, y)
    out = (pd.DataFrame(phi).T.sort_index(), pd.DataFrame(rad).T.sort_index())
    _CACHE[key] = out
    return out


def kuramoto_fit(phi: pd.DataFrame):
    """(the step after each month, the coupling regressor R·sin(ψ − φ) at each month) from a phase table."""
    step = wrap(phi.diff()).shift(-1)                      # the phase step from month m to m + 1, at m
    Z = np.exp(1j * phi.to_numpy(dtype=float))
    mf = np.nanmean(Z, axis=1)
    R, psi = np.abs(mf), np.angle(mf)
    X = pd.DataFrame(R[:, None] * np.sin(psi[:, None] - phi.to_numpy(dtype=float)), index=phi.index,
                     columns=phi.columns)
    return step, X


def coupling_k(phi: pd.DataFrame, upto) -> tuple:
    """K by least squares with a per-name intercept (each name's own natural frequency, fixed effects),
    on every (month m → m + 1) step that ended on or before `upto`. Estimating ω first from past steps
    would let it absorb the coupling of names already locked to the crowd and bias K toward zero."""
    step, X = kuramoto_fit(phi.loc[phi.index <= upto])
    Y, X = step.iloc[:-1], X.iloc[:-1]
    ok = np.isfinite(Y.to_numpy(dtype=float)) & np.isfinite(X.to_numpy(dtype=float))
    if len(Y) < 24 or ok.sum() < 100:
        return 0.0, np.nan
    Ym, Xm = Y.where(ok), X.where(ok)
    Yd, Xd = (Ym - Ym.mean()).to_numpy(dtype=float)[ok], (Xm - Xm.mean()).to_numpy(dtype=float)[ok]
    sxx = float(Xd @ Xd)
    if sxx <= 0:
        return 0.0, np.nan
    k = float(Xd @ Yd) / sxx
    res = Yd - k * Xd
    se = np.sqrt(res @ res / max(len(res) - Y.shape[1] - 1, 1) / sxx)
    return k, k / se if se > 0 else np.nan


def kuramoto_score(ctx, coupled: bool = True) -> pd.Series:
    phi_all, rad_all = phase_table(ctx._d)
    phi = phi_all.loc[phi_all.index <= ctx.date]
    if len(phi) < 8 or ctx.date not in phi.index:
        return pd.Series(np.nan, index=ctx.priced)
    step, X = kuramoto_fit(phi)
    k = coupling_k(phi, phi.index[-1])[0] if coupled else 0.0
    net = (step - k * X).iloc[:-1].tail(6)                 # the last six known steps, net of the coupling
    omega = net.mean().where(net.notna().sum() >= 4)       # the natural frequency
    t = phi.index[-1]
    p = phi.loc[t]
    pred = omega + k * X.loc[t]
    r = rad_all.loc[t]
    return (r * (np.cos(p + pred) - np.cos(p))).reindex(ctx.priced)


def kuramoto(ctx, coupled: bool = True) -> pd.Series:
    return tilt(ctx, kuramoto_score(ctx, coupled))


CANDIDATES = {
    "moving_frame": (moving_frame, {"c": [0.0, 1.0]}),
    "fractal_memory": (fractal_memory, {"lookback": [504, 1008]}),
    "koopman_modes": (koopman_modes, {"rank": [4, 10]}),
    "topological_switch": (topological_switch, {"thr": [0.5, 1.0], "homology": ["H0", "H0H1"]}),
    "kuramoto": (kuramoto, {"coupled": [False, True]}),
}
DEFAULTS = {"moving_frame": {"c": 1.0}, "fractal_memory": {"lookback": 504}, "koopman_modes": {"rank": 10},
            "topological_switch": {"thr": 1.0, "homology": "H0H1"}, "kuramoto": {"coupled": True}}
SCORES = {"moving_frame": moving_frame_score, "fractal_memory": fractal_score,
          "koopman_modes": koopman_score, "kuramoto": kuramoto_score}

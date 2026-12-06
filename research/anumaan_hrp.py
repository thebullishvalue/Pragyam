"""
research/anumaan_hrp.py — Anumaan-HRP: a multi-dimensional HRP whose hierarchy reads Anumaan's six axes.

THE IDEA (owner, 2026-12-06, in his words)
    "The outer trend tape is the x axis and the inner tape is the rotational axis of x; y is the outer risk
    tape and its rotational axis the inner tape; the midline is the z axis and the histogram the rotational
    axis of z. By doing so we create a multiple-dimension cluster structure, and then a system that curates
    a portfolio from it: a multi-dimensional HRP using Anumaan as an axis-parameter source."

PRE-REGISTRATION (written and committed 2026-12-06, before any configuration below was run for performance)
═══════════════════════════════════════════════════════════════════════════════════════════════════════════

1 · THE STATE. Each name, at each rebalance close, carries six readings from anumaan.pine (research/
    anumaan_axes.py, which runs the script's own reference engine on the same cleaned bars as v14):
        x  = ladX   stretch ladder (outer trend tape)      θx = T     trend tape (inner)
        y  = rMom   risk momentum (outer risk tape)        θy = prk   risk percentile (inner)
        z  = zMid   close against the midline, in σ        θz = u     the surprise histogram
    Each reading is standardised across the names that day (median, 1.4826·MAD; clipped ±4; a name with no
    reading sits at 0). Measured on the panels before this file was written: zMid and u agree in sign on
    90.2% of stock-days and correlate 0.975 — the z axis and its rotation are nearly one dimension, as the
    script's own guide says (91%). A geometry that does not account for that counts one fact twice.

2 · THE GEOMETRY. Three readings of "an axis and its rotational axis", each a metric on the state space:
    POSE   the literal one: a rigid body's six degrees of freedom. Position p = (x, y, z) ∈ ℝ³; orientation
           R = Rz(θz)·Ry(θy)·Rx(θx) ∈ SO(3), each angle θ = (π/2)·tanh(s/2) of its standardised reading s —
           kept inside a half-turn, because on a full turn the two ends (calm and stressed risk, say) would
           be the same orientation. Distance on SE(3) with the product metric (Park 1995):
               d² = ‖pᵢ − pⱼ‖² + λ²·arccos((tr(RᵢᵀRⱼ) − 1) / 2)²,
           λ² set each day so the two parts carry equal mean weight across pairs.
    TORUS  rotation read as PHASE: each axis with its rotation is a plane, and a name's angle in it,
           φ = atan2(rotation, axis), is where it stands in that cycle. Distance on the 3-torus, radius
           ignored: d² = Σₖ wrap(φᵢₖ − φⱼₖ)², wrap into [−π, π]. Names in the same phase, whatever the force.
    WHITE  the statistically sound one: the six readings with their own redundancy removed — Mahalanobis
           distance under the day's cross-sectional covariance of the readings (Ledoit-Wolf shrunk),
           d² = (sᵢ − sⱼ)ᵀ Σ⁻¹ (sᵢ − sⱼ). The near-duplicate z / θz pair then counts about once.

3 · THE ALLOCATOR. HRP (López de Prado 2016) builds a tree from return-correlation distance, orders the
    names by it, and splits capital down the tree in inverse proportion to cluster variance. Anumaan-HRP
    keeps all of that and changes only the tree's distance:
        D = √((1 − α)·d_corr² + α·(d_state / s)²),    d_corr = √(½(1 − ρ)) on 252 days,
    s matching the two medians so α is a true share. α = 1: the tree is the state alone; α = ½: co-movement
    and state in equal measure. Single linkage, quasi-diagonal order and bisection on the 252-day sample
    covariance — nco.hrp_weights line for line (hrp_from_distance; checked equal to it at α = 0). The
    estimation set and its 1/N remainder are f_pragyam's (≥ 95% of the window; < 10 names → 1/N).
    CONFIGURATIONS: geometry ∈ {pose, torus, white*} × α ∈ {0.5*, 1.0}: six. Shown beside them, not ruled
    on: HRP as a single fit (hrp_single), so the tree's own effect can be read apart from the shipped HRP's
    three staggered windows.

4 · THE MECHANISM TESTS (2007-19 discovery panels only; reported, not used to choose):
    M1  STRUCTURE    the six readings' mean cross-sectional correlation matrix, and its effective
                     dimension (participation ratio of the eigenvalues).
    M2  CO-MOVEMENT  for every month and pair: realised correlation over the next month on trailing
                     252-day correlation and the pair's state distance (each geometry, standardised).
                     Fama-MacBeth: the state coefficient's mean and t over months. HRP's tree is a forecast
                     of co-movement; a state geometry can improve it only if this coefficient is negative
                     (closer states → more co-movement) beyond what past correlation already says.
    M3  RETURN       each reading's monthly rank IC with the next month's return, by era; and the pull-back
                     mark (a mark in the last five sessions) against the universe's equal-weighted mean.

5 · THE BAR — as research/style_search_v14.py, with the count changed to this search's six:
    1. CELLS        net CAGR above the best of EW / ERC / HRP in all six cells (E1, E2, E3 × Nifty 50, Dow 30).
    2. SURVIVORSHIP not behind the best of them on the point-in-time Dow, E3.
    3. SIGNIFICANCE full-span t of the monthly excess over each universe's full-span best, averaged across
                    the two, ≥ 2.394 (one-sided 5%, Bonferroni over the six configurations).
    Discovery 2007-19 runs all six; the finalist is the one with the largest smallest margin over the four
    discovery cells (ties → the default); the 2020+ holdout runs once, on the finalist.

PRE-STATED EXPECTATION. HRP is a risk allocator: on these panels it trails Equal Weight on return (Nifty
−0.52, Dow −2.47 %/yr full span). Changing its tree changes which names are paired in the bisection, not
what the bisection does, so Anumaan-HRP should keep HRP's character — lower risk, lower return than 1/N —
unless the state geometry pairs names in a way that both forecasts co-movement better (M2) and happens to
carry return. Prior evidence is against the second: the script's own study found no direction in any of
these readings alone except the pull-back mark, which is a 21-session, ~1% relative effect.

RESULT — MECHANISM (run 2026-12-06 09:07, 2007-19 panels, 155 month-starts per universe)
    M1  The six axes are about THREE: effective dimension 3.08 (Nifty 50) and 3.07 (Dow 30) of 6. x (the
        stretch ladder), z (midline) and θz (histogram) correlate 0.83-0.96 — all three are the last few
        weeks' move; θx (trend) stands partly apart (0.24-0.45 with them); y and θy (risk momentum, risk
        percentile) are a third, independent dimension (0.36 with each other, ~0 with the rest).
    M2  State distance DOES forecast co-movement beyond trailing correlation, in every geometry and both
        universes: closer states → more correlated next month. Per 1 s.d. of state distance, Nifty −0.0063
        (t −4.4) pose, −0.0043 (t −5.7) torus, −0.0064 (t −3.9) white; Dow −0.0095 (t −5.0), −0.0064
        (t −6.1), −0.0115 (t −5.9). Real, and small: trailing correlation's slope is 0.68 / 0.63 (t 34 / 29).
    M3  No return in the axes: |rank IC| ≤ 0.055 everywhere. The short-move axes (x, z, θz) lean to one-
        month REVERSAL (Nifty E2 zMid −0.055, t −2.5); trend and risk ~0. The pull-back mark (last five
        sessions): Nifty 50 +0.66 % next month against the universe (t 1.37, ~4 names a month), Dow 30
        −0.33 % (t −0.88) — the NSE 500 finding does not carry to these two universes at significance.

RESULT — DISCOVERY (run 2026-12-06 09:07; all six configurations; recorded before the holdout)
    Margin over the best of EW / ERC / HRP, %/yr net. Best existing: Nifty E1 HRP, Nifty E2 EW, Dow E1 EW,
    Dow E2 EW.            Nifty E1  Nifty E2  Dow E1  Dow E2   smallest   cells
    pose,  α = 0.5           -1.04     -1.56   -2.12   -2.93      -2.93     0/4  ← finalist
    pose,  α = 1             -2.05     -0.92   -2.09   -3.36      -3.36     0/4
    torus, α = 0.5           -1.53     -1.18   -1.95   -3.15      -3.15     0/4
    torus, α = 1             -2.24     -1.65   -1.64   -3.43      -3.43     0/4
    white, α = 0.5           -0.57     -1.49   -2.18   -3.48      -3.48     0/4
    white, α = 1             -2.59     -1.27   -1.75   -3.27      -3.27     0/4
    hrp_single (shown)       -0.36     -1.61   -1.89   -2.97      -2.97     0/4
    No configuration beats the best existing style in any discovery cell. Against HRP fitted once
    (hrp_single), the state tree moves return by up to ±0.7 %/yr with no consistent sign, and it RAISES risk:
    discovery volatility 20.0-20.6 % against 19.6 (Nifty), 14.1-14.2 against 13.9 (Dow), at 1.3-2x the
    turnover (1.15-1.64x/yr against 0.86-1.15), the states moving every month. M2 says why: blended at equal
    scale (α = ½), the state is given about as much say in the tree as a trailing correlation that carries
    ~100 times its information, so the tree loses more than it gains.

RESULT — HOLDOUT (run once, 2026-12-06 09:08, on the finalist pose, α = ½)
    Margin over the best of EW / ERC / HRP, %/yr net (Equal Weight is the best in E3 on both, and on the
    full span):
                          Nifty E1  E2     E3     Dow E1  E2     E3     PIT Dow E3  full-span t  %/yr
    anumaan_hrp pose ½     -1.04  -1.56  -3.48    -2.12  -2.93  -3.70      -1.58        -2.03    -1.78
    hrp_single (shown)     -0.36  -1.61  -2.53    -1.89  -2.97  -3.38      -1.59        -1.45    -1.35
    ETF window −0.37 (hrp_single +2.56); top-30 books Nifty −2.96, Dow −2.91.
    Full span, net:          CAGR   vol    return/vol  maxDD   turnover
        Nifty  EW            20.10  22.18     0.94     -56.47    0.37
               HRP (shipped) 19.57  18.76     1.05     -49.28    0.72
               hrp_single    19.22  18.90     1.03     -51.03    1.23
               Anumaan-HRP   18.67  19.27     0.99     -51.30    1.62
        Dow    EW            15.52  16.48     0.96     -39.93    0.27
               HRP (shipped) 13.05  14.24     0.94     -36.42    0.53
               hrp_single    12.79  14.26     0.92     -35.47    0.92
               Anumaan-HRP   12.61  14.37     0.90     -36.80    1.26

VERDICT: REJECTED on all three bars. It beats no existing style in any of the six cells, trails the best
on the point-in-time Dow, and its full-span excess over Equal Weight is −1.78 %/yr at t −2.03 — not an
edge but a measurable cost. It is also behind plain HRP with its ordinary tree (−0.55 %/yr Nifty, −0.18
Dow, against the single fit) at higher risk and 1.3x its turnover.

WHY, from the mechanism tests: the six axes are three dimensions; the state does carry information about
which names will move together (M2), but about a hundredth of what past correlation carries, and none
about return (M3). HRP is a risk allocator, so a tree read from the state can help only through risk,
and at any blend that gives the state a visible say it degrades the tree. The principled use — weight the
state by its measured information, a forecast correlation ρ̂ = a + b·ρ + c·d_state — gives it ~1% of the
say and converges on HRP's own tree, and HRP itself trails Equal Weight on return (−0.52 %/yr Nifty, −2.47
Dow). So no blend of this structure can beat Equal Weight on return through HRP: the edge would have to
come from return information the axes do not carry.

Run:   python research/anumaan_hrp.py check | mechanism | discovery | holdout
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

import nco                                        # noqa: E402
import style_search as ss                         # noqa: E402
import style_search_v14 as V                      # noqa: E402
import f_pragyam as F                             # noqa: E402
import anumaan_axes as A                          # noqa: E402

GEOMETRIES = ("pose", "torus", "white")
ALPHAS = (0.5, 1.0)
DEFAULT = ("white", 0.5)
T_BAR = 2.394
DISC_PKL = os.path.join(HERE, "anumaan_hrp_discovery.pkl")
HOLD_PKL = os.path.join(HERE, "anumaan_hrp_holdout.pkl")
_ALIGNED: dict = {}
_DATA: dict = {}


# ── the state ──────────────────────────────────────────────────────────────────────────────────────
def aligned(d: dict, axis: str) -> pd.DataFrame:
    key = (d["u"], axis, len(d["px"].index))
    if key not in _ALIGNED:
        P = A.load(F.ENGINE_KEY[d["u"]])[axis]
        cal = d["px"].index
        _ALIGNED[key] = P.reindex(P.index.union(cal)).ffill(limit=5).reindex(cal)
    return _ALIGNED[key]


def robust_z(v: pd.Series) -> pd.Series:
    v = v.astype(float).where(np.isfinite(v))
    med = v.median()
    mad = 1.4826 * (v - med).abs().median()
    sd = mad if mad > 1e-12 else v.std()
    z = (v - med) / sd if sd and sd > 1e-12 else v * 0.0
    return z.clip(-4, 4).fillna(0.0)


def state(d: dict, date, names) -> pd.DataFrame:
    return pd.DataFrame({ax: robust_z(aligned(d, ax).loc[date].reindex(names)) for ax in A.AXES})


# ── the geometries ─────────────────────────────────────────────────────────────────────────────────
def rotations(th: np.ndarray) -> np.ndarray:
    """R = Rz(θz)·Ry(θy)·Rx(θx) for each row of θ = (θx, θy, θz)."""
    a, b, c = th[:, 0], th[:, 1], th[:, 2]
    ca, sa, cb, sb, cc, sc = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(c), np.sin(c)
    n = len(a)
    one, zero = np.ones(n), np.zeros(n)
    Rx = np.stack([np.stack([one, zero, zero], -1), np.stack([zero, ca, -sa], -1), np.stack([zero, sa, ca], -1)], 1)
    Ry = np.stack([np.stack([cb, zero, sb], -1), np.stack([zero, one, zero], -1), np.stack([-sb, zero, cb], -1)], 1)
    Rz = np.stack([np.stack([cc, -sc, zero], -1), np.stack([sc, cc, zero], -1), np.stack([zero, zero, one], -1)], 1)
    return np.einsum("nab,nbc,ncd->nad", Rz, Ry, Rx)


def d_pose(Z: pd.DataFrame) -> np.ndarray:
    p = Z[["ladX", "rMom", "zMid"]].to_numpy(dtype=float)
    th = (np.pi / 2.0) * np.tanh(Z[["T", "prk", "u"]].to_numpy(dtype=float) / 2.0)
    R = rotations(th)
    tr = np.einsum("iab,jab->ij", R, R)                    # tr(RᵢᵀRⱼ)
    dR = np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0))
    dp2 = ((p[:, None, :] - p[None, :, :]) ** 2).sum(-1)
    off = ~np.eye(len(p), dtype=bool)
    lam2 = dp2[off].mean() / max((dR[off] ** 2).mean(), 1e-12)
    return np.sqrt(dp2 + lam2 * dR ** 2)


def d_torus(Z: pd.DataFrame) -> np.ndarray:
    phi = np.column_stack([np.arctan2(Z["T"], Z["ladX"]), np.arctan2(Z["prk"], Z["rMom"]),
                           np.arctan2(Z["u"], Z["zMid"])])
    diff = np.angle(np.exp(1j * (phi[:, None, :] - phi[None, :, :])))
    return np.sqrt((diff ** 2).sum(-1))


def d_white(Z: pd.DataFrame) -> np.ndarray:
    X = Z.to_numpy(dtype=float)
    S = nco.ledoit_wolf(X)
    Si = np.linalg.pinv(S)
    diff = X[:, None, :] - X[None, :, :]
    return np.sqrt(np.clip(np.einsum("ijk,kl,ijl->ij", diff, Si, diff), 0.0, None))


METRIC = {"pose": d_pose, "torus": d_torus, "white": d_white}


# ── the allocator ──────────────────────────────────────────────────────────────────────────────────
def blended(dcorr: np.ndarray, dstate: np.ndarray, alpha: float) -> np.ndarray:
    off = ~np.eye(len(dcorr), dtype=bool)
    s = np.median(dstate[off]) / max(np.median(dcorr[off]), 1e-12)
    ds = dstate / s if s > 1e-12 else dstate * 0.0
    D = np.sqrt((1.0 - alpha) * dcorr ** 2 + alpha * ds ** 2)
    D = (D + D.T) / 2.0
    np.fill_diagonal(D, 0.0)
    return D


def hrp_from_distance(cov: np.ndarray, D: np.ndarray) -> np.ndarray:
    """nco.hrp_weights, line for line, with the tree built from D instead of the correlation distance."""
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import squareform
    n = cov.shape[0]
    if n == 1:
        return np.ones(1)
    Z = linkage(squareform(D, checks=False), method="single").astype(int)
    srt = pd.Series([Z[-1, 0], Z[-1, 1]])
    num = Z[-1, 3]
    while srt.max() >= num:
        srt.index = range(0, srt.shape[0] * 2, 2)
        df0 = srt[srt >= num]
        i, j = df0.index, df0.values - num
        srt[i] = Z[j, 0]
        srt = pd.concat([srt, pd.Series(Z[j, 1], index=i + 1)]).sort_index()
    order = [int(x) for x in srt.tolist()]

    def cluster_var(idx):
        sub = cov[np.ix_(idx, idx)]
        w = nco.inverse_variance(sub)
        return float(w @ sub @ w)

    w = np.ones(n)
    clusters = [order]
    while clusters:
        clusters = [c[a:b] for c in clusters for a, b in ((0, len(c) // 2), (len(c) // 2, len(c))) if len(c) > 1]
        for i in range(0, len(clusters) - 1, 2):
            c0, c1 = clusters[i], clusters[i + 1]
            v0, v1 = cluster_var(c0), cluster_var(c1)
            alpha = 1.0 - v0 / (v0 + v1) if (v0 + v1) > 1e-18 else 0.5
            w[c0] *= alpha
            w[c1] *= 1.0 - alpha
    total = w.sum()
    return w / total if total > 1e-12 else np.full(n, 1.0 / n)


def _inputs(ctx):
    keep, R, out = F.returns_set(ctx, 252)
    if len(keep) < F.MIN_SET or len(R) < max(nco.MIN_OBS, len(keep)):
        return None
    X = R.to_numpy(dtype=float)
    cov = np.cov(X, rowvar=False)
    corr = np.nan_to_num(np.corrcoef(X, rowvar=False), nan=0.0)
    return keep, out, cov, corr


def anumaan_hrp(ctx, geometry: str = "white", alpha: float = 0.5) -> pd.Series:
    got = _inputs(ctx)
    if got is None:
        return F.equal(ctx)
    keep, out, cov, corr = got
    dS = METRIC[geometry](state(ctx._d, ctx.date, keep))
    D = blended(nco.correlation_distance(corr), dS, alpha)
    return F.assemble(ctx, keep, hrp_from_distance(cov, D), out)


def hrp_single(ctx) -> pd.Series:
    got = _inputs(ctx)
    if got is None:
        return F.equal(ctx)
    keep, out, cov, corr = got
    return F.assemble(ctx, keep, nco.hrp_weights(cov, corr), out)


def configs():
    for g in GEOMETRIES:
        for a in ALPHAS:
            yield g, a


def label(g, a) -> str:
    return f"anumaan_hrp({g}, α={a:g})"


def _job(args):
    tag, u, n = args
    t0 = time.time()
    fn = hrp_single if tag == "hrp_single" else (lambda c, g=tag[0], a=tag[1]: anumaan_hrp(c, g, a))
    return (tag, u, n), ss.run(fn, _DATA[u], n), time.time() - t0


# ── checks (no performance read) ───────────────────────────────────────────────────────────────────
def check() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 20)) @ rng.normal(size=(20, 20)) * 0.01
    cov, corr = np.cov(X, rowvar=False), np.corrcoef(X, rowvar=False)
    w0, w1 = nco.hrp_weights(cov, corr), hrp_from_distance(cov, nco.correlation_distance(corr))
    print(f"hrp_from_distance == nco.hrp_weights at α = 0: max |Δw| = {np.abs(w0 - w1).max():.1e}")
    th = rng.uniform(-1.5, 1.5, size=(5, 3))
    R = rotations(th)
    print(f"rotations orthonormal: max |RᵀR − I| = {np.abs(np.einsum('nba,nbc->nac', R, R) - np.eye(3)).max():.1e}, "
          f"det {np.linalg.det(R).round(6).tolist()}")
    Z = pd.DataFrame(rng.normal(size=(30, 6)), columns=list(A.AXES))
    for g, f in METRIC.items():
        D = f(Z)
        sym = np.abs(D - D.T).max()
        tri = max(D[i, k] - D[i, j] - D[j, k] for i in range(30) for j in range(30) for k in range(30))
        print(f"{g:5s}: symmetric {sym:.1e} · zero diagonal {np.abs(np.diag(D)).max():.1e} · "
              f"worst triangle-inequality excess {tri:+.2e}")
    d = ss.load("nifty_50", holdout=False)
    ctx = ss.Ctx(d, d["months"][100])
    for g, a in configs():
        w = anumaan_hrp(ctx, g, a).reindex(ctx.priced)
        print(f"  {label(g, a):28s} ok={bool(np.isfinite(w).all() and (w >= 0).all() and w.sum() > 0)} "
              f"names>0 {int((w > 1e-9).sum())} max {w.max() / w.sum():.3f}")


# ── M1-M3: the mechanism tests (2007-19 panels only) ───────────────────────────────────────────────
def _fm(x: list) -> tuple:
    x = np.asarray([v for v in x if np.isfinite(v)], dtype=float)
    return (float(x.mean()), float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))), len(x)) if len(x) > 2 else (np.nan, np.nan, len(x))


def mechanism() -> None:
    from scipy.stats import spearmanr
    print(f"══ MECHANISM (2007-19 discovery panels) · {datetime.now():%Y-%m-%d %H:%M}", flush=True)
    for u in V.STOCKS:
        d = ss.load(u, holdout=False)
        px, months = d["px"], d["months"]
        mats, base_b = [], []
        coef = {g: [] for g in GEOMETRIES}
        ic = {(ax, era): [] for ax in A.AXES for era in ("E1", "E2")}
        pull = []
        for i, a in enumerate(months[:-1]):
            b = months[i + 1]
            got = _inputs(ss.Ctx(d, a))
            if got is None:
                continue
            keep, _out, cov, corr = got
            Z = state(d, a, keep)
            mats.append(Z.corr().to_numpy())
            fut = px.loc[a:b].reindex(columns=keep).pct_change(fill_method=None).iloc[1:]
            ok = [c for c in keep if fut[c].notna().sum() >= 0.8 * len(fut)]
            if len(ok) >= 10 and len(fut) >= 10:
                ix = [keep.index(c) for c in ok]
                rf = fut[ok].corr().to_numpy()
                rt = corr[np.ix_(ix, ix)]
                iu = np.triu_indices(len(ok), 1)
                y, x1 = rf[iu], rt[iu]
                fin = np.isfinite(y)
                base_b.append(np.polyfit(x1[fin], y[fin], 1)[0])
                for g in GEOMETRIES:
                    ds = METRIC[g](Z.iloc[ix])[iu]
                    ds = (ds - ds.mean()) / (ds.std() or 1.0)
                    Xm = np.column_stack([np.ones(fin.sum()), x1[fin], ds[fin]])
                    coef[g].append(np.linalg.lstsq(Xm, y[fin], rcond=None)[0][2])
            r = (px.loc[b] / px.loc[a] - 1.0).reindex(keep)
            era = "E1" if a < pd.Timestamp("2014-01-01") else "E2"
            for ax in A.AXES:
                v = aligned(d, ax).loc[a].reindex(keep)
                m = v.notna() & r.notna()
                if m.sum() >= 10:
                    ic[(ax, era)].append(spearmanr(v[m], r[m])[0])
            pm = aligned(d, "pull").loc[:a].tail(5).max().reindex(keep) == 1.0
            if pm.any() and r.notna().sum() >= 10:
                pull.append((float(r[pm].mean() - r.mean()), int(pm.sum())))
        C = np.nanmean(mats, axis=0)
        ev = np.linalg.eigvalsh(C)
        print(f"\n── {u} · {len(mats)} month-starts")
        print("M1 mean cross-sectional correlation of the six readings:")
        print(pd.DataFrame(C, index=A.AXES, columns=A.AXES).round(2).to_string())
        print(f"   effective dimension (participation ratio) {ev.sum() ** 2 / (ev ** 2).sum():.2f} of 6")
        b0 = _fm(base_b)
        print(f"M2 next-month pair correlation on trailing 252-day correlation: slope {b0[0]:.3f} (t {b0[1]:.1f}, {b0[2]} months)")
        for g in GEOMETRIES:
            m = _fm(coef[g])
            print(f"   + state distance ({g:5s}, per 1 s.d.): {m[0]:+.4f} (t {m[1]:+.2f})  — negative = closer states co-move more")
        print("M3 rank IC with next month's return (mean, t), E1 · E2:")
        for ax in A.AXES:
            e1, e2 = _fm(ic[(ax, "E1")]), _fm(ic[(ax, "E2")])
            print(f"   {ax:5s} E1 {e1[0]:+.3f} (t {e1[1]:+.2f})   E2 {e2[0]:+.3f} (t {e2[1]:+.2f})")
        pm_ = _fm([p[0] for p in pull])
        print(f"   pull-back mark in the last 5 sessions: next month {pm_[0] * 100:+.2f}% vs the universe's mean "
              f"(t {pm_[1]:+.2f}; {pm_[2]} months, {np.mean([p[1] for p in pull]) if pull else 0:.1f} names a month)")


# ── discovery and the holdout ──────────────────────────────────────────────────────────────────────
def _margins(runs: dict, base: dict, eras) -> pd.DataFrame:
    rows = []
    for tag in list(configs()) + ["hrp_single"]:
        row = {"style": label(*tag) if tag != "hrp_single" else "hrp_single (shown, not ruled on)", "tag": tag}
        for u in V.STOCKS:
            for _, x in V.era_table({tag: runs[(tag, u, None)]}, base[u], eras).iterrows():
                row[f"{u}:{x['era']}"] = x["margin"]
        cells = [c for c in row if ":" in c]
        row["min_margin"] = min(row[c] for c in cells)
        row["cells_beaten"] = sum(row[c] > 0 for c in cells)
        rows.append(row)
    return pd.DataFrame(rows)


def discovery() -> None:
    for u in V.STOCKS:
        _DATA[u] = ss.load(u, holdout=False)
    base = {u: V._existing(_DATA[u]) for u in V.STOCKS}
    jobs = [(t, u, None) for t in list(configs()) + ["hrp_single"] for u in V.STOCKS]
    runs = {}
    with Pool(4) as pool:
        for key, r, secs in pool.imap_unordered(_job, jobs):
            runs[key] = r
            print(f"  {key[1]:9s} {str(key[0]):24s} {secs:5.0f}s", flush=True)
    pickle.dump(dict(runs=runs, base=base, at=datetime.now().isoformat(timespec="seconds")), open(DISC_PKL, "wb"))
    report_discovery()


def finalist(disc: dict):
    m = _margins(disc["runs"], disc["base"], V.DISC_ERAS)
    m = m[m["tag"] != "hrp_single"].copy()
    m["is_default"] = m["tag"].apply(lambda t: t == DEFAULT)
    return m.sort_values(["min_margin", "is_default"], ascending=[False, False], kind="stable").iloc[0]["tag"]


def report_discovery() -> None:
    disc = pickle.load(open(DISC_PKL, "rb"))
    pd.set_option("display.width", 250)
    print(f"\n══ DISCOVERY (run {disc['at']}) · net CAGR margin over the best of EW/ERC/HRP per cell, %/yr")
    m = _margins(disc["runs"], disc["base"], V.DISC_ERAS)
    print(m.drop(columns=["tag"]).round(2).to_string(index=False))
    print(f"\nFINALIST (largest smallest margin): {label(*finalist(disc))}")


def holdout() -> None:
    if os.path.exists(HOLD_PKL):
        raise SystemExit("the holdout has been run once already — see " + HOLD_PKL)
    tag = finalist(pickle.load(open(DISC_PKL, "rb")))
    import style_search_pit as P
    for u in V.STOCKS + ("etf_27",):
        _DATA[u] = ss.load(u, holdout=True)
    _DATA["dow_pit"] = pickle.load(open(P.PKL, "rb"))
    jobs = [(t, u, None) for t in (tag, "hrp_single") for u in V.STOCKS + ("etf_27",)]
    jobs += [(t, u, 30) for t in (tag, "hrp_single") for u in V.STOCKS]
    runs = {}
    with Pool(4) as pool:
        for key, r, secs in pool.imap_unordered(_job, jobs):
            runs[key] = r
    init = ss.Ctx.__init__

    def pit_init(self, data, a):
        init(self, data, a)
        self.priced = pd.Index([s for s in self.priced if P.member(s, a)])
    ss.Ctx.__init__ = pit_init
    try:
        base_pit = {k: ss.run(lambda c, k=k: c.raw[k], _DATA["dow_pit"]) for k in V.EXISTING}
        for t in (tag, "hrp_single"):
            fn = hrp_single if t == "hrp_single" else (lambda c, g=t[0], a=t[1]: anumaan_hrp(c, g, a))
            runs[(t, "dow_pit", None)] = ss.run(fn, _DATA["dow_pit"])
    finally:
        ss.Ctx.__init__ = init
    base = {u: V._existing(_DATA[u]) for u in V.STOCKS + ("etf_27",)}
    base30 = {u: V._existing(_DATA[u], 30) for u in V.STOCKS}
    pickle.dump(dict(runs=runs, base=base, base30=base30, base_pit=base_pit, tag=tag,
                     at=datetime.now().isoformat(timespec="seconds")), open(HOLD_PKL, "wb"))
    report_holdout()


def report_holdout() -> None:
    H = pickle.load(open(HOLD_PKL, "rb"))
    runs, base = H["runs"], H["base"]
    pd.set_option("display.width", 250)
    e3 = lambda r: ss._era(r, "2020-01-01", None)      # noqa: E731
    print(f"\n══ HOLDOUT (run {H['at']}) · finalist {label(*H['tag'])}")
    for t in (H["tag"], "hrp_single"):
        name = label(*t) if t != "hrp_single" else "hrp_single (shown)"
        row, ok = {}, True
        for u in V.STOCKS:
            for _, x in V.era_table({t: runs[(t, u, None)]}, base[u], V.ALL_ERAS).iterrows():
                row[f"{u[:4]}:{x['era']}"] = round(x["margin"], 2)
                ok &= x["margin"] > 0
        pit = V.cagr(e3(runs[(t, "dow_pit", None)])) - max(V.cagr(e3(v)) for v in H["base_pit"].values())
        ex = [(runs[(t, u, None)]["ret"] - base[u][max(V.EXISTING, key=lambda q: V.cagr(base[u][q]))]["ret"]).rename(u)
              for u in V.STOCKS]
        X = pd.concat(ex, axis=1).dropna().mean(axis=1)
        tf = float(X.mean() / (X.std(ddof=1) / np.sqrt(len(X))))
        row.update(pit_E3=round(pit, 2), t_full=round(tf, 2), excess_pa=round(float(X.mean() * 1200), 2),
                   etf=round(V.cagr(runs[(t, "etf_27", None)]) - max(V.cagr(v) for v in base["etf_27"].values()), 2),
                   **{f"top30_{u[:4]}": round(V.cagr(runs[(t, u, 30)]) - max(V.cagr(v) for v in H["base30"][u].values()), 2)
                      for u in V.STOCKS})
        verdict = "ACCEPTED" if ok and pit >= 0 and tf >= T_BAR else "UNPROVEN" if ok and pit >= 0 else "REJECTED"
        print(f"{name}: {row}" + (f"  → {verdict}" if t != "hrp_single" else ""))
    for u in V.STOCKS:
        rows = {k: ss.metrics(v) for k, v in base[u].items()}
        for t in (H["tag"], "hrp_single"):
            rows[label(*t) if t != "hrp_single" else "hrp_single"] = ss.metrics(runs[(t, u, None)])
        print(f"\n{u} full span:\n" + pd.DataFrame(rows).T[["cagr", "vol", "ret_vol", "maxdd", "turnover"]].round(2).to_string())


if __name__ == "__main__":
    {"check": check, "mechanism": mechanism, "discovery": discovery, "holdout": holdout,
     "report": lambda: (report_discovery(), os.path.exists(HOLD_PKL) and report_holdout())}[
        sys.argv[1] if len(sys.argv) > 1 else "check"]()

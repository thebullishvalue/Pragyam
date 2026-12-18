"""
research/etf_breadth_deploy.py — buying the ETF book on breadth washouts: a fixed sum into every style each time the
whole market's A/D ratio closes below 0.3 (and, section 6, each time Relative or Custom Breadth closes below 0.42),
every purchase held, and the holding taken apart.

THE QUESTION (owner, 2026-12-18)
    "Do a study analysis on ETF for me, using the index data of etf we have, we deploy a fixed sum using all the
    portfolio styles whenever on the day the ad ratio from vyapti data (total market) is below 0.3, and as such curate
    a portfolio holding and then do an intense portfolio holding analysis of advanced mathematical and statistical
    rigour." Then, on the plan: "on top of your analysis metrics also do the below if missing" — the eight metric
    families of section 5, all of which are measured.

PRE-REGISTRATION (written and committed before any return of the program, of its controls or of the holding is
computed; the data build below computes none)
═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════

1 · DATA
    BOOK      research/sip_test.py's ETF book through its indices (its pre-registration 2b): the same 21 sleeves and
              the same build — research/pragyam_panels clean, the ^NSEMDCP50 head fix, silver and the two US indices
              in rupees (× INR=X), the NSE calendar (^NSEI's sessions), a sleeve carried at most 5 sessions — fetched
              afresh to 2026-12-17. The Indian sleeves are price indices (no dividends); gold is GOLDBEES. It holds
              indices, not funds: not investable as it stands, as in sip_test.
    TRIGGER   Vyapti's A/D Ratio (advances ÷ declines, Vyapti breadth/indicators.oscillators) on its whole-market
              universe, India Market · NSE ALL: every main-board company's session as NSE's bhavcopy recorded it,
              point-in-time, delisted companies included, read from the archive kept in thebullishvalue/vyapti-data
              by Vyapti's own code (bhavcopy.load_archive → to_matrices(shares_only=True) → indicators.compute_panel).
              2016-07-19 → 2026-12-17, 2,571 sessions, a median 1,686 companies a session. Known before this was
              written, because the count decides what can be tested (no return was looked at): 266 sessions below
              0.3, in every calendar year, falling in 38 selloffs when a trigger more than 20 sessions after the
              previous one starts a new selloff. A/D < 0.3 means decliners were more than 77 % of the companies that
              moved.
    WINDOW    Trigger sessions 2016-07-19 → 2026-12-16 (each needs a next session to buy on); every value is read at
              the close of END = 2026-12-17, the last session both the archive and the book have.
    OTHER     Nifty 50 (^NSEI) and Nifty 500 (^CRSLDX), price indices like the book. NSE's own index closes (the
              vyapti-data index archive) for the factors of 5.7. NSE's bhavcopy volumes and Yahoo's daily highs and
              lows of the funds for 5.8.

2 · THE PROGRAM — one per style: Equal Weight, ERC, HRP
    At the close of every session t with A/D < 0.3 the style curates the book from the 400 sessions ending t
    (research/style_blends.raw, then cut(·, None): the whole book, the app's 10 % cap per position), and ₹1,00,000
    buys it at the close of the next session (the A/D figure exists only after t's close), less 10 bp. Every tranche
    is held to END: never sold, never rebalanced. The holding is the sum of all tranches' units: 266 tranches,
    ₹2.66 crore per style. The same with only the first trigger of each of the 38 selloffs ("once per selloff") is
    reported beside it and decides nothing.

3 · CONTROLS
    C1 RANDOM DAYS        the same style and the same number of tranches, on sessions drawn uniformly without
                          replacement from the window's sessions: 10,000 draws.
    C2 SHIFTED CALENDAR   the trigger calendar shifted circularly by every offset 1 … n−1 over the window's n
                          sessions — all of them, an exact permutation distribution that keeps the triggers' count,
                          clustering and spacing and moves only their dates.
    C3 SAME DAYS, INDEX   the same flows on the same dates into Nifty 50 and into Nifty 500.
    C4 MONTHLY SIP        the same ₹2.66 crore in equal parts on the first session of each month after the window
                          opens (2016-08 → 2026-12), into the same style.
    C5 EQUAL WEIGHT       the baseline style (H3, and the benchmark of Brinson-Fachler).
    Each style's weights are computed once for every session of the window; C1, C2 and the event study read them.

4 · HYPOTHESES (α = 5 %; Holm across the three styles within each hypothesis)
    H1 TIMING   The program's XIRR beats the shifted calendars': one-sided p = the share of C2's n−1 programs whose
                XIRR is at least the program's. C1 reported beside it. Event study, the same test on the mean forward
                return of the tranches at 21, 63, 126, 252 and 504 sessions against the mean over every session of the
                window (only tranches whose horizon is complete count), with a 95 % interval for the difference from a
                stationary block bootstrap (Politis-Romano, mean block 63 sessions, 5,000 draws). XIRR and 252 sessions
                are the primary readings; the other horizons are reported.
    H2 OVER THE INDEX   Each program against C3 Nifty 50 on the same flows: the daily difference of the two
                time-weighted returns, Newey-West t (lag 10), two-sided.
    H3 STYLE    ERC and HRP against Equal Weight on the same flows: the H2 test.
    H4 DOSE     Deeper washouts pay more: Spearman ρ between a tranche's A/D and its 252-session forward return is
                below 0, one-sided, its 95 % interval from resampling the 38 selloffs whole (cluster bootstrap,
                5,000 draws); the mean by bin (≤ 0.1, 0.1-0.2, 0.2-0.3) shown.
    ROBUSTNESS (decides nothing): eras 2016-19, 2020-22, 2023-26; the program without March 2020; once per selloff.

5 · THE HOLDING — every measure per style at END, and month by month along the way where a measure has a path.
    Risk geometry reads the sleeves' weekly (Friday) log returns over the 156 weeks to END, Ledoit-Wolf shrunk, with the
    whole window (2016-07 → END) beside it: weekly, because silver and the US sleeves close after India and daily
    correlations understate their co-movement. Measures about days (VaR, drawdowns, tracking error, variance ratios,
    Hurst, transfer entropy) read daily returns. The holding's return path is its time-weighted return from the first
    purchase (purchases are flows, not returns). GROUPS (Theil, Brinson-Fachler, group HHI): Indian broad — Nifty 50,
    Nifty 500, Midcap 50 · Indian sectors — the 14 sector and theme indices · precious metals — gold, silver · US
    equity — Nasdaq 100, S&P 500.

    5.1 WEIGHT GEOMETRY & CONCENTRATION
        HHI · effective N = 1/HHI · Shannon H, efficiency H/ln N, entropy effective N exp(H) (Hill number of order 1)
        · Gini and the Lorenz curve · KL divergence of the weights from 1/N and from inverse volatility · Theil index,
        split into within- and between-group · top 1, 3 and 5 share, bottom-half share.
    5.2 VOLATILITY, COVARIANCE & TRUE DIVERSIFICATION
        Diversification ratio (Choueifaty-Coignard) · MCTR, CTR and %CTR · risk-based effective N (1/HHI and exp(H)
        of %CTR) · effective number of bets (Meucci: entropy of the variance shares on the principal components) ·
        absorption ratio (Kritzman: the top ⌈N/5⌉ = 5 eigenvalues' share of variance), rolling 252 sessions, and its
        standardised shift (15-session mean less the 252-session mean, over the 252-session s.d.), read also on the
        trigger sessions against the rest · average pairwise correlation — all weeks, weeks the holding rose, weeks
        it fell; equal- and weight-weighted · correlation dispersion (s.d. of the pairwise correlations).
    5.3 CROSS-SECTIONAL RETURN & ATTRIBUTION — across the 21 sleeves, each sleeve's return on its own cost
        Mean, median, s.d., min, max, skewness, excess kurtosis · Spearman ρ between weight (cost share; END weight)
        and return · hit rate: share of sleeves above 0, and above Nifty 50 bought with that sleeve's own flows ·
        payoff ratio (mean winner ÷ |mean loser|) · cross-sectional Omega at 0 and at Nifty 50's same-flow return ·
        contribution to return against %CTR · Brinson-Fachler on the four groups against Equal Weight's holding
        (same flows, on cost: allocation + selection + interaction = the gap exactly).
    5.4 TAIL RISK, ASYMMETRY & DRAWDOWN
        VaR at 95 and 99 %: historical, normal and Cornish-Fisher · CVaR / expected shortfall at 95 and 99 % and
        component CVaR (END weights on the sleeves' daily returns over the window; components sum to the CVaR) ·
        Ulcer index and Pain index · maximum drawdown and its recovery (sessions to the trough, to the old peak) ·
        downside beta (weeks Nifty 50 fell) · up- and down-capture (months, geometric) · lower-tail dependence: the
        chance the holding is in its worst 10 % (and 5 %) of weeks when Nifty 50 is in its own.
    5.5 NETWORK THEORY & TOPOLOGY — on the sleeves' correlation, d = √(2(1 − ρ))
        Minimum spanning tree (edges, length, hubs) · HRP's single-linkage tree: quasi-diagonal order and clusters,
        the holding's weight by cluster · eigenvector centrality (|ρ|) and betweenness (on the MST), and the holding's
        weight-averaged centrality · persistent homology of the Vietoris-Rips filtration: β0 and β1 bars (ripser).
    5.6 INFORMATION THEORY & TIME-SERIES DYNAMICS
        Mutual information (quantile-binned, Miller-Madow corrected, against 200 shuffles; beside the Gaussian
        −½ ln(1 − ρ²), so the non-linear part shows) between the holding and Nifty 50 and between sleeves · transfer
        entropy (3 quantile bins, lag 1, daily, 200 shuffled-source surrogates): net flow per sleeve; A/D → Nifty 50
        and A/D → the holding · Lo-MacKinlay variance ratios at q = 2, 5, 10, 20, heteroskedasticity-robust z ·
        Hurst exponent, Anis-Lloyd corrected R/S and DFA.
    5.7 FACTOR EXPOSURE & BENCHMARK OVERLAP
        Active share against 1/N, Equal Weight's holding and Nifty 50 · tracking error and information ratio against
        C3 Nifty 50 (daily time-weighted) · weekly loadings, Newey-West, on Market (Nifty 500), Size (Smallcap 250 −
        Nifty 100), Value (Nifty50 Value 20 − Nifty 50), Momentum (Alpha 50 − Nifty 100) and Quality (Quality 30,
        renamed Nifty100 Quality 30 in July 2018, chained; − Nifty 100), from NSE's index archive — the longest NSE
        series of each kind that covers the window — and again with Gold and US equity (S&P 500 in ₹) added, since
        the book holds both · variance decomposition β_k·cov(f_k, r)/var(r), summing to R² · effective factor count
        (1/HHI of those shares) and the group HHI.
    5.8 OPERATIONAL, LIQUIDITY & SIZING HYGIENE
        Days to liquidate each sleeve through its most liquid mapped fund (sip_test 2b's map; FUNDS below) at 20 % of
        its 20-session average traded value from NSE's bhavcopy · liquidity-adjusted VaR (Bangia et al.: VaR + ½ Σ
        V_i(μ_s,i + 2.33 σ_s,i), spreads by Corwin-Schultz from the fund's daily highs and lows over 60 sessions) ·
        annual turnover (purchases ÷ average holding; nothing is sold) against marginal alpha (XIRR over C2's median
        and over C3 Nifty 50) · deviation of the END weights from Equal Weight, inverse volatility, ERC and half-Kelly
        (long-only, fully invested, μ shrunk to the grand mean, James-Stein): L1/2 (active share), L2, KL.

PRE-STATED EXPECTATION. A session when more than three in four moving companies fell is usually inside a selloff, and
a year after one the market has more often been higher than a year after an average day — but ten years hold only 38
selloffs, so intervals will be wide, and 2016-26 was a strong decade for Indian equities, so most of any program's gain
is the market's. Held to one end date, every tranche's timing edge is diluted by the years it sits: H1 on XIRR is likely
weak even if 252-session returns lean positive. H2: the gold, silver and US sleeves lifted every style in 2020-26
(sip_test), so the styles likely lead Nifty 50, not significantly. H3: ERC and HRP within noise of Equal Weight, with
shallower drawdowns. H4: no view.

RESULT — recorded after the single run (2026-12-18; research/etf_breadth_run.pkl, read by
`python3 research/etf_breadth_deploy.py report`).
═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
266 triggers in 2,570 sessions, 38 selloffs, ₹2.66 crore per style; every value read at the close of 2026-12-17.

              XIRR (× money in)   C2 median   p C2   Holm   Nifty 50 same flows   Nifty 500   monthly SIP
    EW        14.85 % (2.20)      14.76       0.357  1.00   10.99 % (1.78)        12.47 %     14.77 %
    ERC       15.01 % (2.22)      14.97       0.407  1.00   10.99 % (1.78)        12.47 %     14.98 %
    HRP       14.83 % (2.20)      14.78       0.363  1.00   10.99 % (1.78)        12.47 %     14.77 %

H1 TIMING — not supported. Each program's XIRR sits in the middle of its 2,569 shifted calendars (p 0.36-0.41, Holm
    1.00) and of C1's 10,000 random-day draws (p 0.30-0.36). Buying on breadth washouts rather than on other days added
    0.05-0.09 points a year, and a monthly SIP of the same money earned the same. Event study, tranches bought after a
    trigger against the average session: +0.2 points at 21 sessions; +0.8-0.9 at 63 (95 % CI about [−0.2, +2.1], p
    0.14-0.15); +0.06-0.26 at 252 (CI about ±3, p 0.43-0.46, Holm 1.00); −0.5-0.7 at 504. Any bounce lasts about a
    quarter and is gone within a year. The first trigger of each selloff only: 14.34-14.65 %, with 91-97 % of its
    shifted calendars at least as good. The first washout day was usually early.
H2 OVER NIFTY 50 — not significant. The daily time-weighted difference is +1.8 to +2.1 %/yr (Newey-West t 0.77-1.04,
    Holm 0.90); +0.9 to +1.1 over Nifty 500. On money in the gap is real (2.20× against 1.78×), but over ten years of
    daily returns it is within noise, and 5.7 places it in the gold and US sleeves.
H3 STYLE — not supported. ERC −0.04 %/yr (t −0.04), HRP −0.22 %/yr (t −0.23) against Equal Weight; Holm 1.00. As
    expected, the same return with shallower drawdowns: maximum drawdown −30.0 % (ERC) and −29.6 % (HRP) against
    −33.7 % (EW), all in the Covid crash, back to the peak in 81 and 80 sessions against 100.
H4 DOSE — supported, all three styles. Spearman ρ between A/D and the 252-session return is −0.20 (EW), −0.20 (ERC)
    and −0.21 (HRP). The selloff cluster bootstrap's 95 % interval excludes 0 (EW [−0.34, −0.04]); one-sided p
    0.004-0.007, Holm 0.011-0.013. EW's means by bin: A/D ≤ 0.1, 37 tranches, +23.5 %; 0.1-0.2, 89 tranches, +17.6 %;
    0.2-0.3, 110 tranches, +14.9 %; every session +17.0 %. The tranches between 0.2 and 0.3 did worse than an average
    day. They are the largest bin, and they cancel the deep ones in H1.
    Post-hoc checks, not pre-registered, which decide nothing:
      · The ≤ 0.1 bin draws on 19 different selloffs.
      · Leaving out any one selloff keeps ρ in [−0.24, −0.16]; without March 2020 it is −0.18 to −0.19.
      · Across selloffs (deepest A/D against mean return, 35 selloffs) ρ is −0.12 to −0.14. Within selloffs (both
        demeaned) it is −0.11. The pooled −0.20 is both together; neither is strong alone.
      · Buying only each selloff's deepest day would have earned +19.7 % over 252 sessions, against +17.0 % for every
        session. That day is known only afterwards.
ROBUSTNESS. In every era (2016-19, 2020-22, 2023-26) each program beat Nifty 50's XIRR on the same flows by 2.8-6.1
    points, and its 252-session return matched the era's average day within 0.7. Without March 2020 the XIRR is
    14.56-14.77 %.

THE HOLDING at END. Values for EW, ERC and HRP: ₹5.86, 5.92 and 5.86 crore on ₹2.66 crore net of cost.
5.1 Every style holds all 21 sleeves. Effective N 20.2 / 17.7 / 17.3; H/ln N 0.99 / 0.98 / 0.97; Gini 0.11 / 0.19 /
    0.23; top 5 30 / 40 / 41 %. ERC and HRP tilt to gold (10.8 %), Nasdaq 100 (9.4 / 8.9) and S&P 500 (8.0 / 8.6):
    precious metals and US equity are 33-34 % of them against 23 % of EW. ERC's Theil index is mostly between groups
    (0.066 of 0.077), so its tilt is by group, not within one.
5.2 Weight diversification overstates risk diversification. One principal component carries 91 % (EW), 76 % (ERC)
    and 78 % (HRP) of the holding's variance. The effective number of bets is 1.42 / 2.03 / 2.07, against 17-20 by
    weight or by %CTR; diversification ratio 1.60 / 1.73 / 1.74. Realty, metal and PSU banks carry the most of EW's
    risk (%CTR 9.7, 8.1, 7.9); silver and Nasdaq 100 carry the most of ERC's (9.7, 8.8). The absorption ratio (top 5
    of 21 eigenvalues) averaged 0.825 on trigger sessions and 0.826 on the rest: breadth washouts did not come with
    unusually concentrated correlation. Average pairwise correlation 0.45 over three years, 0.47 over the window,
    where falling weeks read 0.36 against 0.30 in rising ones.
5.3 Every sleeve made money on its own cost: the least was FMCG (+31-38 %), the most Nasdaq 100 (+227-253 %). Omega
    and the payoff ratio are therefore unbounded. 18 of 21 sleeves beat Nifty 50 bought with their own flows.
    Brinson-Fachler against Equal Weight's holding, in points on cost:
      ERC +2.00 = allocation +4.74, selection −4.00, interaction +1.26.
      HRP −0.21 = allocation +4.01, selection −5.88, interaction +1.67.
    Both gained by holding more gold and US equity. Both gave it back inside Indian sectors (selection −4.42 / −6.46),
    where they favour the lower-volatility sectors, and those rose less.
5.4 Daily skew −1.2 to −1.3, excess kurtosis 12.5-14.2.
      · VaR99: historical 2.4 / 2.2 / 2.1 %, Cornish-Fisher 5.0 / 4.8 / 4.7 %. At this kurtosis Cornish-Fisher is
        outside its valid range and overshoots; historical CVaR99 (3.9 / 3.6 / 3.5 %) is the figure to use.
      · Ulcer index 6.3 / 5.4 / 5.2.
      · Weekly β to Nifty 50 0.84 / 0.73 / 0.72; downside β 0.91 / 0.83 / 0.81, higher in falling weeks.
      · Up/down capture: 0.92 / 0.73 (EW), 0.81 / 0.55 (ERC), 0.80 / 0.54 (HRP).
      · Lower-tail dependence 0.78-0.80: in four of Nifty 50's five worst-decile weeks, the holding was in its own
        worst decile. Diversification mostly fails in a crash.
5.5 The minimum spanning tree (20 edges, length 14.46) has its hubs at Nifty 500, S&P 500 and the PSE index. HRP's
    tree cuts into three clusters (silhouette 0.34): the 17 Indian indices, the two US indices, and gold with silver.
    Persistent homology: β0 merges to one component at ε 1.32, and there is a single β1 loop with persistence 0.025.
    The correlation geometry is a tree, with no real cycles. ERC and HRP put less weight on central sleeves
    (weight-averaged eigenvector centrality 0.040 against 0.046 for EW's holding).
5.6 Transfer entropy runs from prices to breadth, not the other way:
      · Nifty 50 → A/D and holding → A/D are significant (p 0.005).
      · A/D → Nifty 50 (p 0.42-0.46) and A/D → holding (p 0.08-0.18) are not.
    A day's breadth tells nothing about the next day's prices that the prices had not already said, which is
    consistent with H1.
      · Binned mutual information sits below the Gaussian value for the same ρ (0.50-0.59 against 0.72-0.91 nats; 5
        bins lose information), so no dependence beyond correlation shows. The largest non-linear excess between
        sleeves is +0.02.
      · 122 of the 420 directed sleeve pairs carry significant transfer entropy. The net leaders are S&P 500, Nasdaq
        100 and silver, which close after India: a time-zone lag.
      · Variance ratios 1.01-1.17 at q = 2-20, every |z| < 1. Hurst R/S 0.53-0.54, DFA 0.50-0.51. A random walk at
        these horizons.
5.7 Five Indian factors: R² 0.91 / 0.83 / 0.84, α +2.3 / +3.6 / +3.6 %/yr (t 1.7 / 2.1 / 2.2). Adding gold and US
    equity: R² 0.96, α −0.8 / −1.0 / −0.8 %/yr (t −0.9 to −1.3). The apparent alpha is the gold and US exposure (β
    0.13-0.21, t 12-33). Market carries 73-84 % of the variance; effective factor count 1.3-1.7. Active share against
    Nifty 50 96 %; tracking error 7.0 / 8.5 / 8.3 %, information ratio 0.29 / 0.24 / 0.22.
5.8 Liquidity and sizing:
      · At 20 % of each fund's 20-session traded value, the largest position takes 5.1 / 5.0 / 5.5 days to sell (MNC,
        MNC, Consumption); 0.7-0.8 days value-weighted. A one-day exit needs a program five times smaller.
      · Liquidity-adjusted VaR99 is 48-58 % above VaR99 (EW ₹21.1 lakh against ₹14.2 lakh). Spreads read off daily
        highs and lows (Corwin-Schultz) are noisy and likely overstate it.
      · Purchases come to 11 %/yr of the average holding; at 10 bp that costs 0.011 %/yr.
      · James-Stein shrinks the sleeves' means fully to their grand mean (intensity 1.00): ten years cannot tell them
        apart. Half-Kelly therefore collapses to minimum variance, 56-66 % active against the holdings.
      · The holdings drifted from their targets: EW is 8.4 % active from 1/N, and ERC is 15.2 % from the app's ERC at
        END.

AGAINST THE PRE-STATED EXPECTATION: H1 null, as expected (weaker even than expected at 252 sessions); H2 a lead
without significance, as expected; H3 the same return with shallower drawdowns, as expected. H4 was the open
question, and it is the one finding.

VERDICT. A whole-market A/D below 0.3 is not a better day to deploy than any other. The program matched random days,
shifted calendars and a monthly SIP to within 0.1 point of XIRR. Depth matters: the deeper the washout, the better the
next year (ρ −0.20, significant after Holm). But the 0.2-0.3 days, which are most of the triggers, did worse than an
average day. The holding beat Nifty 50 by about 4 points of XIRR because of what it holds (gold and US equity), not
when it bought; with those two factors in the model, alpha is zero. Its 21 positions behave like about two independent
bets. A deeper threshold (0.1-0.15) is a new hypothesis drawn from these bins, and only data after 2026-12-17 can test
it.

6 · EXTENSION — two more triggers (pre-registered after the A/D run, before either trigger's return is computed)
═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
THE QUESTION (owner, 2026-12-18, after the A/D result): "Also add to the study if portfolio deployed on relative
    breadth below 0.42 and custom breadth below 0.42 along with the current study."

TRIGGERS. Vyapti's own oscillators on the same universe, read from the same panel (indicators.compute_panel), as the
    app shows them:
      RB · Relative Breadth < 0.42, Vyapti's oversold zone line. RB = (Z + CB) ÷ 2, where Z is the mean of CB's 2, 3, 5,
           8, 13 and 21-session averages.
      CB · Custom Breadth < 0.42. CB is a 10-session EMA of advancers ÷ (advancers + decliners), seeded with the first
           10-session average.
    Both exist from 2016-08-01: the EMA's seed takes the first nine sessions. Vyapti fills RB's averages with what it
    has (min_periods 1) until 2016-08-29, and those values are used as the app shows them.
    Known before this was written (no return was looked at):
      · RB: 492 of the 2,570 window sessions; 36 selloffs (the 20-session gap rule); 104 runs, the longest 25
        sessions, median 3. Trigger readings run 0.257-0.420, with quartiles 0.368 / 0.392 / 0.407.
      · CB: 578 sessions; 39 selloffs; 144 runs, the longest 23, median 3. Readings run 0.236-0.420, with quartiles
        0.355 / 0.384 / 0.403.
      · Overlap: 463 sessions are both RB and CB triggers. 161 of the 266 A/D days are RB days, and 204 are CB days.
    Both are smoothed, so triggers come in runs: the program buys every session of an oversold stretch, and puts more
    money into long stretches (2018-19 hold 178 RB and 190 CB triggers).
PROGRAM, CONTROLS, TESTS. As sections 2-4, per trigger, with ₹4.92 crore (RB) and ₹5.78 crore (CB) per style.
    · C2 shifts each trigger's own calendar.
    · H4 reads the trigger's own value; its bins are ≤ 0.36, 0.36-0.39 and 0.39-0.42.
    · Holm runs across the six new programs (three styles × two triggers) within each hypothesis: the extension is one
      new family. The A/D readings stay as recorded above and are not re-tested.
    · Robustness as before. Nothing compares one trigger with another formally: the three triggers' programs overlap,
      and they are reported side by side, deciding nothing.
HOLDING. All of section 5 for each new program. In 5.6 the trigger's own series takes A/D's place in the transfer
    entropy, and 5.2's absorption ratio is read on that trigger's sessions.
RUNS. research/etf_breadth_run_rb.pkl and research/etf_breadth_run_cb.pkl, each run once, after a synthetic run of
    both. The code is generalised to take a trigger. The A/D setup (its flags, tranches, values and forward returns)
    is checked to come out identical to the recorded run's before either new run, and the A/D run is not repeated.
PRE-STATED EXPECTATION, written knowing the A/D result: H1 null for both. RB and CB catch most of the deep A/D days, but
    add over 300 shallower ones, and the A/D run found shallow days no better than average. H2 and H3 as for A/D: they
    follow what the book holds, not when it bought. H4 weaker than A/D's: the readings are compressed into 0.24-0.42 and
    smoothed over ten sessions.

RESULT (extension) — recorded after the two runs (2026-12-18; `python3 research/etf_breadth_deploy.py compare`, and
`report --trigger rb` / `--trigger cb`).
═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
                       XIRR (× money in)                  C2 median           p C2                Nifty 50 same flows
    A/D < 0.3  (266)   14.85 / 15.01 / 14.83 (2.20-2.22)  14.76 / 14.97 / 14.78  0.36 / 0.41 / 0.36   10.99 % (1.78)
    RB  < 0.42 (492)   15.10 / 15.22 / 15.02 (2.34-2.36)  14.72 / 14.92 / 14.77  0.25 / 0.27 / 0.24   11.17 % (1.87)
    CB  < 0.42 (578)   15.01 / 15.15 / 14.95 (2.31-2.34)  14.72 / 14.92 / 14.78  0.31 / 0.32 / 0.30   11.09 % (1.85)
    (EW / ERC / HRP. The monthly SIP of the same money earns 14.77 / 14.98 / 14.77 % for every trigger.)

H1 TIMING — not supported for either trigger. Each program is 0.17-0.38 points above its shifted calendars' median
    (p 0.24-0.32; Holm across the six programs 1.00).
    C1 reads p 0.001-0.003 (RB) and 0.010-0.014 (CB). It is not the test, and it is not evidence. Random single days
    spread the money evenly, while these triggers buy in runs of up to 25 sessions, so C1's spread is far narrower
    than any clustered calendar's. The synthetic run, whose trigger had no link to prices, put its program at C1's
    other extreme (p 0.9999) for the same reason. C2 keeps the runs and decides, as section 3 set out.
    Event study: tranches bought on these triggers returned 0.7-1.7 points LESS than an average session over the next
    252 sessions (RB −1.36 / −0.69 / −0.88, CB −1.66 / −1.04 / −1.19; p 0.55-0.76), after +0.3-0.7 points at 63
    sessions. Only the first trigger of each selloff: 14.64-14.93 %, mid-distribution (p 0.37-0.65).
H2 OVER NIFTY 50 — not significant. +1.7 to +2.0 %/yr on the daily time-weighted difference (t 0.73-1.01; Holm 1.00).
H3 STYLE — not supported. ERC +0.01 and −0.07 %/yr, HRP −0.16 and −0.26 %/yr against Equal Weight (|t| ≤ 0.27).
H4 DOSE — not supported. Spearman ρ −0.03 to −0.04 (RB) and −0.05 to −0.06 (CB); one-sided p 0.21-0.41; Holm 1.00.
    By bin (EW), only the deepest readings did better than an average session's +17.0 %:
      RB: ≤ 0.36, 88 tranches, +19.8 %; 0.36-0.39, 125, +12.7 %; 0.39-0.42, 233, +15.7 %.
      CB: ≤ 0.36, 150 tranches, +17.7 %; 0.36-0.39, 161, +14.2 %; 0.39-0.42, 212, +14.6 %.
    This is A/D's shape (the deepest band best, the rest at or below an average day), without its significance.
ROBUSTNESS. Every era beat Nifty 50's XIRR on the same flows by 3.2-6.1 points. Without March 2020, the XIRR is
    14.71-14.92 %.

THE HOLDING. Values at END for EW, ERC and HRP:
      · RB: ₹11.55, 11.63 and 11.49 crore on ₹4.92 crore.
      · CB: ₹13.39, 13.50 and 13.35 crore on ₹5.77 crore.
    Section 5's readings are A/D's to the second decimal almost everywhere: every style holds the same book, and
    bought it over the same decade. Effective N is 20.1 / 17.7 / 17.5, effective bets 1.43 / 2.03-2.04, maximum
    drawdown −33.7 / −30.1 / −29.8 % (Covid). The five-factor α of +2.3 to +3.7 %/yr becomes −0.8 to −1.2 %/yr (t −1.0
    to −1.5) once gold and US equity enter. Brinson-Fachler against EW: ERC +1.6 to +1.9 points, HRP −0.7 to −1.2.
    Size is what differs. The largest position now takes 9.4-11.5 days (RB) and 11.0-13.1 days (CB) to sell at 20 %
    of its fund's traded value, against about 5 for A/D.
5.6 differs too. The smoothed oscillators show transfer entropy toward the next day's prices: RB → Nifty 50 +0.0017
    nats (p 0.035-0.065), CB → Nifty 50 +0.0030 (p 0.010-0.015), and both → the holding (p ≤ 0.010). Prices → breadth
    is about 2-4.5 times larger (p 0.005). These readings decide nothing:
      · The shuffled-source null ignores the oscillators' own persistence, so their p-values are likely optimistic.
      · 0.002-0.003 nats is a sliver of the next day's uncertainty.
      · The event study and H1 show no money in it.
    The absorption ratio averaged 0.818-0.819 on trigger sessions against 0.828 on the rest.

AGAINST THE PRE-STATED EXPECTATION: H1 null, H2 and H3 as for A/D, and H4 weaker than A/D's (here null), all as
expected. The 252-session shortfall after these triggers (−0.7 to −1.7 points, not significant) is in the direction
the A/D bins suggested: more shallow days than deep ones.

VERDICT (three triggers). None of Vyapti's three breadth lines is a better time to deploy than any other day. A/D below
0.3, Relative Breadth below 0.42 and Custom Breadth below 0.42 each put their programs within 0.4 points of XIRR of
their own shifted calendars and of a monthly SIP. The year after an oversold reading was, if anything, slightly
worse than average. Only A/D's depth carried a signal. Every program's 4-point lead over Nifty 50 is what the book holds
(gold and US equity), whichever trigger bought it.
"""
from __future__ import annotations

import datetime as dt
import glob
import os
import pickle
import shutil
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "candidates"))
sys.path.insert(0, os.path.dirname(HERE))

import pragyam_panels as pp                       # noqa: E402
import style_blends as sb                         # noqa: E402
from sip_test import IN_USD, SLEEVES              # noqa: E402

VYAPTI_SRC = os.environ.get("VYAPTI_SRC", "/home/user/thebullishvalue/vyapti")
VYAPTI_DATA = os.environ.get("VYAPTI_DATA", "/home/user/vyapti-data")
CACHE = os.path.join(HERE, ".cache", "vyapti")              # the merged archive Vyapti reads (git-ignored)
DATA = os.path.join(HERE, "etf_breadth_data.pkl")
WEIGHTS = os.path.join(HERE, "etf_breadth_weights.pkl")
RUN = os.path.join(HERE, "etf_breadth_run.pkl")

FETCH_START, END = "2005-01-01", pd.Timestamp("2026-12-17")
WIN_START = pd.Timestamp("2016-07-19")
THRESHOLD, AMOUNT, COST_BP = 0.3, 100_000.0, 10.0
# Section 6: each trigger's column in Vyapti's panel, its line, H4's bins (upper edges) and its run file.
TRIGGERS = {"ad": dict(col="AD_Ratio", label="A/D", threshold=THRESHOLD, bins=(0.1, 0.2), run=RUN),
            "rb": dict(col="Relative_Breadth", label="Relative Breadth", threshold=0.42, bins=(0.36, 0.39),
                       run=RUN.replace(".pkl", "_rb.pkl")),
            "cb": dict(col="Custom_Breadth", label="Custom Breadth", threshold=0.42, bins=(0.36, 0.39),
                       run=RUN.replace(".pkl", "_cb.pkl"))}
SELLOFF_GAP = 20
STYLES = ("EW", "ERC", "HRP")
GROUPS = {"Indian broad": ("NIFTY50", "NIFTY500", "MIDCAP50"),
          "Indian sectors": ("BANK", "PSUBANK", "FINSERV", "IT", "FMCG", "AUTO", "PHARMA", "METAL", "ENERGY",
                             "INFRA", "REALTY", "MNC", "CONSUMPTION", "PSE"),
          "Precious metals": ("GOLD", "SILVER_INR"),
          "US equity": ("NDX_INR", "SPX_INR")}
# Each sleeve's funds (sip_test 2b's map from the app's ETF_UNIVERSE; CPSEETF is the nearest fund to the PSE index).
FUNDS = {"NIFTY50": ("NIFTYIETF",), "NIFTY500": ("MONIFTY500",), "MIDCAP50": ("MIDCAPIETF",), "BANK": ("PVTBANIETF",),
         "PSUBANK": ("PSUBNKIETF",), "FINSERV": ("FINIETF",), "IT": ("ITIETF", "TNIDETF"), "FMCG": ("FMCGIETF",),
         "AUTO": ("AUTOIETF",), "PHARMA": ("HEALTHIETF",), "METAL": ("METALIETF",),
         "ENERGY": ("OILIETF", "GROWWPOWER"), "INFRA": ("INFRAIETF",), "REALTY": ("MOREALTY",), "MNC": ("MNC",),
         "CONSUMPTION": ("CONSUMIETF",), "PSE": ("CPSEETF",), "GOLD": ("GOLDIETF",), "SILVER_INR": ("SILVERIETF",),
         "NDX_INR": ("MON100",), "SPX_INR": ("MASPTOP50",)}
FACTOR_INDICES = ("NIFTY 50", "NIFTY 100", "NIFTY 500", "NIFTY SMALLCAP 250", "NIFTY50 VALUE 20", "NIFTY ALPHA 50",
                  "NIFTY QUALITY 30", "NIFTY100 QUALITY 30", "NIFTY TOTAL MARKET")


# ══ DATA ═════════════════════════════════════════════════════════════════════════════════════════════════════════════
def _yahoo(tickers: list, start: str, end: str) -> dict:
    """pragyam_panels.fetch, one ticker at a time (Yahoo refuses threaded batches from here)."""
    import yfinance as yf
    out = {}
    for t in tickers:
        for attempt in range(4):
            raw = yf.download(t, start=start, end=end, auto_adjust=False, progress=False, threads=False)
            if raw is not None and len(raw):
                break
            time.sleep(2 ** attempt)
        if raw is None or not len(raw):
            raise RuntimeError(f"Yahoo returned nothing for {t}")
        if isinstance(raw.columns, pd.MultiIndex):
            raw = raw.xs(t, axis=1, level=1)
        d = pd.DataFrame({k.lower().replace(" ", "_"): pd.to_numeric(raw[k], errors="coerce")
                          for k in ("Open", "High", "Low", "Close", "Adj Close", "Volume")})
        d.index = pd.DatetimeIndex(d.index).tz_localize(None).normalize()
        out[t] = d[~d.index.duplicated(keep="last")].dropna(subset=["close"]).sort_index()
    return out


def _vyapti():
    """Vyapti's modules, reading the vyapti-data archive merged into the one store each of its loaders keeps."""
    root = os.path.join(CACHE, "nse_bhavcopy")
    os.makedirs(root, exist_ok=True)
    for store, holidays in (("sessions_v2", "holidays.txt"), ("indices", "index_holidays.txt")):
        f = os.path.join(root, f"{store}.parquet")
        if not os.path.exists(f):
            shards = sorted(glob.glob(os.path.join(VYAPTI_DATA, "archive", store, "*.parquet")))
            if not shards:
                raise SystemExit(f"no {store} shards under {VYAPTI_DATA}/archive — clone thebullishvalue/vyapti-data")
            df = pd.concat([pd.read_parquet(s) for s in shards], ignore_index=True).drop_duplicates()
            key = ["date", "isin"] if "isin" in df.columns else ["date", "index"]
            df.sort_values(key).reset_index(drop=True).to_parquet(f, index=False)
            shutil.copy(os.path.join(VYAPTI_DATA, "archive", store, "holidays.txt"), os.path.join(root, holidays))
    os.environ["VYAPTI_CACHE"] = CACHE
    sys.path.insert(0, VYAPTI_SRC)
    from breadth import bhavcopy, indicators
    return bhavcopy, indicators


def build() -> None:
    """Everything the study reads, before any return of it is computed: the book, the A/D panel, the factor indices
    and the funds' liquidity."""
    t0 = time.time()
    bhav, ind = _vyapti()
    nothing = (lambda *a, **k: None)                    # read the archive only; never fetch from NSE here
    long = bhav.load_archive((WIN_START - dt.timedelta(days=10)).date(), END.date(), fetch=nothing, workers=1)
    m = bhav.to_matrices(long, shares_only=True)
    panel = ind.compute_panel(m.index, m.returns)
    panel = panel.loc[WIN_START:END]
    idx_long = bhav.load_index_archive((WIN_START - dt.timedelta(days=10)).date(), END.date(), fetch=nothing, workers=1)
    nse_idx = pd.DataFrame({n: bhav.index_series(idx_long, n) for n in FACTOR_INDICES}).loc[:END]

    # Funds: NSE's own volumes for the last 60 sessions; Yahoo's highs and lows for the spread estimate.
    etf = long[~long["isin"].astype(str).str.startswith("INE")].copy()
    etf["date"] = pd.to_datetime(etf["date"])
    syms = sorted({f for v in FUNDS.values() for f in v})
    etf = etf[etf["symbol"].isin(syms) & (etf["date"] > END - pd.Timedelta(days=120))]
    fund_bhav = {s: g.set_index("date")[["close", "volume"]].sort_index() for s, g in etf.groupby("symbol")}
    fund_ohlc = _yahoo([f"{s}.NS" for s in syms], (END - pd.Timedelta(days=150)).strftime("%Y-%m-%d"),
                       (END + pd.Timedelta(days=1)).strftime("%Y-%m-%d"))

    # The book, as research/sip_test.build_index builds it, to END.
    frames = _yahoo(sorted(set(SLEEVES.values()) | {"INR=X"}), FETCH_START, (END + pd.Timedelta(days=1)).strftime("%Y-%m-%d"))
    fx = frames.pop("INR=X")["close"]
    hol = pp.holiday_dates(frames)
    cal = frames["^NSEI"].index[frames["^NSEI"].index <= END]
    closes, ohlc = {}, {}
    for name, t in SLEEVES.items():
        d = pp.clean(t, frames[t], hol)
        jump = d["close"].pct_change().abs().iloc[:20]
        if (jump >= 0.6).any():                          # a placeholder price at the head of the series (^NSEMDCP50)
            d = d.loc[jump[jump >= 0.6].index[-1]:]
        if name in IN_USD:
            f = fx.reindex(d.index).ffill(limit=5)
            d = d[f.notna()].copy()
            for c in ("open", "high", "low", "close"):
                d[c] = d[c] * f[f.notna()]
        closes[name] = d["close"]
        ohlc[name] = d
    px = pd.DataFrame({k: v.reindex(v.index.union(cal)).ffill(limit=5).reindex(cal) for k, v in closes.items()})
    bench = pd.DataFrame({k: frames[t]["close"].reindex(cal) for k, t in (("NIFTY50", "^NSEI"), ("NIFTY500", "^CRSLDX"))})
    pickle.dump(dict(px=px, bench=bench, ad=panel, nse_idx=nse_idx, fund_bhav=fund_bhav, fund_ohlc=fund_ohlc,
                     raw_frames={k: v for k, v in frames.items()}, fx=fx, set_aside=m.set_aside,
                     at=dt.datetime.now().isoformat(timespec="seconds")), open(DATA, "wb"))
    ad = panel["AD_Ratio"]
    print(f"book: {px.shape[1]} sleeves, {len(px)} sessions {px.index[0]:%Y-%m-%d} → {px.index[-1]:%Y-%m-%d}; "
          f"first priced {px.apply(lambda s: s.first_valid_index()).max():%Y-%m-%d}")
    print(f"A/D: {len(ad)} sessions {ad.index[0]:%Y-%m-%d} → {ad.index[-1]:%Y-%m-%d}; below {THRESHOLD}: "
          f"{int((ad < THRESHOLD).sum())}; median companies {int(panel['Total'].median())}")
    print("NSE indices:", {k: f"{v.first_valid_index():%Y-%m-%d}" for k, v in nse_idx.items()})
    print("funds on the bhavcopy:", {k: len(v) for k, v in fund_bhav.items()})
    print(f"built in {time.time() - t0:.0f}s → {DATA}")


# ══ WEIGHTS — every style, every session of the window ═══════════════════════════════════════════════════════════════
_SNAPS: list = []


def _weights_at(i: int) -> dict:
    hist = _SNAPS[max(0, i - (sb.PANEL - 1)): i + 1]
    return {k: sb.cut(sb.raw(hist, sb.METHOD[k]).sort_values(ascending=False, kind="stable"), None) for k in STYLES}


def weights() -> None:
    """Each style's curated book at the close of every session of the window (C1, C2 and the event study draw from
    these; the program reads the trigger sessions')."""
    import multiprocessing as mp
    global _SNAPS
    D = pickle.load(open(DATA, "rb"))
    px = D["px"]
    cols = np.array(px.columns)
    _SNAPS = [(t, pd.DataFrame({"symbol": cols, "price": px.loc[t].to_numpy()})) for t in px.index]
    days = [i for i, t in enumerate(px.index) if WIN_START <= t < END]
    t0 = time.time()
    with mp.get_context("fork").Pool(os.cpu_count()) as pool:
        out = pool.map(_weights_at, days, chunksize=16)
    W = {k: pd.DataFrame({px.index[i]: o[k] for i, o in zip(days, out)}).T.reindex(columns=cols).fillna(0.0)
         for k in STYLES}
    pickle.dump(dict(W=W, at=dt.datetime.now().isoformat(timespec="seconds")), open(WEIGHTS, "wb"))
    print(f"weights: {len(days)} sessions × {len(STYLES)} styles in {time.time() - t0:.0f}s; "
          + " · ".join(f"{k} names/day {float((v > 0).sum(axis=1).mean()):.1f} max {float(v.max().max()):.3f}"
                       for k, v in W.items()))


# ══ ENGINE ═══════════════════════════════════════════════════════════════════════════════════════════════════════════
HORIZONS = (21, 63, 126, 252, 504)
N_RANDOM, N_BOOT, NW_LAG, BLOCK = 10_000, 5_000, 10, 63
ERAS = (("2016-19", "2016-01-01", "2020-01-01"), ("2020-22", "2020-01-01", "2023-01-01"),
        ("2023-26", "2023-01-01", "2027-01-01"))
SEED = 20261218


def synthetic(D: dict, seed: int = 7) -> dict:
    """The same shapes with invented prices, A/D and indices: for exercising the code before the one real run."""
    rng = np.random.default_rng(seed)
    D = dict(D)
    px = D["px"]
    r = rng.normal(0.0003, 0.012, px.shape) + rng.normal(0, 0.008, (len(px), 1))
    D["px"] = pd.DataFrame(100 * np.exp(np.cumsum(r, 0)), index=px.index, columns=px.columns).where(px.notna())
    D["bench"] = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.011, D["bench"].shape), 0)),
                              index=D["bench"].index, columns=D["bench"].columns)
    ad = D["ad"].copy()
    ad["AD_Ratio"] = np.exp(rng.normal(-0.05, 0.9, len(ad)))
    # Smoothed oscillators with Vyapti's shape: an AR(1) around 0.47, so about a fifth of sessions sit below 0.42.
    e = np.zeros(len(ad))
    for i in range(1, len(ad)):
        e[i] = 0.93 * e[i - 1] + rng.normal(0, 0.022)
    cb = pd.Series(0.47 + e, index=ad.index)
    ad["Custom_Breadth"] = cb
    ad["Relative_Breadth"] = (cb + sum(cb.rolling(n, min_periods=1).mean() for n in (2, 3, 5, 8, 13, 21)) / 6) / 2
    D["ad"] = ad
    ni = D["nse_idx"]
    D["nse_idx"] = pd.DataFrame(1000 * np.exp(np.cumsum(rng.normal(0.0003, 0.011, ni.shape), 0)),
                                index=ni.index, columns=ni.columns).where(ni.notna())
    return D


def xirr(tau: np.ndarray, flows: np.ndarray) -> float:
    """Annual IRR of `flows` at times `tau` (years)."""
    from scipy.optimize import brentq
    f = lambda x: float(np.sum(flows * (1.0 + x) ** (-tau)))          # noqa: E731
    try:
        return brentq(f, -0.95, 5.0, xtol=1e-10)
    except ValueError:
        return np.nan


def holm(p: dict) -> dict:
    keys = sorted(p, key=lambda k: p[k])
    m, out, run = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * p[k]))
        out[k] = run
    return out


class Setup:
    """The window's sessions, where each curates and buys, and every style's tranche for every session."""

    def __init__(self, D: dict, W: dict, trigger: str = "ad"):
        px = D["px"].loc[:END]
        self.cal = px.index
        self.px_buy = px
        self.P = px.ffill().to_numpy(dtype=float)                       # valuation: last known price
        self.sleeves = list(px.columns)
        # The trigger's reading (A/D, Relative or Custom Breadth); `ad` keeps its name from the A/D study.
        self.trigger = trigger
        self.threshold = TRIGGERS[trigger]["threshold"]
        ad = D["ad"][TRIGGERS[trigger]["col"]]
        self.series = ad
        sess = ad.index[(ad.index >= WIN_START) & (ad.index < END)]
        ci = self.cal.searchsorted(sess, side="right") - 1
        bi = self.cal.searchsorted(sess, side="right")
        keep = (ci >= 0) & (bi < len(self.cal))
        self.sess, self.ci, self.bi = sess[keep], ci[keep], bi[keep]
        self.ad = ad.reindex(self.sess).to_numpy(dtype=float)
        self.flags = np.nan_to_num(self.ad, nan=np.inf) < self.threshold          # no reading yet: no trigger
        self.n = len(self.sess)
        self.T = len(self.cal)
        self.end_i = self.T - 1
        self.tau_buy = np.array([(self.cal[b] - WIN_START).days / 365.25 for b in self.bi])
        self.tau_end = (self.cal[self.end_i] - WIN_START).days / 365.25
        bench = D["bench"].reindex(self.cal).ffill()
        self.B = {k: bench[k].to_numpy(dtype=float) for k in bench.columns}
        net = AMOUNT * (1.0 - COST_BP / 1e4)
        self.U, self.Wt = {}, {}
        for k in STYLES:
            w = W[k].reindex(self.cal[self.ci]).to_numpy(dtype=float)
            pb = px.to_numpy(dtype=float)[self.bi]
            w = np.where(np.isfinite(pb) & (pb > 0), np.nan_to_num(w), 0.0)
            if not (w.sum(axis=1) > 0).all():
                raise ValueError(f"{k}: a session of the window has no weights")
            w = w / w.sum(axis=1, keepdims=True)
            self.Wt[k] = w
            self.U[k] = np.where(w > 0, net * w / np.where(pb > 0, pb, 1.0), 0.0)
        self.UB = {k: net / v[self.bi] for k, v in self.B.items()}       # the same flows into an index
        self.G = {k: self.U[k] @ np.nan_to_num(self.P[self.end_i]) for k in STYLES}   # each tranche's value at END
        self.GB = {k: self.UB[k] * v[self.end_i] for k, v in self.B.items()}
        self.R = {k: self._fwd(k) for k in STYLES}
        # Selloffs: a trigger more than SELLOFF_GAP sessions after the previous one starts a new one.
        pos = np.flatnonzero(self.flags)
        self.episode = np.full(self.n, -1)
        self.episode[pos] = np.cumsum(np.diff(np.r_[-10 ** 6, pos]) > SELLOFF_GAP) - 1

    def _fwd(self, k: str) -> np.ndarray:
        out = np.full((self.n, len(HORIZONS)), np.nan)
        base = np.nansum(self.U[k] * self.P[self.bi], axis=1)
        for j, h in enumerate(HORIZONS):
            ok = self.bi + h <= self.end_i
            out[ok, j] = np.nansum(self.U[k][ok] * self.P[self.bi[ok] + h], axis=1) / base[ok] - 1.0
        return out

    # programs ──────────────────────────────────────────────────────────────────────────────────────────────────────
    def program_xirr(self, mask: np.ndarray, G: np.ndarray, amount: float = AMOUNT) -> float:
        idx = np.flatnonzero(mask)
        if not len(idx):
            return np.nan
        scale = amount / AMOUNT
        tau = np.r_[self.tau_buy[idx], self.tau_end]
        flows = np.r_[-np.full(len(idx), amount), scale * G[idx].sum()]
        return xirr(tau, flows)

    def path(self, U: np.ndarray, mask: np.ndarray, P: np.ndarray, scale: float = 1.0) -> pd.DataFrame:
        """Holding value, money in and the time-weighted return of a program, session by session."""
        idx = np.flatnonzero(mask)
        U = U.reshape(len(U), -1)
        P = P.reshape(len(P), -1)
        add = np.zeros((self.T, U.shape[1]))
        np.add.at(add, self.bi[idx], scale * U[idx])
        cum = add.cumsum(axis=0)
        v_post = np.nansum(cum * P, axis=1)
        nbuy = np.bincount(self.bi[idx], minlength=self.T).astype(float)
        flow = scale * AMOUNT * nbuy
        prev = np.r_[np.nan, v_post[:-1]]
        r = np.where(prev > 0, (v_post - flow) / np.where(prev > 0, prev, 1.0) - 1.0, np.nan)
        df = pd.DataFrame({"value": v_post, "invested": flow.cumsum(), "ret": r}, index=self.cal)
        first = self.cal[self.bi[idx].min()]
        df = df.loc[first:]
        df.loc[first, "ret"] = np.nan
        df["twr"] = (1.0 + df["ret"].fillna(0.0)).cumprod()
        return df

    def holding(self, k: str, mask: np.ndarray, scale: float = 1.0) -> dict:
        idx = np.flatnonzero(mask)
        units = scale * self.U[k][idx].sum(axis=0)
        cost = scale * (self.Wt[k][idx] * AMOUNT * (1.0 - COST_BP / 1e4)).sum(axis=0)
        value = units * self.P[self.end_i]
        # Nifty 50 bought with each sleeve's own flows (5.3's hit rate against the index).
        bunits = (self.Wt[k][idx] * AMOUNT * (1.0 - COST_BP / 1e4) / self.B["NIFTY50"][self.bi[idx]][:, None]).sum(axis=0)
        bval = scale * bunits * self.B["NIFTY50"][self.end_i]
        s = pd.Index(self.sleeves)
        return dict(units=pd.Series(units, s), cost=pd.Series(cost, s), value=pd.Series(value, s),
                    weight=pd.Series(value / value.sum(), s), bench_value=pd.Series(bval, s))


def stationary_indices(n: int, block: int, rng) -> np.ndarray:
    """One stationary-bootstrap resample (Politis-Romano): circular blocks of geometric length, mean `block`."""
    out = np.empty(n, dtype=int)
    i = 0
    while i < n:
        start = rng.integers(n)
        length = min(rng.geometric(1.0 / block), n - i)
        out[i:i + length] = (start + np.arange(length)) % n
        i += length
    return out


def newey_west_t(d: np.ndarray, lag: int = NW_LAG) -> tuple:
    import statsmodels.api as sm
    d = d[np.isfinite(d)]
    fit = sm.OLS(d, np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": lag})
    return float(fit.params[0]), float(fit.tvalues[0]), float(fit.pvalues[0])


def episodes_first(flags: np.ndarray) -> np.ndarray:
    pos = np.flatnonzero(flags)
    first = np.zeros_like(flags)
    if len(pos):
        first[pos[np.diff(np.r_[-10 ** 6, pos]) > SELLOFF_GAP]] = True
    return first


def tests(S: Setup) -> dict:
    """H1-H4, the controls and the robustness readings."""
    rng = np.random.default_rng(SEED)
    n, flags = S.n, S.flags
    out = dict(n_sessions=n, n_triggers=int(flags.sum()), n_selloffs=int(S.episode.max() + 1))
    invested = AMOUNT * flags.sum()
    once = episodes_first(flags)
    # C4: the last session of each month, buying on the first session of the next.
    month = pd.Series(S.sess).dt.to_period("M").to_numpy()
    sip = np.r_[month[1:] != month[:-1], False]
    sip &= S.sess < pd.Timestamp("2026-12-01")
    sip_amount = invested / sip.sum()
    # C1's draws and C2's shifts, shared by every style.
    draws = [np.isin(np.arange(n), rng.choice(n, size=int(flags.sum()), replace=False)) for _ in range(N_RANDOM)]
    shifts = [np.roll(flags, k) for k in range(1, n)]
    boot = [stationary_indices(n, BLOCK, rng) for _ in range(N_BOOT)]
    res, p_xirr, p_252, p_h2, p_h4 = {}, {}, {}, {}, {}
    for k in STYLES:
        G = S.G[k]
        r = dict(xirr=S.program_xirr(flags, G), terminal=float(G[flags].sum()), invested=invested)
        r["multiple"] = r["terminal"] / invested
        r["c1"] = np.array([S.program_xirr(m, G) for m in draws])
        r["c2"] = np.array([S.program_xirr(m, G) for m in shifts])
        r["p_c1"] = float((1 + np.sum(r["c1"] >= r["xirr"])) / (1 + len(r["c1"])))
        r["p_c2"] = float((1 + np.sum(r["c2"] >= r["xirr"])) / (1 + len(r["c2"])))
        r["c3"] = {b: S.program_xirr(flags, S.GB[b]) for b in S.B}
        r["c3_multiple"] = {b: float(S.GB[b][flags].sum() / invested) for b in S.B}
        r["c4"] = S.program_xirr(sip, G, amount=sip_amount)
        r["c4_multiple"] = float(G[sip].sum() * sip_amount / AMOUNT / invested)
        r["once"] = dict(xirr=S.program_xirr(once, G), n=int(once.sum()),
                         c2=np.array([S.program_xirr(episodes_first(m), G) for m in shifts]))
        r["once"]["p_c2"] = float((1 + np.sum(r["once"]["c2"] >= r["once"]["xirr"])) / (1 + len(r["once"]["c2"])))
        # Event study.
        R = S.R[k]
        ev = {}
        for j, h in enumerate(HORIZONS):
            x = R[:, j]
            ok = np.isfinite(x)
            trig, allm = float(np.mean(x[ok & flags])), float(np.mean(x[ok]))
            sh = np.array([np.mean(x[ok & m]) for m in shifts])
            x0 = np.where(ok, x, 0.0)
            bdiff = np.empty(N_BOOT)
            for b, ix in enumerate(boot):
                okb, fb, xb = ok[ix], flags[ix], x0[ix]
                tb = okb & fb
                bdiff[b] = (xb[tb].mean() if tb.any() else np.nan) - xb[okb].mean()
            ev[h] = dict(n=int((ok & flags).sum()), trig=trig, all=allm, diff=trig - allm,
                         p_c2=float((1 + np.sum(sh >= trig)) / (1 + len(sh))), ci=tuple(np.nanpercentile(bdiff, [2.5, 97.5])),
                         hit=float(np.mean(x[ok & flags] > 0)), hit_all=float(np.mean(x[ok] > 0)))
        r["event"] = ev
        # H4: dose.
        from scipy.stats import spearmanr
        j252 = HORIZONS.index(252)
        okd = flags & np.isfinite(R[:, j252])
        a, y, e = S.ad[okd], R[okd, j252], S.episode[okd]
        rho = float(spearmanr(a, y).statistic)
        eps = np.unique(e)
        bs = []
        for _ in range(N_BOOT):
            pick = rng.choice(eps, size=len(eps), replace=True)
            ix = np.concatenate([np.flatnonzero(e == q) for q in pick])
            bs.append(spearmanr(a[ix], y[ix]).statistic)
        bs = np.array(bs, dtype=float)
        b1, b2 = TRIGGERS[S.trigger]["bins"]
        bins = {f"≤ {b1:g}": a <= b1, f"{b1:g}-{b2:g}": (a > b1) & (a <= b2), f"{b2:g}-{S.threshold:g}": (a > b2) & (a < S.threshold)}
        r["dose"] = dict(rho=rho, ci90_upper=float(np.nanpercentile(bs, 95)), ci=tuple(np.nanpercentile(bs, [2.5, 97.5])),
                         p=float(np.nanmean(bs >= 0)), n=int(okd.sum()), selloffs=int(len(eps)),
                         bins={b: (int(m.sum()), float(np.mean(y[m])) if m.any() else np.nan) for b, m in bins.items()})
        # H2 over Nifty 50 (and Nifty 500 beside it): daily TWR differences.
        own = S.path(S.U[k], flags, S.P)
        r["path"] = own
        r["h2"] = {}
        for b in S.B:
            other = S.path(S.UB[b], flags, S.B[b])
            d = (own["ret"] - other["ret"]).to_numpy()
            mu, t, p = newey_west_t(d)
            r["h2"][b] = dict(mean_ann=mu * 252, t=t, p=p)
            r.setdefault("bench_path", {})[b] = other
        # Robustness.
        r["eras"] = {}
        for name, a0, a1 in ERAS:
            m = (S.sess >= pd.Timestamp(a0)) & (S.sess < pd.Timestamp(a1))
            x = R[:, j252]
            ok = np.isfinite(x)
            r["eras"][name] = dict(n=int((flags & m).sum()), xirr=S.program_xirr(flags & m, G),
                                   n50=S.program_xirr(flags & m, S.GB["NIFTY50"]),
                                   r252=float(np.nanmean(x[ok & flags & m])) if (ok & flags & m).any() else np.nan,
                                   r252_all=float(np.nanmean(x[ok & m])) if (ok & m).any() else np.nan)
        covid = (S.sess >= pd.Timestamp("2020-03-01")) & (S.sess < pd.Timestamp("2020-04-01"))
        r["ex_mar2020"] = dict(n=int((flags & ~covid).sum()), xirr=S.program_xirr(flags & ~covid, G),
                               n50=S.program_xirr(flags & ~covid, S.GB["NIFTY50"]))
        res[k] = r
        p_xirr[k], p_252[k], p_h2[k], p_h4[k] = r["p_c2"], ev[252]["p_c2"], r["h2"]["NIFTY50"]["p"], r["dose"]["p"]
    # H3: ERC and HRP against Equal Weight on the same flows.
    h3 = {}
    for k in ("ERC", "HRP"):
        d = (res[k]["path"]["ret"] - res["EW"]["path"]["ret"]).to_numpy()
        mu, t, p = newey_west_t(d)
        h3[k] = dict(mean_ann=mu * 252, t=t, p=p, xirr_gap=res[k]["xirr"] - res["EW"]["xirr"])
    out.update(styles=res, h3=h3, holm=dict(h1_xirr=holm(p_xirr), h1_252=holm(p_252), h2=holm(p_h2),
                                            h3=holm({k: v["p"] for k, v in h3.items()}), h4=holm(p_h4)),
               sip=dict(n=int(sip.sum()), amount=float(sip_amount)), once_n=int(once.sum()))
    return out


# ══ THE HOLDING — section 5 ══════════════════════════════════════════════════════════════════════════════════════════
def group_of(s: str) -> str:
    return next(g for g, m in GROUPS.items() if s in m)


def _entropy(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def geometry(w: pd.Series, ivol: pd.Series) -> dict:
    """5.1 — weight geometry and concentration."""
    w = w[w > 0] / w[w > 0].sum()
    n = len(w)
    x = np.sort(w.to_numpy())
    hhi = float((x ** 2).sum())
    H = _entropy(x)
    gini = float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))
    lorenz = np.r_[0.0, np.cumsum(x)]
    iv = ivol.reindex(w.index).fillna(0.0)
    iv = iv / iv.sum()
    kl_u = float((w * np.log(w * n)).sum())
    kl_iv = float((w * np.log(w / iv.clip(lower=1e-12))).sum())
    groups = pd.Series({s: group_of(s) for s in w.index})
    Wg = w.groupby(groups).sum()
    Ng = groups.value_counts()
    between = float(sum(Wg[g] * np.log(Wg[g] / (Ng[g] / n)) for g in Wg.index if Wg[g] > 0))
    within = 0.0
    for g in Wg.index:
        wi = w[groups == g] / Wg[g]
        within += float(Wg[g] * (wi * np.log(wi * len(wi))).sum())
    desc = np.sort(x)[::-1]
    return dict(n=n, hhi=hhi, eff_n=1 / hhi, entropy=H, efficiency=H / np.log(n), entropy_eff_n=float(np.exp(H)),
                gini=gini, lorenz=lorenz.tolist(), kl_uniform=kl_u, kl_invvol=kl_iv, theil=kl_u,
                theil_between=between, theil_within=within, top1=float(desc[:1].sum()), top3=float(desc[:3].sum()),
                top5=float(desc[:5].sum()), bottom_half=float(np.sort(x)[: n // 2].sum()),
                group_weight=Wg.to_dict())


def _lw_cov(rets: pd.DataFrame, periods: int) -> pd.DataFrame:
    from sklearn.covariance import LedoitWolf
    X = rets.dropna()
    c = LedoitWolf().fit(X.to_numpy()).covariance_ * periods
    return pd.DataFrame(c, index=X.columns, columns=X.columns)


def risk(w: pd.Series, cov: pd.DataFrame, weekly: pd.DataFrame) -> dict:
    """5.2 — volatility, covariance and diversification (on an annualised covariance)."""
    w = w.reindex(cov.index).fillna(0.0)
    wv = w.to_numpy()
    C = cov.to_numpy()
    sd = np.sqrt(np.diag(C))
    vol = float(np.sqrt(wv @ C @ wv))
    mctr = C @ wv / vol
    ctr = wv * mctr
    pct = ctr / vol
    pos = np.clip(pct, 0, None)
    pos = pos / pos.sum()
    lam, E = np.linalg.eigh(C)
    lam, E = lam[::-1], E[:, ::-1]
    b = E.T @ wv
    share = b ** 2 * lam / vol ** 2
    share = share / share.sum()
    k = int(np.ceil(len(lam) / 5))
    corr = C / np.outer(sd, sd)
    off = ~np.eye(len(C), dtype=bool)
    port = weekly.reindex(columns=cov.index).fillna(0.0) @ wv
    def avg_corr(mask):
        sub = weekly.loc[mask].reindex(columns=cov.index)
        cc = sub.corr().to_numpy()
        ww = np.outer(wv, wv)
        return float(np.nanmean(cc[off])), float(np.nansum(cc[off] * ww[off]) / ww[off].sum())
    allc, upc, dnc = avg_corr(port.index == port.index), avg_corr(port > 0), avg_corr(port < 0)
    return dict(vol=vol, div_ratio=float(wv @ sd / vol),
                mctr=pd.Series(mctr, cov.index), ctr=pd.Series(ctr, cov.index), pct_ctr=pd.Series(pct, cov.index),
                negative_ctr=int((pct < 0).sum()), risk_eff_n=float(1 / (pct ** 2).sum()),
                risk_entropy_eff_n=float(np.exp(_entropy(pos))), enb=float(np.exp(_entropy(share))),
                pc_share=share[:5].tolist(), absorption=float(lam[:k].sum() / lam.sum()), k=k,
                corr_all=allc, corr_up=upc, corr_down=dnc, corr_dispersion=float(np.std(corr[off], ddof=1)),
                corr_mean_shrunk=float(np.mean(corr[off])))


def absorption_path(daily: pd.DataFrame, window: int = 252) -> pd.Series:
    X = daily.to_numpy()
    out = np.full(len(X), np.nan)
    for t in range(window, len(X) + 1):
        sub = X[t - window:t]
        sub = sub[:, np.isfinite(sub).all(axis=0)]
        if sub.shape[1] < 10:
            continue
        lam = np.linalg.eigvalsh(np.cov(sub, rowvar=False))[::-1]
        out[t - 1] = lam[: int(np.ceil(len(lam) / 5))].sum() / lam.sum()
    return pd.Series(out, index=daily.index)


def cross_section(h: dict, pct_ctr: pd.Series, ew: dict, n50_return: float) -> dict:
    """5.3 — the sleeves' returns on their own cost, and Brinson-Fachler against Equal Weight's holding."""
    from scipy.stats import kurtosis, skew, spearmanr
    held = h["cost"] > 0
    R = (h["value"][held] / h["cost"][held] - 1.0)
    Rb = (h["bench_value"][held] / h["cost"][held] - 1.0)
    cost_share = h["cost"][held] / h["cost"][held].sum()
    win, lose = R[R > 0], R[R < 0]
    omega = lambda tau: float(np.clip(R - tau, 0, None).sum() / max(np.clip(tau - R, 0, None).sum(), 1e-12))  # noqa: E731
    contrib = (h["value"][held] - h["cost"][held]) / h["cost"][held].sum()
    # Brinson-Fachler on cost: the groups' cost shares and returns on cost, this holding against Equal Weight's.
    def by_group(x):
        g = pd.Series({s: group_of(s) for s in x["cost"].index})
        c, v = x["cost"].groupby(g).sum(), x["value"].groupby(g).sum()
        return c / c.sum(), v / c.where(c > 0) - 1.0
    wp, rp = by_group(h)
    wb, rb = by_group(ew)
    Rb_tot = float((wb * rb.fillna(0)).sum())
    bf = pd.DataFrame({"w_p": wp, "w_b": wb, "r_p": rp, "r_b": rb})
    bf["allocation"] = (bf.w_p - bf.w_b) * (bf.r_b.fillna(0) - Rb_tot)
    bf["selection"] = bf.w_b * (bf.r_p.fillna(0) - bf.r_b.fillna(0))
    bf["interaction"] = (bf.w_p - bf.w_b) * (bf.r_p.fillna(0) - bf.r_b.fillna(0))
    total_p = float(h["value"].sum() / h["cost"].sum() - 1)
    return dict(ret=R, mean=float(R.mean()), median=float(R.median()), std=float(R.std(ddof=1)), min=float(R.min()),
                max=float(R.max()), argmin=R.idxmin(), argmax=R.idxmax(), skew=float(skew(R, bias=False)),
                exkurt=float(kurtosis(R, bias=False)),
                rho_cost=float(spearmanr(cost_share, R).statistic), rho_end=float(spearmanr(h["weight"][held], R).statistic),
                hit_pos=float((R > 0).mean()), hit_n50=float((R > Rb).mean()),
                payoff=float(win.mean() / abs(lose.mean())) if len(lose) and len(win) else np.inf,
                omega0=omega(0.0), omega_n50=omega(n50_return), contrib=contrib, total=total_p,
                rho_contrib_risk=float(spearmanr(contrib, pct_ctr.reindex(contrib.index)).statistic),
                bf=bf, bf_total=float(bf[["allocation", "selection", "interaction"]].sum().sum()),
                bf_gap=total_p - float(ew["value"].sum() / ew["cost"].sum() - 1))


def tails(path: pd.DataFrame, w: pd.Series, daily: pd.DataFrame, n50: pd.Series) -> dict:
    """5.4 — tail risk, asymmetry and drawdown."""
    from scipy.stats import kurtosis, norm, skew
    r = path["ret"].dropna()
    mu, sd, S, K = r.mean(), r.std(ddof=1), skew(r), kurtosis(r)
    out = {}
    for q in (0.95, 0.99):
        z = norm.ppf(1 - q)
        zcf = z + (z ** 2 - 1) * S / 6 + (z ** 3 - 3 * z) * K / 24 - (2 * z ** 3 - 5 * z) * S ** 2 / 36
        hv = -np.quantile(r, 1 - q)
        out[q] = dict(var_hist=float(hv), var_norm=float(-(mu + z * sd)), var_cf=float(-(mu + zcf * sd)),
                      cvar=float(-r[r <= -hv].mean()))
    # Component CVaR: END weights on the sleeves' daily returns over the window.
    X = daily.reindex(columns=w.index).fillna(0.0)
    rp = X @ w
    comp = {}
    for q in (0.95, 0.99):
        tail = rp <= rp.quantile(1 - q)
        comp[q] = -(X[tail].mean() * w)
    twr = path["twr"]
    dd = twr / twr.cummax() - 1
    trough = dd.idxmin()
    peak = twr.loc[:trough].idxmax()
    after = twr.loc[trough:]
    rec = after.index[after >= twr.loc[peak]]
    cal = twr.index
    wk = (1 + r).resample("W-FRI").prod() - 1
    mk = (1 + n50.pct_change().reindex(r.index)).resample("W-FRI").prod() - 1
    wk, mk = wk.align(mk, join="inner")
    down = mk < 0
    beta_dn = float(np.cov(wk[down], mk[down])[0, 1] / np.var(mk[down], ddof=1))
    beta = float(np.cov(wk, mk)[0, 1] / np.var(mk, ddof=1))
    mo = (1 + r).resample("ME").prod() - 1
    mm = (1 + n50.pct_change().reindex(r.index)).resample("ME").prod() - 1
    mo, mm = mo.align(mm, join="inner")
    gm = lambda x: float(np.prod(1 + x) ** (1 / len(x)) - 1)                 # noqa: E731
    up, dn = mm > 0, mm < 0
    ltd = {q: float(((wk <= wk.quantile(q)) & (mk <= mk.quantile(q))).sum() / max((mk <= mk.quantile(q)).sum(), 1))
           for q in (0.10, 0.05)}
    return dict(var=out, skew=float(S), exkurt=float(K), ccvar={q: c for q, c in comp.items()},
                cvar_static={q: float(c.sum()) for q, c in comp.items()},
                ulcer=float(np.sqrt(np.mean((100 * dd) ** 2))), pain=float(np.mean(np.abs(100 * dd))),
                mdd=float(dd.min()), peak=peak, trough=trough, recovered=rec[0] if len(rec) else None,
                to_trough=int(cal.get_loc(trough) - cal.get_loc(peak)),
                to_recover=int(cal.get_loc(rec[0]) - cal.get_loc(trough)) if len(rec) else None,
                beta=beta, beta_down=beta_dn, up_capture=gm(mo[up]) / gm(mm[up]), down_capture=gm(mo[dn]) / gm(mm[dn]),
                ltd=ltd, dd=dd)


def network(corr: pd.DataFrame, w: pd.Series) -> dict:
    """5.5 — MST, HRP's tree, centrality and persistent homology on d = √(2(1 − ρ))."""
    import networkx as nx
    from ripser import ripser
    from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
    from scipy.sparse.csgraph import minimum_spanning_tree
    from scipy.spatial.distance import squareform
    from sklearn.metrics import silhouette_score
    names = list(corr.index)
    rho = corr.to_numpy()
    d = np.sqrt(np.clip(2 * (1 - rho), 0, None))
    np.fill_diagonal(d, 0.0)
    mst = minimum_spanning_tree(d).toarray()
    edges = sorted(((names[i], names[j], float(mst[i, j])) for i, j in zip(*np.nonzero(mst))), key=lambda e: e[2])
    Gm = nx.Graph()
    Gm.add_weighted_edges_from(edges)
    deg = dict(Gm.degree())
    btw = nx.betweenness_centrality(Gm, weight="weight")
    A = np.abs(rho).copy()
    np.fill_diagonal(A, 0.0)
    lam, V = np.linalg.eigh(A)
    ev = np.abs(V[:, -1])
    ev = pd.Series(ev / ev.sum(), names)
    Z = linkage(squareform(d, checks=False), method="single")
    order = [names[i] for i in leaves_list(Z)]
    best = (None, -1.0)
    for kk in range(2, min(9, len(names))):
        lab = fcluster(Z, kk, criterion="maxclust")
        if len(set(lab)) < 2:
            continue
        s = silhouette_score(d, lab, metric="precomputed")
        if s > best[1]:
            best = (lab, s)
    lab = pd.Series(best[0] if best[0] is not None else np.ones(len(names), dtype=int), names)
    ww = w.reindex(names).fillna(0.0)
    clusters = {int(c): dict(members=list(lab.index[lab == c]), weight=float(ww[lab == c].sum())) for c in sorted(set(lab))}
    cw = np.array([v["weight"] for v in clusters.values()])
    dgm = ripser(d, distance_matrix=True, maxdim=1)["dgms"]
    h0 = dgm[0][np.isfinite(dgm[0][:, 1])]
    h1 = dgm[1]
    grid = np.quantile(d[np.triu_indices_from(d, 1)], [0.1, 0.25, 0.5, 0.75])
    betti = [(float(e), int(1 + ((h0[:, 1] > e)).sum()), int(((h1[:, 0] <= e) & (h1[:, 1] > e)).sum())) for e in grid]
    return dict(mst=edges, mst_length=float(sum(e[2] for e in edges)), degree=deg,
                hubs=sorted(deg, key=deg.get, reverse=True)[:3], betweenness=pd.Series(btw).reindex(names).fillna(0.0),
                eigen=ev, w_eigen=float((ww * ev).sum()), w_btw=float((ww * pd.Series(btw).reindex(names).fillna(0)).sum()),
                ew_eigen=float(ev.mean()), ew_btw=float(pd.Series(btw).reindex(names).fillna(0).mean()),
                order=order, clusters=clusters, silhouette=float(best[1]),
                cluster_hhi=float((cw ** 2).sum()), h0=h0.tolist(), h1=h1.tolist(), betti=betti,
                h1_count=int(len(h1)), h1_max=float((h1[:, 1] - h1[:, 0]).max()) if len(h1) else 0.0)


def _bins(x: np.ndarray, b: int) -> np.ndarray:
    q = np.quantile(x, np.linspace(0, 1, b + 1)[1:-1])
    return np.searchsorted(q, x, side="right")


def mutual_info(x: np.ndarray, y: np.ndarray, b: int = 5) -> float:
    """Quantile-binned mutual information (nats), Miller-Madow corrected."""
    bx, by = _bins(x, b), _bins(y, b)
    n = len(x)
    j = np.bincount(bx * b + by, minlength=b * b) / n
    px, py = j.reshape(b, b).sum(1), j.reshape(b, b).sum(0)
    h = lambda p: -(p[p > 0] * np.log(p[p > 0])).sum()                           # noqa: E731
    mm = lambda p: (np.count_nonzero(p) - 1) / (2 * n)                           # noqa: E731
    return float((h(px) + mm(px)) + (h(py) + mm(py)) - (h(j) + mm(j)))


def transfer_entropy(x: np.ndarray, y: np.ndarray, b: int = 3) -> float:
    """TE x → y (nats): what x's last value adds to y's own last value about y's next."""
    bx, by = _bins(x, b), _bins(y, b)
    yn, yp, xp = by[1:], by[:-1], bx[:-1]
    n = len(yn)
    c3 = np.bincount((yn * b + yp) * b + xp, minlength=b ** 3).reshape(b, b, b) / n
    c_ypxp = c3.sum(0)
    c_ynyp = c3.sum(2)
    c_yp = c3.sum((0, 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = c3 * np.log((c3 * c_yp[None, :, None]) / (c_ynyp[:, :, None] * c_ypxp[None, :, :]))
    return float(np.nansum(t))


def info_sleeves(weekly: pd.DataFrame, daily: pd.DataFrame, rng) -> dict:
    """5.6 between the sleeves (the same for every style): mutual information and transfer entropy."""
    out = {}
    names = list(weekly.columns)
    W = weekly.dropna()
    mi = pd.DataFrame(0.0, names, names)
    gauss = pd.DataFrame(0.0, names, names)
    for i, p in enumerate(names):
        for q in names[i + 1:]:
            m = mutual_info(W[p].to_numpy(), W[q].to_numpy())
            r = np.corrcoef(W[p], W[q])[0, 1]
            mi.loc[p, q] = mi.loc[q, p] = m
            gauss.loc[p, q] = gauss.loc[q, p] = -0.5 * np.log(1 - r ** 2)
    off = ~np.eye(len(names), dtype=bool)
    out.update(mi=mi, mi_mean=float(mi.to_numpy()[off].mean()), mi_gauss_mean=float(gauss.to_numpy()[off].mean()),
               mi_excess=(mi - gauss))
    # Transfer entropy between sleeves, daily, with shuffled-source surrogates.
    Dd = daily.dropna()
    te = pd.DataFrame(0.0, names, names)
    sig = pd.DataFrame(False, names, names)
    for p in names:
        xp = Dd[p].to_numpy()
        sur = [rng.permutation(xp) for _ in range(200)]
        for q in names:
            if p == q:
                continue
            y = Dd[q].to_numpy()
            t = transfer_entropy(xp, y)
            s = np.array([transfer_entropy(z, y) for z in sur])
            te.loc[p, q] = t - s.mean()
            sig.loc[p, q] = bool((1 + (s >= t).sum()) / 201 < 0.05)
    out.update(te=te, te_sig=sig, te_net=(te.sum(axis=1) - te.sum(axis=0)).sort_values(ascending=False),
               te_sig_count=int(sig.to_numpy().sum()), hurst_sleeves=pd.Series({c: hurst_dfa(Dd[c].to_numpy()) for c in names}))
    return out


def info_holding(hold_w: pd.Series, hold_d: pd.Series, n50_w: pd.Series, n50_d: pd.Series, ad: pd.Series, rng) -> dict:
    """5.6 for the holding: its mutual information with Nifty 50, A/D's transfer entropy, variance ratios, Hurst."""
    def mi_test(x, y):
        x, y = np.asarray(x), np.asarray(y)
        mi = mutual_info(x, y)
        sh = np.array([mutual_info(rng.permutation(x), y) for _ in range(200)])
        rho = np.corrcoef(x, y)[0, 1]
        return dict(mi=mi, shuffle=float(sh.mean()), p=float((1 + (sh >= mi).sum()) / 201),
                    gauss=float(-0.5 * np.log(1 - rho ** 2)), rho=float(rho))
    a, b = hold_w.align(n50_w, join="inner")
    out = dict(mi_hold_n50=mi_test(a.to_numpy(), b.to_numpy()))
    lad = np.log(ad.clip(lower=1e-3))
    def te_test(x, y):
        x, y = x.align(y, join="inner")
        x, y = x.to_numpy(), y.to_numpy()
        t = transfer_entropy(x, y)
        s = np.array([transfer_entropy(rng.permutation(x), y) for _ in range(200)])
        return dict(te=t, excess=float(t - s.mean()), p=float((1 + (s >= t).sum()) / 201))
    out["te_ad_n50"], out["te_n50_ad"] = te_test(lad, n50_d), te_test(n50_d, lad)
    out["te_ad_hold"], out["te_hold_ad"] = te_test(lad, hold_d), te_test(hold_d, lad)
    out["vr"] = {k: variance_ratios(v) for k, v in (("holding", hold_d), ("Nifty 50", n50_d))}
    out["hurst"] = {k: dict(rs=hurst_rs(np.log1p(v.to_numpy())), dfa=hurst_dfa(np.log1p(v.to_numpy())))
                    for k, v in (("holding", hold_d), ("Nifty 50", n50_d))}
    return out


def variance_ratios(r: pd.Series, qs=(2, 5, 10, 20)) -> dict:
    """Lo-MacKinlay VR(q) on log returns with the heteroskedasticity-robust z*."""
    x = np.log1p(r.dropna().to_numpy())
    n = len(x)
    mu = x.mean()
    s1 = ((x - mu) ** 2).sum() / (n - 1)
    out = {}
    for q in qs:
        xq = np.convolve(x, np.ones(q), "valid")
        m = q * (n - q + 1) * (1 - q / n)
        sq = ((xq - q * mu) ** 2).sum() / m
        vr = sq / s1
        e2 = (x - mu) ** 2
        theta = sum((2 * (q - j) / q) ** 2 * (e2[j:] @ e2[:-j]) / (e2.sum() ** 2) for j in range(1, q))
        out[q] = dict(vr=float(vr), z=float((vr - 1) / np.sqrt(theta)))
    return out


def hurst_rs(x: np.ndarray) -> float:
    """Hurst exponent by rescaled range, Anis-Lloyd-Peters corrected."""
    from math import gamma, pi
    n = len(x)
    sizes = np.unique(np.floor(np.logspace(np.log10(16), np.log10(n // 4), 12)).astype(int))
    def e_rs(m):
        f = (gamma((m - 1) / 2) / (np.sqrt(pi) * gamma(m / 2))) if m <= 340 else 1 / np.sqrt(m * pi / 2)
        return f * sum(np.sqrt((m - i) / i) for i in range(1, m)) * ((m - 0.5) / m)
    lr, le, ln = [], [], []
    for m in sizes:
        k = n // m
        seg = x[: k * m].reshape(k, m)
        dev = np.cumsum(seg - seg.mean(1, keepdims=True), 1)
        rs = (dev.max(1) - dev.min(1)) / seg.std(1, ddof=0)
        lr.append(np.log(np.nanmean(rs)))
        le.append(np.log(e_rs(m)))
        ln.append(np.log(m))
    return float(0.5 + np.polyfit(ln, np.array(lr) - np.array(le), 1)[0])


def hurst_dfa(x: np.ndarray) -> float:
    y = np.cumsum(x - x.mean())
    n = len(y)
    sizes = np.unique(np.floor(np.logspace(np.log10(10), np.log10(n // 4), 14)).astype(int))
    F = []
    for m in sizes:
        k = n // m
        seg = y[: k * m].reshape(k, m)
        t = np.arange(m)
        coef = np.polyfit(t, seg.T, 1)
        fit = np.outer(coef[0], t) + coef[1][:, None]
        F.append(np.sqrt(np.mean((seg - fit) ** 2)))
    return float(np.polyfit(np.log(sizes), np.log(F), 1)[0])


def factors(nse: pd.DataFrame, px: pd.DataFrame, hold_d: pd.Series) -> dict:
    """5.7 — weekly loadings on NSE's factor indices, with Gold and US equity added."""
    import statsmodels.api as sm
    r = nse.pct_change(fill_method=None)
    q = r["NIFTY QUALITY 30"].combine_first(r["NIFTY100 QUALITY 30"])
    q = q.where(q.notna(), r["NIFTY 100"])                           # the day the renamed index has no prior close
    f = pd.DataFrame({"Market": r["NIFTY 500"], "Size": r["NIFTY SMALLCAP 250"] - r["NIFTY 100"],
                      "Value": r["NIFTY50 VALUE 20"] - r["NIFTY 50"], "Momentum": r["NIFTY ALPHA 50"] - r["NIFTY 100"],
                      "Quality": q - r["NIFTY 100"]})
    sr = px.pct_change(fill_method=None)
    f["Gold"] = sr["GOLD"]
    f["US equity"] = sr["SPX_INR"]
    wk = lambda s: (1 + s.fillna(0)).resample("W-FRI").prod() - 1                 # noqa: E731
    F = f.apply(wk)
    y = wk(hold_d)
    F, y = F.align(y, join="inner", axis=0)
    first = hold_d.dropna().index[0]
    F, y = F.loc[first:], y.loc[first:]
    out = {}
    for name, cols in (("five", ["Market", "Size", "Value", "Momentum", "Quality"]),
                       ("seven", ["Market", "Size", "Value", "Momentum", "Quality", "Gold", "US equity"])):
        X = sm.add_constant(F[cols])
        fit = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
        share = pd.Series({c: float(fit.params[c] * np.cov(F[c], y)[0, 1] / np.var(y, ddof=1)) for c in cols})
        pos = share.clip(lower=0)
        out[name] = dict(beta=fit.params[cols], t=fit.tvalues[cols], alpha_ann=float(fit.params["const"] * 52),
                         alpha_t=float(fit.tvalues["const"]), r2=float(fit.rsquared), share=share,
                         eff_factors=float(1 / ((pos / pos.sum()) ** 2).sum()) if pos.sum() > 0 else np.nan)
    return out


def corwin_schultz(d: pd.DataFrame) -> pd.Series:
    h, lo = np.log(d["high"]), np.log(d["low"])
    beta = (h - lo) ** 2 + (h.shift(-1) - lo.shift(-1)) ** 2
    gam = (np.maximum(h, h.shift(-1)) - np.minimum(lo, lo.shift(-1))) ** 2
    k = 3 - 2 * np.sqrt(2)
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / k - np.sqrt(gam / k)
    s = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    return s.clip(lower=0).dropna()


def liquidity(h: dict, D: dict, var99: float) -> dict:
    """5.8 — days to liquidate and liquidity-adjusted VaR, through each sleeve's most liquid fund."""
    rows = {}
    for s, funds in FUNDS.items():
        best = None
        for f in funds:
            b = D["fund_bhav"].get(f)
            if b is None or not len(b):
                continue
            adv = float((b["close"] * b["volume"]).tail(20).mean())
            if best is None or adv > best[1]:
                best = (f, adv)
        f, adv = best
        o = D["fund_ohlc"].get(f"{f}.NS")
        sp = corwin_schultz(o.tail(61)) if o is not None and len(o) > 5 else pd.Series([np.nan])
        v = float(h["value"].get(s, 0.0))
        rows[s] = dict(fund=f, adv20=adv, value=v, dtl=v / (0.2 * adv) if adv > 0 else np.inf,
                       spread_mean=float(sp.mean()), spread_sd=float(sp.std(ddof=1)))
    t = pd.DataFrame(rows).T
    for c in ("adv20", "value", "dtl", "spread_mean", "spread_sd"):
        t[c] = t[c].astype(float)
    V = float(t["value"].sum())
    add_on = float((0.5 * t["value"] * (t["spread_mean"].fillna(0) + 2.33 * t["spread_sd"].fillna(0))).sum())
    held = t[t["value"] > 0]
    return dict(table=t, dtl_max=float(held["dtl"].max()), dtl_max_sleeve=held["dtl"].idxmax(),
                dtl_wavg=float((held["dtl"] * held["value"]).sum() / held["value"].sum()),
                scale_to_one_day=float((0.2 * held["adv20"] / held["value"]).min()),
                var99=var99 * V, lvar99=var99 * V + add_on, add_on=add_on, value=V)


def baselines(w: pd.Series, daily: pd.DataFrame, cov: pd.DataFrame, weekly: pd.DataFrame, W: dict) -> dict:
    """5.8 — the END weights against Equal Weight, inverse volatility, ERC and half-Kelly."""
    from scipy.optimize import minimize
    names = list(cov.index)
    w = w.reindex(names).fillna(0.0)
    iv = 1 / daily.tail(252).std(ddof=1).reindex(names)
    iv = iv / iv.sum()
    mu = np.log1p(weekly.tail(156)).mean().reindex(names)
    s2 = np.log1p(weekly.tail(156)).var(ddof=1).reindex(names).mean() / len(weekly.tail(156))
    gm = mu.mean()
    c = min(1.0, (len(mu) - 3) * s2 / float(((mu - gm) ** 2).sum()))
    mu_js = (gm + (1 - c) * (mu - gm)) * 52
    C = cov.reindex(index=names, columns=names).to_numpy()
    obj = lambda x: -(mu_js.to_numpy() @ x - (x @ C @ x) / (2 * 0.5))       # noqa: E731
    cons = ({"type": "eq", "fun": lambda x: x.sum() - 1},)
    x0 = np.full(len(names), 1 / len(names))
    kelly = pd.Series(minimize(obj, x0, bounds=[(0, 1)] * len(names), constraints=cons, method="SLSQP").x, names)
    kelly = kelly.clip(lower=0) / kelly.clip(lower=0).sum()
    base = {"Equal Weight": pd.Series(1 / len(names), names), "Inverse volatility": iv,
            "ERC (the app's, END)": W["ERC"].iloc[-1].reindex(names).fillna(0.0), "Half-Kelly": kelly}
    out = {}
    for k, b in base.items():
        bs = (b + 1e-4) / (b + 1e-4).sum()
        ws = (w + 1e-4) / (w + 1e-4).sum()
        out[k] = dict(active_share=float(0.5 * (w - b).abs().sum()), l2=float(np.sqrt(((w - b) ** 2).sum())),
                      kl=float((ws * np.log(ws / bs)).sum()), weights=b)
    return dict(dev=out, mu_js=mu_js, js_shrink=c)


def path_measures(S: Setup, k: str, mask: np.ndarray, weekly: pd.DataFrame) -> pd.DataFrame:
    """Concentration and diversification month by month as the holding grew."""
    idx = np.flatnonzero(mask)
    add = np.zeros((S.T, len(S.sleeves)))
    np.add.at(add, S.bi[idx], S.U[k][idx])
    cum = add.cumsum(axis=0)
    rows = {}
    months = pd.Series(S.cal, index=S.cal).groupby([S.cal.year, S.cal.month]).last()
    for t in months:
        i = S.cal.get_loc(t)
        v = cum[i] * S.P[i]
        if np.nansum(v) <= 0:
            continue
        w = pd.Series(np.nan_to_num(v) / np.nansum(v), S.sleeves)
        g = w[w > 0]
        wk = weekly.loc[:t].tail(156)
        if len(wk) < 52:
            continue
        cov = _lw_cov(wk, 52)
        C = cov.to_numpy()
        wv = w.reindex(cov.index).fillna(0).to_numpy()
        vol = np.sqrt(wv @ C @ wv)
        lam, E = np.linalg.eigh(C)
        sh = (E.T @ wv) ** 2 * lam / vol ** 2
        rows[t] = dict(hhi=float((g ** 2).sum()), eff_n=float(1 / (g ** 2).sum()), entropy_eff_n=float(np.exp(_entropy(g.to_numpy()))),
                       top5=float(g.sort_values().iloc[-5:].sum()), div_ratio=float(wv @ np.sqrt(np.diag(C)) / vol),
                       enb=float(np.exp(_entropy(sh / sh.sum()))), value=float(np.nansum(v)))
    return pd.DataFrame(rows).T


def holding_analysis(S: Setup, T: dict, D: dict, W: dict) -> dict:
    rng = np.random.default_rng(SEED + 1)
    px = D["px"].loc[:END]
    daily = px.pct_change(fill_method=None).loc[WIN_START:]
    weekly_all = np.log(px.resample("W-FRI").last()).diff().loc[WIN_START:]
    weekly = weekly_all.tail(156)
    cov3, covall = _lw_cov(weekly, 52), _lw_cov(weekly_all, 52)
    corr3 = cov3 / np.outer(np.sqrt(np.diag(cov3)), np.sqrt(np.diag(cov3)))
    corrall = covall / np.outer(np.sqrt(np.diag(covall)), np.sqrt(np.diag(covall)))
    ivol = 1 / daily.tail(252).std(ddof=1)
    n50 = pd.Series(S.B["NIFTY50"], S.cal)
    n50_d = n50.pct_change().loc[WIN_START:]
    ad = S.series.dropna()                                     # the trigger's own reading (section 6)
    ar = absorption_path(daily)
    ar_z = (ar.rolling(15).mean() - ar.rolling(252).mean()) / ar.rolling(252).std()
    trig = ad.index[ad < S.threshold]
    out = dict(ar=ar, ar_z=ar_z, ar_trig=float(ar.reindex(trig).mean()), ar_other=float(ar.drop(trig, errors="ignore").mean()),
               ar_z_trig=float(ar_z.reindex(trig).mean()), ar_z_other=float(ar_z.drop(trig, errors="ignore").mean()),
               corr3=corr3, corrall=corrall, styles={}, info_sleeves=info_sleeves(weekly_all, daily, rng))
    flags = S.flags
    holdings = {k: S.holding(k, flags) for k in STYLES}
    n50_ret = float((holdings["EW"]["bench_value"].sum()) / holdings["EW"]["cost"].sum() - 1)
    for k in STYLES:
        h = holdings[k]
        path = T["styles"][k]["path"]
        rk = risk(h["weight"], cov3, weekly)
        r_all = risk(h["weight"], covall, weekly_all)
        tl = tails(path, h["weight"], daily, n50)
        hold_d = path["ret"]
        hold_w = ((1 + hold_d.fillna(0)).resample("W-FRI").prod() - 1).loc[path.index[1]:]
        n50_w = ((1 + n50_d.fillna(0)).resample("W-FRI").prod() - 1)
        bpath = T["styles"][k]["bench_path"]["NIFTY50"]["ret"]
        d = (path["ret"] - bpath).dropna()
        d5 = (path["ret"] - T["styles"][k]["bench_path"]["NIFTY500"]["ret"]).dropna()
        ew_w = holdings["EW"]["weight"]
        out["styles"][k] = dict(
            holding=h, geometry=geometry(h["weight"], ivol), risk=rk, risk_all=r_all,
            cross=cross_section(h, rk["pct_ctr"], holdings["EW"], n50_ret), tails=tl,
            network=network(corr3, h["weight"]), network_all=network(corrall, h["weight"]),
            info=info_holding(hold_w, hold_d.dropna(), n50_w, n50_d.dropna(), ad, rng),
            factors=factors(D["nse_idx"], px, hold_d),
            active=dict(uniform=float(0.5 * (h["weight"] - 1 / len(h["weight"])).abs().sum()),
                        ew_holding=float(0.5 * (h["weight"] - ew_w).abs().sum()),
                        nifty50=float(1 - h["weight"].get("NIFTY50", 0.0))),
            te=dict(n50=dict(te=float(d.std(ddof=1) * np.sqrt(252)), ir=float(d.mean() * 252 / (d.std(ddof=1) * np.sqrt(252)))),
                    n500=dict(te=float(d5.std(ddof=1) * np.sqrt(252)), ir=float(d5.mean() * 252 / (d5.std(ddof=1) * np.sqrt(252))))),
            group_hhi=float(sum(v ** 2 for v in geometry(h["weight"], ivol)["group_weight"].values())),
            liquidity=liquidity(h, D, tl["var"][0.99]["var_hist"]),
            baselines=baselines(h["weight"], daily, cov3, weekly_all, W),
            path_measures=path_measures(S, k, flags, weekly_all))
        # Turnover against marginal alpha: purchases only (nothing is sold).
        years = (S.cal[S.end_i] - S.cal[S.bi[flags].min()]).days / 365.25
        avg_hold = float(path["value"].mean())
        to = AMOUNT * flags.sum() / years / avg_hold
        st = T["styles"][k]
        target = W[k].iloc[-1].reindex(h["weight"].index).fillna(0.0)
        out["styles"][k]["turnover"] = dict(annual=to, cost_drag=to * COST_BP / 1e4,
                                            alpha_c2=st["xirr"] - float(np.nanmedian(st["c2"])),
                                            alpha_n50=st["xirr"] - st["c3"]["NIFTY50"],
                                            rebalance_to_target=float(0.5 * (h["weight"] - target).abs().sum()))
    return out


def run_path(trigger: str = "ad", synthetic_mode: bool = False) -> str:
    path = TRIGGERS[trigger]["run"]
    return path.replace(".pkl", "_synthetic.pkl") if synthetic_mode else path


def run(synthetic_mode: bool = False, trigger: str = "ad") -> None:
    out = run_path(trigger, synthetic_mode)
    if not synthetic_mode and os.path.exists(out):
        raise SystemExit("this study has been run once already — see " + out)
    t0 = time.time()
    D = pickle.load(open(DATA, "rb"))
    W = pickle.load(open(WEIGHTS, "rb"))["W"]
    if synthetic_mode:
        D = synthetic(D)
    S = Setup(D, W, trigger)
    T = tests(S)
    print(f"tests done in {time.time() - t0:.0f}s")
    Hd = holding_analysis(S, T, D, W)
    print(f"holding done in {time.time() - t0:.0f}s")
    res = dict(tests=T, holding=Hd, sess=S.sess, ad=S.ad, flags=S.flags, bi=S.bi, cal=S.cal, synthetic=synthetic_mode,
               trigger=trigger, at=dt.datetime.now().isoformat(timespec="seconds"))
    pickle.dump(res, open(out, "wb"))
    print(f"saved in {time.time() - t0:.0f}s")


def compare(synthetic_mode: bool = False) -> None:
    """Section 6: the three triggers side by side, and Holm across the six new programs (RB and CB × three styles)."""
    runs = {t: pickle.load(open(run_path(t, synthetic_mode), "rb")) for t in TRIGGERS
            if os.path.exists(run_path(t, synthetic_mode))}
    pc = lambda x: f"{100 * x:+.2f}" if np.isfinite(x) else "—"                    # noqa: E731
    print(f"{'SYNTHETIC — ' if synthetic_mode else ''}THREE TRIGGERS — XIRR %/yr (× money in) · C2 median · p C2")
    for t, R in runs.items():
        T = R["tests"]
        print(f"{TRIGGERS[t]['label']:>17} < {TRIGGERS[t]['threshold']}: {T['n_triggers']} triggers, {T['n_selloffs']} "
              f"selloffs, ₹{T['n_triggers'] * AMOUNT / 1e7:.2f} cr")
        for k, s in T["styles"].items():
            e = s["event"][252]
            print(f"      {k:4} {pc(s['xirr'])} ({s['multiple']:.2f}) · C2 {pc(np.nanmedian(s['c2']))} p {s['p_c2']:.4f} · "
                  f"N50 {pc(s['c3']['NIFTY50'])} · SIP {pc(s['c4'])} · 252d {pc(e['trig'])} vs {pc(e['all'])} p {e['p_c2']:.4f}"
                  f" · H2 {pc(s['h2']['NIFTY50']['mean_ann'])} t {s['h2']['NIFTY50']['t']:.2f} · H4 ρ {s['dose']['rho']:+.3f} "
                  f"p {s['dose']['p']:.4f}")
    new = [t for t in ("rb", "cb") if t in runs]
    if not new:
        return
    fam = {"h1_xirr": lambda s, T, k: s["p_c2"], "h1_252": lambda s, T, k: s["event"][252]["p_c2"],
           "h2": lambda s, T, k: s["h2"]["NIFTY50"]["p"], "h4": lambda s, T, k: s["dose"]["p"]}
    print(f"\nHOLM ACROSS THE {3 * len(new)} NEW PROGRAMS (section 6)")
    for name, get in fam.items():
        ps = {f"{t}·{k}": get(s, runs[t]["tests"], k) for t in new for k, s in runs[t]["tests"]["styles"].items()}
        adj = holm(ps)
        print(f"  {name:8} " + " · ".join(f"{q} p {ps[q]:.4f} → {adj[q]:.4f}" for q in ps))
    ps = {f"{t}·{k}": runs[t]["tests"]["h3"][k]["p"] for t in new for k in ("ERC", "HRP")}
    adj = holm(ps)
    print("  h3       " + " · ".join(f"{q} p {ps[q]:.4f} → {adj[q]:.4f}" for q in ps))


def report(path: str = RUN) -> None:
    """The run's readings as text."""
    R = pickle.load(open(path, "rb"))
    T, Hd = R["tests"], R["holding"]
    pc = lambda x: f"{100 * x:+.2f}" if np.isfinite(x) else "—"                    # noqa: E731
    p = lambda x: f"{x:.4f}"                                                      # noqa: E731
    # Omega and the payoff ratio have no losing sleeve to divide by when every sleeve made money.
    om = lambda x: f"{x:.2f}" if np.isfinite(x) and x < 1e6 else "∞ (no sleeve lost)"   # noqa: E731
    tg = TRIGGERS[R.get("trigger", "ad")]
    lab = {"ad": "A/D", "rb": "RB", "cb": "CB"}[R.get("trigger", "ad")]
    print(f"{'SYNTHETIC — ' if R['synthetic'] else ''}{tg['label']} < {tg['threshold']}: "
          f"{T['n_triggers']} triggers in {T['n_sessions']} sessions, "
          f"{T['n_selloffs']} selloffs; once per selloff {T['once_n']}; SIP {T['sip']['n']} months of "
          f"₹{T['sip']['amount']:,.0f}")
    print("\nPROGRAMS — XIRR %/yr (multiple on money in)")
    print(f"{'':6}{'program':>16}{'C1 med':>9}{'C2 med':>9}{'p C1':>8}{'p C2':>8}{'Holm':>8}{'Nifty50':>16}{'Nifty500':>16}"
          f"{'SIP':>16}{'once':>9}{'p once':>8}")
    for k, s in T["styles"].items():
        print(f"{k:6}{pc(s['xirr']):>9} ({s['multiple']:.2f}){pc(np.nanmedian(s['c1'])):>9}{pc(np.nanmedian(s['c2'])):>9}"
              f"{p(s['p_c1']):>8}{p(s['p_c2']):>8}{p(T['holm']['h1_xirr'][k]):>8}"
              f"{pc(s['c3']['NIFTY50']):>9} ({s['c3_multiple']['NIFTY50']:.2f}){pc(s['c3']['NIFTY500']):>9} "
              f"({s['c3_multiple']['NIFTY500']:.2f}){pc(s['c4']):>9} ({s['c4_multiple']:.2f}){pc(s['once']['xirr']):>9}"
              f"{p(s['once']['p_c2']):>8}")
    print("\nEVENT STUDY — mean forward return % of a tranche (triggers vs every session), p from C2, 95% CI block bootstrap")
    for k, s in T["styles"].items():
        for h, e in s["event"].items():
            print(f"{k:6}{h:>5}  n {e['n']:>4}  trig {pc(e['trig']):>7}  all {pc(e['all']):>7}  diff {pc(e['diff']):>7}  "
                  f"CI [{pc(e['ci'][0])}, {pc(e['ci'][1])}]  p {p(e['p_c2'])}  hit {100 * e['hit']:.0f}% vs {100 * e['hit_all']:.0f}%")
    print("\nHolm H1 252:", {k: round(v, 4) for k, v in T["holm"]["h1_252"].items()})
    print("\nH2 — over Nifty 50 on the same flows (daily TWR difference, NW t) · Nifty 500 beside it")
    for k, s in T["styles"].items():
        a, b = s["h2"]["NIFTY50"], s["h2"]["NIFTY500"]
        print(f"{k:6} {pc(a['mean_ann'])}%/yr t {a['t']:.2f} p {p(a['p'])} Holm {p(T['holm']['h2'][k])} · N500 "
              f"{pc(b['mean_ann'])} t {b['t']:.2f}")
    print("\nH3 — against Equal Weight")
    for k, v in T["h3"].items():
        print(f"{k:6} {pc(v['mean_ann'])}%/yr t {v['t']:.2f} p {p(v['p'])} Holm {p(T['holm']['h3'][k])} · XIRR gap {pc(v['xirr_gap'])}")
    print(f"\nH4 — dose: Spearman({tg['label']}, 252-session return)")
    for k, s in T["styles"].items():
        d = s["dose"]
        print(f"{k:6} ρ {d['rho']:+.3f} 95% [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}] one-sided upper {d['ci90_upper']:+.3f} "
              f"p {p(d['p'])} Holm {p(T['holm']['h4'][k])} n {d['n']} selloffs {d['selloffs']} · "
              + " · ".join(f"{b}: {n} {pc(m)}" for b, (n, m) in d["bins"].items()))
    print("\nROBUSTNESS")
    for k, s in T["styles"].items():
        print(f"{k:6} " + " · ".join(f"{e}: n {v['n']} XIRR {pc(v['xirr'])} (N50 {pc(v['n50'])}) 252d {pc(v['r252'])} vs {pc(v['r252_all'])}"
                                    for e, v in s["eras"].items())
              + f" · ex-Mar-2020 n {s['ex_mar2020']['n']} {pc(s['ex_mar2020']['xirr'])} (N50 {pc(s['ex_mar2020']['n50'])})")
    print(f"\nABSORPTION RATIO: trigger sessions {Hd['ar_trig']:.3f} vs others {Hd['ar_other']:.3f}; "
          f"ΔAR z {Hd['ar_z_trig']:+.2f} vs {Hd['ar_z_other']:+.2f}; at END {float(Hd['ar'].dropna().iloc[-1]):.3f}")
    for k, h in Hd["styles"].items():
        g, rk, ra, cx, tl, nw, fc = h["geometry"], h["risk"], h["risk_all"], h["cross"], h["tails"], h["network"], h["factors"]
        print(f"\n━━ {k} — holding ₹{h['holding']['value'].sum():,.0f} on ₹{h['holding']['cost'].sum():,.0f} net cost ━━")
        w = h["holding"]["weight"].sort_values(ascending=False)
        print("  weights %:", ", ".join(f"{s} {100 * v:.1f}" for s, v in w.items()))
        print(f"  5.1 HHI {g['hhi']:.4f} · eff N {g['eff_n']:.2f} · H {g['entropy']:.3f} · H/lnN {g['efficiency']:.3f} · "
              f"exp(H) {g['entropy_eff_n']:.2f} · Gini {g['gini']:.3f} · KL(1/N) {g['kl_uniform']:.4f} · KL(ivol) "
              f"{g['kl_invvol']:.4f} · Theil {g['theil']:.4f} = between {g['theil_between']:.4f} + within {g['theil_within']:.4f}"
              f" · top1/3/5 {100 * g['top1']:.1f}/{100 * g['top3']:.1f}/{100 * g['top5']:.1f} · bottom half {100 * g['bottom_half']:.1f}"
              f" · groups " + ", ".join(f"{a} {100 * b:.1f}" for a, b in g["group_weight"].items()))
        print(f"  5.2 vol {100 * rk['vol']:.2f}% · DR {rk['div_ratio']:.3f} · risk eff N {rk['risk_eff_n']:.2f} · exp(H %CTR) "
              f"{rk['risk_entropy_eff_n']:.2f} · ENB {rk['enb']:.2f} · PC shares " + "/".join(f"{100 * x:.1f}" for x in rk["pc_share"])
              + f" · AR(top {rk['k']}) {rk['absorption']:.3f} · ρ̄ all/up/down (eq) {rk['corr_all'][0]:.3f}/{rk['corr_up'][0]:.3f}/"
              f"{rk['corr_down'][0]:.3f} (w) {rk['corr_all'][1]:.3f}/{rk['corr_up'][1]:.3f}/{rk['corr_down'][1]:.3f} · disp "
              f"{rk['corr_dispersion']:.3f} · negative %CTR {rk['negative_ctr']}")
        print(f"      full window: vol {100 * ra['vol']:.2f}% DR {ra['div_ratio']:.3f} ENB {ra['enb']:.2f} AR {ra['absorption']:.3f} "
              f"ρ̄ {ra['corr_all'][0]:.3f} up {ra['corr_up'][0]:.3f} down {ra['corr_down'][0]:.3f}")
        top = rk["pct_ctr"].sort_values(ascending=False)
        print("      %CTR:", ", ".join(f"{s} {100 * v:.1f}" for s, v in top.items()))
        print(f"  5.3 sleeves' return on cost: mean {pc(cx['mean'])} median {pc(cx['median'])} sd {100 * cx['std']:.2f} min "
              f"{pc(cx['min'])} ({cx['argmin']}) max {pc(cx['max'])} ({cx['argmax']}) skew {cx['skew']:+.2f} exkurt {cx['exkurt']:+.2f}"
              f" · ρ(cost share, R) {'— (equal cost)' if not np.isfinite(cx['rho_cost']) else format(cx['rho_cost'], '+.3f')} ρ(END w, R) {cx['rho_end']:+.3f} · hit >0 {100 * cx['hit_pos']:.0f}% "
              f">N50 {100 * cx['hit_n50']:.0f}% · payoff {om(cx['payoff'])} · Ω0 {om(cx['omega0'])} ΩN50 {om(cx['omega_n50'])}"
              f" · ρ(contrib, %CTR) {cx['rho_contrib_risk']:+.3f} · total on cost {pc(cx['total'])}")
        bf = cx["bf"]
        print("      Brinson-Fachler vs EW (pts on cost): " + "; ".join(
            f"{gname}: A {100 * r.allocation:+.2f} S {100 * r.selection:+.2f} I {100 * r.interaction:+.2f}" for gname, r in bf.iterrows())
              + f" · Σ {100 * cx['bf_total']:+.2f} = gap {100 * cx['bf_gap']:+.2f}")
        v95, v99 = tl["var"][0.95], tl["var"][0.99]
        print(f"  5.4 daily VaR95 hist/norm/CF {100 * v95['var_hist']:.2f}/{100 * v95['var_norm']:.2f}/{100 * v95['var_cf']:.2f} · "
              f"VaR99 {100 * v99['var_hist']:.2f}/{100 * v99['var_norm']:.2f}/{100 * v99['var_cf']:.2f} · CVaR95/99 "
              f"{100 * v95['cvar']:.2f}/{100 * v99['cvar']:.2f} · static CVaR95/99 {100 * tl['cvar_static'][0.95]:.2f}/"
              f"{100 * tl['cvar_static'][0.99]:.2f} · skew {tl['skew']:+.2f} exkurt {tl['exkurt']:.2f} · Ulcer {tl['ulcer']:.2f} "
              f"Pain {tl['pain']:.2f} · MDD {pc(tl['mdd'])} {tl['peak']:%Y-%m-%d}→{tl['trough']:%Y-%m-%d} "
              f"({tl['to_trough']} sessions) " + (f"recovered {tl['recovered']:%Y-%m-%d} ({tl['to_recover']} sessions)"
                                                  if tl["recovered"] is not None else "not recovered by END"))
        cc = tl["ccvar"][0.95].sort_values(ascending=False)
        print(f"      β {tl['beta']:.3f} downside β {tl['beta_down']:.3f} · up/down capture {tl['up_capture']:.3f}/"
              f"{tl['down_capture']:.3f} · LTD 10%/5% {tl['ltd'][0.10]:.2f}/{tl['ltd'][0.05]:.2f} · component CVaR95 top: "
              + ", ".join(f"{s} {100 * v:.3f}" for s, v in cc.head(5).items()))
        print(f"  5.5 MST length {nw['mst_length']:.3f} hubs {nw['hubs']} · clusters (silhouette {nw['silhouette']:.2f}): "
              + "; ".join(f"{v['members']} {100 * v['weight']:.1f}%" for v in nw["clusters"].values())
              + f" · cluster HHI {nw['cluster_hhi']:.3f} · w·eigen {nw['w_eigen']:.4f} (EW {nw['ew_eigen']:.4f}) · w·btw "
              f"{nw['w_btw']:.3f} (EW {nw['ew_btw']:.3f}) · β1 bars {nw['h1_count']} max persistence {nw['h1_max']:.3f} · "
              f"Betti (ε, β0, β1) {[(round(a, 3), b, c) for a, b, c in nw['betti']]}")
        print("      MST edges: " + ", ".join(f"{a}-{b} {d:.2f}" for a, b, d in nw["mst"]))
        inf = h["info"]
        mi = inf["mi_hold_n50"]
        print(f"  5.6 MI(holding, N50) {mi['mi']:.3f} (shuffle {mi['shuffle']:.3f}, p {mi['p']:.3f}; Gaussian {mi['gauss']:.3f}, ρ "
              f"{mi['rho']:.3f}) · TE {lab}→N50 {inf['te_ad_n50']['excess']:+.4f} p {inf['te_ad_n50']['p']:.3f} · N50→{lab} "
              f"{inf['te_n50_ad']['excess']:+.4f} p {inf['te_n50_ad']['p']:.3f} · {lab}→holding {inf['te_ad_hold']['excess']:+.4f} "
              f"p {inf['te_ad_hold']['p']:.3f} · holding→{lab} {inf['te_hold_ad']['excess']:+.4f} p {inf['te_hold_ad']['p']:.3f}")
        print("      VR: " + " · ".join(f"{a} " + ", ".join(f"q{q} {v['vr']:.3f} (z {v['z']:+.2f})" for q, v in b.items())
                                       for a, b in inf["vr"].items())
              + " · Hurst " + " · ".join(f"{a} R/S {b['rs']:.3f} DFA {b['dfa']:.3f}" for a, b in inf["hurst"].items()))
        for name in ("five", "seven"):
            f = fc[name]
            print(f"  5.7 {name}: α {pc(f['alpha_ann'])}%/yr (t {f['alpha_t']:.2f}) R² {f['r2']:.3f} eff factors {f['eff_factors']:.2f} · "
                  + ", ".join(f"{c} β {f['beta'][c]:+.3f} (t {f['t'][c]:+.1f}) share {100 * f['share'][c]:.1f}%" for c in f["beta"].index))
        a, te = h["active"], h["te"]
        print(f"      active share vs 1/N {100 * a['uniform']:.1f}% · vs EW holding {100 * a['ew_holding']:.1f}% · vs Nifty 50 "
              f"{100 * a['nifty50']:.1f}% · TE/IR vs N50 {100 * te['n50']['te']:.2f}%/{te['n50']['ir']:+.3f} · vs N500 "
              f"{100 * te['n500']['te']:.2f}%/{te['n500']['ir']:+.3f} · group HHI {h['group_hhi']:.3f}")
        lq, to, bl = h["liquidity"], h["turnover"], h["baselines"]
        print(f"  5.8 DTL max {lq['dtl_max']:.3f} days ({lq['dtl_max_sleeve']}) value-weighted {lq['dtl_wavg']:.3f} · program could "
              f"grow ×{lq['scale_to_one_day']:.2f} before any sleeve needs a day · VaR99 ₹{lq['var99']:,.0f} LVaR99 ₹{lq['lvar99']:,.0f}"
              f" (+{100 * lq['add_on'] / lq['var99']:.1f}%) · turnover {100 * to['annual']:.1f}%/yr (cost {100 * to['cost_drag']:.3f}"
              f"%/yr) · α over C2 median {pc(to['alpha_c2'])} over N50 {pc(to['alpha_n50'])} · rebalance-to-target "
              f"{100 * to['rebalance_to_target']:.1f}%")
        print("      deviation from: " + " · ".join(f"{b}: AS {100 * v['active_share']:.1f}% L2 {v['l2']:.3f} KL {v['kl']:.3f}"
                                                  for b, v in bl["dev"].items()) + f" · JS shrink {bl['js_shrink']:.2f}")
        pm = h["path_measures"]
        print(f"      path (monthly): eff N {pm['eff_n'].iloc[0]:.1f} → {pm['eff_n'].iloc[-1]:.1f} (min {pm['eff_n'].min():.1f}) · "
              f"ENB {pm['enb'].iloc[0]:.2f} → {pm['enb'].iloc[-1]:.2f} · DR {pm['div_ratio'].iloc[0]:.2f} → {pm['div_ratio'].iloc[-1]:.2f}")
    isl = Hd["info_sleeves"]
    print(f"\nSLEEVES 5.6: mean MI {isl['mi_mean']:.3f} vs Gaussian {isl['mi_gauss_mean']:.3f} · TE significant pairs "
          f"{isl['te_sig_count']} of {len(isl['te']) * (len(isl['te']) - 1)} · net TE leaders: "
          + ", ".join(f"{s} {v:+.4f}" for s, v in isl["te_net"].head(4).items())
          + " · followers: " + ", ".join(f"{s} {v:+.4f}" for s, v in isl["te_net"].tail(3).items()))
    print("  DFA Hurst by sleeve:", ", ".join(f"{s} {v:.2f}" for s, v in isl["hurst_sleeves"].sort_values().items()))
    ex = isl["mi_excess"].where(~np.eye(len(isl["mi_excess"]), dtype=bool)).stack().sort_values(ascending=False)
    print("  most non-linear pairs (MI − Gaussian):", ", ".join(f"{a}-{b} {v:+.3f}" for (a, b), v in ex.iloc[::2].head(5).items()))


if __name__ == "__main__":
    cmd = sys.argv[1]
    syn = "--synthetic" in sys.argv
    trg = sys.argv[sys.argv.index("--trigger") + 1] if "--trigger" in sys.argv else "ad"      # ad · rb · cb
    if cmd == "run":
        run(synthetic_mode=syn, trigger=trg)
    elif cmd == "report":
        report(run_path(trg, syn))
    elif cmd == "compare":
        compare(syn)
    else:
        {"build": build, "weights": weights}[cmd]()

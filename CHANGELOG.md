# Changelog

All notable changes to **Pragyam** are documented in this file.

The format is based on [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]
### 🔬 Research — Twin Engine, a style learned from 20 years of fund-index data: ahead on the ETF list, not proven
In the app in 14.10.0 only. The record is in `research/twin_engine.py` (designed on 2006-16, pre-registered, run once).
- **New data:** the total-return index behind each of the 30 ETFs from NSE's index site, most of them from 2005, and 49
  US industries from 1926.
- **The style:** half in twelve funds with a strong trend that move apart, half in the most diversified mix, re-formed
  each month within the 10 % limit.
- **2017-26, held out:** 19.6 % a year against 18.2 for ERC, the best live style, and ahead of all four live styles on
  return, SIP return, Sharpe and worst fall. The same on the ETFs' own closes since February 2023 (23.1 against 21.4).
- **It failed the US check** (level with Equal Weight after 1969), so by the rule fixed beforehand it is not a winner.
  The lead of 1.4 points a year has a t of 0.94.

### 🔬 Research — Sanket's Ranked Book method on the ETF list: ahead with six funds, not proven
No change to the app. The record is in `research/ranked_funds.py` (pre-registered, run once).
- **The method:** each month rank the funds by the return from 126 to 21 sessions ago and by residual momentum, hold
  the best, sell a name only when its rank falls past a wider limit. The ranking equals Sanket's engine exactly.
- **None of four versions passed.** Six funds traded monthly led ERC, the best live style, by 1.9 points a year on the
  30 ETFs (47 months) and by 2.8 on their indices (187 months, t 1.28 against a bar of 2.24).
- **Ten funds,** which fits the 10 % limit, led by 2.2 on the ETFs and trailed by 1.1 on the indices. Bought once and
  held a year, the lead on the indices was 0.5 or less.
- The ETFs' own closes now reach back through their renames, by ISIN: 15 of the 30 can be ranked from February 2023.

### 🔬 Research — baskets whose histogram has just turned up in a flat, green trend: no edge
No change to the app. `research/turn_basket.py`, pre-registered and run once. The solver finds quantities whose basket
has the ladder inside and green, the trend flat and green, risk momentum steady and the histogram above zero today and
below it yesterday, and takes the one with the most trend. All 70 live baskets agree with the Anumaan terminal's engine.
- **With the 10% limit:** level with the universe before costs; as a style 0.4 points a year behind the best live style
  on ETF, 7.4 on NSE and 2.4 on Nifty, 0.7 ahead on Dow.
- **With no limit:** behind on all four, by 4.1 to 14.0 points a year, and 0.74% behind the universe over 63 sessions.
- Taking the highest trend was no better than taking the first basket found.

### Added — the basket builder, in `research/` only
- **`python research/basket_builder.py six`** (or `p`, `dip`, `trend`, `trend-p`) gives the quantities for a basket that,
  charted as one instrument, has that tape condition, as a `3605*NSE:AUTOIETF + ...` line. Date, amount, positions and
  the limit per holding are options. It fetches its own prices.
- The app does not use it: none of these baskets beat the live styles in the studies below.

### 🔬 Research — the basket solver without the 10% limit: none of twelve styles beats the live ones
No change to the app. `research/open_basket.py`, pre-registered and run once: six goals (strongest trend, strongest P,
six states, five states, lowest risk, rebound), each with no limit and with 25%; chosen on the first half, judged on the
second.
- **The chosen style** (strongest P, 25%) trailed the best live style in the second half by 5.6 points a year on ETF,
  17.3 on NSE and 10.5 on Nifty, and led by 1.3 on Dow.
- **Over all months** none led on more than one universe. The best single number, 23.4% on Dow, is NVIDIA: without it
  the lead over Equal Weight is 0.2 points.
- **The lowest-risk basket** halved the worst fall on ETF (10% against 24% for ERC) for 4 points a year less return.

### 🔬 Research — the basket with the highest trend strength: level with Equal Weight, behind the best live style
No change to the app. `research/strongest_basket.py`, pre-registered and run once; its search agrees with a separate
optimiser on 38 dates (trend within 0.012).
- **The strongest of all baskets** trailed the best live style by 0.6 points a year on ETF, 9.8 on NSE, 1.2 on Nifty
  and 0.1 on Dow.
- **The strongest that fires Sanket's P** trailed by 1.9, 10.5 and 0.8 and led on Dow by 1.2.
- Choosing P baskets by strength beat taking the first one found, by 0.46% over 63 sessions, which only brought them
  back level with the universe.

### 🔬 Research — baskets solved to meet the six tape states, or five of them: behind the live styles
No change to the app. `research/tape_solver.py` finds the quantities; `research/tape_solver_test.py`, pre-registered
and run once, scores them.
- **Solving works:** all six on 13% of ETF months, 80% NSE, 63% Nifty and 33% Dow, where the fixed list met them on
  2% or fewer. All 39 live baskets agree with the Anumaan terminal's own engine.
- **Returns do not follow:** the six-state style trailed the best live style on every universe, by 0.8 (ETF) to 9.6
  (NSE) points a year; with five allowed, by 0.7 to 10.0. The six-state baskets were 0.65% behind the universe over
  63 sessions before costs (t -2.7).

### 🔬 Research — baskets solved to fire Sanket's P (strong trend, short dip): no edge
No change to the app. `research/pullback_basket.py`, pre-registered and run once; it uses the solver in
`research/tape_solver.py`, which finds the quantities and builds the sum's candles as the Anumaan terminal does.
- **The state:** the basket as one instrument has its trend tape at 1 or more while the surprise column crosses below
  zero. All 77 baskets solved for the live ETFs agree with Sanket's own ledger.
- **Result:** over 10, 21 and 63 sessions P baskets were 0.05%, 0.09% and 0.23% behind the equally weighted universe.
  As a style P trailed the best live style on ETF, NSE and Nifty and led by 0.8 points a year on Dow.
- **The dip adds nothing:** the same strong trend without it did no worse.

### 🔬 Research — a quiet book starting to move (six tape states together): no edge
No change to the app. `research/quiet_start.py`, pre-registered and run once.
- **The state:** ladder inside, trend flat, above the 50-day average, histogram above zero, risk momentum rising, risk
  normal, all at anumaan.pine's own thresholds.
- **Rare:** a listed combination met all six on 0.2-2.0% of dates, so it cannot run as a monthly style. It was tested
  as a signal, on combinations and on every single name of four universes.
- **What came next, against Equal Weight:** combinations −0.26% over a month and −0.50% over three; single names −0.20%
  and −0.61%. None is statistically separable from zero.
- **Leaving out any one of the six** does not turn it into a signal.

### 🔬 Research — green-tape books only above VWAP, above the 50-day average, or both: no help
No change to the app. `research/green_vwap.py`, pre-registered and run once on the two-layer system below.
- **50-day average, and a 50-session VWAP:** 97-100% of green books are above them already, so the filters alter at most
  3% of dates and the results barely move.
- **The script's weekly VWAP:** drops 13-16% of green books. Returns moved −0.09 (ETF), +0.07 (NSE stocks), −0.61
  (Nifty 50) and −0.86 (Dow 30) points a year.
- **Both together:** the same as VWAP alone. No version beats the best live style on all four universes.

### 🔬 Research — a two-layer green-tape system, frontier then risk tapes and histogram flip: no pass
No change to the app. `research/green_frontier.py`, pre-registered and run once. No random draws.
- **Layer 1:** a book's trend tape is its trend over its risk, so the books worth reading are Markowitz's efficient
  frontier. The critical line lists it exactly, at five blends of trend and ladder; each book is then read on the
  script's own tapes. It found a green ETF book on 79% of dates, and 114 of 298 on 1 December 2026.
- **Layer 2:** among the green books, the one with the most of: risk not stressed, risk not rising, histogram flipped
  from negative to positive within ten sessions.
- **Result, %/yr against the best live style:** ETF 14.0 against 15.1, Nifty 50 18.3 against 20.2, Dow 30 18.0 against
  18.2, NSE stocks 16.3 against 16.3. It passes neither on return nor on Sharpe.
- **The second layer added nothing measurable** over simply taking the greenest book.
- **NSE stocks are the one encouraging case,** with the best Sharpe (0.87 against 0.81), but 2024 carries it, it trades
  the book eight times a year, and it is not statistically separable from Equal Weight (t 0.6).

### 🔬 Research — searching the combinations for a book whose own trend and ladder tapes are green: no gain
No change to the app. `research/green_books.py`, pre-registered and run once.
- **Test:** 3,000 combinations of the universe on each month's first session, each read as one instrument on Anumaan's
  two tapes; green is trend above +0.5σ and ladder at or above zero. Five ways to pick among the green books, and a
  sixth that holds only names green on both. Four universes: the ETF index book, 200 NSE stocks, Nifty 50, Dow 30.
- **Result:** none passes. All six are behind the best live style on all four universes. On the ETF book they earned
  12.4-13.0% a year against Equal Weight's 13.5 and ERC's 14.3, with at least four times Equal Weight's trading.
- **Green against not green, same day:** next to no difference (ETF +0.06% over the next month). NSE stocks showed a
  little (+0.22%, t 2.3), less than the extra trading costs.
- **Usually hundreds or thousands, sometimes none:** no random draw was green on 31% of ETF dates; a directed search
  still found none on 21%. Combinations of one universe rise and fall together, so
  the colour mostly says how the market has been.
- **Cash until green:** the ETF drawdown fell from −28% to between −16 and −21%, and the return to about 7% a year.

### 🔬 Research — picking the style from the composite score's history, Trend Reversal included: no
No change to the app. `research/regime_select2.py`, pre-registered and run once. It closes the two gaps left by the
6 December study: Trend Reversal in the pool, and the score's history rather than one reading.
- **Test:** the score now, its 1- and 3-month averages and its turn; a fixed logic, walk-forward maps and maps frozen on
  2007-19; the whole portfolio monthly, or each month's purchase held 12 months. 28 selectors on four universes: the ETF
  index book, the 200 most traded NSE stocks of each date, Nifty 50 and Dow 30.
- **Result:** none passes, either against the best fixed style (best t 0.58, bar 2.91) or against holding whichever
  style has led so far (best t 2.61).
- **Closest rule** (3-month average: weak → Trend Reversal, middle → Equal Weight, strong → HRP), %/yr over the best
  fixed style: ETF +0.59, NSE stocks −2.89, Nifty +2.70, Dow −0.94. On the ETF book its Sharpe (1.05) and drawdown
  (−28.2) are worse than ERC's (1.17, −23.5).
- **Seen after the run, not proven:** Trend Reversal's next 12 months were better after a weak 3-month score on all four
  universes, on only 6 to 13 separate weak spells each.
- **Disclosed:** Nifty and Dow use today's members, which flatters Trend Reversal; the 12-month version of the test
  has less power than the monthly one.

### 🔬 Research — Vyapti round trip (buy on a breadth washout, sell at 0.55): Trend Reversal has no edge
No change to the app. `research/vyapti_exit.py`, pre-registered and run once.
- **Trades:** buy when Relative Breadth or Custom Breadth first falls below 0.42 in a month (no A/D). Sell when the
  same line recovers to 0.55: a median 36-82 days later.
- **Result:** Trend Reversal is behind the best of Equal Weight, ERC and HRP on all six book × line pairs.
  - ETF index book: 9.7 vs ERC 11.9, and 9.8 vs 10.3.
  - Stocks: 1.2 vs HRP 3.4, and −0.4 vs 1.9.
  - Live funds: −0.2 vs EW 5.2, and 8.8 vs 11.7.
- Its edge needs a hold of years; the breadth recovery comes too soon.
- **Disclosed:** the synthetic check was ineffective, because permuting a book's columns only renames assets. The
  right null was run after the real run and is recorded.
- **Data fix:** `washout_hunt3_checks.matrices_clean` repairs BCG's 2025 relisting price (+935% recorded, +41% real).
  Trend Reversal's stock result moves from 15.33 to 15.30.

### 🔬 Research — the four live styles as a monthly SIP on the ETF index book: ERC leads
No change to the app. `research/sip_four.py`: the 21-sleeve ETF book through its indices, 2010-08 → 2026-12, monthly
rebalance with the app's own styles, 10 bp, one unit a month against the Nifty 50 price index.
- **SIP XIRR:** Equal Weight 14.14 · ERC 14.90 · HRP 14.25 · Trend Reversal 13.70 · Nifty 11.01.
- **5-year SIPs:** ERC beats the Nifty in 85% and has the mildest worst window (−2.3); Trend Reversal 61%, worst −6.6.
- **10-year SIPs:** Trend Reversal has the best median (15.57) and is best of the four in 60% of windows, with the
  weakest worst window (5.4).
- **Lump sum:** ERC CAGR 14.06, Sharpe 1.09, drawdown −23.5. Trend Reversal 10.98, 0.68, −31.7, held back by 2010-13.
- Monthly-rebalanced ETFs are not the use Trend Reversal was validated for (washout purchases of stocks, held).

### 🔬 Research — tail atlas: nine styles aimed at the right tail; none beats Trend Reversal
No change to the app. `research/tail_atlas.py`, pre-registered and run once on the NSE stock washout purchases.
- **Candidates:** a volatility tilt on −T (two forms), the 30 lowest T at equal weight, T's one-year leg alone, −T
  with the panic subsiding, −T without lottery stocks, a three-reading reversal blend, and the atlas learner aimed at
  the top tenth of one- and two-year returns.
- **Bar against the live Trend Reversal:** higher XIRR with all stocks, without the five big winners, and in both
  halves; Sharpe no lower; drawdown no more than 5 points deeper.
- **Result: no winner.** Trend Reversal: XIRR 15.33, Sharpe 0.57, worst drawdown −65%.
  - Aiming at the tail through volatility lowers return and deepens drawdown (14.1-14.8, −72 to −74%).
  - The tail learners trail by 4.4 points where they are live.
  - Near misses, not shipped: the one-year leg alone (15.93, Sharpe 0.64, −63%; behind only in 2021-26), and
    excluding lottery stocks (15.13, drawdown −57%).

### 🔬 Research — rank atlas: the return hierarchy read backwards; no learnt style beats Trend Reversal
No change to the app. `research/rank_atlas.py`, pre-registered and run once (after one crashed attempt, disclosed).
- **Question:** on every Vyapti washout, rank the 200 most liquid NSE stocks by what they did next, read Anumaan's four
  tapes on the trigger day for each rank, and let a style learn the condition → rank map as it goes (from past
  washouts only, once their one-year outcome is known).
- **The hierarchy's profile is nearly flat:** across the ten return deciles the mean tape percentile stays within
  0.46-0.53. No four-tape condition holds its place from one era to the next (Spearman −0.15 to +0.23).
- **The label flips:** over one year the best decile had the strongest trend (momentum). Held for years, the weakest
  trend paid, through a fatter right tail: low-trend stocks' mean return 97% against 80%, median 20% against 24%.
- **The learnt styles:** XIRR 12.9 against Trend Reversal's 15.5 (EW 10.1); ahead of the best style on 39% of
  purchases. One-year rank IC +0.009 (t 0.3). Trend Reversal stays.

### 🔬 Research — tape atlas two: on NSE stocks, buying the weakest trend on a washout beats all three styles
No change to the app. The record is in `research/tape_atlas2.py` (pre-registered, run once after a disclosed bug
fix) and `research/tape_atlas2_checks.py` (after the run).
- **The rule:** the tape atlas's one stable pattern. On each washout, buy the liquid stocks whose Anumaan inner trend
  tape is furthest below average.
- **NSE stocks** (point-in-time, delisted companies included, real crashes kept), 97 purchases:
  - XIRR 15.34% against Equal Weight's 10.34%, ahead of the best style on 69% of purchases.
  - With CG Power, BEL, BHEL, MCX and Indian Bank removed: 11.98% against 10.22%, ahead on 62%.
  - Its gains are spread out: its ten best stocks give under a third of its return, against two thirds for Equal
    Weight.
  - Ahead in 2020-22 and 2023-26; level with Equal Weight in 2017-19.
- **Your 30 funds** (27 purchases from late 2024): XIRR 10.76% against HRP's 10.46%, but ahead on only 44% of
  purchases, so it misses the bar.
- **Verdict:** a credible rule for stock universes, not for the ETF universe; not yet proven beyond one market.

### 🔬 Research — tape atlas: Anumaan's four tapes on every Vyapti washout, against what came next
No change to the app. The record is in `research/tape_atlas.py` (pre-registered, run once).
- **The question:** on each of 107 washout dates (2016-26), record the four tapes of the 21 index sleeves and rank
  the sleeves by what they returned next. Which tape readings mark the leaders? The pattern was found on 2016-20 and
  tested on 2021-26.
- **One stable pattern:** the sleeve with the weakest inner trend tape on the washout did best held to the end, in
  both halves.
- **Nothing else held up:**
  - The stretch ladder ranked sleeves a little at one year, too weakly after 2021 to count.
  - Risk momentum and the risk percentile changed sign between halves.
  - Every fitted combination (ridge regression, pair interactions, boosting) did worse than chance on years it had
    not seen.
- **As a weighting:** the chosen rule did not beat Equal Weight, ERC and HRP on 2021-26 washout purchases (44% ahead).
- **The ceiling:** perfect hindsight would have earned 17.35% a year against the best style's 14.33%; the tapes
  recover none of that gap.

### 🔬 Research — washout hunt on NSE stocks: buying the deepest drawdowns leads, carried by five stocks
No change to the app. The record is in `research/washout_hunt3.py`, `research/washout_hunt3_checks.py` and
`research/washout_hunt4.py`. Each round was pre-registered and run once; the checks were written after round three.
- **Round three, point-in-time NSE stocks** (the 200 most liquid at each buy, delisted companies included):
  - Both leads, +VOL/POS (the most volatile stocks) and −DD/POS (the stocks deepest below their 1-year high), passed
    the bar on all three washout triggers.
  - Then the checks: the rule that zeroed every one-day move beyond 35% had also erased real crashes. With crashes
    kept, +VOL/POS's lead mostly went.
  - −DD/POS stayed ahead: XIRR about 14% against Equal Weight's 10%, ahead on 70-75% of purchases. It did as well
    bought every month with no trigger, so the effect is about drawdowns, not washouts.
- **Round four, robustness of −DD/POS:**
  - Passed 5 of 6 universe and position sizes, and was ahead in every era of purchase.
  - Failed with five stocks removed (CG Power, BEL, BHEL, MCX, Indian Bank): XIRR 10.65 against 10.22 and a negative
    average margin.
  - On the 100 most liquid stocks the lead is near zero.
- **Verdict:** not robust. Most of the lead is the 2020-24 PSU, defence and capital-goods rerating.

### 🔬 Research — washout hunt: buying the most volatile funds on a washout leads, unproven
No change to the app. The record is in `research/washout_hunt.py` and `research/washout_hunt2.py` (each pre-registered,
run once).
- **Round one:** 32 contrarian weightings for the Vyapti washout buys (8 signals × 4 forms), chosen on 2016-20 and
  judged on 2021-26. None passed: on 2016-20 purchases held two years, none beat the best of Equal Weight, ERC and
  HRP on half of them.
- **What it showed:** the weightings that lost at one or two years won held to the end. Buying the funds with
  above-average volatility (+VOL/POS) beat the best existing style on 76% of 2016-20 purchases held to the end, and
  lifted the whole program's XIRR by about 1.3-1.4 points on every trigger.
- **Round two**, both of the leads chosen after seeing that:
  - Index book: their lead holds with any single selloff left out.
  - Your 30 real funds, 2024-26: +VOL/POS was ahead on 59-68% of purchases but behind on the average on two of
    three triggers.
- **Verdict:** not proven; a forward test is the only clean check left.

### 🔬 Research — trend-tape weights on Vyapti washout buys: behind Equal Weight, ERC and HRP on every trigger
No change to the app. The record is in `research/trend_weight_deploy.py` (pre-registered, run once).
- **The idea:** buy the ETF book on the breadth study's monthly washout triggers (A/D < 0.3, Relative or Custom
  Breadth < 0.42), each sleeve weighted by its Anumaan trend tape over the total.
- **Negative trends:** the literal rule shorts falling sleeves and blows up when trends cancel out. Tested instead:
  positive trends only, uncapped and under the 10% cap, and all sleeves shifted so the weakest gets nothing.
- **Result:** XIRR 13.95-14.31% against ERC's 14.90-14.95%. Each tranche was ahead of the best of the three styles
  in only 17-27% of purchases, and the lead in no case was significant.
- **Why:** at a washout the sleeves trending least recovered most (trend's rank against the later return averaged
  −0.16), so the tilt bought gold and US equity and skipped the midcap, PSU-bank and realty rebounds.

### 🔬 Research — style hunt, round seven: twelve signals combined, signs from theory; better rebalanced, not held
No change to the app. The record is in `research/style_hunt7.py` (pre-registered, run once).
- **The idea** (Rapach, Strauss & Zhou 2010): predictors that each fail out of sample can work averaged together,
  because averaging cancels their instability. Round five's twelve signals, each signed as its paper says, averaged
  with equal weights and used to tilt ERC; nothing fitted to the data.
- **Monthly rebalanced, the most consistent result of the series:** ahead of Equal Weight, ERC and HRP on CAGR,
  SIP XIRR and Sharpe in all three eras of the ETF book; 15.28 %/yr and Sharpe 0.77 over 2012-26 against ERC's
  14.91 and 0.73 (p 0.09). It missed the bar on max drawdown by 0.2 points (−30.2 against HRP's −30.0).
- **Failed the point-in-time test:** bought and held, ahead of the best of the three from 27-34% of ETF-book starts
  and 18-25% of the live starts. The edge is a small monthly one that compounds when the tilt is refreshed and goes
  stale in a book held for a year. On the fresh global book its Sharpe led (0.63 against 0.59) but its return did
  not.

### 🔬 Research — style hunt, round six: follow what has been working; nothing persists
No change to the app. The record is in `research/style_hunt6.py` (pre-registered, run once).
- **The logic.** Round five found every signal's sign flipping between 2012-18 and 2020-25. A rule that follows
  the sign could still work if the flips are slow, as the anomaly-momentum, factor-momentum and style-momentum
  literature claims (Seyhun & Xu; Gupta & Kelly; Chen & De Bondt; Haddad, Kozak & Santosh) and "Factor timing is
  hard" (Asness et al.) disputes. So persistence was measured on 2012-18 before any style was judged.
- **Both screens failed.** A signal's last-12-month record did not predict its next month (t 0.08); the best of
  Equal Weight, ERC and HRP over the last 12 months did not lead the next (−0.02 %/month, t −0.30).
- **The two follow-the-record styles,** run for the record, were ahead of the best of the three from 0-21% of
  starts on the ETF book since 2020 and 0-7% of the live starts.
- **Six rounds:** on this book the ordering of the sleeves' returns, of the signals and of the styles is, at
  these horizons, indistinguishable from noise; no price-based style can be expected to beat the best of the
  three from most starts.

### 🔬 Research — style hunt, round five: twelve forecasting signals screened first; none survives, none kept its sign
No change to the app. The record is in `research/style_hunt5.py` (pre-registered, run once).
- **The logic.** Bought and held, a style beats a baseline only if the funds it overweights go on to earn more:
  its tilt must forecast returns across the funds. So this round screened forecasting signals before building a
  style: twelve from the literature (12-1, 12-7 and 1-month momentum, trend, 52-week high, smooth-path and
  residual momentum, low beta, low volatility, lottery avoidance, seasonality, delayed reaction to the market),
  each on its own, for rank correlation with the next 12 months' returns across the 21 ETF-book sleeves in
  2012-18, with a corrected bar (Newey-West |t| ≥ 2.81). Survivors would have formed a tilt on ERC, judged only on
  2020-26, the live 30 funds and the fresh global book.
- **None survived.** Nearest: one-month industry momentum (t 2.54) and the 52-week high (t 2.19).
- **After the fact, and deciding nothing:** every signal that leaned positive in 2012-18 turned negative in
  2020-25 (low volatility +0.18 → −0.14, 52-week high +0.19 → −0.09, residual momentum +0.15 → −0.14). On this
  book no published predictor kept its sign, which is why the low-beta leaning styles (HERC, BAB) won the long
  run and lost the live test.

### 🔬 Research — style hunt, round four: seasonality, residual momentum, low beta, mean-variance; no winner
No change to the app. The record is in `research/style_hunt4.py` (pre-registered, run once, round three's tests
unchanged).
- **Five styles:** same-calendar-month seasonality (Heston & Sadka 2008), residual momentum (Blitz, Huij &
  Martens 2011), long-only betting against beta (Frazzini & Pedersen 2014), long-only maximum Sharpe from sample
  means (Zakamulin 2025), and risk budgets set by momentum (after "Risk-Budgeted Mean-Variance", 2026).
- **None passed.** The nearest of all four rounds is betting against beta: on the ETF book 2012-26 it beat Equal
  Weight, ERC and HRP on CAGR (15.55 %/yr against ERC's 14.91), SIP XIRR, Sharpe (0.81 against 0.73) and max
  drawdown, in every era, and from 68% of the starts held to the end (p 0.0103, just outside the 0.010 bar). On
  the live 30 funds it never beat HRP from any of the 28 starts.
- **Why:** it leans to the sleeves the Indian block moves least with (gold, the US indices, silver), the same
  lean as HERC, less concentrated; that lean paid over 2012-26 and has not paid since September 2024. Kept on
  record to re-test as fresh data accrues.
- Residual momentum and the mean-variance book beat every baseline on the fresh global book (9.26 and 8.33 %/yr
  against 7.72) but not on the ETF book.

### 🔬 Research — style hunt, round three: six more literature styles on the point-in-time test; no winner
No change to the app. The record is in `research/style_hunt3.py` (pre-registered, run once).
- **Six styles not tried before in this repo,** each building its book from prices alone: Schur-complementary
  allocation (Cotton 2024), downside risk parity (ERC on the semicovariance), a 52-week-high tilt of ERC (George &
  Hwang 2004), frog-in-the-pan momentum (Da, Gurun & Warachka 2014), ETF industry momentum (Moskowitz & Grinblatt
  1999), and an average of Equal Weight, ERC and HRP (Tu & Zhou 2011).
- **The bar included the owner's point-in-time test:** from every start, the book bought and held, against the
  best of Equal Weight, ERC and HRP from the same start, on the ETF book (12 months, and to the end) and on the
  live 30 funds (28 starts since September 2024, held to 22 December 2026); plus the long run on the ETF book and
  a fresh global book.
- **None passed.** The best long-run record, the 52-week-high tilt (14.85 %/yr, Sharpe 0.74 against ERC's 14.91
  and 0.73), is within noise of ERC (p 0.37). On the point-in-time test no candidate was ahead of the best of the
  three from more than 41% of starts with a positive average margin; frog-in-the-pan reached 50% of the live
  starts at a −1.21 point average margin. The two momentum styles beat every baseline on the fresh global book
  (9.2 and 9.0 %/yr against 7.7) but not on the ETF book.
- **Why the test is hard:** the best of the three is a different style from different starts (on the ETF book
  held 12 months, Equal Weight 43%, HRP 29%, ERC 28%), so no single style, existing or new, beats it from most
  starts unless it holds a different book, and different books here won big from some starts and lost big from
  others.

### 🔬 Research — style hunt, round two: six literature styles that group the book themselves; no winner on a fresh book
No change to the app. The record is in `research/style_hunt2.py`, pre-registered and run once. Six styles from
the literature need no hand-made groups: HERC (Raffinot 2018) with clusters found by López de Prado's ONC, the
minimum correlation algorithm, adaptive asset allocation, elastic asset allocation, HERC with a trend filter and
Clare et al.'s momentum-with-trend. They ran on the ETF book and on a fresh 19-fund global multi-asset book (US
sectors, Treasuries, credit, world equity, REITs, commodities, gold, silver; 2008-26) that no study here had run.

- **No winner.** No style beat EW, ERC and HRP on all four measures on the fresh book.
- **HERC on the ETF book is the strongest result of the series, but it does not carry over.** It finds India /
  US / metals with no list and beat all three in every era: 2012-26 CAGR 16.14 vs ERC 14.91, Sharpe 0.83 vs 0.73,
  +1.02%/yr over ERC (t 2.04). On the fresh book it trails ERC (−0.15%/yr) and EW (−1.14%/yr).
- **Trend and momentum styles cut drawdowns** (EAA −10.6% vs −29 to −40% on the fresh book) but gave up return.

### 🔬 Research — a style hunt with cash allowed: group risk parity edges EW, ERC and HRP, unproven
No change to the app. The record is in `research/style_hunt.py`, pre-registered and run once. Twelve candidates,
every parameter a published default: group risk parity (GRP: equal risk across India, metals and US), Faber's
10-month trend filter, absolute momentum, Keller's Protective Asset Allocation and volatility targeting, alone and
combined, with a liquid fund (repo − 0.25) for cash. Judged on a 2020-26 holdout against EW, ERC and HRP on CAGR,
SIP XIRR, Sharpe and max drawdown together.

| Holdout 2020-26 | CAGR | SIP XIRR | Sharpe | Max DD |
|---|---|---|---|---|
| EW | 17.40 | 16.92 | 0.81 | −34.6 |
| ERC | 18.10 | 17.43 | 0.92 | −30.7 |
| HRP | 17.29 | 15.95 | 0.89 | −30.0 |
| **GRP** | **18.59** | **18.20** | **0.95** | **−29.97** |
| ERC · 10-month trend filter | 14.24 | 12.95 | 0.96 | −10.5 |

- **GRP beats all three on all four measures in the holdout, but is unproven:** Sharpe test p 0.40 (bar 0.0042),
  drawdown lead 0.08 points, behind in 2012-15, and level with ERC over 2012-26 (0.00%/yr, t 0.01).
- **The trend filter is a different product, not a winner:** drawdowns of 10-12% instead of 30-35% at the same
  Sharpe, for 3-4 points of CAGR.
- **Absolute momentum, PAA and volatility targeting did not help.** Probability of backtest overfitting: 0.65.

### 🔬 Research — buying the ETF book once a month on a breadth washout (A/D, Relative and Custom Breadth): no timing edge
No change to the app. The record is in `research/etf_breadth_deploy.py`, pre-registered before the runs and run
once. It replaces an earlier version that bought on every session below the line; at the owner's request that
version's results are no longer in the record (they remain in git history).
- **The program.** Three Vyapti breadth lines on the whole market (India Market · NSE ALL, from the bhavcopy
  archive): A/D below 0.3, Relative Breadth below 0.42 and Custom Breadth below 0.42. In each calendar month, the
  first session a line closes below its level, every style (EW, ERC, HRP) curates the 21-sleeve ETF index book
  from the past 400 sessions, and ₹1 lakh buys it at the next close. Nothing more is bought that month. Every
  tranche is held to 2026-12-17. That makes nine programs:

  | Trigger | Months bought (of 126) | Money in per style | Holding at the end |
  | --- | --- | --- | --- |
  | A/D < 0.3 | 99 | ₹0.99 crore | ₹2.19-2.21 crore |
  | Relative Breadth < 0.42 | 73 | ₹0.73 crore | ₹1.57-1.59 crore |
  | Custom Breadth < 0.42 | 94 | ₹0.94 crore | ₹2.07-2.09 crore |
- **The controls.**
  - every circular shift of the trigger calendar (2,569);
  - the same months with a random day in each (10,000 draws);
  - random months, one day each (10,000 draws);
  - the same flows into Nifty 50 and Nifty 500;
  - a monthly SIP of the same money.

  Holm's correction runs across the nine programs.
- **H1, timing: not supported.** XIRR is 14.67-14.95% across the nine programs. Each is within 0.13 points of its
  shifted calendars' median (p 0.44-0.70) and within 0.10 of a monthly SIP (14.77-14.98%). The year after a
  trigger was 0.4-2.9 points *worse* than after an average day, most of all on Relative Breadth (not significant).
- **H1b, the day within the month: not supported.** A random day in the same months did as well (p 0.26-0.75).
- **H2, over Nifty 50: a lead, not significant.** Nifty 50 on the same flows returned 10.59-10.87% (1.73-1.78×
  against 2.15-2.24×). The daily time-weighted gap is +1.8 to +2.1%/yr, with t at most 1.05.
- **H3, ERC and HRP against EW: the same return, shallower drawdowns.** The difference is −0.25 to +0.07%/yr.
  Maximum drawdown is −30% for ERC and HRP against −34% for EW.
- **H4, dose: not supported after Holm.** Deeper readings lean better on A/D and Relative Breadth (ρ about −0.2,
  Holm 0.30-0.38) and the other way on Custom Breadth (ρ +0.17). The first reading below a line is usually just
  below it, so the deep bands hold 4-11 tranches.
- **The holding, in eight families of measures.** The three triggers' holdings differ only in size.
  - Weight geometry: all 21 sleeves held, effective N 17-20.
  - Risk: one principal component carries 75-91% of the variance, so 21 positions are about 1.4-2.1 independent
    bets. Lower-tail dependence with Nifty 50 is 0.8.
  - Factors: a five-Indian-factor alpha of +2.3 to +3.8%/yr turns into −0.7 to −1.1 (not significant) once gold
    and US equity are added. The lead over Nifty 50 is what the book holds, not when it bought.
  - Brinson-Fachler: ERC and HRP gain on allocation to gold and US equity and give it back on selection inside
    Indian sectors.
  - Information: transfer entropy runs from prices to breadth, not from breadth to prices.
  - Dynamics: variance ratios and Hurst exponents read a random walk.
  - Topology: the correlation network is a tree with no real cycles.
  - Liquidity: the thinnest fund needs at most about 2 days to exit at 20% of its traded value.
- **Verdict.** Buying once a month on the first breadth washout is a monthly SIP by another name. None of the three
  lines picks a better month or a better day. The styles' lead over Nifty 50 comes from gold and US equity,
  whichever trigger bought it.

### 🔬 Research — a style picked from the regime: no selector beats the existing styles
No change to the app. The record is in `research/regime_select.py`.
- **The idea.** Drop the style choice and let the regime choose it. Each month the app's own regime read (the
  eight factor scores and the seven labels from the Regime tab) picks one style from a pool:
  - the shipped three (EW, ERC, HRP);
  - the three plus Anumaan Tree;
  - the four plus the best four styles from the earlier searches.
- **The selectors.** 20 selectors were fixed in advance:
  - the obvious rule: bull → Equal Weight (or Tree), chop → ERC, bear → HRP;
  - maps from regime to style learned on 2007-19 Nifty and Dow and then frozen;
  - maps relearned each month from the past only.

  The bar was set before the run: ahead of the best of EW, ERC and HRP in every out-of-sample cell, and t ≥ 2.81
  across the 20 selectors.
- **Why it cannot work: the regime does not say which style wins next.**
  - Read monthly, the regime state holds into the next month only 30-44% of the time, against 33% by chance.
  - The factor scores do not forecast any style's lead out of sample (R² −0.11 to +0.05).
  - On Nifty the link runs backwards: Equal Weight trails the other styles in bull months and leads them in bear
    months.
  - The Dow's pattern sits in chop months instead.
- **Result (holdout run once): none passes.**
  - The obvious rule loses on every universe (t −2.34).
  - The best frozen map maps bull and chop months to Tree and bear months to Equal Weight. Its t is 1.39, and it
    trails on the Dow's actual members (−0.40%/yr).
  - The highest t is 2.26, from a monthly-relearned map over the wide pool, and it lost Nifty to 2013 (−2.36).
  - Every selector that can hold Tree does worse than holding Tree all the time on the Dow's actual members and
    Nifty Next 50. The switching takes return away.
  - The wide pool's apparent gains belong to one member's swings: +8.1 on Nifty from 2020, −4.1 on the actual Dow.
  - Of the gap a perfect-hindsight picker opens over the best fixed style, the selectors recover −10% to +9%.
- **SIP.** The best frozen map wins 67-86% of 5-year SIPs on today's constituents and the ETF book, as plain Tree
  does, and 18% on the Dow's actual members. Its XIRR is within 1.7 points of plain Tree's everywhere.
- **Verdict.** A selector can be built, but it does not beat the existing styles, and the reason is the regime
  read itself, not the selector's design. The regime stays context, as the app already says, and the user keeps
  the style choice.

### 🔬 Research — the spectrum count: no edge
No change to the app. The record is in `research/spectrum_count.py`.
- **The idea.** Every Anumaan tape gets a count on its own negative-to-positive scale, and they sum to one
  composite per name from −11 to +11. The tapes are the ladder (−4 to +4), the trend tape (−3 to +3), the
  histogram (−2 to +2), the risk tape (−1 to +1) and risk momentum (−1 to +1). The histogram's count follows
  the script's column colours: solid or faint, green or red, and neutral when the trend does not back the
  move. Each name's weight is its composite over the total. With counts on both sides of zero, two readings
  were run, both at 30 names:
  - **Whole spectrum:** weight in proportion to the count plus 11, so every name holds something.
  - **Positive side only:** names at or below zero hold nothing.
- **Result: both fail every test.** The whole-spectrum version trailed the best of EW, ERC and HRP on every
  universe: Nifty −1.54%/yr, Dow −0.22, ETF book −1.43, with Nifty and Dow combined at t −1.47. The positive
  side shrank to one or two names in sell-offs and lost more: Nifty −3.04, ETF book −3.00.
- **SIP.** The whole-spectrum version beat Equal Weight's SIP in only 20-55% of 5-year windows. On the Dow's
  actual members the positive side trailed DIA (10.47 against 12.16).
- **Verdict.** Counting the histogram changed nothing. The series stays closed and no style ships.

### 🔬 Research — every idea of the series on the ETF book, lump sum and SIP: the series closes
No change to the app. The record is in `research/etf_all.py`.
- **What was run.** All 66 configurations from the eight studies, unchanged, on the ETF book rebuilt from
  its indices: 21 sleeves, 2011-26. The studies were the v14 search, Anumaan-HRP, v15, midline, rung count,
  daily count and custom HRP. The rule that closes the series was fixed before the run: a configuration
  needed t ≥ 3.17 over the best of EW, ERC and HRP, a lead in two of three eras, and an SIP that beats Equal
  Weight's in most 5- and 10-year windows.
- **Result: none passes.** The highest t was 1.02 (Anumaan Tree), short of even an uncorrected 1.645. Five
  of the 66 finished ahead of ERC, the best baseline, by +0.25 to +0.64%/yr. Every study but the custom HRP
  averaged behind it, and daily count was furthest behind at −3.63.
- **SIP.** 61 of the 66 beat NIFTYBEES (SIP return 10.91%/yr), but only 10 beat ERC's 14.86. The shipped ERC
  already captures what beats the Nifty in an ETF SIP, which is gold, silver and US equity held beside the
  Indian sectors.
- **Correction.** After the run it emerged that daily count's three proportional ·15 configurations had run
  on the full book. They were rerun at 15 names and the correction is disclosed in the record; neither
  version is near the bar.
- **Verdict.** No new style ships. Pragyam keeps its styles as they are, and the record stays in `research/`.

### 🔬 Research — Anumaan Tree on the ETF book, and as a monthly SIP against the index funds
No change to the app. The record is in `research/sip_test.py`.
- **ETF book as listed.** Yahoo has prices for most of the 30 funds only from 2021-25, so the test covers 27
  funds and 25 months (2024-09 → 2026-09). The tree made 6.15%/yr, against Equal Weight 5.20 and HRP 7.56.
  That is −1.41 behind the best of the three, and too short to judge.
- **ETF book through its indices.** The funds were swapped for the indices they track, giving 21 sleeves
  over 2011-26. The tree made 14.40%/yr, against Equal Weight 12.73, ERC 13.76 and HRP 13.37. It was behind
  the best in both pre-2020 eras and +1.64 ahead from 2020. Over the full span it led Equal Weight by
  +1.26%/yr (t 1.24) and ERC by +0.66 (t 1.02), so neither lead is significant. The lead came from giving
  Nasdaq, S&P, gold and silver their own branches (27-28% of the book against Equal Weight's 19%), not from
  trend skill inside the Indian sectors.
- **SIP: one unit a month, compared by XIRR.** On today's constituents the tree beat every index fund by 7-16
  points, but Equal Weight of the same names also beat them by 5-11 points; that gap is survivorship. The
  tree's own share over Equal Weight was +1.0 to +1.8 points.
  - **Dow's actual members (2019-26).** This is the only stock test free of survivorship, and the tree does
    not beat the benchmark: 12.06 against DIA's 12.16 and Equal Weight's 12.87. It won 18% of 5-year SIPs
    against DIA and 9% against Equal Weight. Its lump-sum lead there comes from one year, 2020.
  - **ETF book through its indices (2011-26).** The tree beat the Nifty: 15.71 against 9.75 for the price
    index and 10.91 for NIFTYBEES. It won 85% of 5-year and 100% of 10-year SIPs. Its own margin over Equal
    Weight was +1.5 points.

### 🔬 Research — Anumaan Tree as an independent style: one fresh test, failed
No change to the app. The record is in `research/fresh_test.py`.
- **What the style is.** The custom HRP's full design, frozen, read on its own: Equal Weight with about a
  fifth of the book moved toward each name's risk-adjusted trend, neutral to volatility, away from names
  stretched outside their cones, spread across risk groups.
- **The test.** Pre-registered and run once on two universes no study had loaded: today's Nifty Next 50
  and 60 random S&P 500 names outside the Dow, 2005-26. Over the full span it beat the best shipped style
  on both (29.8 against 27.8 %/yr; 19.3 against 18.4) at slightly lower volatility than Equal Weight, but
  trailed it in three of six era cells, and its significance was t 1.60 against 1.645 (first printed as
  2.01 by a date-alignment error, corrected in the record).
- **Survivorship, measured.** Its post-2020 gains came from five names a universe (Adani Green alone
  supplied most of the Nifty Next 50's). On the S&P set, every point of its edge came from names before
  they joined the S&P 500 (+13.7 points, Tesla and Super Micro above all); on actual members it lost
  (−4.7). A trend tilt rides the runs that carry names into an index. Not shipped.

### 🔬 Research — a custom HRP built from Anumaan's tapes, not shipped
No change to the app. The record is in `research/anumaan_custom_hrp.py`.
- **The design.** The shipped HRP's algorithm unchanged (single linkage, leaf order, bisection, three
  staggered windows) with its inputs replaced: the tree from the risk and risk-momentum tapes; each name's
  volatility from the trend tape, on volatility's own scale; independence from the correlation of the
  surprise histograms; and the halves' risk share from the stretch ladder instead of equal. With nothing
  replaced, the code reproduces the shipped HRP's weights to 1e-16. The full design and four
  single-substitution versions, pre-registered, the v14 bar with t ≥ 2.326.
- **The result.** The full design beat the best shipped style in four of six cells and on the Dow's
  actual members, but trailed it before 2014 on both indices and on the ETF book (t 0.97). Rejected.
- **Against HRP itself** it won in five of six cells (t 2.41), and +1.31 %/yr on the Dow's actual members.
  The gain comes from the trend tape standing in for volatility: it stops HRP's tilt toward low-volatility
  names and adds momentum, so it raises volatility 8-13 % over HRP's and deepens drawdowns 3-6 points.
  On its own that substitution's gain over HRP was survivorship (−0.20 %/yr on the Dow's actual members).
  The tree, independence and risk-share substitutions alone lost to HRP or matched it.

### 🔬 Research — the daily count and composite-proportional weights, not shipped
No change to the app. The record is in `research/daily_count.py`.
- **The daily count.** Without rungs: each of the four tapes casts one vote a day by the colour it is drawn
  (ladder green or red, trend up, flat or down, risk calm, normal or stressed, risk momentum falling,
  steady or rising), summing to −4..+4, and the same count tallied over the last 21 sessions. Its rank IC
  with next month's return is −0.03 to +0.03 in every era: the same nothing as the rung count.
- **Composite-proportional weights.** Each of the top N names weighted by its composite over the N's
  total, as the app would build it, at 15 and 30 positions, on the rung count, the daily count and the
  tally. None cleared all six cells, against the same-N styles or the full universe. Two faults are
  structural: at 10 positions or fewer the 10 % cap makes every weight 1/N, so the composite only
  selects; and names with a composite at or below zero are dropped, so the book shrank to under five
  names (once to a single stock) in sell-offs, 2008 above all.
- Eight configurations, pre-registered, the v14 bar with t ≥ 2.498; all rejected.

### 🔬 Research — the rung count: Anumaan's four tapes counted, timed by the histogram, not shipped
No change to the app. The record is in `research/count_pulse.py`; `research/anumaan_axes.py` now keeps
the trend tape's three horizons.
- **The idea, structured.** Every rung of the four tapes votes +1, 0 or −1 at the script's own thresholds:
  the stretch ladder's four horizons (above, inside or below their bands), the trend tape's three (quarter,
  half, year: up past +0.5σ, flat, down), the risk tape (calm, normal, stressed) and risk momentum
  (falling, steady, rising). The composite runs from −9 to +9. The surprise histogram is its pulse: the
  count is amplified when the pulse runs against it (a pull-back in a strong name) and damped when it runs
  with it. Five forms were pre-registered: tilts on the count and on the pulse-timed count, maps learned
  from each universe's past by empirical Bayes, and a concentrated top-third book. The v14 bar, t ≥ 2.326.
- **The votes cancel.** The four tapes vote nearly independently, and the sum carries no return: its rank
  IC is −0.03 to +0.02 in every era. The ladder leans to one-month reversal, the other three to nothing.
  The pulse's timing helped in 2014-19 and not since 2020.
- **The near-miss.** The concentrated book beat the best shipped style in three of four 2007-19 cells
  (Nifty 2014-19 by 5.6 %/yr), then lost from 2020: −4.25 %/yr on Nifty, −1.13 %/yr on the Dow's actual
  members, −2.69 %/yr on the ETF book. All five rejected.

### 🔬 Research — the midline regime: Anumaan's midline cross as continuation, not shipped
No change to the app. The record is in `research/midline_layer.py`; `research/anumaan_axes.py` now
keeps the stretch ladder's rung counts.
- **The claim, structured.** A cross above Anumaan's midline (the centre of the cone drawn 10 bars ago)
  continues up while the stretch ladder is green; a cross below continues down. Read as a three-state
  regime per name (UP from a green-ladder up-cross, DOWN from a down-cross, NEUTRAL otherwise, held until
  the next cross), literally and with the down-cross also needing a red ladder. Tested on its own as an
  event study, then as eight portfolios: a standalone book, and a layer on Equal Weight, ERC and HRP
  (UP × 1.5, DOWN × 0.5) applied monthly and daily. Pre-registered, the v14 bar with t ≥ 2.498.
- **No continuation.** Over 2007-26 on the Nifty 50 and Dow 30, green-ladder up-crosses trailed the
  universe over the next 21 sessions (−0.1 to −0.3 %); the strongest down-cross follow-through, −0.04 to
  −0.08 % the next session, is less than half of what a round trip costs. Held day to day, the regime reversed on
  Nifty in 2007-19 (UP names trailed DOWN names by 14 %/yr, t −3.3) and did nothing since 2020.
- **As a layer it costs.** All eight configurations failed every cell. The six layers trailed their own
  style in 35 of 36 cells: 0.5-2.4 %/yr applied monthly, mostly before costs; applied daily, 2.4-5.1 %/yr
  on Nifty and up to 1.2 %/yr on the Dow, about half signal and half trading costs.

### 🔬 Research — the v15 style search: five dynamical ideas, none shipped
No change to the app. The record is in `research/candidates/h_dynamics.py` and
`research/style_search_v15.py`.
- **Five ideas, pre-registered before any run.** A moving-frame oscillator on Anumaan's axes (an
  Ornstein-Uhlenbeck pull back toward a frame drifting with the trend tape); fractal memory (each name's
  Hurst exponent, and the fractional-Brownian increment correlation 2^(2H−1) − 1, deciding continuation
  or reversal); Koopman modes (dynamic mode decomposition of the cross-section); a topological fragility
  switch (persistent homology of the correlation network, switching between a growth-harvesting book and
  HRP); and Kuramoto synchronisation on the owner's trend phase plane. Twelve configurations, the v14 bar
  with t ≥ 2.638.
- **The near-miss that failed on survivorship.** The topological switch, at its declared default, beat
  the best existing style in all six cells on today's constituents (Nifty 50 26.3 %/yr over 2007-26
  against Equal Weight's 20.1) and was significant (t 3.09). On the Dow's actual members since 2020 it
  trailed Equal Weight by 4.07 %/yr: its growth book bets on high-volatility names, which on today's index
  are the survivors and on the members of the day included Nike, Boeing and Intel. Its fragility signal
  also flagged stress after the 2020 crash rather than before it. Rejected; no point-in-time Nifty exists
  to clear its Nifty figures of the same bias.
- **The rest.** The moving-frame oscillator was positive in five of six cells and on the point-in-time Dow
  but missed one cell and significance (t 1.36); fractal memory missed three cells; Koopman and Kuramoto
  failed throughout. The trend-phase coupling between stocks is negative: they disperse from the crowd's
  phase rather than synchronise.

### 🔬 Research — Anumaan-HRP: a multi-dimensional HRP on Anumaan's six axes, not shipped
No change to the app. The record is in `research/anumaan_hrp.py` and `research/anumaan_axes.py`.
- **The idea, structured.** The owner's axes, read from `anumaan.pine`'s own engine: the outer trend tape
  (stretch ladder) as x with the inner trend tape as its rotation, the outer risk tape (risk momentum) as y
  with the inner risk tape (risk percentile) as its rotation, the midline as z with the surprise histogram
  as its rotation. Three geometries were pre-registered: a rigid-body pose on SE(3), phase on the
  3-torus, and a whitened (Mahalanobis) space. HRP's tree was built from a blend of return correlation
  and state distance, with its bisection unchanged. Six configurations, the v14 bar.
- **What the axes hold.** Six axes are about three dimensions: the stretch ladder, the midline and the
  histogram correlate 0.83-0.96 (the last few weeks' move), the trend tape partly apart, the two risk tapes
  a third dimension. Being in a closer state does predict that two stocks move together the next month
  (t −3.9 to −6.1, every geometry, both universes), but by about a hundredth of what past correlation
  predicts. None of the axes predicts next month's return.
- **Rejected.** No configuration beat the best existing style in any 2007-19 cell. The finalist, run once
  on 2020+, trailed in every cell (Nifty −3.48, Dow −3.70 %/yr) and on the point-in-time Dow (−1.58);
  over 2007-26 it trailed Equal Weight by 1.78 %/yr (t −2.03), and plain HRP too, at 1.3x HRP's turnover.

### 🔬 Research — the v14 style search: ten new styles, none shipped
No change to the app: nothing cleared the bar, so Equal Weight, ERC and HRP remain the styles and
Equal Weight the default. The record is in `research/style_search_v14.py` and the two candidate files.
- **Ten styles, pre-registered and committed before any run.** Five on Pragyam's risk engine
  (`pragyam.pine`, copied verbatim from thebullishvalue/Indicator into `research/pragyam_engine.py`)
  and Vaaydo's breadth reading: forecast risk parity, forecast-covariance ERC, the exposure dial, the
  trend tape, a breadth switch. Five from mathematics first: random-matrix-cleaned ERC, maximum
  effective number of minimum-torsion bets, correlation-network periphery, the exponentiated-gradient
  universal portfolio, spectral-cluster parity. Vaaydo's own option-positioning signal starts in
  July 2024 in its data, too short for these eras, and was not tested.
- **The bar.** Beat the best of EW / ERC / HRP in all six cells (2007-13, 2014-19, 2020+ × Nifty 50,
  Dow 30), not trail it on the point-in-time Dow since 2020, and a full-span t of at least 2.576
  (Bonferroni over the ten finalists). Discovery on 2007-19 (22 configurations); the 2020+ holdout run
  once on one finalist per style.
- **All ten rejected.** None beat the best existing style in all four discovery cells; in the holdout
  none passes the six-cell bar, eight trail on the point-in-time Dow, and the largest t is 0.69.
  Spectral parity, the best in discovery (3 of 4 cells), lost every 2020+ cell. Every finalist's
  monthly return is 0.98-1.00 correlated with Equal Weight's: a weighting rule moves a book of names
  this correlated within noise of 1/N.
- **The research panels rebuilt** (2006-2026) reproduce the recorded baselines: Nifty 50 Equal Weight
  20.10 %/yr, ERC −0.49 against it, volatility 22.2 / 20.1 / 18.8.

## [14.11.0] - 2026-12-31
### 🗑️ Removed: Trend Reversal and Twin Engine
- The styles are Equal Weight, ERC and HRP again, and their books are unchanged. The two removed styles are gone from the
  style list, the Style Comparison, the Configuration page and the documentation.
- A saved choice of either style falls back to Equal Weight. A bookmarked link to one opens the start page.
- The research is kept. Scripts that rebuild either style through `nco.py` stop with an "unknown method" or missing-name
  error now; run them from 14.10.1 (commit 889574d).

## [14.10.1] - 2026-12-31
### Fixed
- **The calendar's empty squares are empty again.** The days before the 1st and after the month's last were each drawn in a
  blue box, from 29 December. Only the highlighted day has a ring now.

## [14.10.0] - 2026-12-31
### Added
- **A fifth style, Twin Engine.** Half the money goes to twelve names with a strong trend that move apart, half to the
  most diversified mix. It is meant for the ETF list and to be rebuilt every month, on any day, and usually holds
  about 18 names. Pick it under Weighting method; it also joins the Style Comparison beside the others.
- **What it has done, on the Configuration page:** 19.6% a year against 18.2% for ERC on the ETFs' indices in 2017-26,
  with a smaller worst fall. The page also says the lead is small enough to be luck, and that on US industries it only
  matched Equal Weight. Research: `research/twin_engine.py`.

Books of the other four styles are unchanged.

## [14.9.0] - 2026-12-30
### Changed
- **The app opens in Slate.** It is the default in every app of the family, first on the switch, and what the browser draws before the page.
  Paper is one press away and stays chosen in the browser that chose it.
- **The look an earlier version kept is not used.** The old default was written down for everyone, chosen or not, and
  would have hidden the new one. Whoever wants Paper chooses it once more.

### Fixed
- **A number box's − and + are seen in both looks when they are off,** at the end of the box's range. They took their
  colour from the browser's own theme and were lost on the look that theme is not. A heatmap's ticks and
  the loading ring took theirs there too.

## [14.8.0] - 2026-12-29
### Changed
- **A page changes in one cut.** Each change went through an empty screen, with the footer thrown up it and the parts of the new page
  arriving one by one; the appearance changed in as many stages. Now the old picture stays until the new one is drawn,
  then gives way to it. Nothing fades or slides.
- **The menu marks a page at the press,** not when the server answers.
- **Nothing is washed out while it works.** A slow press faded the page to a third and back. It stays as it is; work past half a second
  is said by one still line at the top edge.
- **The first picture is light.** The app opened white, then black, then light.
- **A chart costs the browser far less to draw.** Some of the stylesheet's rules made it re-read the whole page for every label.
  They are written another way and look the same.
- **The appearance is changed by one drawing of the page.** Each press drew it twice, first in the old colours.
- **Less is sent.** The stylesheet goes without its notes, near half of it, and what the server sends is compressed.
### Fixed
- **A number being typed is not covered** by "Press Enter to submit form".

## [14.7.1] - 2026-12-29
### Changed
- **The band at the top shows more than one thing.** Beside the date it now gives the capital deployed and the regime.
  On a phone they stand on two short lines.
### Fixed
- **The footer stays in one place.** It stood wherever the page ended, so on a short page it was part way up the screen. It now
  rests at the bottom of the screen there, and at the end of a longer page.

## [14.7.0] - 2026-12-29
### Added
- **The band at the top says where you are.** With the sidebar folded it was empty. It gives the page's name, and once the
  summary bar has scrolled away it shows the universe, the date and the style,
  with a button back to the top. On a phone it keeps to what fits; a warning goes first.
### Fixed
- **The » that opens the sidebar can be seen on Paper.** It was drawn nearly white.

## [14.6.1] - 2026-12-29
### Fixed
- **The name at the top of the sidebar has one shape in every app of the family:** the name, then one line under it. That
  line was in wide capitals, broke in two on most sidebars, and came within 5px of the « button. It now gives the
  name in its own script and what the app is; on a tablet's narrow sidebar, the script alone.
- **The « is in the middle of its button.**

## [14.6.0] - 2026-12-28
Every line on the pages was read against the code. Books, weights and scores are the same.
### Fixed
- **The regime counts seven factors, not eight.** Correlation is shown but has no weight. The method note also named an
  "oscillator direction" that the score never reads, and called each bar a contribution when it is the factor's own score.
- **A regime read without all its data says so.** Currencies report no volume, so 30% of the weight is blank and counts
  as 0, which pulls the score to the middle, and the middle is called Weak Bear. A notice and a card now show it.
- **The regime card gives the scores its name covers** in place of a "mix" that nothing used.
- **Landing page:** risk estimates use the last 252 sessions; it said 375 days.
- **Expected volatility** was called "what the allocator targets"; no style targets it. The note on the largest risk share
  said that above 3× one holding carries the book's variance; in a book of 30 that is a tenth of it.
- **Risk Profile:** the note took any red for a name off target. Colours are ranks, so there is always some red.
- **Market sensitivity and up and down capture are no longer green, amber or red.** They are not gains or losses.
- **Differences in return are in points.** "Added +1.42%" is now "added 1.42 points".
- **Risk Contribution's hover shows percent signs.** It read "Capital: 3.74".
- **Errors are told in plain words** on every page, with what to do next; the technical text goes to the log.
### Changed
- **No line stands loose on the page.** The notes under tables and charts are now a short list of terms inside the same
  panel, and the long-run record has a panel of its own.
- **Plain names:** Equal split (was EW Shadow), Return and Risk, Groups, Independence, Worst fall, Bad day, Worst days.
- **Style help in the rail** is five short lines; each style's record is on Configuration.
- **Broker Sync:** files not read, repeated orders, missing holdings and other orders left in a file are notices.
- **Regime history** says how long the current regime has held, and what came before it.

## [14.5.3] - 2026-12-28
### Fixed
- **The note behind the small ? on a card is whole.** On a phone the left card's note ran up to 79px off the page. A
  note is now a little wider than its card, wherever the card stands.

## [14.5.2] - 2026-12-28
### Fixed
- **The log keeps to those who use the app.** Streamlit runs the app by itself every few minutes to see that it works, and
  each time read as a new visitor. The check is now said once, under the session `self`, and again only when its answer
  changes.

## [14.5.1] - 2026-12-28
A second pass over 14.5.0. Books are the same for the same prices.
- **Futures and currencies, early morning in India:** the next session's bar is already dated tomorrow, and was taken
  as finished. It now waits for its close, in the book's prices and on Performance.
- **Broker Sync:** one malformed entry in an uploaded file took the whole result down, downloads included. It is now
  left as it was and the rest is synced.
- **Checked and correct:** the prices and indicators of a date do not change when later data is added, but for the
  constant rescaling of prices before an unadjusted demerger; RSI and moving averages match separate versions.

## [14.5.0] - 2026-12-28
An audit of the whole system: every module read, the maths checked against independent versions, each fault
reproduced before it was fixed. **No weight or unit count changes** for the same prices (48 books compared with 14.4.0).

### 🐛 Fixed — Performance
- **Up and down capture were wrong.** They divided growth factors, not returns: a book that moved twice as much as the
  market read about 125% up and 75% down instead of about 200% for both, so losing more than the market looked like
  losing less. They now set the book's average return on the benchmark's rising (falling) days against the benchmark's
  own. With no such day the tile shows a dash.
- **A book dated on a weekend or a holiday is measured from the close it was priced at.** It started at the next
  session and left the first move out: up to 0.9 points on three ETF books. The same holds for a book built before the
  day's close was in.
- **The last day is the last finished session.** Today's close was never counted, even after the market shut; and
  between midnight and 02:30 IST a US session still trading was counted as closed.
- The page now says that an index benchmark leaves dividends out while the book's prices include them.

### 🐛 Fixed — Holdings and Configuration
- **Books of more than 40 holdings:** the risk charts drew 40 bars but took the equal share as 1/40, so the line and the
  red bars were wrong. They use the whole book's equal share, show the 40 largest and say so.
- **Risk Balance** left out holdings with a negative risk share (hedges).
- The table's caption said every style controls the gap between risk and weight; only ERC does.

### 🐛 Fixed — prices
- **NSE closes count from 16:00 IST, not 15:30.** Stocks with futures get their close from an auction that ends at
  15:40, and the feed runs behind it.

### 🐛 Fixed — Broker Sync
- **A sell order is left as it was.** It received the book's units as if it were a buy.
- **A holding ordered more than once** across the uploaded files is named: each order carries its full units.

### 🔧 Smaller
- The log names the style on each page line, and "service recovered" only after an outage.
- A web table with an unnamed column no longer loses the list of an index's members.

### ✅ Checked and correct
Ledoit-Wolf against a term-by-term version (1e-13), ERC against an optimiser (1e-9), HRP and the trend tape against
separate implementations (exact), 3,000 position caps, 224 books for cash, cap, whole units and risk shares.

## [14.4.0] - 2026-12-28
### Added
- **The terminal says what was done with the app**, one line for each thing, always in the same columns: time, session, page,
  event, result, time taken, facts. Visits, pages, settings, runs, prices and how far they reach, the export, the basket and
  failures. A click that changes nothing adds no line, and nothing private is written.
### Fixed
- **An update no longer breaks a page that is open.** Streamlit dropped the app's code file by file while pages were still
  reading it, and a page could fail with a KeyError. Changed code is now read all at once, one page at a time.

## [14.3.2] - 2026-12-27
### Fixed
- **"Today" is India's date in the last places that took the server's**: the date on a regime with too little data to read, the snapshot
  tool's own date fields, and a run's number. The app's pages had it right already.

## [14.3.1] - 2026-12-27
### Fixed
- **The rail matches the family.** Its field labels are in the small capitals of the other apps, and the button that closes it is 42px wide;
  at 58px it lay over the end of the name.
- **A Custom List file that cannot be used says why**: no Symbol column, not a readable file, or an Excel file on a server that cannot open one.
  A column headed "symbol" or " SYMBOL " is accepted.
- The notes on risk say when a bar turns red: more than 15% over an equal share.
- Hovers over a heatmap or a bar name it once, with its unit.
- **Wide tables**: a text column that starts past the edge of the frame runs on one line. Wrapped, it made every row tall for words nobody
  could see yet.
- **A date or a figure is not split at the end of a line.** "to 29 / Dec" and "₹2.72 / L" were. Now the whole of it moves down.
- A list in the cards of the start screen breaks after its dot. A line could begin with one.
- The date field reads day first (15/09/2026), as the rest of the page does.
- The upload box is as tall as its words, which had run out of it.

## [14.3.0] - 2026-12-27
### Changed
- **The page list, after Samhita's.** A page's row is as wide as the fields and buttons under it; it stood 8px in from both sides.
  The open page has a blue icon and a blue, heavier name on a soft ground, and no bar at its edge.
  The titles of the groups stand in line with the rest of the menu.

## [14.2.0] - 2026-12-27
### Fixed
- **A finger passing over a chart scrolls the page.** It zoomed the chart instead, and the page stood still. A tap shows the
  figures until the next touch. To move a chart by finger, press Zoom or Pan in its toolbar; press it again to scroll the page.
  A mouse works as before.
- **An iPhone or iPad no longer enlarges the page when a field is touched.** Safari does so for type under 16px, so under a
  finger every field is 16px. A computer keeps 14px.
- Paper or Slate, tapped again, stays chosen. Neither was marked.
- **The menu under a finger:** its close button works at the first tap, the button that opens it is a full finger wide and stands
  on a bar of its own, and on a small tablet held upright the menu closes once a page is chosen.
- On a tablet a message's title stands over its words, not beside them.

## [14.1.4] - 2026-12-27
### Fixed
- **Turning an iPad in Chrome.** The page could keep the width and height of the way it was held, with the rest of the
  screen blank, also when its tab was in the background at the turn. It now takes the window's own size in one step.
- An address ending in `?turncheck` shows a small box with the sizes the device reports, for checking this on a real one.

## [14.1.3] - 2026-12-27
### Fixed
- **Section titles are drawn at the weight they were made for.** They asked for 650, which was not loaded, and came out as 700.
- **₹, ▲ ▼, ≈, → and the name in Devanagari look the same on every device**, on the page and in tables. Neither face's usual files have them, so each device drew its own.
- **The family skill** checks both: every weight is loaded, and every sign has a face.

## [14.1.2] - 2026-12-27
### Fixed
- **Charts group figures as the page does.** A scale or a hover reads 1,30,000, not 130,000.
- A chosen item in a list shows its whole name where there is room, and a message stands level in its box.
- **The family skill** has what Samhita's pass taught.

## [14.1.1] - 2026-12-27
### Changed
- **The risk map has one row per holding.** It was the other way round, and past a dozen holdings the figures ran into each other.
- The correlation map's scale stands above it, so a phone keeps the plot's width.
- Bull, Chop and Bear stand in the regime chart's margin. The score ran through them.
- **The family skill** has what this pass taught.

### Fixed
- **A figure is never cut in two.** On a 1280px laptop a long rupee amount dropped its last digit to a second line, and on
  a phone its sign stood alone above it. The row now takes the size at which its longest figure fits.
- A line never starts with a dot, and a plus or minus stays with its rupees.
- Greek letters keep their case in headings: σ had become Σ, which means a sum.
- A table one or two rows longer than its panel is shown whole, and an empty cell reads "—".

## [14.1.0] - 2026-12-27
### Changed
- **Easier to read, in both appearances.** Text stands at 7:1 or more against what it sits on (it was 4.5:1).
  Nothing is set under 12px: labels are 12, figures and tables 14, explanations 16. Pages are a little longer
  for it.
- **Cards you can see the edge of.** They stand clearly off the page in Slate and in Paper.
- **Four colours that mean something:** green up, red down, amber caution, blue for the app itself. A
  direction is never colour alone: the figure carries its sign or arrow as well.
- **The header is in order at every width.** What it is, its value and its status stand in one band, the facts
  in a row of cells under it. On a wide desk all of it is one line. The parts used to drop wherever the room
  ran out.
- **A chart's head is in order too.** Its words stand at the left and its status in the right corner, and a
  line of phrases breaks at a dot.
- **One ring on a list you are using.** A small blue pill stood beside the chosen values: the focus ring of
  the hidden typing field.
- The benchmark's line is ink, so it is not mistaken for the book's.
- **The family skill** has these rules, and a check for each fault found by eye.

### Fixed
- On a phone, figures stand two to a row, the first across both when the number is odd.
- A table longer than its panel ends half-way down a row, so it is plain there is more.
- **The tape can be paused** with its own button. It stopped only under a mouse, so a tablet could never stop
  it.
- Chart text that was set at 9 to 11px is 12.
- Figures on the risk heatmap read at every depth of colour.

---

## [14.0.0] - 2026-12-26

The user experience, rebuilt from measured sessions. `docs/VISION.md` has the principles, the findings and the before
and after. No allocator change: books are identical to v13.5.2.

### Added
- **The address holds the run** (date, style, universe, index, positions). Refresh, bookmark and shared links rebuild
  the book. Values are checked against what the rail accepts; a Custom List has no address (`ui/session.py`). Without
  one, the choices kept since 13.5 apply.
- **The capital and the number of positions survive a refresh**, kept in the browser. The capital is never in the
  address.
- **Excel and CSV download** on Holdings (`export.py`): settings, holdings, notes, regime and the other styles' books.
  Text that a spreadsheet would run as a formula is stored as plain text.
- **One-click tests:** 3 months, 6 months or 1 year ago, on a Performance page with nothing to measure yet.
- **Headline figures on Performance:** book return, market return, difference, worst fall, volatility.
- **Price date** in the bar when the last close is older than the date asked for.

### Changed
- **One price download per run instead of two.** The regime reads the last six months of the risk panel; its history
  chart now covers six months. The reading itself is unchanged.
- **Regime history computed about six times faster**, with identical output.
- **A failed or interrupted run** keeps the previous book and shows one message with a cause, a remedy and buttons. It
  used to leave a blank page.
- **The bar** names the universe, date, holdings, amount deployed and regime. The five tiles are on Holdings only, and
  notes fold to one line on the other pages.
- **Amounts** are in lakhs for rupee books, in dollars for US and crypto books, and carry no sign where prices mix
  currencies.
- **Run Analysis stays on screen** at any height, and is disabled for a Custom List with no file.
- **Phones:** the rail starts closed and closes after a run; chart buttons no longer cover the
  legend.
- **Page addresses** are `/performance`, `/regime`, `/broker-sync` and `/configuration`.
- The tagline says "Daily Closing Prices" instead of "Live NSE Data": prices are Yahoo's daily closes, and not only
  from NSE. It also names Trend Reversal in full instead of by its code, REVERSAL.

### Fixed
- An upload control with no name; the tape read out twice by screen readers.
- Performance figures now carry their unit.

## [13.5.2] - 2026-12-26
### Changed
- **A refresh keeps the weighting style, the universe and its index.** It used to come back at the default.
  Unlike a date it stays until you change it. The names of an uploaded list are not kept: a Custom List asks
  for its file again.

### Fixed
- **"Today" is India's date, at any hour.** It was the server's, so where the server keeps UTC the app opened
  on yesterday until 05:30.

## [13.5.1] - 2026-12-25
### Changed
- **A refresh keeps the analysis date.** It lasts until the end of the day it was chosen on: tomorrow the app
  opens on tomorrow's date, not on an old one.

## [13.5.0] - 2026-12-25
### Changed
- **Turning an iPad leaves no blank.** A row of figures that did not fit left the page empty beside it. It now
  divides evenly and fills its row at any width: five as three and two, never one alone. After a turn the page
  also asks Safari to measure it again, for when Safari keeps the zoom of the way it was held.
- **Message boxes have no coloured bar**: a hairline, a faint tint and the title in its colour, in every kind
  of box.
- **Tables sort** by a press on a heading, on the unrounded figure; a second press turns the order round and a
  third gives the table's own back. The first column stays in view when a table scrolls sideways.
- **A refresh keeps the appearance.** It used to come back in Paper whatever had been chosen.
- **The broker files to download** stand together in one panel.

### Fixed
- A table's column headings have their full row (their top 8px were under the band above), and the chosen
  value in a select box stands in the middle (it was 4px high).
- The palest text, the status chips and the main button in Slate now reach the 4.5:1 that small text needs.
- A loss written with its currency sign, "-₹11,800", takes the proper minus in tables.

## [13.4.0] - 2026-12-25
A full audit. The calculation and data defects were reproduced before they were fixed; the wording ones were found by
reading. `tests/test_audit.py` holds 23 offline checks, 18 of which fail on 13.3.0.
### Fixed — data and universes
- **F&O Stocks was silently the Nifty 500** whenever NSE's API refused the request. It now reads NSE's own market-lot
  file (218 stocks) and otherwise fails with a message.
- **Nifty Private Bank, Infra, Mid Select and Nasdaq 100 could not load.** The source addresses had moved.
- **Dow 30 list:** American Express and Alphabet in, Dow Inc. and Verizon out (as of 2026-06-29).
- **Lumber, Polygon, Uniswap and the offshore yuan** used tickers with no usable data on Yahoo. The yuan pair is now
  the onshore USD/CNY.
- **Known gaps, not fixable here:** Yahoo has one day of history for cocoa (`CC=F`) and starts NIFTYIETF on 2026-09-22,
  so cocoa cannot be held on a past date, and NIFTYIETF only by Equal Weight and only since then.
- **A constituent list is never fetched without checking the certificate.** A failed check was retried unverified, and
  those symbols go on to broker orders.
- **A failed download is no longer remembered for an hour** (price panel, regime reading, F&O list).
- **Custom List:** `.BO`, index and futures tickers are left as written; repeats count once; the same names in another
  order are another universe, because Equal Weight keeps the first ones listed.
### Fixed — Performance page
- **Crypto books and single-holding books never loaded.** Crypto was requested as `BTC-USD.NS`.
- **Global custom lists** were requested as NSE stocks and measured against Nifty 50; they now use the S&P 500.
- **Commodity, crypto and currency books** were scored against the rupee risk-free rate.
- **Several benchmarks were wrong or empty.** Smallcap 50 and 100 and Midcap 100 pointed at Yahoo tickers with one day of
  history, which left the page empty; Next 50 was labelled Midcap; Nifty 200 used the Nifty 100; the bank, financial
  and infrastructure indexes fell back to Nifty 50.
- **A book with no index took its benchmark from the rail** when the rail had been changed after the run.
- **Unadjusted demergers and splits** showed as losses (TMPV −40% on 2025-10-14, TRENT −33% on 2026-01-01).
- **Sortino** used the spread of losing days about their own mean, not the downside deviation.
- **Max drawdown** missed a loss on the first day.
- **Crypto is annualised on 365 days**, here and in the ex-ante volatility.
### Fixed — allocator and regime
- **Trend Reversal** no longer reads repeated (dead) closes, and leaves out a name whose quote has stopped. It now lists
  the names without a trend reading, which it dropped without a word. Books without a dead quote are unchanged for all
  four styles (48 of 48 compared). Its research figures were measured without this rule, on liquid stocks.
- **Regime:** a name without a 200-day average counted as below it; a universe without volume read as "divergent"; the
  Correlation factor could only ever say "low". Its weight is 0, so the composite is not affected by that last one.
### Fixed — screen and Broker Sync
- **Broker Sync names what it did not write:** instruments in your file that this book does not fund keep their old
  quantity and are still ordered on import, and holdings that are in no template are not ordered at all. A file that is
  not a list of orders is an error; two files with one name no longer crash the page.
- **Books not priced in rupees say so.** The capital is not converted.
- **Risk Concentration** read differently in the header and in Configuration when a holding had no risk estimate.
- **Names with no price on the date** are listed on every run, not only on the run that downloaded the data.
- **Wrong wording:** Trend Reversal described as an equal split that reads nothing; the regime's confidence and its chart
  band described backwards; "none of its styles forecasts a return".
- Trend Reversal's evidence quotes the figures after the BCG price repair: 15.30% and 11.93% (were 15.34 and 11.98).
### Changed
- `pyproject.toml` pins the Streamlit version `requirements.txt` requires, and lists lxml.
- Second copies of the style and regime tables in `app.py`, unused imports and references to removed features are gone.

## [13.3.0] - 2026-12-24
### Added
- **Trend Reversal, a fourth style.** It holds the names whose Anumaan trend tape is furthest below the universe's
  average, weighted by how far. The tape (anumaan.pine's `T`) is the 63-, 126- and 252-session moves in units of each
  name's own risk forecast, averaged.
  - **Where it comes from:** the tape atlas found one pattern that held through 2016-26: on market-wide washouts,
    the weakest trends rebounded most over the following years. This is the momentum-crash and long-run-reversal
    pattern in the literature.
  - **Evidence, NSE stocks** (the 200 most liquid, point-in-time, delisted companies included, bought on Vyapti
    washouts 2017-26 and held): XIRR 15.34% against Equal Weight's 10.34%, ERC 9.09 and HRP 9.75, ahead of the best
    of the three on 69% of purchases. Without its five largest winners: 11.98% against 10.22.
  - **Limits:** it did not beat the best style on the ETF universe, and over one year it was not ahead. It is a rule
    for stock universes, held for years.
  - **Short books:** only names trending below average are held, so the book can hold fewer names than asked; the
    run log says so.
  - **Wiring:** `nco.anumaan_trend` and `nco.trend_reversal_weights`. Weights match the research rule (29-30 of 30
    holdings in common on nine test dates).

---

## [13.2.4] - 2026-12-24
### Fixed
- **The shared default hover names a bar lying down.** A horizontal bar with no hover of its own was given the
  shared default, which formats the y value: on a bar lying down that is its name, so the hover printed "—"
  where the holding belonged (Samhita's Risk & Return Contribution read "— · −0.10%", fixed there in its own
  chart). The default now reads the figure from x and names the bar, "GOLDIETF: −0.28", so a chart added later
  without a hover cannot fall into it. Upright bars and hand-written hovers are unchanged.

---

## [13.2.3] - 2026-12-24
### Fixed
- **A bar lying down hovers as itself.** A chart of horizontal bars took the shared x hover, which is headed
  by the x value: on a bar lying down that is its own length, so a hover read "7.237" over "Agriculture:
  7.2%". Such a chart now hovers one bar, named. A series named beside its hover reads "Read: −20", as every
  other line does, not Plotly's "Read : −20". Both rules sit in the shared chart helpers.

---

## [13.2.2] - 2026-12-23
### Fixed
- **A chart's hover reads as the family writes.** A date in a hover read as Plotly writes it, "Aug 11, 2026";
  it now reads "11 Aug 2026", "Mar 2026" for a monthly series, with the time for an intraday one, on every
  chart whose axis does not name its own format. A value that rounds to zero no longer carries a sign: "−0.00"
  and "+0.0%" read "0.00" and "0.0%", as in the family's tables. A value in the default hover keeps its
  thousands separator, "13,294.10" as on its axis, not "13294.10". The rules sit in the shared chart helpers,
  so every chart passes through them; they come from Vaaydo 7.5.1's Health chart.

---

## [13.2.1] - 2026-12-22
### 🗑️ Removed — HERC, the fourth style added in 13.2.0
The styles are back to Equal Weight, ERC and HRP; `nco.py`, the app and the README are as they were before
13.2.0. The research (`research/style_hunt2.py`) is kept.
- **Why:** HERC built on the live 30-fund ETF universe at the first session of each month, September 2024 to
  December 2026, and held to 22 December 2026, beat all three styles from 6 of 28 starts, none of them after
  January 2026. From every start since February 2026 (11) it trailed the best of the three by 0.4 to 7.2 points.
- **Cause:** equal risk per cluster gives a small cluster that stands apart a large share of the book. Gold and
  silver form one; at k = 2 they took half the book's risk (2 March 2026: GOLDIETF 10.0%, SILVERIETF 9.7%,
  against HRP's 5.4% and 1.3%). Silver then fell 48% and gold 27%. Its 2012-26 lead on the ETF book came from
  the same concentration paying, and it had already failed on a fresh global multi-asset book. Not re-tuned
  to the 2026 dates, which would fit the test it failed.

## [13.2.0] - 2026-12-22
### ✨ Added — Hierarchical Equal Risk Contribution (HERC) as a fourth style
`nco.herc_weights` (Raffinot 2018, SSRN 3237540): Ward linkage on the correlation distance, the tree cut at the
cluster count López de Prado's ONC criterion picks (the k whose silhouette scores have the largest mean / s.d.,
2 ≤ k ≤ 10), equal risk between the two branches of every split down to those clusters, inverse volatility
within a cluster. The groups come from the correlations on every run, so a change of constituents needs no
regrouping. Selectable as "Hierarchical Equal Risk (HERC)" in the style list; the run log records the cluster
count it used (`nco_herc_clusters`).
- **Why:** `research/style_hunt2.py` (pre-registered, run once). On the 21-sleeve ETF book, 2012-26, it beat
  Equal Weight, ERC and HRP on CAGR, SIP XIRR, Sharpe and max drawdown in each of 2012-15, 2016-19 and 2020-26:
  16.14 %/yr against ERC's 14.91, Sharpe 0.83 against 0.73, +1.02 %/yr over ERC (t 2.04).
- **Limit, stated in the app:** on a fresh 19-fund global multi-asset book (2008-26) it did not beat them
  (−0.15 %/yr against ERC, −1.14 against Equal Weight). It pays where one correlated block dominates the count;
  on balanced books it is another risk parity. Equal Weight stays the default.
- **Checked:** the app's weights reproduce the research run's exactly (15 rebalances, 0.000 one-way gap); a live
  curation of the ETF universe built 27 positions on 3 clusters.

## [13.1.10] - 2026-12-16
### Fixed
- **A button keeps its words whole.** A button's label broke anywhere once its column was narrower than one of
  its words, so a squeezed row could read "REFRES / H", "POSITI / ONS" or "BANKNI / FTY". A label now breaks only between
  words; a column holding a button may still shrink, but never below that button's longest word, and when a
  word cannot fit, the row wraps instead of squeezing it. The rule sits in the family's shared block, measured
  under every app's theme at 320, 390, 834 and 1024px in Paper and Slate.

---

## [13.1.9] - 2026-12-16
### Fixed
- **A checkbox's box sits level with its option.** Streamlit sets the box 4px under the top of its label,
  which centres a 16px box on a 24px line; the family's options are 12px type on an 18px line, so the box hung
  3.5px below its text and below the option's (?) mark. It now sits on the centre of the option's first line,
  1px down, worked out from the option's type size, with the option's line height set to match; a toggle's
  track moves the same way, and an option that wraps keeps its box on the first line.

---

## [13.1.8] - 2026-12-15
### Fixed
- **Legends stay under the chart on a phone.** A legend was placed a fixed distance under the axis, in a 58px
  strip that holds one row. When it wrapped to two or three rows (a phone, and above all a phone turned to
  landscape) Plotly pulled it back inside the figure, over the lowest pane and its dates, and after a turn it
  kept the room it had made at the old width. It now stands on the figure's bottom edge, and Plotly keeps room
  for every row it is drawn with, at every width and after every turn: one row sits where it did, just under
  the dates; more rows take their height from the plot. The risk-contribution chart keeps its legend above the
  plot, now placed against the plot by name, as the rest now stand on the figure.
- **No room kept for an x title that is not there.** Every chart without an x title was given an empty one,
  and Plotly keeps about 40px under the axis for any title but its own default, an empty one too. That room is
  gone: a chart ends under its dates as its margin says, and a legend sits just under them.

---

## [13.1.7] - 2026-12-15
### Fixed
- **One input set across the family.** Each app styled only the inputs it used, and any other input fell to
  Streamlit's static dark base: a near-black slab on Paper (a date picker in four apps, a multi-select in
  eight, a number's − and + in eight, a notes box in nine). The inputs an app did style disagreed between
  apps: white or grey fills (Vyāpti's As of was grey under a white Judge against), 34 to 40px tall, values at
  11, 12 or 16px. The shared block now carries one set for every app, used yet or not. A field is one bordered
  box, white on Paper and the recessed well on Slate, 40px tall, its value in the data face at 11px, the
  accent on focus; a number's − and + sit inside its box; a multi-select's values are quiet chips; the
  calendar is painted from tokens; a checkbox or toggle names its option in the reading face, with no square
  behind its (?). The set sits in a cascade layer, so no app's own field rule repaints a field, and Paper's
  white is a new `--well` token in LIGHT_TOKENS. In Pragyam the rail's date box is 40px (it was 34px) and the
  date and capital values are 11px (12px); the capital box keeps no − and +, by Pragyam's own rule.

---

## [13.1.6] - 2026-12-15
### Fixed
- **The help mark at the label's scale.** Streamlit draws the (?) that a `help=` puts beside a control's label
  at 16px: a 13px ring beside the family's 9-10px uppercase labels, more than twice their capitals and the
  largest thing in a rail of quiet labels (Vyāpti's Judge against and As of showed it). It is drawn at 12px,
  the size of the family's own (?) on a metric card, centred on the label's line.

---

## [13.1.5] - 2026-12-14
### Fixed
- **An alert reads in the family's type.** Streamlit's alerts (an error, a warning, a note, a success) were
  given the family's type on their box, sans at the small size, but the message inside is Streamlit markdown,
  and its wrapper sets Streamlit's own 16px Source Sans between the box and the text, so every message read in
  Streamlit's type, off the scale. The message now takes the box's type.
- **An alert shows its kind.** The rules that colour an alert by kind keyed on a `kind` attribute Streamlit
  does not set (it marks the kind on an inner element), so none of them matched, and every alert wore the
  box's own fill, the error's: "Loaded 3 symbols" under a custom list read as an error. They key on the inner
  mark now: an error takes the short fill, a warning the caution fill, a note the system fill, a success the
  long fill.

---

## [13.1.4] - 2026-12-14
### Fixed
- **The chosen file's size can be read.** Streamlit draws an uploaded file's size ("25.0B") in its own
  `<small>`: 14px, off the scale, in the dark base's faded ink, which on Paper measured 1.04:1 against the
  rail (Custom List's symbol file); the same small type on Broker Sync's JSON templates. It now reads as the
  name's quieter half (mono at the smallest size in tertiary ink: 4.91:1 on Paper, 6.21:1 on Slate), as
  Nivesa's Import Statement does since 3.9.1.
- **The chosen file's name shows in the rail.** On a phone or tablet the rail is 200px, and the file's row was
  a 37px file glyph, the name behind a 16px indent, and the delete button: the name and its size had 1px and
  never showed. In the rail the glyph goes (the dropzone above already says file), so does the indent, and the
  delete button is the same 8px-padded square in both apps: the name has 70px on a phone and 125px at desktop.

---

## [13.1.3] - 2026-12-08
### Fixed
- **A figure that rounds to zero reads as zero.** A table coloured a signed cell by its unrounded value:
  +0.004 printed as 0.00 took the gain colour, and a column of zeros could read as a split between gains and
  losses (Pragyam's Style Attribution showed one). A cell that shows zero now takes no colour and no sign
  ("−0.00" is "0.00", "+0.0%" is "0.0%"), in the shared table and in every column it sign-colours.

---

## [13.1.2] - 2026-12-08
### Changed
- **Style Attribution reads in the Portfolio tab's order.** Rows follow the book as the Portfolio
  tab lists it, largest weight first (its own sort, so tied weights fall the same way), then the
  names only the other styles held, by the largest weight either gave them. It was sorted by the
  widest gap in points, which made a name hard to find against the book.
- **Its weights are the curated weights, to two decimals,** the same numbers the Portfolio tab
  shows, for every book: the comparison books now carry their `weightage_pct`, and a run stored
  without it shows the held weight. They were the weights the whole units held came to on the
  first day, a few hundredths of a point off the curated weight, so in the Portfolio tab's order
  they would not read in order (HRP on Nifty 50 from 2026-09-01: NESTLEIND, curated 5.56, held
  5.52, above BHARTIARTL, curated 5.55, held 5.56). The points still come from the units held
  and add up exactly to each book's return (HRP +5.66, EQUAL +6.60, ERC +5.42 on Nifty 50 from
  2026-09-01, unchanged); weight × return can differ from them in the last decimal.

---

## [13.1.1] - 2026-12-06
### Fixed
- **The Analytics chart's hover carries each line's value once.** Under the unified hover the header already
  shows the date, and every line repeated it (Portfolio, the EW Shadow, the benchmark and the other styles'
  books). Each line now reads its value only, as across the family. Found with a book curated for an earlier
  date: one anchored to today has no Analytics chart to hover.

---

## [13.1.0] - 2026-12-06
### Added
- **Style Attribution on the Analytics tab.** The Style Comparison says how far apart the three
  styles' books ended; this table says why. It lists every name any of the books held, with the
  name's return over the window and, for each book, its weight on the window's first day and the
  percentage points it added to that book's return (weight × return). The names a book did not
  hold show a dash. Rows are sorted by the widest gap between this book's points and any other
  book's, so the names that made the difference come first. Only books the Style Comparison could
  value appear.
- **The points are a decomposition, not an estimate.** `analytics.holding_attribution` works from
  the units each book holds and the first and last prices of the window the book is valued over
  (`build_return_series` now returns them as a ninth element, `name_prices`), so each book's points
  add up exactly to its Return in the Style Comparison; the panel's footer prints the totals.
  Checked on Nifty 50 from 2026-09-01: EQUAL +5.45, ERC +4.05, HRP +4.59, each equal to the
  valued return within 1e-14, with the weights summing to 100.

---

## [13.0.27] - 2026-12-04
### Fixed
- **Every signed number carries the typographic minus** (−0.97, not -0.97), as the family writes them. It
  is applied where numbers reach the screen rather than at each f-string that makes one: Streamlit's
  markdown (`ui.theme.typographic_minus`, installed once; HTML-aware: only text and title tooltips change,
  never a style or script, never a hyphen after a digit or letter, so dates and tickers keep theirs),
  the shared table's cell formatter, and the chart panel (hover values, bar and heatmap text, legend names,
  annotations; a hover field Plotly would print with a hyphen is formatted in Python instead).
- **The landing's claim is on the type scale on a phone:** 19px (`--fs-xl`), not 1.25rem (20px).
- **Streamlit's Deploy button and ⋮ menu are gone** (`toolbarMode = "minimal"`), as across the family.
- **The cluster correlation map's labels are on the type scale:** 9px, not 8px; its margins follow.

---

## [13.0.26] - 2026-12-01
### Fixed
- **A panel title keeps its words.** A short title beside a long context shrank with it, so on a phone and an
  iPad the title broke mid-phrase (Sanket's *Sell · 3* read *Sell* above *· 3*; here and in Samhita, Swing and
  Arthagati too) while the context took the row. The title keeps its natural width; the context fills the rest of
  the row, or drops under the title when too little room is left. An empty right-hand slot no longer wraps onto a
  row of its own, which added 16px of empty band under the header. The shared fidelity block, in every member.

---

## [13.0.25] - 2026-11-30
### Fixed
- **A table's header sits on its panel's header band.** The table iframe began with 2px of top padding, a
  guard from before the panel header drew its own rule; it showed the panel's surface as a white strip
  between the grey header band and the grey column-header row of every table (plain on a phone: Vyāpti's
  Daily Breadth). The padding is gone and the iframe's height arithmetic follows it; the band's rule is the one line between them.

---

## [13.0.24] - 2026-11-25
### Fixed
- **Text keeps its size on an iPhone.** iOS Safari enlarges the text of a block it judges too wide to read
  ("text autosizing"): a table that scrolls sideways with long lines in it was drawn with its prose
  columns, and their headers, at twice the size of the rest (found on Nivesa's Audit Trail). The page and
  every table's own iframe now keep the type scale as written (the shared fidelity block, and the table iframe's stylesheet).

---

## [13.0.23] - 2026-11-24
### Fixed
- **Help icons show on Paper.** A widget's (?) is a ring that Streamlit strokes with its own colour, near-white at
  60% from its static dark base, whatever colour the icon is given: on Paper the rail's hints (Capital, Positions) and the universe picker's (Market Index, Upload Symbol List) all but vanished.
  The family's fidelity block now makes the stroke follow the colour, the quiet ink, brighter on hover.

---

## [13.0.22] - 2026-11-23
### Fixed
- **A page link never goes dead.** Before a run there is nothing for the pages to show, and the
  app drew the landing page without registering them at all. A session that started on a page's
  address, or restarted under an open one (Streamlit Cloud reboots the app on every push to main,
  and wakes a sleeping app the same way), kept the old page links on screen for pages it had never
  registered: the next click showed the landing page, the address stayed where it was, and every
  link in the rail did nothing until the next run. The pages are now registered on every run,
  hidden before a book exists and each showing the landing page, so every address resolves, the
  stale links go, and a new run brings the pages back. Found in Vyāpti, reproduced here the same
  way.

## [13.0.21] - 2026-11-22
### Fixed
- **A date more than ten years back is used, not silently replaced by today.** The date picker
  carried Streamlit's default floor, ten years before its default value: an older date typed into
  it stayed on screen with a red mark while the run used the last date the picker had accepted —
  on a fresh session, today — so the book was curated today and Performance said "no forward
  performance history yet". The picker now reaches back to 1 Jan 2000; a date before a universe's
  own history fails its run with a message.
- **The page says when the rail no longer matches the book.** Every page shows the last run that
  completed, never the rail, so a date changed in the rail without pressing Run Analysis left
  Performance reading "no forward history" for the old book. The notice rail now leads with
  *The rail has changed since this book was curated*, naming each field that differs (date, style,
  universe, capital, positions), and the Performance card names the rail's date beside the book's.
- **A failed run no longer locks the pages.** `st.stop()` ended the run before its request was
  cleared, so every later click replayed the same failed run and no page could be reached until
  the inputs changed. The request is now consumed before it runs; a run that does not complete
  puts the previous run's state back (Phase 1 had already replaced the regime, the training window
  and the snapshot, so the old book showed beside the failed run's regime), and the notice rail says
  *The last run did not complete* until one does — on the landing page when there is no earlier
  book. An unexpected error in a run now stays on screen instead of being rerun away.
- **A failed price download on Performance is retried, not served for half an hour.** The
  performance series was cached with its error, so one rate-limited yfinance call showed
  *Data unavailable* for the cache's 30 minutes. A download failure is now raised past the cache
  and retried on the next visit; errors about the data itself are cached as before.

## [13.0.20] - 2026-11-20
### Fixed
- **A tooltip is one box, in the family's note type.** Every `help=` tip, the rail's refresh hint
  among them, drew a box inside a box: the tooltip rule styled the tip and the wrapper Streamlit
  nests in it alike, so it had two borders, two shadows and its padding twice. Its words kept
  Streamlit's own markdown type (Source Sans, 14px), so a two-sentence hint stood 250px tall in a
  narrow column. The wrapper is plain again and the words take the 10px mono note tier the rule
  always asked for: the same hint is one box, about half as tall, with every line inside it.

## [13.0.19] - 2026-11-19
### Changed
- **The rail holds controls only.** The Session readout under the controls is gone (universe,
  index, symbol count, source and version). Every member's rail reads identity, controls,
  appearance, and VAAYDO's never had one; where a readout stood, each app showed a different kind
  of fact, and each pushed the appearance switch further down. Nothing is lost: the one fact the
  page did not carry, how many names the universe resolves to, is now a line under the universe
  selector ("30 symbols · yfinance"); the version is in the footer.
- **The appearance switch sits at the foot on every screen.** Streamlit ends the rail with 96px of
  padding, so the switch "pinned to the foot" floated well above it on every screen, and on a rail
  taller than the screen it sat below the fold. The rail now ends 16px under the switch (plus a
  phone's home-bar inset), and the switch is pinned: where the rail scrolls, it stays at the foot
  on the rail's own ground and the controls pass behind it. A rail that carries the page list pins
  it on a desktop at least 820px tall; on a smaller screen it is the rail's last item, 16px from
  its end, so a long page list never leaves it half-hidden over the controls.

## [13.0.18] - 2026-11-19
### Changed
- **The landing page reads as Arthagati's.** Below the masthead and the claim, three segments in
  one order: **Engines** (the three parts of the system, each a plain paragraph on what it does
  and why it matters, then three short facts), **Inputs & Scope** (what it can be pointed at and
  the history behind it) and **Run Outputs** (the four things a run puts on screen). The order was
  already Arthagati's; the section lines were fragments ("Three engines, one pipeline · every
  style travels all of it"). Each section now opens with one sentence saying what it holds.
- **Plain words.** The copy says what each part does and why it matters, without the internal
  shorthand it carried ("Ward on correlation distance", "Silhouette-selected", "EW shadow", ERC
  and HRP unexplained). A method's name stays only where it helps the reader.
- **One height, one row.** The three panels are one grid, so they stand at one height with their
  facts on one baseline (as Streamlit containers each sized to its own copy, the longest panel
  stood taller); the four output cards sit in one row, then two by two, then one per row on a
  phone (they wrapped three and one, the fourth alone on its row).

## [13.0.17] - 2026-11-18
### Changed
- **One console, shared by the family.** `logger_config.py` is now the family console, the same file
  in all nine apps, as the fidelity block of `theme.css` is for the page. Seven consoles had grown
  from one design (five copies of the same module, two more embedded in Samhita and Swing) and
  drifted: rules 60 and 70 wide, phases written three ways, timers rounded to whole seconds
  ("[0s]"), colour codes written into captured logs, a second run id printed under the first.
- **One grammar.** The product's banner once per process; a run's masthead (title, version, one
  run id, its start); its inputs in a labelled block; numbered phases with their time; numbered
  steps that close with what they produced and how long they took; labels in one column, long
  values wrapping under it at 72 columns; ✓ ⚠ ✗ ℹ in their colours; result cards; and a closing
  line, RUN COMPLETE or RUN FAILED, with the run's time and its warning and error counts.
- **Library output joins the run.** yfinance's HTTP errors (`HTTP Error 401: Unauthorized{"finance":
  …}`), its "possibly delisted" notices and Python warnings (a pandas RuntimeWarning with its full
  site-packages path) printed raw into the middle of a run. Each now arrives as one dimmed ⚠ line
  naming its source, once per run, counted as a warning.
- **Colour only on a terminal**, so a captured log is plain text (`NO_COLOR` / `FORCE_COLOR` honoured).
- A request block replaces a header that carried the version and a cut run id in its title;
  the phases read 1/2 and 2/2; timing and counters are cards; a symbol's covariance coverage is
  one line.

## [13.0.16] - 2026-11-18
### Fixed
- **Numbers written as text read as numbers.** A table column whose numbers arrive already
  formatted ("1,901.70", "+3.4%", "₹25,575", "12.4×", "1,625.48 (−14.5%)") was read by its type,
  text, so it sat left-aligned in the tertiary ink like a column of labels, beside the right-aligned
  numbers of the same table. A column whose every value is a written number (a dash for a missing
  one allowed) is now a numeric column: right-aligned, tabular, in the primary ink, and one the
  table colours by sign takes its colour from the written sign. The label column stays a label,
  whatever it holds. Brought from VAAYDO, where it was built.

## [13.0.15] - 2026-11-18
### Fixed
- **The appearance switch reaches the rail's foot.** The rail is meant to read identity →
  controls → settings, with the Slate / Paper switch pinned to its foot. It stayed under the last
  control instead in every app whose rail is shorter than the window: the rail's content column
  was only as tall as its content, so there was nothing to push against, and Streamlit 1.52 wraps
  a keyed container in a layout wrapper, so the pin sat on the inner block rather than on the
  column's item. The column now fills the rail and the wrapper takes the pin; a rail taller than
  the window scrolls as before. Found while bringing VAAYDO into the family.

## [13.0.14] - 2026-11-17
### Fixed
- **Chart tooltips print rounded numbers.** Plotly.js 3.1, which Streamlit bundles, rejects a
  number format that pairs the sign flag with a fixed precision (`%{y:+.2f}`) and prints the raw
  float in its place: a tooltip read "Consensus : 0.2295574715461816 · NEUTRAL". Plain formats
  (`.2f`) were never affected, so the leak sat only in the signed readings. Every chart now passes
  through `fix_hover_formats` on its way to the page, which formats each signed value in Python
  and hands Plotly the finished string; a unified tooltip's header (the axis value) is rounded the
  same way. Measured by sweeping the pointer across every chart on every page.

## [13.0.13] - 2026-11-16
### Fixed
- **The cursor and typed search text are visible on Paper.** Streamlit's base theme is the dark
  one, and its inputs carried that theme's near-white text colour into two places the theme never
  named: the blinking cursor in every text, number and date field, and the characters typed into
  a dropdown to filter it ("Select transaction", "Select security"). On Paper's white fields both
  measured 1.2:1, all but invisible. Both now take the page's ink: 17.7:1 on Paper, unchanged on
  Slate. A dropdown keeps its hidden cursor; the letters you type are their own feedback.

## [13.0.12] - 2026-11-14
### Fixed
- **A rail button's label is sized for the button.** Every button in the sidebar is a full-width
  44px action, but its label was 10px, the size of the 30px buttons in the page and the 24px
  theme toggle, so "RUN ANALYSIS" filled 79 of its 195px. The rail's buttons now carry the type
  scale's 12px. Where the rail narrows to 200px (1024px and below) the tracking closes from
  0.08em to 0.04em so the longest label still sits on one line. The theme toggle, the collapse
  arrow and the compact buttons in the page are unchanged.

## [13.0.11] - 2026-11-14
### Fixed
- **The sidebar stays open while you use a pop-up drawn from it on a phone.** Below 768px
  Streamlit collapses the sidebar on any press outside it, so a tap on the page dismisses the
  rail. A date picker's calendar is drawn in a pop-up layer outside the sidebar, so on a phone the
  first tap on a day or a month arrow counted as "outside" and the whole sidebar closed under the
  finger. Every pop-up now keeps its presses to itself, as dropdown menus always did, and only
  below 768px; a tap on the page beside the sidebar still dismisses it. The script that does this
  rides in a zero-height frame lifted out of the layout, so no block on any page moves.

## [13.0.10] - 2026-11-14
### Fixed
- **Every label in the system's own faces.** Measured in all eight apps: every button, segmented
  control, tab and expander title rendered its label in Streamlit's Source Sans at 14-16px (the
  control was styled, but Streamlit wraps the label in a container that sets its own font). Labels
  now inherit their control's face; the ticker's separators, slider values and multiselect tags
  take the system's mono; one widget micro-label everywhere; page names at the rail's 12px; titles
  break into balanced lines instead of leaving one word on the last line.
- **One vertical rhythm.** A section's rule sat 24-72px below the block above it depending on what
  that block was; KPI cards sat flush on the panel below them; stacked card rows touched. Now:
  blocks in a section 16px apart, a boundary (section rule, page footer) 40px below the block
  above, a header 24px above its first block, a caption 8px under the block it describes. No
  doubled rule under a tab bar.
- **Rows keep one line and one height.** Cards in a row share the row's height (a row read
  162/132/132/147/147px); a row of buttons no longer drops its last button onto a line of its own
  on a tablet, and its buttons match when one label wraps.
- Section titles in Title Case and descriptions in sentence case throughout.

## [13.0.9] - 2026-11-14
### Fixed
- **Nothing hidden under a panel's header band.** Streamlit slides the element after a markdown
  header 16px up beneath it; once the header took Pragyam's opaque band, that covered the top of
  charts drawn right under it (subplot titles, the labels of reference lines placed above the
  plot). A chart under a header now starts below the band, with its own 8px of air.
- **Column headings sit on the band's rule.** A table under a header row that also holds the
  window strip started 10px below the band; it now sits directly on the rule, as under every
  other header.
- **Values and names at the plot's edge are drawn whole** (they were cut by Plotly's plot-area
  clip), and **reference-line labels take their tone at full strength** (some reused their line's
  25% tint).

## [13.0.8] - 2026-11-14
### Changed
- **Pragyam's panel chrome, across the family.** Every chart, table and readout panel's header
  (its context line, meta and chip) sits on a tinted band above a rule, as Pragyam's always did,
  so a panel reads as a labelled object and its content starts below the band; seven apps drew
  the header on the panel's own ground, where it ran into the first table row or the top of the
  plot. A header that shares its row with a window strip tints the whole row.
- **Pragyam's table rhythm.** Tables take 30px rows (were 27px in most apps) with the cell padding
  derived from the row height, so every row is exactly the height its frame is sized for: no
  clipped last row, and no blank strip under it.

## [13.0.7] - 2026-11-14
### Fixed
- **One button face across the family.** Measured in all eight apps, in Paper and Slate, at rest
  and on hover, the primary (run) button had drifted into several faces: a grey rim on the accent
  fill and a light-grey hover with dark type (Paper's generic button rules outranked the primary's
  own), a dark label on the accent (a Paper rule inking every markdown paragraph reached the
  button's label — Sanket's Run Screener), and Streamlit's own sans at 8px corners (Pragyam). The
  generic rules no longer match the primary at all, and one face is stated once: accent fill and
  rim, white mono label, uppercase, 6px corners, each appearance's own darker accent on hover.
- **One segmented control.** The appearance switch's idle segments are unfilled with tertiary ink
  in every app (one filled them grey, one white, with three different label inks).

## [13.0.6] - 2026-11-14
### Fixed
- **A panel's opening copy keeps its gap below the header's rule.** The header is markdown, and
  Streamlit's -16px bottom margin pulled the copy up under the rule: its first line sat 2px below
  the line. When text follows a header, the header keeps its full height, so the copy starts 18px
  below the rule, as in Arthagati's one-block panels. Charts and tables, which carry their own
  top inset, are unchanged.
- A toast's icon takes the accent (it kept the native near-white on Paper).

## [13.0.5] - 2026-11-14
### Fixed
- **A fidelity pass over every page.** Every page, tab and expander was scanned at 1440, 1024, 834
  and 390px in Paper and Slate for clipped or overlapping text, content past its panel or the
  page, chart-label collisions, native-theme colours on Paper and unreadable contrast; each
  defect was fixed at the rule that caused it.
  - *Panel header rows wrap.* On a phone a header's control (the 3M…ALL window strip) was pushed
    wholly outside its panel, invisible and untappable; it now drops to its own line.
  - *Nothing in the rail is cut with an ellipsis.* Page names on the 200px tablet rail, the
    tagline, and a select's value wrap instead.
  - *The page no longer drags sideways.* A KPI card's hidden tooltip opened to the right of an
    icon in the card's top-right corner and widened the page by 171px; it opens over its card.
  - *No native near-white or near-black on Paper.* The open-rail chevron (the only way to the
    navigation on a phone or tablet), help marks, slider min/max labels, expander rows and
    borders, toasts and unstyled widget labels are painted from tokens.
  - *Fields share one height.* A text input's wrapper kept a transparent 1px border, so every
    text field was 2px taller than the select or number field beside it.
  - *The instrument chip* no longer clips the tops of its capitals.
  - *Holdings charts on narrow screens:* the fingerprint heatmap's per-cell values hide where they
    cannot fit (tap readout instead), and the dense name axes show every other name on a phone.

## [13.0.4] - 2026-11-13
### Fixed
- **Nothing sits on a panel's edge.**
  - *Charts.* The chart box's 8px padding only displaced the figure, because Streamlit fixes that box
    at the figure's height: 8px out of its bottom (onto a footer's rule, or under the panel's
    clipping edge: the x labels, a bottom legend) and, on phones, 16px past the panel's right edge
    (the last x tick read "10(", the legend's end was cut). The top and bottom inset is now padding
    on the chart's container, and the figure fits inside it; the side inset is the figure's own
    margins (`PLOTLY_MARGIN` l/r +8; the three charts that set their own, the same).
  - *A panel's last line.* Streamlit gives every markdown block a -16px bottom margin, so a panel
    that clips at `overflow: hidden` ended 16px before its body did. Body markdown inside a panel
    keeps a zero margin, so a wrapped last line is no longer cut on a phone.
  - *Panel headers.* A long context line (instrument · window · units) wraps at word breaks instead
    of running off the panel on a phone.

## [13.0.3] - 2026-11-13

### Fixed
- **The chosen day reads as one disc.** The previous fix filled the day's inner box while BaseWeb
  still drew its own selection ring around it (a square inside a circle). The fill now goes on that
  ring (the cell's `::after`) and the inner box stays clear: one accent disc with a white number,
  in both appearances.

## [13.0.2] - 2026-11-13

### Fixed
- **The date picker's chosen day had no fill.** This BaseWeb build marks the chosen day with
  `aria-label="Selected. …"`, not `aria-selected`, so the calendar block's reinstatement never
  matched and its transparent reset wiped the fill. The chosen day is filled from the accent again,
  in both appearances.

## [13.0.1] - 2026-11-10

### Changed
- **Tattva's tab icon.** The browser-tab icon is Tattva's exact mark (its cobalt
  ring-and-line, `#3D6FE8`, in Tattva's own base64 encoding), as in Nishkarsh, Nivesa, Swing,
  Arthagati and Samhita, so the apps' tabs match. It was the same mark in a lighter blue (`#4C7DF0`).

## [13.0.0] - 2026-11-10

The Conviction-Value Grid (CVG) and Managed Momentum (MMOM) are removed, with everything that
existed only to feed them. The selectable styles are Equal Weight, ERC and HRP; each builds the
same book it built in 12.2.1. Major version: two selectable styles and their `nco` API are gone.

### Removed
- **Styles:** `CVG` and `MMOM` from `nco.METHOD_SPECS` and `nco.METHOD_ORDER`, with the grid's
  readings and weights (`cvg_readings`, `cvg_units`, `cvg_weights`, `CVG_FIELDS`, `CVG_TEXT`,
  `CVG_GRADED`), Managed Momentum's overlay (`mmom_overlay`, `mmom_gate`, `mmom_scale`,
  `mmom_momentum`, `mmom_ranks`, `mmom_windows`, the `MMOM_*` constants), the `uses_cvg` registry
  key, `compute_nco_portfolio`'s `price_history` argument, the per-holding grid columns and every
  `nco_cvg_*` / `nco_mmom_*` attr.
- **Modules:** `cvgrid.py`, `pragati.py`, `samanvaya.py` and `intraday.py` — the conviction and
  value tapes, the 3 × 3 state map, the macro hedge and the intraday ladder.
- **Data:** the tape columns in `backdata.COLUMN_ORDER`; `backdata.fetch_macro_drivers`; the
  `readings_start` argument and the eight years of bars the app fetched for the tapes (a run now
  downloads only the window it estimates on); `backdata.fetch_close_history` and
  `mask_dead_quotes` (Managed Momentum's close history since 2006, and its cache in `app.py`).
  The dead-quote rule itself is unchanged in `nco.build_returns_matrix`.
- **Screen:** the holdings table's State / Map units / Push / Conv / Value tape / Days / 12-1 %
  columns, the Conviction-Value Map, the state census and the watchlist, the Momentum Overlay
  strip, the Conviction / Value / Push rows of the risk-profile heatmap, the grid and overlay rows
  in the run log and the System tab, the overlay notices, and both styles' comparison books (and
  the Style Comparison's "built on less history" caveats, which only Managed Momentum produced).
- **Research:** `audit_cvg.py`, `audit_mmom.py`, `cvg_flip.py`, `cvg_mom.py`, `cvg_reweight.py`,
  `cvg_v9.py`, `mmom_ship.py`, `style_search_holdout.py`, and the style-search candidates built on
  the grid's weights (`candidates/a_reversal.py`, `b_momentum.py`, `d_anomaly.py`,
  `e_ensemble.py`).

### Changed
- `research/style_blends.py`, `style_search.py` and `style_search_pit.py` build EW, ERC, HRP and
  HRP+EW only, so `audit_hrp.py`, `etf_blends.py` and `candidates/c_weighting.py` still run. The
  CVG and Managed Momentum figures in their RESULT blocks are kept as the record.
- README, landing page, sidebar help and System tab describe three styles.

## [12.2.1] - 2026-11-10

### Fixed
- **iPad portrait: a blank strip when the sidebar is collapsed.** At 1024px and below the
  narrow-rail floor (200px) also held the collapsed sidebar's slot in the layout; it now applies
  only while the sidebar is open.
- **Icons drawn from `<rect>`** (cpu, grid, briefcase) rendered blank or dotted: icon
  normalisation stripped width/height from inner elements, not only the outer `<svg>`.
- **Tables lost their bottom 8px**: the gap under the panel header was a margin on the table's
  iframe that its container did not account for; it is now container padding the iframe height
  includes.
- Same fixes as Tattva 2.8.1, Nishkarsh 2.5.2–2.5.3 and Nivesa 3.0.1.

## [12.2.0] - 2026-10-06

An audit release. CVG, HRP and Managed Momentum were each audited by a committee (three readers,
a chair, a skeptic who tried to refute every bug on real data, a tester who ran the
pre-registered opportunities through the product code: `research/audit_cvg.py`,
`research/audit_hrp.py`, `research/audit_mmom.py`). Every reported bug reproduced and is fixed.
The style changes were decided on the measured evidence, the release diff was reviewed
adversarially (six reviewers, two refuters per finding) and its findings fixed, and every figure
below is re-measured with the research snapshots regenerated under the v12.2 code.

### 🐛 Fixed — data every style reads

- **Unadjusted corporate actions** (MM-B3). yfinance leaves some Indian demergers and mis-dated
  splits raw: BAJAJFINSV −64% (2008-03-14) and −93% (2008-05-26), ADANIENT −39% (2015-06-03),
  TMPV −40% (2025-10-14), TRENT −33% (2026-01-01). `backdata.corporate_action_gaps` reads an
  Indian listing's ≥ 30% fall (or a doubling) on a ≥ 30% overnight gap as one — a 30-100% rise
  alone is likelier real news — and `back_adjust` rescales the
  bars before it (causal) in `fetch_close_history` and `generate_historical_data`; a flagged
  move that reverses a ≥ 30% move of the last five sessions is a bad print (LT 2006-09-27,
  MON100 2021-06) and is unpriced instead. Not applied to other listings, where a real 30%
  earnings gap is common. The research panels get the same repair (`style_blends.repair`):
  every style had been scored on those losses — Nifty 50 Equal Weight 19.69 → 20.10 %/yr.
- **The forming bar** (CVG-B2): a run before a market's close dropped nothing, so today's
  half-formed bar was read as a session (it moved the Nifty book 2-5% by the hour). Each name's
  bar for today is dropped until `backdata.session_close_utc` (the latest close all year).
- **Holiday prints** (CVG-B8): flat, zero-volume rows on exchange holidays (dates when at least
  half the names that report volume printed flat) dropped before the tapes; a thin fund's own
  no-trade days stay.
- **Idle cash** (CVG-B3): whole-share flooring left up to ~14% of a ₹5L, 50-name book in cash
  (−1.6 %/yr on CVG since 2020). The leftover is spent, in bulk steps, on the holdings furthest
  below target, never past the cap; `nco_cash`, `nco_topup_shares`.
- Single-symbol universes: yfinance's MultiIndex columns crashed the fetch (pre-existing).

### 🐛 Fixed — HRP and ERC (the estimation inputs)

- Closes ≤ 0 and dead quotes unpriced before returns; `pct_change(fill_method=None)`; a column
  that is frozen (≥ 50% zero returns) or near-riskless (variance under 1% of the median) left
  out and named (B1, B3) — a frozen J&KBANK took HRP's 10% cap and flattened the rest.
- `MIN_COVERAGE` 0.8 → 0.95 (B2): one late listing cut every name's window by up to 20%, and
  NIFTY SMLCAP 250 got no HRP or ERC book.
- `hrp_weights` raises on non-finite input; an unknown method name raises (B4, B6).
- `ledoit_wolf` gains the ρ term of Ledoit & Wolf (2004) (B7, ERC).
- T/n, dead quotes and exclusions in the run log; the empty-book message gives the real cause.
- Docs: HRP is the deepest volatility and drawdown cut; the Ward panel is a diagnostic for HRP
  too; the hrp_weights docstring; the 30-of-50 HRP book is the low-volatility subset.

### 🐛 Fixed — CVG and Managed Momentum

- CVG: a run-log note when the cap forces 1/N (B6); driver pool hygiene — 1482.T and CBON out,
  SETF10GILT from 2021, EXX6.DE at duration 14 (B9); a driver closing more than an hour after
  the name lags (`DRIVER_LATE` 1 h; European drivers were read for NSE names hours after the
  NSE close, B10); docs on units, UNREAD's underweight and held-row grading.
- MMOM: gate and scale returns carried over gaps (MM-B1); `mmom_windows` reads 365 / 30 / 730 /
  183 rows on a 7-day or mixed calendar (MM-B2; Crypto's gate had read shut at −22% on a +26%
  market); the overlay stands down when the rows its gate read are short of 24 months,
  whatever the source (MM-B5); closes ≤ 0 unpriced (MM-B7); one listing per stripped name
  (MM-B11); the point-in-time evidence reads members only (MM-B8); docs on cut books (mostly
  momentum's pick), the survivor-biased gate market (MM-B4, B10).

### 🔄 Changed — style decisions, on the audit's measurements

- **CVG reads D · W again** (`pragati.LADDER = "up"`, CVG-B1). Ladder down averaged the daily
  rung with every intraday frame and restored no variance, so its scale shrank with the rung
  count (cross-sectional sd ~30 on D · W, ~14 with seven rungs) and its ±30 knee moved bar to
  bar; no backtest scored the seven-rung tape. No intraday frames are fetched. Reverses 12.0.0's
  decision.
- **The app's tapes read 8 years of bars** (`generate_historical_data(readings_start=)`,
  CVG-B4); snapshots keep the estimation window. On ~19 months, 1 name in 8 sat in a different
  state than on full-history tapes.
- **HRP averages three staggered windows** (`nco.hrp_staggered`, ending 0 / 21 / 42 sessions back;
  HRP O1-A). Against the single fit: Nifty 50 +0.46 / +0.19 / +0.12 %/yr, Dow 30 +0.12 / +0.17 /
  +0.38, point-in-time Dow +0.37, ETF −0.25, none significant; turnover −40% (Nifty 1.23 → 0.72,
  Dow 0.92 → 0.53x/yr). The research harnesses pass the app's 400-session panel so it acts there.
- **Managed Momentum reads its bear gate at the month's first session** (MM-B6): read daily, a
  mid-month book could flip between momentum and the pure grid (36.5% one-day turnover on
  2026-09-28). Month-start books are unchanged.
- **Managed Momentum's volatility scale is two-sided**, `min(1.5, median / current)`
  (`MMOM_SCALE_CAP`; MM-O1, pre-registered). Re-passed its bar on the final data: Nifty 50 +0.28 /
  +0.14 / +0.22 %/yr, Dow 30 +0.05 / +0.18 / +0.01 over the one-sided scale, point-in-time level.

### 📊 Re-measured (every name held, net, 2007-26; the v12.2 code and regenerated panels)

- Full span, Nifty 50 / Dow 30: EW 20.10 / 15.52 · ERC 19.61 / 14.25 · HRP 19.56 / 13.05
  (vol 18.8 / 14.2, turnover 0.72 / 0.53) · CVG 20.99 / 15.80 · MMOM 22.36 / 16.42.
- MMOM over the best of the eight earlier styles and blends: Nifty 50 +0.33 / +1.72 / +1.59 %/yr,
  Dow 30 +0.77 / +0.57 / +0.29 (v12.1: +1.02 / +1.66 / +1.58, +0.25 / +0.39 / +0.25), still 6/6,
  none significant (largest t 1.07); full span Nifty +1.37 vs CVG (t 1.17); ETF +2.01 vs EW;
  point-in-time Dow −0.38 vs CVG.
- CVG with the D · W tape and the data fixes: Nifty 50 −0.05 / −0.07 / +0.25 %/yr, Dow 30 0.00 /
  +0.01 / +0.05, ETF +0.06, point-in-time Dow +0.09.

### 🔬 Not shipped

- HRP-B5, a data-derived dendrogram orientation (would end the dependence on universe-file
  order): failed its bar inside the staggered average (ETF −1.68 %/yr, t −2.1).
- MM-O2, overlapping 12-1 formations: failed (loses Nifty E1 and Dow E1 / E2).
- CVG-B7: every backtest still rebalances on the first trading day; the spread across days is
  stated in the README.

---

## [12.1.0] - 2026-10-03

A fifth style, **Managed Momentum (MMOM)**: the Conviction-Value Grid plus a crash-managed
12-1 momentum overlay. It came out of a style search (finalists and bar fixed before the holdout) and led the best of the
eight earlier styles and blends in every era on Nifty 50 and Dow 30 — by +0.25 to +1.66 %/yr,
none of it significant (largest per-era t over the best earlier style 1.13; over the full span
Nifty +1.78 %/yr against CVG at t 1.75 and +2.57 against EW at t 2.6, nominal — none survives
the 43-configuration correction or the survivorship caveat) — but not on a point-in-time Dow
(−0.19 %/yr against CVG). Every figure is an every-name book; top-N books were never measured
for it. Read it as the grid with a tilt.

### ✨ Added — Managed Momentum, the grid plus a crash-managed 12-1 overlay

- **Managed Momentum (MMOM)** — `nco.METHOD_SPECS["MMOM"]`: family accumulation, `uses_cvg`
  and `uses_momentum`, reads no covariance (`needs_covariance: False`, `rc_target: "none"`).
  `METHOD_ORDER` is now EQUAL · ERC · HRP · CVG · MMOM. The grid's weights, exactly as on a CVG
  run, with a momentum overlay added on top:

  ```
  weight_i = max( cvg_i + λ · gate · scale · rank_i / N ,  ¼ · cvg_i ),   λ = 1

  N        the names the book is allocated over (every priced name: the universe, not the
           position count)
  rank_i   centred cross-sectional rank in [−1, 1] of the 12-1 return
           (close t−21 / close t−252 − 1) over the priced names; < 10 scored → 0
  gate     0 while the equal-weighted market's 24-month (504-bar) return is negative,
           else 1; under a year of history it is not read and stays open
  scale    min(1, median / today's) of the unit overlay's 126-day realised volatility,
           the median expanding over month starts, from 7 readings; it only shrinks
  ```

  Then the usual last step: top-N by weight, the 10% cap, integer units. At strength 1 the
  strongest 12-1 name gains one equal share (1/N) over its grid weight and the weakest gives
  up as much. The overlay is the literature's: 12-1 momentum (Jegadeesh & Titman 1993), added
  to a book whose heaviest cells are its cheap ones, value and momentum being negatively
  correlated in every market studied (Asness, Moskowitz & Pedersen 2013); off in the state in
  which momentum crashes, a negative two-year market return (Daniel & Moskowitz 2016); and
  scaled by its own recent volatility (Barroso & Santa-Clara 2015). The windows are the
  papers'; the median target, capped at 1, is this style's. Constants `MMOM_LAMBDA`,
  `MMOM_LOOK` / `MMOM_SKIP`, `MMOM_GATE`, `MMOM_VOL_WIN`, `MMOM_FLOOR`, `MMOM_MIN_RANKED`,
  `MMOM_MIN_VOL_MONTHS`, `MMOM_HISTORY_START`.
- **The floor: no name below ¼ of its grid weight** (`MMOM_FLOOR`, the grid's own
  Distribution-to-Idle ratio, 0.25 : 1). The form the search tested clipped at 0, so even a
  book meant to hold every name held as few as 37 Nifty, 24 Dow and 25 ETF names — a style that
  re-decides how many positions you hold breaks the position-count contract. The floor keeps
  every weight positive, so the book always fills the position count requested; in the
  every-name books measured, every priced name is held (39-50 Nifty, 28-30 Dow, 27 ETF). It
  does not keep a name in a smaller book: below the universe size the floored names are the
  first cut (Nifty 50 at 30 positions: 5-9 names floored a month over the past year, none
  held). The floor binds on 0-10 Nifty names a month (mean 5.4), 0-7 Dow (3.0), 0-4 ETF
  (1.9) — counted over the universe before top-N (`nco_mmom_floored`;
  `nco_mmom_floored_held` is how many of them the book holds) — and costs about 0.1 %/yr
  (below).
- **`backdata.fetch_close_history(symbols, start_date, end_date)`** — one yfinance batch of
  daily closes, the same adjusted closes as the snapshots' `price`, columns named as the
  snapshots name them (`.NS` dropped). Symbols the batch missed get the snapshot panel's own
  second pass (`_recover_missing_symbols`), and a symbol listed twice (an ADR and its NSE
  line both named INFY) keeps its last column, as the panel does. A close that repeats the
  one before it, in a run of ≥ 10 consecutive repeats (11 identical closes), is unpriced —
  dead quotes: NESTLEIND from the start of yfinance's history to Jan 2010 (986 repeats from
  Jan 2006 in the app's fetch; 786 sessions inside the research panels, which start Oct
  2006), BAJAJ-AUTO for 45 sessions around its 2008 relisting (`backdata.mask_dead_quotes`).
  Behind the circuit breaker; returns None rather than raising. The app reads it from
  `nco.MMOM_HISTORY_START` (2006-01-01), fetched to today with `mask_dead_quotes=False` and
  masked only after slicing to the run date, so a quote's repeats after that date cannot
  unprice a close before it.
- **`compute_nco_portfolio(..., price_history=None)`** — a wide close panel (date × symbol).
  Only MMOM reads it; every other style ignores it. nco normalises it (a naive, sorted
  DatetimeIndex, one row per day and one column per symbol) and cuts it to the book's own
  date, so a history cached to a later day cannot lend the overlay a later market. Without it
  the overlay could only read the estimation panel (`build_price_matrix(history)`, about 19
  months, ~400 sessions), which cannot hold the 24-month gate, so it **stands down**: strength 0, the book
  is the grid's, `nco_mmom_stood_down` = "estimation panel too short for the 24-month gate",
  `nco_mmom_source` = `"estimation panel"`, `nco_mmom_history_short` set.
- **Book attrs** — `nco_mmom_gate`, `_market_24m`, `_scale`, `_strength` (λ × gate × scale),
  `_overlay_vol`, `_overlay_vol_median`, `_vol_months`, `_ranked`, `_floored` (over the
  universe, before top-N), `_floored_held` (how many of those the book holds), `_coverage`
  (share 0-1 of the allocated names with a close in the history; a name without one ranks 0),
  `_stood_down` (why the overlay stood down, else None), `_history_days`, `_history_start`,
  `_source`, `_lambda`, `_floor`, `_history_short`; the `momentum` (12-1) and `momentum_z`
  columns; `nco_momentum_lambda` (= strength) and `nco_momentum_applied` (True only when the
  strength is above 0 and at least 10 names are ranked, so it agrees with
  `ui.shared.mmom_state()["tilted"]`); and the grid's attrs (`nco_cvg_census`, …), as on a
  CVG book. For **every** style, `nco_positions_unfunded` / `nco_unfunded_symbols`: rows whose
  weight buys less than one share at this capital (an expensive name such as MARUTI on a
  50-name Nifty book at ₹10L).
- **Run flow (`app.py`)** — a **Close history** step: the cached loader
  `_load_close_history` (1-hour TTL, the same symbol resolution as the panel loader, keyed by
  universe: fetched to today and sliced to the run date, so another analysis date reuses it)
  and a log of who reads the closes (this book or a comparison book), the span requested and
  received, cache hit or miss, and the symbol count. Every style's comparison book is built
  on every run, so the closes are always fetched: one cached batch per universe, about 5s for
  Nifty 50. A failed download is not cached; the step warns that the overlay stands down to
  the grid. The Allocate step logs the overlay: strength, the gate with the 24-month market
  return it read, the volatility scale (current vs median and the month-start readings),
  names ranked, names at the floor and how many the book holds, the history read. The
  execution summary gains a **Momentum Overlay** row; a comparison MMOM book logs a one-line
  readout.
- **Portfolio tab, on an MMOM run** — the grid's columns, map, census and watchlist, plus a
  **12-1 %** column after Map units (Map units is the weight *before* the overlay) and a
  **Momentum Overlay** strip: Strength, Bear Gate, Volatility Scale, Ranked, At the Floor
  (with how many of the floored names the book holds), History. The risk heatmap carries a
  Momentum row only while the overlay actually tilts the weights; when it does not, the notes
  say the weights are the grid's and why (gate shut, stood down, too few names ranked).
- **System tab** — Run Settings rows for the overlay, gate, scale, ranks, floor and history;
  the methodology's Allocate text for MMOM, built from the `nco` constants; the pipeline pill
  reads read → confirm → classify → overlay → size.
- **Notices** — the notice rail, the strip's History tile and a System-tab note warn when an
  MMOM book stood down (no close history) or read under 24 months of history; a
  missing-closes notice when part of the universe has no close in the history
  (`nco_mmom_coverage` < 1); and, for any style, an unfunded-positions notice naming the rows
  that buy no whole share (`nco_positions_unfunded`). In Analytics, a comparison book built
  on less history is named under the Style Comparison table ("Built on less history").

### 🔬 Research — how it was found (`research/`, not imported by the app)

- **`research/style_blends.py`** — every shipped style head to head, plus four blends
  (HRP+CVG, HRP+EW, CVG+EW, HRP+CVG+EW); every name held, Nov 2006 – Sep 2026, three eras,
  net of costs. No blend beat Equal Weight or CVG on return; HRP+CVG beat ERC on return /
  volatility in 6 of 6 cells. It found the **dead-quote defect**: yfinance carries
  NESTLEIND.NS flat from the start of its history to Jan 2010 (786 sessions inside these
  panels, which start Oct 2006; 986 repeats from Jan 2006 in the app's fetch) and
  BAJAJ-AUTO.NS for 45 sessions around its 2008 relisting. A zero-variance name takes nearly
  all of an inverse-variance split — raw HRP put 100% on NESTLEIND in 2009. Repaired by
  unpricing closes in runs of ≥ 10 consecutive repeats, the rule `fetch_close_history` now
  applies; the repair moved Nifty HRP from 18.75% to 19.31% CAGR (E1 18.60 → 20.21) and EW
  from 19.45% to 19.69%.
- **`research/etf_blends.py`** — the 27 funds priced since Feb 2025, daily-marked, Mar 2025 –
  Oct 2026. Nothing beat Equal Weight on return and no style held up across the two
  sub-windows: every style trailed EW through the 2025 rally and led it through the flat 2026.
- **`research/style_search.py`** — the search (protocol, finalists and bar fixed before the holdout) for a style that beats all
  eight (the four earlier styles and four blends). Five agent families — A reversal /
  capitulation, B momentum, C return-seeking weighting, D anomaly tilts, E ensembles /
  rotation — and 43 configurations in all (A 10, B 9, C 9, D 6, E 9;
  `research/candidates/*.py`). Discovery on 2007-19 (E1 < 2014, E2 2014-19), Nifty 50 and
  Dow 30; holdout 2020+ and the 27-fund ETF window, run once on the finalists. The bar: net
  CAGR above the best of the eight in all six stock cells. The count: every configuration
  tried, for a family-wise haircut.
- **`research/style_search_holdout.py`** — the one holdout run. Only managed_mom
  (`research/candidates/b_momentum.py`) cleared the bar, at λ = 1 and λ = 2. λ = 2 led by more
  but zeroed up to 6 Nifty names and trailed CVG by 0.63 %/yr on the point-in-time Dow; λ = 1
  ships — a choice made after the holdout (see Caveats). Bonferroni over 43 configurations
  leaves every adjusted p at 1.0. Its verdict recommended a point-in-time Nifty test before any
  product decision; that test was not run. New: **`--attribution`** prints the per-name E3
  active contribution of the tested managed_mom (λ = 1 and 2) over CVG — the source of the
  late-entrant figures under Caveats, which it reproduces; it also showed the old Dow quote
  had skipped NKE and WMT, the Dow's second and third names, now listed.
- **`research/style_search_pit.py`** — the Dow rebuilt on point-in-time membership for 2020+,
  registered after the holdout was seen, as a check on it. managed_mom λ = 1 trailed CVG by
  0.06 %/yr (t −0.15). The ranks are over each day's members; the bear gate and the
  volatility scale read the full panel, non-members included (as `mmom_ship.py`'s
  point-in-time books also do). No point-in-time Nifty panel exists (it needs NSE's
  constituent history).
- **`research/mmom_ship.py`** — the shipped code re-measured: `nco.compute_nco_portfolio(method="MMOM")`
  on the same panels, book, costs and eras as every other style, every name held. Its weights
  match the tested form plus the floor to max |Δw| 4.2e-17 over 584 month-books (236 Nifty,
  236 Dow, 19 ETF, 93 point-in-time Dow).

### 📏 Measured — the shipped code (`research/mmom_ship.py`)

Monthly, every name held, net of 10bp India / 3bp US costs; E1 2007-13, E2 2014-19, E3 2020+.
Net CAGR %; margin = MMOM minus the best of the eight earlier styles and blends in that cell
(H = HRP, C = CVG, EW = Equal Weight), paired t in brackets:

```
                         Nifty 50                   Dow 30               ETF (27)
                   E1      E2      E3         E1      E2      E3        Mar 2025 →
best of eight    20.21H  19.68C  22.59C     14.39EW 18.50C  15.06C       17.57EW
CVG              19.16   19.68   22.59      14.17   18.50   15.06        17.09
EW               17.93   18.83   22.31      14.39   18.32   14.23        17.57
MMOM shipped     21.23   21.34   24.17      14.63   18.88   15.31        19.35
  margin         +1.02   +1.66   +1.58      +0.25   +0.39   +0.25        +1.79
  (t)            (0.75)  (0.84)  (1.13)     (0.28)  (0.41)  (0.15)       (0.53)
tested form      21.38   21.44   24.28      14.61   18.90   15.45        19.53
  margin         +1.17   +1.77   +1.70      +0.22   +0.41   +0.39        +1.96

Full span (Feb 2007 → Sep 2026; ETF from Mar 2025), net
              CAGR    vol   ret/vol   maxDD   turnover/yr
Nifty  MMOM   22.26  22.40   1.02    −57.2     1.89
       CVG    20.48  22.65   0.94    −58.5     1.48
       EW     19.69  22.25   0.93    −58.4     0.37
Dow    MMOM   16.15  16.91   0.98    −39.1     1.83
       CVG    15.78  16.73   0.97    −39.3     1.41
       EW     15.52  16.48   0.96    −39.9     0.27
ETF    MMOM   19.35  12.68   1.47     −7.5     1.71
       CVG    17.09  13.05   1.28     −7.2     1.39
       EW     17.57  13.70   1.25     −8.0     0.20

Point-in-time Dow, E3 (that day's members, 29-30 names)
       MMOM 11.28 · CVG 11.47 (best of eight) · EW 11.00 · tested form 11.41
       → −0.19 vs CVG (t −0.28), +0.28 vs EW
```

Shipped beats the best of the eight in 6 of 6 stock cells, as the tested form did. The floor's
cost, shipped − tested: Nifty −0.15 / −0.10 / −0.12, Dow +0.02 / −0.02 / −0.14, ETF −0.18,
point-in-time Dow E3 −0.13 %/yr, at about 0.1x/yr less turnover. Over the full span MMOM leads
CVG by +1.78 %/yr on Nifty (paired monthly t 1.75) and +0.37 on the Dow (t 0.56) at the
grid's volatility and 1.2-1.3x its turnover, and Equal Weight by +2.57 on Nifty (t 2.64; E1
alone t 2.12) and +0.63 on the Dow (t 0.97) — nominal t's, computed in review from the monthly
net returns `mmom_ship.py` builds (it does not print them). Every figure here is an every-name
book (`num_positions` = the universe); top-N books were never measured for MMOM. The bear gate
shut 10 Nifty months (2008-11 → 2009-05, 2020-04 → 06) and 13 Dow months (2008-11 → 2009-11),
never on the ETF window. The volatility scale averaged 0.96 Nifty / 0.90 Dow
/ 0.86 ETF (minimum 0.61 / 0.39 / 0.57), 0.74 on the point-in-time Dow in E3.

### ⚠️ Caveats — stated plainly

- **Not significant.** The largest per-era paired t over the best of the eight is 1.13 (Nifty
  E3); Dow E3 is 0.15. Over the full span, Nifty against CVG +1.78 %/yr at t 1.75 and against
  EW +2.57 at t 2.6 (E1 against EW t 2.1) — nominal. The shipped form is a post-holdout
  variant of one of 43 configurations, so none of it survives a family-wise correction (any
  family-wise p is 1.0), nor the survivorship caveat below.
- **Every-name books only.** Every figure holds every priced name (`num_positions` = the
  universe). Top-N books — the app's default whenever the universe is larger than the
  position count, e.g. Nifty 50 at 30 — were never measured for MMOM; there momentum also
  picks which names are held, and the floored names are the first cut.
- **The 2020+ edge sits in a few names, led by late index entrants.** The stock panels are
  today's constituents. The tested form's summed E3 active contribution over CVG (gross, every
  name held; `python research/style_search_holdout.py --attribution`): Nifty +10.3 pts — BSE
  +5.1, TRENT +3.7, BEL +2.4, ADANIENT +1.9, JSWSTEEL +1.5, M&M +1.4; BAJAJFINSV −2.2,
  SBILIFE −1.9 — the top five carrying 143% of the total; Dow +2.0 pts, the net of larger bets
  — NVDA +5.8, NKE +2.0, WMT +1.3, AMZN +1.0, CAT +0.8, CRM +0.8; DOW −2.4, DIS −2.1 — the top
  five carrying 533%. Momentum held the late entrants (BSE, TRENT, BEL, ADANIENT; NVDA, AMZN,
  CRM) through runs that came before they joined the index; a book confined to the index's
  members could not have.
- **On a point-in-time Dow it does not lead:** −0.19 %/yr against CVG (t −0.28), +0.28 against
  EW — a tie at best. The ranks there are over each day's members; the bear gate and the
  volatility scale read the full panel, non-members included, as the research reference did.
- **The Nifty is untested on point-in-time membership.** Its E3 margin rests on the same kind
  of names and is unverified.
- **Three decisions made after the holdout.** λ = 1 over the discovery-ranked λ = 2, chosen
  on the point-in-time Dow (λ = 2 −0.63 %/yr against CVG) and the position-count result (λ = 2
  zeroed up to 6 Nifty names); the ¼ floor, measured above at about −0.1 %/yr; and the
  month-to-date volatility reading — on a first-of-month rebalance that piece is empty, so
  this calendar cannot test it, and a book built mid-month in the app can differ from the
  books measured. The holdout's own verdict recommended a point-in-time Nifty test before any
  product decision, and it was not run (`research/style_search_holdout.py`, RESULT).
- **The gate rarely shuts:** two episodes on Nifty and one on the Dow in twenty years, so
  E1's margin rests on few events. The research panels' closes start in Oct 2006, so for the first
  22 Nifty and 21 Dow rebalances (to late 2008) the gate read under its 24 months; the app
  reads from 2006-01-01.
- **It trades more:** 1.2-1.3x the grid's turnover, 5-7x Equal Weight's on the stock panels.
- **The ETF book is 19 months** (t 0.53). Nothing there can be ruled on.

### 🔧 Changed

- The Style Comparison builds four comparison books per run (was three). The long-run note
  under its table reads "against Equal Weight unless the line names another bar": MMOM's
  `long_run` names the best of the eight earlier styles and blends. MMOM's comparison line is
  dashed (`PEER_DASH`).
- The masthead tagline is built from `METHOD_ORDER`, as the selector already was.
- The cold-start PORTFOLIO panel no longer says "Nothing forecasts a return": it names which
  styles forecast nothing and what the grid and MMOM read.
- The System tab HTML-escapes the registry's evidence sentence.
- `METHOD_SPECS["EQUAL"]["evidence"]` reads "The default because nothing beat it
  reproducibly" (was "nothing beat it") and adds that Managed Momentum led it in every era
  tested, not significantly and partly on late index entrants; the README's style table says
  the same.
- The `pyproject.toml` description and `nco.py`'s module docstring describe five styles:
  Equal Weight, ERC and HRP forecast nothing; the grid and Managed Momentum read the tape, and
  Managed Momentum also a 12-1 momentum rank. The description had Equal Weight selecting
  "from the return covariance structure", which it does not read; the docstring said the
  stack "makes no return forecast of any kind".
- README: a Managed Momentum section; every list of styles updated for five; the intro no
  longer says every book is built only to spread risk; the data-flow paragraph describes the
  close history, its cache and the stand-down.
- Version 12.0.1 → 12.1.0 (`ui/theme.py`, `pyproject.toml`, `requirements.txt`, README).

### 🐞 Known issues — recorded, not fixed

- **The README's Nifty 50 ERC and HRP long-run figures may have read the NESTLEIND dead
  quote.** They come from the 36-candidate allocator harness ("Why Equal Weight is the
  default"; also the ERC, HRP and Equal Weight `evidence` / `long_run` text in `METHOD_SPECS`),
  which is not in this repository, so it cannot be re-run to check. In `style_blends.py`'s
  first iteration the same defect understated Nifty HRP's CAGR by 0.56 %/yr over the full
  span (1.61 in E1). On repaired data `style_blends.py` measures ERC −0.75 and HRP −1.03 %/yr
  against EW on Nifty 50 (−1.33 and −2.70 on Dow 30, which has no such run) — a different
  harness and span, not like for like.
- The close history is fetched on every run, whatever the style, because every comparison
  book is built. One cached batch per universe and day (fetched to today, sliced to each run
  date, kept for the hour); on Nifty 500 or S&P 500 it is a 500-symbol, 20-year batch (about
  a minute on Nifty 500).
- The README cites `research/README.md` and `research/conviction_value_grid.py`; neither is in
  this repository.

## [12.0.1] - 2026-09-28

### Fixed
- **System tab: the CVG units were the pre-v8 seed** (dislocated 1, fading 0.5, building 3, paid
  1.5). The text now reads the live unit table from `cvgrid`, so it shows what the allocator
  applies (dislocated 4, fading 1.5, building 1.5, paid 0.75, …) and cannot drift again.
- A stale `CORE_STATES` comment in `cvgrid.py` (Dislocated is 4 units, not 3).

### Not affected
- pragati.pine v9.2 (legacy TURN removed, settings regrouped) and v9.3 (the ▲ skips conviction's
  quiet regime) change only the signal layer and the pane's display. Pragyam reads the grid and
  its units — no ▲▼ ◆ — so its weights are unchanged.

## [12.0.0] - 2026-09-27 — the Conviction-Value Grid (Pragati v9.1)

### Conviction ladder DOWN · Dislocated 4 units (2026-09-27)

- **The conviction tape reads Ladder down** (pragati.pine v9.1): the day's intraday frames from
  yfinance (`intraday.py`, prefetched per universe in `backdata`), each averaged inside the day;
  days before the intraday history read D · W (`conv ladder down` = 0).
- **Dislocated 3 → 4 units.** `research/cvg_v9.py` (pre-registered, three eras, net of costs):
  +0.29 / +0.13 / +0.10 %/yr over the v8 units on Nifty 50, +0.04 / +0.02 / +0.07 on Dow 30,
  +0.37 / +0.23 / +0.12 on the top-30 Nifty book. The 200-day trend tilt and the neutralised units
  were tested and rejected.
- **Old vs new, each on its own freshly generated snapshots** (monthly, net of costs; v9.0 =
  Ladder up + Dislocated 3, v9.1 = Ladder down + Dislocated 4). Before Nov 2024 only the units
  differ (no intraday history): +0.01 %/yr Nifty 50, −0.07 top-30, +0.07 Dow 30. Since Nov 2024,
  with Ladder down live: −0.35 %/yr Nifty 50 (t −0.8), −1.04 top-30 (t −0.5), −0.08 Dow 30 —
  none significant, and turnover higher (Nifty 1.94x vs 1.45x). On stock books the ladder choice
  reads as neutral-to-slightly-worse so far, consistent with Sanket's head-to-head (a tie on
  stocks; the gain was on indices, commodities and FX). Ladder down is the product decision;
  this is the number to watch.
- **Run log.** The panel fetch logs the intraday ladder's coverage per frame and its time (or
  `cached`), warning for names with no intraday history; the CVG step logs a `Conviction ladder`
  census (names read down vs D · W ↺). The first progress milestone names the intraday fetch.

### CVG units re-confirmed by Sanket's v9 audit (2026-09-27)

#### 📝 Documented — no code change

- Sanket's v9 audit of `pragati.pine` found the v8 audit's scoring biased toward reversion
  (returns demeaned by the era's own mean) and re-measured everything without look-ahead,
  across three eras on daily and weekly bars. The grid's capitulation cell (Dislocated) was
  still followed by gains in every era and Distribution by losses; the other cells read near
  zero. The allocator test behind the v8 units used portfolio returns and is unaffected. The
  units stand. Pragati v9's ▲ is now the capitulation turn, read from this same grid.

### CVG units v8, measured (2026-09-27)

#### 🔧 Changed — four cells re-weighted to Pragati v8

```
                  CHEAP            FAIR             RICH
    UP            Turned 3         Building 1.5     Paid 0.75
    FAINT         Basing 1.5       Idle 1           Stalling 0.75
    DOWN          Dislocated 3     Fading 1.5       Distribution 0.25
```

- **Dislocated 1 → 3, Fading 0.5 → 1.5, Building 3 → 1.5, Paid 1.5 → 0.75.**
  From the Pragati v5 / v7 audit in Sanket (380 instruments, six asset classes,
  20 years, chosen before 2018 and confirmed after): capitulation was followed
  by gains in both eras on every class but crypto; adding at UP·fair earned
  nothing. Pragati v8 is v5 with these units.
- **Re-measured in this allocator** before shipping (`research/cvg_reweight.py`,
  pre-registered; monthly, every name held, net of 10bp India / 3bp US costs):
  v8 − seed units, before / after 2018, %/yr — Nifty 50 +0.42 (t 0.6) / +0.98
  (t 1.5), Dow 30 +0.55 (t 1.0) / +0.89 (t 1.0). v8 − Equal Weight — Nifty +0.83
  (t 2.1) / +0.47 (t 1.3), Dow −0.23 / +0.90 (t 2.4). Turnover falls (Nifty
  1.28x vs 1.47x, Dow 1.17x vs 1.47x before 2018). Shipped because it held in
  both eras on both panels; no single t clears 2. The ETF book (1–27 funds from
  2012) is too thin to test.
- Core states are now Turned and Dislocated; tones follow the action (emerald
  Buy, cyan Accumulate, amber Hold / Trim, rose Exit). The watchlist notes that
  a Dislocated name already carries full weight.

### Conviction-Value Grid (2026-09-26)

#### ✨ Added — a fourth style, read from the Pragati indicator

- **Conviction-Value Grid (CVG) — a 3 × 3 state engine.** A pure reading of the
  Pragati indicator (`pragati.pine`, formerly Dhṛti)
  inside Pragyam's pipeline: same eligibility, top-N, 10% cap, integer lots and
  risk diagnostics as every style, but the weights come from Pragati's two tapes
  and its histogram and nothing else — no covariance, no solver, and none of the
  Pine's ▲▼ ◆ or divergence signals. Conviction (UP ≥ +30 / FAINT / DOWN ≤ −30,
  the tape's inner zone) × value (CHEAP ≤ −θ / FAIR / RICH ≥ +θ, θ = 42.9)
  places every name in one of nine states, and the state is its weight:

  ```
                    CHEAP            FAIR           RICH
      UP            Turned 3         Building 3     Paid 1.5
      FAINT         Basing 1.5       Idle 1         Stalling 0.75
      DOWN          Dislocated 1     Fading 0.5     Distribution 0.25
  ```

  Units are chosen, not fitted. Every name is held; the state sets how much,
  never whether, and the book fills core first when N is below the universe.
  `needs_covariance: False` — like Equal Weight, it allocates over every priced
  symbol.
- **The histogram runs the rows.** Columns (value) move freely. A name moves to
  its conviction tape's row only while the pane histogram CONFIRMS a push that
  way on all three of its channels as the Pine draws them: the column on the
  side of the move (hue), an impulse, building or decelerating tier rather than
  turning (lightness), and not a quiet regime (saturation). Otherwise the row is
  held, and the UI marks it. An uncalibrated histogram lets the row follow the
  tape.
- **The map is graded, as the Pine draws it.** Each cell's units are its
  centre; inside the cell a name's weight blends toward one neighbouring cell
  per axis by how intensely its tape is shaded, on the Pine's own ramps (faint
  0.12 → 0.45 inside the knee, a visible step, bright 0.65 → 1.0 to solid at
  ±60 conviction / ±70 value). A held row keeps between half and all of its cell
  by how intensely the push holding it is drawn. Weight is continuous inside a
  cell and steps where the Pine's shading steps; it never passes a neighbouring
  cell's units (`cvgrid.graded_units`; `nco.CVG_GRADED`).
- **`pragati.py`** — the Pine's conviction engine (Agreement denominator, Auto
  participation, its 20 / 3 / 200 / 20 / 3.0 defaults) with the weekly rung
  RECONSTRUCTED from the forming week, as the Pine rebuilds every higher frame:
  it lands on the settled weekly value to 1e-13 and never sees the rest of the
  week (truncation test: 0.0 difference). The histogram's reading — signal
  EMA(9), the four lightness tiers with the Pine's own gradients, the 0.1σ flat
  band, the quiet regime — ported from section 9; no look-ahead (0.0). Two
  adaptations, stated: the weekly rung normalises over 52 weeks, not 200, and
  the quiet test ranks over the history available (≥ 200 bars) where the Pine
  asks for 800. Also the 3 × 3 engine.
- **`samanvaya.py`** — Samanvaya's value engine, carried whole: stepwise
  partial-correlation driver selection over a 250-day window read 12 days in
  arrears, Fisher / Šidák admission, ridge Gram-Schmidt, the hedge weighed by
  its own out-of-sample skill, the five-member high-passed spread ensemble, the
  seven-member market-strength breadth leg, the variance-restored blend, and
  the weekly value rung. Checked against the Pine's quoted hedge skill: TLT
  0.90 (Pine 0.97), INFY 0.00 (Pine 0.04).
- **Macro drivers** (`backdata.fetch_macro_drivers`) — one batch of 20 series
  per panel, behind the circuit breaker. US yields, INR crosses, dollar index
  and commodities are direct; other 10-year yields are proxied by government-
  bond ETFs converted to yield moves by duration; non-US 2-year yields have no
  proxy and drop out, as the Pine's pooling allows. The basket is EXPANDED with
  Brent, copper and the home equity index (Nifty / S&P 500). The Pine's driver-
  timing rule applies: a driver closing more than a third of a day after the
  name is read at its previous close. A failed fetch degrades the value tape to
  unhedged; it does not end the run.
- **Snapshot schema** — fourteen columns (`conv …`, `value …`, `cvg …`) (the conviction tape and its
  rungs; the histogram, its drawn intensity, tier and confirmation; the value
  tape, its chart reading, hedge and drivers; the state, its age and whether its
  row is held). The panel cache key changes with it, so no stale panel is served.
- **Portfolio tab, on a CVG run** — State (marked "held") / Map units / Push /
  Conv / Value tape / Days columns beside the weight; a **Conviction-Value Map** section
  with the state census and the map (every name placed by its tapes and coloured
  by its state across all nine regions — a point coloured for a region it does
  not sit in is a row being held); and a **Watchlist** of Basing and Dislocated
  names with how far each is from turning and whether the push is behind it.
  The risk heatmap gains Conviction, Value and Push rows.
- **System tab / run log** — names read, the state census, the histogram's
  confirmations and held rows, the hedge applied; the method card describes the
  read → confirm → classify → size pipeline and states the honest bound instead
  of "why not forecast".
- **`research/conviction_value_grid.py`** — reproduces every figure below; the
  pre-registration is its docstring.

#### 📏 Measured (pre-registered before each design was run)

Monthly rebalances through the shipped pipeline, every name held. The two parts
are isolated: **gate** is the book minus the same graded map with rows simply
following the tape; **grading** is the book minus the same engine on flat cells.

```
             CVG − EW             gate                  grading               turnover (CVG / flat / EW)
ETF book     −0.17%/yr (t −0.43)  −0.12%/yr (t −0.93)   +0.16%/yr (t +0.99)   0.91x / 1.18x / 0.47x
Nifty 50     −0.32%/yr (t −0.62)  +0.31%/yr (t +2.17)   −0.07%/yr (t −0.29)   1.47x / 2.30x / 0.33x
Dow 30       −0.41%/yr (t −0.78)  +0.28%/yr (t +1.47)   +0.28%/yr (t +0.99)   1.49x / 2.41x / 0.26x
```

**It does not beat Equal Weight**, and the evidence sentence says so — but it is
within half a percent in every universe and no gap is significant. The
histogram earns its seat on single stocks (+0.3%/yr, a third fewer row changes:
Nifty 8.0 vs 12.0 per name-year) and is neutral on the sector ETFs. Grading is
return-neutral and cuts turnover by a quarter to two-fifths — the opposite of
what was expected before it was measured: flat cells jump a whole band on every
state change, graded weights mostly slide. The two tapes are +0.6 correlated,
so the disagreeing corners stay thin (Turned ~0.6% of name-days, Distribution
~0.1%), and on single stocks the core still trails the floor the next month
(Nifty −0.7%, Dow −0.9%, t ≈ −1.3). The expanded basket passed its
pre-registered test in every universe (median out-of-sample hedge skill ETF
0.01 → 0.45, Nifty 0.005 → 0.23, Dow 0.01 → 0.20). The same panels served every
design in this entry, so read every t as directional.

#### 🏷️ Renamed

- **The indicator: Dhṛti → Pragati** (प्रगति, "progress" — what `c = ΔC / TR`
  measures: how much of a bar's travel became progress). The Sanskrit lineage
  is kept and extended: Siddhi → Nishchaya → Dhṛti → Pragati. `dhriti.pine` →
  `pragati.pine`: title, short title, header, tooltips and alert titles. The
  engine is unchanged. **Alerts created on the old titles must be re-created**,
  and a published TradingView script keeps its old name until republished.
- **The style: Dhṛti Two-Tape → Conviction-Value Grid (CVG)**, named like Equal
  Weight and Risk Parity — for what sets the weight. Method key `DHRITI` → `CVG`.
- **Modules:** `dhriti.py` is split in two — `pragati.py` (the indicator port:
  conviction tape and histogram) and `cvgrid.py` (the style: states, graded
  map, classifier) — the way `samanvaya.py` ports its own indicator.
- **Data columns** are named for what they hold, not for a brand: `conv …`,
  `value …`, `cvg …` (was `dhriti …`). The panel cache key changes with them.
- `research/dhriti_two_tape.py` → `research/conviction_value_grid.py`.

#### 🧪 Tried and withdrawn on the way

- **Conviction Budget** — ERC with risk budgets `1 + 0.5 · C / 100` from the
  conviction tape. Withdrawn as not a reading of the indicator (the covariance did the
  work) and on the numbers: −0.34%/yr against ERC on Nifty 50 (t −2.34); a
  pre-registered weekly-rung variant failed its own bar (t −2.61). Its solver
  was removed and `erc_weights` restored byte for byte.
- **Seven-state two-tape grid** — the faint row merged into one Undecided state,
  no histogram: −0.04 / −0.96 / −1.34 %/yr against Equal Weight on ETF / Nifty /
  Dow. Replaced by the full 3 × 3.
- **Histogram as a weight multiplier** — `units × (1 + 0.5 · push)` on top of the
  states: +0.15%/yr over the grid without it on Dow (t 0.5) for turnover 2.6x →
  3.4x. Withdrawn as a patch on the engine rather than part of it; the histogram
  now decides the rows instead.
- **Flat 3 × 3 cells** — every name in a state at the same units: −0.33 / −0.25 /
  −0.68 %/yr against Equal Weight, at 1.18x / 2.30x / 2.41x turnover. Replaced
  by the graded map, which trades a quarter to two-fifths less for the same
  return.

#### ✨ Added — every style in Analytics

- **Style Comparison.** Analytics compared the book with the benchmark and with
  its own equal-weight shadow; it now also compares it with the book each OTHER
  style builds from the same run. Three questions, three references: the
  benchmark (did it beat the market?), the shadow (with the names fixed, did the
  weights help?) and the other styles (would a different style have done better
  from this date?).
- **Built at run time, frozen with the run.** After the book, the other three
  styles go through the same `compute_nco_portfolio` with the same panel, date,
  prices, requested positions, capital and cap — about 0.7s for all three — and
  are stored in `run_context["peers"]`. A style that cannot build a book (ERC or
  HRP with no estimable covariance) is recorded in `run_context["peer_notes"]`
  and left out; it never fails the run. `run_context["num_positions"]` records
  the requested count.
- **One download, one calendar.** `build_return_series(peer_quantities=...)`
  adds the peers' names to the book's download and values each peer on the
  book's own calendar from its first date. The book's series is identical with or
  without peers (verified), and a combined download that fails is retried with
  the book's names alone. A peer holding a name priced only after the book's
  first date is left out rather than given a fabricated return; a name with no
  price at all is valued out and named, as the book's own are.
- **The table** carries return, volatility, Sharpe and max drawdown per book,
  plus the book's edge over each style, **Overlap** (capital held in common) and
  a **t** on the daily gap with its read (*within* / *beyond noise*, not read
  under 20 trading days). The note explains a differing Equal Weight book by its
  actual cause (listing-order selection below the universe's size, or a
  covariance style's smaller eligible set), and each style's long-run record
  against Equal Weight — a new one-line `long_run` field in `METHOD_SPECS` — is
  quoted beneath it.
- **Chart:** the other styles are thin slate lines, hidden until picked in the
  legend, each with a dash it keeps from run to run.

#### 🔧 Changed

- `compute_nco_portfolio` sorts its output STABLY, so tied weights keep the
  order the allocator filled them in (universe order for 1/N, state-then-room
  for the grid). Figures are unchanged.
- Eligibility copy reads "reads no covariance" rather than "estimates nothing",
  which is untrue of the grid.
- `ledoit_wolf`'s φ is computed in closed form (two matrix products) instead of
  a Python `sum()` over T outer products. The old expression was typed `int`
  (sum starts from 0) and genuinely crashed on `.sum()` with zero observations
  — unreachable in the app, which never calls it below 60. Identical to 2e-16;
  ERC weights move by at most 3e-17.
- Panel build time rises with the value engine: a 30-name, 375-day panel went
  from 7s to 16s on first fetch (cached thereafter).
- The equal-weight shadow is labelled **EW Shadow** everywhere (chart, Head to
  Head, notes). "Equal Weight" is a style whose book can hold different names,
  and both now appear together.
- The Analytics notes follow the style. "Split 1/N instead of by cluster
  variance" and "expect the allocator to trail on return" were printed for every
  style; they now name the style's own weights and state the risk trade only for
  ERC and HRP.
- `build_return_series` returns an eighth element, `peers`.

---

## [11.0.0] - 2026-07-29

### 🧹 Shipping polish

- **Unreachable allocator code removed.** `nco.py` still carried the full Nested
  Clustered Optimization path and an Equal Risk Contribution path, neither of
  which any UI style could reach (`_NCO_STYLES` maps only to `HRP` and `EQUAL`).
  Both branches and the three functions only they called — `nco_weights`,
  `erc_weights`, `min_var_long_only` — are gone; `METHODS` is now
  `("HRP", "EQUAL")` and the module is 571 → 456 lines. Both were measured
  before removal: ERC achieves perfect risk balance (1.00x against HRP's
  1.5–1.7x) but matched HRP on return and Sharpe to within noise in both
  disjoint windows; NCO trailed HRP on return, Sharpe and drawdown in both.
- **Stale Portfolio Style tooltip rewritten.** It still described Swing / SIP /
  Nested Clustered and quoted the superseded nested-window figures
  ("drawdown -11.4% to -7.7%, Sharpe 0.80 to 1.42"). It now describes the two
  shipped styles and carries the corrected disjoint-window result: HRP gives up
  ~1%/yr for roughly a 20% cut in volatility and drawdown.

- **Analytics rebuilt for comprehension.** Four stacked six-card rows (24 cards)
  became a **Head to Head** table with the three books side by side, so
  comparison is a horizontal read instead of a scan across disconnected blocks
  holding figures in memory. Best value per row is marked. Only genuinely
  pairwise statistics (beta, alpha, correlation, tracking error, up/down
  capture) remain as cards, in a **Relationship to Benchmark** block — they have
  no meaning for a single book, which is why they cannot live in the table.
- **Every metric formula verified** against direct computation on a constructed
  series: beta, correlation, R², CAGR, tracking error, volatility, Sharpe,
  Sortino, CAPM alpha, information ratio, up/down capture, max drawdown, Calmar
  and VaR all match exactly. No arithmetic changes were needed.
- **Uniform descriptor captions.** Every chart and table now carries an
  explainer in the same voice, stating what the reader is looking at and how to
  read it. Previously only three of six had one — the Risk Profile heatmap and
  the regime history chart had none, and the performance chart lost its
  descriptor whenever the equal-weight shadow was absent.
- **Vertical rhythm normalised.** The rule is now one `_section_divider()` per
  section boundary in every tab (dividers == headers − 1). Analytics was mixing
  a divider for one boundary and a bare `section_gap()` for the next.
- **Scrollbar palette corrected.** The holdings-table iframe used
  `#8B7E6A` (slate-warm) while `ui/theme.css` uses `--ink-tertiary` (`#4B5563`),
  so that one scrollbar sat visibly lighter than every other surface. Both
  in-iframe tables now use the theme token, with a `#6B7280` hover.
- **Dead code removed; lint is clean at zero.** Unused imports across seven
  modules, unused locals, and a duplicate definition of
  `VERSION`/`PRODUCT_NAME`/`COMPANY` in `app.py` that shadowed the `ui.theme`
  import — two sources of truth for the version string, now one.
- **Shipping hygiene.** `VERSION` → `v11.0.0`; `optuna` dropped from
  dependencies (the calibration it served was removed in v11); `requirements.txt`
  and `pyproject.toml` rewritten to describe the covariance system;
  `.gitignore` added, excluding `__pycache__`, research `.pkl` artefacts and the
  local `core/` version archives.

### 🐛 Fixed — Analytics benchmark alignment & Portfolio table

- **The benchmark line started a bar late and was rebased there.** The chart
  built its benchmark series as `(1 + bench_returns).cumprod()`. `pct_change`
  drops the first bar, so that series began one bar after the portfolio AND
  normalized from day 1 instead of day 0 — silently discarding the opening day's
  move. It also made the chart disagree with the Benchmark Comparison cards,
  which read `bench_returns` directly and were correct.
  `build_return_series` now returns `bench_value`, the benchmark PRICE series
  trimmed to the portfolio's own first date, and the chart normalizes from it.
  Verified: all three traces now share a start date and index to exactly 100,
  and the benchmark reports its true window return (+4.5802%, where the old path
  reported +4.5455%).
- **Equal-Weight Comparison card row** added to Analytics, mirroring the
  benchmark row: equal-weight return, excess return, Sharpe edge, volatility
  edge, drawdown edge and correlation. The benchmark answers "did the book beat
  the market?"; this answers what the allocator is actually accountable for —
  "did it beat the same holdings in equal size?" Volatility Edge is coloured so
  LOWER is favourable, since trading return for lower volatility is the intended
  behaviour rather than a failure.
- **Portfolio table** reordered to Symbol / Units / Price / Weight % / Value
  first with the risk diagnostics after, and sorted by weight descending (was
  cluster-then-weight; the risk heatmap still groups by cluster, where the block
  structure is the point).
- **Table scrollbar** now matches the rest of the app. The holdings table renders
  through `components.html`, an isolated iframe that `ui/theme.css` never
  reaches, so it drew a default OS scrollbar beside every themed one. The global
  scrollbar rule is restated inside the iframe document.


### 💥 Removed — the conviction stack

Roughly **9,900 lines deleted**: `strategies.py` (95 engines), `intelligence.py`
(passport calibration), `portfolio.py` (conviction weighting), plus
`regime.compute_conviction_signals`, the Position Guide and Intelligence tabs,
and the Model Passport sidebar. Each removal followed a measurement:

- **Conviction blend** — no cross-sectional predictive power on this universe
  (IC ~0.00-0.04, sign unstable by horizon); a top-quintile-by-conviction book
  underperformed a bottom-quintile one.
- **95-strategy library** — mean pairwise return correlation **0.972**, an
  effective **1.03 independent strategies of 92**. Structural, not authorial:
  60 random long-only portfolios of the same ETFs measure 0.962 correlated even
  sharing no weights, because the assets are themselves 52% correlated.
- **Per-regime calibration** — never cleared its own significance gate.

### ✨ The system now

- **Two styles only: Risk Parity (HRP) and Equal Weight.** Both travel the
  identical pipeline — same eligibility filter, clustering diagnostics and risk
  decomposition — so any on-screen difference is the allocator and nothing else.
- **Five tabs** (was seven): Portfolio · Analytics · Regime · Broker Sync ·
  System. Regime is retained as context; nothing is conditioned on it.
- **New Portfolio tab** built on what actually drives the book: weight, risk
  share, the risk-minus-weight gap, volatility and independence
  (1 - |correlation to book|), grouped by cluster.
- **Risk Profile heatmap** — successor to the conviction heatmap. Same shape
  (one row per position, diverging colour) with the dimensions that matter, each
  column a within-column percentile oriented so green is calm and diversifying.
- **Risk Structure heatmap** — the correlation matrix quasi-diagonalized by
  cluster, with amber rules on the boundaries. The diagnostic for the method:
  crisp blocks mean real structure, a uniformly warm matrix means one bet.
- **Risk Concentration** replaces Avg Conviction in the header: heaviest
  holding's risk share against its equal share.

### 📊 Honest performance note

HRP **does not beat equal weight on return.** Across two genuinely disjoint
periods it loses 0.96% and 1.23%/yr, while cutting volatility ~20%
(13.81->11.28%, 12.97->10.38%) and drawdown (-6.89->-4.50%, -7.07->-6.15%).
It is a volatility-reduction overlay, not an alpha source.

An earlier nested-window test (2024+ was fully contained in 2023+) reported HRP
beating equal weight; that result does not survive a disjoint split. All figures
in this release use non-overlapping periods.

---

## [Unreleased]

### ✨ Added

- **Third portfolio style: Equal Weight.** The sidebar's Portfolio Style
  selector now offers `Equal Weight` alongside `Swing Trading` and
  `SIP Investment`. It builds an equally-weighted book — the user's selected
  number of positions, drawn from the user's selected universe, funded with
  the user's selected capital, each position receiving an identical
  `100 / N` share.
  - **Selection is unchanged.** All three styles pick the same names: top N by
    conviction, ties broken by value-area position. Style decides only how
    capital is spread across those names — Swing concentrates aggressively
    (`conviction ** 4.5`), SIP moderately (`conviction ** 2.5`), Equal Weight
    not at all.
  - `portfolio.compute_conviction_based_weights()` short-circuits the
    power-law dispersion transform when `investment_style == "Equal Weight"`.
    The check runs **before** `apply_dispersion` / `dispersion_params`, so a
    caller's dispersion arguments can never silently concentrate a book the
    user asked to be equally weighted.
  - The `1/N` weight always satisfies the effective per-position bounds by
    construction (`min_pos_pct_eff <= 1/n <= max_pos_pct_eff`), so the
    clip-renormalize loop is a no-op — a 5-position equal-weight book is a
    clean 20% × 5, with the existing "bounds relaxed" caption explaining the
    departure from the nominal 10% cap.
  - `run_context` now freezes `investment_style` and `capital`, and the System
    tab reports the style as **Portfolio Style** with a style-aware Weight
    Formula (`1 / N (equal weight)`) and Methodology card. As with the rest of
    `run_context`, this is the style the book was *actually* weighted under —
    browsing the sidebar after a run cannot relabel a curated portfolio.
- **Analytics: an equal-weight comparison trace.** On Swing Trading and SIP
  Investment runs, the Relative Performance chart now carries a **third line** —
  the same selected names, same anchor, same capital, split `1/N` — beside the
  portfolio and the benchmark. The benchmark answers *"did the book beat the
  market?"*; this answers *"did the conviction weighting earn its complexity?"*,
  a question the benchmark cannot address. A caption under the chart states the
  resulting edge (or drag) in one number.
  - The isolation is only valid because selection is identical across styles, so
    the shadow book differs from the real one in **weighting alone**. Its units
    are `floor((capital / N) / anchor_price)` — exactly what an Equal Weight run
    of the same scope would have produced, integer-lot flooring included, rather
    than an idealized fractional `1/N`.
  - `analytics.build_return_series()` takes an optional `alt_quantities` vector
    and values it off the **same** price panel, returning it as a sixth tuple
    element. Sharing one fetch is not just a cost saving: two independently
    built series could land on different start dates after the leading-row trim
    and would then be normalized from different bases — a silently wrong
    comparison. Returns an empty Series when not requested.
  - `charts.create_benchmark_comparison_chart()` accepts `alt_series` /
    `alt_label` and draws it dashed violet (portfolio amber solid, benchmark
    cyan dotted).
  - Suppressed on Equal Weight runs, where the trace would draw the portfolio
    line twice.
- **Value-Area (vap) removed from the conviction blend.** It measurably
  ANTI-predicted forward returns and was the specific cause of the composite
  score's sign instability. Four independent lines of evidence, all agreeing:
  - **Signal IC** negative at every horizon tested: 5d `-0.049`, 10d `-0.032`,
    21d `-0.080`, 42d `-0.004`.
  - **Quintile spread inverted** — a bottom-5-by-vap book beat a top-5-by-vap
    book by +12.5% CAGR.
  - **Blend IC improves at every horizon** once it is dropped, and the 21-day
    sign flip is repaired: the six-signal composite scored `-0.040` at 21d,
    the five-signal composite scores `+0.022`.
  - **Portfolio return improves in 4/4 (window x style) cells**, with Sharpe up
    in all four. Measured on the shipped code path, all 30 ETFs held:

    ```
                         2024+ window        2023+ window
    before (with vap)  SIP -1.01%  Swing -0.56%   SIP +0.52%  Swing +1.09%
    after  (no vap)    SIP +0.72%  Swing +1.51%   SIP +1.96%  Swing +2.73%
    ```

  The cause is structural, not statistical: `vap` is a mean-reversion construct
  ("price at a discount to accepted value = buy") applied to trending
  sector/thematic instruments, so its sign was wrong by construction rather
  than merely weak. Note the individual t-statistics remain below 2 (max
  +1.35) — the confidence here comes from four independent measurements
  agreeing plus a mechanism, not from any single test.
  - `DEFAULT_WEIGHTS` is now five signals at 1/5. `w_vap` no longer exists.
  - Calibration searches a 4-simplex (`_softmax4`); `PASSPORT_VERSION` →
    `v9-pragyam-conviction-novap`, invalidating v8 passports so every scope
    recalibrates without vap.
  - `vap` is still COMPUTED and surfaced as a diagnostic (`vap_value`), and the
    regime detector's `acceptance` factor still uses it — that is a different
    consumer and was not measured as harmful. `va_pos` (position inside the
    value area) is a distinct quantity and still breaks selection ties.
  - The VAP column is removed from the holdings table and the conviction
    heatmap; freed width returns to Symbol and Signal.
- **MA-alignment (`ma_signal`) removed from the conviction blend.** Same gate as
  vap, same verdict:
  - **Signal IC zero-to-negative at every horizon**: 5d `+0.005`, 10d `-0.018`,
    21d `-0.030`, 63d `-0.068`.
  - **Blend IC rises at every horizon** once it is dropped, and the 5-day
    composite reaches `+0.063` at **t = +2.55** — the only statistically
    significant reading produced anywhere in this testing.
  - **Portfolio improves 4/4 (window x style)** on the shipped code path:

    ```
                      2024+ window            2023+ window
    with vap + ma   SIP -1.01%  Swing -0.56%   SIP +0.52%  Swing +1.09%
    vap removed     SIP +0.72%  Swing +1.51%   SIP +1.96%  Swing +2.73%
    both removed    SIP +1.17%  Swing +2.03%   SIP +2.45%  Swing +3.47%
    ```

  `ma_signal` was a coarse count of five boolean MA conditions mapped onto
  `[-2, +2]`; whatever trend content it carried is already expressed by RSI at
  finer resolution, so on a 30-name cross-section it diluted the blend rather
  than adding to it. `ma_count` is retained as a displayed diagnostic.
  - The blend is now four signals — RSI, Oscillator, Z-Score,
    Strategy-Endorsement — at 1/4 each. Calibration searches a 3-simplex
    (`_softmax3`); `PASSPORT_VERSION` → `v10-pragyam-conviction-rsi-osc-z-strat`.
  - MA column removed from the holdings table and conviction heatmap.

  **Caveat carried forward:** vap and ma were both removed on the strength of
  the same ~3 years of ETF history. Each removal is independently supported
  (negative IC, blend IC improvement, 4/4 portfolio cells) and each has a
  mechanism, but sequential pruning guided by one dataset is itself a form of
  selection. Individual t-statistics remain below 2 (max +1.65).

- **New curation stack: covariance-based portfolio construction (`nco.py`).**
  Two new Portfolio Styles — **Risk Parity (HRP)** and **Nested Clustered (NCO)**
  — that select AND weight purely from the return covariance structure. They
  read no conviction score, no regime passport and no strategy endorsement; the
  95 strategies are not run at all and Phase 1.5 calibration is skipped.
  - **Why a second stack.** Grinold's Fundamental Law bounds excess return from
    FORECASTING at `IR = IC x sqrt(BR) x TC`, which on this universe
    (rho 0.517, ~1.9 effective bets, measured TC 0.88-0.92) is ~1%/yr. That
    bound does not constrain covariance-based allocation, which forecasts
    nothing — covariance is estimable from a few hundred observations in a way
    expected returns are not (López de Prado 2016, 2019).
  - **What it actually delivers — measured on the shipped module across two
    GENUINELY DISJOINT periods (an earlier nested-window test flattered it):**

    ```
                       CAGR    vs 1/N     Vol   Sharpe    MaxDD
    A 2023-12..2024-12
           Equal      27.30%   +0.00%  13.81%    1.83    -6.89%
           HRP        26.33%   -0.96%  11.28%    2.14    -4.50%
           NCO        26.22%   -1.08%  11.53%    2.09    -4.67%
    B 2025-01..2026-07
           Equal      12.31%   +0.00%  12.97%    0.96    -7.07%
           HRP        11.08%   -1.23%  10.38%    1.07    -6.15%
           NCO        10.74%   -1.57%  10.36%    1.04    -6.24%
    ```

    **Neither beats equal weight on return** — both lose ~1-1.6%/yr in BOTH
    periods. What is consistent is risk: HRP cuts volatility ~20% and improves
    drawdown and Sharpe in both windows. The accurate description is a
    volatility-reduction overlay costing ~1%/yr of return, not an alpha source.
    HRP beats NCO on CAGR, Sharpe and drawdown in both windows — prefer HRP.
  - An earlier nested-window test reported +0.13% to +0.78% excess return. Those
    windows were not independent (2024+ was 100% contained in 2023+), and the
    return edge does not survive a disjoint split. Research scripts showing
    +3.2% to +8.9% were weaker still — a 20/27-period sub-sample with no
    position cap.
  - Ward clustering on the correlation distance finds **K ~= 3** (silhouette
    ~0.28), independently matching the eigenvalue participation ratio of 2.95:
    three real risk clusters inside 30 tickers.
  - HRP is the recommended default — it inverts no matrix, produced the best
    drawdown, and holds every name. NCO uses inverse-variance within clusters
    and min-variance across them; min-variance *within* clusters was rejected
    because it returned corner solutions concentrating the book in 8 of 28
    names, defeating a 30-position mandate.
  - `_apply_cap` enforces the position cap by headroom-fill rather than
    clip-and-renormalize. The naive version does not converge — dividing by a
    post-clip sum below 1 pushes capped names straight back over the line
    (measured: 12.500070% against a 12.5% cap). No floor is applied at all: a
    floor would fight the method, since a redundant asset whose risk a cluster
    peer already carries *should* receive a small weight.
  - Runs in ~2s against ~27s for the conviction path when the panel is cached.

### 🐛 Fixed — live data pipeline

- **63% of the ETF universe was silently missing from every book.** Each
  symbol's indicator frame is indexed by its OWN print dates, and the snapshot
  loop skipped any symbol without a row on the exact snapshot date. A thinly
  traded instrument that simply didn't tick that day wasn't *stale* — it was
  **gone**: excluded from candidates, from conviction scoring, and from the
  portfolio. Measured on a live run for 2026-07-28, yfinance had not yet
  published that bar for 19 of 30 ETFs, so the app curated an **11-position**
  book from a 30-name universe and reported it as complete.
  - `generate_historical_data` now reindexes every symbol onto the shared
    trading calendar with a **bounded** forward fill (`ffill(limit=5)`). A short
    data gap carries the last known values across; anything that has genuinely
    stopped trading still drops out. The limit is what makes it safe — an
    unbounded fill would keep a delisted instrument in the book forever at a
    frozen price. Leading NaNs are untouched, so a symbol still cannot appear
    before its history begins.
  - Verified end to end: names per snapshot went from `min 11` to
    `min 30 / median 30 / max 30`, and a live run went from
    `Candidates: 11 / Positions: 11` to `Candidates: 30 / Positions: 30`.
  - **This also reconciles the app with the research harness.** Every backtest
    in this release was run on a 28-name panel built directly from yfinance,
    which bypassed this path — so the measured results described a
    well-diversified book while the live app was producing a far more
    concentrated one. They now describe the same portfolio.

### 🐛 Fixed — full-system audit

- **Strategy Endorsement was statistically noise on any universe above ~150
  symbols.** `BaseStrategy._allocate_portfolio` clips weights to a 1% floor,
  but strategies are handed the WHOLE universe (they filter nothing), so once
  the candidate count passes ~100 the average weight `1/N` falls below that
  floor, the floor binds for essentially every name, and the weight
  distribution collapses to a **single value** (measured: 500 candidates → 1
  distinct weight). Phase 2 ranked its top-quartile endorsement vote on that
  flattened column, so `nlargest` fell through to DataFrame row order — i.e.
  the vote was cast by *universe ordering*. Measured top-quartile overlap with
  the strategy's true ranking: **21.6% at N=500 against a 25% random-chance
  baseline.** That noise then entered conviction as a full sixth signal at a
  weight `calibrate()` is structurally forbidden from learning away.
  - `_allocate_portfolio` now emits `raw_weight_pct`, the strategy's own
    conviction *before* the bounds, and Phase 2 ranks the vote on it.
    Post-fix overlap: **100% at every N tested.**
  - A strategy whose ranking column is constant (e.g. the equal-weight fallback
    taken when its multipliers degenerate) now **abstains** instead of casting a
    row-order vote. Run logs report votes cast vs abstentions, and a run where
    nobody voted raises a warning rather than silently scoring on five signals.
- **The allocator's bounds loop always exited after one pass.** It tested
  `abs(sum - 1.0) < 1e-6` immediately after dividing by the sum — true by
  construction — so the final normalize left names outside the bounds it exists
  to enforce (measured: 14 of 40 below the 1% floor). It now converges on the
  bounds themselves, with the floor **dropped** (not tightened to `1/n`, which
  admits only the uniform solution) when `n * 1% > 1` makes it infeasible.
- **The Cash card was red exactly when the system was working.** Thresholds ran
  `<5% = danger`, but integer-lot flooring leaves ~0.5–2% residual by
  construction, so the correct outcome painted red on *every* run while a book
  leaving ≥15% of capital uninvested painted green. Inverted to match what the
  engine is for: full deployment is success, large idle cash is the defect.
- **Deployed / Cash were computed against the live sidebar capital.** Streamlit
  reruns on any widget change, so nudging the capital input repainted those
  cards against a number the book was never sized for — without recurating a
  position. Now read from the frozen `run_context`, same as every other scope
  value (the A12 class of bug).
- **Calibration and inference scored rows differently.** `_weighted_score` gave
  a missing signal a neutral 0 at *full weight*, while
  `regime.compute_conviction_signals` renormalizes weights over the signals that
  actually have data. Weights were learned under one composition rule and
  deployed under another — invisible for a universe-wide dead signal, wrong for
  partial coverage (e.g. short-history names missing `ma200`). The harvest now
  carries per-signal availability flags and `_weighted_score` renormalizes per
  row, matching inference exactly. `PASSPORT_VERSION` → `v8-pragyam-conviction-renorm`,
  which invalidates v7 passports so every scope recalibrates against the
  corrected objective.
- **Failed calibration re-paid its full cost on every run.** Failure is a common
  path (the significance gate needs ≥ `min_calibration_dates()` in-family dates,
  which many scopes lack), and it is the expensive one: `build_harvest` is an
  `iterrows()` loop over the whole estimation panel (~200k row iterations at 500
  symbols) that ran *before* `calibrate()` could fail-fast. A session-scoped
  negative cache keyed on `(scope, anchor date)` now short-circuits the repeat,
  and both Reset paths clear it so a deliberate reset always re-tries.
- **Passports overstated their own evidence.** `n_train_dates` reported the
  train partition's date *span* (~70) while the IR behind it is estimated from
  non-overlapping dates only (~7) — making a 5-parameter, 100-trial search look
  far better evidenced than it is. Passports now also record
  `n_train_ic_dates` / `n_val_ic_dates`, and the Intelligence card reports
  "N independent dates of M spanned".
- **The circuit breaker counted cumulative, not consecutive, failures.**
  `_on_success` reset the counter only in `HALF_OPEN`, and the breaker is a
  process-lifetime singleton, so five unrelated transients spread across hours
  of successful calls would trip it. A success in `CLOSED` now clears the run.
- **Re-scoring an already-scored portfolio was a silent no-op.**
  `compute_conviction_signals` merged only columns *absent* from the input, so
  the result tabs (which pass the curated book) ran a full scoring pass and
  discarded it, returning the stale values. Recomputed signals now replace the
  old ones.
- **`_clean_data` substituted another security's price level for a missing MA.**
  The fallback was the universe's *median price*, which in a per-symbol
  deviation term manufactures a huge fake premium/discount purely from the
  price-level gap (a ₹50 name against a ₹1,200 median reads as a 96%
  discount). Not a rare path: `ma200 weekly` needs ~4 years of weekly bars and
  the fetch window is at most ~2 years, so it is NA for every symbol on every
  run and all 65 of its references consumed this fallback. Now falls back to
  the symbol's own price — deviation exactly 0, the correct "no information"
  value.
- **`MIN_TOTAL_DATES = 20` was vestigial.** It had been dominated by
  `min_calibration_dates()` (142 at the defaults) since v10.0.1 — two numbers
  describing one requirement, one of them wrong. Removed; the requirement is
  now derived in one place.

---

## [10.0.1] - 2026-07-06

### 🐛 Fixed

- **Calibration was mathematically unreachable — it can now actually happen.**
  Phase 1.5 built its harvest from the 100-day `_REGIME_LOOKBACK_FILES`
  display panel: at most 90 harvest dates → 45 validation dates → at most
  **5** non-overlapping paired validation dates, while the paired
  significance gate requires **8** (`MIN_PAIRED_VAL_DATES`). Every
  calibration therefore burned 100 Optuna trials and then failed the gate,
  by construction — the display window and the statistical gate had never
  been reconciled. The fix sizes the data supply from the inference
  requirement instead of weakening any gate:
  - `intelligence.min_calibration_dates()` derives the in-family date count
    the gate implies (142 at the defaults: 8 paired dates × horizon 10 under
    a 50/50 split) — the documented data-supply contract.
  - New `app._CALIBRATION_LOOKBACK_FILES = 375` (~18 months): a dedicated,
    cached estimation panel fetched **only** when a scope actually needs
    calibrating (reused passports never pay for it). The regime card, chart,
    and curation stay on the fast 100-day panel. Regime-family labels for
    the harvest are computed over the estimation panel itself.
  - `calibrate()` now **fails fast on reachability** before the Optuna
    search: if the validation partition cannot possibly yield 8 paired
    dates, it reports the shortfall as the data requirement it is (with the
    family's actual date count and the required minimum) instead of burning
    100 trials and reporting what looked like sampling bad luck. All
    integrity rails (paired t-test, positive val-IR, shrinkage, embargo,
    non-overlapping stride) are unchanged — a regime family that genuinely
    lacks history still honestly refuses to calibrate.
- **Sidebar regime card (and passport card) froze on pre-run state after a
  completed analysis.** The sidebar paints before `_run_analysis` executes,
  and the only post-run repaint path was the calibration-success rerun —
  which never fired (see above). `main()` now issues one `st.rerun()` after
  the run flags are popped (cannot loop; the repaint pass is fully
  cache-hit), so the regime card, passport card, and result page always
  reflect the run that just finished.
- Beats-default failure message now quotes the actual gate threshold
  (`MIN_PAIRED_T_STAT = 1.895`); it previously said `t>=1.645`.
- **Manual Calibrate button (Intelligence tab) harvested from the 100-day run
  panel**, which the reachability gate makes a guaranteed fail — it now
  fetches the same `_CALIBRATION_LOOKBACK_FILES` estimation panel Phase 1.5
  uses (regime-conditioned over that panel), falling back to the run panel
  only if the estimation fetch comes up short.
- **Execution summary's "Total Duration" reported session age, not run
  time**: the per-session metrics tracker's `start_time` was never reset
  between runs. `_run_analysis` now resets the run clock alongside
  phases/errors/warnings.

- **F&O universe fetch always fell to the NIFTY 500 proxy**: NSE removed the
  "SECURITIES IN F&O" JSON index (hard 404), and the nsepython fallback used
  `nse_get_advances_declines()` — advance/decline breadth data, not the F&O
  list — silently mislabeled as F&O. The canonical **derivatives market-lots
  file** (`fo_mktlots.csv`, nsearchives host) is now the primary source, with
  structural validation of the payload (the legacy archives host answers
  HTTP 200 with a PDF error page) and a ≥100-symbol plausibility floor. The
  wrong-source nsepython fallback was removed; the NIFTY 500 last resort now
  labels itself honestly as a depth proxy.
- **Plot containers were clipped at the bottom with a phantom scrollbar**:
  `.stPlotlyChart` drew a real 1px border while Streamlit sizes that box to
  the exact figure height, so every chart overflowed by 2px — bottom corners
  cut square while the top rounded fine. The stroke is now an inset
  box-shadow ring (zero layout cost) and the inner wrapper clips rather than
  scrolls.
- **Section vertical rhythm was structurally broken**:
  `.section-hdr:first-child { margin-top: 0 }` matched EVERY header (each is
  the only child of its own stMarkdownContainer), silently zeroing the sp-10
  section break app-wide — real breaks degraded to Streamlit's ~1rem flex
  gap sitting next to 4–5rem divider/gap breaks (the "random dividers,
  uneven rhythm" symptom). The collapse now happens at the element-container
  level, so only a header that opens its tab panel/column sheds the margin.
  The divider-adjacency guard used `:has(> .section-divider)` — a
  direct-child combinator that can never match Streamlit's nested DOM —
  corrected to descendant form.

- **Analytics: chart legend and Benchmark card disagreed** — the Relative
  Performance chart's benchmark series was a bare `(1+r).cumprod()`, which
  starts at (1+r₁) on the first *return* date: the plotted line began one
  trading day after the portfolio line and the legend's `last/first − 1`
  silently dropped day 1's benchmark return, while the Benchmark Comparison
  card compounded the full series. The display series now anchors a 1.0 at
  the portfolio's base date, making the line, legend %, and card one number
  (verified to float precision).
- **Analytics: "CAGR" was not annualized for 20–251-day windows** — the
  annualization exponent was capped at 1 (`min(252/n_days, 1)`), so the
  "CAGR" subtext just repeated the raw period return under the wrong label,
  Calmar's numerator wasn't annualized, and the Info Ratio divided a
  period-return spread by an *annualized* tracking error (systematically
  understated for sub-year windows). CAGR/Alpha/Calmar/Info-Ratio now use
  true geometric annualization (252/n_days exponent) in both the headline
  and the aligned-alpha paths; the existing `cagr_meaningful` 60-day gate
  still keeps sub-quarter annualizations off the UI.

### 🎨 Improved

- **One rhythm doctrine — the section header owns the break** (documented on
  `_section_divider`). Removed the pre-header dividers (Portfolio →
  Conviction Signals, Position Guide table, Regime Score History, System
  Methodology, Analytics Returns) and pre-header `section_gap()`s (Analytics
  Benchmark Comparison, Risk Metrics), so every section boundary is the same
  sp-10 break. Dividers remain only at non-headered boundaries: KPI band →
  tab strip, heatmap → CSV action, tabs → footer, and the landing page's
  card blocks.
- **Single-bar, monotonic progress timeline.** All run milestones render into
  the one `progress_container` bar with strictly non-decreasing percentages,
  banded by phase: Phase 1 (Data & Regime) 0–20, Phase 1.5 (Intelligence)
  20–35 — every branch (ready/skipped/calibrated/failed) lands on 35 — and
  Phase 2 (Strategies & Curation) 35–100. Previously the bar jumped
  backwards (25 → 21 entering calibration, 28 → 25 entering Phase 2).
- **Milestones now state only what is true when shown, in Title Case.**
  "Running strategies · 95 strategies" (hardcoded, shown before discovery)
  became "Discovering Strategies" → "Running Strategies · {n} strategies";
  "Aggregating holdings" (shown *before* the strategy loop) was replaced by
  live in-loop updates ("Strategy {i}/{n} · {k} candidates", sweeping
  38→65); "Phase 1 Complete" now reports the detected regime and confidence
  instead of "Data acquisition ready".
- **Terminal log now mirrors the milestone trace.** Each phase logs a section
  with its load-bearing facts (panel size, detected regime, strategy /
  candidate / position counts), and the Phase 1.5 intelligence outcome —
  including the skip/fail *reason*, previously never printed — is logged via
  `_log_intel_outcome`. Execution-summary polish: phase timings print in
  Title Case (was raw `snake_case`), `total_execution` no longer double-lists
  inside its own breakdown, the backtest-only "Rebalances: 0" row is hidden
  on live runs, and Errors/Warnings section headers no longer render as
  "⚠️: Errors".

---

## [10.0.0] - 2026-07-02

### 🔍 Full-System Correctness & Rigor Audit

A comprehensive audit of every module (see `AUDIT_DIRECTIVES.md` for the full
finding-by-finding record) surfaced and resolved issues spanning calibration
integrity, data correctness, portfolio construction, analytics, infrastructure,
and UI truth-in-labeling. Every fix was empirically validated (statistical
false/true-positive rate tests, bit-identical numerical comparisons, or
end-to-end pipeline runs), not merely reviewed.

**Breaking / behavioral changes**

- `PASSPORT_VERSION` bumped to `v7-pragyam-conviction-strat`, auto-invalidating
  all prior passports (v4/v5/v6). Recalibration is required for every scope.
- Intelligence Mode will calibrate **less often** than before: a paired
  significance test now gates every passport save (see below), so a scope
  without a genuine, statistically-demonstrable edge over the 1/6×6 default
  will honestly report a skip reason instead of deploying a calibration.
- `portfolio.compute_conviction_based_weights`'s `dispersion_params` now
  expects a bare `gamma` float; a legacy `(boost, penalty)` tuple is still
  accepted for backward compatibility (only its first element is used).
- The dark/light theme toggle (never functional — see below) has been removed
  entirely; Obsidian Quant dark is now the only theme.

### ✨ Added

- **Strategy Endorsement** — a sixth conviction signal. Each of the 95
  strategies' own top-quartile picks (by its internal weighting) casts an
  "endorsement vote"; a symbol's cross-sectional percentile rank of votes
  becomes `strat_signal`. Previously every strategy's computed weights were
  discarded after aggregation and the union of "candidates" across 95
  strategies was ~= the entire data-valid universe, so the strategy layer
  contributed zero information to selection. `w_strat` cannot be calibrated
  historically (no historical vote data exists) and stays fixed at its
  default weight; the calibrator learns the other five signals on a 5-simplex
  scaled to fill the remaining mass.
- **Regime-family-conditioned calibration** — the calibration harvest is now
  filtered to dates that actually occurred in the target regime's FAMILY
  (Bull/Chop/Bear Mix) before any learning happens. Previously a passport
  keyed "BEAR" was estimated on the entire trailing window regardless of
  regime; the label distinguished only when a calibration happened to run.
- **Statistically-significant beats-default gate** — a passport is saved only
  when the learned weights beat the default baseline by a paired one-sample
  t-test on per-date IC differences (not a naive point-estimate IR
  comparison, which was found to accept ~40% of pure-noise calibrations at
  realistic validation-date counts). Deployed weights are shrunk toward the
  default in proportion to out-of-sample confidence.
- **Purged, non-overlapping IC estimation** — embargoes the train/val
  boundary and samples Information Coefficients on non-overlapping dates
  only, removing the serial-correlation bias that inflated the naive
  overlapping-window IR estimate.
- **Continuous power-law position dispersion** — `adjusted = conviction **
  gamma` replaces the median-step boost/penalty formula, which created up to
  a ~13x weight ratio between two candidates one conviction point apart.
- **Position-bound feasibility** — the 1%/10% bounds are automatically
  relaxed to the minimal value that restores feasibility when `num_positions`
  makes the nominal bounds mathematically unsatisfiable (e.g. 5 positions
  cannot all satisfy a 10% cap).
- **Frozen run context** — result tabs read the exact (universe, index,
  regime, mode, anchor date) a curated portfolio was produced under, not live
  sidebar state, so browsing the sidebar after a run can no longer re-score
  an already-curated portfolio under a different scope or resolve Analytics
  against the wrong benchmark.
- **Per-session execution metrics** — `metrics.get_metrics()` now returns a
  tracker scoped to `st.session_state` under Streamlit, so concurrent users
  no longer share/interleave phase timings, errors, and run IDs.
- Volume-dependent-signal coverage warning on the Portfolio tab, and an
  upfront warning when selecting the Currency universe (FX pairs report zero
  volume, so Oscillator/Z-Score/Value Area are structurally unavailable).
- `analytics.resolve_risk_free_rate` — resolves the risk-free rate to the
  benchmark's currency zone (6.5% INR vs 4.5% USD) instead of always using
  the INR rate.
- `AUDIT_DIRECTIVES.md` — the full audit record with literature citations.

### 🔧 Fixed

- **Benchmark resolution** for non-NIFTY universes (US Indexes, Commodities,
  Crypto, Currency) — the universe-level fallback map's keys never matched
  real universe strings, so every non-NIFTY book was silently benchmarked
  against NIFTY 50 in the Analytics tab.
- **Trading-day vs calendar-day warm-up** — indicator warm-up was measured in
  calendar days where trading days were required, leaving ~30% of every
  historical panel with NaN `ma200`/`ma90 weekly` still emitted as usable
  snapshots.
- **RSI warm-up mis-fill** — the "all-gains → RSI=100" backfill also stamped
  genuine warm-up NaN rows as a maximally-overbought 100.
- **Liquidity Oscillator warm-up contamination** — `fillna(1.0)` on the
  volume-moving-average and price-range guards fabricated large synthetic
  values instead of propagating NaN, contaminating roughly bars 20-40 of
  every symbol's oscillator.
- **Volume-profile NaN-bar crash** — a bar with valid close/volume but NaN
  high/low raised an uncaught `ValueError`, aborting the entire data-fetch
  phase for every symbol in the run, not just the offending one.
- **Volume-profile performance** — the per-window histogram build is now
  vectorized via a difference-array + cumsum (~4-5x faster, validated
  bit-identical to the original per-bar loop).
- Zero-signal symbols (absent from the live indicator snapshot) are excluded
  from top-N selection instead of competing at a neutral 50 conviction score.
- Weight-renormalization over available signals only, so a universe missing
  volume-dependent signals (FX, some futures) doesn't have its conviction
  range compressed toward 50 by structurally-dead weight slots.
- BBW volatility classification switched from absolute thresholds to
  percentile-within-window, so FX (tiny absolute BBW) and crypto (large
  absolute BBW) are read relative to their own normal range instead of being
  permanently mis-classified.
- CAGR/Alpha/Calmar cards are hidden (not silently mislabeled) when the
  return window is under 60 trading days — annualizing a sub-quarter window
  linearly extrapolates a few days of noise into a full year.
- Passport import now validates weights numerically and as a simplex
  (previously only checked key presence — `{"w_rsi": 37, ...}` imported
  without error) and rejects re-importing a defaults-shape export.
- India-index constituent fetching is now cached (`@st.cache_data`), fixing
  repeated NSE HTTP round-trips on every sidebar rerun.
- TLS verification restored by default on NSE archive requests (was
  unconditionally disabled); only relaxed as a last-resort retry on a genuine
  SSL failure.
- Removed the NIFTY 200 Wikipedia fallback that fabricated a "top 200" from
  an alphabetically-ordered constituent table.
- Single source of truth for the default ETF universe (`universe.ETF_UNIVERSE`;
  a divergent third hardcoded copy in `backdata.py` is gone).
- Broker Sync no longer zeroes a template's existing quantity when a matched
  holding was curated at 0 units — left untouched, like a non-match.
- Retry-with-backoff is now actually applied to the yfinance download (was
  imported but never wired in).
- Removed a 1.5s blocking `time.sleep` from the end of every successful run;
  strategy failures are now logged instead of silently swallowed.

### 🗑️ Removed

- Dead UI components with zero call sites: `render_theme_toggle` (ran inside
  a zero-height sandboxed iframe — was never clickable), `render_info_box`,
  `render_warning_box`, `render_chart_skeleton`, `render_collapsible_section`
  (+ `_close`), `render_export_button_row`, plus their corresponding dead CSS.
- The `[data-theme="light"]` CSS token/override blocks (unreachable given the
  removed toggle, and most components hard-code dark colors inline anyway).

---

## [9.3.0] - 2026-07-01

### 🎯 Regime Detector — Fixed Weights (No Calibration)

**Changed**

- The market-regime detector now uses **fixed 8-factor weights** (`regime.FACTOR_WEIGHTS`)
  — it is no longer calibrated. This adopts the legacy hardcoded-weighting design,
  retaining the current 8th `acceptance` (volume-profile) factor at a fixed weight.
  Only the **conviction blend** is calibrated (unchanged). Factor math, thresholds,
  and the regime hierarchy are identical to before.

**Removed**

- The entire regime-factor calibration layer: `intelligence.RegimeFactorPassport`,
  `calibrate_regime_factors`, `get_active_factor_weights`, `build_regime_harvest`,
  `_regime_ir`, `_softmaxN`, `regime_passport_filename`, `REGIME_PASSPORT_VERSION`,
  `REGIME_FACTOR_NAMES`, `DEFAULT_FACTOR_WEIGHTS`, `MIN_REGIME_DATES`;
  `regime.build_regime_factor_history` + `_resolve_factor_weights`; the Phase 1.4
  calibration step; and the `.passports/regimefactors_*.json` passport type.
- `MarketRegimeDetector.detect()` simplified — dropped the `(universe, index, mode)`
  parameters (regime is no longer scope/mode-dependent).

---

## [9.2.0] - 2026-07-01

### 📈 Analytics — Track the Curated Book vs Benchmark

**Added**

- **Analytics tab** — measures the LIVE curated portfolio's performance against a
  **universe-matched benchmark** (NIFTY 500 for nifty500, S&P 500 for us_sp500,
  NIFTY 50 default, etc.). Adapts the standalone SWING Analysis engine into a new
  `analytics.py` module. Core scope: a timeframe selector (1M…MAX / YTD), a
  normalized portfolio-vs-benchmark chart (indexed to 100), and metric-card rows
  for risk-adjusted (Period Return, CAGR, Alpha, Sharpe, Sortino, Calmar, Info
  Ratio), risk (Volatility, Max Drawdown, VaR/CVaR, Beta, Tracking Error) and
  benchmark comparison (Benchmark/Excess return, Up/Down capture, Correlation, R²).
- `analytics.py` — `resolve_benchmark`, `fetch_analysis_data`, `compute_metrics`
  (behaviour-preserving port of the SWING engine), and `build_return_series`
  (maps the curated `symbol`/`units` book → aligned return series). No CSV/Excel
  upload — reads `st.session_state.portfolio` directly.
- `charts.create_benchmark_comparison_chart` — the normalized comparison line
  chart, re-themed to Obsidian Quant (amber portfolio, dotted cyan benchmark).

**Changed**

- Result tabs are now seven: Portfolio · Position Guide · **Analytics** · Regime ·
  Intelligence · Broker Sync · System.
- Regime tab hero row rebuilt as one self-contained HTML flex block (factor scores
  left, regime badge right, flush height) — reliable centring/alignment. Regime
  factor bars render as center-anchored diverging bars (signed [-2,+2]); badge
  background dimmed to a soft state-hue tint.

---

## [9.1.0] - 2026-07-01

### 🔗 Broker Sync — Curate → Sync → Execute

**Added**

- **Broker Sync tab** — writes the live curated portfolio's per-symbol units into
  broker order-template JSONs (e.g. Kite `ETF.json` → `params.quantity`), producing
  import-ready order files. Reads `st.session_state.portfolio` directly (no CSV
  re-upload); the natural final step of the flow. Absorbs the former standalone
  "Broker JSON Sync" utility. Result tabs are now six: Portfolio · Position Guide ·
  Regime · Intelligence · Broker Sync · System.
- The tab mirrors the Intelligence tab's layout exactly — a balanced two-column
  block (status card + uploader | results table + downloads) plus a full-width
  "How the Sync Works" method card — and reuses its CSS, so it reads as native
  Obsidian Quant chrome with no new styling primitives.

**Changed**

- Regime tab factor list now renders all eight factors (incl. Acceptance and
  Correlation) as a single deterministic block, and the regime badge card
  auto-sizes to sit level with it — fixing the height misalignment that appeared
  once the 7th/8th factors were surfaced. Badge content scaled up to fill the card.

**Fixed**

- File-uploader dropzone rendered unstyled on Streamlit 1.5x because the theme
  targeted the legacy `stFileUploadDropzone` test-id; now targets both the legacy
  and current (`stFileUploaderDropzone`) ids with a light-touch re-skin that
  preserves the native compact layout (fixes the oversized box, duplicated button
  label, and enlarged delete icons).

---

## [9.0.0] - 2026-07-01

### 📊 Value-Area Position (VAP) — Volume Profile as a Fifth Conviction Signal

**Architectural Thesis**

PRAGYAM had no notion of *where volume actually traded* — its only value anchor was
the rolling mean baked into the oscillator z-score. v9.0.0 ports the measured volume-
profile geometry from the Inferred-Delta indicator (POC + value area, no order-flow
inference) into a cross-sectional EOD feature and threads it through the whole engine.

**Added**

- **`backdata.compute_volume_profile()`** — rolling proxy-binned volume profile per
  symbol → `poc latest`, `vap latest` (volatility-normalised premium/discount to
  value), `va_pos latest` (position inside the value area). Added to `COLUMN_ORDER`.
- **Fifth conviction signal `vap_signal`** ∈ [-2, +2], in both `intelligence._signals_from_row`
  and `regime.compute_conviction_signals`. `DEFAULT_WEIGHTS` is now an even 5-way
  `0.20 ×5`; the conviction calibrator optimises the **5-simplex** (`_softmax5`).
- **Learned regime-factor weights** — the 8 regime factors (incl. the new volume-
  profile **`acceptance`** factor) are no longer hardcoded. `intelligence.calibrate_regime_factors`
  learns them per `(universe, index)` by maximising the rank correlation of the
  composite regime score vs forward universe return, stored in a `RegimeFactorPassport`.
- **Structural selection** — `portfolio.compute_conviction_based_weights` breaks
  top-N conviction ties by value-area position (prefer discount to value).

**Changed**

- Regime detector is now **8-factor** (was 7); `MarketRegimeDetector.detect` accepts
  `(universe, selected_index, mode)` and resolves learned-or-default factor weights.
- UI swept end-to-end: Position Guide table gains a VAP column; conviction heatmap
  gains a Value Area row; Intelligence tab shows 5 active weights + the 5-simplex /
  regime-factor method copy; Regime tab shows the Acceptance factor with live
  (learned) weight percentages; System/landing cards, sidebar toggle help, README,
  and module docstrings updated.
- `PASSPORT_VERSION → v5-pragyam-conviction-vap` (auto-invalidates v4 passports).

**Fixed**

- `ui/theme.py` reads `theme.css` as UTF-8 (was crashing on Windows cp1252 default).

---

## [8.0.0] - 2026-05-11

### 🧠 Intelligence Mode — Per-(Universe, Index, Regime) Bayesian Calibration

**Architectural Thesis**

The four conviction signals (RSI, Oscillator, Z-Score, MA-alignment) were previously
combined with hard-coded weights `0.30 / 0.30 / 0.20 / 0.20`. v8.0.0 introduces a
self-tuning calibration layer that learns these four weights — on the 4-simplex
(sum-to-1, non-negative) — by maximising the cross-sectional Spearman Information
Ratio of the weighted conviction score against forward 10-day returns. Calibration
is keyed by the `(universe, selected_index, regime)` tuple, so a passport learned
on `India Indexes · NIFTY 500 · BEAR` is never silently applied to
`Commodities · GOLD · BEAR`.

### ✨ Added

**Intelligence Engine** (`intelligence.py`, new module — ~340 lines)
- 4-dim Bayesian search via Optuna TPE (seed=42 for reproducibility) over the
  conviction-weight simplex, parameterised through softmax of four unconstrained
  scalars
- Objective: mean per-date Spearman IC across all training dates, divided by IC
  std → Information Ratio (IR)
- Train / validation split by date (chronological, 70 / 30) — passports are saved
  only when validation IR is measurable on the held-out split
- Cross-sectional minimum (`MIN_XSECT = 5`) and total-dates minimum
  (`MIN_TOTAL_DATES = 20`) gates prevent calibrating on degenerate panels
- `IntelligencePassport(universe, selected_index, regime)` — JSON persistence at
  `.passports/passport_<universe>__<index>__<regime>.json`. Engine version
  (`v4-pragyam-conviction`) is recorded so future schema changes invalidate stale
  passports automatically
- `build_harvest(history_window, horizon)` — converts the Phase 1 indicator
  history into a flat (date, symbol) panel of signal values + forward returns
- Public API: `get_active_weights`, `calibrate`, `IntelligencePassport`,
  `passport_filename`, `DEFAULT_WEIGHTS`, `DEFAULT_HORIZON`, `PASSPORT_VERSION`

**Phase 1.5 — Auto-Calibration**
- New phase between Phase 1 (data fetching) and Phase 2 (curation): when
  `intelligence_mode` is on and no passport exists for the current
  `(universe, index, regime)` tuple, the engine harvests the historical window
  and runs 100 Optuna trials before Phase 2 begins
- Subsequent runs skip calibration and reuse the saved passport
- Outcome (calibrated / reused / skipped / failed + reason + IRs) is mirrored to
  `st.session_state.last_intel_outcome` for surface in the UI
- Progress bar reports trial-by-trial: best-IR-so-far, dates / observation counts,
  and the final train/val IR + passport-save confirmation

**Sidebar — Model Passport Card**
- New panel below the **Run Analysis** button (mirrors Sanket's sidebar layout):
  - Profile state (`Default` / `Calibrated` / `Default · Off`) with `metric-card`
    success / warning / neutral accents
  - **Trained on** (universe or index, trimmed to 22 chars)
  - **Regime** (Pragyam analogue of Sanket's `Depth`)
  - **Train IR** and **Val IR** with emerald / rose colour coding
  - **Updated** timestamp
- **↑ Import Profile** — `st.file_uploader` accepts a passport JSON (full payload
  or a bare `{"weights": {...}}` dict) and writes it through `IntelligencePassport.save`
- **↓ Export Profile** — `st.download_button` serialising the active passport
  (or a defaults-shape envelope when none exists). Filename:
  `pragyam_profile_<universe>__<index>__<regime>__<YYYYMMDD>.json`
- **↺ Reset to Defaults** — deletes the passport file for the current scope only
  (other scopes' passports are untouched)
- **Intelligence Mode toggle** — turns the calibration layer on/off; when off the
  card greys to neutral and conviction reverts to canonical defaults

**Intelligence Tab** (Result page)
- Calibration status card with full metrics (train IR · val IR · n_train_dates ·
  n_val_dates · horizon · n_trials · engine version)
- Manual **Calibrate** / **Reset** controls
- **Explicit fallback messaging**: when calibration was attempted but skipped or
  failed (e.g., insufficient history, sparse harvest, validation IR not
  measurable), the tab shows the specific reason instead of silently reverting to
  defaults

**Persistence**
- `.passports/` directory holds one JSON per `(universe, index, regime)` scope
- Passport schema includes calibrated weights, train / val IR, n dates, horizon,
  n_trials, ISO timestamp, engine version, and the scope tuple itself

### 🔧 Changed

**`regime.compute_conviction_signals(...)`**
- New signature: `compute_conviction_signals(portfolio, current_df, universe,
  selected_index, regime_name, mode)` — was `(portfolio, current_df, regime_name,
  mode)`
- Reads weights via `intelligence.get_active_weights(universe, selected_index,
  regime_name, mode)`. Standard mode returns canonical 0.30 / 0.30 / 0.20 / 0.20;
  Intelligence mode returns per-scope calibrated weights, falling back to defaults
  when no passport exists

**`portfolio.compute_conviction_based_weights(...)`**
- New `universe` and `selected_index` keyword parameters threaded through to
  `compute_conviction_signals`

**Phase 1.5 → automatic `st.rerun()` after first calibration**
- The sidebar Model Passport card paints before Phase 1.5 runs. To avoid the
  card showing stale "NOT CALIBRATED" pixels after a passport is saved mid-run,
  Phase 1.5 issues a single `st.rerun()` on first calibration. The script
  re-enters with `run_analysis` still True, the data cache is hit instantly,
  Phase 1.5 takes the reuse path, and Phase 2 curates the portfolio with the
  freshly-saved passport active. Adds ~2–4s of cache-hit work, eliminates the
  stale-sidebar surprise. Subsequent runs (passport already exists) skip the
  rerun entirely

**Conviction dispersion is no longer overridden by passports**
- Earlier prototypes attempted to "calibrate" the dispersion multipliers
  (`boost_mult`, `penalty_mult`) through the passport. Those values are a
  user-facing risk preference (SIP vs Swing concentration), not something to
  learn from forward returns; v8.0.0 keeps dispersion strictly style-aware

### 🚀 Performance

- Calibration runs in ~5–10s for typical lookbacks (100 days × 50–500 symbols ×
  100 Optuna trials), then never again for the same `(universe, index, regime)`
- Reuse-path Run Analysis is unchanged from v7.x (~20–40s)
- First-time-on-a-scope Run Analysis adds calibration time on top

### 📦 Dependencies

- **Added:** `optuna>=3.5.0` (Bayesian hyperparameter optimisation, TPE sampler)

### 🗂 Module Structure

- **New:** `intelligence.py` — calibration engine and passport persistence
- **New runtime artefact:** `.passports/` (one JSON per `(universe, index, regime)`)

### ⚠️ Migration Notes

- **Breaking signature change** for `regime.compute_conviction_signals` and
  `portfolio.compute_conviction_based_weights`. Callers must pass `universe` and
  `selected_index`. The default values (`"default"` / `None`) mean code that
  hasn't been updated still runs but will route all calibrations to a single
  generic scope. Update callers to thread the real universe context for proper
  per-universe isolation
- **Stale passports from earlier prototypes are auto-rejected.** The
  `IntelligencePassport.exists()` check verifies `engine_version ==
  PASSPORT_VERSION`, so any v3.0-sanket-fidelity or unkeyed
  `passport_<regime>.json` files are ignored at load time. Safe to delete

---

## [7.2.0] - 2026-04-13

### 🎨 "Terminal Glass" Design System — Complete Card & Table Overhaul

**Design Thesis**
- New "Terminal Glass" aesthetic: institutional trading terminal with glass morphism, semantic colors, and sophisticated micro-interactions
- Bold maximalism meets refined minimalism: layered transparency, diagonal accents, gradient sweeps, corner dots

### ✨ Added

**Position Card System (Position Guide Tab)**
- Replaced simple signal rows with full "Signal Ticket" cards
- Each card features:
  - Header: Symbol + conviction score + tier badge
  - Signals grid: 4-column responsive layout (RSI, Oscillator, Z-Score, MA)
  - Footer: Price + weight information
  - Progress bar: Animated conviction score visualization with shimmer effect
- Tier grouping system:
  - Strong Buy (≥65): Emerald gradient accent
  - Buy (50-64): Light emerald accent
  - Hold (35-49): Amber gradient accent
  - Caution (<35): Rose gradient accent
- Staggered entry animations (50ms delays up to 10 cards)
- Hover states: slide right 4px + enhanced shadow

**Custom Portfolio Table**
- Replaced styled DataFrame with custom HTML "Position Ticket" table
- Features:
  - Glass morphism container with gradient background
  - Sticky header with gradient background and amber accent border
  - Alternating row tints (odd/even)
  - Hover states: gradient sweep left-to-right + 3px left accent bar with glow
  - Semantic column classes (symbol, numeric, currency, percentage)
  - Tabular-nums for all numeric values
  - Right-aligned numeric and currency columns

**Conviction Progress Bars**
- New inline progress bar component
- Color variants by tier (emerald/amber/rose gradients)
- Animated shimmer overlay effect
- Rounded corners with glow shadows

### 🔧 Changed

**System Cards (Landing Page)**
- Complete visual redesign:
  - Background: Linear gradient (135deg) instead of flat glass
  - Accent: Diagonal line (25° rotation) replaces left border
  - Top bar: Gradient with glow effect
  - Icons: Rounded badge backgrounds with borders + hover rotation
- Enhanced hover states:
  - Lift: `translateY(-4px)`
  - Dual-layer shadows (12px + 4px offsets)
  - Icon rotation: `-5deg` with scale
  - Border color transitions
- Variant-specific enhancements:
  - Portfolio: Amber gold diagonal accent
  - Regime: Cyan diagonal accent
  - Strategies: Emerald diagonal accent

**Metric Cards**
- Corner dot accent system replaces left bars:
  - Top-right corner dot (6px circle)
  - Hover: dot scales 1.5x with glow
  - Hover: bottom gradient sweeps up (60% height)
- Staggered entry animations (50ms, 100ms, 150ms, 200ms)
- Enhanced color variants with gradient hover sweeps
- Bright color variants for values (emerald-bright, amber-bright, rose-bright)

**Section Headers**
- Icon badge system with gradient backgrounds:
  - Icon containers: 32x32px (up from 28px)
  - Gradient backgrounds (135deg angle)
  - Borders with 20% opacity accent colors
  - Box shadows for depth
- Animated accent bars:
  - Width animates from 0 to 40px
  - Gradient (color → glow)
  - 0.6s duration with 0.3s delay
- Enhanced hover states:
  - Icon scale 1.1 + rotate -5°
  - Shadow increases to 16px
  - SVG gets drop-shadow glow effect
- All color variants enhanced (cyan, emerald, rose, violet)

**Landing Prompt**
- Multi-layer background system:
  1. Linear gradient (glass → darker)
  2. Radial gradient (amber, 25% position)
  3. Radial gradient (cyan, 75% position)
- Animated gradient top border:
  - 3px height with 6s color loop
  - Colors: amber → cyan → emerald → violet → amber
  - Box shadow glow
- Subtle dot pattern background:
  - 30px grid of 1px dots
  - 3% white opacity at 50% overall opacity
- Enhanced typography and spacing
- Entry animation: FadeInUp (0.6s, 0.3s delay)

**DataFrames/Tables**
- Enhanced Streamlit DataFrame styling:
  - Gradient backgrounds with backdrop blur
  - Sticky header positioning
  - Amber accent borders (30% opacity)
  - Gradient sweep hover effects
  - Better padding and transitions

### 🎨 Color System

**New Color Variants**
- Added bright variants: `--amber-bright`, `--emerald-bright`, `--rose-bright`
- Better border opacity system (15-25% for subtle depth)
- Layered shadows: dual-shadow system on hover states
- Gradient consistency: 135deg angle throughout

**Semantic Color Usage**
- Success: Emerald (#34D399)
- Danger: Rose (#FB7185)
- Warning: Amber (#D4A853)
- Info: Cyan (#22D3EE)
- Neutral: Slate (#94A3B8)
- Accent: Violet (#A78BFA)

### 📊 Technical Details

**CSS Architecture**
- ~600 lines of new/enhanced CSS
- Total: ~3,500 lines (up from ~2,900)
- 15+ new components
- 12 animation keyframes total
- 30+ micro-interaction hover states

**Performance**
- Hardware-accelerated transforms
- Will-change declarations on animated elements
- Overflow containment where possible
- Respects `prefers-reduced-motion`

### 📄 Documentation

- Created `UI_UX_TERMINAL_GLASS.md` — comprehensive 350+ line design system documentation
- Detailed component specifications
- Visual structure diagrams
- Technical implementation details
- Design philosophy alignment

### 🎯 Impact

**Before → After**
- System cards: Flat glass → Diagonal gradient accents
- Metric cards: Left bars → Corner dot system
- Position guide: Simple rows → Full ticket cards with tier grouping
- Portfolio table: Styled DataFrame → Custom HTML table
- Section headers: Flat icons → Gradient badge system
- Landing prompt: Simple card → Multi-layer pattern background

---

## [7.1.0] - 2026-04-13

### 🎨 UI/UX Enhancements (frontend.md Implementation)

**Typography Overhaul**
- Changed primary display font from `Syne` to `Space Grotesk` (more distinctive geometric sans-serif)
- Added `Instrument Serif` for Devanagari accent text (प्रज्ञम) in header
- Changed data font from `JetBrains Mono` to `IBM Plex Mono` (better financial data legibility)
- Enhanced font loading with optimized @import statements

**Color & Theme Improvements**
- Added orange accent color (`#FB923C`) for additional visual variety
- Added SVG-based noise texture overlay for atmospheric depth
- Added subtle 50px grid pattern overlay (technical aesthetic)
- Enhanced radial gradient intensity for more dramatic backgrounds
- Added box-shadow glow effects to borders and underlines

**Motion & Animations**
- Added 10 custom keyframe animations:
  - `fadeInDown`, `fadeInUp`, `fadeIn` — entrance animations
  - `slideInLeft`, `slideInRight` — directional reveals
  - `pulse`, `shimmer`, `glow` — attention and loading effects
  - `gradientShift`, `countUp` — dynamic transitions
- Implemented staggered page load animations (50ms delays for sequential reveals)
- Added 15+ micro-interaction hover states:
  - Section header icons scale and rotate with glow
  - Signal rows slide with amber left border
  - System cards lift with enhanced shadows
  - Buttons have ripple effect from center
  - Tabs lift and change color on hover
  - Theme toggle scales with glow and icon rotation

**Spatial Composition**
- Added Hindi text (प्रज्ञम) to masthead with serif font (asymmetric design)
- Enhanced tagline with left decorative amber line
- Masthead underline increased to 2px with glow effect
- Added conviction progress bars to signal display rows
- Enhanced landing page system cards with additional specification details
- Added animated gradient border to landing prompt (amber → cyan → emerald)

**Visual Details**
- Enhanced glass morphism with improved hover states
- Added gradient border glows to chart containers
- Added gradient left borders to info/warning/interpretation cards
- Added shimmer effect overlay to progress bars
- Enhanced footer with gradient top border
- Improved table row hover states with subtle slide effect

**Data Visualization**
- Enhanced conviction heatmap:
  - Better colorbar positioning and styling (amber border, 18px thickness)
  - Added 1px cell gaps for clarity
  - Enhanced hover templates with subtitles
  - Added subtle grid lines (3% opacity)
- Enhanced regime history chart:
  - Increased line width to 2px with spline interpolation
  - Added circle markers with white borders
  - Added 5% opacity fill to zero for depth
  - Enhanced reference lines (thicker, better opacity)
  - Improved hover templates with date formatting

**Landing Page**
- Enhanced system card specifications:
  - Portfolio: Added "Dispersion: SIP + Swing modes"
  - Regime: Added factor details and "30-day rolling window"
  - Strategies: Added "95 parallel engines"
- Added shimmer animation to system card top borders
- Enhanced landing prompt with gradient animated border
- Added context subtitle to landing prompt

### 📁 Files Modified

**ui/theme.css**
- +569 lines (2180 → 2749 lines)
- New font imports (Space Grotesk, Instrument Serif, IBM Plex Mono)
- Enhanced design tokens (orange accent, --r-xl radius)
- 10 new keyframe animations
- Comprehensive component enhancements
- Responsive improvements

**ui/components.py**
- Enhanced `render_conviction_signal()` with progress bars
- Better visual hierarchy with labeled indicators
- Gradient backgrounds based on conviction levels

**app.py**
- Enhanced landing page system cards with additional specs
- Better landing prompt content with subtitle
- More compelling call-to-action

**charts.py**
- Enhanced heatmap styling with better colorbar
- Improved regime history chart with spline interpolation
- Better hover templates and grid styling
- Changed font references to IBM Plex Mono

### 📄 Documentation

- Created `UI_UX_ENHANCEMENTS.md` — comprehensive enhancement documentation
- Updated this CHANGELOG with detailed v7.1.0 entry

### 🎯 Design Philosophy

Following frontend.md guidelines:
- ✅ Bold aesthetic: Institutional terminal with refined maximalism
- ✅ Distinctive typography: 3 unique font families
- ✅ Cohesive colors: 7 accent colors with amber gold primary
- ✅ Intentional motion: 10 animations with staggered reveals
- ✅ Spatial composition: Asymmetric headers, layered effects
- ✅ Visual depth: Noise textures, grid patterns, glass morphism
- ✅ No generic AI aesthetics: Completely custom design
- ✅ Production-grade: All code functional and tested

---

## [7.0.5] - 2026-04-05

### 🧹 Removed

**Dead Code & Stale Files**
- Removed `docs/PROCESS_ARCHITECTURE.md` — described obsolete v6.0.0 4-phase architecture
- Removed `docs/STRATEGY_GUIDE.md` — described TOPSIS optimization removed in v7.0.0
- Removed 11 unused chart functions from `charts.py` (~1,000 lines):
  `create_equity_drawdown_chart`, `create_rolling_metrics_chart`, `create_correlation_heatmap`,
  `create_tier_sharpe_heatmap`, `create_risk_return_scatter`, `create_factor_radar`,
  `create_weight_evolution_chart`, `create_signal_heatmap`, `create_bar_chart`,
  `create_regime_factor_bars`, `create_portfolio_breakdown_chart`
- Removed dead functions from `circuit_breaker.py`:
  `google_sheets_circuit`, `get_yfinance_circuit()`, `protect_with_circuit()`
- Removed unused `import plotly.graph_objects as go` from `app.py`

### ✨ Added

**Enhanced Terminal Logging**
- Added main run header with analysis date, investment style, capital, positions, Run ID, and timestamp
- Added detailed checkpoints for every critical step in Phase 1 and Phase 2
- Per-run unique Run ID generated on each "Run Analysis" click (previously session-scoped)
- Signal Distribution card counts now based on raw conviction scores instead of fragile string parsing

**Position Guide Tab**
- Moved Position Guide section from Portfolio tab into dedicated tab
- Added signal distribution summary with conviction breakdown metrics

**Market Regime Auto-Detection**
- Sidebar regime display now updates automatically when analysis date changes (no "Run Analysis" required)

### 🔧 Changed

- Simplified section headers from `P1: PHASE 1: DATA FETCHING` → `Phase 1: Data Fetching` (eliminated redundancy)
- Removed redundant "Regime Analysis" text section from Regime tab
- Updated `metrics.py` counters to populate correctly (symbols, strategies, portfolios)
- Fixed `conviction_curation` phase timing (previously showed 0.00s)
- Removed redundant `EXECUTION METRICS` header from `metrics.print_summary()`
- Replaced deprecated `use_container_width=True` with `width='stretch'` (Streamlit compatibility)

### 🐛 Fixed

- Investment style selector default index always evaluated to 1 (SIP) — now correctly defaults to 0 (Swing Trading)
- Signal Distribution card counts misclassified positions due to emoji-prefixed signal strings

---

## [7.0.4] - 2026-04-02

### ✨ Added

**Style-Aware Conviction Dispersion**

Different dispersion profiles for SIP vs Swing Trading investment styles:

| Style | Boost | Penalty | Top Pick Advantage | Use Case |
|-------|-------|---------|-------------------|----------|
| **SIP Investment** | +125% (×2.25) | -50% (×0.50) | ~350% more weight | Long-term wealth building |
| **Swing Trading** | +225% (×3.25) | -75% (×0.25) | ~1200% more weight | Active trading, alpha capture |

**Formula:**
```python
# Auto-selected based on investment_style parameter

# SIP Mode (conservative concentration)
if score > median:
    adjusted = score × 2.25  # +125% boost
else:
    adjusted = score × 0.50  # -50% penalty

# Swing Mode (aggressive, 2σ more concentration)
if score > median:
    adjusted = score × 3.25  # +225% boost
else:
    adjusted = score × 0.25  # -75% penalty

weight = (adjusted / Σ all_adjusted) × 100
```

**Effect:**
- SIP: Strong concentration with moderate risk (~350% tilt to top picks)
- Swing: Maximum concentration in best ideas (~1200% tilt) for alpha capture
- Both maintain 30-position diversification with 1-10% bounds

### 🔧 Changed

- `portfolio.py::compute_conviction_based_weights()` now accepts `investment_style` parameter
- Dispersion auto-selects based on style when `dispersion_params=None`

---

## [7.0.3] - 2026-04-02

### 🔧 Changed

**Aggressive Conviction Dispersion**

Maximum concentration in high-conviction picks:
- Symbols with conviction **above median**: **+75% boost** (was +40%)
- Symbols with conviction **at/below median**: **-50% penalty** (was -30%)

**Formula:**
```python
median = median(all_conviction_scores)

if score > median:
    adjusted = score × 1.75  # +75% boost
else:
    adjusted = score × 0.50  # -50% penalty

weight = (adjusted / Σ all_adjusted) × 100
```

**Effect:**
- High-conviction symbols receive ~250% more weight vs linear allocation
- Aggressive concentration in best ideas while maintaining 30-position diversification
- Configurable via `dispersion_params` tuple in `portfolio.py`

---

## [7.0.2] - 2026-04-02

### 🔧 Changed

**Increased Conviction Dispersion**

Stronger concentration in high-conviction picks:
- Symbols with conviction **above median**: **+40% boost** (was +15%)
- Symbols with conviction **at/below median**: **-30% penalty** (was -10%)

**Formula:**
```python
median = median(all_conviction_scores)

if score > median:
    adjusted = score × 1.40  # +40% boost
else:
    adjusted = score × 0.70  # -30% penalty

weight = (adjusted / Σ all_adjusted) × 100
```

**Effect:**
- High-conviction symbols receive ~100% more weight vs linear allocation
- Strong concentration in best ideas while maintaining 30-position diversification
- Configurable via `dispersion_params` tuple in `portfolio.py`

---

## [7.0.1] - 2026-04-02

### ✨ Added

**Conviction Dispersion Weighting**

To concentrate capital in high-conviction picks:
- Symbols with conviction **above median**: **+15% boost**
- Symbols with conviction **at/below median**: **-10% penalty**

**Formula:**
```python
median = median(all_conviction_scores)

if score > median:
    adjusted = score × 1.15  # Boost
else:
    adjusted = score × 0.90  # Penalty

weight = (adjusted / Σ all_adjusted) × 100
```

**Effect:**
- High-conviction symbols receive ~28% more weight vs linear allocation
- Maintains diversification (still 30 positions)
- Preserves bounds (1% min, 10% max)

### 🔧 Changed

- `portfolio.py::compute_conviction_based_weights()` now has `apply_dispersion` parameter (default: `True`)
- Version bumped to 7.0.1 across all files

---

## [7.0.0] - 2026-04-02

### 🎯 Major Changes

**Complete system refactoring to implement pure conviction-based portfolio curation.**

### ✨ Added

- Pure conviction-based portfolio weighting formula: `weight_i = (conviction_score_i / Σ all_conviction_scores) × 100`
- No conviction threshold filter — all symbols eligible for portfolio inclusion
- Top 30 positions selected by conviction score (0-100 range)
- Position bounds: 1% minimum, 10% maximum per position
- 2-phase architecture (Data Fetching + Conviction-Based Curation)

### 🚀 Performance Improvements

- **6-10x faster execution**: 20-40 seconds vs 2-5 minutes (v6.0.0)
- **5x larger candidate pool**: ~200-400 symbols vs ~40-80 symbols
- **Maximum diversification**: All 80+ strategies run (no filtering)
- **30% code reduction**: ~3,500 lines vs ~5,000+ lines

### 🔧 Technical Changes

- Removed walk-forward evaluation (Phase 3)
- Removed strategy selection meta-weighting (Phase 2 old)
- Removed tier-based allocation logic
- Removed SLSQP portfolio optimization
- Unified conviction scoring: single source of truth in `regime.py::compute_conviction_signals()`
- Simplified `walk_forward.py`: 1,308 lines → 95 lines (-93%)
- Simplified `app.py`: 1,608 lines → 815 lines (-49%)

### ❌ Removed

- Walk-forward performance tracking
- Strategy selection competition
- Meta-weighting (6-method competition)
- Tier-based portfolio allocation
- Conviction threshold filter (>50)
- `strategy_selector.py` module
- `backup_refactor_20260328/` directory

### 📝 Documentation

- Updated `README.md` with v7.0.0 architecture
- Added `REFACTORING_SUMMARY.md` with migration guide
- Added `CHANGELOG.md` (this file)

### 🐛 Bug Fixes

- Fixed duplicate conviction scoring logic (now single source of truth)
- Removed dead code and unused imports
- Cleaned up session state variables

---

## [6.0.0] - Previous Version (Walk-Forward with Meta-Weighting)

### Features

- 4-phase architecture (Data Fetching, Strategy Selection, Walk-Forward Evaluation, Portfolio Curation)
- Strategy selection via meta-weighting competition
- Walk-forward performance evaluation
- SLSQP optimization for portfolio weights
- Tier-based allocation
- Conviction threshold filter (>50)

### Known Issues

- Slow execution (2-5 minutes)
- Complex architecture (4 phases)
- Duplicate conviction scoring logic
- Limited candidate pool (~40-80 symbols)

---

## Version History Summary

| Version | Date | Architecture | Execution Time | Key Feature |
|---------|------|--------------|----------------|-------------|
| 7.0.0 | 2026-04-02 | 2 phases | 20-40 sec | Conviction-based curation |
| 6.0.0 | Previous | 4 phases | 2-5 min | Walk-forward evaluation |

---

## Upcoming (Future Versions)

### Recommended Enhancements

- [ ] Optional walk-forward tracking (advanced mode)
- [ ] Conviction threshold slider (user-configurable)
- [ ] Strategy filtering UI (manual selection)
- [ ] Portfolio performance tracking over time
- [ ] Parallel strategy execution
- [ ] Improved caching for strategy outputs
- [ ] Conviction explainability breakdown

---

## Migration Notes

### From v6.0.0 to v7.0.0

**Breaking Changes:**
- Walk-forward evaluation removed — Tab 2 (Performance) now shows methodology explanation
- Strategy selection removed — All 80+ strategies run by default
- Meta-weighting removed — Simple conviction-based formula used instead

**Migration Path:**
If you need walk-forward evaluation:
1. Restore `walk_forward.py` from backup
2. Restore `strategy_selector.py` from backup
3. Re-add imports in `app.py`
4. Re-enable Phase 3 in `_run_analysis()` function

---

**PRAGYAM** — Portfolio Intelligence | @thebullishvalue

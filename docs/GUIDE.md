# Pragyam · Guide

Why the default style is the default, how to read each result page, and where the system stops.
The [README](../README.md) is the overview; this is the detail.

## Why Equal Weight Is the Default

A 36-candidate allocator search across three universes (this ETF book, Nifty 50
and Dow Jones 30; 14 years and 176 rebalances on the stock universes) found **no
method with a reproducible return improvement over `1/N`**:

```
                    ETF book    NIFTY 50    DOW 30     turnover/yr
  Equal Weight        —           —           —          0.12x
  ERC               +0.26%      -0.51%      -1.48%       0.26x
  Risk Parity       -1.33%      -1.08%      -2.94%       1.31x
```

What *does* reproduce is the ordering **among the risk-reduction styles**: ERC
beats HRP on the any-date hit rate in every cell tested, on both stock
universes, at a fifth of the turnover in that search (about 0.6x on the in-repo
harness since v12.2's staggered HRP, `research/style_search.py`, where HRP is the
deeper volatility and drawdown cut). That is a real improvement to the risk
leg — which the rest of this README has always said is the leg that reproduces.

**Position-count contract.** Equal Weight, ERC and HRP return exactly the number of
positions you select, if the universe has that many eligible names. Trend Reversal
holds only names trending below the universe's average, and Twin Engine its twelve strong
names and the diversified mix (about 18 on the ETF list), so their books can be shorter.
Max Diversification was evaluated, measured well on
lump-sum risk metrics, and **withdrawn anyway**: it is a corner-solution
optimiser that drives most weights to exactly zero, so it returned 10 holdings
when 15 were requested. A style that silently re-decides how many positions you
hold is not a weighting method. `nco_positions_short` and `nco_short_cause` now
record any shortfall and distinguish "the eligible universe ran out" (a data
condition), "no more names trend below the average" (Trend Reversal's rule), "its two halves hold
no more" (Twin Engine's) and
"the allocator zeroed names" (a defect).
`nco_positions_unfunded` counts, for any style, the rows whose weight buys less
than one share at your capital (an expensive name such as MARUTI on a 50-name
book at ₹10L); a notice names them.

> **Correction (v11.1).** An earlier build of this analysis reported ERC and an
> ERC+momentum tilt beating Equal Weight in 98–100% of five-year SIP streams.
> That was an artifact of a defect in the ERC solver, which renormalised inside
> its descent loop and so converged to something between inverse-volatility and
> equal-risk. Against a corrected solver the result inverted to **0 of 115**.
> The momentum style was withdrawn before release; the fixed solver ships. See
> `research/README.md`.

## Moving Around

- **The address is the book.** It holds the date, style, universe and positions. Refresh, bookmark or share it and the
  same book is rebuilt. The capital is not in it: your browser remembers yours, and someone you send the link to sees
  the book at theirs. A Custom List is a file, so it has no address.
- **Test a style on the past.** A book built for today has no performance yet. The Performance page offers 3 months,
  6 months and 1 year ago in one click.
- **A failed run never costs you a book.** The previous one stays on screen, under a message that says what went wrong.
- **Two dates.** The bar shows the date you asked for, and also **Prices** when the last close is older: a holiday, a
  weekend, or a day whose close is not out yet.
- **Take it with you.** Holdings downloads as an Excel workbook (settings, holdings, notes, regime, the other styles'
  books) or as a CSV.

## Reading the Holdings Page

**Risk Share vs Weight** is the number the method exists to control. Weight is
share of capital; Risk Share is share of portfolio *variance*. Equal capital
does not mean equal risk, and the `Risk − Weight` column is that gap. It is the one
column where lower is better, so the colour follows the outcome rather than the
sign: green is a holding carrying *less* variance than its capital share, red is
one carrying more.

**Largest Risk Share** (header card) is the heaviest holding's risk share
against its equal share, over the holdings that have a risk estimate. 1.0× is perfect balance; the card turns amber at
1.5× and red at 3×. In a book of 30 names, 3× is a tenth of the risk.

**Risk Profile** colours each column by rank, so every column has a red end however even the book is. Weight is
greenest near an equal share; so is risk share for ERC, while for the other styles its greenest is the smallest.

**Risk Contribution** puts capital share and variance share on one absolute
scale, against a dashed line at the equal share. What it *should* look like
depends on the style, and the chart says so: ERC solves for flat risk bars on
that line and reports how far the solved risk shares differ (it aims for 0.000) separately from the
held book's, because top-N selection and the position cap move the held book
away from the solution. HRP's bars are uneven **by design** — it balances between
the halves of a correlation-ordered list, not across holdings. For Equal Weight the gap between the two series *is* the
argument for risk-based weighting.

**Groups** is the correlation matrix reordered by cluster. Crisp blocks
along the diagonal mean the clustering found real structure. A uniformly warm
matrix means the universe is effectively a single bet — which no allocator can
fix. No style allocates *from* this Ward tree, so it is labelled a diagnostic
for every style: HRP bisects its own single-linkage ordering, split in halves
by inverse cluster variance, whose first split cuts a Ward cluster every month.

## Reading the Performance Page

The **Return and Risk** table puts all three books side by side, so comparison is a
horizontal read. Green marks the best value per row. The worst fall, the bad day (value at risk,
95%) and the worst days (expected shortfall) are negative, so higher (least negative) wins.

**Equal split** there is the same holdings split 1/N — the like-for-like test of
the weights, with the names held fixed. **Benchmark** is the market. For ERC and
HRP, expect the book to lead on volatility and drawdown while trailing on return:
that is the trade, not a fault.

**Style Comparison** answers the third question: would a different style have
done better from this date? At run time the other styles each build a book
from the run's own inputs — date, universe, prices, requested positions, capital
and cap — and the Performance page prices them off the same download and calendar as the
book (their lines are in the chart legend, hidden until clicked). Two columns keep
the table from naming a winner it cannot support:

- **Overlap** is the capital two books hold in common. At 85% overlap two books
  cannot end far apart, whatever their styles are called.
- **t** sets the daily gap between the two books against how far they drift
  apart day to day. Under 2 the page says *could be chance*; under 20 sessions it is
  not worked out.

Below the universe's size, **Equal Weight the style** keeps the first names in
listing order, so it can hold different names from the equal split; the note under
the table says so when it happens. One window from one date ranks nothing, so
each style's long-run record is quoted beneath it, against Equal Weight.

**Style Attribution** says why the books ended where they did. A name's return
over the window is the same in every book, so the books differ only in how much
of it they held. For every name any book held, the table gives its return and,
per book, its curated weight (as the Holdings page shows it) and the points it
added to that book's return. Each book's points add up exactly to its Return in
the Style Comparison: they come from the whole units held, a few hundredths of a
point off the curated weight, so weight × return can differ from them in the
last decimal. Rows follow the book as the Holdings page lists it, largest weight
first, then the names only the other styles held; a dash means that book did
not hold the name.

**Against the Market** holds the statistics that only exist for a pairing
— beta, alpha, correlation, tracking error, up/down capture — which is why they
cannot sit in the table above.

## Reading the Regime Page

The score adds seven factors, each between −2 and +2, with fixed weights: momentum 28%, trend 23%, breadth 14%,
velocity 14%, extremes 9%, acceptance 7%, volatility 5%. Correlation is shown but carries no weight. The bars are each
factor's own score, before its weight.

| Score | Name |
|---|---|
| 1.50 or more | Strong Bull |
| 1.00 to 1.50 | Bull |
| 0.50 to 1.00 | Weak Bull |
| 0.10 to 0.50 | Chop |
| −0.10 to 0.10 | Weak Bear |
| −0.50 to −0.10 | Bear |
| below −0.50 | Crisis |

A score near zero is therefore called Weak Bear. A factor with no data counts as 0: currencies report no volume, so breadth,
extremes and acceptance are blank there, 30% of the weight, and the page says so. The regime never changes a weight.

## Known Limits

- **Breadth is the binding constraint.** 30 ETFs at ρ = 0.517 are ~1.9
  independent bets. Uncorrelated exposures (debt, gold, international) would
  raise the ceiling by more than any allocator change.
- **~3 years of usable history.** Most of these ETFs are too young for more, so
  every t-statistic in testing sits below 2. Treat all figures as directional.
- **Long-only.** Dollar-neutral construction measured a 28.6× breadth gain and a
  ~6× ceiling increase — but needs borrow that Indian thematic ETFs are unlikely
  to have.
- **The stock panels are today's constituents.** Survivorship flatters every
  style. Only the Dow has been re-read on point-in-time membership
  (`research/style_search_pit.py`).
- **The 36-candidate figures may have read a dead quote.** yfinance carries
  NESTLEIND.NS flat from the start of its history to Jan 2010; a zero-variance name
  takes nearly all of an inverse-variance split, and raw HRP put 100% on it in 2009.
  Since v12.2 the app unprices dead quotes before estimating (`nco.build_returns_matrix`),
  and the ERC and HRP `long_run` lines quote the in-repo harness, which repairs them.
  The 36-candidate search behind [Why Equal Weight is the default](#why-equal-weight-is-the-default)
  is not in this repository, so whether its Nifty 50 figures read the defect cannot
  be checked.
- **Every backtest rebalances on the first trading day of the month.** Margins
  move with the rebalance day (a spread of about ±0.35 %/yr was measured across
  rebalance days on the v12.1 panels), so read every per-cell margin in this README
  as one draw of that spread.
- **HRP's book depends on the order of the universe file.** Single linkage orients
  each merge by input position, so the same data in another order gives another
  book (up to 0.04-0.05 of raw weight); the order is fixed for a given universe
  file, so a run is reproducible. A data-derived orientation failed its bar.
- **Cited, not present.** `research/README.md` and the 36-candidate search are
  cited above but are not in this repository.

The harnesses in `research/` reproduce the ERC and HRP figures (`style_blends.py`,
`etf_blends.py`, `style_search.py`, `style_search_pit.py`) and the v12.2 HRP audit
(`audit_hrp.py`). The research snapshots (`research/cvg_reweight_*.pkl`, a name kept
from before v13; regenerated by `style_blends.snapshots` when absent) and the
style-search pickles (`python research/style_search.py build`) were rebuilt under the
v12.2 code; figures from before v12.2 in the research files' RESULT blocks were
measured on the old code, and the CVG and Managed Momentum figures in them are kept
as the record. No harness is imported by the app.

**Currency.** Capital is entered in rupees and never converted. On the US, crypto,
commodity and currency universes the number is read in the price's own currency,
futures contract sizes are ignored, and a notice says so: read those books for
their weights, not as orders.

**Demergers and splits.** When Yahoo has not adjusted an Indian listing's price for
one, the Performance page carries the holding across the gap as if the new shares
were kept at the parent's return. The app never sees the demerged shares' own price.

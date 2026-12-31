<div align="center">

# PRAGYAM

**प्रज्ञम्**

Portfolio Curation · Equal Weight · ERC · HRP · Trend Reversal · Twin Engine · Daily Closing Prices

[![Version](https://img.shields.io/badge/version-14.10.0-2B5FD9)](CHANGELOG.md) [![Python](https://img.shields.io/badge/python-3.10%2B-3776AB)](requirements.txt) [![Streamlit](https://img.shields.io/badge/streamlit-1.52.2-FF4B4B)](requirements.txt) [![License](https://img.shields.io/badge/license-proprietary-6B7280)](LICENSE) [![Pragyam Family](https://img.shields.io/badge/pragyam-family-0F1217)](#the-pragyam-family)

</div>

> Pragyam splits your money across a list of names, then shows how much of the risk each one
> carries beside its share of the money.

## Overview

Portfolio curation over a chosen universe — the ETF book by default, or an index,
commodity, crypto or custom list, in five styles: Equal Weight, Equal Risk
Contribution, Hierarchical Risk Parity, Trend Reversal and Twin Engine. The first three forecast
no return; they are built to **spread risk**. Trend Reversal ranks names, on the
long-run rebound of the weakest trends — measured to beat the other three on NSE
stocks, and not on the ETF universe. Twin Engine puts half in strong names that move
apart and half in the most diversified mix: ahead of the other four on the ETF list,
by a lead small enough to be luck.

## What It Does

**Styles**

| Style | Family | Behaviour |
|---|---|---|
| **Equal Weight** *(default)* | baseline | Identical `1/N` per holding. The default because nothing beat it reproducibly; see below. Lowest turnover of any style. |
| **Equal Risk Contribution** | preservation | Solves so every holding contributes the same share of portfolio variance. The preferred risk-reduction style on return: beats HRP on the any-date hit rate in 6 of 6 cells across two stock universes, at about 0.6x its turnover. In-repo (every name held, net, 2007-26): −0.49 %/yr against Equal Weight on Nifty 50 and −1.27 on Dow 30, at volatility 20.1 / 15.3 against 22.2 / 16.5. |
| **Risk Parity (HRP)** | preservation | Clusters by correlation distance, then splits capital by recursive bisection on cluster variance. Inverts no matrix. Averaged over three staggered estimation windows (v12.2). The deepest volatility and drawdown cut of the styles (volatility 18.8 / 14.2, max drawdown −49.3% / −36.4% on Nifty 50 / Dow 30), at −0.54 / −2.47 %/yr against Equal Weight and about 1.7× ERC's turnover. Measured holding every name: at 30 of 50 positions it is the 30 lowest-variance names (19.11 %/yr against 19.56). |
| **Trend Reversal** | accumulation | Holds the names whose Anumaan trend tape (the 63-, 126- and 252-session moves in units of their own risk forecast, averaged) is furthest below the universe's average, weighted by how far. On NSE stocks (the 200 most liquid, point-in-time, delisted companies included, bought on Vyapti breadth washouts 2017-26 and held): XIRR 15.30% against Equal Weight's 10.34%, ERC 9.09 and HRP 9.75, ahead of the best of the three on 69% of purchases; 11.93% against 10.22 without its five largest winners ([tape_atlas2](research/tape_atlas2.py)). Not ahead of the best style on the ETF universe, and not over one year: a stock-universe rule, held for years. The book can hold fewer names than asked. |
| **Twin Engine** | accumulation | Half in twelve names with a strong trend that move apart (equal risk), half in the most diversified mix, re-formed monthly. Designed on 2006-16 and tested once on 2017-26 (the 30 ETFs' total-return indices, net): 19.6 %/yr, Sharpe 1.43, max drawdown −19.3% against ERC's 18.2 / 1.28 / −22.2%; on the ETFs' own closes since February 2023, 23.1 against 21.4. Not proven: the lead's t is 0.94, and on 49 US industries (1970-2026) it was level with Equal Weight. Bought once and held 2-3 years it was level with Trend Reversal. It usually holds about 18 names (`research/twin_engine.py`). |

Every style travels the identical pipeline — same eligibility filter, same
clustering diagnostics, same risk decomposition — so any difference on screen is
the allocator and nothing else.

**Result pages**

| Page | Contents |
|---|---|
| **Holdings** | The book, downloadable as an Excel workbook or CSV: holdings with weight, risk share, volatility, independence · risk-profile heatmap · **risk-contribution chart** · cluster correlation matrix |
| **Performance** | Return against the market first, then a head-to-head table (book / equal split of the same names / benchmark), a **Style Comparison** of the book each of the other styles builds from the same run, a **Style Attribution** of what each of those books held and what each name added to its return, and benchmark-relationship statistics, over an indexed performance chart |
| **Regime** | A score from seven weighted factors, and its history (an eighth, correlation, is shown without a weight). Context only — nothing is conditioned on it |
| **Broker Sync** | Puts the book's units into your broker's order files |
| **Configuration** | Configuration, methodology, execution metrics |

## Quick Start

```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```

**Sidebar:** Analysis Date · Portfolio Style · Universe · Capital · Positions. The address in the browser holds
these settings except the capital, so a refresh, a bookmark or a shared link rebuilds the book.

## Project Structure

```
app.py          Streamlit UI + 2-phase pipeline
nco.py          Equal Weight / ERC / HRP / Trend Reversal / Twin Engine curation
regime.py       regime detection from seven weighted factors (context only)
backdata.py     yfinance fetch + indicator panel
analytics.py    portfolio-vs-benchmark metrics
charts.py       Plotly builders
export.py       the book as an Excel workbook or CSV
universe.py     universe resolution
tests/          regression tests (python -m pytest tests)
research/       offline evidence harness (not imported by the app)
```

**Pipeline:** Phase 1 data + regime → Phase 2 curation. One download serves
both.

## Documentation

| Document | What it covers |
|---|---|
| [Guide](docs/GUIDE.md) | Why Equal Weight is the default, reading the Holdings and Performance pages, known limits |
| [Release notes](docs/RELEASE_NOTES.md) | What changed in v11 through v14, and why |
| [Vision](docs/VISION.md) | How the app should work, what simulated sessions measured before and after v14 |
| [Research](research/) | The offline evidence harness behind the ERC and HRP figures (not imported by the app) |
| [Basket builder](research/basket_builder.py) | `python research/basket_builder.py six`: quantities for a basket that, charted as one symbol, has a chosen tape condition. It builds the chart, not a better return |
| [Changelog](CHANGELOG.md) | Every release, newest first |

## The Pragyam Family

Twelve Streamlit applications built on one design system and one set of components, so a
panel, a table, a chart or a number reads the same in each.

| Product | What it is |
|---|---|
| [**Tattva**](https://github.com/thebullishvalue/Tattva) | Cross-asset fair value, with a call only where its own record supports one |
| [**Nishkarsh**](https://github.com/thebullishvalue/Nishkarsh) | Nifty 50 inference: a top-down forecast and bottom-up breadth, read as one |
| [**Arthagati**](https://github.com/thebullishvalue/Arthagati) | Valuation-anchored market sentiment, tested on data it never saw |
| [**Vyapti**](https://github.com/thebullishvalue/Vyapti) | Market breadth: where participation stands, which way it moves, and what that has meant |
| [**Aarambh**](https://github.com/thebullishvalue/Aarambh) | Fair value for the NIFTY 50 PE, how unusual the gap is, and what that has been worth |
| **Pragyam** · *this repository* | Portfolio curation that spreads risk rather than predicting returns |
| [**Sanket**](https://github.com/thebullishvalue/Sanket) | A momentum book to run, and two tested signals to read |
| [**Vaaydo**](https://github.com/thebullishvalue/Vaaydo) | An F&O trade screener on option positioning, with futures tickets |
| [**Anumaan**](https://github.com/thebullishvalue/Indicator) | A chart terminal: calibrated risk, stops and exposure, audited on the chart it is on |
| [**Nivesa**](https://github.com/thebullishvalue/Nivesa) | A bond portfolio ledger: cost, yield, duration and cashflows across accounts |
| [**Samhita**](https://github.com/thebullishvalue/Samhita) | A portfolio tracker: live prices, performance and risk against the benchmark |
| [**Swing**](https://github.com/thebullishvalue/Swing) | A portfolio tracker for the swing book, on the same engine as Samhita |

## License

Proprietary. © 2024–2026 @thebullishvalue. All rights reserved. The source is visible here
for reference only: viewing it grants no right to use, copy, modify or distribute it.
See [LICENSE](LICENSE).

## Disclaimer

Pragyam is a research and decision-support tool, not investment advice. Nothing it shows is
a recommendation to buy or sell any security, and past or measured results do not guarantee
future ones. Every decision made with it is your own. Equal Weight, ERC and HRP forecast no
return; Trend Reversal and Twin Engine rank names on measured patterns that may not repeat.

---

<div align="center"><sub>© 2024–2026 @thebullishvalue · Part of the Pragyam product family</sub></div>

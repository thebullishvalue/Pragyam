# Pragyam: how it should work

Written 2026-12-26, before the v14 changes, from nine simulated sessions on v13.4.0 (a real browser driving the real app
with live prices): a first visit, a phone, a tablet, the dark theme, a refresh, a shared link, a changed style, two bad
inputs, and a book built for today. Results after the changes are at the end.

## Who it is for

One person or a small desk that builds a book, checks it, and places it. They arrive with a date, a universe and an
amount of money, and leave with a list of units they trust. Every screen is judged by whether it shortens that path.

## Seven principles

| # | Principle | Test | Source |
|---|---|---|---|
| 1 | **Work is never lost.** | A refresh, a shared link and a failed run all leave a book on screen. | [NN/g: preserve the user's input](https://www.nngroup.com/articles/error-message-guidelines/) |
| 2 | **Fast, and honest about waiting.** | A first run is near 10 s, a repeat much less; anything longer shows progress. | [NN/g: 0.1, 1 and 10 s limits](https://www.nngroup.com/articles/response-times-3-important-limits/) |
| 3 | **No dead ends.** | Every empty or failed screen says why and offers a button that fixes it. | [NN/g: offer a remedy that costs little](https://www.nngroup.com/articles/error-messages-scoring-rubric/) |
| 4 | **The answer comes first.** | On a laptop, each page's own content starts in the top half, and Run is always visible. | [NN/g: visibility, minimalist design](https://www.nngroup.com/articles/ten-usability-heuristics/) |
| 5 | **The book can leave the app.** | Holdings, risk, settings and caveats download in one file. | Finding 5 below |
| 6 | **Every number says what it is.** | Unit, currency and price date are on the figure, not in a note. | Findings 6 and 7 below |
| 7 | **Every device, every reader.** | No serious contrast or label failure of our own; a phone shows the result. | [WCAG 2.2](https://www.w3.org/TR/WCAG22/) AA |

## What the simulations found in v13.4.0

| # | Finding | Principle |
|---|---|---|
| 1 | **A page refresh discarded the book.** The address held no inputs, so nothing could be bookmarked or shared. | 1 |
| 2 | **Every run downloaded the same prices twice**, once for the regime and once for the risk estimate. | 2 |
| 3 | **The default date (today) led to an empty Performance page**, with instructions instead of a button. | 3 |
| 4 | **A failed run left a blank page** with two raw messages and a progress bar stuck at 2%, even when an earlier book existed. A Custom List with no file could still be run. | 1, 3 |
| 5 | **The book could not be downloaded.** The only way out was rewriting a broker file. | 5 |
| 6 | **The bar showed an unlabelled number**, dollar books carried a rupee sign, and rupees were grouped in thousands rather than lakhs. | 6 |
| 7 | **Performance figures had no units**, and a book dated on a holiday did not say which close it used. | 6 |
| 8 | **After a run on a 900 px laptop, Run Analysis was below the fold**, and every page opened with about 500 px of repeated tiles and notices. | 4 |
| 9 | **On a phone the rail covered the page**, on arrival and again after a run, so the result was hidden. Tiles stacked one per row and chart buttons sat on the legend. | 7 |
| 10 | **Accessibility:** small labels at 4.16:1 where 4.5:1 is needed, an upload control with no name, and a tape read out twice. | 7 |

## What stays as it is

- **The allocator.** No weight changes in this work; the tests compare books before and after.
- **The regime is context only.** It never changes a weight.
- **Caveats stay attached to the book.** They get shorter, not hidden.

## Not done, and why

- **A trade list against current holdings.** It needs a source for what is held now; the broker files hold orders, not
  positions.
- **Saved books across devices.** It needs accounts and storage. The address does the job for one person. It leaves the capital out: that stays in
  the browser.
- **A newer Streamlit**, which the known security fixes need. It would break the current styling, so it is its own project.

## Results after the changes

The same sessions on v14.0.0. Timings are from one machine with live prices, so read them as a comparison.

| Measure | v13.4.0 | v14.0.0 |
|---|---|---|
| First run, ETF book, one session, two dates | 18.5 s and 18.2 s | 10.2 s and 9.0 s |
| First run with three sessions at once | 17 to 48 s | 13 to 17 s |
| Page refresh | Book lost | Same book and page in 3 to 4 s |
| Date with no prices | 12.5 s, then a blank page | 1.5 to 2.7 s, a message with buttons, earlier book kept |
| Custom List with no file | Run allowed, raw error | Run disabled, with the reason |
| Performance for today's book | Text only | Three buttons; one click gives a measured book |
| Run button at 900 px, after a run | Below the screen | On screen (844 to 888 px) |
| Performance page's own content starts at | About 600 px | About 230 px |
| Phone, after a run | Covered by the rail | Result visible |
| Contrast and label failures of our own (axe-core) | 4 | 0 on the pages scanned |

The landing page is as it was: by the owner's choice it has no run buttons of its own. v14 was then joined with 13.5
(sortable tables, rows that fill, message boxes without a bar) and the sessions run again.

**Books are unchanged.** The holdings table was read from both versions for all four styles (ETF Index, 4 May 2026):
identical text in every cell, and again after joining with 13.5.2.

**What remains.** The scan still reports three faults in Streamlit's own markup: the navigation list's structure, an
attribute on the sidebar, and a role on the uploader. A first run is near 10 s, not below it; the price download is most
of that. These were simulated sessions, not interviews: they show what breaks, not what people prefer.

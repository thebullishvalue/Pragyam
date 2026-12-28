# The twelve members

All are owned by `thebullishvalue` on GitHub. Clone each into `/home/user/<dir>`, beside the others.
A session can reach only the repositories attached to it. Use `list_repos`, then `add_repo` for the rest.

## How to run, test and version each one

| App | Repo (dir) | Run | Tests | Version lives in | README badge |
|---|---|---|---|---|---|
| Tattva | `tattva` | `streamlit run app.py` | `pytest -q` (tests/) | `core/config.py` | `version-X-` |
| Nishkarsh | `Nishkarsh` | `streamlit run app.py` | `pytest -m "not slow" -q` (what CI runs) | `core/config.py` | `version-X-` |
| Arthagati | `arthagati` | `streamlit run arthagati.py` | `python -m pytest` (synthetic sheet) | `config.py` `VERSION      = "vX"` | `version-X-` |
| Vyāpti | `vyapti` | `streamlit run app.py` | `pytest -q` and `ruff check .` (CI on 3.10 and 3.13) | `breadth/__init__.py` `__version__` | `version-X-` |
| Pragyam | `pragyam` | `streamlit run app.py` | `pytest -q tests` (one file; also compile-check) | `ui/theme.py` `VERSION="vX"` **and** `pyproject.toml` | `version-X-` |
| Sanket | `sanket` | `streamlit run sanket.py` | `pytest -q` (tests/) | `sanket.py` `VERSION="vX"` | `version-X-` |
| Vaaydo | `vaaydo` | `streamlit run app.py` | `pytest -q` | `app.py` `VERSION` | `version-X-` |
| Nivesa | `nivesa` | `streamlit run app.py` | `pytest -q` (31 files; slow, so run them in parts at the same time) | `core/config.py` `VERSION` | `version-X-` |
| Samhita | `samhita` | `streamlit run samhita.py` | `pytest -q` (all of `tests/`) | `ui/theme.py` `VERSION="vX"` | `version-X-` |
| Swing | `swing` | `streamlit run swing.py` | `pytest -q` (`tests/test_engine.py`) | `ui/theme.py` `VERSION="vX"` | `version-X-` |
| Anumaan, the Terminal | `indicator` (`terminal/`) | `cd terminal && streamlit run app.py` | `cd terminal && pytest -q`, then `node --check` each `ui/static/*.js` | `terminal/ui/theme.py` `VERSION` | `version-X-` (repo README) |
| Aarambh | `Aarambh` (`aarambh`) | `streamlit run correl.py` | `pytest -q` (tests/) | `aarambh/__init__.py` `__version__` | `version-X-` |

**CI tests** run in four repos. Vyāpti also requires `ruff` clean. Nishkarsh's run only on main and on pull
requests, so a branch push shows nothing until it lands. Sanket's and the Terminal's run on any push that
touches their code. Tattva, Vaaydo and Sanket also have scheduled data workflows, which commit to main by
themselves: expect main to have moved, and rebase. Check a push with
`gh api repos/thebullishvalue/<repo>/commits/<sha>/check-runs`.
Arthagati's `tests/test_sight.py` holds the Clear Sight rules (standards §18): carry it with the look.

This table is a snapshot. If a file or command is not where it says, trust the repo and correct the table.

**Badges drift.** Sanket's, Nivesa's, Tattva's and the Terminal's have all been found stale.
`scripts/drift.py` compares version, badge and newest changelog entry in every member.

## Changelog heads (copy the newest entry's form exactly)

| App | Head |
|---|---|
| Tattva, Vyāpti, Vaaydo | `## [x] — D — *Title*` |
| Arthagati | `## [vX] — D — *Title*` |
| Terminal | `## [Terminal x] — D — *Title*` |
| Nishkarsh | `## [x] — D` |
| Nivesa | `## [x] — D` (no `---` between entries) |
| Pragyam | `## [x] - D` |
| Samhita, Swing | `## [vX] - D` |
| Sanket | `## [vX] · D — title`, with a `### Title` heading |
| Aarambh | `## [x] - D — Title` |

Some changelogs open with `## [Unreleased]`: Nishkarsh, Aarambh, Pragyam and Sanket. Put the release
below that heading, not above it. Wrap the bullets at about 110 columns, and write them as the file
already does: bold lead sentence, then what was wrong and what it does now.

## Data: always scratch, never the real thing

| App | Data and where to point it |
|---|---|
| Nivesa | `NIVESA_DATA_DIR=<scratch>` (the ledger at `db/portfolio.db`, `intel.db` beside it). Build a book with `tests/fixture_book.py` (`fixture_book.build(dir)`). **Never** run against the real ledger, never commit `data/db/portfolio.db` or an `intel.db`, never reintroduce them into history. `NIVESA_ACCOUNTS` overrides the accounts. |
| Terminal | `ANUMAAN_STORE_DIR=<scratch>`. Never commit store or workspace files. `ANUMAAN_PASSWORD` turns on its sign-in screen. |
| Tattva / Vyāpti | `*_STORE_*` env for the private store. Without it they read public sources; that is fine for an audit. Tattva reads no Google Sheet since 3.17.0. |
| Vaaydo | `VAAYDO_DATA=<scratch>`. NSE end-of-day archives only, with an honest user agent. Never commit the owner's workbook data. See its `CLAUDE.md` and the `panchang` skill. |
| Arthagati | `ARTHAGATI_SHEET_ID` / `ARTHAGATI_SHEET_GID` env. |
| Aarambh | `GOOGLE_SHEET_URL` env (or the rail input). |
| Nishkarsh | `AARAMBH_GOOGLE_SHEETS_URL` env, plus `NISHKARSH_CACHE_DIR` in scratch. |
| Pragyam | Reads Vyāpti's data (`VYAPTI_DATA`, `VYAPTI_SRC`). |
| Samhita / Swing | `Summary Report.xlsx` in the repo. **Never modify or commit it.** |
| Samhita, the ledger | Shown only with a store. Use a scratch one: a TOML outside the repo with `[store]`, `file = "<scratch>.db"` and `setup_code = "…"`, given with `--secrets.files <toml>`. Never the owner's store, never a `.streamlit/secrets.toml` in the repo. |
| Sanket | `SANKET_STORE` in scratch. |

Arthagati and Nishkarsh need the sheet's tab as well (`ARTHAGATI_SHEET_GID`; `#gid=…` at the end of Nishkarsh's URL).
Without it their run stops, only the landing page is swept, and the sweep says `pages 0` and nothing wrong: void.

The Google Sheet the apps read is the owner's. Keep its URL and ID out of every repo, commit, changelog
and file you write. Set it only in scratch env vars or type it into the rail input for the run. If you
don't have it, ask the owner.

## Reaching every page

`sweep.js` presses the rail's primary button itself. `walk.js` needs its label in `RUN_LABEL` (a regular
expression, case-insensitive).

| App | Pages | Run button |
|---|---|---|
| Tattva, Nishkarsh, Arthagati, Pragyam | navigation, after a run | Run Analysis |
| Vyāpti, Aarambh | navigation, after a run | Run analysis, then Re-run analysis |
| Sanket | tabs, two modes | Signal Screen (the default): Run screen. Ranked Book loads itself; Refresh book rebuilds it. Sweep it with `PICK="Signal Screen=>Ranked Book"` |
| Vaaydo | tabs, by mode | RUN SCREENER, RUN HISTORY or RUN DESK |
| Samhita with no store, Swing | navigation (Dashboard, Analytics, Position) and tabs | none; they open on the workbook in the repo |
| Samhita with a store | sign in, then by address: `/overview`, `/holdings?share=N`, `/performance?tab=…`, `/transactions`, `/reports?report=…` (24), `/update?tab=…`, `/settings?tab=…`, each with `at=family-1` | none |
| Nivesa | navigation, 23 pages, no run | none |
| Terminal | desk tabs and dialogs | none; also walk every dialog and Settings tab |

- **Samhita:** tick "Stay signed in", or each address asks for the password again. Fill the scratch store through
  `core/ledger.py`'s `Desk` with two families, every kind of transaction, a share with no symbol, one sold with no purchase, two
  names for one share, a broker's check that differs, strategies, and five people: owner, admin, one who may change, one who may
  only read, one with nothing. Then open each menu and form, save, edit, delete and undo, bring in a file of each kind (a wrong
  one too), look up corporate actions, and press Back, Forward and refresh. Open it with an empty store and with none as well.
- **Pragyam:** set the analysis date to a past one (`RAIL_DATE=15/09/2026`, day first as the field shows it), or Performance and Style Attribution have
  no history and are never drawn.
- **Terminal:** try a share, one with loss years, an index and a coin (RELIANCE, IDEA, NIFTY, BTCUSD).
- **Nivesa:** coupon tracking is off in the sample book, so the tick table is not drawn. Open the app once (it makes
  its tables), then `core.coupons.set_tracking_from(date(…))` with the scratch `NIVESA_DATA_DIR`. Record Transaction
  shows its form only after a security is chosen. `NIVESA_PASSWORD` turns on the sign-in screen; the landing page is for an
  empty ledger only, after signing in (4.9.0).
- **Tattva:** Universe holds the board and opens without a run, at `/universe`. Targets have addresses: `/?target=Gold`.
- **Vaaydo, Sanket:** they have no page list, so `rail.js` finds nothing and times out: skip it. Their charts are in later tabs. `touch.js` needs `TAB=` with the tab's words, after a run that has results.
- **Vyāpti:** run NSE ALL and the ETF 30 (India Indexes, then ETF 30) as well as the default universe.
- **The log and `boot.py`** (standards §23, §24): the console is `core/logger_config.py` in Tattva, Nishkarsh, Arthagati and Nivesa, `vaaydo/logger_config.py`
  in Vaaydo, `logger.py` in Sanket, `logger_config.py` elsewhere (under `terminal/` for the Terminal). Tattva's is the one to copy, `ui/usage.py`,
  `tests/test_log.py` and `boot.py` too. Samhita has its own `_BOOT` in `samhita.py`, and no `boot.py`.
- **The Terminal** has two `config.toml`, at the repo's root (Streamlit Cloud reads that one) and in `terminal/`: keep them the same.
- If the owner's sheet is not available, a synthetic stand-in checks layout, format and colour. Say in the
  report that the numbers were synthetic.

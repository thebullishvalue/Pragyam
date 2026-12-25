# The twelve members

All are owned by `thebullishvalue` on GitHub. Clone each into `/home/user/<dir>`, beside the others.
A session can reach only the repositories attached to it. Use `list_repos`, then `add_repo` for the rest.

## How to run, test and version each one

| App | Repo (dir) | Run | Tests | Version lives in | README badge |
|---|---|---|---|---|---|
| Tattva | `tattva` | `streamlit run app.py` | `pytest -q` (tests/) | `core/config.py` | `version-X-` |
| Nishkarsh | `Nishkarsh` | `streamlit run app.py` | `pytest -q` (CI: fast suite; slow suite skipped) | `core/config.py` | `version-X-` |
| Arthagati | `arthagati` | `streamlit run arthagati.py` | none (compile check) | `config.py` `VERSION      = "vX"` | `version-X-` |
| Vyāpti | `vyapti` | `streamlit run app.py` | `pytest -q` (CI on 3.10 and 3.13) | `breadth/__init__.py` `__version__` | `version-X-` |
| Pragyam | `pragyam` | `streamlit run app.py` | none (compile check) | `ui/theme.py` `VERSION="vX"` **and** `pyproject.toml` | `version-X-` |
| Sanket | `sanket` | `streamlit run sanket.py` | `pytest -q` (tests/) | `sanket.py` `VERSION="vX"` | `version-X-` |
| Vaaydo | `vaaydo` | `streamlit run app.py` | `pytest -q` | `app.py` `VERSION` | `version-X-` |
| Nivesa | `nivesa` | `streamlit run app.py` | `pytest -q` (~370 tests, about 95 s) | `core/config.py` `VERSION` | `version-X-` |
| Samhita | `samhita` | `streamlit run samhita.py` | none (compile check) | `ui/theme.py` `VERSION="vX"` | `version-X-` |
| Swing | `swing` | `streamlit run swing.py` | none (compile check) | `ui/theme.py` `VERSION="vX"` | `version-X-` |
| Anumaan, the Terminal | `indicator` (`terminal/`) | `cd terminal && streamlit run app.py` | `pytest -q terminal/tests` | `terminal/ui/theme.py` `VERSION` | `version-X-` (repo README) |
| Aarambh | `Aarambh` (`aarambh`) | `streamlit run correl.py` | `pytest -q` (tests/) | `aarambh/__init__.py` `__version__` | `version-X-` |

Only Nishkarsh and Vyāpti run CI. After pushing, check it with
`gh api repos/thebullishvalue/<repo>/commits/<sha>/check-runs`.
For the apps without tests, run `python -m py_compile` over every changed `.py` file.

**Badges drift.** Three were found stale in one pass: Sanket, Nivesa and the Terminal. Read the badge on
every release and correct it, even when it is not the line you came to change.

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
| Terminal | `ANUMAAN_STORE_DIR=<scratch>`. Never commit store or workspace files. |
| Tattva / Vyāpti | `*_STORE_*` env for the private store. Without it they read public sources; that is fine for an audit. |
| Vaaydo | `VAAYDO_DATA=<scratch>`. NSE end-of-day archives only, with an honest user agent. Never commit the owner's workbook data. See its `CLAUDE.md` and the `panchang` skill. |
| Arthagati | `ARTHAGATI_SHEET_ID` / `ARTHAGATI_SHEET_GID` env. |
| Aarambh | `GOOGLE_SHEET_URL` env (or the rail input). |
| Nishkarsh | `AARAMBH_GOOGLE_SHEETS_URL` env, plus `NISHKARSH_CACHE_DIR` in scratch. |
| Pragyam | Reads Vyāpti's data (`VYAPTI_DATA`, `VYAPTI_SRC`). |
| Samhita / Swing | `Summary Report.xlsx` in the repo. **Never modify or commit it.** |
| Sanket | `SANKET_STORE` in scratch. |

The Google Sheet the apps read is the owner's. Keep its URL and ID out of every repo, commit, changelog
and file you write. Set it only in scratch env vars or type it into the rail input for the run. If you
don't have it, ask the owner.

## Which apps have a run button

Some apps compute only after a button press. Pass `RUN_LABEL` to the walker for those (for example
Aarambh's `RUN_LABEL="Run analysis"`). Nivesa has none; its pages come from `st.navigation`. Apps built on
`st.tabs` are walked tab by tab.

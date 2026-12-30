---
name: parivar
description: Bring a Pragyam-family Streamlit app (Tattva, Nishkarsh, Arthagati, Vyāpti, Pragyam, Sanket, Vaaydo, Nivesa, Samhita, Swing, Anumaan the Terminal, Aarambh) to family fidelity, or carry one app's fix to the whole family. Run when the user says "parivar" or /parivar, asks to "bring X up to family standards/fidelity", says "updates were made to X", "carry the fix to the other members", or a new member joins the family. Covers the shared-file diff, code audit, running every page at every width and theme with hovers and forms, fixing, testing, versioning, changelog, branch push, and asking before main.
---

# Parivar: family fidelity for the Pragyam family

The twelve apps share one design system and one set of conventions. Owners keep changing the apps, so
fidelity drifts. This skill finds the drift and fixes it, then releases the fix the way each app releases.

- `reference/standards.md`: the rules, with the defects that set them, the settled exceptions (§12), the
  December 2026 look every new page follows (§14 to §16), what is still to be carried (§17), and Clear Sight, the
  newest colours, type and heads (§18, over the older rules where they differ); then behaviour under a finger (§19), whole tasks
  (§20), figures from the market (§21), signing in (§22), the log (§23), an app updated while it is open (§24) and what the page says (§25).
- `reference/apps.md`: per-app run, test, version, changelog and data facts.
- `scripts/drift.py`: proves the shared code is still shared, in all twelve at once (no server needed).
- `scripts/sweep.js`: measures type, contrast, clipping, overflow, whole words, the header and panel heads, and focus rings at eleven widths.
- `scripts/words.py`: reads every message, title, heading, card and help text from the code and lists the faults a script can see (no server needed).
- `scripts/update.js`: keeps opening an app while its files change, then checks that the new version shows on the next load.
- `scripts/signin.js`: signs in as a reader would, and checks what the browser keeps.
- `scripts/turn.js`: turns a tablet from upright to landscape and compares it with a page loaded in landscape.
- `scripts/smooth.js` + `smooth.py`, `presses.js`, `labels.js`: what the eye gets at each page change, quick presses, and the stylesheet rules that make charts slow (§26).
- `scripts/turnguard.js`: plays Chrome's fault on an iPad (the window turns, the page does not) against an app's turn guard.
- `scripts/touch.js`: swipes, taps and presses with real touch events, on a tablet and a phone: charts, fields, chosen segments, the rail.
- `scripts/rail.js`: measures the page list in the menu at four sizes and in both appearances: width, open page, contrast, row height.
- `scripts/walk.js`: full-height screenshots, number and text scans, every chart's hover.
- `scripts/slice.py`, `scripts/measure.js`: cut screenshots to read; measure an alignment.

Read both references before starting.

## Hard rules (never bend)

1. **Never push to main without the user's explicit "Push" for that change.** Develop on a branch
   (`claude/<app>-fidelity`, or `claude/<topic>` for a family carry). Push the branch, then ask. Push to
   main only as a fast-forward: `git push origin HEAD:main`, after
   `git merge-base --is-ancestor origin/main HEAD`. Never force-push main.
2. **Scratch data only.**
   - Nivesa: `NIVESA_DATA_DIR`, never the real ledger.
   - Terminal: `ANUMAAN_STORE_DIR`.
   - Samhita/Swing: never touch `Summary Report.xlsx`.
   - Never commit data, stores, `intel.db`, or workbooks.
3. **The owner's Google Sheet URL/ID never enters a repo**: no file, commit, test or changelog. Use scratch
   env vars or the rail input only.
4. **Preserve line endings** (Pragyam CRLF, Vaaydo mixed). Byte-level edits for those files.
5. Each commit message ends with the Co-Authored-By and Claude-Session lines this session's system
   reminder gives. No model names in commits or files.
6. Stop only the processes you started. Don't `rm -f` broad globs.
7. When asking for approval, end the message with the question in its own paragraph. Name the app and
   the target (for example: "Want me to push Nivesa 3.15.5 from `claude/nivesa-fidelity` to main?").

## Setup (once per session)

```bash
S=<scratchpad>
python3 -m venv $S/venv && $S/venv/bin/pip install -q -r /home/user/<app>/requirements.txt
#   (one venv per app when the pins differ; e.g. Aarambh pins plotly 7.1.0, statsmodels, scipy)
$S/venv/bin/pip install -q pytest pillow ruff
cp -r <this skill>/scripts $S/parivar          # the walker and helpers
```

- Playwright and Chromium are preinstalled. Run node as `NODE_PATH=$(npm root -g) node …`.
- Don't run `playwright install`.
- Fetch every repo first (`git fetch origin main`). Branch from `origin/main`, not a stale local main.

## Procedure A: audit one app ("bring X up to family standards")

Make a task list from these steps and keep it current.

### A1. Know what changed
- Find the last fidelity release in the CHANGELOG (an entry describing a family fix, or your last audit).
  Then run `git log --oneline <that>..origin/main` and `git diff --stat <that> origin/main`.
- Read every changelog entry since then; it tells you which pages and features are new.
- For a new member, the "change" is the whole app.

### A2. Shared files
- Run `python scripts/drift.py /home/user --ref origin/main`. Any `DRIFT` line is a finding. `info` lines are
  known differences between members; read the ones that name this app.
- Then `git diff <last audit> origin/main -- '*ui/theme.*' '*ui/components.py' '*logger_config.py' '*usage.py' '*boot.py'`. A change
  the owner made to a shared file is either a regression to undo or an improvement to carry to the family;
  say which.

### A3. Read the new code
Read every new or changed page, chart builder and formatter in full, not just the diff hunks. Hunt for:
- f-strings formatting a value that can be negative (`:.2f`, `:g`, `:,.0f`) without the minus helper;
- `f"{n} things"` with no plural;
- hex colours;
- charts not routed through `render_chart_panel`;
- `%{y}` in a hover where the axis has a tick suffix;
- raw `hovertemplate`s missing units;
- `st.columns` ratios inside forms;
- empty strings in table cells;
- ISO dates in prose;
- short and full rupees in one view;
- a time without IST; a threshold typed into prose; text from outside put into HTML unescaped;
- green or red on something that is not a gain, a loss or a side;
- a widget this app never used before (check it on Paper);
- cache or store writes that two sessions could make at once;
- an element drawn only on some runs (it resets the tabs);
- a `segmented_control` with no `on_change` that puts its value back; a chart drawn outside the shared panel (it holds the finger);
- a failure kept in a cache; a missing day filled with zero; a price adjusted for no split;
- a page that opens on a description, a chart or settings before its answer; a figure or notice repeated;
- an `st.form` or a list of checkboxes outside a panel; a note or button loose under a table;
- a default that would be saved unnoticed (first account, today, 0%); a reset or delete that does not ask;
- a delete button that is the form's first submit button (Enter presses it);
- `str.contains` on typed text without `regex=False`;
- a return under a year annualised; an outage or missing data drawn as 0;
- `st.query_params` written on every run (Back then never leaves the page);
- the same figure formatted in two places;
- a source, save, export or failure with no line in the log, and anything private in one (standards §23);
- an import of ours outside the `boot.attempts()` block, and server-wide state not held by `boot.kept` (§24);
- a label, help text or count that is not what the code does; a program's error shown as a message; a short form; a loose line (§25);
- mid-file imports;
- dead branches.

### A4. Make data that exercises every page
- An empty book hides most defects. Build scratch data that reaches every state: gains and losses (negative
  numbers), zeros, missing values, long names, stale and fresh dates, warnings and errors, every notice
  kind, every empty state.
- Nivesa:
  - The book comes from `tests/fixture_book.py`.
  - Build `intel.db` with `intel/store.py`'s writers (`put_rating`, `put_action`, `put_price`,
    `put_event`) plus direct inserts into `instrument`, `offer`, `bond`, `issuer_report`, `issuer_fin`
    and `source_status`.
  - Include a downgrade, a default flag, puts/calls, failing and passing candidates, and a failed source.
  - ISINs must pass the check digit.
- Loosen policy limits in scratch settings if needed to get a non-empty result (for example a Pick that
  places bonds).

### A5. Run it and walk every page
```bash
cd /home/user/<app> && (<ENV>=$S/<scratch> $S/venv/bin/python -m streamlit run <entry> \
    --server.port 8651 --server.headless true > $S/server.log 2>&1 &)
cd $S/parivar
for spec in "1440 1000 PAPER 1" "1440 1000 SLATE 1" "834 1112 PAPER 0" "834 1112 SLATE 0" \
            "390 844 PAPER 1" "390 844 SLATE 0" "844 390 PAPER 1"; do
  set -- $spec; NODE_PATH=$(npm root -g) node walk.js 8651 $1 $2 $3 shots $4 > walk-$1x$2-$3.out 2>&1
done
grep -v 'iso: \["[^"]*v[0-9.]* *·' walk-*.out     # the footer's build stamp is an expected ISO date
```
Then the measured sweep, split so each part finishes in a few minutes:
```bash
for t in Paper Slate; do for w in 1440,1024 834,390 1920,1280,768 600,430,360,320; do
  NODE_PATH=$(npm root -g) node sweep.js 8651 $w $t > sweep-$t-$w.jsonl 2> sweep-$t-$w.err & done; done; wait
tail -qn1 sweep-*.jsonl; cat sweep-*.err      # every part must end in {"done":true}, with the page count you expect
```
- **Many pages (Nivesa: 23): split them too**, `PART=0/2` and `PART=1/2`. A part stopped by a time limit has no `done`
  line and is void, however clean it looks.
- **Then turn a tablet**: `node turn.js 8651 ",page,page"`. SAME for every line; VOID means the page never drew. Safari
  on a real iPad can keep its old zoom, which nothing here shows: ask the owner to try it, and say so in the report.
- **Then the menu**: `node rail.js 8651 <folder>`. It ends in `"faults":0` and a count of rows; no rows means the list was not reached.
- **Then use a finger**: `node touch.js 8651` (about a minute; more for many pages, so split those with `ONLY_PAGE`). Its last line counts what
  was tried: a thing with 0 was not checked. Charts in a later tab need `TAB=`, Samhita needs `PAGES=`, `MAIL=` and `PASS=`.
- **A clean result counts only if the pages were reached.** The scanners once called four apps clean without
  getting past their run. Check the page count, the `done` line and a screenshot of each page. In the report,
  name what was not reached.
- Heavy apps: run two parts at a time rather than eight.
- **Restart the server after editing code.** Streamlit does not reload imported modules reliably, and a
  stale server will show the old code.
- Two walkers can share one server in parallel.
- Every output line is a candidate defect. Read the `alerts` lines: they are the app's own warnings.

### A6. Look at the screenshots
- **A clean sweep is not a look.** It once passed a wide desktop with four cards two by two, because no space was left
  blank. Look at a row of 4, 5 and 6 cards at 1440, 1194 and 834 before calling a layout done.
- The walker misses layout defects: misalignment, a button at the wrong place, a column that should be
  right-aligned, an empty cell, a truncated column, a legend over a plot.
- Run `$S/venv/bin/python slice.py shots` and read the slices.
- Read at least:
  - every new or changed page at desktop, in one theme;
  - every page at phone width (390), in the other theme;
  - tablet (834) for pages with a hero card or a rail-dependent layout.

### A7. Exercise what the walker can't
Drive the forms and dialogs with small Playwright scripts:
- submit, validate, error paths, override and clear, save and reset, uploads, links between pages.
- **Do whole tasks, as a reader would** (standards §15 and §16), and note what broke:
  - press each button with nothing filled in: is the refusal beside it, and is nothing saved?
  - save, then look: is it said back in words, with a link, and are the fields clear? Save the same again.
  - choose an appearance, window and account; go to another page; refresh; press Back. What was lost?
  - cut the source off, and open an empty book: is there a zero, an error, or a page with no way on?
  - on a phone, swipe from the middle of a chart; on a 1366×768 screen, look for the chart's dates;
  - read one figure in every place it appears;
  - open the app in two tabs on different things and reload both; use a slow line, then none; go through it with the keyboard alone;
  - sign out on a phone, and sign in again from a link to one page.
- **Work one figure out again with separate code**, against the exchange's own file (standards §21).
- **Look at the heads and the fields in use** (standards §18), at 1440, 1180, 834, 744, 390 and 320px. Every fault the owner found by eye was
  in a state the scan had not reached:
  - the main header with this app's longest name, longest status, and its fewest and most facts;
  - each panel's head: with and without a control, and with a status alone;
  - tap into every kind of field and look for a second ring, then empty a multiple-choice list and read its placeholder;
  - open every menu (are the options whole?) and, with touch on, look for the chart's buttons;
  - the rail before a run and after it.
- Click inputs with `locator.evaluate(el => el.click())` on phones (the rail intercepts clicks).
- Text in CSS uppercase reads uppercase in `innerText`: match case-insensitively.
- For charts in `closest` hover mode, hover each mark directly (the walker does this).
- For alignment questions, measure with `measure.js` before and after. Don't judge alignment by eye.

### A8. Fix
- Fix in the app. If the defect is in a shared file, fix it there and mark it for a family carry
  (procedure B).
- Keep each fix minimal, with a one-line comment saying what was wrong.
- Verify each fix live after restarting the server.

### A9. Test and lint
- Read the server log of the walk from top to bottom (standards §23): every page there, no source on every click, nothing private.
- Test an update while it is open (§24): `node update.js <app dir> <entry> <port> <python>`.
- An app with a sign-in: `node signin.js <port> <password> <cookie name>` signs in with and without the tick, refreshes, opens a second tab, signs out in one, and reads
  the cookie each time (§22). For the Terminal add `OPEN='.st-key-tb_ws button'`. Samhita asks for an email too: by hand.
- Run the app's tests, with its data env var pointed at scratch.
- For apps without tests, `py_compile` the changed files.
- Compare ruff on the changed files before and after (`git stash` round trip); add no new findings.

### A10. Release on the branch
1. Bump the version and the README badge.
2. Add a changelog entry in that app's exact head style (`reference/apps.md`). One bullet per user-visible
   fix: bold lead, then what it read before and what it reads now.
3. Commit, then push the branch, retrying 4 times with backoff:
   ```bash
   git -c user.name=Claude -c user.email=noreply@anthropic.com commit
   git -c push.negotiate=true push -u origin <branch>
   ```
4. **Before pushing, fetch origin/main again.** If the owner released meanwhile:
   - rebuild the branch on origin/main (`git diff <old-base> HEAD -- <code paths>` then `git apply --3way`);
   - renumber your version past theirs;
   - re-check their new UI too;
   - re-run the tests.
   The owner often releases several times in an hour, in Nivesa and Samhita above all: two apps moved during one carry, and one
   version number was used twice. Fetch once more in the same command that pushes.
   After main moves, Streamlit's cloud may keep the old code in memory. Read the version in the live app's footer; if it is old, ask the
   owner to press Reboot at share.streamlit.io. A tab already open needs a reload.
5. Report findings and fixes to the user: what was wrong, what it does now, what you left alone and why.
   Then ask to push to main.

## Procedure B: carry a fix to the family

1. Get the exact rule or code from the app where it was verified.
2. For each member it applies to, start from fresh `origin/main` on a branch named for the topic.
   - Apply the fix where that member's code has the same shape.
   - Where the shape differs, adapt it and note how.
   - Skip members it doesn't apply to, and say why.
3. Verify in each running app, not just one: walk the affected pages, and measure if it is a layout fix.
4. Run tests or compile checks for every member. Bump the version and badge, add a changelog entry per
   member (the same wording adapted to each style), and push every branch.
5. Ask once, for all of them: "Want me to push these N branches to main?". On "Push", fast-forward each and
   report every new main hash.

**A shared change is patched by one script, from each member's committed state,** so it can be corrected and run again on
all twelve: that is how the December 2026 look was carried. Line endings differ (`drift.py` checks them), so patch bytes.
Run `drift.py` on the result before opening a browser.

## Procedure C: a new member joins
1. Attach the repo (`add_repo`) and clone it. Read all of it.
2. Diff its shared files against the family. Port every missing family rule (procedure A2 in reverse).
3. Audit and walk it fully (procedure A), against its own pinned packages.
4. Add it to the family table in every member's README (count word, a row with its one-line purpose).
   Bump each as a family release.
5. Add it to this skill, in every repo: `apps.md`, the `APPS` table in `drift.py`, and the description above.

## Keep this skill current

When the user settles a new rule, or an audit finds a defect class not listed, add it to `standards.md` (and
a check to a script if it can be measured) in the same release. The twelve copies stay identical: change one,
copy it to all, on branches, and ask before main.

## Pitfalls already paid for
- **One look first, then ask, then the family.** A change of look is built in one app on a branch and shown beside the old one. Before copying a member
  that looks better, say what in it is better, and what is not.
- A scanner that opens four sessions at once runs the app's whole analysis four times. Let one go first; the rest use what it kept.
- Wait for a button before asking whether it is there: too early, Run is counted as absent and never pressed.
- Stop a server by the pid kept when it was started. A search of the process list by words also finds the shell doing the searching.
- **A cure in a simulation is a guess until the device agrees.** Release it in one app, give the owner something to read back (`?turncheck`), and carry
  it only after they have tried it. "Works, but it's not smooth" is a fault report: measure how long and how many redraws.
- **One cure can cause the next fault.** Freeing the page under a finger took the chart's figures away. Test the neighbours of a fix.
- **A finger in a test stays down about 60 ms.** An instant tap makes the browser send other events, and gave false faults.
- **Never commit a screenshot, or a walker's output folder.** A picture of a page holds the owner's data, and some of
  these repositories are public. Write shots to scratch, with the output folder given: with it left out, `walk.js`
  made a folder called `undefined` in the repository. Look at `git status` for new files before every commit.
- A walk that says `pages=1` on an app with pages is void: its run had not finished.
- Full-page screenshots capture one viewport, because Streamlit scrolls `stMain`. Resize the viewport to
  `stMain.scrollHeight` (the walker does).
- Nav link `innerText` starts with the material icon's name. Take the last line.
- Table text lives in iframes, so a page-text scan "passes" while the tables are wrong.
- A minus in a monospace font can look like a hyphen in a screenshot. Check the character code
  (`charCodeAt` → 2212) before "fixing" it.
- `st.columns` ratios are ignored inside forms. A two-button row needs a horizontal container.
- Interrupted Bash calls and auto-mode refusals of identical commands: re-run once.
- A scanner that has never failed proves nothing: when you write or change one, run it on the version before
  the fix, or on a planted defect, and see it fail.
- **A thing squeezed to nothing is cut, not hidden.** A check that skips elements of no width skipped a header's figures at
  the very moment they were cut. Measure the text, not its box.
- **Compare with the frame that shows, not the element itself.** A panel head that had grown past its panel had its own words
  safely inside it, and the check passed.
- **Test a shared part on the family's data, not one app's.** The header was laid out on seven shapes (none to six facts, long
  names, long statuses) at thirteen widths; Arthagati's own data showed none of the faults that turned up.
- A blank band in a screenshot is often a chart still drawing. Look again before reporting it.
- **Two runs that agree can both be empty.** A comparison (turned against fresh, before against after) must check that
  both pages drew, or a dead server reads SAME.
- **More `:has()` wins over a later rule.** A general rule with four of them outranked the ones for each number of cards.
  Give the general value as the fallback, `var(--track, …)`, not as a declaration of its own.
- **Look for a token's name before adding it.** A new `--accent-fill` for buttons would have painted every hovered and
  ticked row solid blue: the name was taken, for a tint.
- **Measuring contrast:** `color-mix()` computes to `color(srgb …)`, not `rgb(…)`, and a tint is what it makes of the
  ground under it. A scanner that skips either one reports false faults and misses real ones.
- **Don't watch `innerWidth`** to notice a turn: a pinch changes it on an iPad, and the page would undo a reader's zoom.
- A pattern for signed numbers must allow a currency mark: "-₹11,800" passed as text in 700 cells.
- Playwright on phone widths: set the viewport, then reload; also turn portrait to landscape and back,
  because Plotly keeps margins from the old width.
- A crash during an audit may be the test setup. Reproduce it with the app's own command first.
- Commit only the files you changed. `git status` first, because the owner may have uncommitted files in
  a shared checkout.

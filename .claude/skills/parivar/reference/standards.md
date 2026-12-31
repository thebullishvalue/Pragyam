# Family standards

Settled one at a time across the family's audits, each by a defect that was measured. A rule beats an
app's own code, unless §12 or that app's changelog records an exception.

**How to read this.** The rules marked *(shared)* already live in code every member carries: don't
re-implement them in a page, and if one fails, suspect an override or a stale server first. The rest live
in each app's own pages, and are where new drift appears. `scripts/drift.py` proves the shared half;
`scripts/sweep.js` and `scripts/walk.js` find much of the other half; the remainder needs eyes.

Contents: 1 Shared code · 2 Numbers · 3 Dates and time · 4 Colour and meaning · 5 Charts · 6 Hovers ·
7 Tables · 8 Words · 9 Type, rhythm and panels · 10 Controls · 11 Shell, runs and state · 12 Settled
exceptions · 13 Code, files and releases · 14 Pages: the answer first · 15 Forms, feet, ticks and notices ·
16 State, speed and every screen · 17 What each member still has to carry · 18 Clear Sight: colour, type and heads ·
19 Under a finger · 20 Whole tasks · 21 Figures from the market · 22 Signing in

**§14 to §16 are the December 2026 look**, settled in Nivesa (3.13 to 4.3) first, and in the Terminal (1.10 to
1.19) and Samhita (2.1). They apply to all twelve: write any new page to them. §17 says which are not yet
carried, so an old page that lacks one is a carry to propose, not a regression.

**§18 is the newest look, "Clear Sight"**, approved by the owner and settled in Arthagati 2.20.0. Where it differs from
§4, §5, §7, §9, §10 or §16, §18 wins, in a member that has it. A member that has not carried it keeps the older sizes and
contrast until its carry; don't mix the two in one app.

**§19 to §22 come from the releases of 25 to 27 December 2026**: Samhita 4.0 to 4.8.10, Nivesa 4.5 to 4.10.0, the Terminal 1.16 to
1.24, Pragyam 14, Tattva 3.13 to 3.17, and the data audits of Nishkarsh, Vyāpti, Sanket and Vaaydo.

## 1. Shared code

- **`ui/theme.css`, the FIDELITY block** (from the comment `FIDELITY — measured defects` to the end of the
  file): byte-identical in all twelve, line endings aside. Every rule in it carries a comment saying what
  it measured. **Read that block before adding CSS**: the defect may already be solved there. Family CSS
  goes in it, in all twelve at once. An app's own CSS goes above it, under a heading that names the app.
- **`ui/theme.py`**: identical in all twelve: `typographic_minus`, `_install_typographic_minus`,
  `_minus_chart_text`. Identical in the eleven members on the shared chart code (all but the Terminal):
  `chart_layout`, `chart_color`, `chart_rgba`, `grid_rgba`, `apply_default_hover`, `fix_hover_formats`,
  `_zero_unsigned`, `_date_hover_format` and their helpers.
- **`ui/components.py`**: some helpers are identical; many (tables, KPI strip, notice rail, headers)
  legitimately differ today. `drift.py` lists which, as `info`.
- `ui/format.py` exists only in Arthagati, Vyāpti and Aarambh; Nivesa's formatters are in
  `core/formatting.py`; the rest format in place. The console, `logger_config.py`, sits in the root,
  `core/` or the package.
- **A fix to a shared rule is a family fix**: verify it in one app, then carry it to every member in one
  release each.

## 2. Numbers

- **The minus is "−" (U+2212)**, never "-": prose, KPIs, tables, `title` tooltips, hovers, ticks, bar
  labels, annotations. *(shared: a filter on Streamlit's markdown, and on chart text.)* It does not reach
  Plotly's own `%{y:.2f}` in a hand-written hover outside `render_chart_panel`, canvas or JS charts, the
  Terminal's own components, or exports. Leave hyphens in dates, tickers (BAJAJ-AUTO) and ranges; ranges
  take "–".
- **Zero is zero.** A figure that rounds to zero has no sign and no gain or loss colour: colour and sign
  follow the *printed* text, not the raw value. *(shared: `_zero_unsigned`, `_fmt_cell`; custom table
  code must do the same.)*
- Sign before the currency: `−₹45.00`. A zero in a rupee column is `₹0.00`, not a bare `0.00`.
- Thousands separators everywhere, hovers included. Rupees use Indian grouping where the app does.
- **One precision and one form per figure.** The same quantity shows the same decimals in its table,
  verdict and hover (Vyāpti's breadth is 3, because its zones sit at 0.40, 0.42, 0.46 and 0.50). A count
  has no decimals. Don't mix `₹3.00 L` and `₹14,700.00` in one hover or column.
- Never scientific or SI notation: `2.435e+04` and `−737.1125μ` were both real defects.
- A missing value is "—", never `nan`, `None` or blank. A short history gives "—", not `nan`.
- Check units at the source: Yahoo gives some yields as per cent and some as fractions.
- **Counts agree with nouns and verbs**: "1 month", "1 fails", never "print(s)". Lists stop after five
  with "+N more".

## 3. Dates and time

- Prose, KPIs, notices, hovers: `25 Dec 2026`. Months: `Dec 2026`; a range is `Nov 2025 to Dec 2026`, and
  one month is not written as a range. Month and period labels on bars read as names
  ("Jan 2016 → Oct 2017", "Jan–Dec 2021").
- Tables: ISO `2026-12-25`, except Nivesa (§12).
- **Times are IST and say so.** The server's clock is UTC on Streamlit Cloud. "In 0 days" is "today", then
  "tomorrow"; count calendar days in India.
- **A date field reads day first** (`format="DD/MM/YYYY"` on every `st.date_input`), as in the rest of the page. Two date fields side by
  side are cut in the rail: stack them.
- A year or period is named by the period most of its months fall in, not by its first or last day; a range of years takes an en dash.
  A month with nothing to draw is explained ("no session that day in Sep 26"), not left as a gap.

- **Age is counted in NSE sessions, not days** (`sessions_between`, `last_closed_day`): Thursday's reading is current on Sunday, and after a
  holiday. "Not published yet" is said only of a day the exchange traded; of any other, "NSE was closed on 27 Dec" (Vaaydo,
  `latest_session_note`).

## 4. Colour and meaning

- Tokens only (`var(--…)`, `chart_color`, `chart_rgba`): no hex in a page. Read everything in Paper and
  in Slate.
- **Green and red mean gain and loss, or long and short, and nothing else.** Net income drawn red read as
  a loss; a mean line and the Lorenz guides drawn in gain-green meant nothing. A reference, zero or mean
  line takes quiet ink. Use the desk's long and short tones, not candle colours, in tables.
- Don't colour a reading as buy or sell unless its measured record supports it (Tattva's rule).
- **A loss is never green**, even when it is smaller than its rival's (the Terminal's Audit printed a 53%
  loss in green). Amber and green on a test result only where it is better than chance.
- One pair of greens and reds in an app: the header, tables and lists must not each have their own.
- **A notice wears its level**: a warning state never uses the calm info colour. Alerts are red, amber,
  blue and green by kind, in the family's type *(shared)*. Streamlit has no `kind` attribute to select on:
  the kind sits on an inner element.
- **Slate is the default in every app** (the owner's decision, 30 Dec 2026; Paper led before). One fact, in four places that must agree:
  `APPEARANCES = ("Slate", "Paper")` (the order is the default, and the switch's order), `config.toml`'s base and grounds (Slate's: the other look
  there flashes before the first page), and what an address or a cookie leaves out (only `theme=paper` is written). In the Terminal it is `last_look`,
  `DEFAULT_PREFS` and the switch. `primaryColor` stays Paper's blue `#4A7DBE`: a slider's fill takes it on both looks, and Slate's is too pale on Paper.
- **A remembered default hides a new one.** The browser had "Paper" written for everyone, chosen or not. When a default changes, change the name it is
  kept under (`parivar_look` now), and say so in the changelog: whoever chose the old one chooses it once more.
- **Streamlit's base theme is static, and dark.** Anything the CSS does not name is drawn for a dark page, and is wrong on **Paper**. Any widget
  new to an app gets checked on both: the select, date, number, multiselect and text-area inputs, expanders, toasts, code blocks, sliders, uploader
  text, tooltips and carets have all failed, and so have a number box's − and + when they are off, a heatmap's ticks and the loading ring (`stSpinnerIcon`).
- **A claim on a native part names the state it means.** A ring colour set on every calendar cell drew a blue box round each empty square before the
  1st and after the last, which Streamlit keeps transparent. Look at a month that starts and ends mid-week, not only the current one.
- `config.toml` has one `[theme]` section only. Adding `[theme.light]` or `[theme.dark]` makes native
  widgets follow the viewer's operating system.

## 5. Charts

- Every chart goes through `render_chart_panel`, `chart_layout` and `style_axes`. One drawn without them
  shows faint ticks, black gridlines and a solid zero line.
- **Legend** *(shared)*: anchored to the figure's bottom edge, `LEGEND_GAP` under the axis, so Plotly
  makes room for however many rows it wraps to. Never place one a fixed distance under the axis: it lands
  on the plot in phone landscape, and after a turn. Order it as drawn or in time ("Gap · Expected gap").
- Don't set an empty x-axis title: Plotly reserves about 40px for it.
- **Labels in the data's margin** stretch an autoranged axis, most of all on a phone. Fix the range, or
  place the label in paper coordinates.
- Log axes: name 1, 2, 3 and 5 of each decade, not every thousand.
- **A long time axis names at most eight dates**: every third, sixth or twelfth month, from January. Nivesa drew 73 month names over
  one another (`_label_months` in its `page_cashflows.py`).
- **Trades stand in a strip under the price**, on the same days: bars up for bought, down for sold, as tall as the amount.
  Triangles on the line hid it and one another, were all one size, and wore the colours of gain and loss (Samhita, `_draw_trades`).
- **A bar's total stands over it** where there is room (six months, not seventy), a stack's above all (Nivesa, `stack_totals`).
- **Two bars of nearly one height say one thing.** Principal and its cost stood side by side: draw the one the page is about, and give the
  other in its hover.
- A chart that answers no question goes: win-rate rings, a Lorenz curve, bubbles and moving ratios were taken out unmissed.
- Too many bar names or cell values on a phone: thin them, and let the hover carry the rest *(shared for
  keyed charts)*. At most three ticks in a very short pane. Labels must not turn sideways into each other.
- Chart text is on the type scale (12px smallest under §18; 9px before it) and legible on both grounds.
- Label two reference lines on opposite sides so they don't collide.
- **No label stands over the newest data**, which is what the reader came for: a pane's names go on a line above or below it, a second
  axis's figures outside the plot (Arthagati, `tests/test_mood_labels.py`). A number on a line stands on the panel's own ground.
- Reference-line labels need headroom of their own above the data; a subplot's title must fit at 390px. A threshold that changes a colour
  is stated on the page.
- **Dates that don't fit are turned at a slant by Plotly**, on a phone only. Put the year under its month, for months only:
  `tickformatstops=[dict(dtickrange=["M1", "M12"], value="%b\n%Y")]`. `walk.js` prints `tilted`.

## 6. Hovers

- Form: a header, then `Name: value` on each line, with its unit. No space before the colon, no `<extra>`
  box beside the hover, no truncated names.
- **Say the date once.** The unified header has it; lines carry the value only. Dates read `11 Aug 2026`,
  monthly `Mar 2026`, intraday with the time *(shared)*.
- A band gives its range on its line's hover ("IC: −0.001 (90%: −0.040 to +0.038)") and has none itself.
- **Bars lying down** hover `closest` and are named by their category. Take the name from `customdata`
  when the axis has a tick prefix or suffix, or its padding lands in the hover.
- **Histograms** give the bin's range and count: "−0.55% to −0.37% · 21 days", with no header.
- A contribution bar names its holding.
- **The heading is not repeated on the lines.** A stock's bar said its name three times, a heatmap its date twice.
- **A hover is never a bare number**, and a scatter or a heatmap answers `closest`: read as `x unified` it gave one column of loose figures.
- *(shared)* a trace with no hover of its own gets the family default. The Terminal has its own copy.

## 7. Tables

- Use the family table. The first column names the row; if two rows can look alike, add the column that
  tells them apart (Nivesa's ISIN).
- Text that is a number ("8.00%", "₹1,200") right-aligns like one; units are in `_NUM`. Extend that list
  for a new unit (Nivesa added `y` and `d`).
- Signed columns are tinted by sign.
- **The heading row starts where the band above it ends**, gap 0. The family's 8px inset had drawn it 8px
  *under* the band (sweep: `heading-under-band`).
- **Columns in the order of the table's job** (Nivesa 4.10.0, which replaced one fixed order for every table): what the row is and what
  tells it from its neighbours · the figure or reason the reader came for · what that is made of or checked against · the rest · the
  evidence (price date, source). Ask what is done with the table: a payment is checked by issuer, ISIN, account, amount, then date; a
  watch list is read for its reason; a whole stands before its parts. The deciding column is in view on a tablet before any swipe, and
  a file follows its table. One name per field across the app.
- The first column stays in view when a wide table scrolls sideways. Where a reader ranks rows, headings sort
  in the browser on the unrounded values: numbers from the largest, names from A, blanks last, the arrow shown
  (Samhita, `render_data_table(sortable=True)`).
- **On a tablet the column that names the row stays in view wherever it stands**, not only when it is first: a ledger kept its date
  and lost its issuer. A faded cell that stays needs a solid ground, or the row slides through under its text (Nivesa, `data-pin`).
  Every member's table does this since 27 Dec 2026 (`_table_extras`, `data-pin`, held by `tests/test_tables.py`; the Terminal pins its first).
- A row made taller by wrapped text makes the frame taller, up to `data-most`; a table cut to a height on purpose keeps that height.
- A unit or condition said in the panel's strip is not said again in a column's heading: "P&L (all legs, before charges)" pushed four columns
  out of view. A date inside a cell stays whole (no-break spaces).
- **A text column that starts at or past the frame's edge runs at its full width**, on one line: wrapped, it made rows tall for text nobody
  could see yet (`_table_extras`).
- **Long text wraps, on a tablet and a computer**; on one line it ran for up to eight screens. On a computer the sentences share the room
  the figures leave, so a row is seen whole. Columns keep the width their
  figures need and the table scrolls: shrunk instead, they read "₹4,…" with nothing to swipe to.
- **What opens under a name stands further in than the name**, at every level and width.
- On a phone a table of hundreds of rows shows its first 40, then *Show all*: one page was 42,000px tall.
- The last row must be visible: a scroll area taller than its frame hid it.
- Tables live in iframes: a scan of the page's own text never sees them. A wide table scrolls inside its
  own frame; the page never scrolls sideways.

## 8. Words

The rules for each kind of text, and the way to read them all, are in §25.

- Plain sentences. One name for each thing across labels, notes and exports.
- A page names the run it shows, not the inputs changed since. Prose repeats a threshold from the
  constant, not as typed text; when a line moves, search the notes, legends and guide for the old number.
- A notice that says "see <page>" names a page that exists. Escape anything from outside (errors,
  repository names, headlines, workspace names) before it goes into HTML.
- A long explanation belongs in help, not in a banner on every visit.
- **Things go by their names**, not by keys, ids or file names: a setting in Policy Monitor, an entry in Audit
  Trail, a share in a list ("RELIANCE", not "RELIANCE.NS").
- Nothing of the workshop shows: no developer's warning in a form, no "Vol 0" where there is no volume.
- **Nor does a file of the repository**: "docs/EDGE_LEDGER.md", "studies/v31_forward", "core/trust.py" stood in captions and notes. A reader
  cannot open them. Say what was found; the reference belongs in the code. Check with `grep -rn "docs/\|studies/" ui *.py`.
- **A line never breaks inside a figure or a date**: "to 29 / Dec", "₹4.33 / L", "t / ≥ 1", "23,708.2 / 2" *(shared: `_glue`, held by
  `test_a_line_does_not_break_inside_a_date_or_a_figure`)*. A list of "A · B · C" breaks after its dot (`_phrases`), on cards too.
- U+2011, the no-break hyphen, is not in the fonts and is drawn from another: write `-\u2060`.
- Nothing is counted at zero in a sentence ("0 dropped"), and no "(s)": "1 column", "2 columns".

## 9. Type, rhythm and panels

All *(shared)*: a page breaks them only by overriding.

- Two faces: Inter for prose, JetBrains Mono for figures and labels. Source Sans on screen means
  Streamlit's wrapper won. Sizes: §18's; before it 9, 10, 11, 12, 13, 15, 19, 24 and 32px, with the landing's
  headline at 19px on a phone.
- **Every weight asked for is loaded.** Ask Google for the range, `wght@400..700`, not a list: 650 was not in the list, so
  every section title came out as 700 for months. A frame has its own fonts and needs its own range (`weight-not-loaded`,
  and `drift.py` without a server).
- **Every sign has a face.** Google's usual files leave out ▲ ▼ → ≈ ≥ and the like, though both faces have them, and
  JetBrains Mono has no ₹ at all. Each device then draws them in whatever it holds, which no computed style shows. The block
  `SIGNS` at the top of theme.css asks for them by name, brings the app's name in its own script, and carries a ₹ as wide as
  the figures. `_TABLE_SIGNS` hands the same block to the tables' frames. **A new sign goes into that block**
  in a `@font-face` that declares exactly the weight range of the main one: a browser chooses by weights first and
  looks for the letter after, so a ₹ declared `100 500` beside a `400 700` took every table's text and had none of it
  (`font-from-device` names the text it found; Arthagati bundles its files in `static/fonts` and makes a new one instead).
- **A rule for fields goes in `@layer family-inputs`.** Among rules marked important a layer wins over what is outside it, so
  one written elsewhere does nothing, however exact its selector is.
- **Rhythm:** blocks 16px apart; a section's rule and the footer 40px below the block above; a note 8px
  under what it captions; a sub-heading 24px above and 8px below. Don't add spacer lines or margins:
  align a button to its fields with `vertical_alignment="bottom"`.
- **Panel:** header on its own tinted band above a rule, content below it. The title keeps its words
  together; the context drops beneath when there is no room; status and control stand as §18 says.
- Cards in a row share one height. A strip of eight goes to four per line where values would clip.
- One rule under a tab bar, not two. Tooltips are one box and open over their own card.
- The hero card's corner stays on the right edge at tablet width, and goes left at 720px and below.
- No sideways page scroll from 320 to 1920px. Only the ticker, the tab strip and a wide table scroll.
- **A Greek letter keeps its case under capitals**: `text-transform` draws σ as Σ, a sum. Headings go through `_own_case`; a widget's label
  cannot hold markup, so it sends its words in capitals and its key turns the transform off (the Terminal's Settings). Sweep: `greek-capital`.

## 10. Controls

- **One input set** *(shared, in the cascade layer `family-inputs`)*: 40px tall, one hairline, value in
  mono (14px under §18, 11px before), accent border on focus, white on Paper (`--well`) and recessed on Slate. A button in a row of
  fields is 40px too. Don't style inputs in an app; a layer rule with `!important` beats it anyway.
- One widget label: the smallest size, mono uppercase, outside its control. The (?) is 12px and level with it. A checkbox
  or toggle is centred on its label's first line.
- One primary button face, one segmented control. Rail buttons are 44px with 12px labels.
- **Whole words on a button.** Labels break only between words, and the row wraps before a word does. For
  a set of picks (tickers), use content-sized buttons that wrap, not fixed columns.
- Two buttons in a form sit in `st.container(horizontal=True, gap="small")`; `st.columns` ratios are
  evened out there.
- Chips in the rail show their names: the list takes the box's width and scrolls inside it.
- An uploaded file shows its name and size, in the rail too (Nishkarsh, Pragyam, Nivesa and Aarambh).
- A picker's options must be tellable apart when shortened.
- **The rail is one design in every member**: field labels in the mono micro-label (600, capitals), a 42px collapse button with 8px sides.
  Pragyam's had Inter labels and a 58px button over its name. No scan of one app can see this: measure the same three elements in all.
- The upload box is as tall as its words (`height: auto`): Streamlit's fixed height let them run out of it. A file that cannot be read
  says so on the start screen, which keeps its header, Run button and footer.
- Five cards in a row break their figures on an upright iPad mini (744px): three over two (the Terminal).
- One card alone goes in a `st.container()`; `st.columns(1)` ends 16px short of the panels under it.

## 11. Shell, runs and state

- **Rail:** identity, navigation, controls, run button, appearance switch pinned to the foot. It starts
  closed on a phone, and a calendar tap must not close it. Page names wrap, never "Configurat…".
- **Chrome:** Streamlit's Deploy button and ⋮ menu are hidden (`toolbarMode`). Tab title, icon and footer
  (version, build time in IST) are in family form.
- **Landing before a run:** three segments: Engines (three panels), Inputs & Scope (KPI strip), Run
  Outputs (cards).
- **A run** shows the phased progress card, not a spinner, and is said in the log (§23).
- **A control must not throw the reader back.** `st.tabs` keeps no state: a tab stays open across a rerun
  only if the page keeps the same shape every run (no element that appears from the second run on) or the
  control reopens its tab. Downloads don't rerun the page.
- **Two people at once.** A cache or store write goes to its own temporary file, then is moved into place;
  reload and import checks run under a lock. Vyāpti failed both ways.
- An update applies whole: a module left stale after a deploy must not meet new code (§24).
- An old or failed source is said on the page, with its date. Nothing stored is replaced by less.
- Session state survives a rejoin where the app has a workspace (the Terminal).

## 12. Settled exceptions: not defects, don't "fix" them

| Where | What |
|---|---|
| Nivesa | Tables write `15 Sep 2026`, by the owner's choice; full rupee figures |
| Nivesa | Its page rules are written out in its `docs/GUIDE.md`, "How every page reads"; the Terminal's and Samhita's in `docs/VISION.md`. Read them when auditing those apps |
| Vaaydo | Chart and table panels under a section header carry no title of their own; notices come in two kinds |
| Pragyam | Hides the number box's − / +; no hero card; one chart has its legend pinned above |
| Terminal | Has a bar at a phone's foot (Search, Chart, Watchlist, Analysis), as it is one long page. Samhita tried one and dropped it: a second navigation, over the host's badge |
| Samhita | No moving tape, sentence-case buttons, no toolbar on a share's chart, the portfolio chosen in the header |
| Tattva | Its board, "The Last Close", opens on Universe without a run; the start page has two lines and one link to it |
| Terminal | Candles keep TradingView's colours. Own chart code; legend above the plot; hover dates formatted by its own helper; `toolbarMode = "viewer"` |
| Samhita, Swing | Pinned to Streamlit 1.51.0; the other ten to 1.52.2 |
| Arthagati | Mood labels sit at the chart's right edge. "Bullish − Bearish" already has a true minus |
| Vyāpti | The oversold line is 0.42, a deliberate trade recorded in 3.8.2 |
| All | The ticker is wider than the page; the footer's ISO build stamp; the calendar's weekday row keeps Streamlit's font |

- **Samhita's ledger says its words in Inter and in sentence case**: labels, notes, choices, what is typed and words in a
  cell. JetBrains Mono and small capitals are for its figures and column heads only (`words-in-mono`, `capitals-in-words`).
  Elsewhere labels keep the family's small capitals. Its sign-in page has no rail: nothing is in it before someone is in.

## 13. Code, files and releases

- Version string, README badge and changelog entry move together (`drift.py` checks all three).
- README in family layout, with the family table listing all twelve. LICENSE and `.gitignore` as the
  others have them. `docs/` updated when behaviour changes.
- `streamlit` is pinned exactly: the minus filter hooks a Streamlit internal, and much of the CSS targets
  its markup. **An upgrade is its own family project:** re-check the minus, alerts, inputs, calendar,
  rail and tabs in every app.
- Keep line endings: `theme.css` is CRLF in Pragyam, mixed in Vaaydo, LF elsewhere. Edit those as bytes.
- A bug fix gets a test that fails before it and passes after, where the app has tests.
- No new lint findings. No secrets, sheet URLs or owner data in code, tests, fixtures or changelogs.
- **Code runs on the Python its README names.** One quote inside another in an f-string needs 3.12, and two members promised 3.10:
  `ruff check --target-version py310 --select F821 --output-format concise . | grep invalid-syntax`.
- `.lower()` on a unit makes "etfs": an abbreviation keeps its capitals inside a sentence (Vyāpti, `Universe.units`).

## 14. Pages: the answer first

- **Title by question, then the answer.** A page that reads is titled by its question ("Maturity — When Does
  Capital Come Back?"); a page that changes something, by its action ("Record Transaction"). The line under the
  title is the answer in the page's own figures, not a description of the page.
- **Order of sections:** the answer · the figures · the overview · what is near · the detail · how it is worked
  out · settings. What is in use stands above the form that changes it. A filter stands directly above exactly
  what it filters.
- **The landing page of a loaded app opens on today:** what needs doing, or what changed and what caused it.
- **One plain reading before any chart or ratio**, in sentences that carry the same numbers as the tables below
  (a test holds them together): Samhita's *In short*, the Terminal's *Reading*, one question to a column.
- **Say it once.** A panel's context line reads SCOPE · count · order ("ALL ACCOUNTS · 84 positions · largest
  cost first") and never repeats the header above it. Headline cards are not repeated on every page. A standing
  notice is read in one place; only one that affects every page (no password set) is on every page.
- **No dead ends.** An empty page says why and links to the page that fills it; it does not draw zeros and empty
  sections. Waiting for a source is one sentence, the same everywhere. A tab that cannot apply is not shown.
- Several reasons are a table, most serious first, not one long sentence.
- **No number that was not measured.** Nothing under a year is annualised (GIPS). Too little data, or a source
  that is down, reads "—" and the page says why: an outage is never a zero, and "no report" is not a failure.
- **One figure, one form,** decided by one function: the header, chart and list showed India VIX as 12.65, 12.66
  and 12.6550. Four significant figures for any price, however small.
- A chart's unit fits its figures (₹ lakh, or ₹ thousand below one lakh). A bar stands on its month's name, not
  half a month to the left.

## 15. Forms, feet, ticks and notices

Take the code from Nivesa: `ui/components.py` (`panel(actions=…)`, `panel_foot`), `ui/pages/_forms.py`
(`form_panel`, `form_foot`, `readout`, `render_terms`), `ui/pages/_ticks.py` (`tick_table`, `tick_total`),
`ui/notices.py` (`say_here`), and in `ui/theme.css` the sections "Tick table", "4.2.0" and "4.3.0".

**The panel's anatomy, one for everything:** a strip that says what it is · the content · a foot.
- **One foot.** Whatever is pressed in a panel stands on the band that closes it: a table's downloads, a form's
  button, a tick table's actions. What it is about on the left (note, or total), buttons on the right; on a phone
  they stack at full width. No note or button is left loose under a table, nor any line on the bare page (§25). A download of *everything* stands on
  the strip that chooses what it holds.
- **One panel per form.** The strip says what the form is for; its fields stand in the body, in one panel, never
  several boxes and loose fields; `st.form` draws no frame of its own.
- A figure the form works out (amount, per bond) is a **readout**: a field's caption and height, with no well,
  because it is not typed. The terms of the thing chosen are read back in a strip above the form.

**What a form does:**
- **Nothing is assumed.** No row pre-ticked, no first account chosen, no today's date or 0% saved because a field
  was left alone. Ask with "Choose…".
- **It reads back what will be saved**, in the foot, before the button; afterwards it says in words what was saved,
  links to where it now shows, and clears its fields.
- **A refusal is said twice**: in the notice rail, and beside the field or button it is about, above the foot. On a
  long form the rail is a screen away.
- Impossible values are refused; unusual ones ask; the same entry twice is refused or asked about. A reset, a
  delete or a replacement asks first. Changing one entry must not drop its neighbours.
- **Enter presses the first submit button**: the harmless action comes first, delete never does.
- A button that cannot act yet looks off. A control always shows what it is set to (the Plan's Side was blank).
- Search takes text as typed: a "(" read as a pattern stopped a page (`regex=False`).
- Every input says its unit and what saving does, in its help.
- Dialogs share one width (the Terminal's: 720px); only one holding a table is wider.

**A list to act on is a tick table**, not loose checkboxes: the house table with a box per row and one in the
heading for all; the whole row is the target; ticks mean nothing until a button in the foot gives them a meaning;
the foot keeps the count and total in view while the rows scroll, with half a row showing that there are more. On
a phone a row becomes three short lines. (Tables are iframes and cannot hold a widget, so each row is a checkbox
whose label is laid out as columns.)

**Message boxes have no accent bar** (the owner's rule, asked for in Nivesa and then for the family). It covers every box
that carries a message: notices, warning and info boxes, interpretation cards, and Streamlit's own alerts. A hairline all
round, a faint tint of the severity on a panel's own ground, and the title in its colour. On the page's ground the
caution title fell to 4.2:1. In the rail's narrow column a notice stacks. A bar stays only where it marks
data: the top edge of a figure card. The open page in the menu has lost its bar too ("The page list", below).

## 16. State, speed and every screen

- **A scan is clean only if it saw the page finished.** Streamlit's idle state is `notRunning`: compare `=== "running"`, since a match on
  /running/i is true for both. `sweep.js` ends with the pages it saw (`seen`), `walk.js` says "unfinished" when a page has no footer.

- **Nothing the reader chose is lost.** Appearance, window, dates and the thing being looked at survive a refresh,
  a bookmark and a shared link; a choice such as the account carries to the next page. Samhita's `_save_view` and
  `_restore_from_url`: the address for what shapes this page, a cookie for hosts that frame the app. **Use
  `history.replaceState`, not `st.query_params`**, which adds a step at every write, so Back never leaves. Check
  every value that comes from the address. Never put amounts or a sheet's address
  there (Sanket's `hold` list of symbols is a feature of its own).
- **Back goes back** to the view before. A link that would act (add, change) asks before it does.
- **Nothing moves while the page loads**, the first time included. New data is fetched before the page redraws; a
  click is answered within 0.1 s by something that takes no room (the Terminal's line across the top).
- **Every wait explains itself:** any fetch shows the progress card, not only the first. Changing a window does not
  download again. A failed fetch offers "Try again" beside the message.
- **Send only what is new.** One click in the Terminal sent 2.5 MB, 336 KB of it the same program every time; kept by the browser and
  packed, the next share on a slow line takes 2 to 3 s, not 12. Try a page on 1.6 Mbit/s and 150 ms before calling it fast.
- **When the line is down, say so in the page's own words** within 3 s, keep the page, and pick up by itself. Streamlit's own
  message tells a reader to run a command: replace it.
- **A browser tab is its own.** Open two on different things and reload both: the Terminal's second tab turned into the first's share.
- **Never work out twice what is known.** Sessions share a finished run on the same prices (Tattva: 3.5 s, was 29); one fetch
  serves every window. Every store of answers has a limit.
- **A failed run keeps the last good one** on the page, with one message: the cause, the cure, a button.
- **Fail softly.** With the source out, show what was saved, say it is saved, and from when. The status chip says
  LIVE only while the market is open; otherwise CLOSED, with the date of the prices.
- **A control stands where it acts:** one that changes a single page is on that page only.
- **A row of figures fills its row at every width.** One line if each card gets about 180px; otherwise divided evenly:
  five as three and two, six as three and three, seven as four and three, and each line filled. Never four and one, never
  a blank beside the last card (an iPad in landscape ended at 1032 of 1170px). The test is the row's own width, so it
  holds with the rail open or closed. A number is never broken over two lines.
- **Turning a tablet leaves nothing behind.** A page turned to landscape looks like one loaded in landscape. Nothing is
  wider than the page, and `_TURN_GUARD_JS` (ui/theme.py, on every page) sees to it. What the owner's iPad taught:
  - Chrome on an iPad can keep the page's old width *and height* after a turn; `outerWidth` is right, the page's own sizes and
    `device-width` are not. Asking it to measure again gives the old size again. Compare the window with the page, and give
    the host page's viewport line the width in numbers.
  - A tab turned while in the background hears no turn: look again on `visibilitychange`, `pageshow` and each second.
  - Width, height and ground colour change in one step, so the page is drawn once. Waiting, measuring and then setting the
    height took 1.3 s and two drawings beside a white strip; it "worked but was not smooth".
  - Compare by proportion with the last good size, so split view, a pinch and a chosen text size are left alone. Put
    back a width that does not hold.
  - `scripts/turnguard.js` plays the fault. On a real device, add `?turncheck` to the address: a box gives the sizes reported.
- **Phones:** headline figures two to a row; with an odd number the *first* takes the full width, so none is left
  alone. Sidebar closed. A swipe that starts on a chart still scrolls
  the page (§19). A chart or its answer is on the first screen.
- **Desktops:** the main chart and its dates fit the screen at 1366×768.
- **Readable by everyone:** text at 7:1 against its ground under §18 (WCAG AAA), 4.5:1 (AA) in a member still without it,
  panel context lines included; a name for
  every icon button; a moving copy hidden from screen readers (`aria-hidden`).
- **Private pages:** §22.
- Caches hold plain values, not live objects.

## 17. What each member still has to carry

As of 25 Dec 2026, after the December look was carried to all twelve: heading rows, centred select values, message boxes,
figures that fill their row, feet for downloads, text at 4.5:1, the kept appearance, sorting and the fixed first column
are everybody's, and `sweep.js` fails on them like on the rest. What is left is one member's work at a time:

| Rule | Has it | Still to do |
|---|---|---|
| Clear Sight (§18): colours, type, header, panel heads, tape | Everybody (Samhita from 4.8.0; each has `tests/test_sight.py`) | nothing |
| Amounts and page-level pickers survive a refresh | nobody | Pragyam's capital and positions; a stock or sector picked on a page |
| Forms as panels (`form_panel`, `form_foot`, `say_here`) | Nivesa; the styles are in every member | nobody else has an `st.form` today: take the code from Nivesa with the first one |
| Tick tables | Nivesa (its own section, above the FIDELITY block) | when a second member has a list to act on, move the section into the block |
| Under a finger (§19), measured with `touch.js` on 27 Dec 2026 | Everybody | Samhita's opener is 40px, not 44; Nivesa's charts zoom from the toolbar only, and its Pan is not given back by a second press |
| The page list (§16), measured with `rail.js` on 27 Dec 2026 | Everybody with one; Vaaydo, Sanket and the Terminal have none | nothing |
| Tables on a tablet (§7): the name stays, sentences wrap | Everybody (27 Dec 2026) | columns in the order of the job: each app's own next audit |
| The answer first (§14) | Samhita, Swing, Terminal, Nivesa | check page by page in the next audit of each |
| No line is loose (§25), measured with `sweep.js` at 1440px on 28 Dec 2026 | Nivesa, Tattva (3.22.0), Vyāpti (3.17.0), Swing (2.8.0), Pragyam, Sanket, Vaaydo, the Terminal, Samhita (5.6.0; its one line beside *Resolve* is its owner's rule) | Arthagati 5; Nishkarsh 1; Aarambh 1 |
| The words read against the code (§25) | Nivesa | everybody else, an app at a time; `words.py` finds only the part a script can see |
| A card's `?` note stays on the page: `.metric-card.metric-card .metric-tooltip-text`, as wide as its card and 10px more each side (16px above a phone), so no counting of cards. `sweep.js` says `card-note-cut` | Tattva, Vyāpti, Arthagati, Nishkarsh, Pragyam, Aarambh, Sanket, the Terminal, Nivesa; Swing by a rule of its own | Vaaydo and Samhita have no such notes: add it with the first one |

**Known drift since §19 was carried:** Nivesa and Samhita made their touch cures first and keep them in their own places
(`_POPOVER_GUARD_JS` in Nivesa, `_CALM` in Samhita), so `drift.py` shows their `_page_guards`, `_POPOVER_GUARD_JS` and FIDELITY block
apart and `_TOUCH_GUARD_JS` missing. Leave them, unless the owner asks to bring them to the shared one.

**How the shared parts are held.** The styles are the last section of the FIDELITY block ("The December 2026 look"). In
ui/theme.py: `_TURN_GUARD_JS`, `_page_guards`, `kept_choice`, `keep_choice`, `kept_appearance`; `keep_view`, `keep_day`, `keep_pick`, `keep_columns` and
`kept_columns` in the members that need them. In ui/components.py:
`panel(actions=…)`, `panel_foot`, `_table_extras` (Samhita and Swing keep their first version, `sortable=True`). The
Terminal has its own tables and chart: its `turn_guard()`, `.notice` and card grid are in its own files. What is kept in
the browser is a cookie of letters and digits; a name is kept as a short code, never as itself.

**Keeping a choice over a refresh.** One line per choice, right after `inject_css`, on every run: `keep_view(name, key,
options, default)` for a choice held in a session key; `keep_pick(name, key, options, default)` for a select box, which then
takes no `index` and gets its choice back after a mode that did not show it; `keep_columns` and `kept_columns` for a model
made of the sheet's columns, kept as short codes and used only if the sheet still has them all; `keep_day(name, key, today, first, default)` for a date input, which then takes no
value of its own. The browser is read once, when the session starts, because the cookie a session sees is the one it
opened with: read later, it brings back what "Start over" has just cleared. **A date lasts only until the day it was
chosen on ends.** Kept longer, the app opens tomorrow on an old day that looks like today's reading. A date that shows in
one mode only needs its mode kept as well. Say `min_value`: without a value of its own the input's floor is Streamlit's.
Prove it in a browser: change it, load the page again, run, and read the control. Check first what an app keeps already:
Tattva's target is in its address. Nishkarsh reads one market. Sanket's mode is left out on purpose (it opens on the
Signal Screen, the owner's choice).

**Today is India's date.** A hosted server may run on UTC, whose date is yesterday's until 05:30 IST: `date.today()` and
`datetime.now().date()` are not used for a date the reader sees or a session is looked up by. Use the app's `today_ist()`
(Pragyam `clock.py`, Vaaydo `vaaydo/clock.py`) or its own `IST`. Test it with a clock set to 18:45 UTC.

## 18. Clear Sight: colour, type and heads

Built in Arthagati 2.20.0 from the research on contrast, polarity, ageing eyes, colour deficiency and reading, then
corrected against what the owner saw on an iPad. Take the code from Arthagati: `ui/theme.css` (tokens, "TWO BANDS", the panel
row, the tape), `ui/theme.py` (`LIGHT_TOKENS`, chart sizes), `ui/components.py` (`render_top_bar`, `render_panel_header`,
`_phrases`, the table's sizes) and `tests/test_sight.py`, which holds the rules. Carry it whole: half of it looks like drift.

**Colour**

| | Paper | Slate |
|---|---|---|
| Canvas · card · band · raised | `#EBEEF1` · `#FFFFFF` · `#F3F5F8` · `#E2E7EE` | `#0D1015` · `#1C2025` · `#262B32` · `#30363E` |
| Ink · second · third (labels) | `#141920` · `#2C3643` · `#444E5B` | `#E1E7F0` · `#C6CEDB` · `#B0B9C6` |
| Gain/long · loss/short · caution | `#07594A` · `#8A1F3B` · `#664A00` | `#5CDDBB` · `#F4A39C` · `#F0C766` |
| Accent (also "system") · solid fill | `#114C8C` · `#114C8C` | `#9DBDF9` · `#2C52A8` |
| Spare chart line (violet) | `#4F35A0` | `#BDB2EE` |
| Line · strong · faint | ink `15,23,42` at .18 · .28 · .08 | white at .14 · .24 · .07 |

- Neither black nor pure white is the page: Slate's ink stops at `#E1E7F0`, because white on black glares, and Paper's canvas
  is a soft grey with white cards on it.
- **Text is 7:1 or better** on the canvas, the card and the band, in both themes. White on a filled button is 7:1 too, so
  Slate's button is the deep `--accent-solid`, not the light accent.
- **A card stands off the canvas** by at least 1.15:1, and has a hairline as well.
- **Four meanings, one colour each**: gain, loss, caution, accent. Three greys. Section icons are grey. A plain count
  ("Keep 14") is neutral. Violet is only a spare chart line. Colour is never the only sign: an arrow, a word or a position says it too.
- Tints are 0.07, edges .34 (Slate) and .32 (Paper). A message box lays its tint on the card's colour, not on the canvas. A
  tint of 0.10 went olive on Slate.
- A device set to more contrast (`prefers-contrast: more`) gets full ink and strong lines.

**Type**
- Sizes: **12, 14, 16, 18, 20, 24 and 32px. Nothing is under 12px**, chart text included (ticks, titles and legend 12, hover
  14). Section text is 16px on a 1.5 line, at most 58 characters wide; notes at most 76.
- Tables: 12px headings, 14px cells, a 33px row. A table longer than its frame ends half-way down a row, which shows that
  there is more. More than ten columns: 8px at the sides of a cell.
- A menu shows its options whole, wider than its box if they need it (`stSelectboxVirtualDropdown`).
- **A line of phrases breaks at its dots.** "NIFTY 50 · 1Y · OU PATH 41 SESSIONS" is made by `_phrases`: each phrase stays
  whole while it fits, and the dot stays on the line it ends.

**The main header: two bands, and a place for every part.** It was one wrapping line, so on a tablet or phone each part
fell wherever the room ran out, its divider with it.
- **The top band** says what this is, its value and change, and its status, always in the right corner.
- **The lower band** is the facts: two to six pairs, each in its own cell, label over value, all left-aligned, the date last. A fact
  with nothing to say takes no cell.
- One line only when both bands fit whole. Otherwise two bands with the facts in one row; when narrow, two to a row (six: three, then two),
  and with an odd number the first takes the row. On a phone: name and status, the value under them, then the facts.
- Widths are the header's own (`@container`), so an open rail counts. A divider is only ever between two cells: every cell
  draws its top and left line and the bar clips the outer ones.
- The app's name leaves first, as the rail has it. A long name takes a second line and is never cut. A status too long to
  stand beside the name takes its own line under it, at the left.
- Each app chooses its facts; none of them changes the layout.

**A panel's head: words left, status in the right corner, control beside or below.**
- The status never leaves the first line's right corner; the words wrap beside it. If they would get less than 9rem, the
  status goes under them **at the left**. It is never alone at the right between the words and the control.
- A window control stands beside the words only when all of it fits on one line. Otherwise it has the whole next line, its
  segments sharing the width. Never natural size on a line of its own.
- How: the words take `flex: 999 1 auto` and the control `flex: 1 1 auto` in a wrapping row.

**One ring, one line**
- **Focus is shown once.** A field's box takes the accent border; what is inside it draws nothing. The hidden typing field in
  a multiple-choice list drew a small blue pill beside the values, and a slider's handle had a halo inside its ring.
- **Two hairlines are never 1px apart.** The band above owns the line; what follows draws none (the rail's brand and its page list).

**The page list** (Samhita's, settled in Tattva 3.19.0 on 27 Dec 2026; `rail.js` measures all of it)
- **A page's row is as wide as what stands under it.** It was set in 8px and lined up with nothing. Its groups' titles begin where the
  app's name does.
- **The open page is told three ways:** a soft ground, a blue icon and name (86% accent, the rest ink: 7.8:1 on Paper, 8.1:1 on Slate), and 600
  against 500. Never by colour alone: with every name at 600, as Samhita had, only colour told it. No bar at the edge.
- Rows are 34px with a mouse and 44px under a finger; Samhita's, a list of seven, 38px. Tattva's long menu has 32px at laptop height, taken from the
  gaps between rows and not from the page. **Look for unused gaps before making a menu longer.**
- Seven pages need a line between the groups; more need titles.
- **A page's name is painted in two or three places**, and the last wins: the list's own rule, Paper's in `LIGHT_TOKENS` (`theme.py`; in Pragyam, further
  down `theme.css`), and an app's own at the end of the file. The icon turned blue and the name stayed black, on Paper only. Measure the
  letters, in both appearances.
- **What Streamlit draws itself comes from the dark theme.** The line under the list could not be seen on Paper.

**What the carry to ten apps taught**
- **Two chart lines became the same blue**: the palette's "cyan" and the accent are one colour now. A chart that drew both
  gives one of them violet, slate or the ink. Look for it in every chart with more than one line.
- **Words on a coloured tile or cell** were white or ink on a hue that is now light or dark the other way. A heatmap's scale
  is a tint of the hue on the card (`text_scale`: at most .30 in Slate, .45 in Paper; an HTML table's cell 5 to 25%) with ink
  on it. A solid tile's words are the card's colour.
- **Tints of 0.07, never 0.08**: body text on an amber box measured 6.95:1 in Slate.
- **The rail's tagline wraps at any word.** Kept whole, its phrases took three lines and the 64px band cut the name.
- A table's frame is as tall as its iframe (`{iframe_h}`), not as its limit, or the half row at the foot is cut away.
- A toolbar gives up words before it gives up its line (the Terminal's Settings keeps its icon on an upright tablet).

**What the second go taught**
- **σ in capitals is Σ, which means a sum.** Headings, card labels and table heads are uppercase, so each runs its escaped text
  through `_own_case`, and a Greek letter keeps its case.
- **A line's name is never on the line.** On a phone the series ran through "Target", "Your cost" and "Bear". Name a dashed
  line in the panel's head or the legend, or in a margin kept for it at the right.
- **Plotly shrinks a bar's own label until it fits** (5px on a grouped bar). Label the pair once, with a text trace. A value
  beside a short bar goes past any reference line, not under it.
- **Labels need a phone's room.** Bars drawn both ways keep .6 or more of the span free for their figures. A dot with its
  figure above needs 42px a row. A scatter names its heaviest points first, and only where there is room.
- **Short column heads over a grid are annotations above the plot.** As tick labels, Plotly drops every other one on a phone,
  `dtick=1` or not. Twelve months turn upright.
- **A separator never starts a line, and a sign never ends one.** Running text goes through `_glue`: a no-break space before
  each " · ", a word joiner between a sign and "₹". The footer does the same by hand.
- **A table's first column is under half a phone**, so it can stay put. A former name or a remark gets a column of its own.
- **A chart row whose name can take two lines is 36px or more.**
- **Run closes the rail on a phone.** Under 768px the open rail covers the page. `_POPOVER_GUARD_JS` (one text in all) closes it
  when the rail's primary button is pressed, keeps Back to one press, and names the file input. Check by tapping, with the rail open.
- **A heading function may change letters too.** `_prettify_header` capitalised σ into Σ before the CSS did. Read the page's own
  headings, not only the helper's.
- **A figure fits its card.** `_figure()` writes the length of a value's longest word on its `h2`; the row takes the longest of
  its cards and sets every value at the size where that fits (never under 12px). Sweep at 1280 with five cards and at 360: the
  widths between the family's usual ones are where a digit fell to a second line (`value-broken`).
- **A button group that fills its row** needs its `[role=radiogroup]::after` hidden: Streamlit's takes all the spare room, as a tenth
  column in a grid or by squeezing the buttons in a flex row.
- **A heatmap's scale lies along the top**, not beside it, where it took a third of a phone's plot.
- **A table one or two rows over its limit is shown whole.** A scroll for one hidden row hides it from most readers.
- **No blank cell, and no sign on a zero.** An empty string prints "—". "+0.0%" and "−0.0" are 0.0, uncoloured. A count of
  nought is dim, not red or green.
- **What the table is sorted by, or the reason a row is in it, is in sight at 390px**: next to the name, before the codes.
- **Two series never look alike**, and the words name the colour shown ("red", not a token's name).
- **Rows of evidence share their columns** (subgrid from 1101px), on a phone too (`.analog-stat-row` is a grid at 1100px and less).
- **A panel that is only its foot** needs its header's −16px margin removed, or the band is drawn over the header's rule.
- **An empty state inside a panel has no frame of its own.** The panel is its frame.
- **A table beside its explanation is for a desktop.** At 1100px and less it takes the whole width.
- A title beside a pill wraps (`flex-wrap`), so neither is squeezed to one word a line.

**From Samhita (its ledger has its own table, forms and history)**
- **What needs the reader is amber**, never red: red is a loss. Tone 2 in `ledger_table`, `--caution` elsewhere.
- **A sentence about a row takes the row's whole width on a phone**, as a line under it. In the name's column it ran to seven.
- **A component does not redraw when it is sent the same again.** Streamlit sends its arguments whenever the frame's height
  changes; drawn afresh, a menu shut as it opened. Compare the arguments with the last ones first.
- **One value, one source.** A share without a symbol was priced on past days and not today; the gap was shown as a return.
  Whatever is held at cost today is at cost on every day beside it.
- **An app that keeps its own steps** for Back sets `window.__ownHistory`; the family's guard then leaves its history alone.
- **Text in markdown:** escape a hyphen only at the start of the text, and put U+2060 before an "@", or a file's name shows a
  backslash and an address becomes a link that takes the first press.
- **A right is said as it is.** Go through every kind of user, the one with no rights too: advice they cannot follow is wrong.
- **What is written into a saved mark is never reworded** (a dismissed item's key). Change how it is shown instead.
- **A name from a file is shown as the file has it.** `capitalize()` made "B/s" of "B/S".
- **A bar that fills** (`st.progress`) keeps Streamlit's dark track on Paper: style it.
- **Charts group as India does.** `PLOTLY_CONFIG` has `locale="en-IN"` with grouping 3, 2, 2, so every axis and hover writes
  1,30,485. Plotly's own is 130,485. A chart drawn without that config, like the Terminal's one, does not have it.
- **Lines of one name are told apart on a phone**, where one column is left beside the name: its day, portfolio or quantity
  under it. And each line opens by its own key: keyed by the share, all five opened at once.
- **A share of a return is in points (pp)**, in the heading, on the bars and in the hover alike.
- **A chosen chip shows its whole name** where there is room; it comes with a limit of 128px.
- **A choice's longest words fit at 844 and 1280px, with the rail open.** Wrap the row, or shorten the words.
- **Streamlit 1.51 has no row round a rail label.** Its −16px laid the label over its control; 1.52 hides the same fault.
- **A more particular rule wins over a later one.** The accent bar was taken off message boxes, and four kinds of
  `st.error` kept theirs. After removing a thing, look at each of its kinds in the running app.

**Movement and touch**
- The tape can be stopped, by touch, mouse and keyboard (a `<details>` button, no script). Its second copy is
  `aria-hidden`. It does not run under reduced motion. Hovering pauses it only where there is a real pointer.
- On a touch screen the chart's buttons are always shown, in a row of their own above the plot, 44px tall
  (`.js-plotly-plot` needs `overflow: visible`, or they are there but unseen).
- On a phone the window control's segments share the full width.
- Cards: five as three and two between 641 and 1280px. On a phone two to a row, the first across both when odd; one to a row at 350px or less.

**Words:** `24 Dec 2026` in sentences, cards and heads; `2026-12-24` in tables only.

**The Terminal's candles keep TradingView's colours** (§12), and message boxes still have no accent bar (§15).

## 19. Under a finger

The owner reads these apps on an iPad and a phone. All of these passed on a desktop, and most also in a browser made to look like
a tablet. `scripts/touch.js` presses, swipes and taps with real touch events, and fails on each.

- **A finger moved over a chart moves the page.** Plotly takes it for a zoom and the page stands still, so on a phone, where a chart
  fills the screen, a reader is stuck. Two cures work:
  - Samhita's, `_CALM` in `views/frame.py`: a touch never reaches the chart's drag layer. A mouse zooms as before.
  - Nivesa's, `dragmode=False` in `render_chart_panel` and `showAxisDragHandles=False`: zooming needs the toolbar on a computer too.
  - The Terminal's chart: up and down moves the page, sideways moves the chart.
  - The owner chose Samhita's for the family: `_TOUCH_GUARD_JS` in `ui/theme.py`, the same in ten members. Zoom or Pan pressed in a chart's
    toolbar gives that chart to the finger, and pressed again gives the page back.
- **A tap on a chart shows its figures until the next touch.** The cure above takes them away: the browser says the mouse has left as the
  finger lifts. So the two go together, always. The `mouseout` that follows a touch is held back (Nivesa's `tapped`, Samhita's `held`). With
  that half removed, five taps in a row showed nothing. The hint of a (?) is held the same way.
- **Every field is 16px under a finger** (`@media (pointer: coarse)`, inside `@layer family-inputs`), the sign-in's and a table's search too, and a menu's
  hidden `input`; its shown value stays 14px, or it takes two lines in the rail. Measure the `input` itself: an older rule can win. Under that,
  Safari on an iPhone or iPad enlarges the whole page and leaves it so. A mouse keeps 14px.
- **The chosen one stays chosen.** `st.segmented_control` gives None when its lit segment is pressed again, and then nothing is marked. Put
  the value back in `on_change` with `theme.one_stays(key, start)`, and give the control **no `default`**: with both, Streamlit prints a
  developer's yellow warning on the page, once after each start, so it is easily missed. Hiding presses on it by CSS works for a mouse and not the keyboard.
- **What opens and shuts the rail:** the opener is 44px, and stands on a bar of its own ground, not over what is scrolled beneath it (Samhita
  4.8.9). The close button is there without a mouse (`visibility: visible` when coarse):
  Streamlit hides it until one passes over. Choosing a page closes the rail under 768px, on a small iPad as well, which calls itself a Mac.
- **Hover only where there is hover** (`@media (hover: hover)`), in a component above all: a finger leaves its mark on what it touched, and
  an iPhone may spend the first tap on the hover. A press shows with `:active`.
- **Two quick taps are two presses:** `touch-action: manipulation`. A pinch still enlarges. The whole row of a heading opens it.
- **The right keys come up:** `inputMode=decimal` for a quantity, price or amount; no capital in an email box.
- **Nothing lies over a control.** Streamlit's "Press Enter to submit form" lay over the eye that shows a password; the host's own Share and
  GitHub buttons, which only the owner sees, over the page's buttons; a hint left open, over *Add*.
- On a tablet a message's title stands over its words, not beside them (at 1100px and less).
- **Say what was not proven.** Only a device shows whether Safari enlarges a page or an iPhone withholds a tap.

## 20. Whole tasks

Samhita was rebuilt around these, and the Terminal, Pragyam, Swing and Tattva reached most of them alone. The full account is in
`docs/EXPERIENCE.md` (Samhita), `docs/VISION.md` (Terminal, Pragyam, Swing) and `docs/EXPERIENCE_2026_12.md` (Tattva).

**How to work on a page's design:** write down who comes and for what, how often, and what each thing takes now, in seconds and presses.
Set a target, build, then measure the same steps again on the same machine. A change that serves none of the aims is not made. List what was
not done, and why.

- **One question, one place. One figure, one place.** Two pages that answer one question become one. Ten became seven.
- **Act on the thing itself:** open the row, or its ⋮. No button that then asks *which one?*
- **A name is a door.** A share's name opens the share wherever it stands. Picking something opens it: one act, not two.
- **One main button on a page.** Deleting is never it.
- **A problem is told where it is cured**, costliest first, with what it costs to leave it and a button that opens the form filled in. Elsewhere
  it is one quiet line, and only where it changes the figure shown. A count of what waits is of what *this* reader can settle.
- **Every task has an end.** It says what was done and offers *Undo*, which puts back everything it touched and refuses if any of it has
  changed since. What cannot be undone asks first, and says what goes with it.
- **An address is a place.** Page, thing, tab and period stand in it. Back goes back in one press; an old address leads to the new place.
- **Only what you may do:** someone who may only read sees no Add, no Update and no ⋮ that would refuse them.
- **Say which kind of return**, beside the figure, each time: XIRR, over the period, or today's holdings carried back.
- **Buttons are verbs with their object:** *Import 312 transactions*, not *Submit*. One word for one thing, on the page and on paper.
- **What the figures leave out is one quiet line under them, with its cure**, not coloured boxes above.
- **Never ask for what the app can find.** Prices, symbols and cash waiting come from the record; a form asks only for the rest.
- A form closed without saving leaves nothing in the next one opened. A blank price is asked for, never saved as ₹0.
- A form that begins with a date does not open with its calendar over the other fields.
- **Long work says it is under way, and that it is ready:** "Making the PDF", then "Save the PDF".
- **What leaves the app carries its settings and caveats**, and text a spreadsheet would run as a formula goes out as plain text.
- **Taking out is work too.** The pass that only removed (a scan of several minutes, a second table, three repair forms) was the clearest.
- **A change of method is not the market's move.** After one, a board does not show the difference as a change (Tattva, `VALUATION_SINCE`).

## 21. Figures from the market

Each was a wrong figure on a page. Before trusting a new source, work the same number out again with separate code, against the exchange's file.

- **NSE's "previous close" is not adjusted** for a split or bonus (1,164 of 1,164 such days). Take the factor from its daily file of corporate
  actions, or Reliance's bonus reads as −49.8% in a day.
- **A split changes the ISIN.** Join the two, or one company becomes two, each with half a history.
- **A demerger is not a loss.** Yahoo often leaves it unadjusted: a move over 40% in a day is checked before it is counted.
- **The last trade is not the close.** Before the exchange's file is out, a price is provisional and says so. Afterwards the official close is used
  everywhere: 36 of 40 shares differed, by up to 0.7%.
- **NSE trades on some weekends** (Budget days, Muhurat, drills), and its holidays move. Ask for those days. The list keeps itself current from
  NSE's circular (Vaaydo's `scripts/panchang.py`, Nishkarsh).
- **A failed download is not a holiday, an empty day or a zero.** Never keep a failure in a cache; ask again. A file is checked before it
  takes the good one's place, and one slow source has a time limit of its own, so it cannot cost the whole run.
- **A day still being published is not a day.** Yahoo had 308 of 499 stocks: hold back a last session with under 90% of its names. Leave out
  today's unfinished bar, or say the session is open.
- **A series that has stopped is refused**, after about ten sessions, with the date of its last figure. A price carried forward for 96 sessions was read
  every night.
- **Each thing is valued on its own last price**, and all that stands beside a reading is of the reading's date.
- **Yahoo's own faults:** bars at a tenth or a hundredth of the price, repeated bars on holidays, days dropped from NSE's funds, funds called companies.
- **Oil settled below zero once.** A change to or from a price at or under zero is not a percentage.
- A prefix names an exchange: `LSE:VOD` opens London's listing or says it is not known, never New York's.
- **Days, not averages:** interest, holding periods and yields count real calendar and coupon days. A year is not 365 days for tax.
- **No look-ahead:** a past date shows only what was known that evening. The protocol of a study is written down before its numbers.
- **A formula is checked against an answer that is known:** a closed form, a simulation, or shuffled data with nothing in it to find. Tattva's edge
  between factor and noise used half the true sample size and stood a third too high; on shuffled returns it now lands where noise ends.
- **An entry is made at a close that comes after everything it uses.** Markets shut at different hours: a panel's row holds news the target only meets
  at its next close. Dated one session further back, Nifty's reversion went from t 2.25 to −0.42.
- **Nothing is valued against itself or its copy.** GLD was valued against gold futures, VOO against the S&P's sectors. Find copies from the prices
  (Tattva's `find_copies`: five-session moves with a rank correlation of 0.95 or more), not from a list of names.
- **Features are put on one scale before a distance is taken.** Breadth runs to ±100 and volatility to 0.005: volatility never decided a match.
- **What is graded is what is shown.** The test of Precedent could use days the live page leaves out. And ten overlapping outcomes are not ten.
- **A fix is made because the formula was wrong**, not for what it does to the results, which are reported as they come out, worse ones too.
- **When the data is put right, run every published figure again**, in the app, README and guide together, and say what changed.

## 22. Signing in

Samhita, Nivesa (4.9.0) and the Terminal (1.24.0) have it. Take the code from Nivesa's or the Terminal's `ui/auth.py`: one password. Samhita has people.

- **A screen of its own:** the name, the field, *Keep me signed in*, one button. No rail, no header, no tour of the app: a phone keeps the rail shut, so a
  form in it could not be found. The sweep's `form-outside-panel` there is expected.
- **Nothing of the data is loaded, looked up or named before it.** A link to one page still opens that page after it.
- The password is in the app's secrets, or a variable, never in the repository. With none set the app opens as before **and says so on the page**.
- Compared in constant time. After three wrong tries each further one waits longer, counted for the server and not for the browser tab.
- The cookie is an end date and its signature, never the password. A new password ends them all; *Sign out* ends this one.
- **Every sign-in leaves a cookie**, or a refresh, a lost connection or an update of the app asks for the password again. *Keep me signed in*: 30 days.
  Not ticked: a cookie without an age, gone when the browser is closed, whose token lasts half a day from the last use (renewed after half an hour of
  use). The help text says so.
- **Only a page's script can write a cookie here**, so:
  - the script stays on the page for a minute: one the next drawing took away at once was not always run. After that its place is kept (`st.empty()`
    in the same container), or everything below moves by one and is drawn twice for a moment;
  - on return, a 30-day cookie is written again **to the same day**: Safari drops after a week what a script wrote;
  - a renewal is written only over the app's own cookie that ends no later. A tab left open then neither undoes a sign-out in another tab nor cuts
    a longer stay short. A sign-in and a sign-out write whatever stands there.
- After *Sign out* the cookie the page's connection opened with no longer counts, though Streamlit still shows it.
- Time zones do not come into it: the end is counted in seconds since 1970, the same everywhere.
- `tests/test_sign_in_cookie.py` (the same in Nivesa and the Terminal) holds these. Samhita's cookie also names the user, in `views/gate.py`.
- **Look at the page after signing out** on a phone: the Terminal's dock and search stayed, and Samhita's rail covered the form.

## 23. The log

What the terminal (on Streamlit Cloud, *Manage app*) shows: who reads it wants to know what was used, what was slow, and what failed.
Take `logger_config.py`, `ui/usage.py` and `tests/test_log.py` from Tattva. They are one file in every app, but for the line that imports the console.

- **One line for each thing done:** IST time, session, page, event, result, how long, then facts as `name value`, parted by `·`.
  - Events: `session page view run source save export sign-in error`.
  - Results: `ok start reset live cached archive stale skipped refused failed`.
  - No other words: the line can then be searched and counted. "Refresh" is `session reset`, not an event of its own.
- **Never once per rerun.** Streamlit runs the script on every click. A page is said when it opens, a view when it changes, and what can only be
  asked on every run goes with `once=`.
- **Every source, save and failure has its line**, a failure with `why=` and `instead=` (what the app did then: the last copy, a blank panel). A bare
  `except: pass` round a source is a finding. A `live` source, an `archive` and a `stale` one are different results.
- **Streamlit's own check is not a visitor.** Every five minutes Streamlit Cloud seems to run the app by itself, with no browser (`server.scriptHealthCheckEnabled`,
  `/_stcore/script-health-check`). Each check is a new session, so Nivesa's log filled with 576 lines a day of nobody. `usage.begin()` tells it by its missing
  browser: session `self`, no run trace, said once and again only when its answer changes. `test_log.py` runs the real check.
  It also means that what an app does when it opens, it does all day: keep that cached.
- **Nothing private.** No amount, holding, account, client, email, password, token, link, file name a person chose, or text typed that the app did
  not recognise. Count them instead ("3 not priced"). An error's own words can carry them: when what was typed is refused, the log says only
  "what was entered". yfinance names each symbol it fails on, so Swing and Samhita switch its logger off. Key names in a private store may be secrets too.
- **The session is four random characters**, new for each tab. It ties a visit's lines together and names nobody.
- **The calls:** `usage.begin()` and `usage.view(theme=…)` after the banner; `with usage.drawing(title):` round each page; `usage.broken(name, e)` where
  a panel's failure is caught; `usage.event(…)` for the rest. After `st.stop()` or outside a run the session cannot be asked: hold what is needed first.
- **A download that must not redraw the page** (`on_click="ignore"`): `st.download_button(…, usage.file("ledger as CSV", make), …)`. It is built and said
  when pressed (Streamlit 1.52; Samhita and Swing are on 1.51 and use `on_click=`).
- **Read it.** After an audit's walk, read the whole log: a page that failed quietly, a source asked for on every click, a name that should not be
  there. The tests check the form, not whether a line is missing.

## 24. Updated while it is open

A push to main changes the files under a running app. Streamlit then unloads every module of ours, once for each file and open page, also while one
is half read. Pages failed with `KeyError: 'core'`: 8 of 36 loads in Tattva while its files were being changed, none of 35 with both cures. Where its
file watcher is off, the page's script is new and all behind it is old.

- **`boot.py`** (one file in every app but Samhita, beside the entry script, with `tests/test_boot.py`). The entry script imports everything of ours in one block:
  `for attempt in boot.attempts():` / `with attempt:`. It reads changed code all at once, one page at a time, and again if the ground moved.
- **`folderWatchBlacklist = ["**"]`** under `[server]` in `.streamlit/config.toml`: Streamlit leaves our modules alone. An import inside a function
  is not covered by the block, so both are needed.
- One step only. Vyāpti and Aarambh still had an older one of their own (`import_project`) in front of it, outside its lock, and the two unloaded each
  other's modules: 12 of 241 loads failed, and none of 164 once it was gone. A folder without an `__init__.py` holds on to its old modules too: `boot.py`
  drops it as well (the Terminal's `ui/` gave back the old version).
- **What must outlive an update is held by `boot.kept(name, make)`**: a lock, a count of wrong passwords, a save that waits to be sent. Plain things only:
  an object of a class of ours goes on running the old code. Nivesa's replica keeps its state so; forgotten, it would load the stored ledger over
  changes not saved yet.
- **Caches are keyed by the code that made them** where its shape may change; prices are the exchange's, whichever code read them.
- Samhita has its own (`_BOOT` in `samhita.py`): it hands over what waits, closes the old record, and refuses a later save there with a message. Leave it.
- `node scripts/update.js <app dir> <entry> <port> <python>` shows both, in a copy it makes: pages that load while files change, and the new version on the
  next load.
- A change to `boot.py` alone, to `config.toml` or to the packages needs a reboot of the app.

## 25. What the page says

Nivesa's six releases of 28 Dec 2026 (4.13.0 to 4.13.7) read every message, help text, heading, card and chart label against the code behind it. Dozens
said something that was not so. The figures were right; the words over them were wrong. Take the code from Nivesa: `ui/notices.py`, `ui/pages/_forms.py`
(`done_strip`, `too_few`, `render_terms(note=…)`), `render_empty_state(go=…)`.

**First: is it true?** No script can tell. For every label, find the line that makes the figure and ask:
- **What does it count?** "Calls and puts in 30 days" also counted options months away whose notice was near. "Changes logged" stopped at the 300 its
  table shows: a count comes from everything, and a table cut short says "newest 300 of 812".
- **Is it that kind of thing?** Interest worked out was called "Received"; interest in rupees was headed "Coupon", a rate everywhere else; one bond's own
  coupon was "average".
- **Of what?** An axis says "principal (₹ lakh)", not "₹ lakh". Shares of cost and shares of face are named apart. A price says per unit or per 100.
- **Is part of it left out?** This month's bar counts only what is still to come, and says so.
- **Does the control do what its help says, on this page?** The window control said that it changes every table: on Cashflows it changes the chart alone.
  A help text in a shared component says only what is so on every page; the page gives the rest.
- **Does an example in a help text work?** It named a table that does not exist, and its sample changed nothing. A test types them in.

**One thing, one name**, on the card, in the heading, the help, the chart and the downloaded file. A file has the headings of its table, never the
database's names, and says which clock its times are on.

**Whole words.** No Acct, WA, CF, Avg, Top-5, 12M, ≠. Codes stay in the code: "0-3M" is read as "0–3 months". An abbreviation can mean something else to who
reads it: "YTC" was yield to cost, and is yield to call to everybody else. What the market itself writes short stays (ISIN, TDS, NAV, RSI).

**A refusal**
- The title says what did not happen, by its own verb: *Not saved, Not deleted, Not filled, Not read, Not picked*. The line under it does not repeat it.
- The line gives the reader's own case and the limit: "This account holds 5 bonds of the issue, so 10 cannot be sold", not "Insufficient units. Available: 5". For none,
  a sentence of its own, not a count of zero.
- It names the field as the form does ("“Family floor” (13) is above “Family cushion” (12)"), never by its key.
- **A program's error is not a message.** Say that nothing was changed and what to do; its own words go to the log, or in brackets at the end.
- Where something else was saved in the same press, the page is drawn again: queue the refusal, or it is gone before it is read.

**What was done** is said in full: the thing, the account, the date and the amount, with links to where it can be seen. No exclamation marks.

**A help text** is one or two sentences that end with a full stop: what to enter and where to find it (*on the contract note*), then what it changes. It says so
when nothing uses the figure, and what an empty field does. No words of the trade or of the program where plain ones exist. What a reader
would have to guess needs one; a plain name or note does not.

**A page is named one way**, "Records · Edit Security", with no arrow. Headings have no full stop. An empty page's box does not repeat its heading.

**No line is loose.** Every note, link, count and refusal stands in the box it is about; none lies on the bare page:
- a list with nothing in it says so in a box; an empty page's links are inside its box;
- what was just saved, with its links, is one strip; a refusal stands inside the panel of its form, not under it;
- what else there is to know of a table is in its foot; what a refresh found is in the box of its button.
The one exception is the line under a page's title, which is the answer (§14).

**How to do the pass:** one kind of text at a time, in this order, each its own release: loose lines, messages, help, headings (with the files), cards, charts.
- `python scripts/words.py <app>` finds what a script can; `--say` lists every text with its place, to read beside the code. It reads what goes through the
  shared helpers, not HTML written by hand: look at the count of texts it read.
- `sweep.js` reports `loose-line`. Old Nivesa had 6 on its 23 pages, now none.
- Then keep it: Nivesa's `tests/test_wording_4_13_2.py`, `test_loose_lines_4_13_1.py`, `test_help_4_13_4.py`, `test_headings_4_13_5.py`, `test_cards_4_13_6.py` and
  `test_charts_4_13_7.py` read the code, and each is shown a planted fault first.
- When a help text or a label changes, search the guide, the README and the tests for the old words. An edit of the stylesheet for one note lost the rules
  beside it: look at the whole diff.
- **Look at the running page after it, too.** Tattva's pass (3.22.0, all in one release, `tests/test_wording.py`) found these only there: a new footer that
  named a range of look-backs the target does not have; bars renamed from "+10d" to "10", which Plotly then drew on a scale of numbers (set
  `type="category"`); σ in a hand-written table heading printed as Σ, a sum, by the capitals (`_own_case`); a table of every target headed with one
  target's name by the shared panel; a card and a chart that shared a name and showed two figures.
- **Draw what your server cannot reach** (a kept record, an empty state, a failure) on a scratch page from made-up data. Give it the app's theme keys.
- A note that says what a colour means is a claim about code: test the colour at each side of the limit, and with nothing measured.
- **Read a sentence built from today's figures on every past session, not on today's.** Vyāpti (3.17.0) wrote "Custom Breadth is above Relative
  Breadth" from a direction that flips only past a small gap: true on the day it was looked at, untrue on one session in ten. "The ratio is
  positive" was really its 3-session average: untrue of the ratio on one in three. Replay the history in a test and hold each sentence to the
  figures (`test_the_reading_is_true_of_every_session`). Words at risk: is above, is positive, still, a turn would be.
- "What would change it" must start from where things are: check it does not name something that has already happened.
- **Nothing measured is not nil.** Swing (2.8.0) said that holdings with no price "did not move", headed Friday's move "Today" on a Sunday, printed the
  average of no losses as 0.0%, and read "nan%" in a closed box. Ask of each figure what it shows with one row, with no price, on a holiday and on the
  shortest window; a test that draws every page on such books (`test_every_page_is_drawn_to_its_last_box`) also finds a name used twice.
- **One figure, one limit.** The same share was amber above 50% on one tab and green up to 60% on the next. Hold the limit in one constant.
- **A figure under two names, or two under one, is a finding**: Win Rate was days on one page and holdings on another; Div Ratio was Effective N again.
- **Walk every kind of market the app offers.** A list with no index of its own was told what "the index" usually did.
- **A name for a level can read as advice.** Arthagati (2.26.0) called columns Keep, Useful and Weak for how closely each follows PE, which says nothing of
  whether it works: Close, Partial, Slight. "+60D" was sessions and read as days: write "60 sessions".
- **A notice and a badge on one thing count one way.** One counted calendar days and the other trading sessions, so they could disagree on the same screen.
- **A figure judged against a limit shows the decimals that decide it.** p 0.049 printed as 0.05, the limit itself.
- **A control moved into a panel needs `panel("form-…")` with `st.container(key="formbody-…")` inside**, or it touches the frame and its note lies over it.
- **Sentences in a table are cut on a phone.** A list of rules is a card that wraps, not two columns of text.
- **A named cause must lean the way of its effect.** Nishkarsh (2.11.0) named the largest pillar as the driver of a bearish read on days when that pillar
  leaned up, and said pillars all on one side "cancel out". Pick the cause only among those on the read's side, and replay the sentence over every session.
- **A page may only claim what the code wires.** A factor was said to temper the read; it entered another series. Follow each named setting to where it is used.
- **"Full history" over a panel of the latest date is false.** The words in a panel's heading are claims too: pass no span when the units give one.
- **A record keeps names and scales a reader has.** Columns NKO, zA and C, and log changes that print as 0.00 in every row, are the program's, not the page's.
- **Nothing asked is not working.** A source served from a saved copy read "Working, 0 requests answered". With no evidence, show a dash and say so.
- **The word, its colour and its card read one constant.** Three cut-offs for "no lean" let a neutral word stand in red.
- **A signal to sell is not "beaten" by a fall.** Aarambh (4.7.0) said a SELL that works had "reliably beaten" holding the index. Word a record for the side
  it is about: better, worse, or the opposite of what the signal says.
- **Near a line, print the decimals that show the side.** −19.7 (HOLD) and −20.3 (BUY) both read "−20". One helper takes the limits; every place that prints
  the figure uses it: card, bar, table, hover.
- **A clearer heading can push the last column off the table.** Measure the table again after renaming; the verdict was the column that went.
- **A week that is still open has no end yet.** A weekly bin is labelled by its Friday: name the latest session instead.
- **A replay starts where the reading does.** Warm-up rows have no reading, and fail a sentence no reader can see.
- **A month belongs to the year it was held, not the year it was ranked in.** Sanket (12.9.0) said "10 of 11 years" of a ten-year test: the December ranking,
  held in January, made an extra year. Held, the count was 8 of 10. If a count of years does not fit its own label, look at the date it is grouped by.
- **A figure typed into a sentence goes stale, or was never true.** "2024 and 2025 were level with the market" stood beside a table of the record. Read both
  from the record, and test that the text and the table say the same.
- **Say the price a record assumes.** The page said "entry at the next open"; every study bought at the next close. Follow the words to the line that measures.
- **A code word in a saved result may stay; the page translates it.** Verdict codes sit in caches and tests: keep them, and map each to a page name, with a
  test that none is missing.
- **"Trailed by −0.4%" says it twice.** After "trailed", "fell" or "behind" the figure has no sign.
- **What the user pastes is made unique before it is counted.** A symbol pasted twice took two of 20 places.
- **A missing input that counts as zero is a reading, not a blank.** Pragyam (14.6.0) scored currencies with 30% of the weight unknown; the zeros pulled the
  score to the middle of the scale, and the middle was named Weak Bear. Say what share had data, beside the name.
- **Count only what carries weight.** "Eight factors" had one at 0%. "Contribution" was the raw score, before its weight.
- **A colour by rank always has a red end.** A note that reads red as a fault is wrong on every good book: say it is a rank.
- **A difference of two percentages is in points.** "Added +1.42%" was 1.42 points.
- **Look for what a removed feature left on a card.** "Chop/Consolidate Mix" named a mix that nothing had used for many versions.
- **Reasons kept for later are messages too.** An error's own text was stored as the reason a style "built no book" and printed in a table's foot.
- **A fixed format in a unified hover is dropped by the shared default,** and its % sign with it: pass the text ready in `customdata`, and read each hover.
- **A warning belongs beside the thing it stops.** Vaaydo (7.12.0) told the reader to buy a stock in the F&O ban: the notice above said no, the
  table of orders did not. Put the exception in the row.
- **When a filter fails, the page's title must change with it.** All stocks were drawn under the filter's name.
- **A shared panel's context is a claim about each panel.** Health and the track record cover every stock, whatever the filter; their heading named the filter.
- **"Tracked" is a promise.** Look for the code that writes the record. With none, say "shown as it would stand today; no result is kept".
- **On a past date, nothing drawn may be later than that date**, health and evidence included; and a figure measured once says when.
- **A verdict in a sentence is read from the saved test**, not typed beside it. "Both pass" was true of one horizon out of two.
- **Missing is not "they disagree", and not red.** Give a reading that was not measured its own word.
- **Codes of a saved test need a name each, with a test that none is without one.** The next test added would print its code.
- **A count that is in two groups is said once.** "30 stay, 30 roll" were the same 30.
- **`title=` is not help on a tablet.** The Terminal (1.27.0) kept every panel's explanation in one: no finger could open it. Use a pop-up that opens on hover,
  focus and tap, and let the panel stop clipping while it is open.
- **A product shown under its result must make that result.** "Risk 100% × trend 62%" stood under 71%, which was held from earlier. Show the sum, and say what is held.
- **A log axis is not a percentage.** 150 log points is +348%. Draw growth of 1 on a log axis (1×, 2×, 5×), with the true percentage in the hover.
- **A ratio on negative equity means nothing.** Return on equity and debt to equity are a dash, with the reason.
- **Boxes stacked in tabs and dialogs need their gap measured.** Streamlit pulls the block after a piece of markdown 16px up.
- **A help icon takes room from the label.** Look again for labels that now wrap.
- **A README that names a Python must run on it.** Samhita (5.6.0) named 3.11 and held five f-strings only 3.12 reads: the app would not have started.
  Compile every file with the oldest named, or run `ruff check --target-version py310 --select E9`.
- **Before the open there is no "today".** From 9:00 to 9:15 IST the exchange tries out prices, and Yahoo gives some as a trade or a daily bar of that day.
  Two of thirty made the page "today · close" and hid the move of the rest. Drop a bar or quote of today until 9:15, in the quotes and in the history alike.
- **Twins share their passes.** Swing's words were right and Samhita's workbook pages, the same code, still had the old. When one of a pair is done, merge it into the other
  (`git merge-file` on the common base), then read what it left undefined.
- **Read an app's own rules before moving a line.** Samhita asks for one quiet line where something changes the figures shown, with its cure beside it. That is not a loose line.
- **Counting from a list: write 1.** "1 lines", "6 lost" of what, "3 differ". Read each count at 0, 1 and 2, and give it its noun.
- **A clean sweep of the wrong address is no sweep.** Renamed tabs sent three pages to their first tab. Compare the address asked for with the one shown.
- **The name over the sidebar is two lines in every app.** The name (16px, 700, 0.1em), then one line of 12px Inter in plain case that never
  breaks: the name's own script, then what the app is. Where the rail is 200px, the script alone. At least 12px clear of the « button,
  whose glyph is centred. One rule, in `ui/theme.css`; no app overrides it. `rail.js` reports a break as `name-over-rail`. The small
  capitals stay for labels: a phrase in them is a third wider and did not fit. Keep a tagline under 30 characters.
- **The band over the page is used.** It is there only while the menu is folded (`_BAND_JS` in `ui/theme.py`, one copy, the same in every app).
  At the top of a page: the page's name alone. Once the summary bar has gone under it: that bar's figure, **a second fact**, the status, and
  a 44px button back to the top. One figure alone was too little (the owner). The app names the fact in `render_top_bar(band={"Yield to cost": ""})`:
  what the reader would scroll back up for (a book: its yield or return; a market read: the read; a run: its orders). One beside a
  figure, two where the bar has none. A long label or value gets a shorter one there. It copies what the bar draws and computes nothing.
  On a phone: the name, and two short lines, figure over fact. A status about the data's age (a warning) takes the fact's line;
  `band_keep=True` where the status is about anything else. Before a run, on a sign-in page and in Samhita's ledger it says nothing.
  `band.js <port>` walks every page at four widths; it does not open a mode picked from a list (Sanket's Ranked Book): open that by hand.
- **The footer rests in one place:** the bottom of the screen on a short page, the end of a long one, 24px clear both ways. The page box
  takes `min-height: 100%` **and** `flex-shrink: 0`; without the second a long page is squeezed and loses the space under its footer.
  `band.js` prints that space as `ends`.
- **A rule put between a selector and its comma-joined rest breaks both.** Pragyam's » was near-white on Paper for that. Never insert after a line
  that ends in a comma.

## 26. Smooth

The owner, 29 Dec 2026: smooth, "no funny or gimmicky transitions but professional institutional feel". So nothing fades, slides or grows. One whole
picture gives way to the next. Shared code: `_HOLD_JS`, `unseen()` and `_lean()` in `ui/theme.py`, and "ONE CUT BETWEEN PAGES" in `ui/theme.css`.

- **A page changes in one cut.** Streamlit wipes the old page before the new one comes: an empty screen, the footer thrown up it, then the parts one by
  one. `_HOLD_JS` keeps the old picture (a view transition with no animation) until the new page fills the screen. After one second it shows what there is,
  but never an empty page; after 2.5 it always lets go. Pressing the open page holds nothing.
- **The menu's mark moves at the press.** That is the answer to the finger; the page follows.
- **It knows a link by its element.** Links that are buttons (Samhita's ledger) are named in it, with the key of the page to wait for. An app or a mode with
  guards of its own must be given the script: the ledger was found without it only by filming it signed in.
- **An appearance press draws the page once.** The choice is stored in the switch's callback, before the run. Stored where the switch is read, near
  the end, it drew the page twice, first in the old colours. The same goes for any control that changes what stands above it.
- **Nothing is washed out while it works.** Streamlit fades what is stale to a third and back. It stays as it is. Work past 600ms is said by one still
  line at the top edge; work of seconds has its progress card.
- **A script's frame is not a part of the page.** `unseen()` lifts it out of the column, or it leaves a gap that comes and goes.
- **Fonts stay in the head** and the tape keeps its place, or both start again at each page.
- **The stylesheet goes without its notes** (`_lean`; near half of it), and `enableWebsocketCompression = true`. Keep the notes in the file: tests and Swing read them.

**`:has()` can make every chart slow.** Plotly measures each label, and the browser re-reads the page for each if a rule makes it. Dear, 15 to 32ms a label:
inside `:has(…)` an `[attribute]`, `*`, `:nth-`, `:first-`, `:last-`, `:only-`, `:empty`, `+` or `~`; and any `:has()` on `stMainBlockContainer`. Free: classes, tags,
`>`, `:not(.class)`, `:checked`. Streamlit's elements carry their names as classes too (`.stColumn`, `.stButton`, `.stTextInput`), but not
`stLayoutWrapper`, `stMarkdownContainer`, `stSidebarContent` or `stWidgetLabel`. Better still, let Python write the class (`of3`, `n12`, `on`). A test holds this.

**A test reads the page, not the stylesheet.** `"deleted" in page_text` passed for months on a word in a CSS note, and `"hero-card" in …` on the rule for
one. Look for `class="hero-card`, or a sentence only the page says.

**Measure it**
- `node scripts/smooth.js <port> <name>`, then `python scripts/smooth.py <name>`: films every page change and the appearance. Right: one picture, 0ms blank.
- `node scripts/presses.js <port>`: five quick presses, the open page, Back, two things at once, a phone. `node scripts/labels.js <port>`: what a label costs and which rule is guilty.
- **One app at a time.** An appearance change read 3.7 seconds with other apps running, and 0.7 alone. Film main the same way, the same hour, before claiming a gain.
- **One cut has a price:** the page is complete when it comes, and up to 0.4 seconds after its first parts used to. Look at both times.

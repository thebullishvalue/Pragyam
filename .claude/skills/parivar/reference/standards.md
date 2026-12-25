# Family standards

Settled one at a time across the family's audits, each by a defect that was measured. A rule beats an
app's own code, unless §12 or that app's changelog records an exception.

**How to read this.** The rules marked *(shared)* already live in code every member carries: don't
re-implement them in a page, and if one fails, suspect an override or a stale server first. The rest live
in each app's own pages, and are where new drift appears. `scripts/drift.py` proves the shared half;
`scripts/sweep.js` and `scripts/walk.js` find much of the other half; the remainder needs eyes.

Contents: 1 Shared code · 2 Numbers · 3 Dates and time · 4 Colour and meaning · 5 Charts · 6 Hovers ·
7 Tables · 8 Words · 9 Type, rhythm and panels · 10 Controls · 11 Shell, runs and state · 12 Settled
exceptions · 13 Code, files and releases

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

## 4. Colour and meaning

- Tokens only (`var(--…)`, `chart_color`, `chart_rgba`): no hex in a page. Read everything in Paper and
  in Slate.
- **Green and red mean gain and loss, or long and short, and nothing else.** Net income drawn red read as
  a loss; a mean line and the Lorenz guides drawn in gain-green meant nothing. A reference, zero or mean
  line takes quiet ink. Use the desk's long and short tones, not candle colours, in tables.
- Don't colour a reading as buy or sell unless its measured record supports it (Tattva's rule).
- **A notice wears its level**: a warning state never uses the calm info colour. Alerts are red, amber,
  blue and green by kind, in the family's type *(shared)*. Streamlit has no `kind` attribute to select on:
  the kind sits on an inner element.
- **Streamlit's base theme is static dark** for every viewer. Anything the CSS does not name is drawn for
  a dark page and vanishes, or goes black, on Paper. Any widget new to an app gets checked on Paper first:
  the select, date, number, multiselect and text-area inputs, expanders, toasts, code blocks, sliders,
  uploader text, tooltips and carets have all failed this way.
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
- Too many bar names or cell values on a phone: thin them, and let the hover carry the rest *(shared for
  keyed charts)*. At most three ticks in a very short pane. Labels must not turn sideways into each other.
- Chart text is on the type scale (9px smallest) and legible on both grounds.
- Label two reference lines on opposite sides so they don't collide.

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
- *(shared)* a trace with no hover of its own gets the family default. The Terminal has its own copy.

## 7. Tables

- Use the family table. The first column names the row; if two rows can look alike, add the column that
  tells them apart (Nivesa's ISIN).
- Text that is a number ("8.00%", "₹1,200") right-aligns like one; units are in `_NUM`. Extend that list
  for a new unit (Nivesa added `y` and `d`).
- Signed columns are tinted by sign. Headers sit directly on the panel's header band.
- The last row must be visible: a scroll area taller than its frame hid it.
- Tables live in iframes: a scan of the page's own text never sees them. A wide table scrolls inside its
  own frame; the page never scrolls sideways.

## 8. Words

- Plain sentences. One name for each thing across labels, notes and exports.
- A page names the run it shows, not the inputs changed since. Prose repeats a threshold from the
  constant, not as typed text; when a line moves, search the notes, legends and guide for the old number.
- A notice that says "see <page>" names a page that exists. Escape anything from outside (errors,
  repository names, headlines, workspace names) before it goes into HTML.
- A long explanation belongs in help, not in a banner on every visit.

## 9. Type, rhythm and panels

All *(shared)*: a page breaks them only by overriding.

- Two faces: Inter for prose, JetBrains Mono for figures and labels. Source Sans on screen means
  Streamlit's wrapper won. Sizes: 9, 10, 11, 12, 13, 15, 19, 24 and 32px. The landing's headline is 19px
  on a phone.
- **Rhythm:** blocks 16px apart; a section's rule and the footer 40px below the block above; a note 8px
  under what it captions; a sub-heading 24px above and 8px below. Don't add spacer lines or margins:
  align a button to its fields with `vertical_alignment="bottom"`.
- **Panel:** header on its own tinted band above a rule, content below it. The title keeps its words
  together; the context drops beneath when there is no room; a control in the header wraps to its own line.
- Cards in a row share one height. A strip of eight goes to four per line where values would clip.
- One rule under a tab bar, not two. Tooltips are one box and open over their own card.
- The hero card's corner stays on the right edge at tablet width, and goes left at 720px and below.
- No sideways page scroll from 320 to 1920px. Only the ticker, the tab strip and a wide table scroll.

## 10. Controls

- **One input set** *(shared, in the cascade layer `family-inputs`)*: 40px tall, one hairline, value in
  11px mono, accent border on focus, white on Paper (`--well`) and recessed on Slate. A button in a row of
  fields is 40px too. Don't style inputs in an app; a layer rule with `!important` beats it anyway.
- One widget label: 9px mono uppercase, outside its control. The (?) is 12px and level with it. A checkbox
  or toggle is centred on its label's first line.
- One primary button face, one segmented control. Rail buttons are 44px with 12px labels.
- **Whole words on a button.** Labels break only between words, and the row wraps before a word does. For
  a set of picks (tickers), use content-sized buttons that wrap, not fixed columns.
- Two buttons in a form sit in `st.container(horizontal=True, gap="small")`; `st.columns` ratios are
  evened out there.
- Chips in the rail show their names: the list takes the box's width and scrolls inside it.
- An uploaded file shows its name and size, in the rail too (Nishkarsh, Pragyam, Nivesa and Aarambh).
- A picker's options must be tellable apart when shortened.

## 11. Shell, runs and state

- **Rail:** identity, navigation, controls, run button, appearance switch pinned to the foot. It starts
  closed on a phone, and a calendar tap must not close it. Page names wrap, never "Configurat…".
- **Chrome:** Streamlit's Deploy button and ⋮ menu are hidden (`toolbarMode`). Tab title, icon and footer
  (version, build time in IST) are in family form.
- **Landing before a run:** three segments: Engines (three panels), Inputs & Scope (KPI strip), Run
  Outputs (cards).
- **A run** shows the phased progress card, not a spinner, and logs to the console in the family's form.
- **A control must not throw the reader back.** `st.tabs` keeps no state: a tab stays open across a rerun
  only if the page keeps the same shape every run (no element that appears from the second run on) or the
  control reopens its tab. Downloads don't rerun the page.
- **Two people at once.** A cache or store write goes to its own temporary file, then is moved into place;
  reload and import checks run under a lock. Vyāpti failed both ways.
- An update applies whole: a module left stale after a deploy must not meet new code.
- An old or failed source is said on the page, with its date. Nothing stored is replaced by less.
- Session state survives a rejoin where the app has a workspace (the Terminal).

## 12. Settled exceptions: not defects, don't "fix" them

| Where | What |
|---|---|
| Nivesa | Tables write `15 Sep 2026`, by the owner's choice; full rupee figures |
| Vaaydo | Chart and table panels under a section header carry no title of their own; notices come in two kinds |
| Pragyam | Hides the number box's − / +; labels are 10px; no hero card; one chart has its legend pinned above |
| Terminal | Own chart code; legend above the plot; hover dates formatted by its own helper; `toolbarMode = "viewer"` |
| Samhita, Swing | Pinned to Streamlit 1.51.0; the other ten to 1.52.2 |
| Arthagati | Mood labels sit at the chart's right edge. "Bullish − Bearish" already has a true minus |
| Vyāpti | The oversold line is 0.42, a deliberate trade recorded in 3.8.2 |
| All | The ticker is wider than the page; the footer's ISO build stamp; the calendar's weekday row keeps Streamlit's font |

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

# Family standards

These rules were settled one by one across the family's audits. Each comes with the defect that set it,
so you can recognise the defect when you see it again. When a rule here and an app's own code disagree,
the rule wins, unless the app's changelog records a deliberate exception.

## 1. Shared files

These files are the family's shared design system. They are identical across members apart from names,
each member's own colour accents, and blocks marked as app-specific:

- `ui/theme.py` (the Terminal's is `terminal/ui/theme.py`): tokens, `chart_layout`, `style_axes`,
  `chart_color` / `chart_rgba` / `grid_rgba`, `apply_default_hover`, `fix_hover_formats`,
  `typographic_minus`.
- `ui/theme.css`: the whole visual system. It is CRLF in Pragyam, and **mixed** in Vaaydo
  (about 3,400 CRLF lines and 132 LF-only lines).
- `ui/components.py`: section headers, notes, panels, `render_chart_panel`, `render_table_panel`,
  KPI strips, notices, hero card, empty states.
- `ui/format.py` where present, and `logger_config.py`.

To audit, diff each shared file against the newest member (`diff <a>/ui/theme.css <b>/ui/theme.css`).
Every difference must be a name, an accent, or a marked app block. Anything else is drift: port the newer
rule.

**A fix to a shared rule is a family fix.** Make it in one app, verify it there, then carry it to every
member it applies to, in the same pass and release, and say so in each changelog.

## 2. Numbers

- **Typographic minus "−" (U+2212)** on every signed figure: prose, KPIs, tables, hovers, axis ticks,
  annotations, the toolbar and the lede. A hyphen-minus "-" is a defect. A hyphen between digits (a date,
  a range such as 12–24) is not a sign; ranges take an en dash "–".
- **No signed zero.** A figure that rounds to zero shows no sign and takes no gain or loss colour
  (`−0.00`, `+0.0%` and `−₹0` are all defects). The shared helper is `_zero_unsigned`.
- **Sign before the currency:** `−₹45.00`, never `₹-45.00`.
- **Thousands separators** everywhere. Rupees use the Indian grouping where the app already does
  (`₹3,00,000.00`).
- **One form per view.** Do not mix short (`₹3.00 L`) and full (`₹14,700.00`) rupees in one hover or one
  table column. Short forms are for KPI values and prose headlines.
- Numbers stored as text ("8.00%", "2.26y", "446d", "₹1,200") are still numbers: right-aligned, primary
  ink. The detector is `_is_numeric_text` / `_NUM` in `components.py`. Extend its unit list if a new unit
  appears, rather than leaving a column left-aligned.
- **Counts agree with their nouns:** "1 rating move", "1 fails a check", "1 of 1 set". Use the app's
  `plural()` helper. Watch f-strings like `f"{n} things"`.

## 3. Dates

- **Prose, notes, KPIs, notices, hovers:** `25 Dec 2026` (`%d %b %Y`). A source's ISO date carried into
  prose is converted (Nivesa: `nice_dates`).
- **Plotly hover dates:** `%d %b %Y`, set by `fix_hover_formats`.
- **Tables:** ISO `%Y-%m-%d` is the family table convention in most members, and it is not a defect.
  Where an app has chosen `%d %b %Y` for its tables (Nivesa), keep it consistent within that app.
- Month buckets read as month names ("Jan 2027"), including bar labels (the IC bar fix).

## 4. Charts

- Every chart goes through `render_chart_panel`. That calls `fix_hover_formats` and
  `apply_default_hover`, so no chart ships with Plotly's raw hover.
- **Hover form:** `Name: value`, one series per line, formatted as the rest of the app (minus,
  separators, units, dates).
- **Horizontal-bar charts:** if the chart holds only horizontal bars, its hover mode is `closest`, and
  each bar's hover names its category.
  - Take the name from `customdata`, not `%{y}`, whenever the y axis has a `ticksuffix` or `tickprefix`.
    Otherwise the padding lands in the hover: "Elm Micro Credit␣␣: 2.31%".
- **Histograms:** bin range, then count, in family form.
- **Contribution / waterfall charts:** each bar's own name and signed value.
- **Log axes:** readable ticks (1, 2, 5, 10 …), not 1e+1.
- **Legends:** keep them below the plot, sized with `LEGEND_GAP`. They must not sit over the plot in phone
  landscape, or after a portrait-to-landscape flip.
- **Zone and signal lines** take the claim colours, as Vyāpti does. Plain reference lines use quiet ink.
  Line labels lean away from each other so they don't collide on a phone.
- **Colours:** use `chart_color` / `chart_rgba` / `grid_rgba` only, never hex literals. Both themes
  (Paper and Slate) must read.
- **Stacked-legend order** follows the stack: `legend_traceorder="normal"` where the trace order already
  matches.

## 5. Tables

- Use `render_table_panel` / `render_data_table`. The label column (bold) comes first. Don't lead a row
  with a bare number such as an order or rank.
- An empty cell is "—". A blank string is a defect, except in a deliberate flag column (Yes / blank).
- Signed columns colour by sign. Zero takes tertiary ink.
- **Tables render inside iframes.** Text scans of the page never see their contents. Scan the frames too
  (the walker does).

## 6. Words

- Section headers are a title plus a one- or two-sentence description in plain words. Notes sit under
  panels. Help (?) icons are sized to the label they sit beside.
- **Notices and alerts:** family alert type and colours (kind chip, then body text in the body font). The
  notice rail is ordered by severity. When a notice says "See <Group> · <Page>", the page must exist.
- Button labels break only between whole words. A squeezed label must not read "REFRES / H".
- Upload labels use the family uploader rules (identical in Nishkarsh and Aarambh).

## 7. Inputs and layout

- **ONE INPUT SET:** every field (select, text, date, number) is 40px tall in one well with one inset and
  one face. A button that sits in a row of fields (a filter strip) is 40px too.
- **Checkbox box and label** are aligned on the label's first line.
- **Multiselect chips in the rail** wrap: the value list scrolls at 132px max, and the clear and open
  buttons stay visible. Long names break at "/" (`format_func` inserts U+200B).
- **Buttons in one form row** sit together. The page grid evens out `st.columns([1, 4])` tracks inside a
  form, so use `st.container(horizontal=True, gap="small")` for a button row.
- **Column grids:** the shared CSS sets exact tracks for 2 to 6 columns and stops a wrapped row's last card
  from growing. Don't fight it with ratios.
- **The hero card's corner** (chip, what to do, why) keeps to the right edge when it wraps under the signal
  on a tablet with the rail open. It goes left-aligned only at ≤720px.
- **No horizontal overflow** at any width, except the ticker tape and a table's own horizontal scroll.
- **Theme canvas:** Paper and Slate both paint every surface. A white input set on Paper is intended.

## 8. Code

- Version string, README badge and CHANGELOG entry change together, every release (see `apps.md`).
- Keep line endings as found. For a CRLF or mixed file, edit at byte level (`open(p, "rb")`, replace,
  write). Then check that `git diff --stat` shows only your lines.
- Don't add lint findings. Compare ruff output before and after on the changed files. Most repos have no
  ruff config, so many findings already exist.
- No secrets, no sheet URLs, no owner data in code, tests, fixtures or changelogs. Use invented example
  names in fixtures and docs.

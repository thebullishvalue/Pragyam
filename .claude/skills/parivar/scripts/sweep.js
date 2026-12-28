// Parivar sweep: the measured fidelity scan. Every page and tab, at each width, in Paper and Slate:
// the landing first, then the app after its run. One JSON finding per line on stdout; the last line is
// {"done":true,"errors":[...]}. No finding lines = clean. No "done" line = the sweep did not finish.
//
//   NODE_PATH=$(npm root -g) node sweep.js <port> [widths] [themes] [--norun] > sweep.jsonl
//
//   widths  default 1920,1440,1280,1024,834,768,600,430,390,360,320      themes  default Paper,Slate
//   --norun         stay on the landing / skip pressing the rail's primary button
//   env ONLY_PAGE   visit only pages whose link contains this
//   env PART=k/n    visit every n-th page from k (0/3, 1/3, 2/3 at once): many pages in parts that each end
//   env RAIL_DATE   type this date in the rail's first date field before the run (Pragyam: a past date,
//                   or its Performance page has no history and is never really checked)
//   env PICK        "current=>option;..." rail selects to change before the run
//
// Checks: ascii-minus · greek-capital (σ in a capitals label is drawn Σ) · font-off-scale · font-family · text-low-contrast · chart-text-low-contrast ·
//   chart-font-off-scale · text-ellipsis · text-clipped · past-edge · page-overflow-x ·
//   dark-surface-on-paper · panel-title-wrap · word-broken · button-overflow · streamlit-chrome
// The rules of Dec 2026 (standards.md §14 to §16):
//   heading-under-band · select-off-centre · form-outside-panel · download-outside-panel ·
//   loose-line (a note, link, alert or caption on the bare page, in no box: §25) · card-note-cut (a card's ? note off the page, or under a box's edge) ·
//   notice-left-bar · row-not-filled · row-wrapped-early · lone-last-card · value-broken · table-cut · phone-cards-stacked · contrast-below-floor (one line per colour pair and page)
// Clear Sight (§18):
//   look-not-carried (one line per page: this member has not got it; its own scale and 4.5:1 are used) ·
//   header-out-of-order · header-part-cut · panel-status-adrift · control-not-filling · two-rings · two-lines ·
//   placeholder-low-contrast · chart-text-cut · iso-date-in-prose · tape-cannot-stop
// Type (§9):
//   weight-not-loaded (a weight no loaded face covers, so the browser draws the nearest: 650 came out as 700) ·
//   font-from-device (a glyph neither web font has, drawn in whatever each device holds; one line per font and page) ·
//   words-in-mono · capitals-in-words (Samhita's ledger only: its words are Inter in sentence case, §12)
// Not measured, look for them by hand (SKILL.md A7): menu options cut short, chart buttons on a touch screen.
// stderr prints "pages N": 0 on an app that has pages means the run never finished, so the result is void.
const { chromium } = require('playwright');

function CHECK() {
  // Clear Sight (standards.md §18) is read from the page itself: a member without it is held to its own scale and AA.
  const clear = (() => { const d = document.createElement('div'); d.style.fontSize = 'var(--fs-3xs)'; document.body.append(d); const v = parseFloat(getComputedStyle(d).fontSize); d.remove(); return v === 12; })();
  const SCALE = clear ? [12, 14, 16, 18, 20, 24, 32] : [9, 10, 11, 12, 13, 15, 19, 24, 32];
  const FLOOR = clear ? 6.95 : 4.5;
  const F = []; const W = innerWidth;
  const rgb = s => { const k = (s || '').match(/color\(srgb ([\d.]+) ([\d.]+) ([\d.]+)(?: \/ ([\d.]+))?\)/); if (k) return { r: k[1] * 255, g: k[2] * 255, b: k[3] * 255, a: k[4] === undefined ? 1 : +k[4] };   // what color-mix() computes to
    const m = (s || '').match(/rgba?\(([^)]+)\)/); if (!m) return null; const p = m[1].split(/[ ,/]+/).filter(Boolean).map(Number); return { r: p[0], g: p[1], b: p[2], a: p.length > 3 ? p[3] : 1 }; };
  const lum = c => { const f = v => { v /= 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); }; return 0.2126 * f(c.r) + 0.7152 * f(c.g) + 0.0722 * f(c.b); };
  const contrast = (a, b) => { const l1 = lum(a), l2 = lum(b); return (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05); };
  const effBg = (el, win) => {
    const under = [];   // a tint is what it makes of the ground under it
    const blend = g => under.reverse().reduce((b, c) => ({ r: c.r * c.a + b.r * (1 - c.a), g: c.g * c.a + b.g * (1 - c.a), b: c.b * c.a + b.b * (1 - c.a), a: 1 }), g);
    for (let e = el; e && e.nodeType === 1; e = e.parentElement) { const c = rgb(win.getComputedStyle(e).backgroundColor); if (!c || !(c.a > 0)) continue; if (c.a > 0.98) return blend(c); under.push(c); }
    if (win !== window) { const fr = [...document.querySelectorAll('iframe')].find(f => f.contentWindow === win); if (fr) return blend(effBg(fr, window)); }   // a transparent frame shows the page behind it
    const app = document.querySelector('[data-testid="stApp"]'); return blend((app && rgb(getComputedStyle(app).backgroundColor)) || { r: 255, g: 255, b: 255 });
  };
  const where = el => { for (let e = el; e && e.nodeType === 1; e = e.parentElement) { const k = [...(e.classList || [])].find(c => c.startsWith('st-key-')); if (k) return k; } return ''; };
  const tag = el => el.tagName.toLowerCase() + [...(el.classList || [])].filter(c => !/^(st-emotion|e[a-z0-9]{5,}|st-[a-z]{1,3}$)/.test(c)).slice(0, 2).map(c => '.' + c).join('');
  const snip = s => (s || '').replace(/\s+/g, ' ').trim().slice(0, 60);
  const push = (check, el, text, extra) => F.push({ check, where: where(el), el: tag(el), text: snip(text), ...(extra || {}) });
  const visible = (el, win) => { for (let e = el; e && e.nodeType === 1; e = e.parentElement) { const cs = win.getComputedStyle(e); if (cs.display === 'none' || cs.visibility === 'hidden' || +cs.opacity === 0) return false; if (e.hasAttribute && e.hasAttribute('hidden')) return false; } return true; };
  const inScroller = (el, stop) => { const w = el.ownerDocument.defaultView; for (let s = el.parentElement; s && s !== stop; s = s.parentElement) { if (/(auto|scroll)/.test(w.getComputedStyle(s).overflowX)) return true; } return false; };
  const RXM = /(^|[\s(\[:=·,|>\/])-[\d₹$]/;
  const accent = (() => { const x = document.createElement('i'); x.style.color = 'var(--accent)'; document.body.append(x); const c = rgb(getComputedStyle(x).color); x.remove(); return `${c.r},${c.g},${c.b}`; })();   // the blue itself is dark on Paper
  const paper = (() => { const c = effBg(document.querySelector('[data-testid="stMain"]') || document.body, window); return lum(c) > 0.5; })();
  const main = document.querySelector('[data-testid="stMain"]');
  const sb = document.querySelector('[data-testid="stSidebar"]'); const sbOpen = sb && sb.getAttribute('aria-expanded') === 'true';
  // page overflow
  const over = document.scrollingElement.scrollWidth - W; if (over > 1) F.push({ check: 'page-overflow-x', where: '', el: 'html', text: '', px: over });
  const roots = [main].concat(sbOpen ? [sb] : []);
  const textEls = new Map();      // element -> its own window (a table frame has its own)
  const walkDoc = (doc, win, root, label) => {
    const tw = doc.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    for (let n = tw.nextNode(); n; n = tw.nextNode()) {
      const t = n.textContent; if (!t || !t.trim()) continue;
      const el = n.parentElement; if (!el || /^(SCRIPT|STYLE|NOSCRIPT|OPTION|TITLE)$/.test(el.tagName)) continue;
      if (!visible(el, win)) continue;
      const r = el.getBoundingClientRect(); if (r.width < 1 || r.height < 1) continue;
      if (RXM.test(t)) push('ascii-minus', el, label + t);
      if (/[\u03b1-\u03c9]/.test(t) && win.getComputedStyle(el).textTransform === 'uppercase') push('greek-capital', el, label + t);   // σ is drawn Σ, a sum
      if (el.closest('svg')) {   // chart text: on scale, and readable against the plot's ground
        const cs = win.getComputedStyle(el); const fill = rgb(el.getAttribute('fill') && !/url/.test(el.getAttribute('fill')) ? el.getAttribute('fill') : cs.fill) || rgb(el.style.fill);
        const fs = parseFloat(el.style.fontSize || cs.fontSize);
        const svgBg = effBg(el.closest('svg').parentElement, win);
        const onShape = /slicetext|bartext-inside/.test(el.getAttribute('class') || '') || !!el.closest('.treemaplayer, .pielayer, .sunburstlayer, .heatmaplayer');
        if (fill && fill.a > 0.3 && !onShape && contrast(fill, svgBg) < 2.2 && !el.closest('.hoverlayer')) push('chart-text-low-contrast', el, label + t, { ratio: +contrast(fill, svgBg).toFixed(2), fill: `${fill.r},${fill.g},${fill.b}` });
        if (fs && !SCALE.includes(Math.round(fs))) push('chart-font-off-scale', el, label + t, { fs });
        continue;
      }
      textEls.set(el, win);
    }
    for (const el of root.querySelectorAll('[title]')) { const t = el.getAttribute('title'); if (t && RXM.test(t) && visible(el, win)) push('ascii-minus', el, label + 'title: ' + t); }
  };
  for (const root of roots) walkDoc(document, window, root, root === sb ? 'rail: ' : '');
  for (const f of main.querySelectorAll('iframe')) { try { const d = f.contentDocument; if (d && d.body && visible(f, window)) walkDoc(d, f.contentWindow, d.body, 'table: '); } catch (e) { } }
  const said = new Set(), ledger = !!document.querySelector('.st-key-head-whose');
  for (const [el, win] of textEls) {
    const cs = win.getComputedStyle(el); const fs = parseFloat(cs.fontSize);
    const fam = cs.fontFamily.split(',')[0].replace(/["']/g, '').trim();
    if (/Material|Symbols/i.test(cs.fontFamily)) continue;            // icon glyphs, not type
    if (!SCALE.includes(Math.round(fs)) && !el.closest('[data-testid="stSidebarNavLink"], [data-testid="stToolbar"], [data-testid="stHeader"]') && !(fs >= 12 && el.closest('.metric-card h2[data-n]'))) push('font-off-scale', el, el.innerText, { fs });
    if (!/^(Inter|JetBrains Mono)$/.test(fam) && !el.closest('[data-testid="stToolbar"], [data-testid="stHeader"], [data-testid="stIconMaterial"], .material-symbols-rounded')) push('font-family', el, el.innerText, { fam });
    if (/^(Inter|JetBrains Mono)$/.test(fam)) {      // every face this document declares, fetched yet or not
      const faces = [...win.document.fonts].filter(f => f.family.replace(/["']/g, '') === fam), w = +cs.fontWeight;
      const key = `${win === window ? 'page' : 'frame'} ${fam} ${w}`;
      if (!faces.some(f => { const [a, b] = f.weight.split(' ').map(x => ({ normal: 400, bold: 700 })[x] || +x); return b ? w >= a && w <= b : w === a; }) && !said.has(key)) { said.add(key); push('weight-not-loaded', el, el.innerText, { fam, weight: w, loaded: [...new Set(faces.map(f => f.weight))].join() }); }
    }
    if (ledger && !el.closest('.app-footer, .nav-brand, code, pre')) {
      const own = [...el.childNodes].filter(n => n.nodeType === 3).map(n => n.textContent).join('').trim(), head = el.closest('th') && !el.closest('small');
      if (!head && fam === 'JetBrains Mono' && /^[A-Za-z]|[a-z]{4}/.test(own)) push('words-in-mono', el, own);
      if (!head && (cs.textTransform === 'uppercase' || /[A-Z]{3,} [A-Z]{2,} [A-Z]{2,}/.test(own))) push('capitals-in-words', el, own);
    }
    const col = rgb(cs.color); const bg = effBg(el, win);
    if (col && col.a > 0.4) { const cr = contrast(col, bg); if (cr < 2.2 && !el.closest('[disabled], [aria-disabled="true"], [data-testid="stSliderThumbValue"]')) push('text-low-contrast', el, el.innerText, { ratio: +cr.toFixed(2) }); }
    const fr = win === window ? null : [...main.querySelectorAll('iframe')].find(f => f.contentWindow === win);
    if (el.scrollWidth > el.clientWidth + 1 && /hidden|clip/.test(cs.overflowX) && !inScroller(el, el.ownerDocument.body)) push(cs.textOverflow === 'ellipsis' ? 'text-ellipsis' : 'text-clipped', el, el.innerText, { w: el.clientWidth, need: el.scrollWidth });
    const r = el.getBoundingClientRect(); if (!fr && (r.right > W + 1 || r.left < -1) && !inScroller(el, document.body) && !el.closest('[data-testid="stSidebar"]')) push('past-edge', el, el.innerText, { l: Math.round(r.left), r: Math.round(r.right) });
  }
  // dark or native surfaces on Paper
  if (paper) for (const el of main.querySelectorAll('div, input, textarea, button, section, ul, li, span, label')) {
    const c = rgb(getComputedStyle(el).backgroundColor); if (!c || c.a < 0.5) continue;
    const r = el.getBoundingClientRect(); if (r.width * r.height < 300 || !visible(el, window)) continue;
    if (lum(c) < 0.08 && `${c.r},${c.g},${c.b}` !== accent) push('dark-surface-on-paper', el, el.innerText || el.value, { bg: `${c.r},${c.g},${c.b}` });
  }
  // panel headers
  for (const hd of main.querySelectorAll('.panel-hdr')) {
    if (!hd.offsetParent) continue;
    const t = hd.querySelector('.ph-title'); if (!t) continue;
    const lh = parseFloat(getComputedStyle(t).lineHeight) || 17; const lines = Math.round(t.getBoundingClientRect().height / lh);
    const rg = document.createRange(); rg.selectNodeContents(t); const nat = [...rg.getClientRects()].reduce((s, x) => s + x.width, 0);
    const cs = getComputedStyle(hd); const inner = hd.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
    if (lines > 1 && nat + 2 < inner) push('panel-title-wrap', hd, t.innerText, { lines });
  }
  // whole words on buttons, tabs and segments (page, open rail, dialogs)
  for (const el of document.querySelectorAll('[data-testid="stMain"] button, [role="dialog"] button, [data-baseweb="tab"]' + (sbOpen ? ', [data-testid="stSidebar"] button' : ''))) {
    const r = el.getBoundingClientRect(); if (!r.width || !r.height || !visible(el, window)) continue;
    const wk = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
    for (let n = wk.nextNode(); n; n = wk.nextNode()) { if (/Material|Symbols/i.test(getComputedStyle(n.parentElement).fontFamily)) continue;
      for (const m of n.textContent.matchAll(/\S+/g)) { const g = document.createRange(); g.setStart(n, m.index); g.setEnd(n, m.index + m[0].length);
        if (new Set([...g.getClientRects()].filter(x => x.width > 0).map(x => Math.round(x.top))).size > 1) push('word-broken', el, m[0]); } }
    if (el.tagName === 'BUTTON' && el.scrollWidth > el.clientWidth + 1) push('button-overflow', el, el.innerText);
  }
  // ── the rules of Dec 2026 (standards.md §17) ──
  const shown = el => { const q = el.getBoundingClientRect(); return q.width > 0 && q.height > 0 && visible(el, window); };
  for (const pn of main.querySelectorAll('[class*="st-key-panel-"]')) {      // a table's heading row starts where the band above it ends
    const hd = pn.querySelector('.panel-hdr'), f = pn.querySelector('iframe'); if (!hd || !f || !shown(hd) || !shown(f)) continue;
    let th = null; try { th = f.contentDocument.querySelector('thead th'); } catch (e) { } if (!th) continue;
    const gap = f.getBoundingClientRect().top + th.getBoundingClientRect().top - (hd.closest('[class*="st-key-panelrow-"]') || hd).getBoundingClientRect().bottom;   // the band may also hold the window strip
    if (gap < -1 || (gap > 1 && gap < 40)) push('heading-under-band', pn, hd.innerText, { gap: +gap.toFixed(1) });
  }
  for (const sel of document.querySelectorAll('[data-testid="stMain"] [data-baseweb="select"]' + (sbOpen ? ', [data-testid="stSidebar"] [data-baseweb="select"]' : ''))) {
    if (!shown(sel) || sel.querySelector('[data-baseweb="tag"]')) continue;
    const n = document.createTreeWalker(sel, NodeFilter.SHOW_TEXT).nextNode(); if (!n) continue;
    const g = document.createRange(); g.selectNodeContents(n); const a = g.getBoundingClientRect(), q = (sel.firstElementChild || sel).getBoundingClientRect();
    const off = (a.top + a.bottom - q.top - q.bottom) / 2; if (Math.abs(off) > 1.5) push('select-off-centre', sel, n.textContent, { off: +off.toFixed(1) });
  }
  const boxed = el => { for (let e = el; e && e !== main; e = e.parentElement) { const c = getComputedStyle(e), g = rgb(c.backgroundColor);     // a box: edges on two sides, or a ground of its own
    if ((parseFloat(c.borderTopWidth) > 0 && parseFloat(c.borderLeftWidth) > 0 && (rgb(c.borderTopColor) || { a: 0 }).a > 0) || (g && g.a > 0.02 && e.getBoundingClientRect().width > 80)) return true; } return false; };
  for (const el of main.querySelectorAll('.control-hint, [data-testid="stPageLink"], [data-testid="stCaptionContainer"]')) if (shown(el) && !el.closest('.app-footer') && !boxed(el)) push('loose-line', el, el.innerText);
  // a card's note is laid out while hidden, so it is measured without a hover: off the page, or cut by a box it stands in
  for (const el of main.querySelectorAll('.metric-card .metric-tooltip-text')) { const card = el.closest('.metric-card'); if (!shown(card)) continue;
    const q = el.getBoundingClientRect(), M = main.getBoundingClientRect(); let L = Math.max(0, M.left), R = Math.min(innerWidth, M.right);
    for (let e = card.parentElement; e && e !== main; e = e.parentElement) if (/hidden|clip|auto|scroll/.test(getComputedStyle(e).overflowX)) { const r = e.getBoundingClientRect(); L = Math.max(L, r.left); R = Math.min(R, r.right); }
    const cut = Math.max(L - q.left, q.right - R); if (cut > 1) push('card-note-cut', el, el.textContent, { cut: Math.round(cut), side: L - q.left > 1 ? 'left' : 'right' }); }
  for (const [q, name] of [['[data-testid="stForm"]', 'form-outside-panel'], ['[data-testid="stDownloadButton"]', 'download-outside-panel']])
    for (const el of main.querySelectorAll(q)) if (shown(el) && !el.closest('[class*="st-key-panel-"], [class*="st-key-panelrow-"], [class*="st-key-filterbar"]')) push(name, el, el.innerText);
  for (const el of main.querySelectorAll('.notice, .warning-box, .hero-limit, .info-box, .interp-card, [data-testid="stAlertContainer"]')) { const cs = getComputedStyle(el); if (shown(el) && parseFloat(cs.borderLeftWidth) > parseFloat(cs.borderRightWidth)) push('notice-left-bar', el, el.innerText); }
  // a wrapped row of figures leaves no blank beside its last card, on any line
  for (const row of main.querySelectorAll('[data-testid="stHorizontalBlock"]')) {
    const cols = [...row.children].filter(shown); if (cols.length < 2 || !cols.every(c => c.querySelector('.metric-card')) || row.querySelector('[data-testid="stHorizontalBlock"]')) continue;
    const R = row.getBoundingClientRect(), lines = {}; for (const c of cols) { const q = c.getBoundingClientRect(); const k = Math.round(q.top / 8); lines[k] = Math.max(lines[k] || 0, q.right); }
    const g = parseFloat(getComputedStyle(row).columnGap) || 16, n = cols.length, tops = cols.map(c => Math.round(c.getBoundingClientRect().top / 8)), per = Object.values(tops.reduce((a, t) => (a[t] = (a[t] || 0) + 1, a), {}));
    if (per.length > 1 && (R.width - g * (n - 1)) / n >= 182) push('row-wrapped-early', row, cols[0].innerText, { cards: n, lines: per.join('+'), each: Math.round((R.width - g * (n - 1)) / n) });
    if (per.length > 1 && per[per.length - 1] === 1 && per[0] > 1) push('lone-last-card', row, cols[n - 1].innerText, { lines: per.join('+') });
    const blank = Math.max(...Object.values(lines).map(x => R.right - x)); if (blank > 24) push('row-not-filled', row, cols[0].innerText, { cards: cols.length, blank: Math.round(blank) });
  }
  for (const v of main.querySelectorAll('.metric-card h2, .hero-value, .cb-quote .px')) {   // a number is never cut in two
    if (!shown(v)) continue; const wk = document.createTreeWalker(v, NodeFilter.SHOW_TEXT);
    for (let n = wk.nextNode(); n; n = wk.nextNode()) for (const m of n.textContent.matchAll(/\S*\d\S*/g)) { const g = document.createRange(); g.setStart(n, m.index); g.setEnd(n, m.index + m[0].length);
      if (new Set([...g.getClientRects()].filter(x => x.width > 0).map(x => Math.round(x.top))).size > 1) push('value-broken', v, m[0]); }
  }
  for (const f of main.querySelectorAll('[class*="st-key-panel-"] iframe')) {   // the last row of a table shows whole
    if (!shown(f)) continue; const pn = f.closest('[class*="st-key-panel-"]').getBoundingClientRect(), q = f.getBoundingClientRect(); let sc = null; try { sc = f.contentDocument.querySelector('.tt-scroll'); } catch (e) { }
    if (q.bottom > pn.bottom + 1 || (sc && sc.getBoundingClientRect().bottom > q.height + 1)) push('table-cut', f, '', { by: Math.round(Math.max(q.bottom - pn.bottom, sc ? sc.getBoundingClientRect().bottom - q.height : 0)) });
  }
  if (W <= 640) for (const row of main.querySelectorAll('[data-testid="stHorizontalBlock"]')) {
    const cards = [...row.children].filter(c => c.querySelector('.metric-card') && shown(c)); if (cards.length < 4) continue;
    if (cards.filter(c => c.getBoundingClientRect().width > 0.7 * row.getBoundingClientRect().width).length > 1) push('phone-cards-stacked', row, cards[0].innerText, { cards: cards.length });
  }
  const pairs = new Set();
  for (const [el, win] of textEls) {
    if (el.closest('[role="slider"], [data-testid="stSliderThumbValue"]')) continue;   // it stands above the handle it is a child of
    const cs = win.getComputedStyle(el); const col = rgb(cs.color), bg = effBg(el, win); if (!col || col.a <= 0.4 || parseFloat(cs.fontSize) >= 24) continue;
    if (/Material|Symbols/i.test(cs.fontFamily) || el.closest('[disabled], [aria-disabled="true"], [aria-hidden="true"], label:has(input:disabled)') || el.querySelector(':disabled')) continue;
    const cr = contrast(col, bg), k = [col.r, col.g, col.b, bg.r, bg.g, bg.b].join();
    if (cr < FLOOR && !pairs.has(k)) { pairs.add(k); push('contrast-below-floor', el, el.innerText, { ratio: +cr.toFixed(2), fg: `${col.r},${col.g},${col.b}`, bg: `${bg.r},${bg.g},${bg.b}` }); }
  }
  // ── Clear Sight (standards.md §18) ──
  if (!clear) push('look-not-carried', main, '');
  const box = el => { const g = document.createRange(); g.selectNodeContents(el); return g.getBoundingClientRect(); };
  for (const cb of main.querySelectorAll('.command-bar')) {      // two bands; the status in the corner; the facts fill their rows
    if (!shown(cb)) continue; const hd = cb.querySelector('.cb-head'), B = cb.getBoundingClientRect();
    for (const el of cb.querySelectorAll('.eyebrow, .sym, .px, .chg, .k, .v, .chip')) { const q = box(el); if (!q.width || !visible(el, window)) continue;   // squeezed to nothing is cut, not hidden
      const h = (el.closest('.cb-instrument, .cb-quote, .cb-status, .cb-meta') || cb).getBoundingClientRect();
      if (q.right > Math.min(B.right, h.right) + 1 || q.left < h.left - 1) push('header-part-cut', el, el.innerText); }
    if (!hd) { if (clear) push('header-out-of-order', cb, 'one wrapping line, no bands'); continue; }
    const H = hd.getBoundingClientRect(), st = hd.querySelector('.cb-status .chip'), nm = hd.querySelector('.sym');
    if (st && nm) { const q = st.getBoundingClientRect(), beside = q.top < box(nm).bottom; if (beside ? H.right - q.right > 24 : q.left - H.left > 24) push('header-out-of-order', st, st.innerText, { why: 'status not in its corner' }); }
    const rows = {}; for (const c of cb.querySelectorAll('.cb-facts > .cb-meta')) { if (!shown(c)) continue; const q = c.getBoundingClientRect(); rows[Math.round(q.top)] = Math.max(rows[Math.round(q.top)] || 0, q.right); }
    for (const x of Object.values(rows)) if (B.right - x > 8) push('header-out-of-order', cb, '', { why: 'a row of facts not filled', blank: Math.round(B.right - x) });
  }
  for (const hd of main.querySelectorAll('.panel-hdr')) {        // a status under the words stands at the left, never adrift at the right
    const right = hd.querySelector('.ph-right'), left = hd.querySelector('.ph-left'); if (!right || !left || !right.innerText.trim() || !left.innerText.trim() || !shown(hd)) continue;
    const a = right.getBoundingClientRect(), b = left.getBoundingClientRect(); if (a.top >= b.bottom - 1 && a.left - b.left > 24) push('panel-status-adrift', hd, right.innerText);
  }
  for (const row of main.querySelectorAll('[class*="st-key-panelrow-"]')) {   // a control on a line of its own takes all of it
    const g = row.querySelector('[data-testid="stButtonGroup"]'), h = row.querySelector('.panel-hdr'); if (!g || !h || !shown(g) || !shown(h)) continue;
    const a = g.getBoundingClientRect(), b = row.getBoundingClientRect(); if (a.top >= h.getBoundingClientRect().bottom - 1 && b.width - a.width > 48) push('control-not-filling', row, h.innerText, { wide: Math.round(a.width), of: Math.round(b.width) });
  }
  const was = document.activeElement;                            // one ring: the field's box takes the accent, what is inside it draws nothing
  for (const el of document.querySelectorAll('[data-baseweb="select"] input, [data-baseweb="input"] input, [data-baseweb="textarea"] textarea, [data-testid="stNumberInputContainer"] input, [data-testid="stSlider"] [role="slider"]')) {
    if (!el.getClientRects().length || el.disabled || (sb && sb.contains(el) && !sbOpen)) continue;
    el.focus({ preventScroll: true }); if (document.activeElement !== el) continue; const cs = getComputedStyle(el);
    const ring = cs.outlineStyle !== 'none' && parseFloat(cs.outlineWidth) > 0, halo = cs.boxShadow !== 'none';
    if (el.getAttribute('role') === 'slider' ? ring && halo : ring || halo) push('two-rings', el, el.getAttribute('aria-label') || '', { px: Math.round(el.getBoundingClientRect().width) });
    el.blur();
  }
  if (was && was !== document.body && was.focus) was.focus({ preventScroll: true });
  if (sbOpen) { const ln = [];                                   // two hairlines a pixel or two apart are one line drawn twice
    const unseen = (el, q) => { for (let a = el.parentElement; a && a !== sb; a = a.parentElement) if (/auto|scroll|hidden/.test(getComputedStyle(a).overflowY)) { const f = a.getBoundingClientRect(); if (f.height < 400 && (q.top >= f.bottom || q.bottom <= f.top)) return true; } return false; };   // scrolled away inside its own box
    for (const el of sb.querySelectorAll('*')) { const cs = getComputedStyle(el), q = el.getBoundingClientRect(); if (q.width < 100 || !visible(el, window) || unseen(el, q)) continue;
      for (const [k, y] of [['Top', q.top], ['Bottom', q.bottom]]) { const c = rgb(cs[`border${k}Color`]); if (parseFloat(cs[`border${k}Width`]) > 0 && cs[`border${k}Style`] !== 'none' && c && c.a > 0.03) ln.push({ el, y, l: q.left, r: q.right, k }); } }
    for (let i = 0; i < ln.length; i++) for (let j = i + 1; j < ln.length; j++) { const a = ln[i], b = ln[j]; if (a.el !== b.el && a.k !== b.k && Math.abs(a.y - b.y) <= 3 && Math.min(a.r, b.r) - Math.max(a.l, b.l) > 100) push('two-lines', b.el, '', { with: tag(a.el), y: Math.round(a.y) }); } }
  for (const el of document.querySelectorAll('[data-testid="stMain"] input[placeholder], [data-testid="stMain"] textarea[placeholder]')) { if (!el.placeholder || el.value || !shown(el)) continue;
    const ps = getComputedStyle(el, '::placeholder'), c = rgb(ps.webkitTextFillColor || ps.color), cr = c && contrast(c, effBg(el, window)); if (cr && cr < 4.5) push('placeholder-low-contrast', el, el.placeholder, { ratio: +cr.toFixed(2) }); }
  for (const pl of main.querySelectorAll('.js-plotly-plot')) { if (!shown(pl)) continue; const P = pl.querySelector('.main-svg').getBoundingClientRect();
    for (const t of pl.querySelectorAll('text')) { if (t.closest('.hoverlayer') || !t.textContent.trim() || !visible(t, window)) continue; const q = t.getBoundingClientRect(); if (!q.width) continue;
      const by = Math.max(P.top - q.top, q.bottom - P.bottom, P.left - q.left, q.right - P.right); if (by > 2) push('chart-text-cut', t, t.textContent, { by: +by.toFixed(1) }); } }
  for (const el of main.querySelectorAll('.section-hdr .desc, .metric-card, .notice, .ph-context, .command-bar .v, .hero-card')) if (shown(el) && /\b20\d\d-\d\d-\d\d\b/.test(el.innerText)) push('iso-date-in-prose', el, el.innerText);
  const tape = document.querySelector('.ticker'); if (clear && tape && shown(tape) && !tape.querySelector('.tt-hold')) push('tape-cannot-stop', tape, '');
  if (W <= 640 && W > 350) for (const g of main.querySelectorAll('.kpi-grid')) { const cards = [...g.children].filter(shown); if (cards.length >= 4 && cards.filter(c => c.getBoundingClientRect().width > 0.7 * g.getBoundingClientRect().width).length > 1) push('phone-cards-stacked', g, cards[0].innerText, { cards: cards.length }); }
  // Streamlit chrome the family hides
  const dep = document.querySelector('[data-testid="stAppDeployButton"], [data-testid="stToolbarActions"] button');
  if (dep && dep.offsetParent) push('streamlit-chrome', dep, dep.innerText || 'deploy/menu');
  return { paper, F };
}

// The fonts really drawn, which no computed style tells: asked of the browser, once for each page.
async function drawn(p, cdp) {
  await cdp.send('DOM.enable'); await cdp.send('DOM.getDocument', { depth: 0 }); await cdp.send('CSS.enable');
  const { nodes } = await cdp.send('DOM.getFlattenedDocument', { depth: -1, pierce: true });
  const byId = new Map(nodes.map(n => [n.nodeId, n])), text = new Map(), found = new Map();
  for (const n of nodes) if (n.nodeType === 3 && n.nodeValue.trim()) text.set(n.parentId, (text.get(n.parentId) || '') + n.nodeValue.trim());
  await Promise.all([...text].map(async ([id, t]) => {
    if (/^(SCRIPT|STYLE|NOSCRIPT|TITLE)$/.test((byId.get(id) || {}).nodeName)) return;
    const r = await cdp.send('CSS.getPlatformFontsForNode', { nodeId: id }).catch(() => ({ fonts: [] }));
    for (const f of r.fonts) if (!f.isCustomFont) { const at = found.get(f.familyName) || new Set(); at.add(t.slice(0, 40)); found.set(f.familyName, at); }
  }));
  return [...found].map(([fam, at]) => ({ check: 'font-from-device', where: '', el: '', text: [...at].slice(0, 3).join(' | '), fam, runs: at.size }));
}

if (require.main === module) (async () => {
  const args = process.argv.slice(2).filter(a => !a.startsWith('--'));
  const port = args[0]; const widths = (args[1] || '1920,1440,1280,1024,834,768,600,430,390,360,320').split(',').map(Number);
  const themes = (args[2] || 'Paper,Slate').split(',');
  const b = await chromium.launch(); const p = await (await b.newContext({ viewport: { width: 1440, height: 900 } })).newPage();
  const cdp = await p.context().newCDPSession(p);
  const errs = new Set(); p.on('pageerror', e => errs.add(String(e).slice(0, 160))); p.on('console', m => { if (m.type() === 'error') errs.add(m.text().slice(0, 160)); });
  const busy = () => p.evaluate(() => { const s = document.querySelector('[data-testid="stStatusWidget"]'), a = document.querySelector('[data-test-script-state]'); return !!(s && /Running/i.test(s.innerText)) || !!(a && a.dataset.testScriptState === 'running') || !!document.querySelector('.progress-card'); }).catch(() => true);
  const idle = async (ms = 600000) => { const t0 = Date.now(); await p.waitForTimeout(1200); for (let n = 0; n < 3 && Date.now() - t0 < ms;) { n = (await busy()) ? 0 : n + 1; await p.waitForTimeout(600); } };
  await p.goto(`http://localhost:${port}/`, { waitUntil: 'domcontentloaded' }); await p.waitForSelector('[data-testid="stSidebar"], .st-key-ap_seg', { state: 'attached', timeout: 180000 }); await idle();
  const THEME_BTN = '[data-testid="stSidebar"] [data-testid^="stBaseButton-segmented_control"], .st-key-ap_seg [data-testid^="stBaseButton-segmented_control"]';
  const setTheme = async t => { const x = p.locator(THEME_BTN, { hasText: t }); if (await x.count()) { await x.first().evaluate(e => e.click()); await idle(); } };
  const pick = async () => { for (const pair of (process.env.PICK || '').split(';').filter(Boolean)) { const [cur, opt] = pair.split('=>');
      await p.locator('[data-testid="stSidebar"] [data-testid="stSelectbox"]').filter({ hasText: cur }).first().click(); await p.waitForTimeout(500);
      await p.locator('[role="option"]', { hasText: opt }).first().click(); await idle(); console.error('picked', opt); } };
  const setDate = async () => { if (!process.env.RAIL_DATE) return; const d = p.locator('[data-testid="stSidebar"] [data-testid="stDateInput"] input').first();
      await d.click(); await d.press('Control+a'); await d.type(process.env.RAIL_DATE); await d.press('Enter'); await p.keyboard.press('Escape'); await idle(); console.error('date', await d.inputValue()); };
  const runIt = async () => { await pick(); await setDate(); const r = p.locator('[data-testid="stSidebar"] [data-testid^="stBaseButton-primary"]'); if (await r.count()) { await r.first().evaluate(e => e.click()); await p.waitForTimeout(3000); await idle(1200000); } };
  const navPages = async () => { for (let i = 0; i < 60; i++) { const n = await p.evaluate(() => [...document.querySelectorAll('[data-testid="stSidebarNavLink"]')].map(a => a.getAttribute('href'))); if (n.length || i >= 59) return n; if (i >= 8 && await p.locator('[data-testid="stMain"] [role="tab"]').count()) return n; await p.waitForTimeout(1000); } return []; };

  const openRail = async () => { const x = p.locator('[data-testid="stExpandSidebarButton"]'); if (await x.count() && await x.first().isVisible()) { await x.first().evaluate(e => (e.querySelector('button') || e).click()); await p.waitForTimeout(600); } };
  // Off-screen, the closed rail's button still counts as visible: a click waits out its 30s, or reopens the rail.
  const railOpen = () => p.evaluate(() => { const s = document.querySelector('[data-testid="stSidebar"]'); return !!s && s.getAttribute('aria-expanded') === 'true'; });
  const closeRail = async () => { if (!(await railOpen())) return; await p.locator('[data-testid="stSidebarCollapseButton"] button').first().evaluate(e => e.click()).catch(() => {}); await p.waitForTimeout(500); };
  const out = (o) => console.log(JSON.stringify(o));
  const stages = [];
  // landing first (cold start), then run
  stages.push('landing');
  for (const theme of themes) {
    await p.setViewportSize({ width: 1440, height: 900 }); await openRail();
    await setTheme(theme);
    if (theme === themes[0]) {
      for (const w of widths) { await p.setViewportSize({ width: w, height: 900 }); await p.waitForTimeout(700); const r = await p.evaluate(CHECK); for (const f of r.F) out({ stage: 'landing', theme, w, page: 'landing', tab: '', ...f }); }
      for (const f of await drawn(p, cdp)) out({ stage: 'landing', theme, w: widths[widths.length - 1], page: 'landing', tab: '', ...f });
      // the same landing in the second theme is checked below via a fresh pass
    }
  }
  // landing in remaining themes
  for (const theme of themes.slice(1)) {
    await p.setViewportSize({ width: 1440, height: 900 }); await openRail();
    await setTheme(theme);
    for (const w of widths) { await p.setViewportSize({ width: w, height: 900 }); await p.waitForTimeout(700); const r = await p.evaluate(CHECK); for (const f of r.F) out({ stage: 'landing', theme, w, page: 'landing', tab: '', ...f }); }
  }
  if (!process.argv.includes('--norun')) {
    await p.setViewportSize({ width: 1440, height: 900 }); await openRail();
    await runIt();
  }
  const pages = (await navPages()).filter(h => !process.env.ONLY_PAGE || (h || '').includes(process.env.ONLY_PAGE)).filter((h, i) => { const [k, n] = (process.env.PART || '0/1').split('/').map(Number); return i % n === k; });
  console.error('pages', pages.length); const seen = new Set();
  for (const theme of themes) {
    await p.setViewportSize({ width: 1440, height: 900 }); await openRail();
    await setTheme(theme);
    for (const href of (pages.length ? pages : [null])) {
      await p.setViewportSize({ width: 1440, height: 900 }); await openRail();
      if (href) { await p.locator(`[data-testid="stSidebarNavLink"][href="${href}"]`).first().evaluate(e => e.click()); await idle(); }
      const pg = href ? href.replace(/^.*\//, '') || 'home' : 'app';
      for (const w of widths) {
        await p.setViewportSize({ width: w, height: 900 }); await p.waitForTimeout(800); if (w < 1024) await closeRail(); else await openRail();
        const tabs = await p.evaluate(() => [...document.querySelectorAll('[data-testid="stMain"] [role="tab"]')].filter(t => t.offsetParent).map(t => t.innerText.trim()));
        for (const t of (tabs.length ? tabs : [''])) {
          seen.add(pg + (t ? ' / ' + t : ''));
          if (t) { await p.locator('[data-testid="stMain"] [role="tab"]', { hasText: t }).first().evaluate(e => e.click()).catch(() => {}); await p.waitForTimeout(600); }
          const r = await p.evaluate(CHECK); for (const f of r.F) out({ stage: 'app', theme, w, page: pg, tab: t, ...f });
          if (theme === themes[0] && w === widths[0]) for (const f of await drawn(p, cdp)) out({ stage: 'app', theme, w, page: pg, tab: t, ...f });
        }
      }
    }
  }
  out({ done: true, seen: [...seen], errors: [...errs] });     // `seen` is what was looked at: a clean sheet of nothing reads the same as a clean app
  await b.close();
})().catch(e => { console.error(String(e).slice(0, 400)); process.exit(1); });
module.exports = { CHECK, drawn };

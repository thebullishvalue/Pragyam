// Parivar walker: open a family app, visit every page (st.navigation links, else st.tabs),
// screenshot each at full height, scan the text (page AND table iframes) for family defects,
// and optionally hover every chart.
//
//   NODE_PATH=$(npm root -g) node walk.js <port> <width> <height> <PAPER|SLATE> <outdir> <hover 0|1> [pages]
//
//   pages     optional comma list of page/tab names to visit (default: all)
//   (a page's own tabs are visited too, as "page / tab")
//   env RUN_LABEL  a button to press once before walking (e.g. "Run analysis"); RUN_WAIT ms at most (120000)
//   env SETTLE     ms to wait after each page change (default 9000), and then until the script has stopped (90 s at most)
//
// Output lines are "[WxH-THEME] <page> <check>: [...]". Silence means clean. Checks:
//   exc     Streamlit exceptions / error alerts          bad    nan, None, NaT, undefined, Traceback in text
//   hy      ASCII hyphen-minus signing a number          negz   a signed zero (−0.00, +0%)
//   iso     an ISO date in prose (tables may keep ISO; the footer's build stamp is expected)
//   f*      the same four checks inside table iframes    alerts every st.alert's text (read them)
//   over    an element past the viewport's right edge    clipped  text cut by overflow/ellipsis
//   tilted  date or name labels Plotly turned at a slant, because they did not fit
//   chartN  each distinct hover text (first 6), or NO HOVER; HOVER marks one with an ASCII minus or a nan
const { chromium } = require('playwright');
(async () => {
  const [port, w, h, theme, out, hov, only] = process.argv.slice(2);
  if (!out) { console.error('Give an output folder, outside any repository: node walk.js <port> <w> <h> <PAPER|SLATE> <outdir> <hover 0|1>'); process.exit(2); }
  const SETTLE = +(process.env.SETTLE || 9000);
  const b = await chromium.launch(); const p = await b.newPage({ viewport: { width: +w, height: +h } });
  const errs = []; p.on('pageerror', e => errs.push(String(e).slice(0, 200)));
  p.on('console', m => { if (m.type() === 'error' && !/favicon|Failed to load resource/.test(m.text())) errs.push('console: ' + m.text().slice(0, 200)); });
  await p.goto(`http://localhost:${port}`, { waitUntil: 'networkidle' }); await p.waitForSelector('[data-testid="stSidebarNavLink"], [data-baseweb="tab"], [data-testid="stSidebar"] [data-testid^="stBaseButton-primary"]', { timeout: +(process.env.LOAD || 90000) }).catch(() => console.log('NO PAGES, TABS OR RUN BUTTON within the wait: this walk is void'));
  await p.waitForTimeout(3000);      // a fixed wait here ended before an app that runs itself had drawn its pages
  const tag = `${w}x${h}-${theme}`;
  const openRail = async () => { const t = p.locator('[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"] button').first(); if (await t.count() && await t.isVisible()) { await t.click(); await p.waitForTimeout(800); } };
  const closeRail = async () => { if (+w > 900) return; if (!(await p.evaluate(() => { const s = document.querySelector('[data-testid="stSidebar"]'); return !!s && s.getAttribute('aria-expanded') === 'true'; }))) return; const c = p.locator('[data-testid="stSidebarCollapseButton"] button, [data-testid="stSidebarHeader"] button').first(); if (await c.count()) await c.evaluate(x => x.click()).catch(() => {}); await p.waitForTimeout(800); };
  await openRail();
  if (theme !== 'PAPER') { const t = p.getByRole('button', { name: new RegExp('^' + theme + '$', 'i') }).first(); if (await t.count()) { await t.evaluate(x => x.click()); await p.waitForTimeout(4000); } }
  if (process.env.RUN_LABEL) { const r = p.getByRole('button', { name: new RegExp('^' + process.env.RUN_LABEL + '$', 'i') }).first(); if (await r.count()) { await r.evaluate(x => x.click()); 
      // the pages say the run is done; a fixed wait walked the landing page alone when an app was slow, and said nothing
      await p.waitForSelector('[data-testid="stSidebarNavLink"], [data-testid="stMain"] [data-baseweb="tab"]', { state: 'attached', timeout: +(process.env.RUN_WAIT || 120000) }).catch(() => console.log(`[${tag}] VOID: no pages after the run`)); await p.waitForTimeout(4000); } else console.log(`[${tag}] RUN_LABEL not found`); }

  // Pages: st.navigation links (innerText carries the icon name first: keep the last line), else tabs.
  let mode = 'nav';
  let names = await p.$$eval('[data-testid="stSidebarNavLink"]', as => as.map(a => a.innerText.trim().split('\n').pop()));
  if (!names.length) { mode = 'tab'; names = await p.$$eval('[data-baseweb="tab"]', ts => ts.map(t => t.innerText.trim().split('\n').pop())); }
  if (!names.length) { mode = 'single'; names = ['(page)']; }
  if (only) names = names.filter(n => only.split(',').includes(n));

  const scan = async (label) => {
    const r = await p.evaluate(() => {
      const main = document.querySelector('[data-testid="stMain"]'); const txt = main.innerText;
      const ctx = (m) => txt.slice(Math.max(0, m.index - 30), m.index + 15).replace(/\n/g, ' ⏎ ');
      const U = a => [...new Set(a)].slice(0, 20);
      return {
        exc: [...main.querySelectorAll('[data-testid="stException"], [data-testid="stAlertContentError"]')].map(e => e.innerText.slice(0, 300)),
        bad: U([...txt.matchAll(/\b(nan|NaN|None|NaT|undefined|null|inf|Traceback|Error:|Exception)\b/g)].map(ctx)),
        hy: U([...txt.matchAll(/(^|[\s(\[:=,₹])-(\d[\d.,]*)/gm)].map(ctx)),
        negz: U([...txt.matchAll(/[−+-]0(\.0+)?(?![\d.])%?/g)].filter(m => !/\d/.test(txt[m.index - 1] || '')).map(ctx)),
        iso: U([...txt.matchAll(/(?<![\w-])\d{4}-\d{2}-\d{2}(?![\w-])/g)].map(ctx)),
        alerts: [...main.querySelectorAll('[data-testid="stAlert"]')].map(e => e.innerText.slice(0, 120)),
        over: U([...main.querySelectorAll('*')].filter(el => { const q = el.getBoundingClientRect(); return q.width && q.right > document.documentElement.clientWidth + 1 && !el.closest('.tt-track, .ticker, .tape') && getComputedStyle(el).position !== 'fixed'; }).map(el => (typeof el.className === 'string' ? el.className : el.tagName).slice(0, 50) + ' r=' + Math.round(el.getBoundingClientRect().right))),
        clipped: U([...main.querySelectorAll('*')].filter(el => !el.children.length && el.textContent.trim() && !/Press the down arrow|Selected date is/.test(el.textContent) && (() => { const cs = getComputedStyle(el); return (cs.overflow === 'hidden' || cs.textOverflow === 'ellipsis') && el.scrollWidth > el.clientWidth + 1; })()).map(el => el.textContent.trim().slice(0, 50))),
        docw: document.documentElement.scrollWidth,
      };
    });
    // Tables render in their own iframes: the page text above never contains them.
    const ft = [];
    for (const f of p.frames()) { if (f === p.mainFrame()) continue; const t = await f.evaluate(() => { if (!document.body) return ''; const c = document.body.cloneNode(true); c.querySelectorAll('script, style').forEach(x => x.remove()); return document.body.offsetParent === null && !document.body.innerText ? '' : (document.body.getClientRects().length ? document.body.innerText : c.textContent); }).catch(() => ''); if (t) ft.push(t); }
    const all = ft.join('\n'); const cx = (m) => all.slice(Math.max(0, m.index - 30), m.index + 15).replace(/[\n\t]/g, ' | ');
    const U = a => [...new Set(a)].slice(0, 20);
    r.fhy = U([...all.matchAll(/(^|[\s(\[:=,₹])-(\d[\d.,]*)/gm)].map(cx));
    r.fnegz = U([...all.matchAll(/[−+-]0(\.0+)?(?![\d.])%?/g)].filter(m => !/\d/.test(all[m.index - 1] || '')).map(cx));
    r.fbad = U([...all.matchAll(/\b(nan|NaN|None|NaT|undefined|null|inf|Traceback)\b/g)].map(cx));
    const tilted = await p.$$eval('[data-testid="stMain"] .js-plotly-plot', gs => gs.flatMap((g, i) => { const t = [...g.querySelectorAll('.xtick text')].filter(x => { const m = /rotate\((-?[\d.]+)/.exec(x.getAttribute('transform') || ''); return m && ![0, 90].includes(Math.abs(+m[1])); }); return t.length ? ['chart' + i + ' "' + t[0].textContent + '"'] : []; }));
    if (tilted.length) console.log(`[${tag}] ${label} tilted: ${JSON.stringify(tilted)}`);
    for (const k of ['exc', 'bad', 'hy', 'negz', 'iso', 'fhy', 'fnegz', 'fbad', 'alerts', 'over', 'clipped'])
      if (r[k].length) console.log(`[${tag}] ${label} ${k}:`, JSON.stringify(r[k]));
    if (r.docw > +w) console.log(`[${tag}] ${label} DOC WIDER ${r.docw}`);
  };
  const hoverAll = async (label) => {
    const charts = await p.$$('[data-testid="stMain"] .js-plotly-plot');
    for (let i = 0; i < charts.length; i++) {
      const c = charts[i]; if (!(await c.isVisible())) continue; await c.scrollIntoViewIfNeeded(); await p.waitForTimeout(300);
      const hm = await c.evaluate(el => el.layout && el.layout.hovermode);
      const seen = new Set();
      const look = async () => {
        await p.waitForTimeout(220);
        const t = await p.evaluate(() => [...document.querySelectorAll('.hoverlayer .hovertext, .hoverlayer .legend')].map(n => [...n.querySelectorAll('text')].map(x => x.textContent).join(' ')).filter(Boolean).join(' || '));
        if (t && !seen.has(t)) { seen.add(t); if (seen.size <= 6) console.log(`[${tag}] ${label} chart${i} (${hm}): ${t.slice(0, 260)}`); if (/(^|[^\w.\-])-\d|\bnan\b|\bNone\b|undefined/.test(t) && !/\d{4}-\d{2}/.test(t)) console.log(`[${tag}] ${label} chart${i} HOVER: ${t.slice(0, 160)}`); }
      };
      if (hm === 'closest' || await c.evaluate(el => !!el.querySelector('.slice'))) {   // closest-mode charts and tilings answer only on a mark: hover each bar/point
        const pts = await c.evaluate(el => [...el.querySelectorAll('.point path, .bars path, .points path, .slice path.surface, .pielayer .slice path')].slice(0, 60).map(x => { const q = x.getBoundingClientRect(); return [q.x + q.width / 2, q.y + q.height / 2, q.width]; }).filter(a => a[2] > 0));
        for (const [x, y] of pts) { await p.mouse.move(x - 3, y); await p.mouse.move(x, y); await look(); }      // two moves: a treemap answers the second
      }
      if (hm !== 'closest' || !seen.size) {      // a heatmap has no points: hover it on a grid as well
        const rects = await c.evaluate(el => [...el.querySelectorAll('.nsewdrag')].map(d => { const q = d.getBoundingClientRect(); return { x: q.x, y: q.y, width: q.width, height: q.height }; }));
        for (const bb of rects) { if (bb.width < 30) continue;
          for (const fx of [0.03, 0.2, 0.42, 0.6, 0.8, 0.97]) for (const fy of [0.15, 0.5, 0.85]) { await p.mouse.move(bb.x + bb.width * fx, bb.y + bb.height * fy); await look(); } }
      }
      if (!seen.size) console.log(`[${tag}] ${label} chart${i}: NO HOVER`);
      await p.mouse.move(2, 2);
    }
  };
  let k = 0, tabsSeen = 0;
  for (const n of names) {
    k++;
    if (mode === 'nav') await p.locator('[data-testid="stSidebarNavLink"]', { hasText: n }).first().evaluate(a => a.click());
    if (mode === 'tab') await p.locator('[data-baseweb="tab"]', { hasText: n }).first().evaluate(a => a.click());
    await p.waitForTimeout(mode === 'single' ? 1000 : SETTLE);
    // A page still computing was photographed half drawn, and its lower half called clean: wait until the script has stopped, two looks running.
    for (let still = 0, t0 = Date.now(); still < 2 && Date.now() - t0 < 90000;) { still = (await p.evaluate(() => { const a = document.querySelector('[data-test-script-state]'); return !!a && a.dataset.testScriptState === 'running'; })) ? 0 : still + 1; await p.waitForTimeout(500); }
    if (!(await p.evaluate(() => /\u00a9\s*20\d\d/.test((document.querySelector('[data-testid="stMain"]') || document.body).innerText)))) console.log(`[${tag}] ${n} unfinished: no footer, so what is below the last thing drawn was not looked at`);
    await closeRail(); await p.mouse.move(2, 2);
    // A page's own tabs are pages too: the walk used to see only the one that was open.
    const inner = mode === 'nav' ? await p.evaluate(() => [...document.querySelectorAll('[data-testid="stMain"] [role="tab"]')].filter(t => t.offsetParent).map(t => t.innerText.trim())) : [];
    for (const t of (inner.length ? inner : [''])) {
      if (t) { await p.locator('[data-testid="stMain"] [role="tab"]', { hasText: t }).first().evaluate(e => e.click()).catch(() => {}); await p.waitForTimeout(1500); }
      const label = t ? `${n} / ${t}` : n; tabsSeen += t ? 1 : 0;
      const full = await p.evaluate(() => document.querySelector('[data-testid="stMain"]').scrollHeight);
      // Streamlit scrolls stMain, not the page: fullPage screenshots show one viewport. Grow the viewport instead.
      await p.setViewportSize({ width: +w, height: Math.min(16000, Math.max(+h, full)) }); await p.waitForTimeout(2000);
      await p.screenshot({ path: `${out}/${tag}-${String(k).padStart(2, '0')}-${label.replace(/\W+/g, '_')}.png` });
      await p.setViewportSize({ width: +w, height: +h }); await p.waitForTimeout(1200);
      await scan(label);
      if (hov === '1') await hoverAll(label);
    }
  }
  console.log(`[${tag}] pages=${names.length} tabs=${tabsSeen} mode=${mode} ERRS`, JSON.stringify(errs));
  await b.close();
})();

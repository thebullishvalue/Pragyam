// Parivar touch: how each page behaves under a finger, with real touch events, on an upright tablet and a phone.
//
//   NODE_PATH=$(npm root -g) node touch.js <port> [sizes]        sizes default 820x1180,390x844
//   env ONLY_PAGE   visit only pages whose link contains this       env RAIL_DATE   as in sweep.js
//   env PAGES       addresses to open instead of the rail's links (Samhita: /overview,/holdings?share=1,/performance)
//   env TAB         press this tab or button first on each page (Vaaydo, Sanket: the one that holds the charts)
//   env MAIL, PASS  sign in first (Samhita, or any app with a password set in scratch)
//
// One JSON line per fault and page; the last line is {"done":true,"seen":{...}} with how many of each thing were tried.
// A thing with 0 seen was not checked. Checks (standards.md §19):
//   chart-holds-page   a finger moved up over a chart zooms it, or the page does not move as it does from the text beside it
//   tap-not-kept       a tap on a chart shows no figures, or they are gone within a second (five places are tried; on a chart
//                      that answers only on a mark, five misses are counted as tapsThatMetNoMark and left to the eye)
//   field-zooms-page   a field's type is under 16px: Safari on an iPhone or iPad enlarges the whole page and leaves it so
//   mark-lost          the chosen segment pressed again loses its mark (the page's first, and the rail's Paper and Slate)
//   developer-warning  Streamlit's own yellow box about a widget is on the page (a default and a session value for one control)
//   toolbar-pan-dead   Pan pressed in a chart's toolbar does not give the chart to the finger, or pressed again not the page back
//   close-hidden       the rail's close button is not there until a mouse passes over the rail
//   small-target       the button that opens the rail is under 44px
//   rail-stays-open    on a phone, choosing a page leaves the rail over it
const { chromium, devices } = require('playwright');
(async () => {
  const [port, sizes = '820x1180,390x844'] = process.argv.slice(2), seen = {}, b = await chromium.launch(); let bad = 0;
  const say = (at, check, more = {}) => { bad++; console.log(JSON.stringify({ at, check, ...more })); }, tick = k => { seen[k] = (seen[k] || 0) + 1; };
  const one = async s => { const [w, h] = s.split('x').map(Number), phone = w < 768;
    const c = await b.newContext({ viewport: { width: w, height: h }, isMobile: true, hasTouch: true, userAgent: devices[phone ? 'iPhone 13' : 'iPad Pro 11'].userAgent });
    const p = await c.newPage(), cdp = await c.newCDPSession(p);
    const busy = () => p.evaluate(() => !!document.querySelector('[data-testid="stStatusWidget"], [data-testid="stSpinner"], [data-testid="stSkeleton"], .progress-card'));
    const idle = async (ms = 240000) => { const t = Date.now(); await p.waitForTimeout(900); for (let n = 0; n < 3 && Date.now() - t < ms;) { n = await busy() ? 0 : n + 1; await p.waitForTimeout(400); } };
    const rail = open => p.evaluate(open => { const s = document.querySelector('[data-testid="stSidebar"]'); if (!s) return; const is = s.getAttribute('aria-expanded') === 'true'; if (is === open) return;
      (open ? document.querySelector('[data-testid="stExpandSidebarButton"]') : s.querySelector('[data-testid="stSidebarCollapseButton"] button'))?.click(); }, open).then(() => p.waitForTimeout(500));
    const finger = async (x, y, dy = 0, dx = 0) => { const at = (x, y) => [{ x, y, id: 1 }]; await cdp.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: at(x, y) });
      if (dy || dx) for (let i = 1; i <= 12; i++) { await cdp.send('Input.dispatchTouchEvent', { type: 'touchMove', touchPoints: at(x + dx * i / 12, y + dy * i / 12) }); await p.waitForTimeout(16); }
      else await p.waitForTimeout(60);   // a finger stays down that long: quicker, and the browser makes up another order of events
      await cdp.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] }); };
    await p.goto(`http://localhost:${port}/`, { waitUntil: 'domcontentloaded' }); await p.waitForSelector('[data-testid="stMain"]', { timeout: 90000 }); await idle();
    if (process.env.PASS) { const m = p.locator('input[type=text], input[autocomplete=username]'); if (process.env.MAIL) await m.first().fill(process.env.MAIL); await p.locator('input[type=password]').first().fill(process.env.PASS); for (const k of await p.locator('[data-testid="stCheckbox"] label').all()) await k.click().catch(() => {}); await p.locator('[data-testid="stFormSubmitButton"] button').first().click(); await p.waitForSelector('input[type=password]', { state: 'detached', timeout: 60000 }); await idle(); }
    // the rail's own two buttons, as a finger finds them
    await rail(false); const o = await p.locator('[data-testid="stExpandSidebarButton"]').boundingBox().catch(() => null);
    if (o) { tick('opener'); if (o.width < 43.5 || o.height < 43.5) say(s, 'small-target', { size: `${Math.round(o.width)}x${Math.round(o.height)}` }); }
    await rail(true); const shown = await p.evaluate(() => { const x = document.querySelector('[data-testid="stSidebar"][aria-expanded="true"] [data-testid="stSidebarCollapseButton"]'); return x && getComputedStyle(x).visibility; });
    if (shown) { tick('closer'); if (shown === 'hidden') say(s, 'close-hidden'); }
    if (process.env.RAIL_DATE) { const d = p.locator('[data-testid="stSidebar"] [data-testid="stDateInput"] input'); if (await d.count()) { await d.first().click(); await p.keyboard.press('Control+a'); await p.keyboard.type(process.env.RAIL_DATE); await p.keyboard.press('Enter'); await idle(); } }
    const run = p.locator('[data-testid="stSidebar"] [data-testid^="stBaseButton-primary"]'); if (await run.count()) { await run.first().evaluate(e => e.click()); await p.waitForTimeout(2500); await idle(); if (!process.env.PAGES) { await p.waitForSelector('[data-testid="stSidebarNavLink"]', { state: 'attached', timeout: 60000 }).catch(() => {}); await idle(); } }   // a run's own progress card can pause between two steps
    const own = process.env.PAGES && process.env.PAGES.split(','), pages = own || await p.evaluate(() => [...document.querySelectorAll('[data-testid="stSidebarNavLink"]')].map(a => a.getAttribute('href'))); let first = true;
    for (const pg of (pages.length ? pages : ['']).filter(x => !process.env.ONLY_PAGE || x.includes(process.env.ONLY_PAGE))) { const at = `${s} ${pg.replace(/^https?:..[^/]*/, '') || 'home'}`; tick('pages');
      if (own) { await p.goto(`http://localhost:${port}${pg}`, { waitUntil: 'domcontentloaded' }); await p.waitForTimeout(2500); await idle(90000); } else if (pg) { await rail(true); await p.locator(`[data-testid="stSidebarNavLink"][href="${pg}"]`).first().evaluate(e => e.click()); await idle(90000);
        if (phone && first) { tick('rail'); if (await p.evaluate(() => document.querySelector('[data-testid="stSidebar"]')?.getAttribute('aria-expanded') === 'true')) say(at, 'rail-stays-open'); } }
      await rail(false); if (process.env.TAB) { const t = p.locator('[data-testid="stMain"] :is([role=tab], button)', { hasText: new RegExp(process.env.TAB, 'i') }); if (await t.count()) { await t.first().evaluate(e => e.click()); await idle(90000); } }
      const small = await p.evaluate(() => { const f = [...document.querySelectorAll('input, textarea')].filter(e => !/checkbox|radio|file|range|hidden/.test(e.type) && !e.readOnly && e.getClientRects().length); return { n: f.length, bad: f.filter(e => parseFloat(getComputedStyle(e).fontSize) < 16).map(e => `${e.getAttribute('aria-label') || e.placeholder || e.type} ${getComputedStyle(e).fontSize}`) }; });
      seen.fields = (seen.fields || 0) + small.n; if (small.bad.length) say(at, 'field-zooms-page', { fields: small.bad.length, first: small.bad[0].slice(0, 40) });
      // the first charts in sight on the page
      const n = await p.locator('.js-plotly-plot .nsewdrag').count(); for (let i = 0, tried = 0; i < n && tried < 2; i++) { const d = p.locator('.js-plotly-plot .nsewdrag').nth(i); if (!await d.isVisible().catch(() => false)) continue;
        const kind = await d.evaluate(e => { const g = e.closest('.js-plotly-plot'); if (g.offsetWidth < 150) return ''; g.scrollIntoView({ block: 'center' }); return g._fullLayout.dragmode === undefined ? '' : 'xy'; }); if (!kind) continue; tried++; await p.waitForTimeout(400);
        const st = () => d.evaluate(e => { const g = e.closest('.js-plotly-plot'), L = g._fullLayout; return { top: document.querySelector('[data-testid="stMain"]').scrollTop, r: Object.keys(L).filter(k => /^[xy]axis\d*$/.test(k)).map(k => L[k].range.join()).join('|'), across: /^x/.test(L.hovermode || ''), hover: g.querySelectorAll('.hoverlayer > *').length, name: (g.closest('[class*="st-key-"]')?.className.match(/st-key-\S+/) || [''])[0] }; });
        const box = await d.boundingBox(); if (!box || box.y < 0 || box.y + box.height > h) continue; const x = box.x + box.width * .55, y = box.y + box.height * .6;
        // a tap: try along the plot, since a gap between two marks has nothing to show
        let got = 0, kept = 0; for (const [fx, fy] of [[.55, .6], [.3, .5], [.75, .85], [.15, .9], [.5, .3]]) { await finger(box.x + box.width * fx, box.y + box.height * fy); for (let k = 0; k < 6; k++) { got = Math.max(got, (await st()).hover); await p.waitForTimeout(30); } await p.waitForTimeout(900); kept = (await st()).hover; if (kept) break; }
        const a = await st(); tick(kept || got ? 'taps' : 'tapsThatMetNoMark'); if (!kept && (got || a.across)) say(at, 'tap-not-kept', { chart: a.name });
        const room = await p.evaluate(() => { const m = document.querySelector('[data-testid="stMain"]'); return [m.scrollTop, m.scrollHeight - m.clientHeight - m.scrollTop]; }); const dy = room[1] > 60 ? -90 : room[0] > 60 ? 90 : 0; if (!dy) continue;
        const b4 = await st(); await finger(x, y, dy); await p.waitForTimeout(700); const af = await st(); tick('swipes');
        if (b4.r !== af.r || Math.abs(af.top - b4.top) < 20) say(at, 'chart-holds-page', { chart: a.name, zoomed: b4.r !== af.r, moved: Math.round(af.top - b4.top) }); }
      // the chosen segment, pressed again
      for (const seg of (await p.locator('[data-testid="stMain"] [data-testid="stButtonGroup"]').all()).slice(0, 1)) { const on = seg.locator('button[data-testid$="Active"], button[aria-checked="true"]'); if (await on.count() !== 1 || !await on.isVisible()) continue; tick('segments');
        await on.scrollIntoViewIfNeeded(); await p.waitForTimeout(200); const q = await on.boundingBox(), word = (await on.innerText()).trim(); await finger(q.x + q.width / 2, q.y + q.height / 2); await p.waitForTimeout(600); await idle(60000); if (!await on.count()) say(at, 'mark-lost', { segment: word }); }
      const again = p.locator('[data-testid="stSidebar"] [data-testid="stButtonGroup"] button[data-testid$="Active"]'); if (first && await again.count() === 1) { tick('railSegments');
        await rail(true); await again.evaluate(e => e.click()); await p.waitForTimeout(700); await idle(60000); if (!await again.count()) say(at, 'mark-lost', { segment: 'the rail' }); await rail(false); }
      if (await p.evaluate(() => [...document.querySelectorAll('[data-testid="stAlert"]')].some(e => /Session State API|was created with a default/.test(e.innerText)))) say(at, 'developer-warning');
      const pan = p.locator('.js-plotly-plot .modebar-btn[data-val="pan"]').first(); if (first && await pan.count() && await pan.isVisible().catch(() => false)) { tick('toolbarPans');
        const g = pan.locator('xpath=ancestor::*[contains(@class,"js-plotly-plot")]'), X = () => g.evaluate(e => Object.keys(e._fullLayout).filter(k => /axis\d*$/.test(k)).map(k => (e._fullLayout[k].range || []).join()).join('|')); await g.evaluate(e => e.scrollIntoView({ block: 'center' })); await p.waitForTimeout(300);
        const go = async () => { await g.locator('.nsewdrag').first().evaluate(e => e.scrollIntoView({ block: 'center' })); await p.waitForTimeout(250); const q = await g.locator('.nsewdrag').first().boundingBox(), v = await X(); await finger(q.x + q.width * .4, q.y + q.height * .5, 0, 90); await p.waitForTimeout(500); return v !== await X(); };
        await pan.tap(); await p.waitForTimeout(300); const moves = await go(); await pan.scrollIntoViewIfNeeded(); await pan.tap(); await p.waitForTimeout(300); const after = await go(); if (!moves || after) say(at, 'toolbar-pan-dead', { moves, after }); }
      first = false; }
    await c.close(); };
  await Promise.all(sizes.split(',').map(s => one(s).catch(e => say(s, 'stopped', { error: String(e).slice(0, 160) }))));
  console.log(JSON.stringify({ done: true, faults: bad, seen })); await b.close(); process.exit(bad ? 1 : 0);
})();

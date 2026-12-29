// rail.js: the page list in the menu, measured at four sizes and both appearances (standards.md §16, "The page list").
//   node rail.js <port> [folder for screenshots]      env: RAIL_DATE, MAIL and PASS as in touch.js; ONE=1 for one size at a time (Nishkarsh, about two minutes)
// Fails on:
//   row-width     a page's row does not begin and end where the fields and buttons under it do (or, with none, the app's name)
//   title-inset   a group's title does not begin where the app's name does
//   open-mark     the open page is not told by both colour and weight, or its icon is not in the colour, or it has a bar at its edge
//   low-contrast  a page's name under 4.5:1 on its ground
//   row-height    a row under 32px with a mouse, 44px under a finger; or two heights in one list (a name on two lines may stand taller)
//   name-cut      a page's name is cut
//   line-unseen   the line under the list is there and cannot be seen (Streamlit draws it from the dark theme)
// Last line: {"done":true,"faults":n,"rows":n}. No rows is a list that was not reached, not a pass.
const { chromium, devices } = require('playwright');
const [, , port, out] = process.argv; let faults = 0, rows = 0;
const say = (at, check, x = {}) => { faults++; console.log(JSON.stringify({ at, check, ...x })); };
(async () => {
  const b = await chromium.launch();
  const measure = async ([w, h, touch, look]) => {
    const at = `${w}x${h} ${look}`, p = await (await b.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: 2, hasTouch: !!touch, isMobile: !!touch, ...(touch ? { userAgent: devices['iPad Pro 11'].userAgent } : {}) })).newPage();
    const ROW = '[data-testid="stSidebarNavLink"], .st-key-rail [data-testid^="stBaseButton-tertiary"]';
    const idle = async () => { for (let q = 0, i = 0; i < 250 && q < 4; i++) { await p.waitForTimeout(300); q = await p.evaluate(() => !!document.querySelector('[data-testid="stStatusWidget"], [data-stale="true"]')) ? 0 : q + 1; } };
    try {
      await p.goto(`http://localhost:${port}/`, { waitUntil: 'domcontentloaded' }); await p.waitForSelector('[data-testid="stMain"]', { timeout: 60000 }); await p.waitForTimeout(2500); await idle();
      if (process.env.PASS) { await p.locator('input[type=text], input[autocomplete=username]').first().fill(process.env.MAIL || ''); await p.locator('input[type=password]').first().fill(process.env.PASS); await p.locator('input[type=password]').first().press('Enter'); await p.waitForSelector('input[type=password]', { state: 'detached', timeout: 60000 }); await idle(); }
      await p.waitForSelector(ROW + ', [data-testid="stSidebar"] [data-testid^="stBaseButton-primary"]', { state: 'attached', timeout: 40000 });   // looked for too soon, Run was not there, and was never pressed
      const d = p.locator('[data-testid="stSidebar"] [data-testid="stDateInput"] input'); if (process.env.RAIL_DATE && await d.count()) { await p.evaluate(() => { const o = document.querySelector('[data-testid="stExpandSidebarButton"]'); if (o) o.click(); }); await p.waitForTimeout(700); await d.first().click(); await p.keyboard.press('Control+a'); await p.keyboard.type(process.env.RAIL_DATE); await p.keyboard.press('Enter'); await idle(); }
      if (!await p.locator(ROW).count()) { const run = p.locator('[data-testid="stSidebar"] [data-testid^="stBaseButton-primary"]'); if (await run.count()) await run.first().evaluate(e => e.click()); await p.waitForSelector(ROW, { state: 'attached', timeout: 90000 }); await idle(); }
      const sw = p.locator('[data-testid="stSidebar"] [data-testid="stButtonGroup"] button', { hasText: new RegExp(`^${look}$`, 'i') }); if (await sw.count()) { if (!/Active/.test(await sw.first().getAttribute('data-testid') || '')) { await sw.first().evaluate(e => e.click()); await p.waitForTimeout(1500); await idle(); } }
      else { const t = p.locator('button', { hasText: new RegExp(`^Switch to ${look}$`, 'i') }); if (await t.count()) { await t.first().evaluate(e => e.click()); await p.waitForTimeout(1500); await idle(); } }   // Samhita's is in the menu on one's name
      await p.evaluate(() => { const s = document.querySelector('[data-testid="stSidebar"]'), o = document.querySelector('[data-testid="stExpandSidebarButton"]'); if (s.getAttribute('aria-expanded') !== 'true' && o) o.click(); }); await p.mouse.move(w - 3, h - 3); await p.waitForTimeout(1100);
      const m = await p.evaluate(ROW => {
        const cv = document.createElement('canvas').getContext('2d', { willReadFrequently: true }), rgb = (...cs) => { cv.clearRect(0, 0, 1, 1); for (const c of cs) { cv.fillStyle = c; cv.fillRect(0, 0, 1, 1); } return [...cv.getImageData(0, 0, 1, 1).data].slice(0, 3); };
        const lum = c => { const f = c.map(v => (v /= 255) <= .04045 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4); return .2126 * f[0] + .7152 * f[1] + .0722 * f[2]; }, con = (a, b) => { const x = lum(a), y = lum(b); return (Math.max(x, y) + .05) / (Math.min(x, y) + .05); };
        const under = e => { const g = []; for (; e; e = e.parentElement) g.unshift(getComputedStyle(e).backgroundColor); return g; }, box = e => { const r = e.getBoundingClientRect(); return { x: Math.round(r.x * 2) / 2, r: Math.round(r.right * 2) / 2, h: Math.round(r.height) }; }, bar = document.querySelector('[data-testid="stSidebar"]');
        const words = e => [...e.querySelectorAll('p, span')].filter(x => !x.closest('[data-testid="stIconMaterial"]') && x.textContent.trim() && !x.querySelector('p, span, [data-testid]')).pop() || e;
        const list = [...document.querySelectorAll(ROW)].map(e => { const t = words(e), s = getComputedStyle(t), i = e.querySelector('[data-testid="stIconMaterial"]'), g = under(e); return { ...box(e), name: t.textContent.trim(), open: e.getAttribute('aria-current') === 'page' || !!e.closest('[class*="-on"]'), colour: rgb(...g, s.color).join(), weight: s.fontWeight, icon: i && rgb(...g, getComputedStyle(i).color).join(), edge: parseFloat(getComputedStyle(e).borderLeftWidth) || 0, ratio: Math.round(con(rgb(...g), rgb(...g, s.color)) * 10) / 10, lines: Math.round(t.getBoundingClientRect().height / (parseFloat(s.lineHeight) || 20)), cut: t.scrollWidth > t.clientWidth + 1 && getComputedStyle(t).display !== 'inline' }; });
        const like = [...bar.querySelectorAll('[data-testid="stSidebarUserContent"] :is([data-baseweb="select"] > div, [data-testid="stButtonGroup"], [data-testid^="stBaseButton"]:not([data-testid*="tertiary"]), [data-testid="stPopoverButton"])')].filter(e => e.getBoundingClientRect().width > 100 && !e.closest('[data-testid="stButtonGroup"] *')).map(box);
        const brand = bar.querySelector('.nav-brand > *'), line = bar.querySelector('[data-testid="stSidebarNavSeparator"]'), ls = line && getComputedStyle(line), g = under(bar);
        return { ground: rgb(...g).join(), list, like: like[0], brand: brand && box(brand), name: (() => { const n = bar.querySelector('.nav-brand'), c = n && n.querySelector('.tagline'), u = bar.querySelector('[data-testid="stSidebarHeader"] button'); if (!c || !u) return null; const lie = e => { const o = document.createRange(); o.selectNodeContents(e); return [...o.getClientRects()].filter(r => r.width); }, a = [...lie(n.querySelector('.mark')), ...lie(c)]; return { gap: Math.round(u.getBoundingClientRect().left - Math.max(...a.map(r => r.right))), lines: Math.round(c.getBoundingClientRect().height / parseFloat(getComputedStyle(c).lineHeight)) }; })(),
          titles: [...bar.querySelectorAll('[data-testid="stNavSectionHeader"]')].map(e => ({ name: e.innerText.trim(), x: Math.round((e.getBoundingClientRect().x + parseFloat(getComputedStyle(e).paddingLeft)) * 2) / 2 })), line: ls && ls.display !== 'none' && parseFloat(ls.borderBottomWidth) > 0 ? Math.round(con(rgb(...g), rgb(...g, ls.borderBottomColor)) * 100) / 100 : null };
      }, ROW);
      rows += m.list.length; const open = m.list.filter(x => x.open), rest = m.list.filter(x => !x.open), one = m.list[0], like = m.like || (m.brand && { x: m.brand.x, r: one && one.r });
      if (one && like && (Math.abs(one.x - like.x) > 1 || Math.abs(one.r - like.r) > 1)) say(at, 'row-width', { row: [one.x, one.r], field: [like.x, like.r] });
      for (const t of m.titles) if (m.brand && Math.abs(t.x - m.brand.x) > 1) say(at, 'title-inset', { title: t.name, x: t.x, name: m.brand.x });
      if (m.name && (m.name.gap < 12 || m.name.lines !== 1)) say(at, 'name-over-rail', m.name);   // the line under the name broke in two, up to 5px from the button
      if (open.length !== 1) say(at, 'open-mark', { open: open.length }); else if (rest.length && (open[0].colour === rest[0].colour || open[0].weight === rest[0].weight || open[0].icon === rest[0].icon || open[0].edge)) say(at, 'open-mark', { open: open[0], rest: rest[0] });
      for (const x of m.list) { if (x.ratio < 4.5) say(at, 'low-contrast', { name: x.name, ratio: x.ratio }); if (x.cut) say(at, 'name-cut', { name: x.name }); }
      const hs = [...new Set(m.list.map(x => x.h))]; if (hs.some(x => x < (touch ? 44 : 32)) || new Set(m.list.filter(x => x.lines < 2).map(x => x.h)).size > 1) say(at, 'row-height', { heights: hs });
      if (m.line !== null && m.line < 1.2) say(at, 'line-unseen', { ratio: m.line });
      console.log(JSON.stringify({ at, ground: m.ground, rows: m.list.length, height: hs, row: one && [one.x, one.r], titles: m.titles.length, open: open[0] && [open[0].name, open[0].ratio, open[0].weight] }));
      if (out) await p.screenshot({ path: `${out}/rail-${port}-${w}.png`, clip: { x: 0, y: 0, width: Math.min(w, 270), height: h } });
    } catch (e) { say(at, 'stopped', { error: String(e).slice(0, 200) }); }
  };
  // one first: four at once each ran the app's whole analysis, and none was ready in time
  await measure([1440, 1040, 0, 'Paper']); const rest = [[1280, 800, 0, 'Slate'], [820, 1180, 1, 'Paper'], [390, 844, 1, 'Slate']];
  if (process.env.ONE) for (const x of rest) await measure(x); else await Promise.all(rest.map(measure));
  await b.close(); console.log(JSON.stringify({ done: true, faults, rows }));
})();

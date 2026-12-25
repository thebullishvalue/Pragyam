// Parivar turn: load as a tablet held upright, turn it to landscape, and compare with a page loaded in landscape.
//
//   NODE_PATH=$(npm root -g) node turn.js <port> [page,page] [widths]      widths default 744x1133,834x1194,1024x1366
//
// One line per page and size: SAME, or DIFF with what differs; VOID if a page never drew. It turns once after
// loading and once while loading (1.5s in). Blank space at the side of a wrapped row is sweep.js's row-not-filled.
// A real iPad can keep its old zoom or sideways scroll, which no engine here shows: the turn guard in ui/theme.py is
// for that, and only a device proves it. This checks the guard is on the page and leaves the viewport line as it was.
const { chromium, devices } = require('playwright');
(async () => {
  const [port, pages = '', sizes = '744x1133,834x1194,1024x1366'] = process.argv.slice(2); const b = await chromium.launch(); let bad = 0;
  const M = () => { const o = {}; for (const e of document.querySelectorAll('[data-testid="stSidebar"], [data-testid="stMain"], [data-testid="stMain"] :is(.command-bar, .ticker, .notice, .metric-card, .js-plotly-plot, .main-svg, iframe, [class*="st-key-panel-"], [data-testid="stColumn"], [data-testid="stTabs"])')) {
      const r = e.getBoundingClientRect(); if (!r.width) continue; const k = [...e.classList].find(c => c.startsWith('st-key-')) || e.getAttribute('data-testid') || e.classList[0] || e.tagName; (o[k] = o[k] || []).push(Math.round(r.left) + '+' + Math.round(r.width)); }
    return { W: innerWidth, doc: document.documentElement.scrollWidth, drawn: !!document.querySelector('.command-bar, .panel-hdr, .notice, .metric-card, .system-panel'), guard: !!document.getElementById('turn-guard'), vp: (document.querySelector('meta[name=viewport]') || {}).content, o }; };
  const load = async (w, h, pg, turn) => { const c = await b.newContext({ viewport: { width: w, height: h }, isMobile: true, hasTouch: true, userAgent: devices['iPad Pro 11'].userAgent }); const p = await c.newPage();
    await p.goto(`http://localhost:${port}/${pg}`, { waitUntil: 'commit' }); if (turn === 'loading') { await p.waitForTimeout(1500); await p.setViewportSize({ width: h, height: w }); }
    await p.waitForSelector('.command-bar, .panel-hdr, .notice, .metric-card, .system-panel', { timeout: 60000 }).catch(() => {}); await p.waitForTimeout(3000);
    const still = async () => { let was = '', m; for (let i = 0, n = 0; i < 40 && n < 4; i++) { await p.waitForTimeout(500); m = await p.evaluate(M); const now = JSON.stringify(m); n = now === was ? n + 1 : 0; was = now; } return m; };   // until nothing has moved for 2s
    let m = await still(); if (turn === 'loaded') { await p.setViewportSize({ width: h, height: w }); await p.waitForTimeout(1000); m = await still(); } await c.close(); return m; };
  for (const pg of pages.split(',')) for (const s of sizes.split(',')) { const [w, h] = s.split('x').map(Number);
    const [f, a, l] = await Promise.all([load(h, w, pg), load(w, h, pg, 'loaded'), load(w, h, pg, 'loading')]);
    for (const [n, m] of [['after loading', a], ['while loading', l]]) { const d = Object.keys({ ...f.o, ...m.o }).filter(k => JSON.stringify(f.o[k]) !== JSON.stringify(m.o[k]));
      const verdict = !f.drawn || !m.drawn ? 'VOID' : d.length || m.doc > m.W || m.vp !== f.vp ? 'DIFF' : 'SAME'; if (verdict !== 'SAME' || !m.guard) bad++;
      console.log(`${pg || 'home'} ${s} turned ${n}: ${verdict}${m.guard ? '' : ' (no turn guard)'}${m.vp !== f.vp ? ' viewport left as ' + m.vp : ''}`, d.slice(0, 4).map(k => `${k} ${(f.o[k] || []).slice(0, 2)} -> ${(m.o[k] || []).slice(0, 2)}`).join(' | ')); } }
  await b.close(); process.exit(bad ? 1 : 0);
})();

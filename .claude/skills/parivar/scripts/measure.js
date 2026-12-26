// Measure elements in a running app: boxes, fonts, alignment. For "is X lined up with Y" questions,
// measure before and after a fix rather than judging a screenshot.
//
//   NODE_PATH=$(npm root -g) node measure.js <url> <width> <height> '<css selector>' [extra-css]
//
// Prints each match's top/bottom/left/right/height, font size and line height. extra-css is injected
// first, to try a candidate fix live before writing it.
const { chromium } = require('playwright');
(async () => {
  const [url, w, h, sel, css] = process.argv.slice(2);
  const b = await chromium.launch(); const p = await b.newPage({ viewport: { width: +w, height: +h } });
  await p.goto(url, { waitUntil: 'networkidle' }); await p.waitForTimeout(12000);
  if (css) await p.addStyleTag({ content: css });
  await p.waitForTimeout(800);
  const r = await p.$$eval(sel, els => els.map(e => { const q = e.getBoundingClientRect(); const cs = getComputedStyle(e);
    return { text: (e.innerText || '').trim().slice(0, 40), top: Math.round(q.top), bottom: Math.round(q.bottom), left: Math.round(q.left), right: Math.round(q.right), height: Math.round(q.height), font: cs.fontSize, line: cs.lineHeight }; }));
  console.log(JSON.stringify(r, null, 1));
  await b.close();
})();

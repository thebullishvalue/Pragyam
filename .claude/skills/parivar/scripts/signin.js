// Signing in with one password, and what the browser keeps (standards.md §22). For Nivesa and the Terminal.
//   node signin.js <port> <password> <cookie name>      the app runs with that password and scratch data
// OPEN='selector|selector' is pressed first where Sign out is behind a dialog (the Terminal).
const { chromium } = require('playwright');
const [port, pw, name] = process.argv.slice(2), url = `http://localhost:${port}/`;
let bad = 0; const say = (ok, what, more = '') => { if (!ok) bad++; console.log(ok ? 'ok  ' : 'FAIL', what, more); };
(async () => {
  const b = await chromium.launch();
  const fresh = async state => { const c = await b.newContext({ storageState: state }); return [c, await c.newPage()]; };
  const field = p => p.locator('input[type=password]');
  const where = p => p.waitForFunction(() => document.querySelector('input[type=password]') || document.querySelector('[data-testid=stSidebar] button, [data-testid=stTabs], .js-plotly-plot, .topbar'), null, { timeout: 40000 }).then(() => p.waitForTimeout(1500)).then(async () => await field(p).count() ? 'out' : 'in');
  const open = async p => { await p.goto(url); return where(p); };
  const cookie = async c => (await c.cookies()).find(x => x.name === name && x.value);
  const enter = async (p, tick) => { await field(p).fill(pw); if (tick) await p.getByText('Keep me signed in').click(); await p.getByRole('button', { name: 'Sign in' }).click(); await field(p).waitFor({ state: 'detached', timeout: 40000 }); await p.waitForTimeout(3500); };
  const leave = async p => {
    for (const s of (process.env.OPEN || '').split('|').filter(Boolean)) { await p.locator(s).first().evaluate(e => e.click()); await p.waitForTimeout(2500); }
    await p.evaluate(() => [...document.querySelectorAll('button')].find(x => /sign out/i.test(x.textContent)).click()); await field(p).waitFor({ timeout: 40000 }); await p.waitForTimeout(2500); };
  try {
    let [c, p] = await fresh();
    say(await open(p) === 'out', 'the form first');
    await field(p).fill('not it'); await p.getByRole('button', { name: 'Sign in' }).click(); await p.getByText('That password is not right').first().waitFor({ timeout: 20000 });
    say(!await cookie(c), 'a wrong password leaves nothing');
    await enter(p, false);
    let k = await cookie(c); say(k && k.expires === -1, 'not ticked: a cookie that goes with the browser', k && k.expires);
    say(k && Math.abs(+k.value.split('.')[0] - Date.now() / 1000 - 43200) < 60 && !k.value.includes(pw), 'its token lasts half a day');
    say(await open(p) === 'in', 'a refresh stays in');
    const two = await c.newPage(); say(await open(two) === 'in', 'a second tab is in');
    await leave(p); say(!await cookie(c), 'signing out clears it');
    await two.evaluate(() => (document.querySelector('[data-testid=stSidebar] button') || document.body).dispatchEvent(new Event('x'))); await two.waitForTimeout(2000);
    say(!await cookie(c), 'the other tab does not write it back');
    say(await open(p) === 'out', 'and a refresh asks again');
    await enter(p, true); k = await cookie(c);
    say(k && Math.abs(k.expires - Date.now() / 1000 - 30 * 86400) < 90, 'ticked: thirty days', k && Math.round((k.expires - Date.now() / 1000) / 86400));
    const [c2, p2] = await fresh(await c.storageState()); say(await open(p2) === 'in', 'a browser opened again is in');
    await p2.waitForTimeout(1500); const k2 = await cookie(c2); say(k2 && k2.value === k.value && k2.expires > 0, 'the cookie written again ends on the same day');
    const [c3, p3] = await fresh({ cookies: [{ ...k, value: k.value.slice(0, -4) + '0000' }], origins: [] }); say(await open(p3) === 'out', 'an altered cookie is refused');
  } catch (e) { say(false, 'stopped', String(e).slice(0, 300)); }
  await b.close(); console.log(bad ? `${bad} failed` : 'all well'); process.exit(bad ? 1 : 0);
})();

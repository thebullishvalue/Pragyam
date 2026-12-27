// What a reader sees while the app is updated (standards.md §24). Works on a copy; the app's own folder is only read.
//   node update.js <app dir> <entry> <port> [python] [seconds]
// 1. Four tabs keep reloading while every .py file is written again and again: no load may show an error.
//    STAY=5000 leaves each page open 5 s. Samhita needs it: Streamlit watches its code only once a page has finished.
// 2. VERSION in <version file> is raised (VERSION_FILE=path, found by itself if one file has it): the next load shows it.
const { chromium } = require('playwright'), fs = require('fs'), os = require('os'), path = require('path'), { spawn, execFileSync } = require('child_process');
const [dir, entry, port, py = 'python', secs = '26'] = process.argv.slice(2), SKIP = /^(docs|studies|research|tests|\.claude|data)\//;
(async () => {
  const at = fs.mkdtempSync(path.join(os.tmpdir(), 'update-'));
  const files = execFileSync('git', ['-C', dir, 'ls-files', '-co', '--exclude-standard', '-z']).toString().split('\0').filter(f => f && !/\.png$/.test(f) && fs.existsSync(path.join(dir, f)));
  for (const f of files) { fs.mkdirSync(path.dirname(path.join(at, f)), { recursive: true }); fs.copyFileSync(path.join(dir, f), path.join(at, f)); }
  const code = files.filter(f => f.endsWith('.py') && !SKIP.test(f)), log = fs.openSync(path.join(at, 'server.log'), 'w');
  const server = spawn(py, ['-m', 'streamlit', 'run', entry, '--server.port', port, '--server.headless', 'true', '--browser.gatherUsageStats', 'false'], { cwd: at, stdio: ['ignore', log, log] });
  const wait = ms => new Promise(r => setTimeout(r, ms)), url = `http://localhost:${port}/`;
  const b = await chromium.launch(); let ok = false;
  try {
    for (let i = 0; i < 60 && !ok; i++) ok = await fetch(url + '_stcore/health').then(r => r.ok, () => (wait(500))) === true;
    if (!ok) throw new Error('the server did not start');
    const errors = p => p.evaluate(() => [...document.querySelectorAll('[data-testid=stException]')].map(x => x.innerText.split('\n')[0].slice(0, 90)));
    const drawn = p => p.waitForFunction(() => document.querySelector('[data-testid=stException],.app-footer,.nav-brand'), null, { timeout: 15000 }).then(() => 1, () => 0);
    const end = Date.now() + secs * 1000, got = { loads: 0, blank: 0, bad: 0, errors: {} };
    const tabs = [0, 1, 2, 3].map(async i => {
      const p = await (await b.newContext()).newPage(); await wait(i * 150);
      while (Date.now() < end) {
        await p.goto(url, { waitUntil: 'domcontentloaded', timeout: 20000 }).catch(() => { });
        if (!await drawn(p)) got.blank++;
        await wait(+(process.env.STAY||150)); got.loads++;
        const e = await errors(p); if (e.length) { got.bad++; got.errors[e[0]] = (got.errors[e[0]] || 0) + 1; }
      }
    });
    await wait(4000);
    while (Date.now() < end - 3000) { for (const f of code) { fs.appendFileSync(path.join(at, f), '\n# again\n'); await wait(10); } await wait(300); }
    await Promise.all(tabs);
    console.log(JSON.stringify({ while_changing: got }));
    const V = /^(\s*(?:__version__|VERSION)\s*(?::\s*str\s*)?=\s*["']v?)\d+(\.\d+)+/m;
    const file = process.env.VERSION_FILE || code.find(f => V.test(fs.readFileSync(path.join(at, f), 'utf8')));
    if (file) {
      const p = await b.newPage(); await p.goto(url); await drawn(p); await wait(3000);
      fs.writeFileSync(path.join(at, file), fs.readFileSync(path.join(at, file), 'utf8').replace(V, (_m, head) => head + '9.9.9'));
      await wait(500); await p.goto(url); await drawn(p); await wait(3000);
      const e = await errors(p), seen = /9\.9\.9/.test(await p.evaluate(() => document.body.textContent)) || /9\.9\.9/.test(fs.readFileSync(path.join(at, 'server.log'), 'utf8'));
      console.log(JSON.stringify({ new_version_on_next_load: seen, file, errors: e }));
    }
    const said = fs.readFileSync(path.join(at, 'server.log'), 'utf8').split('Traceback').slice(1).map(x => (x.match(/^[A-Za-z_.]*(Error|Exception|Exit)\b.*$/m) || [''])[0].slice(0, 160));
    if (process.env.KEEP_LOG) fs.copyFileSync(path.join(at, 'server.log'), process.env.KEEP_LOG);
    console.log(JSON.stringify({ tracebacks_in_log: said.length, last: [...new Set(said)] }));
  } finally { await b.close(); server.kill(); await wait(800); fs.rmSync(at, { recursive: true, force: true }); }
})().catch(e => { console.error(String(e)); process.exit(1); });

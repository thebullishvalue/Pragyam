// Parivar turn guard: the fault of Chrome on an iPad, played on a page built like Streamlit's host with the app in its frame.
//
//   NODE_PATH=$(npm root -g) node turnguard.js <repo>/ui/theme.py
//
// The window is turned (outerWidth) and the page is not, as Chrome does there: the page must come to the window's size in one
// drawing ("draws" gives the ms and the size of each), follow it back, and leave a healthy turn alone. No server needed.
const {chromium}=require('playwright'),fs=require('fs'),http=require('http');const src=fs.readFileSync(process.argv[2],'utf8').replace(/\r/g,'');const G=src.split('_TURN_GUARD_JS = (')[1].split('\n)\n')[0].split('\n').slice(1).map(l=>l.trim().slice(1,-1)).join('');
const outer=`<!doctype html><meta name=viewport content="width=device-width,initial-scale=1,shrink-to-fit=no,user-scalable=no"><style>*{margin:0}html,body{height:100%}iframe{display:block;border:0;width:100%;height:100%}</style><iframe id=f src=/in></iframe>`;
const inner=`<!doctype html><style>html,body{height:100%;margin:0}</style><meta name=viewport content="width=device-width, initial-scale=1"><body><div class=stApp style="background:rgb(1,2,3)"></div><script>window.rs=0;window.log=[];new ResizeObserver(()=>log.push([Date.now(),innerWidth,document.documentElement.clientHeight])).observe(document.documentElement);addEventListener('resize',()=>rs++)</script><script>${G}</script></body>`;
const s=http.createServer((q,r)=>{r.setHeader('content-type','text/html');r.end(q.url.startsWith('/in')?inner:outer)}).listen(8799);
(async()=>{const b=await chromium.launch();let bad=0;
const run=async(name,steps,opt={})=>{const c=await b.newContext({viewport:{width:820,height:1040},hasTouch:true,isMobile:true});await c.addInitScript(()=>{const z={W:820,H:1180};if(window===top){window.__z=z;Object.defineProperty(window,'outerWidth',{get:()=>z.W});Object.defineProperty(window,'outerHeight',{get:()=>z.H})}});
 const p=await c.newPage();await p.goto('http://localhost:8799/'+(opt.q||''));await p.waitForTimeout(800);const fr=p.frames()[1];
 for(const [what,exp] of steps){const t0=await fr.evaluate(()=>{log.length=0;return Date.now()});if(what.win)await p.evaluate(([W,H])=>{__z.W=W;__z.H=H;if(!window.__quiet)dispatchEvent(new Event('orientationchange'))},what.win);if(what.page)await p.setViewportSize({width:what.page[0],height:what.page[1]});if(what.pre)await p.evaluate(what.pre);await p.waitForTimeout(what.t||2600);
  const g={outer:await p.evaluate(()=>document.documentElement.clientWidth),w:await fr.evaluate(()=>document.documentElement.clientWidth),h:await fr.evaluate(()=>document.documentElement.clientHeight),meta:await p.evaluate(()=>document.querySelector('meta').content.split(',')[0]),sc:await p.evaluate(()=>+visualViewport.scale.toFixed(2)),rs:await fr.evaluate(()=>rs),draws:JSON.stringify((await fr.evaluate(()=>log)).map(x=>[x[0]-t0,x[1],x[2]]))};
  const once=!what.win||name.includes('cannot')||JSON.parse(g.draws).length<=1;const ok=once&&Object.entries(exp).every(([k,v])=>typeof v==='string'?g[k]===v:Math.abs(g[k]-v)<6);if(!ok)bad++;console.log(ok?'ok  ':'BAD ',name,JSON.stringify(what),JSON.stringify(g),ok?'':'wanted '+JSON.stringify(exp));}
 if(opt.box)console.log(name,(await fr.evaluate(()=>document.getElementById('turn-check')?.textContent)||'no box').split('\n').pop(),await p.evaluate(()=>document.querySelector('iframe').style.cssText));await c.close()};
const DW='width=device-width';
await Promise.all([
run('stuck, then back',[[{win:[1180,820]},{w:1180,h:680,meta:'width=1180'}],[{win:[820,1180]},{w:820,h:1040,meta:DW}],[{win:[1180,820]},{w:1180,h:680}],[{win:[590,820]},{w:590,h:680}],[{win:[820,1180]},{w:820,h:1040,meta:DW}]],{q:'?turncheck',box:1}),
run('turned in the background, no event',[[{pre:()=>{window.__quiet=1},t:10},{}],[{win:[1180,820]},{w:1180}]]),
run('healthy turn',[[{win:[1180,820],page:[1180,680]},{w:1180,h:680,meta:DW}],[{win:[820,1180],page:[820,1040]},{w:820,h:1040,meta:DW}]]),
run('healthy but late by 300ms',[[{win:[1180,820],t:300},{}],[{page:[1180,680]},{w:1180,h:680}],[{win:[820,1180],page:[820,1040]},{w:820,h:1040,meta:DW}]]),
run('split view, stuck',[[{win:[590,1180]},{w:590,h:1040}],[{win:[820,1180]},{w:820,h:1040,meta:DW}]]),run('stuck, then the browser catches up',[[{win:[1180,820]},{w:1180,h:680}],[{page:[1180,680]},{w:1180,h:680}],[{win:[820,1180],page:[820,1040]},{w:820,h:1040,meta:DW}]]),
run('keyboard or bars: height only',[[{page:[820,700]},{w:820,h:700,meta:DW}],[{page:[820,1040]},{w:820,h:1040,meta:DW}]]),
run('width cannot be set',[[{pre:()=>{const m=document.querySelector('meta');const o=m.content;new MutationObserver(()=>{if(m.content!==o)m.content=o}).observe(m,{attributes:true})},t:10},{}],[{win:[1180,820],t:4000},{w:820,h:1040,meta:DW}]],{q:'?turncheck',box:1}),
]);await b.close();s.close();console.log(bad?bad+' BAD':'ALL OK');process.exit(bad?1:0)})()

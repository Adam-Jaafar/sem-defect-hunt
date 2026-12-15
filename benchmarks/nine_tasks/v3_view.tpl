<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>SEM field review · V3</title>
<style>
:root{--ink:#192d3d;--dim:#4e6472;--muted:#edf3f5;--rule:#cfdbdf;--teal:#066b69;--light:#e1f4f0;--rust:#a3381f;--paper:#fff;--dark:#122c3b}
*{box-sizing:border-box}body{margin:0;font:15px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif;color:var(--ink);background:#f5f7f8;font-variant-numeric:tabular-nums}
h1,h2,h3,p{margin:0}h1,h2,h3{letter-spacing:-.025em;line-height:1.18}h1{font-size:23px}h2{font-size:25px}h3{font-size:17px}button,select{font:inherit;font-size:14px;color:inherit;cursor:pointer;background:white;border:1px solid #b8c9d0;border-radius:5px;padding:7px 10px;max-width:100%}button:hover,select:hover{border-color:var(--teal);background:var(--light)}
button:disabled{opacity:.46;cursor:default;background:white;border-color:var(--rule)}button:focus-visible,select:focus-visible,input:focus-visible,[tabindex]:focus-visible{outline:3px solid #138795;outline-offset:2px}input{accent-color:var(--teal);margin:0}label{cursor:pointer}strong,button,b{font-weight:650}[hidden]{display:none!important}
.wrap{max-width:1376px;padding:0 clamp(14px,3.8vw,54px);margin:auto}
.row,.spread{display:flex;align-items:center;gap:10px;flex-wrap:wrap}.spread{justify-content:space-between}
header{background:var(--dark);color:white}header .wrap{padding-block:16px}header small{color:#c1d6dc}header svg{width:34px;stroke:#7ddfcf;fill:none}
small,.note{font-size:13px;color:var(--dim);line-height:1.47}.cap{font-size:11px;line-height:1.4;font-weight:700;color:var(--teal);letter-spacing:.105em;text-transform:uppercase}
.filters{background:white;border-bottom:1px solid var(--rule)}
.filters .wrap{display:grid;grid-template-columns:1.25fr 1.3fr 1fr .95fr .94fr;gap:14px;padding-block:14px 17px}
.filters label{min-width:0}label select{display:block;width:100%;margin-top:5px}
main.wrap{padding-block:20px 32px}.nav{gap:7px}.nav button{font-size:17px;line-height:1.1;padding-inline:11px}.nav select{width:162px}
#context{margin:10px 0 16px;color:var(--dim);font-size:14px}#context b{color:var(--ink)}
.badge{font-size:12px;color:#104e68;background:#e3eff6;font-weight:650;border:1px solid #cddfe7;border-radius:20px;padding:3px 9px}
.grid{display:grid;grid-template-columns:minmax(0,1.72fr) minmax(336px,1fr);gap:18px;align-items:start}
.stack{display:grid;gap:18px;min-width:0}
.panel{background:var(--paper);border-radius:9px;border:1px solid var(--rule);padding:18px;min-width:0}
#previews{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:14px 0}
.preview{padding:0;overflow:hidden;text-align:left;border:1px solid var(--rule);background:#fafcfc}
.preview[aria-pressed=true]{border-color:var(--teal);box-shadow:0 0 0 2px var(--teal);background:var(--light)}
.preview span{display:block;padding:6px 8px;font-size:13px}.preview small{display:block;font-weight:400;font-size:12px}
canvas{display:block;width:100%;height:auto;image-rendering:pixelated}canvas.map{image-rendering:auto}
.toggles{font-size:13px;color:var(--dim);gap:16px}.toggles label{display:flex;align-items:center;gap:6px}
.legend{color:var(--teal);font-size:19px;line-height:1}.legend.alt{color:#975213}
button.photo{width:100%;display:block;padding:0;overflow:hidden;border-radius:4px;border:0;cursor:zoom-in;background:var(--ink)}
.info{background:var(--muted);font-size:13px;padding:11px 12px;line-height:1.5;border-radius:5px;margin-top:12px}
.scroll{overflow:auto;margin-top:10px}table{font-size:13px;width:100%;text-align:left;border-collapse:collapse;white-space:nowrap}
td,th{border-bottom:1px solid #e1e9ec;padding:8px 8px 8px 6px}th{font-weight:650}thead{font-size:12px;color:var(--dim)}tr.current{background:var(--light)}tr.click:hover{background:#eef6f7;cursor:pointer}
#mobileOrder{display:none}table button{font-size:13px;border:0;background:transparent;padding:2px 4px;color:var(--teal);text-decoration:underline;text-underline-offset:3px}
.ok,.bad{color:var(--teal);font-weight:650}.bad{color:var(--rust)}.below{margin-top:10px}
.choice{display:flex;flex-wrap:wrap;gap:4px;margin:12px 0 8px}.choice button{padding:5px 10px;font-size:13px}button.tab[aria-pressed=true]{background:var(--dark);color:white;border-color:var(--dark)}
#detailHead{margin-bottom:8px}#detailHead strong{font-size:14px}
#mapBlock{margin-top:18px}.mapgrid{display:grid;grid-template-columns:1fr 1.15fr;gap:24px;align-items:start;margin-top:14px}
#mapNotes{line-height:1.6}#empty{padding:45px;text-align:center}#empty p{margin-bottom:14px}
footer{margin-top:20px;border-top:1px solid var(--rule);padding-top:14px}
dialog{background:white;color:var(--ink);border:0;border-radius:9px;padding:14px;width:min(94vw,1056px)}dialog::backdrop{background:#071421cc}dialog .frame{overflow:auto;max-height:76vh;background:#0b202a;margin-block:10px}dialog canvas{width:auto;max-width:100%;max-height:74vh;margin:auto}dialog canvas.large{width:160%;max-width:none;max-height:none;cursor:zoom-out}dialog canvas:not(.large){cursor:zoom-in}
@media(max-width:1050px){.grid{grid-template-columns:minmax(0,1.5fr) minmax(306px,1fr)}.panel{padding:14px}.wrap{padding-inline:20px}.filters .wrap{gap:8px}.preview span{padding-inline:5px}.grid,.stack{gap:12px}}
@media(max-width:880px){.grid,.mapgrid{grid-template-columns:1fr}.stack{display:contents}#resultsBlock{order:3}#detailBlock{order:2}.filters .wrap{grid-template-columns:repeat(6,1fr)}.filters label{grid-column:span 2}.filters label:nth-child(-n+2){grid-column:span 3}#detail{max-width:490px;margin:auto}.mapgrid{gap:12px}h2{font-size:21px}#detailHead{max-width:490px;margin:0 auto 8px}}
@media(max-width:540px){.wrap{padding-inline:12px}header small{display:none}.panel{padding:12px}#previews{grid-template-columns:repeat(2,1fr)}.filters .wrap{grid-template-columns:1fr 1fr}.filters label,.filters label:nth-child(-n+2){grid-column:span 1}.filters label:nth-child(2){grid-column:span 2;grid-row:1}.nav select{width:130px;padding-inline:6px}.nav{gap:5px}button,select{font-size:13px}.nav button{padding-inline:8px}.toggles{gap:10px}.cap{font-size:10px}.clock{display:none}}
@media(max-width:640px){
#resultsBlock table,#resultsBlock tbody{display:block}
#resultsBlock thead{position:absolute;width:1px;height:1px;clip-path:inset(50%);overflow:hidden}
#resultsBlock tbody tr{display:grid;grid-template-columns:1.15fr 1fr auto;align-items:center;border-top:1px solid var(--rule);padding:6px 4px}
#resultsBlock td,#resultsBlock th{border:none;padding:2px 4px}
#resultsBlock td:nth-child(2){grid-row:2;grid-column:1}
#resultsBlock td:nth-child(3)::before{content:'Pick '}
#resultsBlock td:nth-child(4){grid-row:2;grid-column:2}
#resultsBlock td:nth-child(5){grid-row:2;grid-column:3;text-align:right}
#resultsBlock td:nth-child(6){text-align:right}
#resultsBlock table button{padding-left:0}
#resultsBlock #mobileOrder{display:block}
}
</style>
</head>
<body>
<header><div class="wrap spread">
<div class="row"><svg aria-hidden="true" viewBox="0 0 36 36" stroke-width="2.2"><path d="M3 12V3H12M24 3H33V12M33 24V33H24M12 33H3V24"/><circle cx="18" cy="18" r="7"/><path d="M18 6V14M18 22V30M6 18H14M22 18H30"/></svg><h1>SEM field review <span style="color:#83e1d0">V3</span></h1></div>
<small id="summary"></small></div></header>
<div class="filters"><div class="wrap">
<label><span class="cap">Experiment</span><select id="panel"><option value="rotation">Synthetic rotation</option><option value="sandbox">Sandbox crops</option><option value="legacy">Legacy reference</option></select></label>
<label><span class="cap">Task</span><select id="task"></select></label>
<label><span class="cap">Method</span><select id="method"></select></label>
<label><span class="cap">Scene type</span><select id="type"><option value="">All scenes</option><option value="1">Target present</option><option value="0">Controls</option></select></label>
<label><span class="cap">Method result</span><select id="status"><option value="">All results</option><option value="0">Failed only</option><option value="1">Passed only</option><option value="diff">V3 results differ</option></select></label>
</div></div>
<main class="wrap">
<section id="empty" class="panel" hidden><p>No scenes match these filters on this task.</p><button id="reset">Show all scenes for this task</button></section>
<div id="case">
<div class="spread"><div class="row"><h2 id="title"></h2><span id="badge" class="badge"></span><small id="verdict"></small></div>
<div class="row nav"><small id="counter" aria-live="polite"></small><button id="prev" aria-label="Previous scene">←</button><select id="scene" aria-label="Choose a matching scene"></select><button id="next" aria-label="Next scene">→</button></div></div>
<p id="context"></p>
<div class="grid">
<div class="stack">
<section class="panel">
<div class="spread"><h3>Search previews</h3><small id="route"></small></div>
<div id="previews"></div>
<div class="row toggles">
<label><input id="ref" type="checkbox" checked><b class="legend">○</b> Reference</label>
<label><input id="pick" type="checkbox" checked><b class="legend alt">+</b> Detector pick</label>
<label id="showCrop"><input id="crop" type="checkbox" checked> Zoom boundary</label>
</div>
<p class="info" id="reference"></p>
</section>
<section class="panel" id="resultsBlock">
<div class="spread"><h3>Method comparison</h3><small id="tolerance"></small></div>
<div class="scroll" tabindex="0" role="region" aria-label="Method results"><small id="mobileOrder" style="font-size:12px">Visits · estimate · error</small>
<table><thead><tr><th>Method</th><th>Visits</th><th>Pick</th><th id="valueHead">Position (px)</th><th>Error</th><th>Result</th></tr></thead><tbody id="results"></tbody></table>
</div><p id="scoreNote" class="note below"></p>
</section>
</div>
<section class="panel" id="detailBlock">
<div class="spread"><h3 id="detailTitle"></h3><small id="detailStatus"></small></div>
<div class="choice" id="choice"></div>
<div id="detailHead" class="spread"><strong id="detailCaption"></strong><small id="width"></small></div>
<button class="photo" id="detail" aria-label="Enlarge detail"><canvas id="detailImg"></canvas></button>
<p class="note below" id="explain"></p>
</section>
</div>
<section class="panel" id="mapBlock">
<div class="spread"><h3>Sandbox stage map</h3><select id="source" aria-label="Source capture"></select></div>
<div class="mapgrid"><button class="photo" id="map" aria-label="Enlarge stage map"><canvas id="mapImg" class="map"></canvas></button>
<div><p class="note" id="mapNotes"></p>
<div class="scroll" tabindex="0"><table><thead><tr><th>Field</th><th>Source</th><th>Stage X (µm)</th><th>Stage Y (µm)</th></tr></thead><tbody id="locations"></tbody></table></div>
<p class="info" id="projected"></p></div></div>
</section>
</div>
<footer class="note"><b>About the images</b> &nbsp; V3 zoom (JEPA V3) can reframe the first visit on tasks 3, 4, 5 and 8. V3 fixed scale (Adaptive fixed) uses the same checks at 1×. Each search starts with four 48 × 48 px previews. Local coordinates use the original 96 × 96 px field, starting at (0, 0) in the upper left. Click a detail or map to enlarge it. Use ← and → to step through matching scenes. The viewer uses JPEG display copies. Scores and overlays come from the original run.</footer>
</main>
<dialog id="modal"><div class="spread"><h3 id="zoomTitle"></h3><div class="row"><button id="magnify">Enlarge</button><button id="close">Close</button></div></div>
<div class="frame"><canvas id="full"></canvas></div><small id="coords">Move over the image to inspect coordinates.</small></dialog>
<script>
const D=/*DATA*/;

'use strict';
const $ = id => document.getElementById(id);
const panel = () => $('panel').value, method = () => $('method').value;
const fmt = (x,n=2) => Number.isFinite(x) ? x.toFixed(n) : '—';
const compact = x => Number(x.toFixed(4)).toString();
const pair = (x,y,d=1) => `(${fmt(x,d)}, ${fmt(y,d)})`;
const pad = (n,l=2) => String(n).padStart(l,'0');
const have = p => Number.isFinite(p?.x) && Number.isFinite(p?.y) && p.x>=0 && p.y>=0;
const route = q => q.order.map(n=>'F'+n).join(' → ');
const option = (el,items,key) => {
  el.replaceChildren(...items.map(([k,label])=>new Option(label,k)));
  if (items.some(([k])=>String(k)===String(key))) el.value=key;
};
let matches=[], r, t, q, field, mode, source, atlas, map;
const isTilt=()=>r.task===9, mapped=()=>['sandbox','legacy'].includes(panel())&&!isTilt();
const nf = n => q.order.indexOf(n)+1;
const zoom = n => n===q.order[0] ? q.zoom||1 : 1;
const fullFrame=[0,0,96];
function view(n){
  if(zoom(n)===1)return fullFrame;
  const s=96/q.zoom;
  return [q.zx+.5-s/2,q.zy+.5-s/2,s];
}
function setup(){
  const all=D.groups[panel()];
  const tasks=[...new Set(all.map(x=>x.task))].sort((a,b)=>a-b);
  const names=D.methods.filter(m=>all[0].methods[m]);
  option($('task'),tasks.map(i=>[i,`${pad(i)} · ${D.tasks[i].name}`]),$('task').value);
  option($('method'),names.map(m=>[m,m]),method()||'V3 zoom');
  filter();
}
function filter(keep=false){
  const type=$('type').value, status=$('status').value;
  matches=D.groups[panel()].filter(x=>x.task===+$('task').value &&
    (type===''||Boolean(x.target)===Boolean(+type)) &&
    (status===''||(status==='diff'?x.methods['V3 zoom'].pass!==x.methods['V3 fixed scale'].pass:x.methods[method()].pass===Boolean(+status))));
  $('case').hidden=!matches.length;
  $('empty').hidden=!!matches.length;
  if(!matches.length)return;
  option($('scene'),matches.map(x=>[x.idx,`${pad(x.seq,3)} · ${x.target?'Target F'+x.target:'Control'}`]),keep?r?.idx:null);
  selectScene();
}
function selectScene(){
  const i=$('scene').selectedIndex;
  $('prev').disabled=i===0;
  $('next').disabled=i===matches.length-1;
  $('counter').textContent=`${i+1} of ${matches.length}`;
  r=matches[i];t=D.tasks[r.task];q=r.methods[method()];
  $('title').textContent=`${pad(r.task)} · ${t.name}`;
  $('badge').textContent=mapped()?'Sandbox crop':isTilt()?'Synthetic profile':'Synthetic scene';
  $('verdict').className=q.pass?'ok':'bad';
  $('verdict').textContent=method()+' · '+outcome(q);
  $('context').innerHTML=`<b>${t.goal}</b> &nbsp; ${mapped()?(r.target?'A simulated defect was added to a saved sandbox image.':'This control uses the sandbox image without an added target.'):r.target?'One field contains the target.':'This control has no target.'}`;
  $('route').textContent=`${method()} · ${route(q)}${q.order.length===1?' · stopped after one visit':''}`;
  $('showCrop').hidden=!(q.zoom>1);
  $('mapBlock').hidden=!mapped();
  if(mapped()){
    const keys=[...new Set(Object.values(t.fields).map(f=>f.frame))];
    option($('source'),keys.map(k=>[k,k+'.png']),t.fields[q.tile].frame);
  }
  comparison();
  atlas=new Image();
  atlas.onload=()=>{if(atlas.complete) draw()};
  atlas.src=r.im;
  selectField(q.tile);
}
const val=p=>t.measure?(Number.isFinite(p.value)?(isTilt()?fmt(p.value*180/Math.PI,3)+'°':fmt(p.value,3)+' µm'):'—'):have(p)?pair(p.x,p.y):'—';
const units=()=>t.measure?'%':' µm';
function outcome(p){
  if(!r.target)return p.alarm?'False alarm':'Quiet';
  return p.pass?'Pass':!p.alarm?'No alarm':p.tile!==r.target?'Wrong field':p.error==null?'No estimate':'Over limit';
}
function comparison(){
  $('reference').innerHTML=r.target?`<b>Reference · F${r.target}</b> &nbsp; ${val(r.ref)}${t.measure?' at '+pair(r.ref.x,r.ref.y):''} px`:'<b>Control</b> &nbsp; Any alarm counts as a failure.';
  $('tolerance').textContent=r.target?`${t.measure?'Relative':'Position'} error ≤ ${compact(t.tol)}${units()}`:'Expected result · no alarm';
  $('valueHead').textContent=t.measure?(isTilt()?'Taper':'Estimate'):'Position (px)';
  $('results').innerHTML=D.methods.filter(m=>r.methods[m]).map(m=>{
    const p=r.methods[m], valid=r.target && p.alarm && p.tile===r.target && Number.isFinite(p.error);
    return `<tr class="click ${m===method()?'current':''}"><th scope="row"><button data-m="${m}" aria-pressed="${m===method()}">${m}</button></th>
      <td>${route(p)}</td><td>F${p.tile}</td><td>${p.alarm?val(p):'—'}</td><td>${valid?fmt(p.error,3)+units():'—'}</td>
      <td class="${p.pass?'ok':'bad'}">${outcome(p)}</td></tr>`;
  }).join('');
  for (const tr of $('results').rows)tr.onclick=()=>{
    const m=tr.querySelector('button').dataset.m;
    if(m===method())return;
    $('method').value=m;
    if(['1','0'].includes($('status').value) && r.methods[m].pass!==q.pass)$('status').value='';
    filter(true);
  };
  $('scoreNote').textContent='Select a method to inspect its route. '+(r.target?'Errors are shown only for alarms in the reference field. ':'')+
    (r.methods.ChatGPT?'ChatGPT selected two previews. A shared detector read the details.':panel()==='confirm'?'Confirmation uses independent synthetic scenes and the three frozen policies.':'ChatGPT did not review this panel.');
}
function selectField(n){
  field=n;
  mode=zoom(n)>1?'zoom':'full';
  if(mapped()){
    source=t.fields[n].frame;
    $('source').value=source;
    loadMap();
  }
  draw();
}
function sig(p,context,point,size,ref=false){
  if(!have(p)||!$(ref?'ref':'pick').checked)return;
  const [x,y]=point;
  context.save();
  context.beginPath();
  if(ref)context.arc(x,y,size*1.23,0,2*Math.PI);
  else{
    context.moveTo(x-size,y);context.lineTo(x+size,y);
    context.moveTo(x,y-size);context.lineTo(x,y+size);
  }
  context.strokeStyle='#0c1c27';context.lineWidth=size*.37;context.stroke();
  context.strokeStyle=ref?'#71ffe1':'#ffbc68';context.lineWidth=size*.2;context.stroke();
  context.restore();
}
function boundary(context,x,y,w){
  context.save();context.lineWidth=2;context.strokeStyle='#0b1b29';context.strokeRect(x,y,w,w);
  context.lineWidth=1.2;context.strokeStyle='#fff';context.setLineDash([3,1.6]);context.strokeRect(x,y,w,w);
  context.restore();
}
function paint(canvas,n,kind){
  const c=canvas.getContext('2d'), preview=kind==='preview', tilted=kind==='tilt';
  const [x,y,w]=kind==='zoom'?view(n):fullFrame;
  const u=(n-1)*96;
  canvas.width=canvas.height=preview?384:768;
  c.imageSmoothingEnabled=false;
  c.scale(canvas.width/96,canvas.height/96);
  if(preview){
    c.drawImage(atlas,u/2,96,48,24,0,0,96,48);
    c.drawImage(atlas,192+u/2,96,48,24,0,48,96,48);
  }else if(kind==='zoom')c.drawImage(atlas,0,120,96,96,0,0,96,96);
  else c.drawImage(atlas,u+x,(tilted?120:0)+y,w,w,0,0,96,96);
  if(tilted)return;
  if(zoom(n)>1&&kind!=='zoom'&&$('crop').checked)boundary(c,...view(n));
  const pos=p=>[(p.x+.5-x)*96/w,(p.y+.5-y)*96/w];
  if(n===r.target)sig(r.ref,c,pos(r.ref),5.6,true);
  if(n===q.tile)sig(q,c,pos(q),5.0);
}
function draw(){
  if(!atlas?.naturalWidth)return;
  const controls=[];
  for(let n=1;n<=4;n++){
    const b=document.createElement('button'),visit=nf(n);
    b.className='preview';
    b.setAttribute('aria-pressed',n===field);
    b.innerHTML=`<canvas></canvas><span>F${n}${q.tile===n?' · Pick':''}<small>${visit?'Visit '+visit+' · '+zoom(n)+'×':'Unvisited'}</small></span>`;
    b.onclick=()=>{selectField(n);$('previews').children[n-1].focus({preventScroll:true})};
    paint(b.firstChild,n,'preview');
    controls.push(b);
  }
  $('previews').replaceChildren(...controls);
  detail();
  if(mapped())stage();
}
function detail(){
  const n=field,visit=nf(n),alt=mode==='tilt',z=mode==='zoom'?q.zoom:1;
  const seen=alt?q.tile===n:!!visit&&zoom(n)===z;
  $('detailTitle').textContent=`Field ${n}${q.tile===n?' · Detector pick':''}`;
  $('detailStatus').textContent=seen?'Exposed':'For review only';
  const actions=[['full',isTilt()?'30° profile':'Full field']];
  if(zoom(n)>1)actions.push(['zoom',q.zoom+'× exposure']);
  if(isTilt())actions.push(['tilt','45° profile']);
  $('choice').hidden=actions.length<2;
  $('choice').innerHTML=actions.map(([key,name])=>`<button class="tab" data-view="${key}" aria-pressed="${mode===key}">${name}</button>`).join('');
  for(const b of $('choice').children)b.onclick=()=>{mode=b.dataset.view;detail();$('choice').querySelector('[aria-pressed=true]').focus({preventScroll:true})};
  $('detailCaption').textContent=alt?'45° tilt':visit&&!seen?'Full field · 1×':visit?`Visit ${visit} · ${isTilt()?'30° tilt':z+'×'}`:'Unvisited field';
  $('width').textContent=`${compact(t.scale*96/z)} µm wide`;
  paint($('detailImg'),n,mode);
  const lines=[];
  if(!seen)lines.push(!visit?'Only the preview was used.':alt?'The 45° exposure was taken only for the detector pick.':'The detector saw only the marked crop.');
  if(z>1)lines.push(`Reframed at ${pair(q.zx,q.zy)} px. This simulated zoom resamples the same 96 px field.`);
  if(alt)lines.push('Location marks refer to 30° only.');
  else if(n===q.tile)lines.push(`${q.alarm?'Alarm':'No alarm'}${have(q)?' · candidate '+pair(q.x,q.y)+' px':''}.`);
  if(isTilt()&&!alt)lines.push('The detector also used a 45° profile of its pick.');
  lines.push(`Scene index ${r.idx}${r.card?' · blind card '+r.card:''}`);
  $('explain').textContent=lines.join(' ');
}

function loadMap(){
  map=new Image();
  map.onload=()=>{if(mapped()&&map.complete)stage()};
  map.src=D.frames[source];
}
function stage(){
  if(!map?.naturalWidth)return;
  const canvas=$('mapImg'),c=canvas.getContext('2d');
  canvas.width=1024;canvas.height=768;
  c.drawImage(map,0,0);
  const entries=Object.entries(t.fields);
  const delta=(f,p)=>[(f.swap?p.y:p.x)-47.5,(f.swap?p.x:p.y)-47.5].map(d=>d*f.scale);
  const rows=[];
  for(const [key,f] of entries){
    const n=Number(key),current=n===field;
    rows.push(`<tr class="click ${current?'current':''}"><th><button data-n="${n}">F${n}</button></th><td>${f.frame}</td><td>${fmt(f.x,3)}</td><td>${fmt(f.y,3)}</td></tr>`);
    if(f.frame!==source)continue;
    const s=f.scale*96/f.raw_scale;
    const x=f.u+.5-s/2,y=f.v+.5-s/2;
    c.strokeStyle='#0b2030';c.lineWidth=8;c.strokeRect(x,y,s,s);
    c.strokeStyle=current?'#85f4ff':'#fff';c.lineWidth=current?5:3;c.strokeRect(x,y,s,s);
    if(zoom(n)>1&&$('crop').checked){
      const [u,v,w]=view(n),ratio=f.scale/f.raw_scale;
      c.save();
      c.translate(x,y);c.scale(ratio,ratio);
      boundary(c,f.swap?v:u,f.swap?u:v,w);
      c.restore();
    }
    const tx=s>145?x+28:f.u,ty=s>145?y+28:y>=58?y-31:y+28;
    c.beginPath();c.arc(tx,ty,23,0,Math.PI*2);c.fillStyle=current?'#85f4ff':'#0b2030';c.fill();
    c.lineWidth=2;c.strokeStyle=current?'#0b2030':'#fff';c.stroke();
    c.font='bold 30px Arial';c.textAlign='center';c.fillStyle=current?'#0b2030':'white';c.fillText(key,tx,ty+10);
    const pos=p=>{const [dx,dy]=delta(f,p);return [f.u+.5+dx/f.raw_scale,f.v+.5+dy/f.raw_scale]};
    if(r.target===n)sig(r.ref,c,pos(r.ref),14,true);
    if(q.tile===n)sig(q,c,pos(q),13);
  }
  $('locations').innerHTML=rows.join('');
  for(const tr of $('locations').rows)tr.onclick=()=>selectField(+tr.querySelector('button').dataset.n);
  $('mapNotes').textContent='The boxes show the crop footprints in the contrast-adjusted source frame. Select a field to see its source. Stage coordinates refer to the center of each crop. '+(t.fields[1].swap?'The local image is transposed relative to this frame. ':'')+'The source contains no added targets.';
  const projected=(p,n)=>{
    const f=t.fields[n],[dx,dy]=delta(f,p);
    return `F${n} · ${pair(f.x-dx,f.y-dy,3)} µm`;
  };
  const loc=[];
  if(r.target)loc.push(`<b>Projected reference</b> &nbsp; ${projected(r.ref,r.target)}`);
  if(have(q))loc.push(`<b>Projected ${q.alarm?'alarm':'candidate'}</b> &nbsp; ${projected(q,q.tile)}`);
  $('projected').hidden=!loc.length;
  $('projected').innerHTML=loc.join('<br>');
}
function openImage(isMap){
  const c=$('full'),img=$(isMap?'mapImg':'detailImg');
  c.width=img.width;c.height=img.height;c.className=isMap?'map':'';
  c.getContext('2d').drawImage(img,0,0);
  $('zoomTitle').textContent=isMap?source+'.png · stage projection':`F${field} · ${$('detailCaption').textContent}`;
  $('magnify').textContent='Enlarge';
  $('coords').textContent='Move over the image to inspect coordinates.';
  $('modal').showModal();
  c.onpointermove=e=>{
    const box=c.getBoundingClientRect(),u=(e.clientX-box.left)/box.width,v=(e.clientY-box.top)/box.height;
    if(isMap){
      const f=Object.values(t.fields).find(f=>f.frame===source);
      $('coords').textContent=`Stage ${pair(f.x-(1024*u-f.u-.5)*f.raw_scale,f.y-(768*v-f.v-.5)*f.raw_scale,3)} µm`;
    }else{
      const [x,y,s]=mode==='zoom'?view(field):fullFrame;
      $('coords').textContent=`F${field} · ${pair(Math.floor(x+s*u),Math.floor(y+s*v),0)} px`;
    }
  };
}
function step(d){
  const j=$('scene').selectedIndex+d;
  if(j<0||j>=matches.length)return;
  $('scene').selectedIndex=j;selectScene();
}
$('magnify').onclick=$('full').onclick=()=>{
  const big=$('full').classList.toggle('large');
  $('magnify').textContent=big?'Fit':'Enlarge';
};
$('close').onclick=()=>$('modal').close();
$('panel').onchange=setup;
$('task').onchange=()=>filter();
for(const id of ['type','status','method'])$(id).onchange=()=>filter(true);
$('scene').onchange=selectScene;
$('prev').onclick=()=>step(-1);$('next').onclick=()=>step(1);
$('source').onchange=()=>{source=$('source').value;loadMap()};
$('detail').onclick=()=>openImage(false);$('map').onclick=()=>openImage(true);
for(const id of ['ref','pick','crop'])$(id).onchange=draw;
$('reset').onclick=()=>{$('status').value=$('type').value='';filter()};
document.addEventListener('keydown',e=>{
  if(e.altKey||e.metaKey||e.ctrlKey||$('modal').open||e.target.matches('input,select'))return;
  if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();step(e.key==='ArrowLeft'?-1:1)}
});
if(D.groups.confirm)$('panel').add(new Option('Confirmation','confirm'),1);
const total=Object.values(D.groups).reduce((n,group)=>n+group.length,0);
$('summary').textContent=`${total.toLocaleString('en-US')} scenes   ·   9 tasks   ·   Offline viewer`;
setup();

</script></body></html>

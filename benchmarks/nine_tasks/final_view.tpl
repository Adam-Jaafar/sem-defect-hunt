<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>SEM defect review · Local comparison</title>
<style>
:root{--ink:#172f3e;--sub:#4f6474;--rule:#d6e0e5;--pale:#f4f8f9;--teal:#09675f;--wash:#e2f4ee;--bad:#a43d21;--pink:#fff0e9;--blue:#125ba0;--plum:#793f85;--a:#68dcff;--b:#ffb669;--truth:#7aff9e}
*{box-sizing:border-box}body{margin:0;background:#fff;color:var(--ink);font:15px/1.44 -apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif;font-variant-numeric:tabular-nums}body:has(dialog[open]){overflow:hidden}
button,select,a.download{color:inherit;border:1px solid #bdcdd4;background:#fff;border-radius:5px;padding:7px 11px;font:inherit;font-size:14px;font-weight:550;line-height:1.4;cursor:pointer;text-decoration:none;max-width:100%}
button:hover,select:hover,a.download:hover{background:#edf6f7;border-color:var(--teal)}button:disabled{opacity:.48;cursor:auto}button:focus-visible,select:focus-visible,a:focus-visible,input:focus-visible,[tabindex]:focus-visible{outline:3px solid #147ace;outline-offset:3px;z-index:3}
input{margin:0;accent-color:var(--teal)}label{display:inline-flex;gap:7px;align-items:center;cursor:pointer;font-size:14px}
h1,h2,h3,h4,p,figure,dl,dd{margin:0}h1,h2,h3,h4{line-height:1.2;letter-spacing:-.022em}h1{font-size:26px}h2{font-size:25px}h3{font-size:19px}h4{font-size:15px}b,strong{font-weight:650}
small,.note{font-size:13px;line-height:1.5;color:var(--sub)}.note b{color:var(--ink)}.tiny{font-size:12px;color:var(--sub)}.caps{font-size:11px;text-transform:uppercase;letter-spacing:.11em;font-weight:700;color:var(--teal)}
[hidden]{display:none!important}.wrap{max-width:1496px;margin:auto;padding:0 clamp(16px,3.3vw,52px)}.row,.spread{display:flex;align-items:center;gap:10px;flex-wrap:wrap}.spread{justify-content:space-between}.start{align-items:flex-start}.end{justify-content:flex-end}.tight{gap:6px}
header{border-bottom:1px solid var(--rule)}header .wrap{padding-block:18px}.brand{display:flex;align-items:center;gap:13px}.brand svg{width:42px;color:var(--teal)}
nav{display:flex;gap:3px;background:var(--pale);border-radius:7px;padding:4px}nav button{border:0;background:none;padding-inline:16px}button[aria-pressed=true],nav button[aria-pressed=true]:hover{background:var(--ink);color:white;border-color:var(--ink)}
main.wrap{padding-top:19px;padding-bottom:48px}.intro{max-width:1320px;color:var(--sub);font-size:14px;margin:0 0 24px}.intro strong{color:var(--ink)}
.layout{display:grid;grid-template-columns:minmax(268px,23%) minmax(0,1fr);gap:clamp(20px,2.6vw,38px)}aside{position:sticky;top:18px;align-self:start;min-width:0}.outline{border-radius:8px;border:1px solid var(--rule);overflow:hidden}
.asideTitle{padding:15px 14px 0}.scores{display:grid;grid-template-columns:1fr 1fr;gap:8px;padding:14px}.scores>div{padding:9px 11px;background:var(--pale);border-radius:5px;overflow-wrap:anywhere}.scores small{display:block;font-weight:650;font-size:13px}.big{display:block;font-size:29px;font-weight:650;letter-spacing:-.045em;line-height:1.28}.big span{font-weight:500;font-size:17px;color:var(--sub)}.scorelabel{font-size:12px;color:var(--sub)}
.a{color:var(--blue)}.b{color:var(--plum)}.index,.task{display:grid;grid-template-columns:minmax(0,1fr) 39px 39px;gap:5px;align-items:center;text-align:center;font-size:13px}.index{padding:5px 10px 8px;font-weight:700;color:var(--sub)}.index span:first-child{text-align:left;font-weight:500}
.task{border:0;border-top:1px solid #e1e8ea;border-radius:0;background:white;width:100%;padding:11px 10px;font-weight:500}.task:hover{border-color:var(--rule)}.task[aria-current=true]{background:#e7f3f3;box-shadow:inset 3px 0 var(--teal);font-weight:700}.task:focus-visible{outline-offset:-3px}.taskname{display:flex;align-items:baseline;gap:8px;text-align:left}.num{color:#526b76;font-size:12px;font-weight:500}
.pass,.miss{font-weight:650;font-size:12px}.pass{color:var(--teal)}.miss{color:var(--bad)}.badge{display:inline-block;padding:4px 9px;border-radius:4px;font-size:13px;line-height:1.25}.pass.badge{background:var(--wash)}.miss.badge{background:var(--pink)}aside p{margin:13px 2px}.quiet{color:var(--teal);background:none;border:none;padding:0;font-size:13px;font-weight:600;text-align:left}
#title{display:inline}.subtitle{margin-top:5px;font-size:14px;color:var(--sub)}.opts{gap:15px}.key{font-size:16px;line-height:1;font-weight:800}.ring{width:13px;height:13px;display:inline-block;border:2px solid #13773c;border-radius:50%}.switch{display:inline-flex;align-items:center;gap:5px}
.compare{margin-top:16px;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}.card{padding:15px;border-radius:8px;border:1px solid var(--rule);min-width:0}.card .method{flex:1;min-width:0;flex-wrap:nowrap;gap:8px}.method select{width:100%;min-width:0;font-size:15px;font-weight:650}.method .slot{font-size:14px;font-weight:700}.details{display:grid;grid-template-columns:repeat(var(--n,2),minmax(0,1fr));gap:9px;margin:14px 0 12px}.details figcaption{display:flex;justify-content:space-between;align-items:baseline;gap:3px;flex-wrap:wrap;font-size:12px;margin-bottom:5px;color:var(--sub)}.chosen{color:var(--teal);font-weight:650}
.photo,.photo:hover,.map{position:relative;display:block;border:0;padding:0;border-radius:3px;cursor:zoom-in;overflow:hidden;background:#182b36;width:100%}.photo:hover{box-shadow:0 0 0 2px var(--teal)}.photo img,.map img,.image img{display:block;width:100%;height:auto}.pixel img{image-rendering:pixelated}.photo svg,.map svg,.image svg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}.photo:focus-visible{outline-offset:2px}.square{aspect-ratio:1}.metric{padding-top:11px;border-top:1px solid var(--rule);display:grid;grid-template-columns:1.15fr 1fr;gap:12px}.metric b{font-size:16px;display:block;margin-top:1px;letter-spacing:-.02em}.metric b span{color:var(--sub);font-weight:500;font-size:13px}.minor{margin-top:9px;font-size:13px;display:flex;justify-content:space-between;gap:9px;flex-wrap:wrap;color:var(--sub)}.outcome{font-size:14px;margin-top:8px}.reference{margin-top:10px;background:var(--pale);padding:10px 13px;border-radius:5px;display:flex;gap:9px;align-items:baseline;font-size:13px;color:var(--sub)}
.section{margin-top:27px;border-top:1px solid var(--rule);padding-top:21px}.inspect{display:grid;grid-template-columns:1.2fr 1fr;gap:20px;margin-top:14px}.inspect>div,.views>*,figure{min-width:0}.views{display:grid;grid-template-columns:1fr 1fr;gap:14px}.survey{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px;align-content:start}.survey button{cursor:pointer}.survey button[aria-current=true]{box-shadow:0 0 0 3px var(--teal)}.tag{position:absolute;left:3px;top:3px;background:#102731e6;color:white;font-size:12px;font-weight:650;padding:1px 5px;border-radius:3px}
.map{cursor:default;aspect-ratio:4/3}.map .spot{pointer-events:all;border:0;position:absolute;min-width:22px;min-height:22px;padding:0;background:transparent;border-radius:0;transform:translate(-50%,-50%)}.map .spot:hover{background:#baf1ff45;box-shadow:0 0 0 2px white}.map .spot:focus-visible{outline:3px solid white}.imgTitle{margin-bottom:9px;min-height:32px}.imgTitle select{padding:5px 8px;font-size:13px;min-width:0;flex:1}.imgTitle button{font-size:13px;padding:5px 8px}.mapNote{margin:9px 0 0}.axis{color:#126451;font-weight:650}.guide{margin-top:6px}.flexible{flex:1;min-width:0}.tools{gap:12px}#ctrl:disabled{opacity:.5}#ctrlLabel:has(:disabled){display:none}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px;text-align:right;margin:12px 0}td,th{padding:10px 8px;border-bottom:1px solid #dfe6e8;white-space:nowrap}thead{font-size:12px;color:var(--sub);font-weight:600}th:first-child,td:first-child{text-align:left}tbody th{font-weight:550}tbody tr.selected{background:var(--pale)}
#gallery .intro{margin-top:8px}.galleryLayout{display:grid;grid-template-columns:minmax(245px,23%) minmax(0,1fr);gap:24px;margin-top:18px}.frames{max-height:80vh;overflow-y:auto;scrollbar-width:thin;padding:2px}.frames button{padding:9px;display:flex;gap:11px;text-align:left;align-items:center;width:100%;border-color:transparent}.frames button[aria-current=true]{border-color:var(--teal);background:#eef8f7}.frames img{border-radius:3px;width:28%}.frames small{display:block}.large{max-width:1100px}#frameInfo{margin:11px 0;font-size:14px;color:var(--sub)}#galSelect{min-width:0;flex:1}#rawPhoto{margin-top:14px}#rawPhoto img{aspect-ratio:4/3}#rawPhoto .map{cursor:zoom-in}
dialog{border:0;border-radius:9px;padding:0;background:white;color:var(--ink);width:min(96vw,1800px);max-width:none;max-height:none;height:94vh;height:94dvh}dialog::backdrop{background:#071924cc}dialog[open]{display:flex;flex-direction:column}dialog .bar{padding:12px 18px}#zoomTitle{font-size:16px;overflow-wrap:anywhere}.viewport{overflow:auto;flex:1;background:#15232d;overscroll-behavior:contain;scrollbar-color:#9cacb7 #293945}.stage{width:max-content;min-width:100%;height:max-content;min-height:100%;display:grid;place-items:center}.image{position:relative;cursor:crosshair;flex:none}.image img{user-select:none}.viewport.pan .image{cursor:grab}.viewport.moving .image{cursor:grabbing}.bottom{padding:10px 18px;color:var(--sub);font-size:13px}#scale{min-width:54px;text-align:center;font-weight:600}#pointer{font-variant-numeric:tabular-nums}#zoomNote{max-width:75ch}
@media(max-width:1140px){.wrap{padding-inline:20px}.layout{grid-template-columns:255px 1fr;gap:18px}.task{padding:10px 7px}.taskname{gap:5px}.card{padding:11px}.compare{gap:10px}.metric b{font-size:14px}.details{gap:6px}.inspect{gap:14px}.views{gap:10px}.details figcaption{font-size:11px}}
@media(max-width:960px){.layout{display:flex;flex-direction:column}.layout>*{width:100%;min-width:0}aside{position:static}.asideTitle{display:flex;padding-top:9px}.asideTitle h3{font-size:15px}.scores{display:flex;padding:9px 12px;gap:18px;flex-wrap:wrap}.scores>div{display:flex;align-items:baseline;flex-wrap:wrap;gap:6px;padding:0;background:none}.scores .big,.big span{font-size:14px;letter-spacing:0}.scorelabel{font-size:12px}.index{display:none}#tests{display:grid;grid-template-columns:repeat(3,minmax(0,1fr))}.task{padding:8px;border-right:1px solid var(--rule);grid-template-columns:minmax(0,1fr) 29px 29px;font-size:13px}.task .pass,.task .miss{font-size:11px}aside p{margin:7px 0 0}.inspect{grid-template-columns:1.05fr 1fr}.galleryLayout{display:flex;flex-direction:column-reverse;gap:14px}.frames{display:grid;grid-template-columns:1fr 1fr}.frames button{font-size:13px}}
@media(max-width:690px){.wrap{padding-inline:14px}.brand svg{width:34px}.brand{gap:10px}nav{width:100%}nav button{flex:1;padding-inline:6px}header .wrap{padding-block:12px}h1,h2{font-size:22px}.intro{font-size:13px;margin-bottom:14px}.scorelabel{display:none}.scores{gap:8px;justify-content:space-between}#tests{display:flex;overflow-x:auto;scroll-snap-type:x proximity}.task{min-width:141px;grid-template-columns:1fr 1fr;gap:4px;scroll-snap-align:start}.taskname{grid-column:1/3}.task .pass:before,.task .miss:before{content:attr(data-slot) " · "}.compare,.inspect{grid-template-columns:1fr}.inspect{gap:16px}.opts{gap:12px}.metric b{font-size:16px}.card{padding:13px}.method select{font-size:14px}.reference{display:block}.details figcaption{font-size:12px}.frames{grid-template-columns:1fr}.frames img{width:21%}.frames{max-height:none}dialog .bar,.bottom{padding:9px 10px}dialog .bar .row{gap:5px}dialog button,dialog a.download{font-size:13px;padding:6px 8px}#galSelect{flex-basis:100%}.row.tools{gap:6px}.section{margin-top:20px;padding-top:16px}#zoomNote{display:none}}
</style>
</head>
<body>
<header><div class="wrap spread">
<div class="brand"><svg viewBox="0 0 46 46" fill="none" stroke="currentColor" stroke-width="2.3" aria-hidden="true"><path d="M3 16V3h13m14 0h13v13m0 14v13H30M16 43H3V30"/><circle cx="23" cy="23" r="12"/><path d="M23 5v12m0 12v12M5 23h12m12 0h12"/><circle cx="23" cy="23" r="2" fill="currentColor"/></svg><div><div class="caps">Virtual SEM · Offline</div><h1>Defect search review</h1></div></div>
<nav aria-label="Review mode"><button id="localBtn" aria-pressed="true">Local tests</button><button id="galleryBtn" aria-pressed="false">Original frames</button></nav>
</div></header>
<main class="wrap">
<noscript>Enable JavaScript in a local browser to review the embedded frames and results.</noscript>
<div id="local">
<p class="intro"><strong>Local scores only.</strong> Tests 1–8 use defects inserted into copies of sandbox crops. Test 9 uses synthetic pillar profiles with no matching stage location. Methods shared the same inputs.</p>
<div class="layout">
<aside><div class="outline">
<div class="spread asideTitle"><h3>Nine tests</h3><button class="quiet" id="reset">Reset methods</button></div>
<div id="scores" class="scores"></div>
<div class="index"><span>Select a test</span><span class="a">A</span><span class="b">B</span></div>
<div id="tests" aria-label="Tests and local outcomes"></div>
</div>
<p class="note">A pass requires an alarm in the right field and an error within tolerance. Control alarms are counted separately. The controls have no added defect and may contain natural features.</p>
</aside>
<article>
<div class="spread"><div><h2 id="title" aria-live="polite"></h2><div class="subtitle" id="subtitle"></div></div>
<div class="row opts"><label><input id="pred" type="checkbox" checked>Model crosses</label><label><input id="truth" type="checkbox" checked><span class="ring"></span>Reference</label></div>
</div>
<p id="goal" style="margin-top:10px;line-height:1.5"></p>
<div class="compare" id="compare"></div>
<div id="reference" class="reference"></div>
<section class="section" aria-labelledby="surveyTitle">
<div class="spread"><h3 id="surveyTitle">Source and survey fields</h3><label id="ctrlLabel"><input id="ctrl" type="checkbox">Show matched controls</label></div>
<p id="guide" class="note guide"></p><p id="controlNote" class="reference" hidden>These controls use the same backgrounds and noise as the test, with no defect inserted. Crosses here mark control alarms. The test results above remain unchanged.</p>
<div class="inspect">
<div>
<div class="row imgTitle"><select id="src" aria-label="Original frame for this test"></select><button id="openSource">Enlarge</button></div>
<div id="overview" class="map"></div>
<div class="spread mapNote"><span id="sourceInfo" class="note"></span><button id="jump" class="quiet">See original in gallery →</button></div>
</div>
<div>
<div class="views">
<div><div class="row imgTitle"><h4>Four previews</h4></div><div id="survey" class="survey"></div></div>
<div><div class="spread imgTitle"><h4 id="fieldTitle"></h4><select id="angle" hidden aria-label="Synthetic tilt"><option>30°</option><option>45°</option></select></div><div id="detail"></div></div>
</div>
<div id="fieldInfo" class="note mapNote"></div>
<div class="row mapNote"><button id="locate" class="quiet"></button><button id="showOverview" class="quiet">Specimen overview</button></div>
</div>
</div>
</section>
<div id="controls" class="compare" hidden></div><section class="section" aria-labelledby="allTitle"><div class="spread"><h3 id="allTitle">All methods for this test</h3><span id="timingNote" class="note"></span></div>
<div class="scroll" tabindex="0" role="region" aria-label="Results table"><table><thead><tr><th scope="col">Method</th><th scope="col">Visit order</th><th scope="col">Pick</th><th scope="col">Estimate</th><th scope="col">Error</th><th scope="col">Result</th><th scope="col">Control</th><th scope="col" id="timeHeader">Time</th></tr></thead><tbody id="rows"></tbody></table></div>
<p class="note" id="foot"></p>
</section>
</article></div></div>
<section id="gallery" hidden>
<div class="spread"><h2>Original sandbox frames</h2><button id="back">← Back to test</button></div>
<p class="intro" id="galleryIntro"></p>
<div class="galleryLayout"><div class="frames" id="frames" aria-label="All original frames"></div><div class="large">
<div class="row tools"><select id="galSelect" aria-label="Select a frame"></select><button id="prev" aria-label="Previous frame">←</button><button id="next" aria-label="Next frame">→</button><button id="enlarge">Enlarge</button><a class="download" id="save">Download</a></div>
<div id="frameInfo"></div>
<label id="galOverlayLabel"><input type="checkbox" id="galOverlay">Show field locations for this test</label>
<div id="rawPhoto"></div><p class="note mapNote" id="frameCaption"></p>
</div></div>
</section>
</main>
<dialog id="zoom" aria-labelledby="zoomTitle">
<div class="bar spread"><h3 id="zoomTitle"></h3><div class="row"><button id="fit">Fit</button><button id="native">100%</button><button id="less" aria-label="Zoom out">−</button><span id="scale"></span><button id="more" aria-label="Zoom in">+</button><label><input id="marks" type="checkbox" checked>Marks</label><a class="download" id="zoomSave">Download</a><button id="close" autofocus>Close</button></div></div>
<div class="viewport" id="viewport" tabindex="0" aria-label="Enlarged image. Scroll or drag to pan."><div class="stage"><div id="full" class="image"></div></div></div>
<div class="bottom spread"><span id="zoomNote"></span><span id="pointer"></span></div>
</dialog>
<script>
'use strict';
const D=/*PAYLOAD*/;

const $=id=>document.getElementById(id),esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt=(v,n=2)=>Number.isFinite(v)?v.toFixed(n):'—',compact=v=>Number.isFinite(v)?String(+v.toFixed(3)):'—',withUnit=(v,unit,n=2)=>v==null?'—':fmt(v,n)+(['°','%'].includes(unit)?'':' ')+unit;
const xy=(x,y,n=2)=>`(${fmt(x,n)}, ${fmt(y,n)})`,stage=(p)=>xy(p.x,p.y)+' µm',pad=i=>String(i).padStart(2,'0'),time=n=>n==null?'—':(n>0&&n<.01?'<0.01':fmt(n))+' ms',letter=i=>'AB'[i];
const frame=id=>D.frames.find(f=>f.id===id),item=(t,m)=>t.results.find(v=>v.method===m);
const option=(sel,arr,val)=>{sel.replaceChildren(...arr.map(([k,label])=>new Option(label,k)));sel.value=val};
const frameLabel=f=>`${f.label} · ${Number(f.mag).toLocaleString('en-US')}×`,frameMeta=f=>`${f.sample}   ·   ${compact(f.w)} µm wide   ·   Stage ${stage(f)}   ·   ${compact(f.tilt||0)}° tilt`;
const ok=(v,pass='Pass',miss='Miss',badge=false)=>`<span class="${v?'pass':'miss'}${badge?' badge':''}">${v?pass:miss}</span>`;
let test=D.tasks[0],methods=D.methods.slice(0,2),field=1,srcID,rawID,context=[];
const visibleResults=()=>methods.map(m=>item(test,m)),isSim=()=>test.id===9,isMeasure=()=>test.truth.value!=null&&!!test.measureUnit;
const tol=()=>compact(test.tol)+(test.unit==='%'?'%':' '+test.unit),value=p=>isMeasure()?withUnit(p.value,test.measureUnit,2):xy(p.u,p.v,1)+' px',est=p=>p.alarm?value(p):'No alarm';
const error=p=>p.alarm&&p.tile===test.truth.tile&&p.error!=null?withUnit(p.error,test.unit,test.unit==='%'?2:3):'—';
const control=p=>p.control==null?'—':ok(!p.control,'Quiet','Alarm');
function sidebar(){
 $('scores').innerHTML=methods.map((m,i)=>{
  const a=D.tasks.map(t=>item(t,m)),c=a.filter(r=>r.control!=null);
  return `<div><small class="${i?'b':'a'}">${letter(i)} · ${esc(m)}</small><span class="big">${a.filter(r=>r.pass).length}<span> / ${a.length}</span></span><span class="scorelabel">${c.filter(r=>r.control).length}/${c.length} control alarms</span></div>`;
 }).join('');
 D.tasks.forEach((t,j)=>{
  let b=$('tests').children[j];if(!b){b=document.createElement('button');b.className='task';b.onclick=()=>{choose(t);b.scrollIntoView({block:'nearest',inline:'nearest'});if($('title').getBoundingClientRect().top<0)$('title').scrollIntoView({block:'start'})};$('tests').append(b)}
  b.setAttribute('aria-current',String(t===test));b.setAttribute('aria-label',t.id+' '+t.name+'. '+methods.map(m=>m+' '+(item(t,m).pass?'pass':'miss')).join(', '));
  b.innerHTML=`<span class="taskname"><span class="num">${pad(t.id)}</span>${esc(t.name)}</span>`+methods.map((m,i)=>`<span data-slot="${letter(i)}" class="${item(t,m).pass?'pass':'miss'}">${item(t,m).pass?'Pass':'Miss'}</span>`).join('');
 });
}
const shell=(body,w=96,h=96)=>`<svg aria-hidden="true" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">${body}</svg>`;
function mark(x,y,idx,size){
 if(!Number.isFinite(x)||!Number.isFinite(y))return '';
 const ref=idx<0,col=ref?'var(--truth)':idx===0?'var(--a)':'var(--b)';
 const shape=ref?`<circle r="${size*1.32}"/>`:`<path d="M-${size} 0H${size}M0 -${size}V${size}"/>`;
 const thickness=size*.19;
 return `<g transform="translate(${x} ${y})" fill="none"><g stroke="#061923" stroke-width="${thickness*1.95}">${shape}</g><g stroke="${col}" stroke-width="${thickness}">${shape}</g></g>`;
}
const showingControl=()=>!isSim()&&$('ctrl').checked;
function matched(q){
 const tile=q.controlTile,u=q.controlU,v=q.controlV,f=test.tiles[tile-1],scale=test.width/96;
 if(!f)return {method:q.method,alarm:false};
 const x=f.x-((f.transpose?v:u)-47.5)*scale,y=f.y-((f.transpose?u:v)-47.5)*scale;
 return {method:q.method,alarm:q.control,tile,u,v,x,y,order:q.controlOrder}
}
const displayed=ctrl=>ctrl?visibleResults().map(matched):visibleResults();
function tileOverlay(n,ids,alternative=false,ctrl=false){
 if(alternative)return '';
 let body='';const p=test.truth;
 if(!ctrl&&$('truth').checked&&n===p.tile)body+=mark(p.u+.5,p.v+.5,-1,5.3);
 if($('pred').checked)ids.forEach(i=>{
  const q=displayed(ctrl)[i];if(q.alarm&&q.tile===n)body+=mark(q.u+.5,q.v+.5,i,i===0&&ids.length===2?7:4.7);
 });
 return body?shell(body):'';
}
const img=(url,alt)=>`<img src="${url}" alt="${esc(alt)}" draggable="false">`;
function photo(n,key,ids,name){
 const tile=test.tiles[n-1],el=document.createElement('button'),overlay=tileOverlay(n,ids,key==='alt',key==='control');
 el.className='photo square pixel';el.innerHTML=img(tile[key],name)+overlay;
 el.setAttribute('aria-label','Enlarge '+name);el.onclick=()=>openZoom({url:tile[key],overlay,name,tile:n,desc:key==='alt'?'Separate 45° view. The position marks refer to the 30° view.':key==='control'?'Matched control, without an inserted defect.':'Coordinates use the upper left pixel as (0, 0).'});
 return el;
}
function comparison(){
 $('title').textContent=pad(test.id)+' · '+test.name;
 $('subtitle').textContent=(isSim()?'Synthetic profiles':test.sample)+'   ·   '+(isMeasure()?'Relative error':'Position error')+' tolerance '+tol();
 const area=$('compare');area.replaceChildren();
 visibleResults().forEach((q,i)=>{
  const panel=document.createElement('section');panel.className='card';panel.setAttribute('aria-label','Method '+letter(i));
  const visits=q.order.map((n,j)=>[n,'high',`${j+1} · Field ${n}`]);if(isSim())visits.push([q.tile,'alt','45° · Field '+q.tile]);
  const reason=q.pass||!q.alarm?'':`<p class="outcome miss">${esc(q.why||'Miss')}</p>`;
  panel.innerHTML=`<div class="row"><label class="method"><span class="slot ${i?'b':'a'}">${letter(i)}</span><select id="method${i}" aria-label="Method ${letter(i)}"></select></label>${ok(q.pass,'Pass','Miss',true)}</div>
  <div class="details" style="--n:${visits.length}"></div>
  <div class="metric"><div><span class="note">${isMeasure()?(isSim()?'Taper angle':'Estimate'):'Location'} · F${q.tile}</span><b>${esc(est(q))}</b></div><div><span class="note">Error / tolerance</span><b>${error(q)} <span>/ ${tol()}</span></b></div></div>
  ${reason}<div class="minor"><span>Control &nbsp;${control(q)}</span><span>${q.ms!=null?time(q.ms)+' local':'Total untimed'}</span></div>
  ${q.alarm&&q.x!=null?`<p class="note mapNote">Projected stage ${stage(q)}</p>`:''}`;
  const sel=panel.querySelector('select');option(sel,D.methods.map(m=>[m,m]),q.method);
  sel.onchange=()=>{if(methods[1-i]===sel.value)methods[1-i]=methods[i];methods[i]=sel.value;render();$('method'+i).focus({preventScroll:true})};
  visits.forEach(([n,k,s])=>{
   const f=document.createElement('figure'),chosen=k==='high'&&q.tile===n;
   f.innerHTML=`<figcaption><span>${s}</span>${chosen?'<span class="chosen">Pick</span>':''}</figcaption>`;
   f.append(photo(n,k,[i],q.method+' · '+s+(isSim()&&k==='high'?' · 30°':'')));panel.querySelector('.details').append(f);
  });
  area.append(panel);
 });
 const t=test.truth;let parts=[];
 if($('truth').checked)parts.push(`<b>Reference</b> &nbsp;Field ${t.tile} · ${value(t)}${t.x==null?'':' · stage '+stage(t)}`);
 if($('pred').checked)parts.push('<span><b class="a">A</b> cyan cross &nbsp; <b class="b">B</b> orange cross</span>');
 if(isSim())parts.push('The first two views are at 30°. Each method uses a 45° view of its pick. Marks refer to 30° only.');
 $('reference').innerHTML=parts.map(p=>'<span>'+p+'</span>').join('');$('reference').hidden=!parts.length;
}
function table(){
 $('rows').innerHTML=D.methods.map(m=>{
  const q=item(test,m),i=methods.indexOf(m);
  return `<tr class="${i>=0?'selected':''}"><th scope="row">${i>=0?`<b class="${i?'b':'a'}">${letter(i)}</b> · `:''}${esc(m)}</th><td>${q.order.join(' → ')}</td><td>F${q.tile}</td><td>${esc(est(q))}</td><td>${error(q)}</td><td>${ok(q.pass)}</td><td>${control(q)}</td><td>${time(q.ms)}</td></tr>`
 }).join('');
 $('foot').textContent='Location coordinates are (x, y) in a 96 × 96 field, from the upper left. An error is only comparable for an alarm in the reference field. '+(isSim()?'There is no matched control for the synthetic profile.':'A control alarm is a detection on the matched crop without the inserted defect.');
 $('timingNote').textContent='Local processing time';
 let sec=$('timings');if(!sec){sec=document.createElement('section');sec.className='section';sec.id='timings';$('foot').parentElement.after(sec)}
 const ops=[['rank','Rank previews'],['zoom1','Detail 1'],['zoom2','Detail 2'],['second_angle','45° view'],['measure','Measure'],['verify','Verify']].filter(([k])=>k!=='second_angle'||isSim());
 sec.innerHTML=`<h3>Processing time by step</h3><div class="scroll" tabindex="0" role="region" aria-label="Timing by method, milliseconds"><table><thead><tr><th scope="col">Method · ms</th>${ops.map(([,s])=>'<th scope="col">'+s+'</th>').join('')}<th scope="col">Total</th></tr></thead><tbody>${D.methods.map(m=>{
  const r=item(test,m),tim=r.timing||{};
  return `<tr class="${methods.includes(m)?'selected':''}"><th scope="row">${esc(m)}</th>${ops.map(([k])=>'<td>'+(tim[k]==null||tim[k]===0?'—':time(tim[k]).replace(' ms',''))+'</td>').join('')}<td><b>${time(r.ms).replace(' ms','')}</b></td></tr>`
 }).join('')}</tbody></table></div><p class="note">These times exclude microscope acquisition. A dash means the step was skipped or untimed. ChatGPT chose two detail fields from the four previews, then used the same pretrained U-Net detail detector as JEPA V2. ChatGPT’s selection time and total were not measured.</p>`;
}


const project=(f,p)=>[512+(f.x-p.x)*1024/f.w,384+(f.y-p.y)*1024/f.w];
const inside=([x,y])=>x>=0&&x<=1024&&y>=0&&y<=768;
const clamp=(x,lo,hi)=>Math.max(lo,Math.min(hi,x));
const hasMap=f=>!isSim()&&context.includes(f.id)&&!f.tilt;
function mapData(f){
 if(!hasMap(f))return {overlay:'',hits:[]};
 const s=1024*test.width/f.w;
 const hits=test.tiles.map((t,j)=>{const [x,y]=project(f,t);return {x,y,n:j+1,s}}).filter(({x,y})=>inside([x,y]));
 if(!hits.length)return {overlay:'',hits};
 const labels=[];let boxes='',letters='',targets='';
 hits.forEach(({x,y,n},j)=>{
  const color=n===field?'#74f5ee':'#fff';
  const dx=s>115?x-s/2+26:x,dy=s>115?y-s/2+26:y-s/2-35;
  let u=clamp(dx,25,999),v=clamp(dy,25,743);
  if(s<17){
   const oneRow=hits.every(pt=>Math.abs(pt.y-y)<1);
   u=clamp(x+(oneRow?(j-1.5)*54:j%2?68:-68),25,999);
   v=clamp(y+(oneRow?(j%2?74:-74):j>1?68:-68),25,743)
  }
  if(s<=115){
   const bad=(u,v)=>labels.some(([a,b])=>Math.hypot(u-a,v-b)<57)||hits.some(pt=>Math.hypot(u-pt.x,v-pt.y)<Math.min(70,s/2+31));
   if(bad(u,v))for(let i=0;i<60;i++){
    const a=(i%12)*Math.PI/6-Math.PI/2,d=s/2+48+Math.floor(i/12)*47;
    const u2=clamp(x+Math.cos(a)*d,25,999),v2=clamp(y+Math.sin(a)*d,25,743);
    if(!bad(u2,v2)){u=u2;v=v2;break}
   }
   const ratio=(s/2)/Math.max(Math.abs(x-u),Math.abs(y-v),1);
   const lead=`<line x1="${u}" y1="${v}" x2="${x+(u-x)*ratio}" y2="${y+(v-y)*ratio}"/>`;
   boxes+=`<g stroke="#0b2131" stroke-width="6">${lead}</g><g stroke="${color}" stroke-width="2.5">${lead}</g>`;
  }
  hits[j].label=[u,v];labels.push([u,v]);
  const path=`<rect x="${x-s/2}" y="${y-s/2}" width="${s}" height="${s}" fill="none"/>`;
  boxes+=`<g stroke="#0b2131" stroke-width="6">${path}</g><g stroke="${color}" stroke-width="${n===field?4.5:2.5}">${path}</g>`;
  letters+=`<circle cx="${u}" cy="${v}" r="21" fill="${n===field?color:'#122c39'}" stroke="${n===field?'#102e37':color}" stroke-width="3"/><text x="${u}" y="${v+10}" text-anchor="middle" font-size="29" fill="${n===field?'#0c2934':color}" font-family="Arial,sans-serif" font-weight="bold">${n}</text>`;
  if(n===field){
    const d=clamp(s*.12,12,31),line=`<path d="M${x-d} ${y}h${2*d} M${x} ${y-d}v${2*d}"/>`;
    targets+=`<g stroke="#04141a" stroke-width="6">${line}</g><g stroke="#fff" stroke-width="2.8">${line}</g>`;
  }
 });
 function loc(p,i){
  if(p.x==null||p.y==null)return;
  const pos=project(f,p);if(inside(pos))targets+=mark(pos[0],pos[1],i,i===0?21:16);
 }
 if(!showingControl()&&$('truth').checked)loc(test.truth,-1);
 if($('pred').checked)displayed(showingControl()).forEach((p,i)=>{if(p.alarm)loc(p,i)});
 return {overlay:shell(boxes+targets+letters,1024,768),hits};
}
function drawSource(){
 const f=frame(srcID),{overlay,hits}=mapData(f),map=$('overview');
 $('src').value=f.id;map.replaceChildren();map.innerHTML=img(f.im,f.label)+overlay;
 hits.forEach(({x,y,n,s,label})=>{
  const bt=document.createElement('button'),tiny=s<54;
  bt.className='spot';bt.style.cssText=`left:${(tiny?label[0]:x)/10.24}%;top:${(tiny?label[1]:y)/7.68}%;width:${(tiny?52:s)/10.24}%;height:${(tiny?52:s)/7.68}%`;
  bt.setAttribute('aria-label','Open source for field '+n);bt.title='Open source for field '+n;bt.onclick=()=>selectField(n,true);
  map.append(bt)
 });
 $('sourceInfo').textContent=frameMeta(f)+'. '+(isSim()?'Context only. Synthetic profiles have no stage match.':hits.length?'Numbers link to source crops. The white cross marks the selected center. Positions are projected onto this unmodified frame.':'No survey field center lies in this frame.');
 $('showOverview').hidden=f.id===test.overview;
 $('openSource').onclick=()=>openFrame(f,overlay);
}
function drawControls(){
 const box=$('controls');box.replaceChildren();box.hidden=$('controlNote').hidden=!showingControl();
 if(box.hidden)return;
 displayed(true).forEach((p,i)=>{
  if(!p.order)return;
  const panel=document.createElement('section');panel.className='card';
  const title=letter(i)+' · '+p.method+' control';
  panel.innerHTML=`<div class="spread"><h4 class="${i?'b':'a'}">${esc(title)}</h4>${ok(!p.alarm,'Quiet','Alarm',true)}</div><div class="details"></div>
  <p class="note">${p.alarm?`Control alarm in field ${p.tile} at ${xy(p.u,p.v,1)} px · projected stage ${stage(p)}.`:'No alarm on this control. No position was reported.'}</p>`;
  p.order.forEach((n,j)=>{
   const el=document.createElement('figure'),label=(j+1)+' · Field '+n;
   el.innerHTML=`<figcaption><span>${label}</span>${n===p.tile?'<span class="chosen">Pick</span>':''}</figcaption>`;
   el.append(photo(n,'control',[i],title+' · '+label));panel.querySelector('.details').append(el)
  });
  box.append(panel)
 })
}
function drawField(){
 drawControls();
 const el=$('survey');el.replaceChildren();
 test.tiles.forEach((tile,j)=>{
  const n=j+1,bt=document.createElement('button');bt.className='photo square pixel';bt.setAttribute('aria-current',n===field);bt.setAttribute('aria-label','Select survey field '+n);
  bt.innerHTML=img(showingControl()?tile.controlLow:tile.low,(showingControl()?'Control preview ':'Preview ')+n)+tileOverlay(n,[0,1],false,showingControl())+`<span class="tag">${n}</span>`;
  bt.onclick=()=>{selectField(n,true);$('survey').children[j].focus({preventScroll:true})};el.append(bt);
 });
 const t=test.tiles[field-1],sim=isSim(),ctrl=$('ctrl').checked&&!sim,alt=sim&&$('angle').selectedIndex===1;
 $('fieldTitle').textContent=(ctrl?'Control ':'Field ')+field;
 $('detail').replaceChildren(photo(field,ctrl?'control':alt?'alt':'high',[0,1],$('fieldTitle').textContent+(sim?' · '+(alt?'45°':'30°'):'')));
 $('fieldInfo').innerHTML=`<b>${compact(test.width)} µm wide</b> · 96 × 96 px. ${sim?'Simulated field.':`Center ${stage(t)}.${t.transpose?' Rows and columns are transposed relative to the source.':''}`}
 <br>${ctrl?'The four previews and selected detail show the matched controls. Natural features remain visible.':alt?'The 45° view is used only if this field was picked.':'Select a preview to inspect the field. Enlarge any detail for a closer look.'}`;
 $('locate').hidden=sim;
 if(!sim){$('locate').textContent='Source for field '+field+' →';$('locate').onclick=()=>openFrame(frame(t.frame),mapData(frame(t.frame)).overlay)}
}
function selectField(n,jump=false){
 field=n;if(jump&&!isSim())srcID=test.tiles[n-1].frame;
 drawField();drawSource()
}
function render(){sidebar();comparison();table();drawField();drawSource()}
function choose(t){
 test=t;field=visibleResults()[0].tile;srcID=t.overview;
 context=[...new Set([t.overview,...t.context,...t.tiles.map(a=>a.frame)])].filter(id=>frame(id));
 option($('src'),context.map(id=>[id,frameLabel(frame(id))]),t.overview);
 $('ctrl').checked=false;$('ctrl').disabled=isSim();$('angle').hidden=!isSim();$('angle').selectedIndex=0;
 $('goal').textContent=t.goal||'';$('goal').hidden=!t.goal;$('guide').textContent=t.guide;
 render()
}
$('reset').onclick=()=>{methods=D.methods.slice(0,2);render()};
$('src').onchange=()=>{srcID=$('src').value;drawSource()};
$('showOverview').onclick=()=>{srcID=test.overview;drawSource()};
$('angle').onchange=drawField;$('ctrl').onchange=()=>{drawField();drawSource()};
$('pred').onchange=$('truth').onchange=()=>{comparison();drawField();drawSource()};
function download(a,f){a.hidden=!f.raw;if(!f.raw){a.removeAttribute('href');return}a.href=f.raw;a.download=f.id+'.png';a.title='Download original 16-bit PNG';a.textContent='Download PNG'}
function galleryFrame(id,focus=false){
 rawID=id;const f=frame(id),map=mapData(f),check=$('galOverlay');
 $('galSelect').value=id;$('frameInfo').textContent=frameMeta(f)+(f.sec==null?'':'   ·   '+fmt(f.sec)+' s acquisition');
 $('galOverlayLabel').hidden=!map.hits.length;
 $('galOverlayLabel').lastChild.textContent=' Show '+(showingControl()?'control ':'')+'locations for test '+test.id;
 const overlay=check.checked&&map.hits.length?map.overlay:'';
 const el=document.createElement('button');el.className='photo';el.setAttribute('aria-label','Enlarge original frame '+f.label);
 el.innerHTML=img(f.im,f.label)+overlay;
 el.onclick=$('enlarge').onclick=()=>openFrame(f,overlay);
 $('rawPhoto').replaceChildren(el);download($('save'),f);
 $('frameCaption').textContent=overlay?'Field boundaries and positions are projected from the '+(showingControl()?'matched controls':'local test')+'. The source PNG contains no marks or inserted defects.':'Select the image to inspect it at native resolution. Hover over the enlarged image for stage coordinates on level frames.';
 [...$('frames').children].forEach((bt,j)=>{
  const match=D.frames[j]===f;bt.setAttribute('aria-current',String(match));
  if(match&&focus&&innerWidth>960){const box=$('frames');box.scrollTop+=bt.getBoundingClientRect().top-box.getBoundingClientRect().top-18}
 });
}
function tab(raw,source=null){
 $('local').hidden=raw;$('gallery').hidden=!raw;
 $('localBtn').setAttribute('aria-pressed',!raw);$('galleryBtn').setAttribute('aria-pressed',raw);
 if(raw){
  if(!$('frames').children.length){
   option($('galSelect'),D.frames.map(f=>[f.id,f.sample+' · '+frameLabel(f)]),srcID);
   D.frames.forEach(f=>{
    const bt=document.createElement('button');bt.innerHTML=img(f.im,'').replace('<img ', '<img loading="lazy" width="1024" style="aspect-ratio:4/3" ')+`<span>${esc(f.label)}<small>${esc(f.sample)} · ${Number(f.mag).toLocaleString('en-US')}×</small></span>`;
    bt.onclick=()=>{galleryFrame(f.id);if(innerWidth<=960)$('gallery').scrollIntoView()};$('frames').append(bt)
   })
  }
  $('back').textContent='← Back to test '+test.id;
  $('galOverlay').checked=!!source;
  galleryFrame(source||rawID||srcID,true)
 }
 window.scrollTo(0,0)
}
$('galleryBtn').textContent='Original frames ('+D.frames.length+')';
$('galleryIntro').textContent='All '+D.frames.length+' sandbox acquisitions are shown with adjusted contrast. '+(D.frames.every(f=>f.raw)?'Download the original 16-bit PNGs at 1024 × 768 pixels directly here.':'The separate data ZIP contains the original 16-bit PNGs at 1024 × 768 pixels.')+' The original images contain no inserted defects or overlays.';
$('jump').onclick=()=>tab(true,srcID);
$('galleryBtn').onclick=()=>tab(true);$('back').onclick=$('localBtn').onclick=()=>tab(false);
$('galSelect').onchange=()=>galleryFrame($('galSelect').value,true);$('galOverlay').onchange=()=>galleryFrame(rawID);
function step(d){galleryFrame(D.frames[(D.frames.indexOf(frame(rawID))+d+D.frames.length)%D.frames.length].id,true)}
$('prev').onclick=()=>step(-1);$('next').onclick=()=>step(1);


let zoom=null,z=1,drag=null,fitMode=true;
const vp=$('viewport'),full=$('full'),diag=$('zoom');
function openFrame(f,overlay){
 openZoom({url:f.im,overlay,name:frameLabel(f),f,desc:frameMeta(f)})
}
function openZoom(data){
 zoom=data;const f=zoom.f;
 $('zoomTitle').textContent=zoom.name;
 $('zoomNote').textContent=zoom.desc;
 $('pointer').textContent='Drag to pan when enlarged.';
 $('marks').checked=!!zoom.overlay;$('marks').parentElement.hidden=!zoom.overlay;
 $('zoomSave').hidden=!f?.raw;if(f?.raw)download($('zoomSave'),f);
 full.classList.toggle('pixel',!f);full.innerHTML=img(zoom.url,zoom.name)+zoom.overlay;
 diag.showModal();setZoom(null,true)
}
function setZoom(next,center=false){
 if(!zoom)return;
 const w=zoom.f?1024:96,h=zoom.f?768:96;
 const prev=full.getBoundingClientRect(),view=vp.getBoundingClientRect();
 const cx=center ? .5 :(view.left+vp.clientWidth/2-prev.left)/prev.width,cy=center ? .5 :(view.top+vp.clientHeight/2-prev.top)/prev.height;
 fitMode=next==null;
 z=fitMode?Math.min((vp.clientWidth-18)/w,(vp.clientHeight-18)/h):clamp(next,.125,zoom.f?8:32);
 full.style.width=w*z+'px';full.style.height=h*z+'px';full.firstChild.style.height='100%';
 vp.scrollLeft=w*z*cx-vp.clientWidth/2;vp.scrollTop=h*z*cy-vp.clientHeight/2;
 vp.classList.toggle('pan',vp.scrollWidth>vp.clientWidth||vp.scrollHeight>vp.clientHeight);
 $('scale').textContent=Math.round(z*100)+'%';$('less').disabled=z<=.125;$('more').disabled=z>=(zoom.f?8:32)
}
$('fit').onclick=()=>setZoom(null,true);$('native').onclick=()=>setZoom(1);
$('less').onclick=()=>setZoom(z/1.5);$('more').onclick=()=>setZoom(z*1.5);
$('marks').onchange=()=>{const svg=full.querySelector('svg');if(svg)svg.style.visibility=$('marks').checked?'visible':'hidden'};
$('close').onclick=()=>diag.close();
diag.onclose=()=>{full.replaceChildren();zoom=null;drag=null;vp.classList.remove('moving')};
window.addEventListener('resize',()=>{if(diag.open&&fitMode)setZoom(null,true)});
diag.addEventListener('keydown',e=>{if(e.key==='+'||e.key==='=')setZoom(z*1.5);if(e.key==='-')setZoom(z/1.5)});
full.onpointerdown=e=>{if(e.button!==0||e.pointerType==='touch')return;drag=[e.clientX+vp.scrollLeft,e.clientY+vp.scrollTop];full.setPointerCapture(e.pointerId);vp.classList.add('moving')};
full.onlostpointercapture=()=>{drag=null;vp.classList.remove('moving')};
full.onpointermove=e=>{
 if(!zoom)return;
 if(drag){vp.scrollLeft=drag[0]-e.clientX;vp.scrollTop=drag[1]-e.clientY}
 const r=full.getBoundingClientRect(),f=zoom.f,xx=(e.clientX-r.left)/r.width,yy=(e.clientY-r.top)/r.height;
 if(xx<0||xx>=1||yy<0||yy>=1)return;
 let s=xy(Math.floor(xx*(f?1024:96)),Math.floor(yy*(f?768:96)),0)+' px';
 if(f&&!f.tilt)s+=' · stage '+xy(f.x+(.5-xx)*f.w,f.y+(.5-yy)*f.w*.75,3)+' µm';
 $('pointer').textContent=s;
};
choose(D.tasks[0]);
</script>
</body></html>

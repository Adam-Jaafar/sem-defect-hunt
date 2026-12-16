"""Generate an offline SEM frame and crop browser from the verified dataset.

Usage: python gallery.py dataset SEM_Crop_Browser.html
Inputs: frames.jsonl, crops.jsonl, frames/<id>.png, crop paths specified in crops.jsonl.
Pillow and NumPy are used only for display conversion and consistency checks.
"""

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image


def load(root, name):
    rows = [
        json.loads(x)
        for x in (root / (name + ".jsonl")).read_text(encoding="utf-8-sig").splitlines()
        if x.strip()
    ]
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate IDs in " + name)
    return sorted(rows, key=lambda r: r.get("source") != "fresh")


def read(root, filename):
    path = root / filename
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Expected an image within dataset")
    with Image.open(path) as im:
        a = np.array(im)
    if a.ndim != 2:
        raise ValueError("Expected a single-channel image " + str(path))
    return a


def preview(a, quality, width=None):
    # Keep the original sample grid. These display values never enter training.
    lo, hi = np.percentile(a, [0.2, 99.9])
    pic = Image.fromarray(
        np.clip((a.astype("f") - float(lo)) * (255 / max(1.0, hi - lo)), 0, 255).astype(
            "u1"
        )
    )
    if width and max(pic.size) > width:
        pic.thumbnail((width, width), Image.Resampling.LANCZOS)
    b = io.BytesIO()
    pic.save(b, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode("ascii")


def pack(root):
    frames = load(root, "frames")
    crops = load(root, "crops")
    if not frames:
        raise ValueError("No frames in dataset")
    byframe = {f["id"]: [] for f in frames}
    for c in crops:
        byframe[c["frame"]].append(c)
    for f in frames:
        raw = read(root, "frames/" + f["id"] + ".png")
        h, w = raw.shape
        f["shape_px"] = [w, h]
        f["preview"] = preview(raw, 81)
        for c in byframe[f["id"]]:
            x, y, u, v = map(int, c["box"])
            if not 0 <= x < u <= w or not 0 <= y < v <= h:
                raise ValueError("Out-of-bounds crop " + c["id"])
            pixels = raw[y:v, x:u]
            if not np.array_equal(pixels, read(root, c["path"])):
                raise ValueError(
                    "Crop pixels differ from the recorded source window " + c["id"]
                )
            c["preview"] = preview(pixels, 87, 432)
    return {"frames": frames, "crops": crops}


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'">
<title>SEM crop browser</title>
<style>
:root{--ink:#122e35;--sub:#526874;--teal:#006557;--mint:#dcf3eb;--paper:#f4f6f4;--line:#ccd7d5;--yellow:#ffce5e;--aqua:#50f8d5}
*{box-sizing:border-box}body{margin:0;background:var(--paper);font:14px/1.4 -apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif;color:var(--ink);font-variant-numeric:tabular-nums}header,main,footer{max-width:1580px;margin:auto;padding:0 30px}button,select,input{font:inherit;color:inherit}button,select{cursor:pointer;background:white;border:1px solid var(--line);border-radius:5px;padding:7px 11px;line-height:1.3}button:hover,select:hover{border-color:var(--teal);color:var(--teal)}button:disabled{opacity:.45;cursor:default}*:focus-visible{outline:3px solid #3185cc;outline-offset:3px}h1,h2,h3,p,figure{margin:0}h1{font-size:24px;letter-spacing:-.6px;line-height:1.15}h2{font-size:19px;letter-spacing:-.3px}h3{font-size:14px}hr{border:0;border-top:1px solid var(--line);margin:12px 0}small,.muted{font-size:12px;color:var(--sub)}.row,header,.brand,.modes,.filters,.sectionHead{display:flex;align-items:center;gap:10px;flex-wrap:wrap}.spread,header,.sectionHead{justify-content:space-between}header{padding-top:21px;padding-bottom:16px}.brand{gap:13px}.kicker{font-size:10.5px;letter-spacing:1.55px;color:var(--teal);font-weight:750;text-transform:uppercase}.totals{display:flex;gap:26px}.totals b{font-size:19px;display:block;line-height:1.15}.totals span{font-size:12px;color:var(--sub)}.filters{border-top:1px solid var(--line);border-bottom:1px solid var(--line);padding:11px 0;margin-bottom:19px;gap:16px}.filters label{font-size:12px;display:inline-flex;gap:7px;align-items:center;font-weight:600;color:var(--sub)}select{font-weight:400;font-size:13px;color:var(--ink);min-height:34px}.modes{gap:0;flex-wrap:nowrap}.modes button{font-size:13px;min-height:34px;border-radius:5px 0 0 5px;font-weight:600}.modes button+button{border-radius:0 5px 5px 0;border-left:0}.modes [aria-pressed=true]{background:var(--teal);border-color:var(--teal);color:white}#reset{margin-left:auto;color:var(--teal);font-weight:600;font-size:12px;background:transparent;border-color:transparent}.layout{display:grid;grid-template-columns:210px minmax(0,1fr);gap:22px}aside{min-width:0;padding-right:16px;border-right:1px solid var(--line)}nav{margin:10px 0 16px}nav button{display:flex;align-items:center;gap:7px;width:100%;border:0;padding:9px 7px;margin:1px 0;background:transparent;font-size:13px;text-align:left}nav button[aria-pressed=true]{background:var(--mint);color:var(--teal);font-weight:700}nav button:hover{background:#e5ece8}nav span{color:var(--sub);font:11px ui-monospace,monospace}nav small{margin-left:auto;font-size:11px}aside p{font-size:12px;color:var(--sub);margin-top:6px}aside h3{margin-top:14px}article{min-width:0}.sectionHead{margin-bottom:10px}.navBtn{padding:4px 10px;font-size:17px}.viewer{display:grid;grid-template-columns:minmax(0,1.65fr) minmax(296px,1fr);gap:17px}.panel{background:white;border:1px solid var(--line);border-radius:6px;overflow:hidden;min-width:0}.panel .caption{padding:9px 12px;min-height:39px;font-size:13px}.panel .caption strong{overflow-wrap:anywhere}.panel .caption label{font-size:12px;color:var(--teal);display:flex;align-items:center;gap:4px;cursor:pointer}.panel input{accent-color:var(--teal)}.viewport{width:100%;background:#0a1519;position:relative;display:flex;align-items:center;justify-content:center;overflow:hidden;cursor:zoom-in}.viewport svg{width:100%;height:100%;display:block}.stage{aspect-ratio:4/3}.detail{height:clamp(180px,17vw,278px)}.legend{display:flex;gap:17px;padding:9px 12px;font-size:12px;flex-wrap:wrap;color:var(--sub)}.legend span{display:flex;align-items:center;gap:6px}.symbol{width:11px;height:11px;display:inline-block;border:2px solid #ab6300}.symbol.poly{border-color:var(--teal);border-radius:50%}.facts{padding:11px 13px}.facts p{font-size:12.5px;line-height:1.46;margin-top:7px}.facts h3{font-size:15px}.flag{font-size:11px;font-weight:700;background:var(--mint);color:var(--teal);display:inline-block;padding:3px 7px;border-radius:4px}.flag.review{color:#8a4200;background:#fff0d6}.flag.context{background:#e7eff7;color:#284f7d}dl{margin:11px 0 0;display:grid;grid-template-columns:auto 1fr;gap:5px 8px;font-size:12.4px}dd{margin:0;text-align:right;overflow-wrap:anywhere;font-weight:600}dt{color:var(--sub)}.mono{font:12px ui-monospace,monospace}#positions{padding:0 13px 12px;color:var(--sub);font-size:12px}#positions dl{margin-top:1px}.gallery{margin-top:17px;padding-top:13px;border-top:1px solid var(--line)}#thumbs{display:grid;grid-template-columns:repeat(auto-fill,minmax(118px,1fr));gap:10px;align-items:start}#thumbs button{padding:4px;text-align:left;background:white;font-size:11.5px;line-height:1.35;border:1px solid var(--line);overflow:hidden;min-width:0}#thumbs button[aria-pressed=true]{outline:2px solid var(--teal);outline-offset:0}#thumbs img{height:86px;width:100%;object-fit:contain;background:#122429;display:block;margin-bottom:6px}#thumbs b,#thumbs small{display:block;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;margin:0 3px}#thumbs small{font-size:11px}.page{font-size:12px}.page button{padding:5px 9px}.quiet{padding:32px 14px;background:white;color:var(--sub);border:1px solid var(--line);border-radius:6px}footer{padding-top:19px;padding-bottom:24px;font-size:12px;color:var(--sub)}footer p{border-top:1px solid var(--line);padding:12px 0 0}dialog{border:0;border-radius:5px;padding:10px;background:#0a1519;color:white;width:min(96vw,1400px)}dialog::backdrop{background:#0d1c21df}#large{height:80vh;cursor:zoom-out}#large svg{width:100%;height:100%}#close{color:white;background:#24363c;border-color:#526874}#zoom .caption{padding:0 0 8px 2px}#export{background:transparent;border:0;font-size:12px;font-weight:600;padding:4px 0;color:var(--teal)}[hidden]{display:none!important}
@media(min-width:1440px){.viewer{grid-template-columns:minmax(0,1.55fr) minmax(352px,1fr)}.detail{height:clamp(240px,20vw,323px)}}
@media(max-width:1130px){.layout{grid-template-columns:1fr;gap:12px}aside{border:0;padding:0}nav{display:flex;overflow-x:auto;margin:0 0 6px;gap:5px}nav button{width:auto;white-space:nowrap;font-size:12px;padding:7px 9px;background:#e7ecea}aside .sidehide{display:none}header,main,footer{padding-right:17px;padding-left:17px}.filters{margin-bottom:13px;gap:10px}.sectionHead{gap:7px}}
@media(max-width:760px){header{padding-top:14px;padding-bottom:12px}.totals{gap:15px;flex-wrap:wrap}.totals b{font-size:14px;display:inline;margin-right:4px}.viewer{grid-template-columns:1fr}.detail{height:255px}.filters label{font-size:0;gap:0}.filters{gap:5px}.modes button,select{padding:6px 9px;font-size:12px}#reset{margin-left:0}h1{font-size:22px}.brand{gap:8px}.brand svg{width:35px}#thumbs{grid-template-columns:repeat(auto-fill,minmax(95px,1fr))}.sectionHead h2{font-size:16px}}
</style></head>
<body>
<header><div class="brand">
<svg width="43" height="43" viewBox="0 0 44 44" aria-hidden="true"><rect x="1" y="1" rx="9" width="42" height="42" fill="#006557"/><g stroke="#dcf3eb" stroke-width="1.7" fill="none"><path d="M10 18V10H18M26 10H34V18M34 26V34H26M18 34H10V26"/><circle cx="22" cy="22" r="6"/><path d="M22 12V18M22 26V32M12 22H18M26 22H32"/></g></svg>
<div><div class="kicker">Virtual SEM &nbsp; / &nbsp; Unscored sandbox</div><h1>SEM crop browser</h1></div></div>
<div class="totals" id="totals"></div></header>
<main>
<div class="filters"><div class="modes"><button id="crops">Crops</button><button id="frames">Source frames</button></div>
<label>Source <select id="src" aria-label="Source"><option value="">All sources</option><option value="fresh">Fresh only</option><option value="archive">Archive only</option></select></label>
<label id="useLabel">Annotation <select id="use" aria-label="Annotation"><option value="">All annotations</option></select></label>
<label id="splitLabel">Split <select id="split" aria-label="Split"><option value="">All splits</option></select></label>
<button id="reset">Clear filters</button></div>
<div class="layout"><aside><div class="kicker sidehide">Inspection tasks</div><nav id="tasks" aria-label="Inspection task"></nav><div class="sidehide"><hr>
<h3>Reading the labels</h3><p>A context crop shows the structure to inspect. It does not establish whether a defect is present or absent.</p>
<p>Review labels need further inspection. The sandbox provides no reference answers.</p>
<h3>Navigation</h3><p>Use ← and → to browse. Keys 1–9 select tasks. Press 0 for all tasks.</p>
<p>Select an image to enlarge it. Press Escape to close.</p></div></aside>
<article>
<div class="sectionHead"><div><h2 id="headline">All tasks</h2><div class="muted" id="goal"></div></div><div class="row"><span id="index" aria-live="polite"></span><button class="navBtn" id="prev" aria-label="Previous item">←</button><button class="navBtn" id="next" aria-label="Next item">→</button></div></div>
<p class="quiet" id="empty" hidden></p>
<div class="viewer" id="viewer">
<div><div class="panel"><div class="caption row spread"><strong id="frameID"></strong><label><input id="marks" type="checkbox" checked>Overlays</label></div>
<div class="stage viewport" role="button" tabindex="0" aria-label="Enlarge source frame" id="field"></div>
<div class="legend"><span><i class="symbol"></i>Crop boundary</span><span><i class="symbol poly"></i>Particle outline if available</span></div>
<div id="positions"></div></div></div>
<div class="panel">
<div class="caption row spread"><strong id="regionID"></strong><button id="export">Save label JSON</button></div>
<div id="detail" class="detail viewport" role="button" tabindex="0" aria-label="Enlarge crop"></div>
<div class="facts"><div class="row spread"><h3 id="kind"></h3><span id="status" class="flag"></span></div><p id="note"></p>
<dl id="meta"></dl><p id="warning" class="muted"></p></div>
</div></div>
<section class="gallery" id="gallery"><div class="sectionHead"><h3 id="gridTitle"></h3><div class="row page"><button id="back">Previous page</button><span id="page"></span><button id="ahead">Next page</button></div></div>
<div id="thumbs"></div></section>
</article></div></main>
<footer><p>Contrast-adjusted previews are for inspection only. Use the original 16-bit PNG files for analysis. Boxes use source pixels from the upper left, with the right and bottom bounds excluded. Distances are projected image-plane values. Several crops can share one image or specimen. Task counts can overlap.</p></footer>
<dialog id="zoom"><div class="row spread caption"><b id="bigLabel"></b><button id="close">Close &nbsp; ×</button></div><div id="large"></div></dialog>
<script>
'use strict';
const {frames:F,crops:C}=__DATA__;
const $=id=>document.getElementById(id), byID=new Map(F.map(f=>[f.id,f])), byCrop=new Map(F.map(f=>[f.id,[]]));
for(const c of C)byCrop.get(c.frame).push(c);
const tasks=['All tasks','Loose particle','Particle diameter','Cracked pad','Open track','Short circuit','Missing pillars','Unetched film','Electrode gap','Pillar taper'];
const goals=['Review each image alongside its source and annotation.','Locate a particle on the specimen.','Measure the apparent diameter from a resolved outline.','Look for a crack across a contact pad.','Trace the conductor for a break.','Look for a bridge between adjacent conductors.','Inspect the array for missing pillars.','Look for a film boundary before measuring its extent.','Inspect the space between opposing electrodes.','Inspect tilted images for resolved pillar sidewalls.'];
const labels={particle:'Particle',pad:'Contact pad',tracks:'Conducting tracks',electrodes:'Electrode gap',array:'Lens array',tilt:'Tilted view',overview:'Survey',overview_aligned:'Aligned survey',array_detail:'Array detail',pads:'Contact pads'};
const uses={context:'Structure context',location:'Location',measure:'Measurement',review:'Needs review'};
const samples={mems:'MEMS',soimems:'SOI MEMS',metalens:'Metalens',asic:'ASIC'};
const nice=(x,names={})=>names[x]||String(x||'Unclassified').replaceAll('_',' ').replace(/^./,s=>s.toUpperCase());
const ok=x=>x!==null&&x!==undefined&&x!==''&&Number.isFinite(+x);
const fmt=(x,n=2)=>ok(x)?(Number(x)||0).toLocaleString('en-US',{maximumFractionDigits:n}):'—';
const p2=n=>String(n).padStart(2,'0'),press=(el,yes)=>el.setAttribute('aria-pressed',String(yes));
const percent=x=>fmt(x,0),itemTasks=x=>(x.tasks||[]).map(Number);
const txt=(tag,v)=>{let el=document.createElement(tag);el.textContent=v;return el};
const reduce=(el,lines)=>el.replaceChildren(...lines.filter(v=>v[1]!==null).flatMap(([k,v])=>[txt('dt',k),txt('dd',v)]));
const badge=(n,name)=>{let el=document.createElement('div');el.append(txt('b',fmt(n,0)),txt('span',name));$('totals').append(el)};
badge(F.filter(f=>f.source==='fresh').length,'fresh frames');badge(F.filter(f=>f.source==='archive').length,'archived frames');badge(C.length,'unique crops');
function options(id,values,names){for(let v of [...new Set(values.filter(Boolean))].sort())$(id).add(new Option(nice(v,names),v))}
options('use',C.map(c=>c.use),uses);options('split',C.map(c=>c.split),{});
let mode=C.length?'crops':'frames',task=0,idx=0,list=[],frame=null,row=null;
const perPage=24;
function filter(anchor=null){
 for(const id of ['frames','crops'])press($(id),mode===id);
 $('useLabel').hidden=$('splitLabel').hidden=mode==='frames';
 const all=(mode==='crops'?C:F).filter(x=>(!$('src').value||x.source===$('src').value)&&(mode==='frames'||((!$('use').value||x.use===$('use').value)&&(!$('split').value||x.split===$('split').value))));
 $('tasks').replaceChildren();
 tasks.forEach((label,k)=>{
  const btn=document.createElement('button'),n=all.filter(x=>!k||itemTasks(x).includes(k)).length;
  btn.append(txt('span',k?p2(k):'∑'),document.createTextNode(label),txt('small',n));
  btn.onclick=()=>{task=k;filter()};press(btn,k===task);$('tasks').append(btn)
 });
 list=all.filter(x=>!task||itemTasks(x).includes(task));
 $('headline').textContent=(task?p2(task)+'   /   ':'')+tasks[task];$('goal').textContent=goals[task];
 const active=$('tasks').querySelector('[aria-pressed=true]');
 if(active.offsetLeft<$('tasks').scrollLeft||active.offsetLeft+active.clientWidth>$('tasks').clientWidth+$('tasks').scrollLeft)$('tasks').scrollLeft=active.offsetLeft-48;
 let at=anchor?list.findIndex(x=>mode==='frames'?x.id===anchor:x.frame===anchor):0;
 select(Math.max(0,at))
}
function select(n){
 const count=list.length;idx=Math.min(Math.max(0,n),Math.max(0,count-1));
 $('index').textContent=count?fmt(idx+1,0)+' / '+fmt(count,0):'0 results';
 $('prev').disabled=!idx;$('next').disabled=idx>=count-1;
 $('empty').hidden=!!count;$('viewer').hidden=$('gallery').hidden=!count;
 if(!count){$('empty').textContent='No '+(mode==='frames'?'frames':'crops')+' match these filters. '+(mode==='crops'?'Switch to Source frames to see scans without accepted crops.':'Clear filters to show other tasks.');return}
 row=list[idx];frame=mode==='frames'?row:byID.get(row.frame);
 const crops=mode==='frames'?byCrop.get(frame.id).filter(c=>!task||itemTasks(c).includes(task)):[row];
 const isCrop=mode==='crops',box=isCrop?row.box:null;
 const pitch=Number(frame.pixel_nm),W=frame.shape_px[0];
 $('frameID').textContent=frame.id+'   /   '+nice(frame.sample,samples)+'   ·   '+nice(frame.source);
 $('regionID').textContent=isCrop?row.id:'Frame details';$('detail').hidden=!isCrop;
 $('kind').textContent=nice(isCrop?row.label:frame.kind,labels);
 $('status').textContent=isCrop?nice(row.use,uses):crops.length+' linked crop'+(crops.length===1?'':'s');
 $('status').className='flag '+(isCrop&&['review','context'].includes(row.use)?row.use:'');
 $('note').textContent=row.note||goals[task];
 const exposure=txt('dl','');
 reduce(exposure,[['Stage X, Y (µm)',fmt(frame.stage_x_um,3)+',  '+fmt(frame.stage_y_um,3)],['Field width',fmt(pitch*W/1000,3)+' µm'],['Magnification / tilt',fmt(frame.mag,0)+'×   /   '+fmt(frame.tilt_deg,1)+'°']]);
 $('positions').replaceChildren(exposure);
 reduce($('meta'),[
 ['Tasks',itemTasks(row).map(p2).join(', ')||'—'],
 ['Working distance',ok(frame.wd_mm)?fmt(frame.wd_mm,4)+' mm':null],
 ['Pixel dwell',ok(frame.dwell_us)?fmt(frame.dwell_us,3)+' µs':null],
 ['Simulated frame',ok(frame.frame_time_s)?fmt(frame.frame_time_s,3)+' s':null],
 ['Acquisition elapsed',ok(frame.wall_s)?fmt(frame.wall_s,2)+' s':null],
 ['Specimen seed',frame.seed??'—'],
 ['Sampling',fmt(pitch,3)+' nm/px'],
 ['Split',isCrop?nice(row.split):null],
 ['Source X × Y',isCrop?'['+box[0]+', '+box[2]+') × ['+box[1]+', '+box[3]+')':null],
 ['Width × height',isCrop?(box[2]-box[0])+' × '+(box[3]-box[1])+' px':frame.shape_px.join(' × ')+' px'],
 ['Diameter',isCrop&&row.use==='measure'&&ok(row.diameter_um)?fmt(row.diameter_um,3)+' µm':null],
 ['File',isCrop?row.path:'frames/'+frame.id+'.png']]);
 $('warning').textContent=isCrop&&row.use==='context'?'Defect status is unknown.':isCrop&&row.use==='review'?'This annotation needs visual review.':'No official verdict is available.';
 draw();grid()
}
function plot(element,img,xy,pitch,boxes,crop){
 const [x,y,u,v]=xy,W=u-x,H=v-y;
 const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
 svg.setAttribute('viewBox','0 0 '+W+' '+H);
 const tag=(name,props)=>{let t=document.createElementNS(svg.namespaceURI,name);for(let [k,v] of Object.entries(props))t.setAttribute(k,v);svg.append(t);return t};
 tag('image',{x:0,y:0,width:W,height:H,href:img,preserveAspectRatio:'none'});
 if($('marks').checked){
 for(const b of boxes){
  if(!crop){const[a,h,c,d]=b.box;for(const [s,col]of [[3.5,'#16242a'],[1.9,'#ffce5e']])tag('rect',{x:a,y:h,width:c-a,height:d-h,fill:'none',stroke:col,'stroke-width':s,'vector-effect':'non-scaling-stroke'})}
  if(b.polygon?.length>2)for(const [s,col]of [[2.7,'#102727'],[1.4,'#50f8d5']])tag('polygon',{points:b.polygon.map(([a,d])=>[Number(a)+.5-x,Number(d)+.5-y].join(',')).join(' '),fill:'none',stroke:col,'stroke-width':s,'vector-effect':'non-scaling-stroke'})
 }
 if(pitch>0){
 const unit=Math.min(W,H),ideal=W*pitch*.24,m=10**Math.floor(Math.log10(ideal)),len=(ideal/m>=5?5:ideal/m>=2?2:1)*m;
 const width=len/pitch,h=unit*(crop?.045:.031),margin=.7*h,xx=W-margin-width,yy=H-margin;
 const label=len>=1000?fmt(len/1000,4)+' µm':fmt(len,4)+' nm';
 const base=Math.max(width,label.length*.62*h);
 tag('rect',{x:W-base-1.7*margin,y:yy-1.65*h,width:base+1.4*margin,height:2*h,fill:'#07161b',opacity:'.83'});
 tag('text',{x:W-margin,y:yy-.43*h,fill:'white','font-size':h,'font-family':'Arial,sans-serif','text-anchor':'end'}).textContent=label;
 tag('line',{x1:xx,x2:W-margin,y1:yy,y2:yy,stroke:'white','stroke-width':h*.16});
 }}
 element.replaceChildren(svg)
}
function draw(){
 if(!list.length)return;
 const isCrop=mode==='crops',boxes=isCrop?[row]:byCrop.get(frame.id).filter(c=>!task||itemTasks(c).includes(task));
 plot($('field'),frame.preview,[0,0,...frame.shape_px],frame.pixel_nm,boxes,false);
 if(isCrop)plot($('detail'),row.preview,row.box,frame.pixel_nm,[row],true)
}
function grid(){
 const page=Math.floor(idx/perPage),base=page*perPage,last=Math.min(base+perPage,list.length);
 $('gridTitle').textContent=(mode==='crops'?'Crops':'Frames')+'   '+fmt(base+1,0)+'–'+fmt(last,0)+' of '+fmt(list.length,0);
 $('page').textContent=page+1+' / '+Math.ceil(list.length/perPage);$('back').disabled=!page;$('ahead').disabled=last>=list.length;
 $('thumbs').replaceChildren();
 for(let k=base;k<last;k++){
  let x=list[k],btn=document.createElement('button'),pic=new Image();
  pic.loading='lazy';pic.alt='';pic.src=x.preview;
  btn.append(pic,txt('b',x.id),txt('small',mode==='crops'?nice(x.use,uses):nice(x.sample,samples)));
  btn.onclick=()=>{select(k);$('headline').scrollIntoView({block:'start'})};press(btn,k===idx);$('thumbs').append(btn)
 }
}
for(const id of ['src','use','split'])$(id).onchange=()=>filter();
for(const id of ['frames','crops'])$(id).onclick=()=>{let from=list.length?frame.id:null;mode=id;filter(from)};
$('prev').onclick=()=>select(idx-1);$('next').onclick=()=>select(idx+1);$('back').onclick=()=>select((Math.floor(idx/perPage)-1)*perPage);$('ahead').onclick=()=>select((Math.floor(idx/perPage)+1)*perPage);
$('reset').onclick=()=>{task=0;for(const id of ['src','use','split'])$(id).value='';filter()};
$('marks').onchange=draw;
$('export').onclick=()=>{const {preview,...data}=row;const a=txt('a','');const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));a.href=url;a.download=row.id+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),3000)};
for(const id of ['field','detail']){
 const el=$(id);
 el.onclick=()=>{$('large').replaceChildren(el.firstChild.cloneNode(true));$('bigLabel').textContent=$(id==='field'?'frameID':'regionID').textContent;$('zoom').showModal()};
 el.onkeydown=e=>{if(['Enter',' '].includes(e.key)){e.preventDefault();el.click()}}
}
$('large').onclick=$('close').onclick=()=>$('zoom').close();
document.addEventListener('keydown',e=>{
 if(e.altKey||e.ctrlKey||e.metaKey||$('zoom').open||['SELECT','INPUT'].includes(e.target.tagName))return;
 if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();if(list.length)select(idx+(e.key==='ArrowRight'?1:-1))}
 if(/^[0-9]$/.test(e.key)){task=+e.key;filter()}
});
filter();
</script>
</body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    data = pack(a.dataset)
    raw = json.dumps(
        data, ensure_ascii=True, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(PAGE.replace("__DATA__", raw), encoding="utf-8")
    print(
        len(data["frames"]),
        "frames,",
        len(data["crops"]),
        "verified crop windows,",
        a.output.stat().st_size,
        "bytes",
    )


if __name__ == "__main__":
    main()

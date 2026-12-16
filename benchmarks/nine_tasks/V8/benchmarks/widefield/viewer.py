"""Build a portable, no-network review app from detector PNGs plus engine metadata.
Run 'python viewer.py [dataset-directory] [output.html]'. Needs Pillow and NumPy.
"""

import argparse
from pathlib import Path
import hashlib
from io import BytesIO
import json
import base64
import csv
import math
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
TITLE = [
    "All tasks",
    "Loose particle",
    "Particle diameter",
    "Cracked pad",
    "Open track",
    "Short circuit",
    "Missing pillars",
    "Unetched film",
    "Electrode gap",
    "Pillar taper",
]
TASK = [
    "",
    "Locate the center of the large loose particle on the sample.",
    "Measure the diameter of the large loose particle.",
    "Locate the middle of the narrow crack inside a gold contact pad.",
    "Find the complete break across a wire on the fourth metal layer (M4).",
    "Locate the metal particle bridging adjacent wires on the third layer (M3).",
    "Locate the square where both the pillars and the film are missing.",
    "Measure the side of the flat square of film without pillars.",
    "Locate the submicrometer particle in a gap between the electrode fingers.",
    "Estimate the pillar sidewall angle from vertical in the test array. The pillars are 0.6 µm tall.",
]
SP = {
    "soimems": "SOI MEMS",
    "photonic": "Photonic chip",
    "metalens": "Metalens",
    "asic": "ASIC",
}


def image_uri(img, quality):
    out = BytesIO()
    img.save(out, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode("ascii")


def get_row(path):
    a = json.loads(path.read_text(encoding="utf8"))
    f = path.with_suffix(".png")
    raw = f.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if "sha256" in a and actual != a["sha256"]:
        raise ValueError("File checksum mismatch at " + str(f))
    pix = np.asarray(Image.open(BytesIO(raw)))
    height, width = a["scan"]["rows"], a["scan"]["width"]
    if (
        pix.shape != (height, width)
        or 4 * height != 3 * width
        or pix.max() > 65535
        or pix.min() < 0
    ):
        raise ValueError("Unsupported detector data at " + str(f))
    # All analyses use the source, the portable HTML contains 8-bit display copies.
    img = Image.fromarray((pix.astype(np.uint16) >> 8).astype("uint8"))
    clip = (np.asarray(img)[::6, ::6]).ravel()
    black, white = np.percentile(clip, [0.8, 99.2])
    thumbnail = img.resize((116, 87), Image.Resampling.BILINEAR)
    i = int(a["uid"].split("_")[-1])
    stage = a["scan"]["settings"]
    ground = a["metrics"]["truth"]
    qc = a["metrics"]["defects"][0]
    t = int(a["task"])
    split = a.get("split", "train" if i <= 23 else "validation" if i <= 28 else "test")
    if split == "val":
        split = "validation"
    pitch_um = a["d"] / a["feature_px"]
    return dict(
        uid=a["uid"],
        seed=a["seed"],
        task=t,
        sample=i,
        split=split,
        specimen=SP.get(a["specimen"], a["specimen"]),
        center=a["center_px"],
        width=width,
        height=height,
        grid=a.get("grid", "Native detector grid"),
        tx=-a["at"][0],
        ty=-a["at"][2],
        d=a["d"],
        dpx=a["feature_px"],
        check_um=a.get("checked_scale_um", a["d"]),
        angle=math.degrees(ground.get("cone_angle", 0)),
        pitch=ground.get("lattice_period", 0) * 1e6,
        wire=ground.get("m4_w", 0) * 1e6,
        hv=stage["hv"] / 1000,
        detector=stage["detector"].upper(),
        spot=stage["spot"],
        mag=stage["mag"],
        px=pitch_um,
        hfw=stage["hfw"] * 1e6,
        sat=100 * float(np.mean(pix == 65535)),
        contrast=stage["contrast"],
        brightness=stage["brightness"],
        focus=stage["focus"] * 1e3,
        wd=stage["wd"] * 1e3,
        dwell=stage["dwell"] * 1e6,
        sx=stage["stageX"] * 1e6,
        sy=stage["stageY"] * 1e6,
        time=a["timing_s"]["total"],
        passFlags=[bool(qc[v]) for v in ("inView", "big", "sharp")],
        thumb=image_uri(thumbnail, 78),
        black=float(black),
        white=float(white),
        img=image_uri(img, 90 if width <= 512 else 80),
        sha=actual,
    )


HTML = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'none'">
<title>SEM · Wide-field review</title>
<style>
:root{--ink:#102836;--muted:#4b6473;--teal:#006f69;--active:#d8f3ee;--paper:#f2f6f7;--line:#d6e0e4;--blue:#033d58}
*{box-sizing:border-box}
body{margin:0;font:14px/1.43 -apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif;color:var(--ink);background:var(--paper);font-variant-numeric:tabular-nums}
button,select,input{font:inherit;color:inherit;accent-color:var(--teal)}
button,select{cursor:pointer;background:white;border:1px solid #bccfd5;border-radius:5px;padding:6px 11px;line-height:1.3}
button:focus-visible,input:focus-visible,select:focus-visible{outline:3px solid #e47b24;outline-offset:2px}
button:hover{border-color:#518f95;background:#e9f8f8}
button[aria-pressed=true]{color:var(--teal);background:var(--active);border-color:var(--teal)}
button:disabled{opacity:.38;cursor:default}
header{background:#0d2837;color:white;padding:13px clamp(16px,2.5vw,42px);display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap}
.brand{display:flex;gap:13px;align-items:center}
.brand svg{height:36px;width:36px}
h1,h2,h3,p{margin:0}
h1{font-size:20px;letter-spacing:-.3px;line-height:1.16}
h2{font-size:20px;font-weight:650;letter-spacing:-.3px}
h3,.micro{font-weight:650;font-size:11px;color:var(--muted);letter-spacing:1.25px;text-transform:uppercase}
header p{font-size:12px;margin-top:3px;color:#c4d6dc}
#collection{display:block;width:100%;height:5px;margin-top:5px;border:none;background:#365361;border-radius:2px;overflow:hidden;appearance:none;accent-color:#62d1bb}
#collection::-webkit-progress-bar{background:#365361}
#collection::-webkit-progress-value{background:#62d1bb}
#collection::-moz-progress-bar{background:#62d1bb}
#loaded{color:#96e3d5;font-size:14px;font-weight:600}
.wrap{max-width:1820px;margin:auto;padding:16px clamp(14px,2vw,40px)}
.layout{display:grid;grid-template-columns:minmax(178px,205px) minmax(0,1fr) minmax(235px,267px);gap:17px;align-items:start}
.left,.right,.stage{min-width:0}
.left,.right{padding:2px 0}
.stage{background:white;border:1px solid var(--line);border-radius:7px;overflow:hidden;box-shadow:0 3px 10px #143f5310}
.filters label{display:block;margin-bottom:9px}
select{width:100%;margin-top:3px}
.filterhead{display:flex;justify-content:space-between;align-items:center;margin-bottom:6px}
#reset{font-size:12px;background:transparent;color:var(--teal);padding:1px 4px;border:none}
hr{height:1px;border:none;background:var(--line);margin:13px 0}
.tabs{margin:6px 0;display:flex;flex-direction:column;gap:2px}
.tabs button{width:100%;display:flex;align-items:center;font-size:13px;min-height:33px;text-align:left;padding:7px 6px;gap:6px;border-radius:4px;background:transparent;border:1px solid transparent}
.tabs button:not(:disabled):hover{background:#e0ecee}
.tabs button[aria-pressed=true]{background:var(--active);color:#004e48;font-weight:650}
.tabs .number{font-size:11px;color:var(--muted)}
.count{margin-left:auto;font-size:12px}
.brow{display:flex;align-items:center;justify-content:space-between;gap:6px;flex-wrap:wrap}
#id,.mono{font-family:"SFMono-Regular",Consolas,monospace}
#id{font-weight:600;font-size:12px;color:var(--muted)}
#split{font-size:12px;border-radius:3px;background:#e8f3f6;color:#214f63;padding:2px 7px}
.top{padding:10px 15px}
#prompt{font-size:14px;color:var(--muted);margin-top:3px}
.tools{display:flex;gap:6px;align-items:center;flex-wrap:wrap;background:#e7eef1;padding:7px 12px}
.tools button{font-size:12px;padding:5px 9px}
#hover{margin-left:auto;font-size:12px;color:#264b5a}
#photo{display:flex;align-items:center;justify-content:center;background:#12222a;min-height:175px}
#frame{display:block;width:min(100%,max(480px,calc((100vh - 332px) * 1.33333)));height:auto;aspect-ratio:4/3;cursor:crosshair;touch-action:manipulation}
.nav{display:flex;align-items:center;gap:8px;padding:10px 13px}
.nav button{padding:5px 9px;min-width:32px;font-weight:600;font-size:13px}
#play{background:var(--teal);color:white;border-color:var(--teal);min-width:58px}
#play:hover{background:#005451}
#scrub{min-width:30px;flex:1;margin:0}
#position{font-weight:600;font-size:13px;min-width:60px;text-align:right}
#thumbnails{display:flex;gap:6px;padding:0 12px 11px;overflow-x:auto;scrollbar-width:thin;scrollbar-color:#afc8ce #edf4f6}
#thumbnails button{border:2px solid transparent;background:none;padding:2px;font-size:11px;text-align:left;color:var(--muted);line-height:1.3;white-space:nowrap}
#thumbnails button[aria-pressed=true]{border-color:var(--teal);color:#005651;background:var(--active)}
#thumbnails img{display:block;width:76px;aspect-ratio:4/3;border-radius:2px;margin-bottom:2px}
.card{background:white;border:1px solid var(--line);border-radius:6px;padding:13px}
.measure{font-weight:650;color:var(--teal);font-size:24px;line-height:1.2;margin:3px 0}
#detail{display:block;width:100%;height:auto;aspect-ratio:1.45;object-fit:contain;background:#233338;margin:7px 0;border-radius:3px}
.hint{font-size:12px;color:var(--muted)}
#caption{min-height:31px}
#label{margin-top:7px;font-size:13px}
dl{display:grid;grid-template-columns:auto 1fr;gap:5px 6px;margin:7px 0 0;font-size:13px}
dt{color:var(--muted)}
dd{margin:0;text-align:right;overflow-wrap:anywhere}
#flags{display:flex;flex-wrap:wrap;gap:4px;margin:7px 0 5px}
.flag{color:#005f55;padding:3px 7px;background:#dcf4ec;border-radius:3px;font-size:12px}
.flag.no{color:#803107;background:#fff0d9}
#source{font-size:12px;color:var(--muted);margin-top:11px}
#save{font-size:12px;width:100%;margin-top:10px}
kbd{background:white;border:1px solid var(--line);padding:0 4px;border-radius:3px;color:var(--ink);font-size:11px}
footer{margin-top:15px;line-height:1.6;color:var(--muted);font-size:12px}
#notice{display:none}
@media(min-width:1550px){.layout{grid-template-columns:222px 1fr 288px;gap:22px}.tabs button{font-size:14px}.nav{gap:13px}}
@media(max-width:1100px){.layout{grid-template-columns:176px minmax(0,1fr) 215px;gap:12px}.card{padding:9px}.tabs button,dl{font-size:12px}h2{font-size:17px}.measure{font-size:21px}.nav{gap:5px}.nav button{padding:5px 6px}.tabs button{gap:4px;padding:5px 4px}.wrap{padding:11px}.top{padding:8px 11px}}
@media(max-width:925px){.layout{grid-template-columns:minmax(0,1fr) 222px}.left{grid-column:1/-1}.filters{display:flex;gap:10px;align-items:end;flex-wrap:wrap}.filters label{margin:0;flex:1;min-width:114px}.left hr,.left .how,.left h3{display:none}.tabs{flex-direction:row;overflow:auto;padding-bottom:3px;margin-bottom:0}.tabs button{width:auto;flex-shrink:0;gap:6px;background:white;border-color:var(--line);padding:5px 7px}.filterhead{order:3}.tabs button[aria-pressed=true]{border-color:var(--teal)}}
@media(max-width:675px){header{padding:11px 13px;gap:5px}h1{font-size:17px}header p,#loaded{font-size:11px}.brand svg{width:29px;height:29px}.layout{display:block}.stage{margin:9px 0}.nav{padding:8px}.right{display:grid;grid-template-columns:1fr 1fr;gap:10px}.measure{font-size:20px}.right .info{padding-top:6px}#frame{width:100%}.tabs button{font-size:13px}#hover{display:none}.filters{gap:6px}.wrap{padding:8px}.filters select{font-size:13px;padding:5px}.nav button{padding:5px;min-width:29px}.nav #play{min-width:49px}.card{padding:8px}.right dl{font-size:12px}.top .brow{gap:6px}#id{font-size:11px}}
@media(max-width:460px){.right{display:block}.info{padding:6px}.nav #position{min-width:45px;font-size:11px}.tabs .number{display:none}#thumbnails img{width:57px}.nav button{font-size:12px}.tools{gap:4px;padding:6px}.tools button{font-size:12px;padding:5px}.filters label{min-width:105px}.filters select{max-width:140px}#split{font-size:11px}h2{font-size:16px}}
</style>
<header>
  <div class="brand">
    <svg viewBox="0 0 36 36" aria-hidden="true" fill="none" stroke="#8de4d0" stroke-width="2">
      <path d="M3 13V3h10m10 0h10v10M3 23v10h10m10 0h10V23"/>
      <circle cx="18" cy="18" r="8"/><path d="M18 6v8m0 8v8M6 18h8m8 0h8"/>
    </svg>
    <div><h1>SEM · Wide-field review</h1><p>Virtual SEM 1.15.0 · Local engine / INL</p></div>
  </div>
  <div><div id="loaded"></div><progress max="1" value="0" id="collection" aria-label="Dataset coverage"></progress></div>
</header>
<div class="wrap">
<div class="layout">
<aside class="left">
  <div class="filters">
    <div class="filterhead"><h3>Filter</h3><button id="reset">Reset</button></div>
    <label><span class="micro">Specimen</span><select id="kind" aria-label="Specimen"></select></label>
    <label><span class="micro">Dataset split</span><select id="part" aria-label="Dataset split"></select></label>
  </div>
  <hr>
  <h3>Inspection task</h3>
  <nav id="tasks" class="tabs" aria-label="Choose inspection task"></nav>
  <div class="how">
    <hr>
    <div class="hint">Press <kbd>←</kbd> or <kbd>→</kbd> to step through the filtered set. Use <kbd>R</kbd> to show or hide the reference. Click the image to inspect any point.</div>
    <hr>
    <h3>Reference</h3>
    <p id="source">Labels come from the simulator's seeded geometry. The image contains no marks. Overlays and the scale bar are drawn only in this viewer.</p>
  </div>
</aside>
<main class="stage">
  <div class="top">
    <div class="brow"><h2 id="title"></h2><span id="id"></span><span id="split"></span></div>
    <p id="prompt"></p>
  </div>
  <div class="tools">
    <button id="reveal" title="Show or hide reference (R)">Hide reference</button>
    <button id="bbox" title="Show or hide the exact crop used for pixel review" hidden>Crop bounds</button>
    <button id="gain" hidden title="Switch the original and lower detector contrast scans (G)">Lower gain</button>
    <button id="contrast" title="Adjust display contrast only">Stretch contrast</button>
    <button id="home" disabled>Reset detail</button>
    <span id="hover" class="mono"></span>
  </div>
  <div id="photo"><canvas width="1024" height="768" id="frame" aria-label="Full detector image"></canvas></div>
  <div class="nav">
    <button id="prev" aria-label="Previous frame" title="Previous">←</button>
    <button id="play">Play</button>
    <button id="next" aria-label="Next frame" title="Next">→</button>
    <input id="scrub" aria-label="Frame position" type="range" min="1" max="1" value="1">
    <span id="position" aria-live="polite"></span>
  </div>
  <div id="thumbnails" aria-label="Frame previews"></div>
</main>
<aside class="right">
  <div class="card">
    <h3 id="dhead">Reference detail</h3>
    <canvas width="464" height="320" id="detail" aria-label="Enlarged detail"></canvas>
    <div class="hint" id="caption"></div>
    <div id="label"></div>
    <div class="measure" id="value"></div>
    <div id="location" class="hint"></div>
    <div id="distance" class="hint"></div>
  </div>
  <div class="info">
    <hr>
    <h3>Acquisition</h3><dl id="meta"></dl>
    <hr>
    <h3>Simulator checks</h3>
    <div id="flags"></div>
    <div id="explain" class="hint"></div>
    <div id="pixelCheck" class="hint" style="margin-top:7px"></div>
    <button id="save">Save frame metadata</button>
  </div>
</aside>
</div>
<footer>Offline review · Detector previews use 8-bit JPEG. Use the original 16-bit PNGs for measurement. Coordinates start at the upper left, with x to the right and y down. The scale bar uses the same pixel calibration as the supplied annotations. Data generated with Virtual SEM by Diogo Aguiam and Joana Santos (INL). <span id="adaptation"></span> No marks or answers leave this file.</footer>
</div>
<script id="records" type="application/json">__DATA__</script>
<script>
'use strict';
const rows=JSON.parse(document.getElementById('records').textContent); document.getElementById('records').remove()
const title=__TITLE__, task=__TASK__, $=id=>document.getElementById(id)
let list=rows,idx=0,choice=0,auto=null,show=true,stretch=false,crop=false,point=null,image=null,version=0
const format=(n,p=2)=>n.toLocaleString('en-US',{minimumFractionDigits:p,maximumFractionDigits:p})
const mic=(d,p=2)=>format(d,p)+' µm'
const fields=['','Diameter','Diameter','Crack width','Gap across M4','Particle diameter','Etched square side','Film square side','Particle diameter','Angle from vertical']
let lowGain=false
const current=()=>lowGain && list[idx].alt ? list[idx].alt : list[idx]
function options(id,all,items){
  $(id).add(new Option(all,''))
  for(const v of [...new Set(items)]) $(id).add(new Option(v[0].toUpperCase()+v.slice(1),v))
}
options('kind','All specimens',rows.map(r=>r.specimen))
options('part','All splits',rows.map(r=>r.split))
const goal=__GOAL__||rows.length
$('loaded').textContent=rows.length+' / '+goal+' frames  ·  '+new Set(rows.map(r=>r.task)).size+' tasks'
$('collection').max=goal;$('collection').value=rows.length
if(rows.some(r=>r.grid.includes('local grid')))$('adaptation').textContent='The local detector adaptation uses a smaller sampling grid and refreshes the signal cache before readout.'
function stop(){if(auto)clearInterval(auto);auto=null;$('play').textContent='Play'}
function nav(d){idx=(idx+d+list.length)%list.length;display()}
function filter(){
  stop()
  const kind=$('kind').value, part=$('part').value
  let base=rows.filter(r=>(!kind||kind===r.specimen)&&(!part||part===r.split))
  if(!base.length){$('part').value='';return filter()}
  if(!base.some(r=>r.task===choice))choice=0
  list=base.filter(r=>choice===0||r.task===choice)
  $('tasks').replaceChildren()
  title.forEach((s,i)=>{
    let n=base.filter(r=>!i||i===r.task).length
    let b=document.createElement('button')
    b.disabled=!n;b.setAttribute('aria-pressed',choice===i)
    b.innerHTML='<span class="number">'+(i?String(i).padStart(2,'0'):'∑')+'</span><span>'+s+'</span><span class="count">'+n+'</span>'
    b.onclick=()=>{choice=i;filter();$('tasks').children[i].scrollIntoView({block:'nearest',inline:'nearest'})}
    $('tasks').append(b)
  })
  $('scrub').max=list.length
  for(let id of ['scrub','play','next','prev'])$(id).disabled=list.length===1
  $('thumbnails').replaceChildren()
  list.forEach((r,i)=>{
    let b=document.createElement('button'),im=new Image()
    im.src=r.thumb;im.alt='';im.loading='lazy';b.title=title[r.task]+' · '+r.uid
    b.append(im,document.createTextNode(r.uid))
    b.onclick=()=>{stop();idx=i;display()}
    $('thumbnails').append(b)
  })
  idx=0;display()
}
function info(){
  let r=current(),t=r.task,pos=point||(show?r.center:[r.width/2,r.height/2])
  $('title').textContent=title[t];$('id').textContent=r.uid;$('split').textContent=r.split
  $('prompt').textContent=task[t]
  $('home').disabled=!point
  $('gain').hidden=!list[idx].alt
  $('gain').setAttribute('aria-pressed',lowGain)
  $('gain').textContent=lowGain?'Standard gain':'Lower gain'
  $('reveal').textContent=show?'Hide reference':'Show reference'
  $('reveal').setAttribute('aria-pressed',show);$('contrast').setAttribute('aria-pressed',stretch)
  $('bbox').hidden=!r.review
  $('bbox').disabled=!show
  $('bbox').setAttribute('aria-pressed',crop&&show)
  $('dhead').textContent=point?'Selected detail':(show?(t===9?'Test array':'Reference detail'):'Image center')
  $('caption').textContent=point?'Point at '+pos.map(n=>format(n,0)).join(', ')+' px. Click a new point to move.':
    !show?'Click anywhere in the image to inspect it.':
    t===9?'The array is visible. Its angle label comes from the simulator geometry.':t===3||t===4?'The crosshair marks the center of the break.':
    t===6||t===7?'The outline follows the nominal square boundary.':'The ring indicates the nominal diameter.'
  $('label').textContent=show?fields[t]:'Reference hidden'
  $('value').textContent=show?(t===9?format(r.angle,1)+'°':mic(r.d,t===8?3:2)):''
  let tx=r.tx,ty=r.ty
  $('location').textContent=!show?'':t===9?format(r.angle*Math.PI/180,4)+' rad · pitch '+mic(r.pitch,3)+' · diameter '+mic(r.d,3):
    'Center ('+r.center.map(x=>format(x,1)).join(', ')+') px · Target stage ('+[tx,ty].map(x=>format(x,2)).join(', ')+') µm'
  $('distance').textContent=point&&show&&t!==9?'Selected point is '+mic(Math.hypot(r.center[0]-point[0],r.center[1]-point[1])*r.px,3)+' from the center.':''
  const metadata=[['Specimen',r.specimen],['Seed',r.seed],['Stage X',mic(r.sx)],['Stage Y',mic(r.sy)],['Magnification',format(r.mag,0)+'×'],['Nominal width',mic(r.hfw)],['Detector grid',r.width+' × '+r.height],['Image pitch',format(r.px*1000,2)+' nm/px'],['Lens focus',format(r.focus,5)+' mm'],['Detector',r.detector+' · '+format(r.hv,1)+' kV'],['Dwell',format(r.dwell,1)+' µs/px'],['Contrast / brightness',r.contrast+'% / '+r.brightness+'%'],['White clipping',format(r.sat,3)+'%'],['Wall time',format(r.time,2)+' s']]
  $('meta').replaceChildren()
  for(const [a,b] of metadata){let k=document.createElement('dt'),v=document.createElement('dd');k.textContent=a;v.textContent=b;$('meta').append(k,v)}
  $('flags').innerHTML=r.passFlags.map((passed,i)=>'<span class="flag'+(passed?'':' no')+'">'+(passed?'✓ ':'× ')+['In view','Size','Focus'][i]+'</span>').join('')
  $('explain').textContent=show?'Size and focus use '+mic(r.check_um,3)+(t===3?' as a reference crack length.':t===4?' as the M4 wire width.':t===9?' as the pillar diameter.':' as the reference size.')+' These checks do not measure detection accuracy.':'The checks reflect the simulated acquisition geometry.'
  $('pixelCheck').textContent=''
  if(show&&r.review){
    let q=r.review,[x0,y0,x1,y1]=q.bbox
    $('pixelCheck').textContent=(q.pass?'Pixel screen passed. ':'Flagged for review. ')+q.metric[0].toUpperCase()+q.metric.slice(1).replace(', grey levels','')+' = '+format(q.score,t===9?3:2)+(t===9?'':' gray levels')+'. '+(crop?'Dashed outline · '+(x1-x0)+' × '+(y1-y0)+' px crop.':'')
  }
}
function scale(g,px){
  let w=g.canvas.width,h=g.canvas.height,limit=w*px*.20,q=Math.pow(10,Math.floor(Math.log10(limit))),um=[5,2,1].find(n=>n*q<=limit)*q
  if(!um)um=q
  let x=22,y=h-23,bar=um/px,text=um<1?format(um*1000,0)+' nm':format(um,0)+' µm'
  g.font='600 '+(w>600?21:18)+'px Arial'
  g.fillStyle='rgba(4,20,30,.78)';g.fillRect(x-9,y-34,Math.max(g.measureText(text).width,bar)+18,48)
  g.fillStyle='white';g.fillText(text,x,y-9);g.fillRect(x,y,bar,4)
}
function stroke(g,main,width=3){
  g.lineWidth=width+2.6;g.strokeStyle='rgba(4,20,30,.8)';g.stroke()
  g.lineWidth=width;g.strokeStyle=main;g.stroke()
}
function mark(g,x,y,size,style,color){
  g.beginPath()
  if(style==='ring')g.arc(x,y,size/2,0,Math.PI*2)
  if(style==='square')g.rect(x-size/2,y-size/2,size,size)
  if(style==='cross')for(let d of [-1,1]){g.moveTo(x+8*d,y);g.lineTo(x+28*d,y);g.moveTo(x,y+8*d);g.lineTo(x,y+28*d)}
  stroke(g,color)
}
function render(){
  info()
  if(!image)return
  const r=current(), t=r.task,g=$('frame').getContext('2d'),c=$('detail').getContext('2d')
  g.filter=stretch?'brightness('+(128/Math.max(1,(r.black+r.white)/2))+') contrast('+Math.max(1,Math.min(3.25,198/Math.max(1,r.white-r.black)*((r.white+r.black)/256)))+')':'none'
  const k=g.canvas.width/r.width
  c.filter=g.filter
  g.imageSmoothingQuality='high'
  g.drawImage(image,0,0,g.canvas.width,g.canvas.height);g.filter='none'
  let center=point||(show?r.center:[r.width/2,r.height/2]), tw=(point||!show)?150/k:(t===3?Math.min(.78*r.width,40/r.px):t===9?185/k:Math.min(.65*r.width,Math.max(110/k,r.dpx*2.05)))
  let th=tw*c.canvas.height/c.canvas.width
  let left=Math.min(r.width-tw,Math.max(0,center[0]-tw/2)),top=Math.min(r.height-th,Math.max(0,center[1]-th/2))
  c.imageSmoothingEnabled=true;c.imageSmoothingQuality='high'
  c.drawImage(image,left,top,tw,th,0,0,c.canvas.width,c.canvas.height);c.filter='none'
  scale(c,r.px*tw/c.canvas.width)
  if(show&&t!==9)mark(g,...r.center.map(v=>v*k),r.dpx*k,[3,4].includes(t)?'cross':[6,7].includes(t)?'square':'ring','#4ef0d0')
  if(show&&crop&&r.review){
    let [x0,y0,x1,y1]=r.review.bbox.map(v=>v*k)
    g.save();g.setLineDash([10,7]);g.beginPath();g.rect(x0,y0,x1-x0,y1-y0);stroke(g,'#ffde80',2.4);g.restore()
  }
  if(point)mark(g,...point.map(v=>v*k),0,'cross','#ffbf3d')
  scale(g,r.px/k)
}
function display(hold=false){
  let v=++version,r=current()
  if(!hold)point=null;image=null;$('hover').textContent='';info()
  for(let id of ['frame','detail'])$(id).getContext('2d').clearRect(0,0,$(id).width,$(id).height)
  $('position').textContent=(idx+1)+' / '+list.length;$('scrub').value=idx+1
  let bar=$('thumbnails')
  for(let i=0;i<bar.children.length;i++)bar.children[i].setAttribute('aria-pressed',i===idx)
  let b=bar.children[idx],bb=b.getBoundingClientRect(),br=bar.getBoundingClientRect()
  if(bb.left<br.left||bb.right>br.right)bar.scrollLeft+=bb.left-br.left+bb.width/2-br.width/2
  let im=new Image();im.onload=()=>{if(v===version){image=im;render()}};im.src=r.img
}
function coords(e){let b=$('frame').getBoundingClientRect(),r=current();return [(e.clientX-b.left)/b.width*r.width,(e.clientY-b.top)/b.height*r.height]}
$('frame').onpointermove=e=>{$('hover').textContent=coords(e).map(n=>Math.floor(n)).join(', ')+' px'}
$('frame').onpointerleave=()=>{$('hover').textContent=''}
$('frame').onclick=e=>{stop();point=coords(e);render()}
$('gain').onclick=()=>{stop();lowGain=!lowGain;display(true)}
$('reveal').onclick=()=>{show=!show;render()}
$('bbox').onclick=()=>{crop=!crop;render()}
$('contrast').onclick=()=>{stretch=!stretch;render()}
$('home').onclick=()=>{point=null;render()}
$('scrub').oninput=e=>{stop();idx=Number(e.target.value)-1;display()}
$('prev').onclick=()=>{stop();nav(-1)};$('next').onclick=()=>{stop();nav(1)}
$('play').onclick=()=>{if(auto){stop();return}auto=setInterval(()=>nav(1),2400);$('play').textContent='Pause'}
$('part').onchange=$('kind').onchange=filter
$('reset').onclick=()=>{$('kind').value=$('part').value='';choice=0;filter()}
$('save').onclick=()=>{
  let {thumb,img,alt,...data}=current()
  let blob=new Blob([JSON.stringify({units:'length in µm except focus and wd in mm, angle in degrees, dwell in µs, time in s',...data,selected_px:point},null,2)],{type:'application/json'})
  let a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=data.uid+'_review.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000)
}
document.addEventListener('keydown',e=>{
  if(e.key.toLowerCase()==='g' && !e.ctrlKey && !e.metaKey && !$('gain').hidden){e.preventDefault();$('gain').click();return}
  if(e.key.toLowerCase()==='r'&&!e.metaKey&&!e.ctrlKey&&!e.altKey){e.preventDefault();$('reveal').click();return}
  if(['INPUT','SELECT'].includes(e.target.tagName)||e.metaKey||e.ctrlKey||e.altKey)return
  if(['ArrowRight','ArrowLeft'].includes(e.key)){e.preventDefault();stop();nav(e.key==='ArrowRight'?1:-1)}
})
filter()
</script>
</html>"""


def build(root, dest, goal=300, review=None, paired=None):
    files = sorted(
        root.glob("[0-9][0-9]_*/T[0-9][0-9]_[0-9][0-9][0-9].json"),
        key=lambda p: (int(p.stem.split("_")[-1]), p.stem),
    )
    if not files:
        raise ValueError("No frames found")
    checks = {}
    if review is not None:
        with Path(review).open(encoding="utf-8-sig", newline="") as rf:
            for record in csv.DictReader(rf):
                uid = record["uid"]
                if uid in checks:
                    raise ValueError("Duplicate screen record " + uid)
                checks[uid] = {
                    "pass": record["screen"].lower() in ("true", "1", "yes"),
                    "score": float(record["score"]),
                    "metric": record["metric"],
                    "bbox": json.loads(record["bbox"]),
                }
    template = (
        HTML.replace("__GOAL__", str(int(goal)))
        .replace("__TITLE__", json.dumps(TITLE))
        .replace("__TASK__", json.dumps(TASK))
    )
    start, end = template.split("__DATA__")
    dest.parent.mkdir(exist_ok=True, parents=True)
    tmp = dest.with_suffix(".partial")
    with tmp.open("w", encoding="utf-8") as of:
        of.write(start + "[")
        for i, src in enumerate(files):
            row = get_row(src)
            if review is not None:
                row["review"] = checks[row["uid"]]
                x0, y0, x1, y1 = row["review"]["bbox"]
                if not (0 <= x0 < x1 <= row["width"] and 0 <= y0 < y1 <= row["height"]):
                    raise ValueError("Invalid review crop for " + row["uid"])
            if paired:
                from screen import measure, read

                peer = paired / src.parent.name / src.name
                other = get_row(peer)
                for key in [
                    "uid",
                    "seed",
                    "task",
                    "center",
                    "d",
                    "width",
                    "height",
                    "split",
                ]:
                    assert row[key] == other[key]
                box, score, name, ok = measure(*read(peer))
                other["review"] = dict(
                    score=score, metric=name, bbox=box, **{"pass": ok}
                )
                row["alt"] = other
            if i:
                of.write(",")
            of.write(
                json.dumps(
                    row, ensure_ascii=True, allow_nan=False, separators=(",", ":")
                ).replace("<", "\\u003c")
            )
        of.write("]" + end)
    tmp.replace(dest)
    print(
        f"{len(files)} frames. Generated {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=ROOT / "dataset")
    parser.add_argument(
        "dest", nargs="?", type=Path, default=ROOT / "out" / "SEM_Widefield_Viewer.html"
    )
    parser.add_argument(
        "--goal",
        type=int,
        default=300,
        help="Collection target, or 0 to show only this package",
    )
    parser.add_argument(
        "--review",
        type=Path,
        help="Optional review.csv from screen.py for these frames",
    )
    parser.add_argument("--paired", type=Path, help="Second exposure directory")
    args = parser.parse_args()
    build(args.root, args.dest, args.goal, args.review, args.paired)

"""Build an offline HTML inspection viewer from one or more V5 run folders."""

import argparse
import base64
import io
import json
from pathlib import Path

from PIL import Image

from .experts import TASKS


def preview(file, heat=False):
    with Image.open(file) as im:
        im.thumbnail((640, 480) if heat else (920, 690))
        b = io.BytesIO()
        im.save(b, "JPEG", quality=90 if heat else 86)
        return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def pack(folder):
    def read(name):
        return json.loads((folder / (name + ".json")).read_text())

    info = read("run")
    frames = read("frames")
    if not info["complete"]:
        raise ValueError("Incomplete run")
    for f in frames:
        f["url"] = preview(folder / (f["id"] + ".png"))
        f["maps"] = {
            p.stem.split("_")[-1]: preview(p, True)
            for p in sorted(folder.glob(f["id"] + "_*.png"))
        }
    tasks = sorted(read("tasks"), key=lambda v: TASKS.index(v["task"]))
    for t in tasks:
        t["n"] = TASKS.index(t["task"]) + 1
    return dict(info=info, frames=frames, tasks=tasks)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    payload = json.dumps(
        [pack(d) for d in args.runs], separators=(",", ":"), allow_nan=False
    )
    args.out.write_text(
        TEMPLATE.replace("__DATA__", payload.replace("</", "<\\/")), encoding="utf-8"
    )


TEMPLATE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>SEM · Inspection log</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f6f8f9;color:#172c39;font:15px/1.42 -apple-system,BlinkMacSystemFont,Arial,sans-serif}
main{max-width:1360px;margin:auto;padding:24px 3%}header,.row,.controls{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
h1{font-size:29px;letter-spacing:-1px;margin:3px 0}h2{font-size:18px;margin:0 0 8px}.eyebrow,small{font-size:11px;text-transform:uppercase;font-weight:700;letter-spacing:1.2px;color:#31665e}
p{margin:7px 0}button,select{cursor:pointer;background:white;border:1px solid #b8c6cc;border-radius:5px;padding:8px 11px;color:#152f3c;font-size:14px}
button:hover,select:hover{border-color:#06685a}button[aria-current=true],#play{color:white;background:#086257;border-color:#086257}
.grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(292px,31%);gap:22px;margin:16px 0}.paper{background:white;border:1px solid #d5dee2;border-radius:9px;padding:17px}
#nav,#strip{display:flex;gap:6px;overflow-x:auto;white-space:nowrap;padding:3px 0 9px}
#nav button{flex-shrink:0}.figure{position:relative;display:flex;background:#182632;justify-content:center;margin:11px 0 5px}
canvas{display:block;width:100%;height:auto;max-height:65vh;object-fit:contain}#stage{max-height:160px;margin:10px 0}
button:disabled{opacity:.45}label{font-size:14px}dl{display:grid;grid-template-columns:1fr auto;gap:5px;margin:10px 0;font-size:14px}
dd{margin:0;font-variant-numeric:tabular-nums;text-align:right}dt{color:#4c5d65}hr{border:0;border-top:1px solid #d8e1e4;margin:16px 0}
.muted{color:#526873;font-size:13px}#summary{font-variant-numeric:tabular-nums;font-size:14px;margin:6px 0 14px}
#result{font-weight:650;color:#095c52;font-size:18px}#goal{font-size:16px;min-height:44px}#strip button{font-size:12px}#strip img{display:block;width:85px;height:64px;margin-bottom:4px}
#strip button{padding:4px}#strip button.current{background:#0b5b51;color:white}
@media(max-width:820px){.grid{grid-template-columns:minmax(0,1fr);gap:12px}.paper{min-width:0}main{padding:15px}.paper{padding:12px}canvas{max-height:unset}h1{font-size:23px}}
</style></head><body><main>
<header><div><div class="eyebrow">SEM Agent V5 &nbsp; / &nbsp; recorded observations</div><h1>Inspect the search, frame by frame</h1></div>
<select aria-label="Run" id="run"></select></header><div id="summary"></div>
<nav id="nav"></nav>
<div class="grid"><section class="paper"><div class="row"><b id="fid"></b>
<div><label><input type="checkbox" id="marks" checked> Show selection</label> &nbsp; <select id="heat" aria-label="Model overlay"><option value="">Detector only</option><option value="unet">U-Net heatmap</option><option value="jepa">JEPA heatmap</option></select></div></div>
<div class="figure"><canvas id="image" width="920" height="690"></canvas></div>
<div id="desc" class="muted"></div>
<div class="controls" style="margin:13px 0"><button id="prev">← Back</button><button id="play">Play</button><button id="next">Next →</button><span id="counter"></span></div>
<div id="strip"></div></section>
<aside class="paper"><small>Inspection goal</small><p id="goal"></p><div id="result"></div><p id="why" class="muted"></p>
<hr><div class="row"><h2>Stage path</h2><span class="muted">µm · untilted XY</span></div><canvas id="stage" width="620" height="320"></canvas>
<div class="muted">Dots show stage centers. The box marks the current field at zero tilt. Reused frames appear in each relevant task.</div>
<hr><h2>Selected acquisition</h2><dl id="data"></dl><div id="times" class="muted"></div>
</aside></div><p class="muted">These results are local estimates from unscored specimens. No answers were submitted. Heatmaps show generic detector responses and carry no official labels. Frame times are wall times. The ZIP preserves the 8-bit analysis PNGs at native scan resolution. Use the arrow keys to move between frames.</p>
</main><script>
const runs=__DATA__, el=id=>document.getElementById(id), labels={unet:'U-Net',jepa:'JEPA',geometry:'Geometry',fusion:'Fusion'};
let r,t,seq=[],i=0,serial=0,timer=null;
const fmt=(v,n=2)=>Number(v).toFixed(n),pretty=s=>s.replaceAll('_',' ').replace(/^./,c=>c.toUpperCase());
function stop(){clearInterval(timer);timer=null;el('play').textContent='Play'}
function button(txt,click,current){let b=document.createElement('button');b.textContent=txt;b.onclick=click;b.setAttribute('aria-current',String(current));return b}
function useRun(j){r=runs[j];let x=r.info;
el('summary').textContent=[x.mode==='sandbox'?'Remote sandbox':'Standalone microscope',r.tasks.length+' tasks',r.frames.length+' unique scans',fmt(x.total_s,1)+' s including setup and close',r.tasks.filter(k=>k.result.accepted).length+' local candidates','No official score'].join('  ·  ');
useTask(r.tasks.find(k=>k.n===t?.n)||r.tasks[0]);}
function useTask(k){
stop();t=k;el('nav').replaceChildren(...r.tasks.map(z=>button(z.n+'  '+pretty(z.task),()=>useTask(z),z===t)));
let n=el('nav').querySelector('[aria-current=true]');el('nav').scrollLeft=n.offsetLeft-el('nav').offsetLeft-30;
const init=r.frames.filter(f=>f.sample===k.specimen&&['start','alignment'].includes(f.role)).map(f=>({frame:f.id}));
seq=[...init,...k.steps].map(s=>({s,f:r.frames.find(v=>v.id===s.frame)}));i=seq.length-1;
el('strip').replaceChildren(...seq.map(({f},j)=>{const b=button(f.id,()=>{stop();i=j;show()},j===i);const img=new Image();img.src=f.url;b.prepend(img);return b}));
el('goal').textContent=k.goal;let z=k.result;
el('result').textContent=z.accepted?(z.value!=null?fmt(z.value,z.unit==='rad'?4:2)+' '+(z.unit==='um'?'µm':'rad')+' · local estimate':'Candidate located'):'Abstained';
el('why').textContent=pretty(z.reason)+(z.stage_um?' · Center at ('+z.stage_um.map(x=>fmt(x)).join(', ')+') µm':'');
show()}
function path(){
const c=el('stage'),g=c.getContext('2d');g.clearRect(0,0,620,320);g.fillStyle='#f1f5f6';g.fillRect(0,0,620,320);
const x=f=>310+f.x_um*.19,y=f=>160-f.y_um*.19;
g.strokeStyle='#bbcdd0';g.beginPath();g.moveTo(0,160);g.lineTo(620,160);g.moveTo(310,0);g.lineTo(310,320);g.stroke();
g.font='21px Arial';g.fillStyle='#536974';g.fillText('−X',10,150);g.fillText('+X',580,150);g.fillText('+Y',320,24);g.fillText('−Y',320,308);
let f=seq[i].f;g.lineWidth=3;g.strokeStyle='#087769';
if(!f.tilt_deg)g.strokeRect(x(f)-.095*f.hfw_um,y(f)-.07125*f.hfw_um,.19*f.hfw_um,.1425*f.hfw_um);
g.beginPath();seq.forEach(({f},j)=>{if(j<=i)g.lineTo(x(f),y(f))});g.stroke();
seq.forEach(({f},j)=>{if(j>i)return;g.beginPath();g.arc(x(f),y(f),j===i?8:5,0,Math.PI*2);g.fillStyle=j===i?'#bd4818':'#105e57';g.fill()})}
async function load(url){let im=new Image();im.src=url;await im.decode();return im}
async function show(){
const token=++serial,{s,f}=seq[i],a=f.readouts,ty=el('heat').value;
let sel=el('strip').children[i];[...el('strip').children].forEach((b,j)=>b.setAttribute('aria-current',String(i===j)));
el('strip').scrollLeft=sel.offsetLeft-el('strip').offsetLeft-70;
el('fid').textContent=f.id+'  ·  '+pretty(f.role)+(f.selected?'  ·  chosen focus':'');
el('counter').textContent=(i+1)+' / '+seq.length;el('prev').disabled=i===0;el('next').disabled=i===seq.length-1;path();
el('data').replaceChildren();
for(const [k,v] of [['Frame size',f.shape[1]+' × '+f.shape[0]],['Stage XY',fmt(f.x_um)+', '+fmt(f.y_um)+' µm'],['Field width',fmt(f.hfw_um)+' µm'],['Magnification',fmt(a.mag,0)+'×'],['Sampling',fmt(f.pixel_um*1000,1)+' nm/px'],['Focus',fmt(f.focus_mm,4)+' mm'],['Voltage',fmt((f.hv||15000)/1000,1)+' kV'],['Dwell',fmt(a.dwell*1e6)+' µs'],['Tilt',fmt(f.tilt_deg,0)+'°'],['Camera time',fmt(f.wall_s)+' s'],['Task after survey',fmt(t.wall_s)+' s']]){
let dt=document.createElement('dt'),dd=document.createElement('dd');dt.textContent=k;dd.textContent=v;el('data').append(dt,dd)}
el('times').textContent=Object.entries(s.timing||{}).map(([k,v])=>pretty(k)+' '+fmt(v*1000,1)+' ms').join(' · ')|| (f.sharpness?'Sharpness '+fmt(f.sharpness,1):'Shared setup or reused frame');
let note=s.check?pretty(s.check.reason):s.candidates?.length?'Ranked regions · 1 is the first choice':f.role==='alignment'?'Image-based sharpness sweep':'Unannotated detector image';
if(s.discarded_next)note+=' · Next scan rejected — '+s.discarded_next.reason; if(ty&&!f.maps[ty])note+=' · This map was not computed for this scan.';
el('desc').textContent=note;
let im=await load(f.url),hm=ty&&f.maps[ty]?await load(f.maps[ty]):null;if(token!==serial)return;
const c=el('image'),g=c.getContext('2d'),W=c.width,H=c.height;g.drawImage(im,0,0,W,H);
if(hm){let layer=document.createElement('canvas');layer.width=W;layer.height=H;let z=layer.getContext('2d');z.drawImage(hm,0,0,W,H);
let px=z.getImageData(0,0,W,H),d=px.data;for(let j=0;j<d.length;j+=4){d[j+3]=.70*d[j];d[j]=255;d[j+1]=81;d[j+2]=18}z.putImageData(px,0,0);g.drawImage(layer,0,0)}
if(el('marks').checked){
function circle(q,n,color){let x=q.x*W/f.shape[1],y=q.y*H/f.shape[0];g.lineWidth=3;g.strokeStyle=color;g.fillStyle=color;g.beginPath();g.arc(x,y,15,0,Math.PI*2);g.stroke();g.font='bold 22px Arial';g.fillText(n,x+16,y-10)}
if(s.candidates)s.candidates.slice(0,3).forEach((q,j)=>circle(q,j+1,j?'#ffd15b':'#42fcdf'));
if(s.check?.accepted&&t.task!=='pillar_taper')circle(s.check,'','#42fcdf');
}
let size=Math.pow(10,Math.floor(Math.log10(f.hfw_um*.22)));if(size*5<=f.hfw_um*.22)size*=5;else if(size*2<=f.hfw_um*.22)size*=2;
g.fillStyle='rgba(0,0,0,.75)';g.fillRect(14,H-68,W*size/f.hfw_um+24,56);g.fillStyle='white';g.font='19px Arial';g.fillText(size+' µm',25,H-40);g.fillRect(25,H-29,W*size/f.hfw_um,4)}
el('run').replaceChildren(...runs.map((r,j)=>new Option(labels[r.info.method]+'  ·  '+r.info.mode,j)));
el('run').onchange=()=>useRun(+el('run').value);el('heat').onchange=show;el('marks').onchange=show;
function move(d){stop();i=Math.max(0,Math.min(seq.length-1,i+d));show()}
el('prev').onclick=()=>move(-1);el('next').onclick=()=>move(1);
el('play').onclick=()=>{if(timer){stop();return}if(i===seq.length-1){i=0;show()}el('play').textContent='Pause';timer=setInterval(()=>{if(i===seq.length-1){stop();return}i++;show()},900)};
document.onkeydown=e=>{if(e.target.tagName!=='SELECT'&&['ArrowLeft','ArrowRight'].includes(e.key))move(e.key==='ArrowLeft'?-1:1)};useRun(0);
</script></body></html>"""

if __name__ == "__main__":
    main()

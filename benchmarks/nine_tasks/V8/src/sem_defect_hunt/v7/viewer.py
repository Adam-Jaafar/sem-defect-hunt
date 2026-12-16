"""A self-contained reviewer for V7 searches, matched V6 runs and sandbox scans.

Only the viewer consumes evaluator data. The run summaries and projections
are computed by the same offline evaluator that grades the inspection logs.
The preview writer processes one grayscale PNG at a time and bounds output.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image

from ..v5.planner import GOALS, TASKS
from ..v6.blind import evaluate

MAX_BYTES = 40_000_000


def _read(folder, name):
    return json.loads((folder / (name + ".json")).read_text(encoding="utf-8"))


def _keep(d, fields):
    return {k: d[k] for k in fields.split() if d.get(k) is not None}


def _compact_step(step):
    """Retain logged choices and geometry. Never embed an unfiltered run file."""
    x = _keep(step, "action decision reason choice region reused")
    if "timing" in step:
        x["timing"] = {
            k: v for k, v in step["timing"].items() if isinstance(v, (int, float))
        }
    if "windows_um" in step:
        x["windows_um"] = step["windows_um"]
    if step.get("check"):
        x["check"] = _keep(step["check"], "accepted reason x y value unit score")
    if step.get("candidates"):
        x["candidates"] = [
            _keep(v, "x y sx sy score priority reason") for v in step["candidates"][:3]
        ]
    if step.get("discarded_next"):
        x["rejected"] = step["discarded_next"].get("reason")
    return x


def _frames(folder, frames, images, checks=None):
    views = []
    seen = set()
    for item in frames:
        fid = item["id"]
        if fid in seen or not re.fullmatch(r"F[0-9]+", fid):
            raise ValueError("Invalid or repeated frame ID")
        seen.add(fid)
        path = folder / (fid + ".png")
        if not path.is_file():
            raise FileNotFoundError(path)
        image_id = len(images)
        images.append((path, item["role"]))
        f = _keep(
            item,
            "id shape sample role task x_um y_um hfw_um pixel_um tilt_deg "
            "focus_mm wall_s hv probe selected focus_selected sharpness stigX stigY",
        )
        f["img"] = image_id
        ro = item.get("readouts", {})
        f.update(_keep(ro, "dwell mag frameTime hv spot contrast brightness"))
        f["pitch"] = item["pixel_um"] * (1 + (ro["stage"]["wd"] - ro["focus"]) / 0.04)
        if ro.get("alignment"):
            f["alignment"] = _keep(
                ro["alignment"], "decision reference_score minimum_gain"
            )
        if checks is not None:
            # Positions from the post-run evaluator are measured from pixel
            # edges. Predicted positions below use zero-based pixel centers.
            c = checks[fid]
            f["ref"] = [c["target_column"], c["target_row"]]
            f["inside"] = c["intersects"]
            f["distance"] = c["edge_distance_um"]
        views.append(f)
    return views


def _case(task, n, frames):
    if task["task"] != TASKS[n - 1]:
        raise ValueError("Task and folder disagree")
    links = {s["frame"] for s in task["steps"]}
    if not links <= {f["id"] for f in frames}:
        raise ValueError("Task references missing detector image")
    trace = {}
    for s in task["steps"]:
        trace.setdefault(s["frame"], []).append(_compact_step(s))
    result = _keep(task["result"], "accepted reason x y value unit score stage_um")
    return dict(
        n=n,
        name=task["task"],
        goal=task.get("goal") or GOALS[task["task"]],
        sample=task["specimen"],
        result=result,
        trace=trace,
        frames=frames,
        task_s=task.get("wall_s"),
        new_frames=task.get("new_frames"),
    )


def _episode(folder, n, run_id, images):
    row, projections = evaluate(folder)
    row["preacquired"] = bool(_read(folder, "evaluator").get("preacquired"))
    if row["task"] != n:
        raise ValueError("Evaluation task ID disagrees with path")
    raw = _read(folder, "frames")
    (task,) = _read(folder, "tasks")
    frames = _frames(folder, raw, images, {f["frame"]: f for f in projections})
    episode = _case(task, n, frames)
    episode.update(run=run_id, grade=row)
    return episode


def _live(folder, images):
    info = _read(folder, "run")
    if info.get("mode") != "sandbox":
        raise ValueError("Expected a sandbox run for --live")
    frames = _frames(folder, _read(folder, "frames"), images)
    cases = []
    for task in sorted(_read(folder, "tasks"), key=lambda t: TASKS.index(t["task"])):
        n = TASKS.index(task["task"]) + 1
        used = {s["frame"] for s in task["steps"]}
        selected = [
            f
            for f in frames
            if f["id"] in used
            or (
                f["sample"] == task["specimen"]
                and (
                    f.get("task") == task["task"]
                    or f["role"] in ("start", "survey", "supplement", "alignment")
                )
            )
        ]
        if not selected:
            raise ValueError(f"Missing scans in sandbox task {n}")
        case = _case(task, n, selected)
        case["run"] = "Live"
        cases.append(case)
    # Include the original chronological scans, with any unlinked diagnostics.
    return dict(
        cases=cases,
        frames=frames,
        total_s=info.get("total_s"),
        complete=info.get("complete"),
    )


def collect(runs, baseline, live):
    """R00 is always excluded from generalization estimates."""
    images, blind, matched = [], [], []
    for i in range(11):
        run_id = f"R{i:02}"
        for n in range(1, 10):
            folder = runs / run_id / f"T{n:02}"
            if not (folder / "evaluator.json").is_file():
                continue
            case = _episode(folder, n, run_id, images)
            if i:
                blind.append(case)
            else:
                old = _episode(baseline / f"task_{n:02}", n, "V6", images)
                for k in ("seed", "specimen", "name"):
                    if old["grade"][k] != case["grade"][k]:
                        raise ValueError(f"Matched task {n} has a different {k}")
                matched.append([case, old])
    if not blind and not matched:
        raise ValueError("No completed evaluation episodes")
    data = dict(
        blind=blind,
        matched=matched,
        live=_live(live, images),
        names=list(TASKS),
        count=len(images),
    )
    return data, images


def _preview(path, limit, weight):
    """A bounded JPEG. Shrink dense images instead of cutting off scan edges."""
    with Image.open(path, formats=("PNG",)) as im:
        if im.mode != "L" or im.width * 3 != im.height * 4:
            raise ValueError(f"Expected an 8-bit 4:3 detector plane in {path.name}")
        width = min(im.width, int(700 * math.sqrt(weight)))
        for q in (81, 72, 68, 62, 55, 45, 30):
            width -= width % 4
            thumb = im.resize((width, width * 3 // 4), Image.Resampling.LANCZOS)
            stream = io.BytesIO()
            thumb.save(stream, "JPEG", quality=q, optimize=False)
            out = stream.getvalue()
            if (len(out) + 2) // 3 * 4 <= limit:
                return base64.b64encode(out)
            width = max(
                40, int(width * min(0.93, math.sqrt(limit * 0.75 / len(out)) * 1.05))
            )
    raise ValueError("The requested file budget is too small for every image")


def build(out, runs, baseline, live, max_bytes=MAX_BYTES):
    data, images = collect(runs, baseline, live)
    return render(out, data, images, TEMPLATE, max_bytes)


def render(out, data, images, template, max_bytes=MAX_BYTES):
    meta = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    pre, post = template.replace("__DATA__", meta.replace("<", "\\u003c")).split(
        "__JPEG_LIST__"
    )
    pre, post = pre.encode(), post.encode()
    free = max_bytes - len(pre) - len(post) - len(images) * 3
    if free < len(images) * 900:
        raise ValueError("The requested file budget cannot hold every scan")
    weights = [
        {
            "alignment": 0.53,
            "start": 0.70,
            "survey": 1.00,
            "supplement": 1.00,
            "detail": 1.28,
            "tilted": 1.28,
        }.get(role, 0.90)
        for _, role in images
    ]
    left = sum(weights)
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile(dir=out.parent, delete=False, suffix=".part") as f:
            temp = Path(f.name)
            f.write(pre)
            for i, ((path, _), w) in enumerate(zip(images, weights)):
                payload = _preview(path, int(free * w / left), w)
                f.write((b"," if i else b"") + b'"' + payload + b'"')
                free -= len(payload)
                left -= w
            f.write(post)
            if f.tell() > max_bytes:
                raise ValueError("HTML exceeds the file limit")
        temp.replace(out)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return len(data["blind"]), len(data["matched"]), len(images)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "runs", "live", "baseline"):
        parser.add_argument("--" + name, required=True, type=Path)
    a = parser.parse_args()
    counts = build(a.out, a.runs, a.baseline, a.live)
    print("%d held-out episodes, %d pairs, %d images" % counts)
    print(f"{a.out.stat().st_size / 1e6:.2f} MB")


TEMPLATE = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>SEM Agent V7 · Inspection review</title>
<style>
:root{--ink:#162f3f;--muted:#506774;--line:#d5dfe1;--sea:#00685c;--tint:#e3f2ee;--rust:#9c4013;--warm:#feeee4}
*{box-sizing:border-box}
body{margin:0;background:#f4f7f7;color:var(--ink);font:14px/1.43 system-ui,-apple-system,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1470px;padding:20px 3vw;margin:auto}
h1,h2,h3,p{margin:0}h1{font-size:26px;letter-spacing:-.9px;line-height:1.2}h2{font-size:19px;letter-spacing:-.45px}h3{font-size:14px}
p{margin:5px 0}.muted,footer{color:var(--muted);font-size:13px}
small{font-size:11px;letter-spacing:1.4px;font-weight:700;text-transform:uppercase;color:var(--sea)}
header,.row,.tabs,.tools{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
header,.row{justify-content:space-between}
button,select{font:inherit;font-weight:530;cursor:pointer;background:white;color:var(--ink);border:1px solid #bacbcf;border-radius:5px;padding:7px 10px}
button:hover,select:hover{border-color:var(--sea)}button[aria-pressed=true],#play{background:var(--sea);color:white;border-color:var(--sea)}
button:disabled{opacity:.45;cursor:default}button:focus-visible,select:focus-visible,a:focus-visible{outline:3px solid #ffa536;outline-offset:2px}
#summary{margin:12px 0 13px;display:flex;gap:18px;align-items:center;flex-wrap:wrap}
#summary span{font-size:13px;color:var(--muted)}#summary b{font-size:18px;color:var(--ink);margin-right:4px}
#tasks{display:grid;grid-template-columns:repeat(9,minmax(0,1fr));gap:5px}
#tasks button{text-align:left;font-size:13px;line-height:1.25;padding:8px;font-weight:600}
#tasks button span{display:block;font-size:11px;opacity:.85;margin-bottom:4px}
#choices{margin:12px 0;gap:5px}
#choices button{padding:6px 9px;font-size:13px}
#choices .pass,#choices .miss,#choices .withheld{border-color:transparent}
.pass{background:var(--tint);color:var(--sea)}.miss{background:var(--warm);color:var(--rust)}.withheld{background:#e5ebee;color:#405865}
#choices button[aria-pressed=true]{box-shadow:0 0 0 2px white,0 0 0 4px #163e4a;margin:0 3px}
#legend{font-size:12px;color:var(--muted);margin-left:7px}
#layout{display:grid;align-items:start;grid-template-columns:minmax(0,1fr) minmax(330px,32%);gap:14px}
section,aside{background:white;min-width:0;border-radius:8px;border:1px solid var(--line);padding:15px}
#id{font-size:15px}.tools{font-size:13px}input{accent-color:var(--sea);vertical-align:middle;margin:0 4px 3px 0}
figure{background:#112634;margin:10px 0 6px}
canvas{display:block;width:100%;height:auto}#sem{max-height:57vh;object-fit:contain;cursor:zoom-in}
#sem.magnified{cursor:zoom-out}#stage{max-height:128px;background:#f3f6f6;margin:7px auto}
#caption{min-height:19px;margin:0 0 9px}
#strip{display:flex;gap:5px;overflow-x:auto;padding:4px 0 7px;scrollbar-color:#b5c6c9 #f0f4f5}
#strip button{font-size:11px;white-space:nowrap;padding:4px;flex:none}
#strip img{display:block;width:70px;height:52px;margin:0 auto 4px}
#controls{margin-bottom:7px}
#response{padding:4px 8px;font-weight:650;border-radius:4px;font-size:13px}
aside>div+div{border-top:1px solid var(--line);margin-top:11px;padding-top:10px}
#choice{font-size:15px;font-weight:530}
dl{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:4px 9px;margin:8px 0 0;font-size:13px}
dt{color:var(--muted)}dd{margin:0;text-align:right;font-weight:520}
#finding{margin:7px 0 2px}
#why{border-left:3px solid #418d83;padding-left:12px}
#comparison{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:10px}
#comparison:empty{display:none}
footer{margin:12px 0 0}
[hidden]{display:none!important}
@media(max-width:1040px){main{padding:14px}#tasks{display:flex;flex-wrap:nowrap;overflow-x:auto;padding-bottom:3px}#tasks button{min-width:118px}#layout{grid-template-columns:minmax(0,1fr) 308px}section,aside{padding:11px}#summary{gap:10px}}
@media(max-width:800px){main{padding:11px}#layout{grid-template-columns:minmax(0,1fr)}#sem{max-height:none}#id{width:100%}h1{font-size:22px}.tabs{gap:5px;width:100%}.tabs button{flex:auto;padding:7px 6px;font-size:13px}#strip img{width:57px;height:43px}#legend{margin:6px 0 0;width:100%}#summary{margin-bottom:10px}#summary b{font-size:16px}}
</style></head>
<body><main>
<header>
<div><small>SEM Agent V7 &nbsp; / &nbsp; Recorded scans</small><h1>Inspection review</h1></div>
<nav id="tabs" class="tabs" aria-label="Evaluation"></nav>
</header>
<div id="summary"></div>
<nav id="tasks" aria-label="Select a defect task"></nav>
<nav class="tools" id="choices" aria-label="Select a search"></nav>
<div id="comparison" class="muted"></div>
<div id="layout"><section>
<div class="row"><b id="id"></b><div class="tools">
<label><input type="checkbox" id="marks" checked>Agent</label>
<label id="truthLabel"><input type="checkbox" id="truth" checked>Reference</label>
<select id="jump" aria-label="Go to scan"></select>
</div></div>
<figure><canvas id="sem" width="1024" height="768" aria-label="SEM image with optional annotations"></canvas></figure>
<p class="muted" id="caption"></p>
<div class="row" id="controls"><div class="tools">
<button id="prev" aria-label="Previous frame">← Back</button>
<button id="play">Play</button><button id="next" aria-label="Next frame">Next →</button>
</div><span class="muted" id="position"></span></div>
<div id="strip" aria-label="Image previews"></div>
</section>
<aside>
<div><div class="row"><small id="case"></small><span id="response"></span></div>
<h2 id="title"></h2><p id="goal"></p><p id="finding"></p>
<dl id="results"></dl></div>
<div id="why"><small>Scan decision</small><p id="choice"></p><p id="outcome" class="muted"></p></div>
<div><div class="row"><h3>Stage path</h3><span class="muted">X, Y in µm</span></div>
<canvas id="stage" width="660" height="230"></canvas><div id="trace" class="muted"></div></div>
<div><h3>Selected scan</h3><dl id="meta"></dl><p id="timing" class="muted"></p></div>
</aside></div>
<footer id="limitations"></footer>
</main>
<script>
const data=__DATA__, pictures=[__JPEG_LIST__], $=s=>document.getElementById(s);
const labels=["V7 blind tests","V7 vs V6","Live sandbox"];
let view=0,task=1,rep=0,which=0,full=false,active,frames=[],steps=[],idx=0,token=0,clock=null,pic=null,zoom=null;
const fmt=(n,k=2)=>n==null?"—":Number(n).toFixed(k);
const number=n=>String(n).padStart(2,"0");
const nice=s=>String(s||"").replaceAll("_"," ").replace(/^./,c=>c.toUpperCase());
const status=a=>a.grade?(a.grade.hit?"Pass":a.result.accepted?"Wrong":"Abstained"):(a.result.accepted?"Candidate":"Abstained");
const kind=a=>a.grade?.hit?"pass":a.result.accepted&&a.grade?"miss":"withheld";
const mark=a=>a.grade?.hit?"✓":a.result.accepted?"×":"–";
const median=a=>{let x=a.slice().sort((a,b)=>a-b);return x.length?(x[Math.floor((x.length-1)/2)]+x[Math.floor(x.length/2)])/2:null};
const source=f=>"data:image/jpeg;base64,"+pictures[f.img];
const frame=()=>frames[idx], step=()=>steps[idx]||{};
function elem(tag,txt,cls=""){let e=document.createElement(tag);e.textContent=txt;e.className=cls;return e}
function btn(text,fn,on=false,cls=""){let b=elem("button",text,cls);b.onclick=fn;b.setAttribute("aria-pressed",String(on));return b}
function metric(v,t){let s=elem("span"," "+t);s.prepend(elem("b",v));$("summary").append(s)}
function rows(id,pairs){let e=$(id);e.replaceChildren();for(let [k,v] of pairs){if(v!=null&&v!=="")e.append(elem("dt",k),elem("dd",v))}}
function stop(){clearInterval(clock);clock=null;$("play").textContent="Play"}
function center(id,j){let bar=$(id),b=bar.children[j];if(!b)return;let x=b.offsetLeft-bar.offsetLeft;if(x<bar.scrollLeft||x+b.offsetWidth>bar.scrollLeft+bar.clientWidth)bar.scrollLeft=x-(bar.clientWidth-b.offsetWidth)/2}
function cases(n){return view===0?data.blind.filter(a=>a.n===n):view===1?(data.matched.find(p=>p[0].n===n)||[]):data.live.cases.filter(a=>a.n===n)}
function tab(v){
stop();view=v;which=0;rep=0;full=false;
$("tabs").replaceChildren(...labels.map((s,j)=>{let b=btn(s,()=>tab(j),j===view);b.disabled=![data.blind,data.matched,data.live.cases][j].length;return b}));
$("summary").replaceChildren();
let a=data.blind,txt;
if(view===0){
metric(a.filter(q=>q.grade.hit).length+" / "+a.length,"passed");
metric(a.filter(q=>!q.grade.hit&&q.result.accepted).length,"wrong estimates");
metric(a.filter(q=>!q.result.accepted).length,"abstentions");
metric(fmt(median(a.map(q=>q.grade.total_s)),1)+" s","median per search");
metric(a.reduce((s,q)=>s+q.frames.length,0),"scans");
txt="These are offline tests under local tolerances. Tasks 1–8 use the original 80 cases. Taper uses ten new cases after stigmation correction and a twin-specific calibration. The reported total includes setup, positioning, imaging and analysis.";
if(a.some(q=>q.grade.preacquired))txt+=" For reused surveys, times include the original acquisition and specimen reload.";
}else if(view===1){
for(let k=0;k<2;k++){let a=data.matched.map(p=>p[k]);metric(a.filter(q=>q.grade.hit).length+" / "+a.length,(k?"V6":"V7")+" passed");metric(fmt(median(a.map(q=>q.grade.total_s)),1)+" s",(k?"V6":"V7")+" median")}
txt="R00 compares the first V7 pass before fixes to tasks 4 and 9 with the earlier V6 run on the same specimen seed. They are separate from the blind holdout set. Runtime depends on the machine and other workloads.";
}else{
metric(data.live.cases.length,"tasks");metric(data.live.cases.filter(q=>q.result.accepted).length,"local candidates");metric(data.live.frames.length,"unique scans");
if(data.live.total_s!=null)metric(fmt(data.live.total_s,1)+" s","total wall time");
metric("Unscored",data.live.complete?"sandbox":"partial run");
txt="The live sandbox provides no reference labels. Local candidates have no official verdict. Shared frames appear under each relevant task. The full scan sequence counts each acquisition once.";
}
$("limitations").textContent=txt+(view<2?" Gold crosses are projected after the search. A reference inside the field can still be unresolved. For taper, the reference marks the array center.":"")+" All images are compressed previews. Use the original detector files for measurement. Click an image to magnify. Arrow keys move through frames.";
$("truthLabel").hidden=view===2;
if(!cases(task).length)task=data.names.findIndex((_,j)=>cases(j+1).length)+1;
choose(task)}
function choose(n,r=0){
stop();task=n;rep=r;full=false;
$("tasks").replaceChildren(...data.names.map((name,j)=>{
let a=cases(j+1),tag="";
if(a.length)tag=view===0?a.filter(q=>q.grade.hit).length+" / "+a.length:view===1?a.map(mark).join("   "):status(a[0]);
let b=btn(nice(name),()=>choose(j+1),j+1===task);
b.prepend(elem("span",number(j+1)+(tag?"  ·  "+tag:"")));b.disabled=!a.length;return b}));
center("tasks",n-1);openCase()}
function openCase(){
stop();let group=cases(task);
active=group[view===1?which:rep]||group[0];let opts=$("choices");opts.replaceChildren();$("comparison").replaceChildren();
if(view===0){
group.forEach((a,j)=>{let b=btn(a.run+"  "+mark(a),()=>choose(task,j),a===active,kind(a));
b.title=[status(a),a.grade.diagnosis,fmt(a.grade.total_s,1)+" s"].join(" · ");opts.append(b)});
let legend=elem("span","✓ Passed   ·   × Wrong   ·   – Abstained");legend.id="legend";opts.append(legend)
}else if(view===1){
group.forEach((a,j)=>opts.append(btn((j?"V6":"V7")+"  ·  "+status(a)+"  ·  "+a.frames.length+" scans  ·  "+fmt(a.grade.total_s,1)+" s",()=>{which=j;openCase()},j===which)));
let [v7,v6]=group;
$("comparison").textContent="Matched seed "+active.grade.seed+"   ·   V7 took "+fmt(v7.grade.total_s/v6.grade.total_s*100,1)+"% of V6 wall time. "+(v6.grade.hit!==v7.grade.hit?"The outcome changed.":"")
}else{
opts.append(btn("Task scans",()=>{full=false;openCase()},!full),btn("All "+data.live.frames.length+" scans",()=>{full=true;openCase()},full))}
frames=full?data.live.frames:active.frames;idx=0;
steps=frames.map(f=>active.trace[f.id]?.[0]||{});
if(!full){
let last=frames.map((f,j)=>steps[j]?.check?.accepted?j:-1).filter(j=>j>=0);
idx=last.length?last.at(-1):frames.length-1
}
$("strip").replaceChildren(...frames.map((f,j)=>{let b=btn(f.id,()=>go(j));b.title=nice(f.role);let m=new Image();m.src=source(f);m.alt="";b.prepend(m);return b}));
$("jump").replaceChildren(...frames.map((f,j)=>new Option(f.id+"  ·  "+nice(f.role)+(f.tilt_deg?" "+fmt(f.tilt_deg,0)+"°":""),j)));
show()}
function summary(){
let a=active,r=a.result,g=a.grade,unit=task===9?" rad":" µm",value=v=>fmt(v,task===9?4:2)+unit;
$("case").textContent=[view===1?(which?"V6":"V7"):a.run,a.sample].join("  /  ");
$("title").textContent=number(a.n)+"  "+nice(a.name);$("goal").textContent=a.goal;
$("response").textContent=status(a);$("response").className=kind(a);
let reason=nice(r.reason);
if(g&&!g.hit)reason=nice(g.diagnosis).replace("after alignment","in follow-up fields")+". "+reason;
$("finding").textContent=reason;
let list=[];
if(g){
list.push([g.preacquired?"Combined elapsed time":"Search wall time",fmt(g.total_s,2)+" s"],["Camera time",fmt(g.capture_s)+" s"],["Image analysis",fmt(g.inference_s*1000,1)+" ms"]);
if(g.preacquired)list.push(["Surveys","Previously acquired"]);
if(g.site_error_um!=null&&a.n!==9)list.push(["Site error / tolerance",fmt(g.site_error_um)+" / "+fmt(g.site_tolerance_um)+" µm"]);
if(g.expected_value!=null){list.push(["Reference",value(g.expected_value)]);
if(g.measure_tolerance!=null)list.push(["Tolerance",g.error_units==="rad"?value(g.measure_tolerance):fmt(g.measure_tolerance*100,0)+"%"])}
if(g.detail_frames&&a.n!==9)list.push(["Reference in detail",g.detail_in_view+" / "+g.detail_frames+" scans"])
}else{
if(a.task_s!=null)list.push(["After setup",fmt(a.task_s)+" s"]);
if(a.new_frames!=null)list.push(["New scans",a.new_frames])}
if(r.value!=null)list.push(["Agent estimate",value(r.value)]);
if(r.stage_um)list.push(["Estimated stage XY",r.stage_um.map(x=>fmt(x)).join(", ")+" µm"]);
rows("results",list)}
function explain(){
let f=frame(),s=step(),check=s.check;
let msg=nice(s.action||s.reason),out=[];
if(!msg||["rank","refine","scan","local"].includes(s.action)){
if(f.role==="survey")msg="Survey the specimen and rank regions for this task.";
else if(f.role==="supplement")msg="Cover the opposite side of the stage.";
else if(f.role==="alignment"||f.probe)msg="Compare "+(f.probe||"focus")+" settings at one position.";
else if(f.role==="tilted")msg="Inspect the pillar sidewalls at "+fmt(f.tilt_deg,0)+"°.";
else if(f.role==="start")msg="Record the initial stage position.";
else if(s.action==="refine")msg="Revisit a promising region at finer sampling.";
else if(s.choice!=null)msg="Inspect survey region "+(s.choice+1)+".";
else msg="Check the target geometry in this field."}
if(s.reason&&s.action)out.push(nice(s.reason));
if(s.windows_um)out.push(s.windows_um.length+" proposed fields");
if(s.region)out.push("Inspection "+s.region);
if(s.candidates?.length&&s.candidates[0].reason)out.push("Top region · "+nice(s.candidates[0].reason));
if(f.alignment?.decision)out.push(nice(f.alignment.decision));
if(f.selected)out.push("Selected setting");
if(check?.reason)out.push(nice(check.reason));
if(s.rejected)out.push("Following scan rejected · "+s.rejected);
if(s.reused&&!["survey","supplement"].includes(f.role))out.push("Reused scan");
$("choice").textContent=msg;$("outcome").textContent=out.join("   ·   ");
let details=[["Stage X, Y",fmt(f.x_um)+", "+fmt(f.y_um)+" µm"],["Field width",fmt(f.hfw_um)+" µm"],["Sampling",fmt(f.pitch*1000,2)+" nm/px"],["Focus",fmt(f.focus_mm,5)+" mm"],["Tilt",fmt(f.tilt_deg,1)+"°"],["Raster",f.shape[1]+" × "+f.shape[0]+" px"]];
if(f.hv)details.push(["Voltage",fmt(f.hv/1000,1)+" kV"]);
if(f.dwell)details.push(["Dwell",fmt(f.dwell*1e6)+" µs"]);
if(f.sharpness!=null)details.push(["Sharpness",fmt(f.sharpness)]);
details.push(["Camera wall time",fmt(f.wall_s)+" s"]);rows("meta",details);
$("timing").textContent=Object.entries(s.timing||{}).map(([k,v])=>nice(k)+" "+fmt(v*1000,1)+" ms").join("   ·   ")}
function show(){
let f=frame();zoom=null;pic=null;
if(full){
let choices=data.live.cases.filter(a=>a.frames.some(z=>z.id===f.id));
active=choices.find(a=>a.name===f.task)||choices[0]||data.live.cases.find(a=>a.sample===f.sample)||active;task=active.n;
steps[idx]=active.trace[f.id]?.[0]||{};
Array.from($("tasks").children).forEach((b,j)=>b.setAttribute("aria-pressed",String(j+1===task)));center("tasks",task-1)}
summary();explain();mapStage();
$("id").textContent=[f.id,nice(f.role),f.tilt_deg?fmt(f.tilt_deg,0)+"°":"",f.probe||""].filter(Boolean).join("  ·  ");
$("jump").value=idx;$("prev").disabled=!idx;$("next").disabled=idx===frames.length-1;
$("position").textContent="Frame "+(idx+1)+" of "+frames.length;
Array.from($("strip").children).forEach((b,j)=>b.setAttribute("aria-pressed",String(j===idx)));center("strip",idx);
let id=++token,m=new Image();m.onload=()=>{if(id===token){pic=m;draw()}};m.src=source(f);draw()}
function mapStage(){
let c=$("stage"),g=c.getContext("2d"),f=frame(),a=active.grade,W=c.width,H=c.height;
g.clearRect(0,0,W,H);let points=frames.slice(0,idx+1).filter(t=>t.sample===f.sample);
let ref=a&&$("truth").checked?{x_um:a.stage_x_um,y_um:a.stage_y_um}:null;
let X=points.map(t=>t.x_um),Y=points.map(t=>t.y_um);
if(ref){X.push(ref.x_um);Y.push(ref.y_um)}
let fw=f.tilt_deg?0:f.hfw_um;
X.push(f.x_um-fw/2,f.x_um+fw/2);Y.push(f.y_um-fw*.375,f.y_um+fw*.375);
let x0=Math.min(...X),x1=Math.max(...X),y0=Math.min(...Y),y1=Math.max(...Y);
let scale=Math.min((W-80)/Math.max(1,x1-x0),(H-40)/Math.max(1,y1-y0));
let x=q=>W*.5+(q.x_um-(x0+x1)/2)*scale,y=q=>H*.5-(q.y_um-(y0+y1)/2)*scale;
g.lineWidth=2;g.strokeStyle="#bdd0d4";g.beginPath();g.moveTo(W/2,0);g.lineTo(W/2,H);g.moveTo(0,H/2);g.lineTo(W,H/2);g.stroke();
g.font="22px Arial";g.fillStyle="#44626c";g.fillText("+Y",8,25);g.fillText("+X",W-42,H-8);
g.lineWidth=3;g.strokeStyle="#007766";
if(fw)g.strokeRect(x(f)-fw*scale*.5,y(f)-fw*scale*.375,fw*scale,fw*scale*.75);
g.strokeStyle="#4b7183";g.beginPath();points.forEach(q=>g.lineTo(x(q),y(q)));g.stroke();
points.forEach(q=>{g.fillStyle=q===f?"#c24910":"#244f67";g.beginPath();g.arc(x(q),y(q),q===f?10:5,0,2*Math.PI);g.fill()});
if(ref){g.lineWidth=5;g.strokeStyle="#ab7700";g.beginPath();g.moveTo(x(ref)-14,y(ref));g.lineTo(x(ref)+14,y(ref));g.moveTo(x(ref),y(ref)-14);g.lineTo(x(ref),y(ref)+14);g.stroke()}
$("trace").textContent="Orange point = current position"+(ref?"   ·   Gold cross = reference":"")+(fw?"   ·   Green box = current field":"")}
function draw(){
let c=$("sem"),g=c.getContext("2d"),W=c.width,H=c.height,f=frame(),s=step(),legend=[];
g.fillStyle="#122531";g.fillRect(0,0,W,H);$("caption").textContent="";c.classList.toggle("magnified",!!zoom);
if(!pic)return;
let z=zoom?2.8:1,lo=v=>Math.max(0,Math.min(1-1/z,v-.5/z)),left=lo(zoom?.x||0),top=lo(zoom?.y||0);
g.drawImage(pic,left*pic.width,top*pic.height,pic.width/z,pic.height/z,0,0,W,H);
let X=u=>(u/f.shape[1]-left)*W*z,Y=v=>(v/f.shape[0]-top)*H*z;
function badge(u,v,color,cross=false,rank="",dashed=false,r=19){
let x=X(u),y=Y(v);if(x<-24||y<-24||x>W+24||y>H+24)return;
g.save();g.beginPath();
if(cross){g.moveTo(x-r,y);g.lineTo(x+r,y);g.moveTo(x,y-r);g.lineTo(x,y+r)}
else g.arc(x,y,r,0,Math.PI*2);
if(dashed)g.setLineDash([8,5]);g.strokeStyle="rgba(4,13,25,.88)";g.lineWidth=6;g.stroke();g.strokeStyle=color;g.lineWidth=3;g.stroke();g.setLineDash([]);
if(rank){g.fillStyle=color;g.font="bold 21px Arial";g.strokeStyle="#172736";g.lineWidth=4;g.strokeText(rank,x+r+3,y-8);g.fillText(rank,x+r+3,y-8)}
g.restore()}
if($("marks").checked){
let windows=active.trace&&Object.values(active.trace).flat().find(x=>x.windows_um)?.windows_um;
if(windows?.length&&["survey","supplement"].includes(f.role)){
let visible=0;
windows.slice(0,8).forEach(([x,y,w],j)=>{
let u=f.shape[1]/2+(f.x_um-x)/f.pitch,v=f.shape[0]/2+(f.y_um-y)/f.pitch;
if(u<0||v<0||u>f.shape[1]||v>f.shape[0])return;
visible++;badge(u,v,"#6cecff",false,String(j+1),false,13)});
if(visible)legend.push("Blue numbers = proposed regions"+(windows.length>8?" (first eight)":""))}
else if(s.candidates?.length){
s.candidates.forEach((p,j)=>{if(p.x!=null&&p.y!=null)badge(p.x+.5,p.y+.5,"#6cecff",false,String(j+1),false,13)});
legend.push("Blue numbers = ranked regions")}
if(s.check?.x!=null&&s.check?.y!=null&&task!==9){
let p=s.check;badge(p.x+.5,p.y+.5,p.accepted?"#51ffe1":"#ff9352",false,"",!p.accepted,23);
legend.push(p.accepted?"Mint ring = accepted":"Dashed ring = rejected")}}
if(f.ref&&$("truth").checked){
if(f.inside){badge(f.ref[0],f.ref[1],"#ffd252",true,"",false,15);legend.push("Gold cross = reference")}
else legend.push("Reference lies "+fmt(f.distance,1)+" µm beyond this field")}
$("caption").textContent=legend.join("   ·   ")||"Detector image";
let span=f.pitch*f.shape[1]/z,bar=10**Math.floor(Math.log10(span*.2));bar*=bar*5<=span*.2?5:bar*2<=span*.2?2:1;
let len=W*bar/span;g.fillStyle="rgba(0,0,0,.75)";g.fillRect(14,H-74,Math.max(len,108)+26,60);
g.fillStyle="white";g.font="22px Arial";g.fillText(bar<1?fmt(bar*1000,0)+" nm":Number(bar.toPrecision(3))+" µm",27,H-44);
g.fillRect(27,H-33,len,5)}
function go(j){stop();idx=Math.max(0,Math.min(frames.length-1,j));show()}
$("prev").onclick=()=>go(idx-1);$("next").onclick=()=>go(idx+1);$("jump").onchange=()=>go(+$("jump").value);
$("play").onclick=()=>{if(clock){stop();return}if(idx===frames.length-1){idx=0;show()}$("play").textContent="Pause";clock=setInterval(()=>{if(idx===frames.length-1){stop();return}idx++;show()},1250)};
$("truth").onchange=()=>{mapStage();draw()};$("marks").onchange=draw;
$("sem").onclick=e=>{stop();let b=$("sem").getBoundingClientRect(),w=Math.min(b.width,b.height*4/3),h=w*.75;
zoom=zoom?null:{x:(e.clientX-b.left-(b.width-w)*.5)/w,y:(e.clientY-b.top-(b.height-h)*.5)/h};draw()};
document.addEventListener("keydown",e=>{if(e.target.tagName!=="SELECT"&&["ArrowLeft","ArrowRight"].includes(e.key)){e.preventDefault();go(idx+(e.key==="ArrowLeft"?-1:1))}});
tab(data.blind.length?0:data.matched.length?1:2);
</script></body></html>"""


if __name__ == "__main__":
    main()

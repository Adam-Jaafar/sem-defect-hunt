"""Write a standalone review of unsubmitted Virtual SEM practice recordings.

Run with an input directory containing T01, T02, ... and an HTML output path.
Each scan is included once, regardless of controller reuse. The viewer never
contacts the simulator and never consults reference data or raw HTTP logs.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re

from ..v5.planner import GOALS, TASKS
from ..v7 import viewer as base


def _public(data):
    """Limit embedded metadata to display data and strip accidental identifiers."""
    if isinstance(data, str):
        clean = re.sub(r"(?i)/v1/sessions/[^\s/]+", "[session]", data)
        clean = re.sub(
            r"(?i)(?:x-api-key|authorization|bearer)\s*[:=]?\s*\S+", "[private]", clean
        )
        clean = re.sub(r"(?<!\w)[\w-]{32,}(?!\w)", "[private]", clean)
        return clean.replace("__JPEG_LIST__", "")
    if isinstance(data, dict):
        return {k: _public(x) for k, x in data.items()}
    if isinstance(data, list):
        return [_public(x) for x in data]
    if isinstance(data, float) and not math.isfinite(data):
        return None
    return data


def _load(folder, name, empty):
    file = folder / (name + ".json")
    return json.loads(file.read_text(encoding="utf-8")) if file.exists() else empty


def _field(info, key):
    # Some logs record the full public status, others only the number.
    v = info.get(key)
    if isinstance(v, dict):
        v = v.get("attempts_left")
    if type(v) is int and 0 <= v <= 1000:
        return v
    return None


def _collect_one(folder, n, images):
    name = TASKS[n - 1]
    info = _load(folder, "run", {})
    description = _load(folder, "brief", {})
    usage = info.get("usage") or {}
    attempts = _field(usage, "attempts_used")
    if attempts or info.get("submitted") or info.get("submissions"):
        raise ValueError("Expected practice runs with no submissions")
    tasks = _load(folder, "tasks", [])
    raw = _load(folder, "frames", [])
    if not raw and not tasks and not info:
        return None
    if len(tasks) > 1:
        raise ValueError(f"Expected one task in {folder.name}")
    record = tasks[0] if tasks else {}
    if record and record["task"] != name:
        raise ValueError(f"Task does not match {folder.name}")
    result = base._keep(
        record.get("result") or {}, "accepted reason stage_um value unit"
    )
    # The controller writes a first estimate before its confirmation scan.
    # A partial recording cannot count as a completed local decision.
    if info.get("complete") is False:
        result = {}
    # Compute the same stage-plane pitch as the controller. Include every
    # acquired image, including alignment probes without a matching decision.
    frames = base._frames(folder, raw, images)
    for frame, item in zip(frames, raw):
        frame.update(
            base._keep(item, "elapsed_s contrast brightness mag dwell detector pass")
        )
        for k in ("stigX", "stigY"):
            if frame.get(k) is None and item.get("readouts", {}).get(k) is not None:
                frame[k] = item["readouts"][k]
        frame.update(base._keep(item.get("readouts", {}), "detector gunTransmission"))
        frame["checks"] = []
    index = {frame["id"]: frame for frame in frames}
    for step in record.get("steps", []):
        fid = step.get("frame")
        if not fid:
            continue
        if fid not in index:
            raise ValueError(f"{folder.name} references an absent image")
        item = base._compact_step(step)
        item.update(base._keep(step, "alignment_status edge_rejection"))
        if type(step.get("response")) in (int, float):
            item["response"] = step["response"]
        if (
            isinstance(step.get("estimated_stigmator"), list)
            and len(step["estimated_stigmator"]) == 2
        ):
            item["estimated_stigmator"] = step["estimated_stigmator"]
        if (step.get("check") or {}).get("refine"):
            item["refine"] = True
        index[fid]["checks"].append(item)
    adjustments = record.get("adjustments") or {}
    alignment = adjustments.get("alignment") or {}
    repeat = record.get("repeat")
    prior = base._keep(
        record.get("first_result") or {}, "accepted reason stage_um value unit"
    )
    sample = record.get("specimen") or (frames[0]["sample"] if frames else None)
    goal = record.get("goal") or (
        "Estimate the pillar sidewall angle from vertical in radians."
        if n == 9
        else GOALS[name]
    )
    brief = info.get("brief")
    if not isinstance(brief, str):
        brief = description.get("brief")
    criterion = description.get("answer_format") or {}
    tolerance = criterion.get("tolerance")
    tolerance_unit = criterion.get("tolerance_unit")
    label = None
    if type(tolerance) in (float, int):
        if tolerance_unit == "m":
            label = f"{1e6 * tolerance:g} µm"
        elif tolerance_unit == "relative":
            label = f"{100 * tolerance:g}% relative"
    return _public(
        dict(
            n=n,
            name=name,
            goal=goal,
            sample=sample,
            brief=brief if isinstance(brief, str) else None,
            total_s=info.get("total_s"),
            decision_s=info.get("decision_s"),
            source=base._keep(info.get("source") or {}, "before after"),
            source_s=info.get("source_s"),
            setup_s=info.get("setup_s"),
            prior=prior,
            repeat=repeat if isinstance(repeat, str) else None,
            repeat_distance_um=adjustments.get("repeat_distance_um"),
            repeat_difference=adjustments.get("repeat_difference"),
            fixed_distance=adjustments.get("fixed_optics_distance_um"),
            review_side=(_load(folder, "review_only", {}) or {}).get("median_um")
            if n == 7
            else None,
            passes=info.get("processing_passes", 1),
            live_duration=info.get("public_wall_s"),
            alignment=base._keep(
                alignment, "reference selected initial_score selected_score"
            )
            if isinstance(alignment, dict)
            else {},
            task_s=record.get("wall_s"),
            tolerance=label,
            attempts_used=attempts,
            actions=_field(usage, "actions_used"),
            server_s=usage.get("time_used"),
            timing=usage.get("timing")
            if usage.get("timing") in ("wall", "simulated")
            else None,
            result=result,
            frames=frames,
            before=_field(info, "before"),
            after=_field(info, "after"),
            status=info.get("status") if isinstance(info.get("status"), str) else None,
        )
    )


def collect(root):
    """Read complete and in-progress Recorder directories, in task order."""
    images, cases = [], []
    for n in range(1, len(TASKS) + 1):
        case = _collect_one(Path(root) / f"T{n:02}", n, images)
        if case:
            cases.append(case)
    if not cases:
        raise ValueError("No practice records found in T01 through T09")
    # The shared V7 image packer expects these two empty evaluation lists.
    return dict(cases=cases, names=list(TASKS), blind=[], matched=[]), images


def build(root, out, max_bytes=17_900_000):
    """Write the self-contained viewer and return the number of scans."""
    data, images = collect(root)
    base.render(Path(out), data, images, TEMPLATE, max_bytes)
    return len(images)


TEMPLATE = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'none'; form-action 'none'; base-uri 'none'">
<title>SEM Agent V8 · Practice review</title>
<style>
:root{--ink:#142e3e;--muted:#526775;--line:#d1dcdf;--green:#006d5f;--pale:#def2ec;--orange:#a24514;--rust:#ffede1}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:#f3f7f7;font:14px/1.42 system-ui,-apple-system,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1510px;padding:17px clamp(12px,2.5vw,38px);margin:auto}
h1,h2,h3,p,dl,figure,summary{margin:0}
h1{font-size:25px;line-height:1.2;letter-spacing:-.8px}
h2{font-size:20px;letter-spacing:-.5px}h3{font-size:14px}
small{font-weight:720;color:var(--green);letter-spacing:1.45px;font-size:11px;text-transform:uppercase}
header,.row,.tools,#summary{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
header,.row{justify-content:space-between}
#summary{gap:7px 18px;color:var(--muted);font-size:12px}
#summary b{font-size:19px;color:var(--ink);margin-right:4px}
#summary strong{font-size:12px;color:var(--green);background:var(--pale);padding:5px 9px;border-radius:4px}
button,select{font:inherit;background:white;color:var(--ink);border:1px solid #b8c9ce;border-radius:6px;cursor:pointer;padding:6px 10px;font-weight:560}
button:disabled{cursor:default;opacity:.47}
button:not(:disabled):hover,select:hover{border-color:var(--green)}
button:focus-visible,select:focus-visible,input:focus-visible,summary:focus-visible{outline:3px solid #e2772d;outline-offset:2px}
button[aria-pressed=true],#play{background:var(--green);border-color:var(--green);color:white}
#tasks{display:grid;grid-template-columns:repeat(9,minmax(0,1fr));gap:6px;margin:13px 0}
#tasks button{padding:7px 8px;text-align:left;font-size:13px;line-height:1.24;font-weight:630;min-width:0}
#tasks span{display:block;font-size:11px;font-weight:540;margin-bottom:4px;color:var(--muted)}
#tasks .positive span{color:var(--green)}
#tasks [aria-pressed=true] span{color:#d7fffa}
#layout{display:grid;align-items:start;grid-template-columns:minmax(0,1fr) minmax(335px,32%);gap:14px}
section,aside{background:white;border:1px solid var(--line);border-radius:9px;padding:14px;min-width:0}
.tools{font-size:13px}
#id{font-size:14px;font-weight:690}
#controls{margin:7px 0}
#compare{margin-top:7px;gap:6px}
#compare button{font-size:12px;padding:4px 8px}
#compare b{font-size:12px;color:var(--green)}
#compare button.chosen{background:var(--pale);border-color:#64ad9d;color:var(--green)}
input{accent-color:var(--green);vertical-align:middle;margin:0 5px 3px 0}
figure{background:#0e2230;margin:10px 0 5px}
canvas{width:100%;height:auto;display:block}
#sem{max-height:56vh;object-fit:contain;cursor:zoom-in}#sem.zoom{cursor:zoom-out}
#empty{padding:12vh 24px;color:white;text-align:center}
.muted,footer,details{font-size:12.5px;color:var(--muted)}
#caption{min-height:19px}
#strip{overflow-x:auto;display:flex;gap:5px;padding:4px 0 6px}
#strip button{padding:4px;font-size:11px;flex:none;white-space:nowrap}
#strip img{display:block;width:67px;height:50px;margin:auto auto 3px;object-fit:contain;background:#162d38}
aside>div+div{border-top:1px solid var(--line);margin-top:11px;padding-top:11px}
#goal,#finding{margin-top:5px}
#response{font-size:12px;font-weight:680;border-radius:4px;padding:4px 8px;background:#e6ecee;color:#3d525d}
#response.candidate{background:var(--pale);color:var(--green)}
#response.withheld{background:var(--rust);color:var(--orange)}
#finding{font-size:13px;color:var(--muted)}
dl{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:3px 10px;margin-top:8px;font-size:13px}
dt{color:var(--muted)}dd{margin:0;text-align:right;font-weight:540}
#results dd.em{font-weight:740;color:var(--green)}
#why{position:relative;padding-left:13px}
#why:before{content:"";position:absolute;top:11px;left:0;bottom:0;width:3px;background:#429387}
#choice{font-size:14px;font-weight:610;margin:1px 0 3px}
#stage{background:#f6f9fa;max-height:138px;object-fit:contain;margin:6px 0}
#timing{margin-top:5px}
details{margin-top:7px}summary{cursor:pointer;color:var(--green);font-weight:650}
#brief{white-space:pre-wrap;overflow-wrap:anywhere;margin-top:4px}
footer{margin-top:11px;line-height:1.55}
[hidden]{display:none!important}
@media(max-width:1190px){#tasks{display:flex;overflow-x:auto;padding-bottom:5px}#tasks button{min-width:119px}section,aside{padding:11px}#layout{grid-template-columns:minmax(0,1fr) 322px;gap:10px}}
@media(max-width:820px){main{padding:10px}#layout{grid-template-columns:minmax(0,1fr)}h1{font-size:22px}#sem{max-height:none}#summary{gap:4px 12px}#summary b{font-size:16px}#tasks{margin:9px 0}#strip img{width:56px;height:42px}.tools{gap:5px}#id{width:100%}}
</style></head>
<body><main>
<header>
<div><small>SEM agent V8 &nbsp; / &nbsp; Defect hunt</small><h1>Practice review</h1></div>
<div id="summary"></div>
</header>
<nav id="tasks" aria-label="Practice tasks"></nav>
<div id="layout">
<section aria-label="Detector scans">
<div class="row"><span id="id"></span><div class="tools">
<label><input type="checkbox" id="marks" checked>Agent overlay</label>
<select id="jump" aria-label="Selected frame"></select>
</div></div>
<figure><canvas id="sem" width="1024" height="768" aria-label="Selected SEM scan. Click to zoom."></canvas><div id="empty" hidden>No detector image was recorded for this task.</div></figure>
<p id="caption" class="muted"></p>
<div class="row" id="controls">
<div class="tools">
<button id="prev" aria-label="Previous frame">←</button><button id="play">Play</button>
<button id="next" aria-label="Next frame">→</button>
<select id="scope" aria-label="Playback range"><option value="task">This task</option><option value="all">All tasks</option></select>
<select id="speed" aria-label="Playback speed"><option value="1800">Slow</option><option value="900" selected>Normal</option><option value="360">Fast</option></select>
</div><span id="position" class="muted"></span>
</div>
<div id="strip" aria-label="Frames for selected task"></div>
</section>
<aside>
<div>
<div class="row"><small id="case"></small><span id="response"></span></div>
<h2 id="title"></h2><p id="goal"></p>
<details id="briefing"><summary>Server briefing</summary><p id="brief"></p></details>
<div id="compare" class="tools" hidden></div><dl id="results"></dl><p id="finding"></p>
</div>
<div id="why"><small>Scan decision</small><p id="choice"></p><p id="outcome" class="muted"></p><p id="timing" class="muted"></p></div>
<div id="path"><div class="row"><h3>Stage path</h3><span class="muted">X, Y in µm</span></div>
<canvas id="stage" width="640" height="222" aria-label="Stage position and current field"></canvas>
<p class="muted">Orange marks the current field. Numbers show scan order.</p>
</div>
<div id="settings"><h3>Selected scan</h3><dl id="meta"></dl></div>
</aside>
</div>
<footer>Offline replay of recorded practice scans. Candidates are local estimates with no official verdict. “Abandoned” means the practice session ended without an answer. Playback uses a fixed display rate and follows task order. Click the image to zoom. Use the arrow keys to move between scans. The images are compressed previews. Use the original PNGs for measurements.</footer>
<noscript>Open this local HTML file in a browser with JavaScript enabled to view the scans.</noscript>
</main>
<script>
"use strict";
const data=__DATA__, pictures=[__JPEG_LIST__];
const $=id=>document.getElementById(id);
const fmt=(n,k=2)=>Number.isFinite(n)?n.toFixed(k):"—";
const number=n=>String(n).padStart(2,"0");
const nice=s=>String(s||"").replaceAll("_"," ").replace(/^./,c=>c.toUpperCase());
const source=f=>"data:image/jpeg;base64,"+pictures[f.img];
const cases=data.cases;
const status=a=>!a?"No record":a.result.accepted===true?"Candidate":a.result.accepted===false?"Withheld":"Partial";
const element=(tag,content)=>{let e=document.createElement(tag);e.textContent=content;return e};
const set=(id,s)=>{$(id).textContent=s};
let current=null,idx=0,clock=null,token=0,pic=null,zoom=null;
const frame=()=>current.frames[idx];
const full=()=>$("scope").value==="all";
const available=cases.filter(a=>a.frames.length);
function rows(id,pairs){
  let box=$(id);box.replaceChildren();
  for(const [label,value,major] of pairs)if(value!=null){
    let dd=element("dd",value);if(major)dd.className="em";box.append(element("dt",label),dd)
  }
}
function center(id,n){
  let bar=$(id),b=bar.children[n];if(!b)return;
  let left=b.getBoundingClientRect().left-bar.getBoundingClientRect().left;
  if(left<0||left+b.offsetWidth>bar.clientWidth)bar.scrollLeft+=left-(bar.clientWidth-b.offsetWidth)/2
}
function stop(){clearTimeout(clock);clock=null;set("play","Play")}
function setup(){
  function metric(v,label){let el=element("span",label);el.prepend(element("b",v));$("summary").append(el)}
  metric(available.length+" / "+data.names.length,"tasks imaged");
  metric(cases.filter(a=>a.result.accepted===true).length,"candidates");
  metric(pictures.length,"scans");
  if(available.length&&available.every(a=>Number.isFinite(a.decision_s))){
    metric(fmt(available.reduce((s,a)=>s+a.decision_s,0),1)+" s","sum of decision times")
  }else if(available.length&&available.every(a=>Number.isFinite(a.total_s))){
    metric(fmt(available.reduce((s,a)=>s+a.total_s,0),1)+" s","sum of task times")
  }
  $("summary").append(element("strong","Unsubmitted"));
  data.names.forEach((name,i)=>{
    const a=cases.find(c=>c.n===i+1);
    let button=element("button",nice(name));
    button.prepend(element("span",number(i+1)+" · "+status(a)));
    button.disabled=!a;
    if(a){
      button.onclick=()=>{stop();select(a);show()};
      button.title=a.frames.length+" scans"+(a.total_s!=null?" · "+fmt(a.total_s)+" s":"");
      if(a.result.accepted===true)button.className="positive"
    }
    $("tasks").append(button)
  });
  select(available[0]||cases[0]);show()
}
function select(a,at){
  current=a;
  let frames=a.frames;
  let best=frames.map((f,j)=>f.checks.some(s=>s.check?.accepted)?j:-1).filter(j=>j>=0);
  if(a.passes>1)best=best.filter(j=>frames[j].pass===a.passes);
  idx=at??(best.length&&!a.repeat?best.at(-1):Math.max(0,frames.length-1));
  Array.from($("tasks").children).forEach((b,j)=>b.setAttribute("aria-pressed",String(j===a.n-1)));
  center("tasks",a.n-1);
  $("strip").replaceChildren(...frames.map((f,j)=>{
    let b=element("button",f.id),m=new Image();
    m.src=source(f);m.alt="";b.prepend(m);
    b.title=nice(f.role)+(f.wall_s!=null?" · "+fmt(f.wall_s)+" s":"");
    b.onclick=()=>{stop();idx=j;show()};return b
  }));
  $("jump").replaceChildren(...frames.map((f,j)=>new Option(f.id+" · "+nice(f.role),j)));
  set("case",["Practice "+number(a.n),a.sample].filter(Boolean).join("  /  "));
  set("title",nice(a.name));set("goal",a.goal);
  $("briefing").hidden=!a.brief;$("briefing").open=false;set("brief",a.brief||"");
  set("response",status(a));$("response").className=status(a).toLowerCase();
  set("finding",nice(a.result.reason)||(status(a)==="Partial"?"No final decision recorded.":""));
  const r=a.result, values=[];
  $("compare").replaceChildren();$("compare").hidden=true;
  if(a.repeat&&best.length){
    function shortcut(name,j){
      const btn=element("button",name+" · "+frames[j].id);
      btn.onclick=()=>{stop();idx=j;show()};
      btn.dataset.idx=String(j);$("compare").append(btn)
    }
    $("compare").hidden=false;shortcut("First",best[0]);
    if(a.fixed_distance!=null)shortcut("Corrected",frames.length-2);
    shortcut("Repeat",frames.length-1);
    values.push(["Repeat check",nice(a.repeat)]);
    if(Number.isFinite(a.review_side))values.push(["Review only · film median",fmt(a.review_side,3)+" µm"]);
    if(a.repeat_distance_um!=null)values.push(["Location change",fmt(a.repeat_distance_um,3)+" µm"]);
    if(a.fixed_distance!=null)values.push(["Fixed optics shift",fmt(a.fixed_distance,3)+" µm"]);
    if(a.repeat_difference!=null)values.push(["Measurement change",fmt(a.repeat_difference*100,2)+"%"])
  }
  if(r.accepted===true){
    if(r.value!=null){
      const unit=r.unit==="um"?"µm":r.unit||"";
      values.push(["Local measurement",fmt(r.value,unit==="rad"?4:3)+" "+unit,true])
    }
    if(r.stage_um)values.push(["Candidate stage XY",r.stage_um.map(v=>fmt(v,3)).join(", ")+" µm",true])
  }
  if(a.tolerance)values.push(["Required tolerance",a.tolerance]);
  if(Number.isFinite(a.source.before)&&Number.isFinite(a.source.after)){
    values.push(["Source transmission",fmt(100*a.source.before,2)+"% → "+fmt(100*a.source.after,2)+"%"]);
    if(a.source_s!=null)values.push(["Source alignment",fmt(a.source_s)+" s"])
  }
  if(a.passes>1)values.push(["Development passes",a.passes+" on one specimen"]);
  if(a.live_duration!=null)values.push(["Public session length",fmt(a.live_duration)+" s"]);
  values.push(["Acquisitions",String(frames.length)]);
  if(a.decision_s!=null)values.push(["Time to decision",fmt(a.decision_s)+" s"]);
  else if(a.total_s!=null)values.push(["Task wall time",fmt(a.total_s)+" s"]);
  if(frames.length&&frames.every(f=>Number.isFinite(f.wall_s))){
    values.push(["Image acquisition",fmt(frames.reduce((v,f)=>v+f.wall_s,0))+" s"])
  }
  if(a.server_s!=null)values.push(["Server time"+(a.timing?" ("+a.timing+")":""),fmt(a.server_s)+" s"]);
  if(a.actions!=null)values.push(["Actions used",a.actions]);
  if(a.before!=null&&a.after!=null)values.push(["Attempts remaining",a.before+" → "+a.after]);
  else if(a.attempts_used!=null)values.push(["Answer attempts used",a.attempts_used]);
  if(a.status==="abandoned")values.push(["Server status","Abandoned"]);
  rows("results",values)
}
function decision(f){
  const s=f.checks.at(-1)||{};
  const defaults={
    survey:"Survey the specimen.",supplement:"Cover the opposite edge.",
    alignment:"Compare alignment settings.",detail:"Inspect the selected region.",
    tilted:"Inspect the specimen at a tilt.",start:"Record the starting field."
  };
  set("choice",nice(s.action||s.reason||f.probe||defaults[f.role]||f.role));
  let facts=[];
  for(const entry of f.checks){
    if(entry.region!=null)facts.push("Region "+entry.region);
    if(entry.windows_um)facts.push(entry.windows_um.length+" proposed fields");
    if(entry.response!=null)facts.push("Probe response "+fmt(entry.response,4));
    for(const msg of [entry.alignment_status,entry.check?.reason,entry.edge_rejection,entry.rejected])if(msg)facts.push(nice(msg));
  }
  if(f.selected)facts.push("Selected setting");
  const focus=current.alignment;
  if(f.id===focus.selected&&focus.initial_score!=null&&focus.selected_score!=null){
    facts.push("Sharpness "+fmt(focus.initial_score,3)+" → "+fmt(focus.selected_score,3))
  }
  if(s.estimated_stigmator)facts.push("Estimated X, Y "+s.estimated_stigmator.map(v=>fmt(v,3)).join(", "));
  set("outcome",[...new Set(facts)].join("  ·  "));
  const timing=f.checks.flatMap(x=>Object.entries(x.timing||{})).map(([k,v])=>nice(k)+" "+fmt(v*1e3,1)+" ms");
  set("timing",timing.join("   ·   "));
  const fields=[
    ["Stage X, Y",fmt(f.x_um,3)+", "+fmt(f.y_um,3)+" µm"],
    ["Field width",fmt(f.hfw_um,2)+" µm"],["Sampling",fmt(f.pitch*1000,2)+" nm/px"],
    ["Focus",fmt(f.focus_mm,5)+" mm"],["Tilt",fmt(f.tilt_deg,1)+"°"],
    ["Raster",f.shape[1]+" × "+f.shape[0]+" px"]
  ];
  if(f.stigX!=null&&f.stigY!=null)fields.push(["Stigmator X, Y",fmt(f.stigX,3)+", "+fmt(f.stigY,3)]);
  if(f.gunTransmission!=null)fields.push(["Transmission",fmt(f.gunTransmission*100,2)+"%"]);
  if(f.contrast!=null)fields.push(["Contrast",fmt(f.contrast,1)+"%"]);
  if(f.brightness!=null)fields.push(["Brightness",fmt(f.brightness,1)+"%"]);
  if(f.detector)fields.push(["Detector",f.detector.toUpperCase()]);
  if(f.hv!=null)fields.push(["Voltage",fmt(f.hv/1000,1)+" kV"]);
  if(f.mag!=null)fields.push(["Magnification",fmt(f.mag,0)+"×"]);
  if(f.dwell!=null)fields.push(["Dwell",fmt(f.dwell*1e6)+" µs"]);
  if(f.sharpness!=null&&f.sharpness!==s.response)fields.push(["Sharpness",fmt(f.sharpness)]);
  if(f.wall_s!=null)fields.push(["Scan wall time",fmt(f.wall_s)+" s"]);
  if(current.passes>1)fields.push(["Pass",String(f.pass)+" / "+current.passes]);
  if(f.elapsed_s!=null)fields.push(["Elapsed since recording",fmt(f.elapsed_s)+" s"]);
  rows("meta",fields)
}
function path(){
  const c=$("stage"),g=c.getContext("2d"),W=c.width,H=c.height;
  g.clearRect(0,0,W,H);
  const positions=current.frames.slice(0,idx+1),f=frame();
  const fw=f.tilt_deg?0:f.pitch*f.shape[1];
  let xs=positions.map(q=>q.x_um),ys=positions.map(q=>q.y_um);
  xs.push(f.x_um-fw*.5,f.x_um+fw*.5);
  ys.push(f.y_um-fw*.375,f.y_um+fw*.375);
  let x0=Math.min(...xs),x1=Math.max(...xs),y0=Math.min(...ys),y1=Math.max(...ys);
  const scale=Math.min((W-122)/Math.max(1,x1-x0),(H-65)/Math.max(1,y1-y0));
  const x=q=>W*.5+(q.x_um-(x0+x1)*.5)*scale,y=q=>H*.5-(q.y_um-(y0+y1)*.5)*scale;
  g.lineWidth=1.5;g.strokeStyle="#dbe4e7";g.beginPath();g.moveTo(W/2,0);g.lineTo(W/2,H);g.moveTo(0,H/2);g.lineTo(W,H/2);g.stroke();
  g.font="20px Arial";g.fillStyle="#506774";g.fillText("+Y",7,24);g.fillText("+X",W-35,H-9);
  if(fw){
    g.lineWidth=2;g.strokeStyle="#c4561b";g.fillStyle="rgba(231,121,66,0.08)";
    const rect=[x(f)-fw*scale*.5,y(f)-fw*scale*.375,fw*scale,fw*scale*.75];
    g.fillRect(...rect);g.strokeRect(...rect)
  }
  g.lineWidth=3;g.strokeStyle="#638699";g.beginPath();positions.forEach(q=>g.lineTo(x(q),y(q)));g.stroke();
  let used=[];
  positions.slice().reverse().forEach((q,k)=>{
    if(used.some(p=>Math.hypot(x(p)-x(q),y(p)-y(q))<32))return;
    used.push(q);g.fillStyle=k?"#28566a":"#bc4914";g.beginPath();g.arc(x(q),y(q),k?14:17,0,2*Math.PI);g.fill();
    g.font="bold 17px Arial";g.textAlign="center";g.textBaseline="middle";g.fillStyle="white";g.fillText(positions.length-k,x(q),y(q))
  });
  g.textAlign="start";g.textBaseline="alphabetic"
}
function draw(){
  const c=$("sem"),g=c.getContext("2d"),W=c.width,H=c.height,f=frame(),caption=[];
  g.fillStyle="#0e2230";g.fillRect(0,0,W,H);set("caption","");
  c.classList.toggle("zoom",!!zoom);
  if(!pic||!f)return;
  let z=zoom?3:1,lo=a=>Math.max(0,Math.min(1-1/z,a-0.5/z)),left=lo(zoom?.x||0),top=lo(zoom?.y||0);
  g.drawImage(pic,left*pic.width,top*pic.height,pic.width/z,pic.height/z,0,0,W,H);
  const X=u=>(u/f.shape[1]-left)*W*z,Y=v=>(v/f.shape[0]-top)*H*z;
  function ring(u,v,color,r,label="",dash=false){
    let x=X(u),y=Y(v);
    if(x<0||x>W||y<0||y>H)return false;
    g.save();g.beginPath();g.arc(x,y,r,0,2*Math.PI);
    if(dash)g.setLineDash([9,5]);
    g.strokeStyle="rgba(0,0,0,.82)";g.lineWidth=6;g.stroke();g.strokeStyle=color;g.lineWidth=3;g.stroke();g.setLineDash([]);
    if(label){
      g.font="bold 22px Arial";g.lineWidth=4;g.strokeStyle="#0d2934";g.fillStyle=color;
      const l=x<W-54?x+r+3:x-r-19,t=Math.max(23,y-6);
      g.strokeText(label,l,t);g.fillText(label,l,t)
    }
    g.restore();return true
  }
  if($("marks").checked){
    let surveyStart=idx;
    if(f.role==="supplement"&&surveyStart>0&&current.frames[surveyStart-1].role==="survey")surveyStart--;
    const windows=current.frames.slice(surveyStart,surveyStart+(current.frames[surveyStart].role==="survey"?2:1)).flatMap(q=>q.checks).find(s=>s.windows_um?.length)?.windows_um;
    if(!f.tilt_deg&&["survey","supplement"].includes(f.role)&&windows){
      let seen=0;
      windows.forEach(([sx,sy],i)=>{
        const u=f.shape[1]/2+(f.x_um-sx)/f.pitch,v=f.shape[0]/2+(f.y_um-sy)/f.pitch;
        if(ring(u,v,"#73e3ff",12,String(i+1)))seen++
      });
      if(seen)caption.push("Blue numbers show proposed fields")
    }
    if(current.n!==9){
      const hit=f.checks.slice().reverse().find(s=>s.check?.x!=null&&s.check?.y!=null);
      if(hit&&(hit.check.accepted||hit.refine)){
        const p=hit.check,e=p.accepted;
        if(ring(p.x+.5,p.y+.5,e?"#54ffd8":"#ff9f5a",23,"",!e)){
          caption.push(e?"Mint ring marks the local candidate":"Dashed ring marks the next close-up")
        }
      }
    }
  }
  const span=f.pitch*f.shape[1]/z;
  if(Number.isFinite(span)&&span>0){
    let bar=10**Math.floor(Math.log10(span*.20));
    bar*=bar*5<=span*.20?5:bar*2<=span*.20?2:1;
    const len=W*bar/span;
    g.fillStyle="rgba(0,0,0,.75)";g.fillRect(12,H-74,Math.max(len,109)+26,60);
    g.fillStyle="white";g.font="22px Arial";g.fillText(bar<1?Number((bar*1000).toPrecision(3))+" nm":Number(bar.toPrecision(3))+" µm",25,H-44);
    g.fillRect(25,H-32,len,5)
  }
  set("caption",(caption.join("  ·  ")||"Detector preview")+(zoom?"  ·  3× display zoom":""))
}
function show(){
  const f=frame(),count=current.frames.length,cur=available.indexOf(current);
  zoom=null;pic=null;const ticket=++token;
  for(const id of ["why","path","settings","sem","strip","jump"])$(id).hidden=!f;
  $("empty").hidden=!!f;
  $("play").disabled=full()?!available.length:!count;
  $("prev").disabled=!f||(!idx&&(!full()||cur===0));
  $("next").disabled=!f||(idx===count-1&&(!full()||cur===available.length-1));
  if(!f){set("id","No scans");set("position","");set("caption","");return}
  decision(f);path();
  set("id",["T"+number(current.n),f.id,nice(f.role),f.tilt_deg?fmt(f.tilt_deg,0)+"°":""].filter(Boolean).join(" · "));
  $("jump").value=idx;
  set("position","Frame "+(idx+1)+" of "+count+(full()?"   ·   Task "+number(current.n):""));
  Array.from($("strip").children).forEach((b,j)=>b.setAttribute("aria-pressed",String(j===idx)));
  for(let b of $("compare").children)b.classList.toggle("chosen",Number(b.dataset.idx)===idx);
  center("strip",idx);draw();
  const m=new Image();
  m.onload=()=>{if(token===ticket){pic=m;draw()}};
  m.onerror=()=>{if(token===ticket)set("caption","Image preview could not be decoded.")};
  m.src=source(f)
}
function move(delta){
  const j=idx+delta;
  if(j>=0&&j<current.frames.length)idx=j;
  else if(full()){
    const following=available[available.indexOf(current)+delta];
    if(!following)return false;
    select(following,delta>0?0:following.frames.length-1)
  }else return false;
  show();return true
}
function schedule(){
  clock=setTimeout(()=>{if(move(1))schedule();else stop()},Number($("speed").value))
}
$("play").onclick=()=>{
  if(clock){stop();return}
  if(full()&&(!frame()||idx===current.frames.length-1&&current===available.at(-1))){select(available[0],0);show()}
  else if(!full()&&idx===current.frames.length-1){idx=0;show()}
  set("play","Pause");schedule()
};
$("scope").onchange=()=>{stop();if(full()&&available.length)select(available[0],0);show()};
$("prev").onclick=()=>{stop();move(-1)};
$("next").onclick=()=>{stop();move(1)};
$("jump").onchange=()=>{stop();idx=Number($("jump").value);show()};
$("marks").onchange=draw;
$("sem").onclick=e=>{
  stop();let b=$("sem").getBoundingClientRect(),w=Math.min(b.width,b.height*4/3),h=w*.75;
  let x=(e.clientX-b.left-(b.width-w)*.5)/w,y=(e.clientY-b.top-(b.height-h)*.5)/h;
  if(x<0||x>1||y<0||y>1)return;zoom=zoom?null:{x,y};draw()
};
document.addEventListener("keydown",e=>{
  if(e.target.tagName!=="SELECT"&&["ArrowLeft","ArrowRight"].includes(e.key)){
    e.preventDefault();stop();move(e.key==="ArrowLeft"?-1:1)
  }
});
setup()
</script></body></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    count = build(args.root, args.output)
    print(f"{count} scans, {args.output.stat().st_size / 1e6:.2f} MB")

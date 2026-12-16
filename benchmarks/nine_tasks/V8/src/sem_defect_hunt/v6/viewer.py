"""Build a self-contained frame and decision viewer for V6, V5 and native fields.

Supply one or more run folders before --labels, in the matching order. The frame index
and task steps control navigation. No detector inference or live connection.
"""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..v5.planner import GOALS, TASKS


def _rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _image(path, heat=False, width=768):
    """Display the high byte of the detector, preserving the recorded contrast."""
    with Image.open(path) as source:
        if source.mode in ("I", "I;16", "I;16B"):
            im = Image.fromarray(
                (np.asarray(source).astype(np.uint16) >> 8).astype("uint8")
            )
        else:
            im = source.convert("L")
        if heat:
            width = min(width, 352)
        im.thumbnail((width, width * 3 // 4))
        b = io.BytesIO()
        quality = 78 if heat else (82 if width >= 880 else 73 if width >= 600 else 66)
        im.save(b, "JPEG", quality=quality, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode("ascii")


def _load(folder, name):
    return json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))


def live(folder, version, width=768, blind=False):
    run = {} if blind else _load(folder, "run")
    tasks = sorted(_load(folder, "tasks"), key=lambda t: TASKS.index(t["task"]))
    frames = _load(folder, "frames")
    if len(frames) != len({f["id"] for f in frames}):
        raise ValueError("Duplicate frame ID")
    order = {f["id"]: i for i, f in enumerate(frames)}
    for f in frames:
        name = f["id"]
        if Path(name).name != name:
            raise ValueError("Invalid frame filename")
        f["image"] = _image(folder / f"{name}.png", width=width)
        heat = folder / f"{name}_unet.png"
        if heat.is_file():
            f["unet"] = _image(heat, True, width=width)
    for t in tasks:
        t["n"] = TASKS.index(t["task"]) + 1
        t["goal"] = t.get("goal", GOALS[t["task"]])
        linked = [s["frame"] for s in t["steps"]]
        # Retain the acquisition order. The All frames view includes unlinked
        # and diagnostic frames as well, with no repeated images.
        ids = set(linked)
        for f in frames:
            if f["sample"] != t["specimen"]:
                continue
            if (
                f["role"] in ("start", "alignment", "survey")
                or f.get("task") == t["task"]
            ):
                ids.add(f["id"])
        t["ids"] = sorted(ids, key=order.__getitem__)
        t["last"] = linked[-1] if linked else t["ids"][-1]
    # Only summarize public run metadata. Do not embed paths or credentials.
    info = {k: run.get(k) for k in ("complete", "mode", "total_s", "setup_s", "method")}
    return dict(label=version, info=info, tasks=tasks, frames=frames)


def native(positives, audit, width=960):
    results = {}
    for row in _rows(audit / "fields.csv"):
        if row["dataset"].lower() != "native" or row["kind"] != "full":
            continue
        key = (row["case"], row["version"].lower())
        if key in results:
            raise ValueError(f"Ambiguous case {key}")
        # Audit rows use zero-based pixel centers. The detector canvas has
        # edges at integral coordinates, hence the +0.5 in the drawing code.
        fields = (
            "pred_x_px",
            "pred_y_px",
            "pred_value",
            "location_error_um",
            "relative_error_pct",
            "angle_error_rad",
            "tolerance_um",
            "infer_ms",
        )
        obj = {k: (float(row[k]) if row.get(k) else None) for k in fields}
        obj.update(
            accepted=bool(int(row["accepted"])),
            hit=bool(int(row["hit"])),
            reason=row.get("reason", ""),
        )
        results[key] = obj
    frames = []
    cases = {}
    for row in sorted(
        _rows(positives / "index.csv"),
        key=lambda r: (int(r["task"]), r["case"], float(r["tilt_deg"])),
    ):
        cid = row["case"]
        n = int(row["task"])
        if row["task_name"] != TASKS[n - 1]:
            raise ValueError("Native task labels do not match the task list")
        if cid not in cases:
            scores = {v: results[(cid, v)] for v in ("v6", "v5")}
            cases[cid] = dict(
                ids=[],
                n=n,
                case=cid,
                task=TASKS[n - 1],
                goal=GOALS[TASKS[n - 1]],
                specimen=row["specimen"],
                scores=scores,
                unit=row["unit"],
                truth_value=float(row["value"]) if row.get("value") else None,
            )
        seq = cases[cid]["ids"]
        uid = "N%02d" % (len(frames) + 1)
        seq.append(uid)
        path = positives / Path(row["file"]).name
        with Image.open(path) as im:
            shape = [im.height, im.width]
        if float(row["tilt_deg"]) == 0:
            cases[cid]["last"] = uid
        # Native index coordinates use detector edges. These labels are
        # evaluation-only and are never passed to camera control or inference.
        frames.append(
            dict(
                id=uid,
                role="native field",
                sample=row["specimen"],
                case=cid,
                shape=shape,
                image=_image(path, width=width),
                task=TASKS[n - 1],
                x_um=float(row["stage_x_um"]),
                y_um=float(row["stage_y_um"]),
                truth=[float(row["x_px"]), float(row["y_px"])],
                readouts=dict(mag=127000 / float(row["nominal_hfw_um"]), dwell=5e-6),
                **{
                    k: float(row[k])
                    for k in ("pixel_um", "hfw_um", "focus_mm", "tilt_deg", "wall_s")
                },
            )
        )
    return dict(
        label="Native checks",
        frames=frames,
        tasks=list(cases.values()),
        info={"mode": "native"},
    )


def blind(summary, root, width=448):
    """Join measurements produced after each blind episode to display-only views."""
    checks = {
        (int(row["task"]), row["frame"]): row
        for row in _rows(root / "frame_checks.csv")
    }
    frames = []
    tasks = []
    for row in sorted(_rows(summary), key=lambda r: int(r["task"])):
        n = int(row["task"])
        run = live(root / f"task_{n:02d}", "", width=width, blind=True)
        (t,) = run["tasks"]
        if n != t["n"] or len(run["frames"]) != int(row["frames"]):
            raise ValueError("Blind summary does not match this episode")
        prefix = f"T{n}."
        t["ids"] = [prefix + v for v in t["ids"]]
        t["last"] = prefix + t["last"]
        for step in t["steps"]:
            step["frame"] = prefix + step["frame"]
        for f in run["frames"]:
            q = checks[n, f["id"]]
            f["id"] = prefix + f["id"]
            f["case"] = n
            f["truth"] = [float(q["target_column"]), float(q["target_row"])]
            f["in_view"] = q["intersects"].lower() in ("true", "1")
            f["edge_distance"] = float(q["edge_distance_um"])
            if f["in_view"] and not f["tilt_deg"] and n != 9:
                t.setdefault("reference_view", f["id"])
        t["blind"] = {
            k: row[k]
            for k in (
                "diagnosis",
                "detail_in_view",
                "detail_frames",
                "site_error_um",
                "site_tolerance_um",
                "total_s",
                "expected_value",
                "stage_x_um",
                "stage_y_um",
            )
        }
        t["blind"]["hit"] = row["hit"].lower() in ("true", "1")
        tasks.append(t)
        frames.extend(run["frames"])
    if not tasks:
        raise ValueError("No finished episodes in the blind summary")
    return dict(
        label="Blind search", frames=frames, tasks=tasks, info=dict(mode="blind")
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, metavar="RUN")
    parser.add_argument("--labels", nargs="+")
    parser.add_argument("--blind", type=Path)
    parser.add_argument("--blind-root", type=Path)
    parser.add_argument("--panels", nargs=2, type=Path, metavar=("CSV", "ROOT"))
    parser.add_argument("--prior", nargs=2, type=Path, metavar=("CSV", "ROOT"))
    for k in ("out", "audit", "positives"):
        parser.add_argument("--" + k, required=True, type=Path)
    args = parser.parse_args()
    if bool(args.blind) != bool(args.blind_root):
        parser.error("Provide both --blind and --blind-root")
    labels = args.labels or (
        ["V6", "V5"] if len(args.runs) == 2 else [s.name for s in args.runs]
    )
    if len(labels) != len(args.runs):
        parser.error("One label is needed per run")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    for scale in (
        (0.65, 0.50, 0.40, 0.30) if args.prior else (1.0, 0.80, 0.60, 0.40, 0.30)
    ):
        data = [
            live(folder, label, int(752 * scale))
            for folder, label in zip(args.runs, labels)
        ]
        if args.blind:
            data.append(blind(args.blind, args.blind_root, int(448 * scale)))
        for name, source in [
            ("Two surveys", args.panels),
            ("Blind initial", args.prior),
        ]:
            if source:
                row = blind(*source, width=int(428 * scale))
                row["label"] = name
                row["info"]["panels"] = name == "Two surveys"
                data.append(row)
        data.append(native(args.positives, args.audit, int(960 * scale)))
        payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
            "</", "<\\/"
        )
        output = TEMPLATE.replace("__DATA__", payload).encode("utf-8")
        if len(output) <= 30_000_000:
            args.out.write_bytes(output)
            print(
                f"Saved {len(output) / 1e6:.2f} MB across {len(data)} inspection tabs"
            )
            return
        del data, payload, output
    raise ValueError("More than 30 MB even at the smallest preview size")


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; script-src 'unsafe-inline'; style-src 'unsafe-inline';">
<title>SEM Agent V6 · Inspection viewer</title>
<style>
:root{--ink:#163140;--sub:#546a77;--rule:#d2dfe2;--green:#00695c;--blue:#14508a;--amber:#a24509;--paper:#fff}
*{box-sizing:border-box}body{font:14px/1.42 system-ui,-apple-system,sans-serif;margin:0;color:var(--ink);background:#f3f6f6;font-variant-numeric:tabular-nums}main{max-width:1420px;margin:auto;padding:18px 3vw}
.row,header,nav,.opts,#transport{display:flex;align-items:center;gap:9px;flex-wrap:wrap}
.row,header,#transport{justify-content:space-between}h1,h2,h3,p{margin:0}h1{font-size:25px;letter-spacing:-.8px}h2{font-size:19px;letter-spacing:-.5px}h3{font-size:14px}p{margin:5px 0}small,.label{font-size:11px;text-transform:uppercase;letter-spacing:1.2px;font-weight:700;color:var(--green)}.muted,#summary,footer{font-size:13px;color:var(--sub)}
button,select{font:inherit;font-weight:550;background:var(--paper);border:1px solid #b9cbce;border-radius:6px;padding:7px 11px;color:var(--ink);cursor:pointer;max-width:100%}
button:hover,select:hover{border-color:var(--green)}button:disabled{opacity:.48;cursor:default}button[aria-pressed=true],#play{color:white;background:var(--green);border-color:var(--green)}button:focus-visible,select:focus-visible,a:focus-visible{outline:3px solid #f29853;outline-offset:2px}
#summary{margin:9px 0 13px}#nav{display:grid;grid-template-columns:repeat(9,minmax(0,1fr));gap:4px}#nav button{line-height:1.15;font-size:13px;text-align:left;min-height:55px;font-weight:550;padding:6px 7px}#nav button span{font-size:11px;display:block;opacity:.8;margin-bottom:3px}
#layout{display:grid;grid-template-columns:minmax(0,1fr) minmax(325px,31%);gap:14px;align-items:start;margin:12px 0}
section,aside{background:white;border:1px solid var(--rule);border-radius:9px;padding:14px;min-width:0}
figure{margin:10px 0 7px;background:#12242e;position:relative;overflow:hidden}canvas{width:100%;height:auto;display:block}#image{max-height:60vh;object-fit:contain;cursor:zoom-in;touch-action:pan-y}#image.zoomed{cursor:grab;touch-action:none}#image.drag{cursor:grabbing}select{font-size:13px}#transport{margin:9px 0}#transport button{min-width:62px}#fid{font-size:15px}label{font-size:13px;user-select:none;white-space:nowrap}input{accent-color:var(--green);vertical-align:middle;margin:0 4px 3px 0}
#strip{display:flex;white-space:nowrap;overflow-x:auto;gap:5px;padding-bottom:6px;scrollbar-color:#9fb6b7 #edf2f2}#strip button{padding:3px 3px 5px;font-size:11px;flex:none}#strip img{width:72px;height:54px;display:block;margin-bottom:3px}#strip button[aria-pressed=true]{box-shadow:inset 0 0 0 2px var(--green)}#overlay{font-size:12px;color:var(--sub);margin:5px 0}
dl{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:3px 10px;margin:7px 0 5px;font-size:13px}dt{color:var(--sub)}dd{margin:0;text-align:right;font-weight:500}.good{color:var(--green)}.miss{color:var(--amber)}.separator{border-top:1px solid var(--rule);margin:12px 0 10px}#stage{max-height:134px;margin-top:4px}#decision{margin:8px 0 4px}#decision strong{display:block;font-size:17px}.score{display:grid;grid-template-columns:32px auto 1fr;gap:9px;align-items:baseline;border-top:1px solid var(--rule);margin-top:9px;padding-top:7px}.score small{color:var(--sub);text-align:right;letter-spacing:0}
#route{margin:7px 0 0}#side{min-width:0}.metric{font-size:13px;color:var(--sub);margin-top:5px}#status{display:inline-block}footer{padding-bottom:14px}#viewbar{margin:10px 0 0}#switcher{gap:5px}#switcher button{font-size:13px}#note{font-size:13px;min-height:19px}#versions{gap:5px}#versions button{padding:8px 15px}#counter{font-size:13px}#tip{cursor:default}#tip:hover{text-decoration:underline}
[hidden]{display:none!important}
@media(max-width:1010px){#nav{display:flex;flex-wrap:nowrap;overflow-x:auto;padding-bottom:4px}#nav button{min-width:115px}main{padding:14px}#layout{grid-template-columns:minmax(0,1fr) 299px}section,aside{padding:10px} #versions button{padding:7px}}
@media(max-width:790px){#layout{grid-template-columns:minmax(0,1fr);gap:10px}main{padding:11px}h1{font-size:22px}#image{max-height:none}#stage{max-height:170px}#note{min-height:0}#transport button{padding:6px;min-width:48px}#versions{width:100%}#versions button{flex:auto}#nav button{min-height:48px}#fid{width:100%}#strip img{width:62px;height:46px}}
</style></head><body><main>
<header><div><div class="label">Scanning electron microscopy &nbsp; / &nbsp; SEM Agent V6</div><h1>Inspection viewer</h1></div>
<nav id="versions" aria-label="Source"></nav></header>
<div id="summary"></div>
<nav id="nav" aria-label="Choose a task"></nav>
<div class="row" id="viewbar"><div class="opts" id="switcher"></div><div class="opts"><label for="jump">Jump to</label><select id="jump" aria-label="Jump to frame"></select></div></div>
<div id="layout"><section><div class="row"><b id="fid"></b><div class="opts">
<label id="showMarks"><input type="checkbox" id="marks" checked>Agent</label>
<label id="showHeat"><input type="checkbox" id="heat">U-Net</label>
<label id="showTruth"><input type="checkbox" id="truth" checked>Reference</label>
<select id="zoom" aria-label="Image zoom"><option value="1">Fit image</option><option value="2">2× zoom</option><option value="4">4× zoom</option></select>
</div></div>
<figure><canvas id="image" width="1024" height="768" aria-label="Recorded SEM frame and selected overlays"></canvas></figure>
<div class="muted" id="note"></div><div id="overlay"></div>
<div id="transport"><div class="opts"><button id="prev" aria-label="Previous frame">← Back</button><button id="play">Play</button><button id="next" aria-label="Next frame">Next →</button></div><span id="counter"></span></div>
<div id="strip" aria-label="Frame thumbnails"></div></section>
<aside id="side"><small id="tag"></small><h2 id="title"></h2><p id="goal"></p><div id="decision"></div>
<div class="separator"></div><div class="row"><h3 id="stageTitle">Stage path</h3><span class="muted">X, Y in µm</span></div>
<canvas id="stage" width="660" height="260" aria-label="Physical stage path"></canvas><div id="route" class="muted"></div>
<div class="separator"></div><h3>Acquisition details</h3><dl id="data"></dl><div class="metric" id="times"></div></aside></div>
<footer id="footer"></footer>
</main><script>
const runs=__DATA__, $=id=>document.getElementById(id), nat=()=>runs[source].info.mode==="native",blind=()=>runs[source].info.mode==="blind";
let source=0, n=1, rep=0, all=false, seq=[],idx=0,token=0,timer=null,im=null,hm=null,drag=null;
const pretty=s=>(s||"").replaceAll("_"," ").replace(/^./,c=>c.toUpperCase()), fmt=(v,k=2)=>v==null?"—":Number(v).toFixed(k);
const unit=u=>u==="um"?"µm":(u||""), value=(v,u)=>v==null?"":fmt(v,u==="rad"?4:2)+" "+unit(u);
const frame=()=>seq[idx]?.f, task=()=>seq[idx]?.t, run=()=>runs[source];
let cx=.5,cy=.5;
function btn(text,fn,on){let e=document.createElement("button");e.type="button";e.textContent=text;e.onclick=fn;e.setAttribute("aria-pressed",String(!!on));return e}
function node(tag,txt,cls=""){let e=document.createElement(tag);e.textContent=txt;e.className=cls;return e}
function stop(){clearInterval(timer);timer=null;$("play").textContent="Play"}
function highlight(parent,j){let bar=$(parent),sel=bar.children[j];if(!sel)return;Array.from(bar.children).forEach((el,k)=>el.setAttribute("aria-pressed",String(k===j)));let x=sel.offsetLeft-bar.offsetLeft;if(x<bar.scrollLeft||x+sel.offsetWidth>bar.scrollLeft+bar.clientWidth)bar.scrollLeft=x-(bar.clientWidth-sel.offsetWidth)/2}
function chooseSource(k){stop();source=k;drawNav();openTask(n,rep,false)}
function drawNav(){
let r=run(),a=r.info;
$("versions").replaceChildren(...runs.map((v,k)=>btn(v.label+(v.info.mode==="sandbox"?" sandbox":""),()=>chooseSource(k),k===source)));
let summary;
if(nat()){
const hits=v=>r.tasks.filter(t=>t.scores[v].hit).length;
summary=[r.tasks.length+" guided cases",r.frames.length+" native images","V6 passed "+hits("v6")+" / "+r.tasks.length,"V5 passed "+hits("v5")+" / "+r.tasks.length,"Targets already in view"];
}else if(blind()){
summary=[r.tasks.length+" blind searches",r.frames.length+" images",r.tasks.filter(t=>t.blind.hit).length+" / "+r.tasks.length+" passed",r.info.panels?"Two surveys • same seeds • column aligned":"Random starting positions","Offline digital twin"];
}else{summary=[r.frames.length+" unique scans",a.total_s==null?"Run in progress":fmt(a.total_s,1)+" s including setup and close",r.tasks.filter(t=>t.result.accepted).length+" local candidates","No official score"];if(!a.complete&&a.total_s!=null)summary.push("Partial run")}
$("summary").textContent=summary.join("   ·   ");
$("nav").replaceChildren(...Array.from({length:9},(_,j)=>{let k=j+1,tt=r.tasks.filter(t=>t.n===k),s=tt[0],label=runs.flatMap(r=>r.tasks).find(t=>t.n===k);
let b=btn(pretty(label.task),()=>openTask(k,0,false),k===n);
b.prepend(node("span",String(k).padStart(2,"0")+(s?"  ·  "+(nat()?tt.length+" cases":blind()?(s.blind.hit?"Passed":s.result.accepted?"Miss":"Abstained"):s.result.accepted?"Candidate":"Abstained"):"")));b.disabled=!s;return b}));
$("showTruth").hidden=!nat()&&!blind();$("showHeat").hidden=nat();
$("footer").textContent=(nat()?"The native twin placed each defect in the field before acquisition. These cases test recognition and measurement on guided images. They cannot establish blind search success. The reference cross comes from the twin. The rings are agent estimates. Taper estimates use multiple views. The 15° image provides additional context.":blind()&&run().info.panels?"The two-survey trial repeated the final blind specimens. An aligned column acquired two overlapping fields at opposite offsets before the controller selected one region. Gold marks the reference after each search.":blind()?"The offline twin placed one native defect per task. The agent searched from a randomized starting position. Gold reference points were projected only after each search. A point within the image does not guarantee that the target is discernible. For taper, the reference is the array center.":"These recorded runs used the unscored sandbox. A candidate is an agent judgment with no official verdict. Shared scans may appear under multiple tasks. The task timer excludes shared alignment and survey scans. The total includes setup and shutdown.")+"  ·  Images are JPEG previews for inspection. Use the original PNG files for analysis. Click to magnify, drag to pan, or use the arrow keys to change frames.";
}
function openTask(k,rp,showAll){
stop();let r=run();all=showAll;n=k;rep=rp;
let choices=r.tasks.filter(t=>t.n===n),cur=choices[rep]||choices[0]||r.tasks[0];n=cur.n;
seq=r.frames.flatMap(f=>{
if(!all&&!cur.ids.includes(f.id))return [];
let opts=r.tasks.filter(t=>t.ids.includes(f.id));
let t=!all?cur:opts.find(t=>t.task===f.task)||opts[0]||r.tasks.find(t=>t.specimen===f.sample)||cur;
let s=t.steps?.find(s=>s.frame===f.id)||{};return [{f,s,t}]});
idx=all?0:Math.max(0,seq.findIndex(({f})=>f.id===cur.last));
$("strip").replaceChildren(...seq.map(({f},j)=>{const b=btn(f.id,()=>jump(j),j===idx);let m=new Image();m.src=f.image;m.alt="";b.title=pretty(f.role);b.prepend(m);return b}));
$("jump").replaceChildren(...seq.map(({f},j)=>new Option(f.id+"   ·   "+pretty(f.role)+(f.tilt_deg?"  "+fmt(f.tilt_deg,0)+"°":""),j)));
show()}
function jump(j){stop();idx=Math.max(0,Math.min(j,seq.length-1));show()}
function show(){
let t=task(),f=frame(),r=run(),s=seq[idx].s;
n=t.n;let choices=r.tasks.filter(q=>q.n===n);if(nat())rep=choices.indexOf(t);
highlight("nav",n-1);highlight("strip",idx);$("jump").value=idx;
$("switcher").replaceChildren(...choices.map((q,j)=>btn(nat()?"Case "+(j+1):"Task frames",()=>openTask(n,j,false),!all&&q===t)),btn("All "+r.frames.length+" frames",()=>openTask(n,rep,true),all));
if(blind()&&t.reference_view){
let pos=seq.findIndex(q=>q.f.id===t.reference_view);
if(pos>=0)$("switcher").append(btn("First reference view",()=>{ $("truth").checked=true;jump(pos) },pos===idx))}
$("fid").textContent=[f.id,pretty(f.role),f.probe||"",f.selected?"Selected":f.focus_selected?"Selected focus":"",s.reused?"Reused":"",f.tilt_deg?fmt(f.tilt_deg,0)+"°":""].filter(Boolean).join("  ·  ");
$("counter").textContent="Frame "+(idx+1)+" of "+seq.length;
$("prev").disabled=idx===0;$("next").disabled=idx===seq.length-1;
$("heat").disabled=!f.unet;
$("tag").textContent="Task "+n+"   /   "+f.sample+(nat()?"   /   Case "+(rep+1):"");
$("title").textContent=pretty(t.task);$("goal").textContent=t.goal;
$("decision").replaceChildren();
if(nat()){
let a=$("decision");if(t.truth_value!=null)a.append(node("strong","Reference  "+value(t.truth_value,t.unit)));
if(t.scores.v6.tolerance_um!=null)a.append(node("p","Location tolerance "+fmt(t.scores.v6.tolerance_um)+" µm","muted"));
for(let v of ["v6","v5"]){
let z=t.scores[v],line=node("div","","score");
line.append(node("b",v.toUpperCase()),node("b",z.hit?"Passed":z.accepted?"Outside tolerance":"Abstained",z.hit?"good":"miss"),node("small",value(z.pred_value,t.unit)));a.append(line);
let parts=[z.location_error_um!=null&&n!==9?"Offset "+fmt(z.location_error_um)+" µm":"",z.relative_error_pct!=null?"Error "+fmt(z.relative_error_pct,1)+"%":"",z.angle_error_rad!=null?"Error "+fmt(z.angle_error_rad,4)+" rad":"",z.infer_ms!=null?fmt(z.infer_ms,1)+" ms":""];a.append(node("p",parts.filter(Boolean).join(" · "),"muted"),node("p",pretty(z.reason),"muted"))}
$("note").textContent="Guided native field   ·   "+(f.tilt_deg?"Tilted view of the same target":"The microscope started with the target in view");
}else{
let z=t.result,title=z.accepted?(value(z.value,z.unit)||"Local candidate"):"Abstained";
$("decision").append(node("strong",title,z.accepted?"good":"miss"),node("p",pretty(z.reason),"muted"));
if(z.stage_um)$("decision").append(node("p","Estimate at ("+z.stage_um.map(x=>fmt(x)).join(", ")+") µm","muted"));
let parts=[t.wall_s!=null?fmt(t.wall_s)+" s after setup":"",t.new_frames!=null?String(t.new_frames)+(t.new_frames===1?" new scan":" new scans"):""];
$("decision").append(node("p",parts.filter(Boolean).join(" · "),"muted"));
let q=f.readouts?.alignment;
let shared=seq.filter(v=>v.f.sample===t.specimen&&["start","alignment","survey"].includes(v.f.role)).reduce((a,v)=>a+v.f.wall_s,0);
if(shared)$("decision").append(node("p",fmt(shared)+(blind()?" s in setup scans":" s in shared setup scans"),"muted"));
if(blind()){
let b=t.blind;
$("decision").prepend(node("strong",b.hit?"Passed blind search":"Missed blind target",b.hit?"good":"miss"));
$("decision").append(node("p",pretty(b.diagnosis)),node("p",b.detail_in_view+" of "+b.detail_frames+" detail frames include the reference point. "+fmt(b.total_s)+" s for this episode.","muted"));
if(b.site_error_um)$("decision").append(node("p","Site error "+fmt(b.site_error_um)+" µm","muted"));
if(b.expected_value)$("decision").append(node("p","Reference "+value(b.expected_value,n===9?"rad":"um"),"muted"));
}
$("note").textContent=s.check?pretty(s.check.reason):s.candidates?.length?"Regions ranked by image evidence. The policy can visit them in a different order.":q?pretty(q.decision):f.role==="alignment"?"Focus and stigmation check":f.role==="start"?"Initial stage position":"Detector image";
if(s.action)$("note").textContent+="   ·   "+pretty(s.action)+(Number.isInteger(s.choice)?"   ·   Survey rank "+(s.choice+1):"");
if(s.discarded_next)$("note").textContent+="   ·   Rejected next scan. "+s.discarded_next.reason;
}
details();route();cx=cy=.5;$("zoom").value=1;im=hm=null;redraw();loadFrame();
}
function details(){
let f=frame(),a=f.readouts||{},p=a.alignment||{},s=seq[idx].s;
$("data").replaceChildren();
let data=[["Raster",f.shape[1]+" × "+f.shape[0]+" px"],["Stage X, Y",fmt(f.x_um)+", "+fmt(f.y_um)+" µm"],["Field width",fmt(f.hfw_um,3)+" µm"],["Sampling",fmt(f.pixel_um*1000,2)+" nm/px"],["Magnification",fmt(a.mag,0)+"×"],["Focus",fmt(f.focus_mm,5)+" mm"],["Tilt",fmt(f.tilt_deg,1)+"°"]];
if(f.stigX!=null)data.push(["Stigmation X, Y",fmt(f.stigX)+", "+fmt(f.stigY)]);
if(a.hv||f.hv)data.push(["Voltage",fmt((a.hv||f.hv)/1000,1)+" kV"]);
if(a.spot!=null)data.push(["Spot",fmt(a.spot,1)]);
if(a.contrast!=null)data.push(["Contrast, brightness",a.contrast+"%, "+a.brightness+"%"]);
if(a.dwell!=null)data.push(["Dwell",fmt(a.dwell*1e6)+" µs"]);
if(f.role==="survey"&&task().steps){let ranks=task().steps.filter(q=>q.action&&q.action!=="refine"&&Number.isInteger(q.choice)).map(q=>q.choice+1);if(ranks.length)data.push(["Survey ranks visited",ranks.join(" → ")])}
if(f.sharpness!=null)data.push(["Sharpness",fmt(f.sharpness)]);
if(p.edge_tiles!=null)data.push(["Edge tiles",p.edge_tiles+" / 48"],["Noise proxy",fmt(p.noise_proxy)],["Clipping",fmt(p.clipped_fraction*100,1)+"%"]);
if(a.frameTime!=null)data.push(["Twin scan period",fmt(a.frameTime,3)+" s"]);
if(f.wall_s!=null)data.push([nat()?"Capture interval":"Acquisition wall time",fmt(f.wall_s,2)+" s"]);
for(let [k,v] of data)$("data").append(node("dt",k),node("dd",v));
let extra=Object.entries(s.timing||{}).filter(([k,v])=>typeof v==="number").map(([k,v])=>pretty(k)+" "+fmt(v*1000,1)+" ms");
if(p.minimum_gain!=null)extra.push("Minimum gain "+fmt(p.minimum_gain),"Reference score "+fmt(p.reference_score));
$("times").textContent=extra.join("   ·   ");
}
function route(){
let c=$("stage"),g=c.getContext("2d"),f=frame(),W=c.width,H=c.height;
g.fillStyle="#f3f7f8";g.fillRect(0,0,W,H);
const sites=seq.slice(0,idx+1).map(s=>s.f).filter(a=>nat()||blind()?a.case===f.case:a.sample===f.sample);
let X=sites.map(a=>a.x_um),Y=sites.map(a=>a.y_um),fw=f.tilt_deg?0:f.hfw_um;
let target=blind()&&$("truth").checked?{x_um:+task().blind.stage_x_um,y_um:+task().blind.stage_y_um}:null;
if(target){X.push(target.x_um);Y.push(target.y_um)}
let x0=Math.min(...X,f.x_um-fw/2),x1=Math.max(...X,f.x_um+fw/2);
let y0=Math.min(...Y,f.y_um-fw*.375),y1=Math.max(...Y,f.y_um+fw*.375);
let scale=Math.min((W-94)/Math.max(1,x1-x0),(H-46)/Math.max(1,y1-y0));
let x=a=>W/2+(a.x_um-(x0+x1)/2)*scale,y=a=>H/2-(a.y_um-(y0+y1)/2)*scale;
g.strokeStyle="#b2c5ca";g.lineWidth=2;g.beginPath();
g.moveTo(0,H/2);g.lineTo(W,H/2);g.moveTo(W/2,0);g.lineTo(W/2,H);g.stroke();
g.fillStyle="#526b78";g.font="22px Arial";g.fillText("+Y",8,26);g.fillText("+X",W-42,H-10);
if(!f.tilt_deg){
g.lineWidth=3;g.strokeStyle="#168979";g.strokeRect(x(f)-fw*scale/2,y(f)-fw*scale*.375,fw*scale,fw*scale*.75)}
g.beginPath();g.lineWidth=3;g.strokeStyle="#40667c";
sites.forEach(a=>g.lineTo(x(a),y(a)));g.stroke();
sites.forEach(a=>{g.beginPath();g.arc(x(a),y(a),a===f?9:5,0,2*Math.PI);g.fillStyle=a===f?"#c34912":"#355f76";g.fill()});
if(target){let u=x(target),v=y(target);g.strokeStyle="#a87506";g.lineWidth=5;g.beginPath();g.moveTo(u-13,v);g.lineTo(u+13,v);g.moveTo(u,v-13);g.lineTo(u,v+13);g.stroke()}
$("route").textContent=(target?"Gold marks the reference stage position. ":"")+"Orange marks the current stage position. "+(f.tilt_deg?"The field outline is hidden at tilt.":"The green box shows the field at zero tilt.")+" Map scale adjusts to the path.";
}
async function decode(url){let m=new Image();m.src=url;await m.decode();return m}
async function loadFrame(){
let serial=++token,f=frame();try{
let pic=await decode(f.image),heat=null;
if(f.unet){
let src=await decode(f.unet),layer=document.createElement("canvas");layer.width=src.naturalWidth;layer.height=src.naturalHeight;
let h=layer.getContext("2d");h.drawImage(src,0,0);let pix=h.getImageData(0,0,layer.width,layer.height),d=pix.data;
for(let j=0;j<d.length;j+=4){d[j+3]=.75*d[j];d[j]=255;d[j+1]=75;d[j+2]=0}h.putImageData(pix,0,0);heat=layer}
if(serial!==token)return;im=pic;hm=heat;redraw();
}catch(err){if(serial===token)$("note").textContent="Preview unavailable for "+f.id}}
function redraw(){
let c=$("image"),g=c.getContext("2d"),w=c.width,h=c.height,z=+$("zoom").value,f=frame(),s=seq[idx].s,t=task();
let clamp=v=>Math.min(1-.5/z,Math.max(.5/z,v));
cx=clamp(cx);cy=clamp(cy);c.classList.toggle("zoomed",z!==1);
let left=(cx-.5/z),top=(cy-.5/z);
g.fillStyle="#10232f";g.fillRect(0,0,w,h);$("overlay").textContent="";
if(!im)return;
for(let p of [im,$("heat").checked?hm:null])if(p)g.drawImage(p,p.width*left,p.height*top,p.width/z,p.height/z,0,0,w,h);
function mark(x,y,r,color,label,dashed=false,cross=false){
if(x==null||y==null||!isFinite(x)||!isFinite(y))return;
let u=(x/f.shape[1]-left)*w*z,v=(y/f.shape[0]-top)*h*z;
if(u<0||u>w||v<0||v>h)return;
g.save();g.beginPath();
if(cross){g.moveTo(u-r,v);g.lineTo(u+r,v);g.moveTo(u,v-r);g.lineTo(u,v+r)}else{g.arc(u,v,r,0,2*Math.PI)}
if(dashed)g.setLineDash([7,6]);g.lineWidth=6;g.strokeStyle="rgba(5,19,28,.78)";g.stroke();g.lineWidth=3;g.strokeStyle=color;g.stroke();g.setLineDash([]);
if(label){g.font="bold 22px Arial";g.fillStyle=color;g.lineWidth=5;g.strokeStyle="#102632";g.strokeText(label,u+r+5,v-r+2);g.fillText(label,u+r+5,v-r+2)}
g.restore()}
let legend=[],lime="#4affd9",blue="#83bcff",gold="#ffcc4a";
if(nat()){
if($("truth").checked){mark(...f.truth,13,gold,"",false,true);legend.push("Gold cross = reference")}
if($("marks").checked&&!f.tilt_deg&&n!==9){
for(let v of ["v6","v5"]){
let p=t.scores[v];if(p.pred_x_px==null||p.pred_y_px==null)continue;
mark(p.pred_x_px+.5,p.pred_y_px+.5,v==="v6"?23:33,v==="v6"?lime:blue,"",!p.accepted);
legend.push((v==="v6"?"Mint":"Blue")+" = "+v.toUpperCase()+(p.accepted?"":" rejected proposal (dashed)"))}}
if(n===9)legend.push("Taper uses 30° and 45° images. No location prediction is shown.");
}else{
if(blind()&&$("truth").checked){
if(f.in_view){mark(...f.truth,13,gold,"",false,true);legend.push("Gold cross = reference")}
else legend.push("Reference point is "+fmt(f.edge_distance)+" µm outside this field")}
if($("marks").checked){
if(s.candidates?.length){
s.candidates.slice(0,3).forEach((p,j)=>mark(p.x+.5,p.y+.5,16,j?gold:lime,String(j+1)));
legend.push("Numbers = ranked regions")}
if(s.check?.x!=null&&s.check?.y!=null&&n!==9){
let a=s.check;mark(a.x+.5,a.y+.5,21,a.accepted?lime:gold,"",!a.accepted);
legend.push(a.accepted?"Mint ring = accepted candidate":"Dashed ring = rejected proposal")}}
if(hm&&$("heat").checked)legend.push("Orange = U-Net response");
if(!hm)legend.push("No U-Net map for this scan")}
$("overlay").textContent=legend.join("   ·   ")||"Detector only";
let span=f.hfw_um/z,l=Math.pow(10,Math.floor(Math.log10(span*.22)));l*=l*5<=span*.22?5:l*2<=span*.22?2:1;
let label=l<1?fmt(l*1000,0)+" nm":Number(l.toPrecision(3))+" µm";
g.fillStyle="rgba(0,0,0,.78)";g.fillRect(16,h-75,Math.max(100,w*l/span)+30,59);
g.fillStyle="#fff";g.font="22px Arial";g.fillText(label,30,h-46);g.fillRect(30,h-35,w*l/span,5)
}
$("jump").onchange=()=>jump(+$("jump").value);$("prev").onclick=()=>jump(idx-1);$("next").onclick=()=>jump(idx+1);
$("play").onclick=()=>{if(timer){stop();return}if(idx===seq.length-1){idx=0;show()}$("play").textContent="Pause";timer=setInterval(()=>{if(idx===seq.length-1){stop();return}idx++;show()},1100)};
for(let id of ["zoom","marks","heat","truth"])$(id).onchange=()=>{redraw();if(id==="truth")route()};
function pointer(e){let b=$("image").getBoundingClientRect(),w=Math.min(b.width,b.height*4/3),h=w*.75;return [(e.clientX-b.left-(b.width-w)/2)/w,(e.clientY-b.top-(b.height-h)/2)/h]}
$("image").onpointerdown=e=>{stop();let [x,y]=pointer(e);if(x<0||x>1||y<0||y>1)return;drag={x,y,cx,cy,moved:false};$("image").setPointerCapture(e.pointerId)};
$("image").onpointermove=e=>{if(!drag)return;let [x,y]=pointer(e),z=+$("zoom").value;if(Math.hypot(x-drag.x,y-drag.y)<.008&&!drag.moved)return;drag.moved=true;
if(z>1){$("image").classList.add("drag");cx=drag.cx-(x-drag.x)/z;cy=drag.cy-(y-drag.y)/z;redraw()}};
$("image").onpointerup=()=>{if(!drag)return;if(!drag.moved){let z=+$("zoom").value;cx+=(drag.x-.5)/z;cy+=(drag.y-.5)/z;$("zoom").value=String(z===4?1:2*z);redraw()}drag=null;$("image").classList.remove("drag")};
$("image").onpointercancel=()=>{drag=null;$("image").classList.remove("drag")};
document.addEventListener("keydown",e=>{if(e.target.tagName!=="SELECT"&&["ArrowLeft","ArrowRight"].includes(e.key)){e.preventDefault();jump(idx+(e.key==="ArrowLeft"?-1:1))}});
chooseSource(0);
</script></body></html>"""

if __name__ == "__main__":
    main()

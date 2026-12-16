"""Offline acquisition for the official Virtual SEM v1.15.0. No live requests."""

from pathlib import Path
import argparse, base64, json, random, hashlib, time
from playwright.sync_api import sync_playwright
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
CDN = "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js"
K = "loose_particle particle_diameter cracked_pad open_track short_circuit missing_pillars unetched_film electrode_gap pillar_taper".split()
SPEC = "soimems photonic soimems asic asic metalens metalens soimems metalens".split()
FL = "particle particle pad_crack track_crack track_short patch_etched patch_unetched gap_particle cone".split()
M = "particle_d particle_d crack_w crack_w short_d patch_size patch_size gap_particle_d pillar_diameter".split()
W = [150, 83, 126, 38, 49, 180, 180, 14, 10]
TARGET = [33, 33, 34, 34, 33, 33, 33, 34, 33]


def launch(pw, headed=False, exe=None):
    assert (
        hashlib.sha256((ROOT / "hack.html").read_bytes()).hexdigest()
        == "1a0e8b8318c2d9c0f218d751403f55f4056be54d9d6fe09eb0854e5e620d8ed9"
    )
    assert (
        hashlib.sha256((ROOT / "three.module.js").read_bytes()).hexdigest()
        == "76dea8151bc9352aef3528b4262e249b2604f62543828328db978d060d61a495"
    )
    b = pw.chromium.launch(
        executable_path=exe,
        headless=not headed,
        args=[
            "--no-sandbox",
            "--enable-unsafe-swiftshader",
            "--disable-dev-shm-usage",
            "--use-gl=angle",
            "--use-angle=swiftshader",
            "--disable-background-networking",
        ],
    )
    page = b.new_page(viewport={"width": 1380, "height": 970})
    page.on("pageerror", lambda e: print("page error", str(e)[:200]))
    page.on(
        "console", lambda e: print(e.type, e.text[:200]) if e.type == "error" else None
    )
    url = (ROOT / "hack.html").as_uri() + "?engine"

    def route(r):
        if r.request.url == CDN:
            r.fulfill(
                path=str(ROOT / "three.module.js"),
                content_type="application/javascript",
                headers={"Access-Control-Allow-Origin": "*"},
            )
        elif r.request.url == url:
            r.continue_()
        else:
            r.abort()

    page.route("**/*", route)
    page.goto(url)
    page.wait_for_function("!!window.semApi", polling=100, timeout=20000)
    print(
        page.evaluate("()=>[semApi.mode,semApi.about().version,semApi.gpu().renderer]")
    )
    assert page.evaluate("()=>location.protocol==='file:' && semApi.mode==='engine'")
    return b, page


PREP = """a=>{
const s=window.semApi;
function check(t){if(!t.ok)throw Error(JSON.stringify(t));}
s.stream(false);
const cfg={specimen:a.specimen,seed32:a.seed,flaws:[a.flaw],defects:[{id:'target',anchor:a.anchor,at:[0,0,0],size:1,skip:[],prims:[]}],
start:{beam:true,sample:true,vacuum:'vac'}};
check(s.configure(cfg));
const metric=s.metrics(), p=metric.truth,d=p[a.key]*1e6, at=metric.defects[0].at;
if(!Number.isFinite(d))throw Error('invalid dimension '+JSON.stringify(p));
cfg.defects[0].size=a.task===4?p.m4_w*1e6:a.task===3?15:d;
check(s.configure(cfg));
for (const action of ['clearHistory','autoSource','autoLens','autoStigCentre','autoStig']) check(s.act(action));
const f=Math.min(a.fov, a.task===9?d*50:a.task===8?d*54:1e4), mx=127000/f;
const sx=-at[0]+a.dx*f,sy=-at[2]+a.dy*f;
const focus=s.get(['wd']).wd-(82+at[1])*1e-6;
check(s.set({stageX:sx*1e-6,stageY:sy*1e-6,tilt:0,rot:0,focus,mag:mx,dwell:5e-6,tvScan:true,tvres:'1024x768',fastMove:false,hv:15000,spot:3,contrast:50,brightness:0}));
check(s.restore(s.snapshot()));
return {at,d,checked_scale_um:cfg.defects[0].size};
}"""
SCAN = """()=>{let s=window.semApi;s.stream(true);s.step(.05);let c=s.lines();s.stream(false);return {pack:c,metrics:s.metrics(),read:s.readouts()}}"""


def sample(page, t, n, base, out, scale=1):
    start = time.perf_counter()
    uid = "T%02d_%03d" % (t + 1, n + 1)
    rng = random.Random(base + 10000 * t + n)
    seed = base + 10000 * t + n
    job = dict(
        uid=uid,
        task=t + 1,
        task_name=K[t],
        seed=seed,
        specimen=SPEC[t],
        flaw=FL[t],
        anchor=FL[t] if t != 8 else "test_lattice",
        key=M[t],
        fov=W[t] * rng.uniform(0.88, 1.12) * scale,
        dx=rng.uniform(-0.215, 0.215),
        dy=rng.uniform(-0.155, 0.155),
    )
    meta = page.evaluate(PREP, job)
    tc = time.perf_counter()
    obj = page.evaluate(SCAN)
    ts = time.perf_counter()
    pack = obj.pop("pack")
    assert not pack["dropped"] and len(pack["chunks"]) == 1
    c = pack["chunks"][0]
    obj["read"].pop("panel", None)
    assert (
        c["width"] == 1024
        and c["rows"] == 768
        and c["bits"] == 16
        and abs(c["settings"]["dwell"] - 5e-6) < 1e-11
    )
    img = np.frombuffer(base64.b64decode(c.pop("pixels")), dtype="<u2").reshape(
        768, 1024
    )
    st = c["settings"]
    px = st["pixel"] * 1e6 * (1 + (st["wd"] - st["focus"]) / 0.04)
    x = 512 + (meta["at"][0] + st["stageX"] * 1e6) / px
    y = 384 + (meta["at"][2] + st["stageY"] * 1e6) / px
    flags = obj["metrics"]["defects"][0]
    a = out / ("%02d_" % (t + 1) + K[t])
    a.mkdir(parents=True, exist_ok=True)
    target = a / (uid + ".png")
    Image.fromarray(img).save(target, compress_level=1)
    results = {
        **job,
        **meta,
        **obj,
        "scan": c,
        "center_px": [x, y],
        "feature_px": meta["d"] / px,
        "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "timing_s": dict(
            setup=tc - start,
            scan_and_read=ts - tc,
            encoding=time.perf_counter() - ts,
            total=time.perf_counter() - start,
        ),
    }
    target.with_suffix(".json").write_text(json.dumps(results, indent=1))
    print(
        uid,
        K[t],
        *[k + "=" + str(flags[k]) for k in ("inView", "big", "sharp")],
        "xy",
        round(x),
        round(y),
        "size %.1fpx  HFW %.2fum  %.2fs"
        % (meta["d"] / px, st["hfw"] * 1e6, time.perf_counter() - start),
        flush=True,
    )
    return results


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--samples-per-feature", type=int, default=0)
    arg.add_argument("--out-dir", type=Path, default=ROOT / "dataset")
    arg.add_argument("--base", type=int, default=173215)
    arg.add_argument("--headed", action="store_true")
    arg.add_argument(
        "--exe", default="/tmp/chromium" if Path("/tmp/chromium").exists() else None
    )
    arg.add_argument("--scale", type=float, default=1)
    args = arg.parse_args()
    with sync_playwright() as pw:
        b, page = launch(pw, args.headed, args.exe)
        counts = (
            [args.samples_per_feature] * 9 if args.samples_per_feature > 0 else TARGET
        )
        jobs = [(t, n) for n in range(max(counts)) for t in range(9) if n < counts[t]]
        for j, (t, n) in enumerate(jobs):
            if not (
                args.out_dir
                / ("%02d_" % (t + 1) + K[t])
                / ("T%02d_%03d.json" % (t + 1, n + 1))
            ).exists():
                sample(page, t, n, args.base, args.out_dir, args.scale)
            print(
                "[%s] %d/%d %.1f%%"
                % (
                    ("|" * int(30 * (j + 1) / len(jobs))).ljust(30, "."),
                    j + 1,
                    len(jobs),
                    100 * (j + 1) / len(jobs),
                ),
                flush=True,
            )
        b.close()

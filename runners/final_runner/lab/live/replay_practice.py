"""Replay of a recorded run: the policy gets the recorded frame nearest to what it asks for (stage, magnification). Shows which
answer the decision logic now gives on the real practice frames. Not a simulation: a request far from every frame is flagged."""
import glob, json, math, sys
from pathlib import Path
import numpy as np
from PIL import Image
H = Path.home() / "nano_jacket"; sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lab.policies import get_policy
from lab.session import RunOver
from lab.tasks import load_tasks
LIVE = json.loads((Path(__file__).resolve().parents[1] / "data/live_params.json").read_text())
class S:
    def __init__(self, d, task):
        self.d, self.task, self.actions, self.phase, self.t, self.status, self.sub, self.far = d, task, 0, "start", 0.0, "running", None, 0
        r = json.load(open(d + "/rehearsal.json")); self.F = [e for e in r["log"] if e.get("kind") == "frame"]; self.used = {}
        self.c = {"stageX": 0.0, "stageY": 0.0, "mag": self.F[0]["mag"], "focus": self.F[0]["focus"], "rot": 0.0, "stigX": 0.0, "stigY": 0.0}
    controls = property(lambda s: s.c)
    def get(self): return dict(self.c)
    def set(self, **k): self.c.update(k); self.actions += 1; return {"applied": k}
    act = press = lambda self, n: None
    def readouts(self): return {"stage": {"x": self.c["stageX"], "y": self.c["stageY"], "wd": self.F[0]["focus"] + 84e-6}, "gunTransmission": 1.0, "t": self.t}
    def acquire(self):
        self.t += 1.35; x, y, m = self.c["stageX"] * 1e6, self.c["stageY"] * 1e6, self.c["mag"]
        def cost(e): return math.hypot(e["stage_um"][0] - x, e["stage_um"][1] - y) + 400 * abs(math.log(e["mag"] / m)) + 0.02 * abs(e["focus"] - self.c["focus"]) * 1e6 + 0.5 * self.used.get(e["file"], 0)
        e = min(self.F, key=cost); self.used[e["file"]] = self.used.get(e["file"], 0) + 1
        off = math.hypot(e["stage_um"][0] - x, e["stage_um"][1] - y)
        self.far += self.phase in ("survey", "zoom", "verify") and off > 8
        a = np.asarray(Image.open(f"{self.d}/frames/{e['file']}")); dr = e.get("drift_m") or 0.0
        return a, {"stage": {"x": self.c["stageX"], "y": self.c["stageY"], "wd": 0.01}, "pixel": 0.127 / e["mag"] / a.shape[1], "focus": self.c["focus"], "mag": m, "t": self.t,
                   "charging": e["charging"], "gunTransmission": 1.0, "panel": {"stageMeta": f"x · charge drift {dr * 1e6:.3f} µm"}}
    def submit(self, x=None, y=None, value=None): self.sub = (x, y, value); raise RunOver("submitted")
for d in sorted(glob.glob(str(H / "results/practice/*"))):
    j = Path(d, "rehearsal.json")
    if not j.exists() or len(sys.argv) > 1 and sys.argv[1] not in d: continue
    cid = json.load(open(d + "/config.json"))["challenge"][4:]
    if LIVE[cid]["policy"] != "nj_fsm": continue
    s = S(d, load_tasks()[cid]); r = json.load(open(j)); old = r["submission"]
    try: get_policy("nj_fsm")(s, s.task, np.random.default_rng(0), params=LIVE[cid]["params"])
    except RunOver: pass
    print(cid, "| sent", [round(v * 1e6, 2) for v in (old["answer"].get("x"), old["answer"].get("y"))], old["response"]["correct"], "| now", [round(v * 1e6, 2) for v in s.sub[:2]] if s.sub else None, "actions", s.actions, "far frames", s.far)

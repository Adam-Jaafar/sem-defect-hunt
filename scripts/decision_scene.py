"""A small stand-in for the microscope, for tests and for benchmark_decision_agent.py. Offline.

WireScene: vertical wires with one break, beside a strip of horizontal wires. TaskScene: simple drawings of the six tasks that ask for
a position; sizes follow real frames where we have them, contrasts are guesses. Both are seen through the beam measured on 15 December
(see compare_calibrators.py). Stage, magnification, focus, stigmators, resolution, time and actions work; charging, drift, tilt and
rotation are not simulated. A frame costs 1.3 s and a control change 0.1 s (assumed).
"""
import numpy as np
from scipy.special import j1


def bars(q, pitch, width, px):
    return np.clip((width / 2 - abs((q + pitch / 2) % pitch - pitch / 2)) / px + 0.5, 0, 1)


class WireScene:
    PITCH, WIDTH, EDGE = 1.58e-6, 0.80e-6, -60e-6                # vertical wires right of EDGE, horizontal wires left of it

    def __init__(self, seed=0, target=(0.0, 0.0), gap=0.8e-6, split=0.0, diagonal=0.0, unit_um=400.0, focus_error=40e-6, noise=0.05,
                 angle=0.0, height=20e-6):
        r = self.r = np.random.default_rng(seed)
        wire = np.round((target[0] if target else 0) / self.PITCH) * self.PITCH
        self.target = (float(wire), float(target[1])) if target else None      # target=None: a sample without a defect
        self.height = height                                     # of the stage above the focus of the surface
        self.angle = angle                                       # turns the pattern about the border; only without a target
        self.gap, self.split, self.diagonal, self.unit, self.noise = gap, split, diagonal, unit_um, noise
        self.surface, self.t, self.n, self.submitted = 0.0099, 0.0, 0, False
        self.c = dict(stageX=0.0, stageY=0.0, mag=100.0, focus=self.surface + r.uniform(-1, 1) * focus_error, stigX=0.0, stigY=0.0,
                      contrast=50.0, brightness=0.0, res="1024x768", dwell=1e-6, detector="bse", srot=0.0, reduced=False)

    def get(self):
        return dict(self.c)

    def set(self, **v):
        self.c.update(v)
        self.t += 0.1
        self.n += 1

    def wait(self, seconds):
        self.t += seconds

    def state(self):
        return dict(run=dict(time_used=self.t, actions_used=self.n))

    def readouts(self):
        c = self.c                                               # like the server: no contrast, brightness or stigmators here
        return dict(focus=c["focus"], mag=c["mag"], detector=c["detector"], lowVac=False,
                    stage=dict(x=c["stageX"], y=c["stageY"], wd=self.surface + self.height, tilt=0.0, rot=0.0))

    def submit(self, **k):
        self.submitted = True

    def pattern(self, x, y, px):
        """Brightness 0 to 1 at stage positions x (one row) and y (one column)."""
        if self.angle:
            c, s = np.cos(self.angle), np.sin(self.angle)
            x, y = self.EDGE + c * (x - self.EDGE) + s * y, c * y - s * (x - self.EDGE)
        a = np.where(x > self.EDGE, bars(x, self.PITCH, self.WIDTH, px), bars(y, 1.2e-6, 0.6e-6, px))
        if self.target:
            a = np.where((abs(x - self.target[0]) < self.PITCH / 2) & (abs(y - self.target[1]) < self.gap / 2), 0, a)
        return a

    def blur_um(self):
        z = (self.c["focus"] - self.surface) * 1e6
        return 0.0054 * float(np.hypot(z, np.hypot(self.split + self.unit * self.c["stigX"], self.diagonal + self.unit * self.c["stigY"])))

    def acquire(self):
        w, h = map(int, self.c["res"].split("x"))
        self.t += 1.3 * w * h / (1024 * 768)
        px = 0.127 / self.c["mag"] / w
        x = self.c["stageX"] - (np.arange(w) - w / 2) * px       # stage position that would centre each column and row
        y = self.c["stageY"] - (np.arange(h) - h / 2) * px
        a = self.pattern(x[None], y[:, None], px) * np.ones((h, w))
        fy, fx = np.fft.fftfreq(h, px * 1e6)[:, None], np.fft.rfftfreq(w, px * 1e6)[None]
        z, s, d = (self.c["focus"] - self.surface) * 1e6, self.split + self.unit * self.c["stigX"], self.diagonal + self.unit * self.c["stigY"]
        q = np.maximum(2 * np.pi * 0.0054 * np.hypot((z + s) * fx + d * fy, d * fx + (z - s) * fy), 1e-9)
        a = np.fft.irfft2(np.fft.rfft2(a) * 2 * j1(q) / q, s=(h, w)) * 0.45 + 0.2 + self.r.normal(0, self.noise, (h, w))
        a = (a - 0.4) * self.c["contrast"] / 50 + 0.45 + self.c["brightness"] / 95
        return (np.clip(a, 0, 1) * 65535).astype(np.uint16), self.readouts()


# task: size of the defect [m], allowed error [m], half the searched field [m], magnification for searching and for zooming in
TASKS = {
    "particle-find": ((4e-6, 9e-6), 2e-6, (110e-6, 80e-6), 1000, 2500),
    "pad-crack": ((8e-6, 20e-6), 1.5e-6, (25e-6, 25e-6), 1400, 2500),
    "track-crack": ((0.5e-6, 1.0e-6), 0.6e-6, (12e-6, 45e-6), 4500, 5000),
    "track-short": ((0.5e-6, 0.9e-6), 0.6e-6, (12e-6, 30e-6), 6000, 8000),
    "patch-etched": ((12e-6, 30e-6), 3e-6, (110e-6, 80e-6), 800, 1500),
    "gap-particle": ((0.6e-6, 0.95e-6), 0.45e-6, (38e-6, 28e-6), 2500, 5000),
}


class ServerScene(WireScene):
    """WireScene behind the calls of a semtwin session: pictures are always 1024 x 768, at a lower resolution each value fills a block.

    Stigmators: 150 um per unit, and stigY turns the line foci as measured on the sandbox (lower line focus at 90 - phi / 2 degrees)."""

    def __init__(self, seed=0, target=(0.0, 0.0), stig_error=(0.0, 0.0), old_rows=0.026, **k):
        x, y = stig_error
        super().__init__(seed, target, split=150.0 * x, diagonal=-150.0 * y, unit_um=150.0, **k)
        self.c.update(stigX=0.0, stigY=0.0, coat="none", lowVac=False, hv=5000)
        self.vacuum = "vac"
        self.old_rows, self.mixed, self.last, self.n, self.calls = old_rows, False, None, 0, []

    def readouts(self):
        ro = super().readouts()
        w, h = map(int, self.c["res"].split("x"))
        ro.update(t=self.t, frameTime=1.3 * w * h / (1024 * 768) * self.c.get("dwell", 1e-6) / 1e-6, charging=False, beam=True, vacuum=self.vacuum,
                  coat=self.c["coat"], hv=self.c["hv"])
        return ro

    def set(self, **k):
        self.calls.append(k)
        self.mixed |= "detector" in k and k["detector"] != self.c["detector"]
        super().set(**k)
        return {"ok": True, "applied": k, "errors": {}}

    def act(self, name):
        self.n += 1
        self.calls.append(name)
        self.vacuum = {"vent": "vented", "pump": "vac"}.get(name, self.vacuum)
        return {"ok": True}

    def state(self):
        return {"readouts": self.readouts(), "controls": dict(self.c), "run": {"time_used": self.t, "actions_used": self.n}}

    def wait(self, seconds):
        fresh = seconds > 1.5 * self.readouts()["frameTime"]
        t = self.t + seconds
        sign, self.unit = self.unit, 150.0
        x, y = self.c["stigX"], self.c["stigY"]
        self.c["stigY"] = -y                                     # see the docstring
        f, _ = WireScene.acquire(self)
        self.c["stigY"], self.unit, self.t = y, sign, t
        k = 1024 // f.shape[1]
        f = np.repeat(np.repeat(f, k, 0), k, 1)
        if self.mixed and not fresh and self.last is not None:
            rows = round(self.old_rows * f.shape[0])
            f[-rows:] = self.last[-rows:]
        self.mixed, self.last = False, f
        return {"readouts": self.readouts(), "controls": dict(self.c)}

    def image(self):
        return self.last.copy()

    def acquire(self, margin=0.05):
        ro = self.wait(self.readouts()["frameTime"] + margin)["readouts"]
        return self.image(), ro

    def blur_um(self):
        z = (self.c["focus"] - self.surface) * 1e6
        return 0.0054 * float(np.hypot(z, np.hypot(self.split + 150.0 * self.c["stigX"], self.diagonal - 150.0 * self.c["stigY"])))


class TaskScene(WireScene):
    """One defect of the given task at a random place of the searched field, or none."""

    def __init__(self, task, seed=0, defect=True, size=None, **beam):
        super().__init__(seed, None, **beam)
        r = np.random.default_rng(10_000 + seed)
        (low, high), self.tolerance, (fx, fy), self.search_mag, self.zoom_mag = TASKS[task]
        self.task, self.size, self.angle, self.field = task, size or r.uniform(low, high), r.uniform(0, np.pi), (fx, fy)
        x, y = r.uniform(-0.8, 0.8) * fx, r.uniform(-0.8, 0.8) * fy
        if task == "track-crack":
            x = np.round(x / 1.58e-6) * 1.58e-6
        elif task == "track-short":
            y = (np.round(y / 0.73e-6) + 0.5) * 0.73e-6          # between two wires
        elif task == "gap-particle":
            y = (np.round(y / 7e-6) + 0.5) * 7e-6                # between two fingers
        self.target = (float(x), float(y)) if defect else None

    def tiles(self, mag=None):
        """Positions that cover the field with 15 % overlap."""
        w = 0.127 / (mag or self.search_mag)
        out = []
        for half, step in zip(self.field, (0.85 * w, 0.85 * 0.75 * w)):
            n = max(1, int(np.ceil(2 * half / step)))
            out.append((np.arange(n) - (n - 1) / 2) * (2 * half / n))
        return [(float(x), float(y)) for y in out[1] for x in out[0]]

    def border(self):
        """A place with edges in both directions, away from the field."""
        return (float(-self.field[0] - 60e-6), 0.0)

    def pattern(self, x, y, px):
        edge = -self.field[0] - 60e-6                            # everything left of it is only there for alignment
        if self.task == "track-crack":
            a = bars(x, 1.58e-6, 0.80e-6, px)
        elif self.task == "track-short":
            a = bars(y, 0.73e-6, 0.36e-6, px)
        elif self.task == "gap-particle":
            a = 0.15 + 0.5 * bars(y, 7e-6, 2.6e-6, px)
        elif self.task == "pad-crack":
            a = np.where((abs(x) < 35e-6) & (abs(y) < 35e-6), 0.9, 0.15)
        elif self.task == "patch-etched":
            a = 0.5 + 0.1 * np.cos((x**2 + y**2) / 160e-12)      # the rings of a lens
        else:
            a = 0.3 + 0 * x * y
        a = a * np.ones(np.broadcast(x, y).shape)
        if self.target:
            dx, dy = x - self.target[0], y - self.target[1]
            if self.task == "track-crack":
                a = np.where((abs(dx) < 0.79e-6) & (abs(dy) < self.size / 2), 0, a)
            elif self.task == "track-short":
                a = np.where(np.hypot(dx, dy) < self.size / 2, 1, a)
            elif self.task == "gap-particle":
                a = np.where(np.hypot(dx, dy) < self.size / 2, 0.95, a)
            elif self.task == "pad-crack":
                along = dx * np.cos(self.angle) + dy * np.sin(self.angle)
                across = dy * np.cos(self.angle) - dx * np.sin(self.angle)
                a = np.where((abs(along) < self.size / 2) & (abs(across) < 0.3e-6), 0.1, a)
            elif self.task == "patch-etched":
                a = np.where((abs(dx) < self.size / 2) & (abs(dy) < self.size / 2), 0.05, a)
            else:
                a = np.where(np.hypot(dx, dy) < self.size / 2, 0.85, a)
        both = np.where(y > 0, bars(x, 2e-6, 1e-6, px), bars(y, 2e-6, 1e-6, px))
        return np.where(x < edge + 30e-6, both, a)

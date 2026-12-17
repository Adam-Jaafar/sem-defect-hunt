"""Gun (source tilt / shift) alignment and watchdog around any session with the lab API (set, get, readouts, acquire).

The practice runs start with gtX, gtY, gsX, gsY at 0, a gun transmission of 0.04-0.06 and frames of pure noise
(Mengkun, report/practice, problem 1); later in a run the gun controls were found rewritten (problem 2). The scored
starts also have the four controls at 0 and `autoSource` locked. The nj_* policies do not touch the gun.

ln T = -sum k (x - x*)^2 with k = 16.67 (tilts) and 10 (shifts): measured by Mengkun and the same in the public simulator.
With k known, one probe per axis gives x*, and each write sets the previous axis to its optimum while it probes the next:
5 writes in all, no frames. If T stays below `good`, a three-point parabola per axis (k not assumed) follows.

    policy(GunGuard(session), task, rng, params)      # aligns before the first write, checks T on every frame
"""
import math

K = {"gtX": 1 / 0.06, "gtY": 1 / 0.06, "gsX": 1 / 0.1, "gsY": 1 / 0.1}


class GunGuard:
    _own = ("_s", "_aligned", "_good", "_low", "gun_log")

    def __init__(self, session, good=0.97, low=0.9):
        object.__setattr__(self, "_s", session)
        object.__setattr__(self, "_aligned", False)
        object.__setattr__(self, "_good", good)
        object.__setattr__(self, "_low", low)
        object.__setattr__(self, "gun_log", [])

    def __getattr__(self, name):
        return getattr(self._s, name)

    def __setattr__(self, name, value):
        if name in self._own:
            object.__setattr__(self, name, value)
        else:
            setattr(self._s, name, value)

    def _t(self):
        v = self._s.readouts().get("gunTransmission")
        return None if v is None else float(v)

    def align_gun(self):
        self._aligned = True
        t = t0 = self._t()
        if t is None or t >= self._good:
            return
        a0 = self._s.actions
        phase, self._s.phase = self._s.phase, "gun"
        c = self._s.get()
        x = {k: float(c.get(k, 0.0)) for k in K}
        if t > 1e-9:
            lt, carry = math.log(t), {}
            for k, kk in K.items():
                st = 0.2 if x[k] <= 0.5 else -0.2
                self._s.set(**carry, **{k: x[k] + st})
                t = self._t()
                if not t or t <= 1e-12:
                    break
                best = x[k] + st / 2 + (math.log(t) - lt) / (2 * kk * st)
                best = max(-1.0, min(1.0, best))
                lt += kk * (x[k] - best) ** 2          # ln T once this axis is at its optimum
                x[k], carry = best, {k: best}
            self._s.set(**x)
            t = self._t()
        if not t or t < self._good:
            t = self._parabola()
        self._s.phase = phase
        self.gun_log.append({"T0": t0, "T": t, "writes": self._s.actions - a0, "at_action": a0})

    def _parabola(self):
        c = self._s.get()
        t = self._t() or 1e-12
        for k in K:
            x0 = float(c.get(k, 0.0))
            pts = {x0: t}
            for x in (max(-1.0, x0 - 0.2), min(1.0, x0 + 0.2)):
                if x not in pts:
                    self._s.set(**{k: x})
                    pts[x] = max(self._t() or 0.0, 1e-12)
            (a, ya), (b, yb), (d, yd) = sorted((x, math.log(y)) for x, y in pts.items()) if len(pts) == 3 else [(x0, 0.0)] * 3
            den = (b - a) * (yb - yd) - (b - d) * (yb - ya)
            v = x0
            if den:
                v = max(-1.0, min(1.0, b - 0.5 * ((b - a) ** 2 * (yb - yd) - (b - d) ** 2 * (yb - ya)) / den))
            self._s.set(**{k: v})
            t = self._t() or 1e-12
            if t < max(pts.values()):
                best = max(pts, key=pts.get)
                self._s.set(**{k: best})
                t = pts[best]
        return t

    def set(self, **controls):
        if not self._aligned:
            self.align_gun()
        return self._s.set(**controls)

    def acquire(self, *a, **kw):
        if not self._aligned:
            self.align_gun()
        out = self._s.acquire(*a, **kw)
        for _ in range(3):
            t = out[1].get("gunTransmission")
            if t is None or float(t) >= self._low or self._s.actions > self._s.task.action_budget - 12:
                break
            self.align_gun()
            out = self._s.acquire(*a, **kw)
        return out

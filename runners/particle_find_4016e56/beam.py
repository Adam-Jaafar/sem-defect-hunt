"""Keeps the electron gun aligned during a run, for every agent and every helper.

The gun controls can be rewritten in the middle of a run without a write of ours (seen by a team member in three practice problems on 16 December):
the beam falls to a few percent and the pictures turn into noise. lab/ and strict/ watched for that, the column, grain, size and finish steps did not.
So the check sits on the session itself. It never does the first alignment: it acts only after a picture with a good beam."""
import math

from lab.gun_guard import GunGuard

LOW, MOST, ROOM = .9, 3, 12                                      # beam share that starts a repair, repairs per run, writes kept in hand
# A target scan writes at most 5 + 2 + 3 + 2 settings. At least one has already been written at acquire. Reserve 11 and the answer.
# GunGuard can use 5 probes plus up to 4 more writes per axis in its fallback.
FULL = 5 + 4 * 4
GUN = ('gtX', 'gtY', 'gsX', 'gsY')


class _Port:
    """What GunGuard needs from a session."""

    def __init__(self, session, actions):
        self.s, self.actions, self.phase = session, actions, ''
        self.task = type('T', (), dict(action_budget=150))

    def set(self, **v):
        self.actions += 1
        return self.s.set(**v)

    def get(self):
        return self.s.get()

    def readouts(self):
        return self.s.wait(.1)['readouts']


class Steady:
    """The same session; `acquire` looks at the beam of every picture, aligns the gun again when it was lost, and takes the picture again."""

    def __init__(self, session, note=print):
        self.weak_frame = False
        self._s, self._note, self._good, self.repairs = session, note, None, []      # _good: gun settings of the last good picture

    def __getattr__(self, name):
        return getattr(self._s, name)

    def acquire(self, *a, focus_frame_time=None, **k):
        # Only a focus-only write in one fixed ASIC sweep may supply a duration.
        # Always take a new frame with fresh readouts. Never cache image or budget.
        if (focus_frame_time is not None and 0 < focus_frame_time < 59.95
                and not a and not k and getattr(self._s, "clock", {}).get("mode") == "simulated"):
            ro = self._s.wait(focus_frame_time + .05)["readouts"]
            current = ro.get("frameTime")
            if (isinstance(current,(int,float)) and 0 < current <= focus_frame_time
                    and not ro.get("touchAlarm") and not (ro.get("scan") or {}).get("frozen")):
                img = self._s.image()
            else:
                img, ro = self._s.acquire()
        else:
            img, ro = self._s.acquire(*a, **k)
        while True:
            t = ro.get('gunTransmission')
            t = None if t is None else float(t)
            self.weak_frame = t is not None and (not math.isfinite(t) or t < LOW)
            if t is None or not math.isfinite(t):
                return img, ro
            if t >= LOW:
                if self._good is None:
                    c = self._s.get()
                    self._good = {q: float(c[q]) for q in GUN if q in c}
                return img, ro
            if self._good is None or len(self.repairs) >= MOST:
                return img, ro
            used = int(((self._s.state() or {}).get('run') or {}).get('actions_used') or 0)
            if used + 1 + ROOM > 150:
                return img, ro
            port = _Port(self._s, used)
            if self._good:                                       # the optimum itself did not move on 16 December, only the controls
                port.set(**self._good)
            now = port.readouts().get('gunTransmission')
            if (now is None or not math.isfinite(float(now)) or float(now) < LOW) and port.actions + FULL + ROOM <= 150:
                g = GunGuard(port)
                g.align_gun()
                now = port.readouts().get('gunTransmission')
                self._good = None if now is None or float(now) < LOW else {q: float(v) for q, v in port.get().items() if q in GUN}
            self.repairs.append(dict(before=round(t, 3), after=None if now is None else round(float(now), 3), writes=port.actions - used))
            self._note(f'  the electron beam was lost ({t:.2f}) and aligned again ({now if now is None else round(float(now), 2)})')
            if not self._good:
                self.repairs += [dict(gave_up=True)] * MOST      # nothing more to try in this run
            img, ro = self._s.acquire(*a, **k)

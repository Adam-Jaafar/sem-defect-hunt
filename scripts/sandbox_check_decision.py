"""Live check of the decision module in the unscored sandbox. No challenge is read or started and nothing is submitted.

    python scripts/sandbox_check_decision.py [--specimen asic] [--seed 11] [--parts blur]

Needs the alignment package (live_adapter.py, specimen_prep.py, prepared_alignment.py) next to the decision module. SandboxClient refuses
every scored request. The script stops when a session is already open with this key. The key comes from SEMTWIN_KEY, .env, or is asked for
without being shown. Results: outputs/sandbox/decision/<time>/result.json and pictures (outputs/ is not in git). Exit code 1: something is
missing or the reference was not usable; result.json says what.

blur       (default) known errors of focus and stigmators are set, and the optics check has to find them: nine rows
calibrate  four ways to calibrate from the same starts, each in a new session on the same place with the same settings, in changing order.
           Always last: the reference session is closed first, so never more than one session is open
switch     etd to bse and back with nothing else changed: pictures 1, 2 and a settled one of each, and how many rows are still the old ones
charge     one place six times, then a fresh place, with bse and etd: does the brightness or the sharpness change?
recover    FORCED test of recovery_for() from a setting that is expected to charge, whether it does or not. Before and after at the same place,
           magnification, resolution and dwell, with a control in which nothing is changed but the stage and the magnification
cone       the same with the restrictions of the cone-angle task (no coating, voltage and spot fixed). Use --specimen metalens. Not together
           with recover, which may coat the specimen
The reference is the simulator's own autoFocus and autoStig, which exist in the sandbox only.
"""
import argparse
import getpass
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from sem_defect_hunt.alignment import ColumnCalibrator  # noqa: E402
from sem_defect_hunt.decision_agent import CHIP_BEAM, BudgetedSession, DecisionAgent, recovery_for  # noqa: E402
from sem_defect_hunt.decision_checks import BLUR_PER_UM, charge_drift_um, charged, edge_energy, exposed, signal  # noqa: E402
from sem_defect_hunt.decision_profiles import TASKS  # noqa: E402

URL = "https://virtual-sem-hackathon.bracara-photonics.com"
PARTS = ("blur", "switch", "charge", "recover", "cone", "calibrate")
UM_PER_UNIT = 150.0                                              # measured on the sandbox by the alignment work
BIG = 100000


def number(v):
    return None if isinstance(v, float) and not math.isfinite(v) else round(v, 4) if isinstance(v, float) else v


class AdaptedColumnCalibrator(ColumnCalibrator):
    """The provider's calibrator with pictures at their true resolution. A separate arm: the baseline stays as it is."""

    def align_column(self, session, init_readouts=None):
        from sem_defect_hunt.live_adapter import LiveAlignmentSession
        return super().align_column(LiveAlignmentSession(session), init_readouts)


def old_rows(picture, before, after):
    """Part of the rows that are closer to the settled picture before the change than to the one after it.

    None: it cannot be said, because a picture is black or white, or the two look too much alike. None does not mean "fresh"."""
    if not all(exposed(q) for q in (before, after)):
        return None
    p, a, b = (np.asarray(q, float) for q in (picture, before, after))
    noise = max(float(np.median(np.abs(np.diff(b, axis=1)))), 0.002 * 65535)
    if np.median(np.abs(a - b).mean(1)) < 1.5 * noise:
        return None
    return float((np.abs(p - a).mean(1) < np.abs(p - b).mean(1)).mean())


def differs(asked, got):
    """Controls that are not what was asked for: refused or limited by the instrument."""
    def same(a, b):
        if isinstance(a, bool) or isinstance(a, str) or b is None:
            return a == b
        return abs(float(a) - float(b)) <= 1e-9 + 1e-4 * abs(float(a))
    return {k: [v, got.get(k)] for k, v in asked.items() if not same(v, got.get(k))}


class Check:
    KEYS = ("stageX", "stageY", "mag", "res", "dwell", "detector", "hv", "spot", "coat", "lowVac", "focus", "stigX", "stigY", "brightness",
            "contrast")

    def __init__(self, session, out, say=print, open_session=None, release=None):
        """For calibrate: release() closes the reference session, open_session() then gives one of the same specimen and seed at a time."""
        from sem_defect_hunt.live_adapter import LiveAlignmentSession
        self.s, self.out, self.say, self.open_session = session, out, say, open_session
        self.release = release or (lambda: self.s.close())
        self.live = LiveAlignmentSession(session)
        self.result = {}

    def settings(self, s=None):
        """What is really set, read back, with the position that the stage reports."""
        s = s or self.s
        c, ro = s.get(), s.readouts()
        return {**{k: c.get(k) for k in self.KEYS}, "stage": ro.get("stage"), "flag": ro.get("charging"),
                "drift_um": charge_drift_um(ro)}

    def raw(self, name, frame):
        """16 bit, nothing lost, for a later analysis."""
        Image.fromarray(np.asarray(frame, np.uint16)).save(self.out / f"{name}.png")

    def picture(self, name, frame):
        a = np.asarray(frame)
        Image.fromarray((a / (np.iinfo(a.dtype).max / 255)).astype(np.uint8)).save(self.out / f"{name}.png")

    def auto(self, name):
        """One automatic procedure, until the controls have not changed in three polls. The result says whether that happened."""
        self.s.act(name)
        seen = []
        for _ in range(60):
            w = self.live.wait(0.5)["controls"]
            seen.append([w[k] for k in ("focus", "stigX", "stigY", "brightness", "contrast")])
            if len(seen) > 3 and seen[-1] == seen[-2] == seen[-3]:
                break
        done = seen[-1] == seen[-2] == seen[-3]
        self.result.setdefault("auto", []).append(dict(name=name, settled=done, polls=len(seen), controls=seen[-1]))
        return done

    def start(self, beam):
        """A place with edges in both directions, and the right settings there."""
        from sem_defect_hunt.specimen_prep import expose, find_structure
        self.live.set(**beam, fastMove=False, tilt=0.0, rot=0.0, srot=0.0, bsX=0.0, bsY=0.0, res="1024x768", dwell=1e-6, mag=500.0)
        expose(self.live)
        ok = self.auto("autoFocus")
        self.result["place"] = find_structure(self.live, survey_mag=500.0, target_mag=5000.0)
        expose(self.live)
        for name in ("autoFocus", "autoStig", "autoFocus"):
            ok &= self.auto(name)
        c = self.s.get()
        self.best = {k: float(c[k]) for k in ("focus", "stigX", "stigY")}
        self.at = (float(c["stageX"]), float(c["stageY"]))
        frame = self.live.acquire()[0]
        self.picture("reference_5000x", frame)
        good, why = signal(frame)
        a, b, noise = (float(q) for q in edge_energy(frame))
        both = min(a, b) > 0.05 * max(a, b) and min(a, b) > 4 * noise
        self.base = {k: c[k] for k in self.KEYS if k in c and k not in ("coat", "lowVac")}
        self.result["reference"] = dict(**self.best, at=self.at, settled=ok, signal=why, edges=(a, b, noise), edges_in_both_directions=both,
                                        settings=self.settings())
        self.result["valid"] = bool(ok and good and both)
        if not self.result["valid"]:
            self.say("NOT VALID: the automatic procedures did not settle, or there is too little to see at this place")
        self.say("reference:", self.result["reference"])

    def agent(self, calibrator=None, **k):
        a = DecisionAgent(calibrator, align_at=self.at, **k)
        a.session = self.s
        return a

    def budget(self):
        return BudgetedSession(self.s, 1e9, BIG)

    def error(self, s=None):
        c = (s or self.s).get()
        z = (float(c["focus"]) - self.best["focus"]) * 1e6
        stig = math.hypot(float(c["stigX"]) - self.best["stigX"], float(c["stigY"]) - self.best["stigY"])
        return z, stig, BLUR_PER_UM * math.hypot(z, UM_PER_UNIT * stig)

    def blur(self):
        rows = self.result["blur"] = []
        for z, dx, dy in ((0, 0, 0), (20, 0, 0), (-20, 0, 0), (40, 0, 0), (0, 0.1, 0), (0, -0.1, 0), (0, 0, 0.1), (0, 0, -0.1), (15, 0.1, 0.1)):
            self.live.set(focus=self.best["focus"] + z * 1e-6, stigX=self.best["stigX"] + dx, stigY=self.best["stigY"] + dy)
            a = self.agent()
            said = a._check_optics(self.budget())
            o = a.optics
            rows.append(dict(set_focus_um=z, set_stig=(dx, dy), said=said, focus_um=number(-o.focus_um), split_um=number(o.split_um), settings=self.settings(),
                             cross_um=number(o.cross_um), blur_um=number(o.blur_um), expected_blur_um=number(self.error()[2]), trial=a.stig_trial))
            self.say({k: v for k, v in rows[-1].items() if k != "settings"})

    def calibrate(self):
        """Every calibration in its own session: no exposure, dose or setting is inherited from the one before."""
        from sem_defect_hunt.prepared_alignment import PreparedCalibrator
        arms = (("provider", ColumnCalibrator, 2000.0), ("provider, true resolution", AdaptedColumnCalibrator, 2000.0),
                ("prepared 5000x", lambda: PreparedCalibrator(coat="never"), 5000.0),
                ("prepared 10000x", lambda: PreparedCalibrator(coat="never"), 10000.0))
        rows = self.result["calibrate"] = []
        if not self.result["valid"]:
            raise RuntimeError("not started: the reference is not valid")
        self.release()                                           # one place for all sessions, see the limits of the server
        for i, (z, dx, dy) in enumerate(((80, 0.1, 0.0), (-120, 0.2, -0.15), (150, -0.15, 0.25))):
            for k in range(len(arms)):
                name, make, mag = arms[(k + i) % len(arms)]
                s = self.open_session()                          # an error here ends the part, nothing is tried again
                try:
                    rows.append(dict(start=(z, dx, dy), order=k, arm=name, **self.one_calibration(s, make(), mag, z, dx, dy)))
                finally:
                    s.close()
                self.say({k: v for k, v in rows[-1].items() if k not in ("before", "after")})

    def one_calibration(self, s, calibrator, mag, z, dx, dy):
        """policy: what DecisionAgent made of the start, with or without the calibrator. calibration: what the calibrator itself did."""
        asked = {**self.base, "tilt": 0.0, "rot": 0.0, "srot": 0.0, "bsX": 0.0, "bsY": 0.0, "focus": self.best["focus"] + z * 1e-6,
                 "stigX": self.best["stigX"] + dx, "stigY": self.best["stigY"] + dy}
        s.set(**asked, fastMove=False)
        wrong = differs(asked, s.get())
        before, ran = self.settings(s), dict(attempted=False, completed=False, outcome="not needed or not started")
        align = calibrator.align_column

        def watched(*a, **k):
            ran.update(attempted=True, outcome="started")
            try:
                r = align(*a, **k)
            except Exception as e:
                ran["outcome"] = f"{type(e).__name__}: {e}"
                raise
            ran.update(completed=True, outcome=str(getattr(getattr(calibrator, "last_result", None), "status", "finished")))
            return r

        calibrator.align_column = watched
        b = BudgetedSession(s, 1e9, BIG)
        n, t, clock = b.used()[1], float(s.readouts()["t"]), time.monotonic()
        a = DecisionAgent(calibrator, align_at=self.at, align_mag=mag)
        said = "not run: the start is not the one asked for" if wrong else a._prepare(b, 4500.0, 60)
        left = self.error(s)
        return dict(start_ok=not wrong, start_differs=wrong, calibration=ran, policy=dict(said=said, judged=a._diagnosis()),
                    left_focus_um=number(left[0]), left_stig=number(left[1]), expected_blur_um=number(left[2]), actions=b.used()[1] - n,
                    instrument_s=number(float(s.readouts()["t"]) - t), wall_s=number(time.monotonic() - clock), before=before, after=self.settings(s))

    def switch(self):
        """Nothing but the detector changes. `usable`: the server really made the change. `old_rows` is None when nothing can be concluded."""
        from sem_defect_hunt.specimen_prep import expose
        rows = self.result["switch"] = []
        self.live.set(**{**self.base, "detector": "etd", "mag": 5000.0, "res": "1024x768", "dwell": 1e-6})
        expose(self.live)
        for old, new in (("etd", "bse"), ("bse", "etd")):
            before, was = self.live.acquire()
            try:                                                 # not through the adapter, which would wait
                errors = (self.s.set(detector=new) or {}).get("errors") or {}
            except (RuntimeError, ValueError) as e:
                errors = {"detector": str(e)}
            (one, now), (two, _) = self.s.acquire(), self.s.acquire()
            settled = [self.s.acquire()[0] for _ in range(2)][1]
            for k, f in zip(("before", "1", "2", "settled"), (before, one, two, settled)):
                self.raw(f"switch_{old}_{new}_{k}", f)
            usable = not errors and was.get("detector") == old and now.get("detector") == new
            first, second = (old_rows(f, before, settled) if usable else None for f in (one, two))
            rows.append(dict(change=f"{old} to {new}", usable=usable, errors=errors, detector_before=was.get("detector"), detector_after=now.get("detector"),
                             signal_before=signal(before)[1], signal_after=signal(settled)[1], old_rows_1=number(first), old_rows_2=number(second),
                             conclusion="change not made" if not usable else "too little difference to tell" if first is None else "measured",
                             median=[number(float(np.median(f) / 65535)) for f in (before, one, two, settled)], settings=self.settings()))
            self.say({k: v for k, v in rows[-1].items() if k != "settings"})
            self.live.acquire()
        self.live.set(**self.base)

    def charge(self):
        from sem_defect_hunt.specimen_prep import expose
        rows = self.result["charge"] = []
        for k, detector in enumerate(("bse", "etd")):
            x, y = self.at[0], self.at[1] + (60e-6 if k else -60e-6)
            self.live.set(**{**self.base, "detector": detector, "mag": 5000.0, "res": "1024x768", "dwell": 1e-6, "stageY": y - 30e-6 + 60e-6 * k})
            expose(self.live)                                    # on another field than the one that is measured
            for i in range(7):
                self.live.set(stageX=x, stageY=y + ((30e-6 if k else -30e-6) * 2 if i == 6 else 0.0))
                frame, ro = self.live.acquire()
                rows.append(dict(detector=detector, picture="fresh place" if i == 6 else i + 1, flag=ro.get("charging"), drift_um=charge_drift_um(ro),
                                 median=number(float(np.median(frame) / 65535)), p1_p99=[number(float(q / 65535)) for q in np.percentile(frame, (1, 99))],
                                 edges=[float(q) for q in edge_energy(frame)], signal=signal(frame)[1], settings=self.settings()))
                self.say({k: v for k, v in rows[-1].items() if k != "settings"})
                if i in (0, 5, 6):
                    self.picture(f"charge_{detector}_{i + 1}", frame)
        self.live.set(**self.base)

    def recovery(self, name, challenge, beam):
        """The same view before and after. What the procedure saw in between is in `steps`."""
        view = dict(stageX=self.at[0], stageY=self.at[1], mag=10000.0, res="1024x768", dwell=1e-6)
        self.live.set(**{**self.base, **beam, **view})

        tasks = {"asic": ("track-crack", "track-short"), "soimems": ("pad-crack", "gap-particle"), "metalens": ("patch-etched",)}
        limits = {} if name == "cone" else {k: TASKS[k].tolerance_m / 2 * 1e6 for k in tasks.get(self.specimen, ())}

        def look(which):
            """Signal, flag and drift each on their own: a good picture can be shifted, a flag alone does no harm."""
            frame, ro = self.live.acquire()
            self.picture(f"{name}_{which}", frame)
            drift = charge_drift_um(ro)
            return dict(signal_good=signal(frame)[0], signal=signal(frame)[1], flag=bool(ro.get("charging")), spoiled_by_charge=charged(frame, ro),
                        drift_um=drift, drift_too_large={k: drift > v for k, v in limits.items()} or "unknown, no allowed error for this task",
                        settings=self.settings())

        first = look("first")
        self.live.set(mag=5000.0)                                # control: there and back, nothing else
        self.live.acquire()
        self.live.set(**view)
        before = look("before")
        a, b = self.agent(recovery_actions=60, **({"max_drift_m": min(limits.values()) * 1e-6} if limits else {"max_drift_m": math.inf})), self.budget()
        a.on_charging = recovery_for(challenge)
        n, t = b.used()[1], float(self.s.readouts()["t"])
        said = a._recover(b, "FORCED by the sandbox check")
        cost = dict(actions=b.used()[1] - n, instrument_s=number(float(self.s.readouts()["t"]) - t))
        self.live.set(**view)
        after = look("after")
        steps = getattr(a.on_charging, "log", [])
        drifts = isinstance(before["drift_too_large"], dict) and any(before["drift_too_large"].values())
        self.result[name] = dict(
            forced=True, trigger="charged" if before["spoiled_by_charge"] else "drift" if drifts else "none" if limits else "none for the picture, drift unknown",
            would_have_been_needed=bool(before["spoiled_by_charge"] or drifts),
            limits_um=limits, challenge=challenge, control_before=first, before=before, said=said, steps=steps, **cost,
            actions_outside_steps=cost["actions"] - sum(q["actions"] for q in steps), after=after)
        self.say(self.result[name])

    def recover(self):
        self.recovery("recover", dict(specimen=self.specimen), dict(detector="etd", hv=15000.0, spot=3.0))

    def cone(self):
        self.recovery("cone", dict(specimen="metalens", locked=["coat"], brief="Measure the angle between the pillar sidewall and the vertical"),
                      dict(detector="etd", hv=5500.0, spot=5.0))


ROWS = {"blur": 9, "calibrate": 12, "switch": 2, "charge": 14}


def run(session, out, specimen, parts, say=print, open_session=None, release=None):
    """Every part on its own: one that fails must not cost the results of the others. result["complete"] says whether all is there."""
    out.mkdir(parents=True, exist_ok=True)
    c = Check(session, out, say, open_session, release)
    c.specimen = specimen
    parts = sorted(parts, key=PARTS.index)                       # calibrate last, it closes the reference session
    c.result.update(specimen=specimen, parts=list(parts), valid=False, complete=False, failed={})
    try:
        c.start(CHIP_BEAM if specimen == "asic" else {"detector": "bse"})
        for part in parts:
            say(f"\n== {part}")
            try:
                getattr(c, part)()
            except Exception as e:
                c.result["failed"][part] = f"{type(e).__name__}: {e}"
                say(traceback.format_exc())
        short = {p: len(c.result.get(p, ())) for p in parts if p in ROWS and len(c.result.get(p, ())) != ROWS[p]}
        unusable = [f"{p} {k}" for p, key in (("switch", "usable"), ("calibrate", "start_ok")) for k, q in enumerate(c.result.get(p, ())) if not q[key]]
        c.result.update(short=short, unusable=unusable, complete=not short and not unusable and not c.result["failed"])
    except Exception as e:
        c.result["failed"]["start"] = f"{type(e).__name__}: {e}"
        say(traceback.format_exc())
    finally:
        (out / "result.json").write_text(json.dumps(c.result, indent=1, default=str), encoding="utf-8")
    return c.result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--specimen", default="asic")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--parts", default="blur", help=f"comma separated: {','.join(PARTS)}")
    q = p.parse_args()
    parts = q.parts.split(",")
    if set(parts) - set(PARTS):
        p.error("unknown part")
    if "cone" in parts and q.specimen != "metalens":
        p.error("cone needs --specimen metalens")
    if {"cone", "recover"} <= set(parts):
        p.error("cone and recover in two separate calls: recover may coat the specimen")
    from sem_defect_hunt.sandbox import SandboxClient, load_credentials
    try:
        url, key = load_credentials()
    except RuntimeError:
        url, key = os.environ.get("SEMTWIN_URL") or URL, getpass.getpass("Virtual SEM key (nothing is shown), then Enter: ")
    with SandboxClient(url, key) as client:
        if client.sandbox_sessions() or client.scored_run_open():
            sys.exit("A session is already open with this key: someone may be using it. Nothing was touched.")
        out = ROOT / "outputs" / "sandbox" / "decision" / time.strftime("%m%d_%H%M%S")
        mine = []

        def others():
            return [s for s in client.sandbox_sessions() if s.id not in [m.id for m in mine]] or client.scored_run_open()

        class Owned:
            """Our session: closed once, however often that is asked for."""

            def __init__(self, s):
                self._s = s

            def __getattr__(self, name):
                return getattr(self._s, name)

            def close(self):
                if self._s in mine:
                    self._s.close()
                    mine.remove(self._s)

        def open_session():
            if mine or others():
                raise RuntimeError("another session is open with this key, stopped")
            s = client.session(q.specimen, q.seed)
            mine.append(s)
            if others():
                Owned(s).close()
                raise RuntimeError("another session was opened with this key at the same moment, ours is closed again")
            return Owned(s)

        clock = time.monotonic()
        try:
            session = open_session()
        except RuntimeError as e:
            sys.exit(f"Stopped: {e}")
        try:
            result = run(session, out, q.specimen, parts, open_session=open_session, release=session.close)
        finally:
            for s in list(mine):
                Owned(s).close()
            print(f"\nSession closed after {time.monotonic() - clock:.0f} s.")
        print(f"Results: {out}\nreference usable: {result.get('valid')}, complete: {result.get('complete')}, failed: {result.get('failed') or 'nothing'}")
        if not (result.get("valid") and result.get("complete")):
            sys.exit(1)


if __name__ == "__main__":
    main()

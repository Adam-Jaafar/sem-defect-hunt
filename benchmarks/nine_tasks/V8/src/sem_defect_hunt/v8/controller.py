"""V8 practice policy. Never receives session IDs, seeds or reference coordinates."""

from importlib import import_module
from time import perf_counter
import math
from ..v5.policy import write_json
from ..v7 import controller as v7
from . import adjust, taper


class Agent(v7.Agent):
    name = "V8"
    modules = (
        "particles",
        "particles",
        "soi",
        ".v8.track",
        ".v8.short_retry",
        ".v8.patches",
        ".v8.patches",
        ".v8.gap",
        "arrays",
    )
    angle_module = "taper_calibrated"

    def align_taper(self, site, steps):
        self.cache.clear()
        resume = getattr(self.camera, "resume_stig", None)
        if resume:
            self.camera._focus = self.camera._wd - 82.32e-6
            self.camera._stig = resume.copy()
            self.corrections["resumed_taper"] = True
        else:
            taper.align(self.camera, self.log, self.sample, site, steps)
        # Keep calibrated ETD gain for the quantitative radial profile.
        self.corrections["taper"] = dict(
            focus_mm=self.camera._focus * 1000, **self.camera._stig
        )

    def begin(self, *args, **kwargs):
        self.corrections = {}
        self.last_frame = None
        super().begin(*args, **kwargs)

    def scan(self, *args, **kwargs):
        try:
            f, reuse = super().scan(*args, **kwargs)
        except v7.FrameRejected:
            if len(args) != 2 or args[0] != "pillar_taper":
                raise
            x, y, w = args[1]
            if not 5.5 <= w <= 5.7 or not v7.in_bounds(x + 14.0, y, w):
                raise
            self.corrections["taper_recovery"] = dict(
                rejected_site_um=[x, y, w],
                reason="Rejected mixed raster. Test an adjacent lattice field at unchanged detector settings.",
            )
            self.cache.clear()
            f, reuse = super().scan(args[0], (x + 14.0, y, w))
        self.last_frame = f
        return f, reuse

    def inspect(self, task):
        t0 = perf_counter()
        row = super().inspect(task)
        i = v7.TASKS.index(task)
        if (
            i == 8
            and self.corrections.get("resumed_taper")
            and not row["result"].get("accepted")
        ):
            self.taper_neighbors(row, task)
        first = row["result"]
        first_frame = self.last_frame
        if i != 8 and first.get("accepted") and first_frame and first.get("stage_um"):
            self.confirm(row, i, task, first_frame)
        elif i == 7 and not first.get("accepted"):
            # Only revisit a site placed by the coarse finger detector.
            tight = [f for f in self.cache.values() if 6.7 < f["hfw_um"] < 7.3]
            if tight:
                self.recover_gap(row, task, tight[0])
        row.update(
            adjustments=self.corrections,
            wall_s=perf_counter() - t0,
            new_frames=len(self.log.frames) - 2,
        )
        write_json(self.log.folder / "tasks.json", [row])
        return row

    def taper_neighbors(self, row, task):
        from ..v7 import taper_calibrated

        proposals = row["steps"][1].get("windows_um", [])
        if not proposals:
            return
        x, y, w = proposals[0]
        for dx, dy in ((-14, 0), (0, 14), (0, -14), (14, 0)):
            site = (x + dx, y + dy, w)
            if not v7.in_bounds(*site):
                continue
            try:
                f, reused = self.scan(task, site)
            except v7.FrameRejected:
                row["steps"][-1].setdefault("discarded_neighbors", []).append(site)
                continue
            if reused:
                continue
            t = perf_counter()
            candidate = v7.validate(
                taper_calibrated.measure(f["gray"], f["pixel_um"]), task
            )
            row["steps"].append(
                dict(
                    frame=f["id"],
                    action="Verify neighboring lattice at calibrated gain",
                    check=candidate,
                    timing={"edge_measure": perf_counter() - t},
                    reused=False,
                )
            )
            row["result"] = candidate
            if candidate["accepted"]:
                break

    def recover_gap(self, row, task, f):
        from . import gap

        site = (f["x_um"], f["y_um"], 7.0)
        hint = gap.gap_profile.residual(f["gray"], f["pixel_um"])
        if hint is None:
            hint = gap.dark_core(f["gray"], f["pixel_um"], hint=True)
        if hint is not None:
            next_site = (*v7.centered(f, *hint), 7.0)
            if v7.in_bounds(*next_site):
                site = next_site
                self.corrections["profile_hint_um"] = site[:2]
        self.cache.clear()
        old = getattr(self.camera, "settings", None)
        self.corrections["tone"] = adjust.apply_tone(self.camera, f["gray"])
        self.corrections["alignment"] = adjust.optimize(self, site, task, row["steps"])
        hits = []
        for step in (
            "Inspect the proposed gap after correcting optics",
            "Check gap particle at fixed optics",
        ):
            self.cache.clear()
            img, _ = self.scan(task, site)
            t = perf_counter()
            result = gap.detect(img["gray"], img["pixel_um"], task)
            row["steps"].append(
                dict(
                    frame=img["id"],
                    reused=False,
                    action=step,
                    check=result,
                    timing={"verify": perf_counter() - t},
                )
            )
            if not result["accepted"]:
                row["result"] = result
                if hits:
                    row["repeat"] = "not reproduced"
                break
            result["stage_um"] = v7.centered(img, result["x"], result["y"])
            hits.append(result)
            if len(hits) == 1:
                row["first_result"] = result
                site = (*result["stage_um"], 7.0)
                if not v7.in_bounds(*site):
                    break
        if len(hits) == 2:
            d = math.dist(*[r["stage_um"] for r in hits])
            self.corrections["repeat_distance_um"] = d
            row["repeat"] = "agrees" if d <= 0.45 else "disagrees"
            row["result"] = (
                hits[1]
                if d <= 0.45
                else dict(
                    accepted=False, reason="Gap positions disagree after correction"
                )
            )
        if old is not None:
            self.camera.settings = old

    def confirm(self, row, i, task, f):
        initial = row["result"].copy()
        x, y = initial["stage_um"]
        widths = [70.0, 67.0, 75.0, 20.0, 25.0, 110.0, 110.0, 7.0]
        w = min(f["hfw_um"], widths[i])
        if not v7.in_bounds(x, y, w):
            return
        self.cache.clear()
        row["first_result"] = initial
        old = getattr(self.camera, "settings", None)
        self.corrections["tone"] = adjust.apply_tone(self.camera, f["gray"])
        self.corrections["alignment"] = adjust.optimize(
            self, (x, y, w), task, row["steps"]
        )
        detector = import_module("." + self.modules[i], v7.__package__)
        fresh, _ = self.scan(task, (x, y, w))
        t = perf_counter()
        check = v7.validate(
            detector.detect(fresh["gray"], fresh["pixel_um"], task), task
        )
        dt = perf_counter() - t
        row["steps"].append(
            dict(
                frame=fresh["id"],
                action="Confirm after manual optical correction",
                reused=False,
                check=check,
                timing={"verify": dt},
            )
        )
        if i == 4 and not check.get("accepted") and w < 50:
            # A dense bridge may lose flank contrast at very high magnification.
            # Keep the close-up and check a wider context with the same optics.
            fresh, _ = self.scan(task, (x, y, 76.0))
            t = perf_counter()
            check = v7.validate(
                detector.detect(fresh["gray"], fresh["pixel_um"], task), task
            )
            row["steps"].append(
                dict(
                    frame=fresh["id"],
                    action="Check surrounding M3 wires in a wider field",
                    reused=False,
                    check=check,
                    timing={"verify": perf_counter() - t},
                )
            )
        if check.get("accepted"):
            check["stage_um"] = v7.centered(fresh, check["x"], check["y"])
            dist = math.dist((x, y), check["stage_um"])
            ok = dist <= [2.0, 2.0, 1.5, 0.6, 0.6, 3.0, 3.0, 0.45][i]
            if i in (1, 6):
                relative = abs(check["value"] / initial["value"] - 1)
                self.corrections["repeat_difference"] = relative
                ok = ok and relative <= (0.04 if i == 1 else 0.03)
            self.corrections["repeat_distance_um"] = dist
            if ok:
                row["result"] = check
                row["repeat"] = "agrees"
            else:
                row["result"] = dict(
                    accepted=False, reason="Two independent exposures disagree"
                )
                row["repeat"] = "disagrees"
        else:
            row["repeat"] = "not reproduced"
            row["result"] = dict(
                accepted=False,
                reason="Confirmation did not reproduce the first detection",
            )
        if i == 7 and not check.get("accepted"):
            hint = detector.gap_profile.residual(fresh["gray"], fresh["pixel_um"])
            if hint is None:
                hint = detector.dark_core(fresh["gray"], fresh["pixel_um"], hint=True)
            if hint is not None:
                site = (*v7.centered(fresh, *hint), 7.0)
                if v7.in_bounds(*site) and math.dist(site[:2], (x, y)) <= 1.85:
                    self.cache.clear()
                    extra, _ = self.scan(task, site)
                    t = perf_counter()
                    again = detector.detect(extra["gray"], extra["pixel_um"], task)
                    row["steps"].append(
                        dict(
                            frame=extra["id"],
                            action="Recenter a profile hint and require a compact core",
                            reused=False,
                            check=again,
                            timing={"verify": perf_counter() - t},
                        )
                    )
                    if again.get("accepted"):
                        again["stage_um"] = v7.centered(extra, again["x"], again["y"])
                        self.corrections["repeat_distance_um"] = math.dist(
                            (x, y), again["stage_um"]
                        )
                        if self.corrections["repeat_distance_um"] <= 0.45:
                            row["result"] = again
                            row["repeat"] = "agrees after recentering"
                        else:
                            check = again
                            dist = self.corrections["repeat_distance_um"]
                            row["repeat"] = "disagrees"
                            row["result"] = dict(
                                accepted=False,
                                reason="Displaced gap particle. Await fixed-optics validation.",
                            )
        if (
            i in (3, 4, 5, 6, 7)
            and row["repeat"] == "disagrees"
            and dist <= (8.0 if i in (5, 6) else 2.0)
        ):
            # A change in lens current or coil can translate the apparent center.
            # Reacquire the recentered field at unchanged corrected settings.
            xx, yy = check["stage_um"]
            w = fresh["hfw_um"]
            if v7.in_bounds(xx, yy, w):
                self.cache.clear()
                last, _ = self.scan(task, (xx, yy, w))
                started = perf_counter()
                still = v7.validate(
                    detector.detect(last["gray"], last["pixel_um"], task), task
                )
                row["steps"].append(
                    dict(
                        frame=last["id"],
                        action="Repeat under fixed optics after a position shift",
                        reused=False,
                        check=still,
                        timing={"verify": perf_counter() - started},
                    )
                )
                if still.get("accepted"):
                    still["stage_um"] = v7.centered(last, still["x"], still["y"])
                    shift = math.dist((xx, yy), still["stage_um"])
                    self.corrections["fixed_optics_distance_um"] = shift
                    reliable = shift <= (0.45 if i == 7 else 0.6 if i < 5 else 3.0)
                    if i == 6:
                        rel = abs(still["value"] / check["value"] - 1)
                        self.corrections["fixed_optics_relative"] = rel
                        reliable = reliable and rel <= 0.03
                    if reliable:
                        row["result"] = still
                        row["repeat"] = "agrees with fixed optics only"
        if old is not None:
            self.camera.settings = old

"""Coat prelude: coat the sample once at the start of a run, so that it does not charge.

Adapted from Jie Fan's `jie_practice_agent/prep.py` (branch jie-hackathon3-practice-agent 088844a), which builds on
Mengkun Tian's charging and coat findings (main 2354631). Jie's live practice finding: on the bare chip the scan leaves
a print of the wires that does not blur with focus, so focus and stigmator scans follow the print; a 20 nm carbon coat
removes it (vent, coat, pump, beam on). Coating is locked in cone-angle; this prelude is only used where the hunt's
live_params "flags" ask for it.
"""
from __future__ import annotations

from typing import Any, Callable

MATERIAL = "c"
_VENTED = ("vented",)
_PUMPED = ("vac", "ready", "pumped")


def _ro(sess: Any) -> dict:
    return dict(sess.readouts() or {})


def _until(sess: Any, ok: Callable[[dict], bool], first: float, limit: float) -> tuple[bool, dict]:
    """Wait `first` seconds, then in 0.5 s steps, until ok(readouts) or `limit` seconds."""
    sess.wait(first)
    t, ro = first, _ro(sess)
    while not ok(ro) and t < limit:
        sess.wait(0.5)
        t, ro = t + 0.5, _ro(sess)
    return ok(ro), ro


def _act(sess: Any, name: str, ok: Callable[[dict], bool]) -> None:
    """Press once; after a refused or lost reply the readouts decide, and it is pressed at most once more."""
    for last in (False, True):
        try:
            sess.act(name)
            return
        except Exception:  # noqa: BLE001
            if ok(_ro(sess)):
                return
            if last:
                raise


def coat(sess: Any, material: str = MATERIAL) -> dict:
    """Returns dict(ok, coat, why, charging). Whatever happens, the chamber is pumped and the beam is on at the end,
    or it raises (the run cannot go on without a beam)."""
    ro = _ro(sess)
    if ro.get("coat") not in (None, "none"):
        return dict(ok=True, coat=ro.get("coat"), why="was coated", charging=ro.get("charging"))
    vented = lambda r: r.get("vacuum") in _VENTED  # noqa: E731
    pumped = lambda r: r.get("vacuum") in _PUMPED  # noqa: E731
    beam_on = lambda r: r.get("beam") is not False and float(r.get("beamLevel", 1) or 0) >= 0.99  # noqa: E731
    why = None
    try:
        _act(sess, "vent", vented)
        if not _until(sess, vented, 3.0, 60.0)[0]:
            why = "the chamber did not vent"
        else:
            sess.set(coat=material)
            done, _ = _until(sess, lambda r: r.get("coat") == material, 0.2, 10.0)
            why = None if done else "the coat was refused"
    except Exception as exc:  # noqa: BLE001  (restore the microscope below in any case)
        why = f"{type(exc).__name__}: {exc}"[:200]
    if not pumped(_ro(sess)):
        _act(sess, "pump", pumped)
        if not _until(sess, pumped, 7.0, 120.0)[0]:
            raise RuntimeError("the chamber did not pump down")
    if not beam_on(_ro(sess)):
        _act(sess, "beamOn", lambda r: r.get("beam") is True)
        if not _until(sess, beam_on, 0.5, 30.0)[0]:
            raise RuntimeError("the beam did not come back")
    sess.wait(1.0)
    ro = _ro(sess)
    return dict(ok=ro.get("coat") == material, coat=ro.get("coat"), why=why, charging=ro.get("charging"))

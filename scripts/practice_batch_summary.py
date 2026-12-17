"""Summarise the practice batch (scripts/practice_batch.sh): one row per practice problem.

Reads outputs/practice/<challenge>/column_<tag>/result.json and prints a markdown table plus the
events worth reading (gun rewrites, streak gate, remedy retry, remedy check, errors).

    PYTHONPATH=src python scripts/practice_batch_summary.py [--tag batch] [--csv out.csv]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "practice"
EVENT_STEPS = ("charging_guard", "coat", "low_vacuum", "remedy_check", "remedy_retry", "streak_gate",
               "find_structure", "gun_watchdog", "align_gun")


def last_checkpoint(r: dict) -> dict:
    cps = r.get("checkpoints") or []
    return cps[-1] if cps else {}


def align_cell(a: dict | None) -> str:
    if not a:
        return "not run"
    moved = a.get("moved_um") or [0, 0]
    far = (moved[0] ** 2 + moved[1] ** 2) ** 0.5
    s = f"{a.get('status')} ({a.get('stigmation')}), {a.get('frames')} fr, {a.get('wall_s')} s"
    if far > 1:
        s += f", moved {far:.0f} um"
    if a.get("error"):
        s += f", error {a['error'][:60]}"
    return s


def events(a: dict | None) -> list[str]:
    out = []
    for p in (a or {}).get("prep") or []:
        step = p.get("step")
        if step not in EVENT_STEPS:
            continue
        if step == "align_gun" and p.get("skipped"):
            continue
        keep = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in p.items()
                if k in ("decision", "charging", "high_clip", "line_rows", "streaks", "spoiled", "remedy", "worked",
                         "streaks_after", "first_status", "where", "streaky", "T0", "T", "writes", "found", "moved_um")}
        out.append(f"{step} {keep}")
    return out


def summarise(tag: str) -> list[dict]:
    rows = []
    for d in sorted(OUT.glob(f"try-hunt-*/column_{tag}")):
        f = d / "result.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text(encoding="utf-8"))
        cp = last_checkpoint(r)
        before = r.get("before") or {}
        stage = before.get("stage") or {}
        rows.append({
            "challenge": r.get("challenge"),
            "specimen": r.get("specimen"),
            "answer": r.get("answer"),
            "brief": (r.get("brief") or "")[:200],
            "locked_coat": "coat" in (r.get("locked") or []),
            "T0": before.get("gunTransmission"),
            "gun_T": r.get("gun_T"),
            "gun_events": len(r.get("gun_events") or []),
            "tilt_deg": round(math.degrees(stage["tilt"]), 1) if "tilt" in stage else None,  # read-out is in rad
            "rot_deg": round(math.degrees(stage["rot"]), 1) if "rot" in stage else None,
            "align_2000": align_cell(r.get("align_2000")),
            "align_10000": align_cell(r.get("align_10000")),
            "verify_focus_um": (r.get("verify_10000") or {}).get("best_focus_offset_um"),
            "verify_focus_gain": (r.get("verify_10000") or {}).get("focus_gain"),
            "verify_stig_gain": (r.get("verify_10000") or {}).get("stig_gain"),
            "time_used": cp.get("time_used"),
            "actions_used": cp.get("actions_used"),
            "error": r.get("error"),
            "give_up": "ok" if r.get("give_up") is not None else r.get("give_up_error"),
            "submitted": r.get("submitted"),
            "events_2000": events(r.get("align_2000")),
            "events_10000": events(r.get("align_10000")),
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="batch")
    ap.add_argument("--csv")
    args = ap.parse_args()
    rows = summarise(args.tag)
    cols = ["challenge", "specimen", "T0", "gun_T", "gun_events", "align_2000", "align_10000", "verify_focus_um",
            "time_used", "actions_used", "give_up", "submitted"]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        cells = [f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in cols]
        print("| " + " | ".join(cells) + " |")
    for r in rows:
        print(f"\n## {r['challenge']} ({r['specimen']}, answer {r['answer']}, coat locked {r['locked_coat']}, "
              f"tilt {r['tilt_deg']}, rot {r['rot_deg']})")
        print("brief:", r["brief"])
        if r["error"]:
            print("ERROR:", r["error"])
        for k in ("events_2000", "events_10000"):
            for e in r[k]:
                print(f"  {k[7:]}x: {e}")
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=[c for c in rows[0] if not c.startswith("events")] if rows else [])
            w.writeheader()
            for r in rows:
                w.writerow({k: v for k, v in r.items() if not k.startswith("events")})


if __name__ == "__main__":
    main()

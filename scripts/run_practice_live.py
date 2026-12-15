"""Safe live runner strictly restricted to the 9 Practice challenges (`try-hunt-*`).

HARD SAFETY GUARD: Refuses to start or submit to any scored challenge (`hunt-*`).
Reads credentials from environment variables `SEMTWIN_URL`, `SEMTWIN_KEY`, and
optional `GEMINI_API_KEY` (never stores keys in code or output artifacts).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from sem_defect_hunt import ColumnCalibrator, DefectHuntAgent, GeminiSEMVerifier, HuntConfig  # noqa: E402
from sem_defect_hunt.session_utils import RetryingSession, call_with_503_retry  # noqa: E402

PRACTICE_PREFIX = "try-hunt-"


def assert_is_practice(challenge: dict) -> None:
    """Strictly verify a challenge is an unscored practice task."""
    cid = str(challenge.get("id", ""))
    title = str(challenge.get("title", ""))
    if not cid.startswith(PRACTICE_PREFIX) or not title.startswith("Practice"):
        raise RuntimeError(
            f"SAFETY ABORT: Refusing non-practice challenge '{cid}' ({title}). "
            "Only 'try-hunt-*' practice challenges are permitted."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DefectHuntAgent safely on the 9 practice tasks.")
    parser.add_argument("--url", default=os.environ.get("SEMTWIN_URL", "https://virtual-sem-hackathon.bracara-photonics.com"))
    parser.add_argument("--key", default=os.environ.get("SEMTWIN_KEY", ""))
    parser.add_argument("--gemini-key", default=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "")
    parser.add_argument("--ids", nargs="*", default=None, help="Optional subset of try-hunt-* IDs.")
    parser.add_argument("--restart-completed", action="store_true", help="Restart finished practice runs first.")
    args = parser.parse_args()

    if not args.key:
        raise SystemExit("SEMTWIN_KEY is required (set env var SEMTWIN_KEY or pass --key).")

    from semtwin import Client, TwinError

    client = Client(args.url, args.key)
    vlm = GeminiSEMVerifier(api_key=args.gemini_key or None)
    print(f"Operator: {client.me()['operator']} | Team: {client.me()['team']} | Gemini active: {vlm.available}", flush=True)

    challenges = [ch for ch in client.challenges() if ch.get("id", "").startswith(PRACTICE_PREFIX)]
    if args.ids:
        wanted = set(args.ids)
        challenges = [ch for ch in challenges if ch["id"] in wanted]

    for ch in challenges:
        assert_is_practice(ch)

    agent = DefectHuntAgent(
        config=HuntConfig(
            coarse_mag=450.0,
            mid_mag=2000.0,
            coarse_res="512x384",
            coarse_dwell_s=1.0e-6,
            verify_mag=4200.0,
            verify_res="512x384",
            verify_dwell_s=1.5e-6,
            top_k_candidates=3,
            max_search_tiles=28,
            high_mag_focus=True,
            use_overview_roi=True,
            pre_align=False,
        ),
        vlm_verifier=vlm,
        calibrator=ColumnCalibrator(
            focus_span_m=0.12e-3,
            stig_span=0.08,
            focus_points=5,
            stig_points=3,
        ),
    )

    # Ensure no leftover open practice session stays active from prior interrupted runs
    for open_s in call_with_503_retry(client.sessions):
        if open_s.challenge and str(open_s.challenge).startswith(PRACTICE_PREFIX):
            try:
                call_with_503_retry(open_s.give_up)
            except Exception:
                pass
        elif open_s.challenge is None:
            try:
                open_s.close()
            except Exception:
                pass

    out_dir = REPO_ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / "live_practice_report.json"

    existing_by_id: dict[str, dict] = {}
    if out_file.exists():
        try:
            prev = json.loads(out_file.read_text(encoding="utf-8"))
            for item in prev.get("results", []):
                if isinstance(item, dict) and "id" in item:
                    existing_by_id[str(item["id"])] = item
        except Exception:
            pass

    results = []
    for idx, ch in enumerate(challenges, start=1):
        cid = ch["id"]
        assert_is_practice(ch)
        full_meta = call_with_503_retry(lambda: client.challenge(cid))
        assert_is_practice(full_meta)

        t0 = time.perf_counter()
        print(f"\n[{idx}/{len(challenges)}] Starting {cid} ({full_meta['specimen']}, {full_meta['answer']})...", flush=True)
        session = None
        try:
            if args.restart_completed or ch.get("status") not in ("available", "open"):
                try:
                    call_with_503_retry(lambda: client.request("POST", f"/v1/challenges/{cid}/restart"), max_attempts=2)
                except Exception:
                    pass
            try:
                raw_session = call_with_503_retry(lambda: client.start(cid))
            except TwinError as start_exc:
                if start_exc.status in (400, 409):
                    call_with_503_retry(lambda: client.request("POST", f"/v1/challenges/{cid}/restart"), max_attempts=2)
                    raw_session = call_with_503_retry(lambda: client.start(cid))
                else:
                    raise
            session = RetryingSession(raw_session)
            res = agent.run_task(session, full_meta)
            resp = res.submission_response or {}
            try:
                ro_end = session.readouts()
                st_end = session.state()
            except TwinError as post_exc:
                # Live server deletes/closes the session immediately when submit() solves or exhausts attempts.
                if post_exc.status != 404:
                    raise
                ro_end = dict(session.last_readouts)
                st_end = {"controls": dict(session.last_controls)}
            if not bool(resp.get("correct", False)):
                try:
                    session.give_up()
                except Exception:
                    pass
            rec = {
                "id": cid,
                "specimen": full_meta.get("specimen"),
                "answer_mode": res.answer_mode,
                "submitted": res.submitted,
                "correct": bool(resp.get("correct", False)),
                "reason": resp.get("reason", "not_submitted"),
                "score": resp.get("score", 0.0),
                "attempts_left": resp.get("attempts_left"),
                "status": resp.get("status"),
                "sim_t_s": round(float(ro_end.get("t", 0.0)), 2),
                "wall_s": round(time.perf_counter() - t0, 2),
                "tiles_scanned": res.tiles_scanned,
                "used_gemini": res.used_gemini,
                "stage_x_um": round(res.stage_x_m * 1e6, 2),
                "stage_y_um": round(res.stage_y_m * 1e6, 2),
                "measured_value": res.measured_value,
                "touch_alarm": bool(ro_end.get("touchAlarm", False)),
                "charging": bool(ro_end.get("charging", False)),
                "controls_end": {
                    k: st_end.get("controls", {}).get(k)
                    for k in ("mag", "focus", "hv", "detector", "lowVac", "tilt")
                },
            }
        except TwinError as exc:
            if session is not None:
                try:
                    session.give_up()
                except Exception:
                    pass
            rec = {
                "id": cid,
                "specimen": full_meta.get("specimen"),
                "submitted": False,
                "correct": False,
                "reason": f"TwinError({exc.status}): {exc.detail}",
                "wall_s": round(time.perf_counter() - t0, 2),
            }
        print(
            f"  -> correct={rec.get('correct')} reason={rec.get('reason')} "
            f"sim_t={rec.get('sim_t_s')}s wall={rec.get('wall_s')}s gemini={rec.get('used_gemini')}",
            flush=True,
        )
        results.append(rec)
        existing_by_id[cid] = rec
        out_file.write_text(
            json.dumps({"gemini_active": vlm.available, "results": list(existing_by_id.values())}, indent=2),
            encoding="utf-8",
        )

    n_ok = sum(1 for r in results if r.get("correct"))
    print(f"\n=== SUMMARY: {n_ok}/{len(results)} practice challenges passed (saved to {out_file}) ===", flush=True)


if __name__ == "__main__":
    main()

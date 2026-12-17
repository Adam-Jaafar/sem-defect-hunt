"""Entry script wiring the modular center-out SEM Defect Hunt pipeline.

SAFETY DEFAULT:
- `--mode sandbox` (default) opens an unlimited, unscored sandbox session (`client.session(...)`).
- `--mode practice` strictly restricts runs to unscored `try-hunt-*` practice challenges via
  `assert_is_practice`. Never starts or submits any scored competition (`hunt-*`) task.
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

from sem_defect_hunt.center_out_agent import CenterOutAgent, CenterOutConfig  # noqa: E402
from sem_defect_hunt.center_out_search import CenterOutExplorer  # noqa: E402
from sem_defect_hunt.center_roi_alignment import CenterROICalibrator  # noqa: E402
from sem_defect_hunt.detection_void import VoidAndDefectDetector  # noqa: E402
from sem_defect_hunt.session_utils import RetryingSession, call_with_503_retry  # noqa: E402
from sem_defect_hunt.vlm_gemini import GeminiSEMVerifier  # noqa: E402

PRACTICE_PREFIX = "try-hunt-"


def assert_is_practice(challenge: dict) -> None:
    """Strictly verify a challenge is an unscored practice task."""
    cid = str(challenge.get("id", ""))
    title = str(challenge.get("title", ""))
    if not cid.startswith("try-") or not cid.startswith(PRACTICE_PREFIX) or not title.startswith("Practice"):
        raise RuntimeError(
            f"SAFETY ABORT: Refusing non-practice challenge '{cid}' ({title}). "
            "Only 'try-hunt-*' practice challenges are permitted."
        )


class SafeSubmitSession:
    """Session proxy that permits `submit()` ONLY for `try-*` IDs when `allow_submit=True`."""

    def __init__(self, inner: RetryingSession, challenge_id: str, allow_submit: bool = False) -> None:
        self._inner = inner
        self._challenge_id = str(challenge_id)
        self._allow_submit = bool(allow_submit)

    def __getattr__(self, name: str):
        return getattr(self._inner, name)

    def acquire(self, *args, **kwargs):
        return self._inner.acquire(*args, **kwargs)

    def set(self, **values):
        return self._inner.set(**values)

    def wait(self, seconds: float):
        return self._inner.wait(seconds)

    def readouts(self):
        return self._inner.readouts()

    def state(self):
        return self._inner.state()

    def get(self):
        return self._inner.get()

    def schema(self):
        return self._inner.schema()

    def act(self, name: str):
        return self._inner.act(name)

    def give_up(self):
        return self._inner.give_up()

    def submit(self, **kwargs):
        if not self._allow_submit:
            return {"dry_run": True, "submitted": False, "correct": False, "reason": "dry_run_no_allow_submit", **kwargs}
        if not self._challenge_id.startswith("try-"):
            raise RuntimeError(f"SAFETY ABORT: Refusing submit() for non-practice challenge '{self._challenge_id}'.")
        return self._inner.submit(**kwargs)


def build_agent(vlm: GeminiSEMVerifier) -> CenterOutAgent:
    """Construct `CenterOutAgent` wired with standalone Option B components."""
    return CenterOutAgent(
        config=CenterOutConfig(
            coarse_mag=350.0,
            mid_mag=2000.0,
            coarse_res="512x384",
            coarse_dwell_s=0.6e-6,
            verify_mag=4200.0,
            verify_res="512x384",
            verify_dwell_s=1.2e-6,
            top_k_candidates=3,
            max_search_tiles=28,
            high_mag_focus=True,
            use_overview_roi=True,
            pre_align=False,
            early_stop=True,
            early_stop_snr=6.2,
            early_stop_min_score=15.0,
            early_stop_min_tiles=2,
            settle_frames=1.50,
            settle_margin_s=0.25,
        ),
        calibrator=CenterROICalibrator(
            focus_span_m=0.12e-3,
            stig_span=0.08,
            focus_points=5,
            stig_points=3,
        ),
        explorer=CenterOutExplorer(overlap=0.25),
        detector=VoidAndDefectDetector(),
        vlm_verifier=vlm,
    )


def _run_sandbox(client: object, agent: CenterOutAgent, specimen: str, seed: int, brief: str) -> None:
    raw_session = call_with_503_retry(lambda: client.session(specimen, seed=seed))  # type: ignore[attr-defined]
    retrying = RetryingSession(
        raw_session,
        settle_frames=agent.config.settle_frames,
        settle_margin_s=agent.config.settle_margin_s,
    )
    session = SafeSubmitSession(retrying, challenge_id="sandbox", allow_submit=False)
    try:
        res = agent.run_locate_task(session, brief=brief)
        print(
            f"Sandbox ({specimen}, seed={seed}): stage=({res.stage_x_m * 1e6:.2f}, {res.stage_y_m * 1e6:.2f}) um "
            f"tiles={res.tiles_scanned}",
            flush=True,
        )
    finally:
        try:
            raw_session.close()
        except Exception:
            pass


def _run_practice(
    client: object,
    agent: CenterOutAgent,
    vlm: GeminiSEMVerifier,
    ids: list[str] | None,
    restart_completed: bool,
    allow_submit: bool = False,
) -> None:
    from semtwin import TwinError

    challenges = [ch for ch in client.challenges() if ch.get("id", "").startswith(PRACTICE_PREFIX)]  # type: ignore[attr-defined]
    if ids:
        wanted = set(ids)
        challenges = [ch for ch in challenges if ch["id"] in wanted]

    for ch in challenges:
        assert_is_practice(ch)

    for open_s in call_with_503_retry(client.sessions):  # type: ignore[attr-defined]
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
        full_meta = call_with_503_retry(lambda: client.challenge(cid))  # type: ignore[attr-defined]
        assert_is_practice(full_meta)

        t0 = time.perf_counter()
        print(f"\n[{idx}/{len(challenges)}] Starting {cid} ({full_meta['specimen']}, {full_meta['answer']})...", flush=True)
        session = None
        try:
            if restart_completed or ch.get("status") not in ("available", "open"):
                try:
                    call_with_503_retry(lambda: client.request("POST", f"/v1/challenges/{cid}/restart"), max_attempts=2)  # type: ignore[attr-defined]
                except Exception:
                    pass
            try:
                raw_session = call_with_503_retry(lambda: client.start(cid))  # type: ignore[attr-defined]
            except TwinError as start_exc:
                if start_exc.status in (400, 409):
                    call_with_503_retry(lambda: client.request("POST", f"/v1/challenges/{cid}/restart"), max_attempts=2)  # type: ignore[attr-defined]
                    raw_session = call_with_503_retry(lambda: client.start(cid))  # type: ignore[attr-defined]
                else:
                    raise
            retrying = RetryingSession(
                raw_session,
                settle_frames=agent.config.settle_frames,
                settle_margin_s=agent.config.settle_margin_s,
            )
            session = SafeSubmitSession(retrying, challenge_id=cid, allow_submit=allow_submit)
            res = agent.run_task(session, full_meta)
            resp = res.submission_response or {}
            try:
                ro_end = retrying.readouts()
                st_end = retrying.state()
            except TwinError as post_exc:
                if post_exc.status != 404:
                    raise
                ro_end = dict(retrying.last_readouts)
                st_end = {"controls": dict(retrying.last_controls)}
            if not bool(resp.get("correct", False)):
                try:
                    retrying.give_up()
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the modular center-out SEM pipeline (sandbox-only by default).")
    parser.add_argument("--url", default=os.environ.get("SEMTWIN_URL", "https://virtual-sem-hackathon.bracara-photonics.com"))
    parser.add_argument("--key", default=os.environ.get("SEMTWIN_KEY", ""))
    parser.add_argument("--gemini-key", default=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "")
    parser.add_argument("--mode", choices=("sandbox", "practice"), default="sandbox", help="Default sandbox; practice restricts strictly to try-hunt-* tasks.")
    parser.add_argument("--specimen", default="metalens", help="Specimen name for sandbox mode.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed for sandbox mode.")
    parser.add_argument("--brief", default="Find the defect", help="Task brief for sandbox mode.")
    parser.add_argument("--ids", nargs="*", default=None, help="Optional subset of try-hunt-* IDs in practice mode.")
    parser.add_argument("--restart-completed", action="store_true", help="Restart finished practice runs first.")
    parser.add_argument(
        "--allow-submit",
        action="store_true",
        help="Explicitly allow submit() calls (only permitted when challenge ID starts with 'try-').",
    )
    args = parser.parse_args()

    if not args.key:
        raise SystemExit("SEMTWIN_KEY is required (set env var SEMTWIN_KEY or pass --key).")

    from semtwin import Client

    client = Client(args.url, args.key)
    vlm = GeminiSEMVerifier(api_key=args.gemini_key or None)
    print(f"Operator: {client.me()['operator']} | Team: {client.me()['team']} | Mode: {args.mode} | Gemini active: {vlm.available}", flush=True)
    agent = build_agent(vlm)

    if args.mode == "sandbox":
        _run_sandbox(client, agent, specimen=args.specimen, seed=args.seed, brief=args.brief)
    else:
        _run_practice(
            client,
            agent,
            vlm=vlm,
            ids=args.ids,
            restart_completed=args.restart_completed,
            allow_submit=args.allow_submit,
        )


if __name__ == "__main__":
    main()

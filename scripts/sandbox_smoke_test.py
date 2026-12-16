"""Connect to the virtual SEM and run a read-only smoke test in an unscored sandbox session.

Uses SandboxClient, which blocks every challenge request, submit and give-up.
The test opens one sandbox session, reads the schema and state, acquires one frame
with the default settings (no control is changed), saves the outputs and closes the session.

    python scripts/sandbox_smoke_test.py [--specimen KEY] [--seed N]

Writes outputs/sandbox/{info,me,schema,state}.json and first_frame.png (git-ignored).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from semtwin import Client, TwinError, view8  # noqa: E402

from sem_defect_hunt.sandbox import SandboxClient, load_credentials  # noqa: E402

OUT = ROOT / "outputs" / "sandbox"


def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--specimen")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    url, _ = load_credentials()
    info = Client.info(url)
    save("info.json", info)
    print(f"server: {info.get('name')} {info.get('version')} | registration: {info.get('registration')}")
    print("sandbox:", info.get("sandbox"))
    print("limits:", info.get("limits"))

    with SandboxClient() as client:
        me = client.me()
        save("me.json", me)
        print("me:", me)
        if client.scored_run_open():
            print("NOTE: a scored run is open for this operator. It is not touched by this script.")
        print("open sandbox sessions before:", len(client.sandbox_sessions()))

        try:
            s = client.session(args.specimen, args.seed)
        except TwinError as err:
            if err.status == 429:
                print(f"\nCannot open a sandbox: {err.detail}")
                print("Open scored runs count against the per-operator session limit. This script does not touch")
                print("them. Finish or close them in the SEM viewer, or run with another operator's key.")
                return
            raise
        print("opened sandbox session", s.id, "clock", s.clock)
        try:
            schema = s.schema()
            save("schema.json", schema)
            print(f"\n{len(schema['controls'])} controls:")
            for c in schema["controls"]:
                rng = c.get("range") or c.get("options")
                print(f"  {c.get('key'):14s} {str(c.get('kind')):8s} {str(c.get('unit')):6s} "
                      f"value={c.get('value')!r:<24} range={rng}")
            print("actions:", schema.get("actions"))

            state = s.state()
            save("state.json", state)
            ro = state["readouts"]
            print("\nframeTime:", ro.get("frameTime"), "| mag:", ro.get("mag"), "| hfw:", ro.get("hfw"),
                  "| pixel:", ro.get("pixel"))

            img, ro2 = s.acquire()
            p = np.percentile(img, [1, 50, 99])
            print(f"\nframe: shape={img.shape} dtype={img.dtype} p1/p50/p99={p.round(0)} "
                  f"saturated={(img >= 65535).mean():.4f} zero={(img == 0).mean():.4f}")
            print("clock after acquire:", ro2.get("t", ro2.get("time")))
            Image.fromarray(view8(img)[0]).save(OUT / "first_frame.png")
            np.save(OUT / "first_frame.npy", img)
        finally:
            s.close()
            print("closed sandbox session", s.id)
    print("outputs in", OUT)


if __name__ == "__main__":
    main()

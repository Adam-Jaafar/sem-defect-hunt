"""OLIVIA: metrology.auto_measure(im, p) of olivia/metrology a9cd44e (eval_branches/olivia/metrology, read only):
segments the target nearest the frame centre, classifies its shape and returns its centre. It is a centring/measuring
step, not a search detector: run on the zoom/verify frames only (no survey use, no acceptance rule; found = it returned
a centre)."""
import sys

from det_common import HERE, MANIFEST, limit_threads, load16, run_all, to_stage

sys.path.insert(0, str(HERE.parent.parent / "eval_branches/olivia/metrology"))
import metrology as M  # noqa: E402


def olivia(f):
    if f["cat"] != "target":
        return None
    r = M.auto_measure(load16(f["file"]) / 65535.0, f["pix_um"] * 1e-6)
    u, v = r["centre_px"]
    return [dict(xy=to_stage(f, float(u), float(v)), score=1.0, found=True, kind=r["cls"])]


if __name__ == "__main__":
    limit_threads()
    run_all("olivia", olivia, int(sys.argv[1]) if len(sys.argv) > 1 else 16)

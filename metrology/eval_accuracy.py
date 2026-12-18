"""Reproducible offline accuracy evaluation of metrology.py against synthetic images with known truth.
Usage: python metrology/eval_accuracy.py [--n 5] [--seed 0]
Writes metrology/results/accuracy_eval.json and metrology/results/accuracy_eval.md. No SEM access.
"""
import argparse, json, os, sys, time, warnings
import numpy as np
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import metrology as M

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=5); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); np.random.seed(a.seed); t0 = time.time()
    base = []
    for k in ("disk", "square", "gap"):
        for r in M.evaluate(k, n=a.n): base.append({q: (float(v) if isinstance(v, (np.floating, float)) else v) for q, v in r.items()})
    ext = M.evaluate_extended(n=a.n, seed0=a.seed)
    # analytic round trip of the tilted-sidewall geometry (exact formulas; checks sign conventions)
    import math
    for alpha, h, t in ((0.60, 6e-7, 0.35), (0.80, 2e-6, 0.52), (0.10, 6e-7, 0.35), (0.05, 6e-7, 0.70)):
        wn = h * (math.sin(t) + math.tan(alpha) * math.cos(t)); wf = h * (math.tan(alpha) * math.cos(t) - math.sin(t))
        if wf > 0:
            est = M.sidewall_angle_tilted(wn, wf, t); hh = M.height_from_tilt(wn, wf, t)
            ext.append(dict(method="sidewall_angle_tilted + height_from_tilt (analytic)", quantity="alpha [rad]", tilt=t, true=alpha, mean=est,
                            bias_pct=100 * (est - alpha) / alpha, sd_pct=0.0, note=f"height {hh:.4g} m (true {h:.4g})"))
        else:
            est = M.sidewall_angle_near_wall(wn, h, t)
            ext.append(dict(method="sidewall_angle_near_wall (analytic, far wall hidden)", quantity="alpha [rad]", tilt=t, true=alpha, mean=est,
                            bias_pct=100 * (est - alpha) / alpha, sd_pct=0.0))
    out = dict(n_per_case=a.n, seed=a.seed, runtime_s=round(time.time() - t0, 1), original=base, extended=ext,
               conditions="1024x768, blur sigma 2.5 px, Gaussian noise 0.08 (contrast 0.4), 300 scan dashes, 4x supersampled truth, unless stated")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "results", "accuracy_eval.json"), "w"), indent=1)
    L = ["# Offline accuracy evaluation (synthetic, seeded)", "",
         f"Command: `python metrology/eval_accuracy.py --n {a.n} --seed {a.seed}`. {a.n} seeds per case; truth in pixels (p = 1).",
         "Default image: " + out["conditions"] + ".", "",
         "## Original methods (metrology.evaluate)", "", "| kind | true px | mean | bias % | sd % |", "|---|---|---|---|---|"]
    for r in base: L.append(f"| {r['kind']} | {r['true_px']} | {r['mean']:.2f} | {r['bias_pct']:+.2f} | {r['sd_pct']:.2f} |")
    L += ["", "## Extended methods (metrology.evaluate_extended)", "", "| method | quantity | case | true | mean | bias % | sd % |", "|---|---|---|---|---|---|---|"]
    for r in ext:
        case = ", ".join(f"{k}={r[k]}" for k in ("a", "b", "length", "width", "tilt", "blur", "noise") if k in r)
        L.append(f"| {r['method']} | {r['quantity']} | {case} | {r['true']:.4g} | {r['mean']:.4g} | {r['bias_pct']:+.2f} | {r['sd_pct']:.2f} |")
    open(os.path.join(HERE, "results", "accuracy_eval.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))

if __name__ == "__main__": main()

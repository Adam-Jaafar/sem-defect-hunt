# Copied from Jie Fan, branch jie-hackathon3-practice-agent 90eb904, jie_practice_agent/lab/recog/cone_review.py (17 Dec, v2: angles above
# 10 degrees, network C as an evidence check). Changed: imports cone_net_onnx (module name only).
"""Evidence checks for network C. Angles in radians except where explicitly named."""
import math

import numpy as np


def wide_estimate(values, width_nm, pitch, samples, p, log, seconds, estimate=None):
    """A practice hypothesis outside the trained range, never a verified measurement."""
    if not math.isfinite(pitch) or pitch <= 0:
        return None
    raw = np.degrees(values)
    median = float(np.median(raw)) if len(raw) else math.nan
    width_deg = .1785 * width_nm - .2752
    if not (10 < median < 90 and 0 < width_deg < 90 and abs(median / width_deg - 1) <= .15):
        return None
    support = np.count_nonzero((raw > 10) & (np.abs(raw / median - 1) <= .10))
    if support < 2 or support <= len(raw) / 2:
        return None
    result = math.radians((median + width_deg) / 2)
    record = dict(wide_estimate=True, sure=False, formula_deg=median, width_deg=width_deg,
                  support=int(support), estimate_rad=result)
    log.append(record)
    # Network C is outside its training range here. Its reading is diagnostic only.
    if p.get('angle_net') and seconds >= 30:
        try:
            frames = [im for im, w, period in samples[-12:]
                      if im.shape == (768, 1024) and im.dtype == np.uint8 and math.isfinite(w) and w > 0
                      and abs(period / pitch - 1) <= .15]
            if len(frames) >= 6:
                if estimate is None:
                    from .cone_net_onnx import estimate
                v, _, _, _ = estimate(str(p['angle_net']), frames)
                record['network_deg'] = math.degrees(v) if math.isfinite(v) else None
        except Exception as e:
            record['network_error'] = type(e).__name__
    return result


def predict_if_sharp(formula, samples, p, log, estimate=None):
    """Only a supported angle may replace the formula. No exception can turn an abstention into an answer."""
    path = p.get('angle_net')
    lo, hi = map(math.radians, map(float, p['clip_deg'].split(',')))
    if formula is None or not math.isfinite(formula) or not lo <= formula <= hi:
        return None
    if not path:
        return formula
    window = samples[-12:]
    valid = [(img, pitch) for img, width, pitch in window
             if img.shape == (768, 1024) and img.dtype == np.uint8 and 0 < width <= p['w_max_nm'] * 1e-9
             and math.isfinite(pitch) and pitch > 0]
    median = float(np.median([pitch for _, pitch in valid])) if valid else 0.
    frames = [img for img, pitch in valid if abs(pitch / median - 1) <= .15]
    if len(frames) < 6:
        log.append(dict(network='too few sharp frames', eligible=len(frames)))
        return formula
    try:
        if estimate is None:
            from .cone_net_onnx import estimate
        v, sigma, n, spread = estimate(str(path), frames)
        # A 4-degree pillar can read slightly low. Keep the raw network angle.
        steady = (math.isfinite(v) and math.radians(3.6) <= v <= hi and math.isfinite(sigma)
                  and sigma <= -1.5 and 6 <= n <= min(8, len(frames)) and 0 <= spread <= .10)
        agree = steady and abs(formula / v - 1) <= .10
        log.append(dict(network='accepted' if agree else 'formula fallback' if not steady else 'disagreement',
                        formula_rad=formula, angle_rad=float(v) if math.isfinite(v) else None,
                        mean_log_sigma=float(sigma) if math.isfinite(sigma) else None,
                        spread=float(spread) if math.isfinite(spread) else None,n=int(n)))
        if steady and not agree:
            log[-1].update(sure=False, estimate_rad=float(v))
        return float(v) if steady else formula
    except Exception as e:
        log.append(dict(network='unavailable', error=type(e).__name__))
        return formula

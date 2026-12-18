"""Private experiments based on nj/integration-v1 (0323177), no network access."""
import math
from types import SimpleNamespace
import numpy as np
from scipy import ndimage as ndi


def short_peaks(frame, pixel, diameter, threshold, reference):
    """Yilong's row-centred DoG in physical units. Only a proposal, never a verdict."""
    scale = diameter / pixel
    if not 2 <= scale < min(frame.shape) / 4 or threshold <= 0:
        return []
    a = frame.astype(np.float32, copy=True)
    if not np.isfinite(a).all():
        return []
    a[:2, :] = a[:, :2] = np.median(a)
    a -= np.median(a, axis=1, keepdims=True)
    sigma = max(1., .35 * scale)
    response = ndi.gaussian_filter(a, sigma) - ndi.gaussian_filter(a, 3 * sigma)
    response -= np.median(response)
    mad = 1.4826 * float(np.median(np.abs(response)))
    if mad <= 1e-9:
        return []
    z = response / mad
    h, w = z.shape
    border = max(1, int(.02 * w))
    peaks = (z > threshold) & (z == ndi.maximum_filter(z, int(2 * scale) | 1))
    peaks[:border] = peaks[-border:] = False
    peaks[:, :border] = peaks[:, -border:] = False
    yy, xx = np.where(peaks)
    out = []
    for j in np.argsort(-z[yy, xx])[:5]:
        u, v = int(xx[j]), int(yy[j])
        strength = float(z[v, u])
        out.append(SimpleNamespace(u=u, v=v, dx_m=((w-1)/2-u)*pixel, dy_m=((h-1)/2-v)*pixel,
                                   info=dict(snr=reference*strength/threshold, z=strength, by='blob')))
    return out


def clean_zoom(b, img, mag, pixel, ro):
    """Record evidence from ONE centred, large, sharp BSE particle, otherwise abstain."""
    import size
    if not b or not b.get('ok') or b.get('touches', True) or ro.get('charging') is not False:
        return None
    if (ro.get('detector') != 'bse' or not mag > 0 or not pixel > 0
            or not abs(ro.get('mag', 0)/mag - 1) < .002
            or not abs(ro.get('pixel', 0)/pixel - 1) < .02
            or not ro.get('gunTransmission', 0) >= .35
            or img.dtype != np.uint16 or not np.isfinite(img).all() or np.ptp(img) == 0):
        return None
    diameter = b['diameter']
    radius = .5 * diameter / pixel
    if not (6.5e-6 <= diameter <= 12e-6 and 18 <= radius < 120 and mag <= 1150
            and b.get('edge_ratio', 0) >= .70 and b.get('rays', 0) > .85
            and 0 <= b.get('spread', 1) < .03 and math.hypot(b['du'], b['dv']) < .25 * radius):
        return None
    if size.clipped(img / 65535., radius) >= size.LIMIT:
        return None
    stage = ro.get('stage') or {}
    if not all(math.isfinite(stage.get(k, math.nan)) for k in ('x','y')):
        return None
    return dict(mag=float(mag), value=float(diameter),
                x=float(stage['x'] - pixel*b['du']), y=float(stage['y'] - pixel*b['dv']))


def matching_zoom(a, b):
    """The two pictures must be consecutive zooms of one candidate."""
    return bool(a and b and b['mag'] >= 1.05 * a['mag']
                and abs(b['value']/a['value'] - 1) <= .015
                and math.hypot(a['x']-b['x'], a['y']-b['y']) <= .35e-6)

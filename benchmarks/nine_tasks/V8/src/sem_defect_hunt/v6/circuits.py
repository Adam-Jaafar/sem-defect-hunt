"""Image-only circuit and pad checks for level, unrotated ETD scans.

No nominal die coordinates, seed, frame IDs, specimen maps or labels are used.
Pixel indices denote centres. Scores rank proposed sites within a field. A bridge
in projection is evidence for review, never a test of electrical conductivity.
"""
import math
from dataclasses import dataclass

import cv2
import numpy as np

from ..v5.experts import Candidate

TASKS = ('cracked_pad', 'open_track', 'short_circuit', 'electrode_gap')


@dataclass(frozen=True)
class _Evidence:
    site: Candidate
    radius: float
    strong: bool


def _finding(x, y, score, why, radius, strong):
    if not strong:
        score = min(.45, score)
    site = Candidate(float(x), float(y), float(np.clip(score, 0, 1)), why)
    return _Evidence(site, float(radius), bool(strong))


def _runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[0, mask, 0]))
    return list(zip(edges[::2], edges[1::2]))


def _components(mask):
    return cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)[2][1:]


def _slot(a, p):
    """A pad slot needs two longitudinal lips around a dark, finite cut."""
    length = max(3, min(81, round(2.3/p)) | 1)
    reach = max(2, min(95, round(1.45/p)))
    kernel = np.ones((reach + 1, 1), np.uint8)
    for transposed in (False, True):
        u = a.T.copy() if transposed else a
        mean = cv2.blur(u, (length, 1))
        lower = cv2.dilate(mean, kernel, anchor=(0, 0))
        upper = cv2.dilate(mean, kernel, anchor=(0, reach))
        valley = np.minimum(lower, upper) - mean
        peak = float(valley.max())
        if peak < 12:
            continue
        for x, y, w, h, area in _components(valley > max(11, .48*peak)):
            x, y, w, h = map(int, (x, y, w, h))
            if (not 4 < w*p < 46 or w < max(5*h, 9) or h*p > 2.4 or area < .5*w*h
                    or min(y, u.shape[0]-y-h) < reach or min(x, u.shape[1]-x-w) < 1):
                continue
            left, right = x + w//8, x+w-w//8
            profile = u[y-reach:y+h+reach, left:right].mean(axis=1)
            top = profile[:reach].argmax()
            bottom = reach+h+profile[reach+h:].argmax()
            if bottom-top < 2 or (bottom-top)*p > 3.5:
                continue
            inside = profile[top+1:bottom]
            contrast = min(profile[top], profile[bottom])-np.median(inside)
            lip_y = y-reach + np.array([top,bottom])
            core_y = int(np.round(lip_y.mean()))
            support = np.mean(np.min(mean[lip_y, left:right], axis=0)
                              - mean[core_y, left:right] > .42*contrast)
            if support < .65 or contrast < 13:
                continue
            # A single dark line on a featureless pad lacks the two raised lips.
            shoulders = u[[y-reach, y+h+reach-1], left:right].mean(axis=1)
            lip_height = min(profile[[top, bottom]] - shoulders)
            score = .45*support + .35*min(1, contrast/45) + .2*min(1, w*p/12)
            cx, cy = x+(w-1)/2, lip_y.mean()
            if transposed:
                cx, cy = cy, cx
            yield _finding(cx, cy, score, 'finite pad slot between two raised lips',
                           .5*w, support >= .8 and lip_height >= 4 and contrast >= 17)


def _breaks(a, p):
    """Identify independent vertical wire segments with opposing end faces."""
    threshold, _ = cv2.threshold(a.astype(np.uint8), 0, 255, cv2.THRESH_OTSU)
    stripes = _components(a > threshold)
    usable = [(int(x),int(y),int(w),int(h)) for x,y,w,h,n in stripes
              if w >= 3 and .22 < w*p < 3.5 and h >= max(7, 1.5*w) and n > .72*w*h]
    for x, top, w, h in usable:
        y = top+h
        for u, bottom, width, height in usable:
            gap = bottom - y
            if (gap < 2 or not .07 < gap*p < 2.2 or abs(x-u) > .2*w
                    or abs(w-width) > .23*w):
                continue
            edge = max(1, w//10)
            lo, hi = max(x,u)+edge, min(x+w,u+width)-edge
            if hi-lo < 2:
                continue
            depth = max(3, round(.45*w))
            flanks = np.stack([a[y-depth:y,lo:hi].mean(0),
                               a[bottom:bottom+depth,lo:hi].mean(0)])
            dark = a[y:bottom, lo:hi].mean(0)
            diff = flanks.min(0) - dark
            coverage = np.mean(diff > 13)
            margin = np.median(diff)
            if coverage < .75 or margin < 14:
                continue
            # Reject full scan-row dropouts that interrupt multiple conductors.
            simultaneous = sum(abs((v+l)-y) <= max(2, .25*gap) for _,v,_,l in usable)
            if simultaneous > 1:
                continue
            side = min(x, a.shape[1]-x-w, max(2, w//5))
            if side < 1:
                continue
            bg = np.median(a[y:bottom, np.r_[x-side:x, x+w:x+w+side]])
            floor = abs(np.median(dark)-bg)/max(margin,1)
            score = .4*coverage + .35*min(1, margin/50) + .25*max(0,1-floor)
            yield _finding((lo+hi-1)/2, (y+bottom-1)/2, score,
                           'matched M4 end faces with a full-width interruption',
                           max(w,gap)/2, coverage >= .89 and margin >= 18 and floor < .42)


def _disk_tracks(a, p, bridge):
    """Find a compact raised particle, then test both flanks for wire support."""
    # The background varies with detector gain. The bright rim remains visible at
    # high quantiles while a stripe alone extends past the particle footprint.
    low, high = np.percentile(a[::2, ::2], [.7, 99.85])
    if high-low < 18:
        return
    for ratio in ((.91, .76, .57) if bridge else (.91, .76, .57, .40, .30)):
        threshold = low + ratio*(high-low)
        contours = cv2.findContours((a > threshold).astype(np.uint8),
                                    cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
        for c in contours:
            x,y,w,h = cv2.boundingRect(c)
            r = .25*(w+h)
            diameter = 2*r*p
            if min(w,h) < 5 or max(w,h) > 1.48*min(w,h):
                continue
            if not ((.42 < diameter < 4.0) if bridge else (.065 < diameter < 1.0)):
                continue
            if cv2.contourArea(c) < .48*w*h:
                continue
            cx, cy = x+(w-1)/2, y+(h-1)/2
            guard = max(2, int(.6*r))
            flank = max(6, int(1.5*r))
            if min(x, a.shape[1]-x-w) < guard+flank or min(y,a.shape[0]-y-h) < 4:
                continue
            left = a[:,x-guard-flank:x-guard]
            right = a[:,x+w+guard:x+w+guard+flank]
            profile = np.minimum(left.mean(1), right.mean(1))
            window = int(max(4*r, (1.8 if not bridge else 2.0)/p))
            lo, hi = max(0, round(cy)-window), min(len(profile), round(cy)+window+1)
            section = profile[lo:hi]
            base, ridge = np.percentile(section, [8,94])
            if ridge-base < 14:
                continue
            bands = [(i+lo,j+lo) for i,j in _runs(section > base+.5*(ridge-base)) if j-i >= 2]
            if len(bands) < 2:
                continue
            adjacent = [(i,j) for (_,i),(j,_) in zip(bands,bands[1:]) if i-1 <= cy <= j]
            if not adjacent:
                continue
            top, bottom = adjacent[0]
            if bridge:
                # The circular projection must intersect both neighbouring traces.
                if top-y < 0 or y+h-bottom < 0 or bottom-top < 2:
                    continue
                limit = (top-y >= 1 and y+h-bottom >= 1)
                why = 'particle outline intersects two adjacent M3 traces in projection'
            else:
                if top > y or bottom < y+h:
                    continue
                limit = min(y-top, bottom-y-h) >= 2
                why = 'submicrometre particle between two electrode fingers'
            yy,xx = np.ogrid[y:y+h,x:x+w]
            disk = (yy-cy)**2 + (xx-cx)**2 <= (.72*r)**2
            local = a[y:y+h, x:x+w]
            interior = np.median(local[disk])
            if bridge:
                excess = interior-base
            else:
                # The gap can lie on a brighter pedestal than the outer trough.
                # Require local relief over the flanks at the *same* scan rows.
                neighbors = np.hstack([left[y:y+h], right[y:y+h]])
                mid = np.median(neighbors)
                noise = max(1., 1.4826*np.median(np.abs(neighbors-mid)))
                excess = interior-mid
                if excess < 2.8*noise:
                    continue
            if excess < 17:
                continue
            score = (.30*min(w,h)/max(w,h) + .45*min(1,excess/60)
                     + .25*min(1, (ridge-base)/50))
            strong = limit and min(w,h) >= 7 and excess > 20
            yield _finding(cx,cy,score,why,r,strong)


def _search(gray, pixel_um, task):
    a = np.asarray(gray)
    if task not in TASKS:
        raise ValueError('Unrecognized circuit task')
    if not np.isfinite(pixel_um) or pixel_um <= 0:
        raise ValueError('pixel_um must be finite and positive')
    if a.ndim != 2 or a.dtype not in (np.uint8,np.uint16) or min(a.shape) < 8:
        raise ValueError('Expected uint8 or uint16 grayscale raster, at least 8x8')
    if a.dtype == np.uint16:
        a = (a >> 8).astype(np.uint8)
    a = cv2.GaussianBlur(a.astype(np.float32), (5,5), .7)
    if np.ptp(a) < 15:
        return []
    if task == 'cracked_pad':
        candidates = _slot(a, pixel_um)
    elif task == 'open_track':
        candidates = _breaks(a, pixel_um)
    else:
        candidates = _disk_tracks(a, pixel_um, task == 'short_circuit')
    result = []
    for z in sorted(candidates, key=lambda q: (q.strong, q.site.score), reverse=True):
        if not any(math.hypot(z.site.x-r.site.x, z.site.y-r.site.y) < max(3, r.radius*.6)
                   for r in result):
            result.append(z)
        if len(result) >= 16:
            break
    return sorted(result, key=lambda q: q.site.score, reverse=True)


def propose(gray, pixel_um, task) -> list[Candidate]:
    """Return ranked locations. Each must still pass verification on a detail."""
    return [z.site for z in _search(gray, pixel_um, task)]


def verify(gray, pixel_um, task, x, y) -> dict:
    """Recompute local evidence without switching to an unrelated candidate."""
    if not np.isfinite([x,y]).all():
        raise ValueError('Invalid coordinates')
    for z in _search(gray, pixel_um, task):
        q = z.site
        if math.hypot(x-q.x,y-q.y) <= max(3, .75*z.radius, .035*min(gray.shape)):
            return dict(accepted=z.strong, x=q.x, y=q.y, score=q.score,
                        reason=q.reason if z.strong else 'weak evidence for '+q.reason)
    return dict(accepted=False, x=float(x), y=float(y),
                reason='no local match to requested geometry')

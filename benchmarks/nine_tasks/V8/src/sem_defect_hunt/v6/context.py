"""Image-only, coarse structure routing for the digital-twin sandbox.

A suitability score is evidence for the kind of structure worth inspecting.
It cannot certify a defect, choose an answer, or establish that a field is clean.
"""
from pathlib import Path

import cv2
import numpy as np


CLASSES = ("particle", "pad", "tracks", "array", "electrodes")
TASK_CONTEXT = {
    "loose_particle": "particle",
    "particle_diameter": "particle",
    "cracked_pad": "pad",
    "open_track": "tracks",
    "short_circuit": "tracks",
    "missing_pillars": "array",
    "unetched_film": "array",
    "electrode_gap": "electrodes",
    "pillar_taper": "array",
}
WEIGHTS = Path(__file__).with_name("weights") / "context.npz"
SIZE = 96


def canonical(gray):
    """Standardize sampling without changing the detector gain."""
    a = np.asarray(gray)
    if a.ndim != 2 or a.dtype != np.uint8:
        raise ValueError("Expected uint8 grayscale detector plane")
    if min(a.shape) < 40 or max(a.shape) > 1.6 * min(a.shape):
        return None
    if a.shape != (SIZE, SIZE):
        a = cv2.resize(a, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return a


def features(a):
    """Multiscale gradients, line projections, texture and periodicity."""
    a = a.astype(np.float32)
    sd = float(a.std())
    z = (a - a.mean()) / max(1., sd)
    hist = np.bincount(a.astype(np.uint8).ravel(), minlength=256).cumsum()
    q = np.searchsorted(hist, a.size*np.array([.02, .1, .3, .5, .7, .9, .98]))
    f = [np.log1p(sd), np.mean(z**3), np.mean(z**4), *list((q-a.mean())/max(1., sd))]
    for sigma in (1., 2.5, 5.):
        blur = cv2.GaussianBlur(z, (0, 0), sigma)
        gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
        grad = gx*gx + gy*gy
        g = float(grad.mean()) + 1e-7
        f.extend((blur.std(), g, grad.std()/g, grad.max()/g,
                  (gx*gx-gy*gy).mean()/g, np.abs(gx*gy).mean()/g,
                  blur.max(), blur.min()))
        for axis in (0, 1):
            p = blur.mean(axis=axis)
            d = np.diff(p)
            f.extend((p.std(), np.ptp(p), np.abs(d).sum(), d.max(), -d.min(),
                      np.linalg.norm(d)))
        if sigma == 2.5:
            # Mask-free line/array discrimination via translational coherence.
            for k in (2, 5, 9, 15, 23, 34):
                f.extend((np.mean(blur[k:] * blur[:-k]), np.mean(blur[:, k:] * blur[:, :-k])))
    power = cv2.dft(z, flags=cv2.DFT_COMPLEX_OUTPUT)
    power = (power**2).sum(axis=2)
    power /= max(1., float(power.sum()))
    for axis in (0, 1):
        density = power.sum(axis=axis)[:SIZE//2+1]
        f.extend((density[0], density[1:].max(), density[1:4].sum(),
                  density[4:9].sum(), density[9:17].sum(), density[17:].sum()))
    return np.asarray(f, dtype=np.float32)


class ContextModel:
    """Compact, read-only forest. A score of 0.5 means no routing preference."""

    def __init__(self, weights=WEIGHTS):
        with np.load(weights, allow_pickle=False) as z:
            if tuple(z["classes"]) != CLASSES:
                raise ValueError("Context class order mismatch")
            self._roots = z["roots"]
            self._split = z["split"]
            self._left = z["left"]
            self._right = z["right"]
            self._cutoff = z["cutoff"]
            self._votes = z["votes"]
            self._mean = z["mean"]
            self._spread = z["spread"]
            self._support = z["support"]
            self._radius2 = float(z["radius2"])
            self._represented = set(z["represented"].tolist())

    def _forest(self, x):
        nodes = self._roots.copy()
        while True:
            indices = self._split[nodes]
            # Leaf nodes point to themselves, allowing one vectorized traversal.
            if np.all(indices < 0):
                break
            nodes = np.where(x[indices] <= self._cutoff[nodes], self._left[nodes],
                             self._right[nodes])
        return self._votes[nodes].mean(axis=0)

    def _decision(self, x):
        p = self._forest(x)
        winner = int(p.argmax())
        margin = p[winner] - np.partition(p, -2)[-2]
        distance2 = float(np.min(np.sum(((x-self._mean)/self._spread-self._support)**2, axis=1)))
        use = p[winner] >= .55 and margin >= .15 and distance2 <= self._radius2
        return p, bool(use), distance2

    def classify(self, gray):
        """Return class votes and whether to apply the image-only ranking signal."""
        a = canonical(gray)
        if a is None or a.std() < 2.0:
            return {}, False
        p, use, _ = self._decision(features(a))
        return dict(zip(CLASSES, map(float, p))), use

    def score(self, gray, task):
        """Rank comparable local windows. Keep neutral on unsupported structures."""
        label = TASK_CONTEXT.get(task)
        if label not in self._represented:
            return .5
        votes, use = self.classify(gray)
        if not use:
            return .5
        # Cap the effect of this coarse prior. An unmatched context is not a veto.
        return float(np.clip(.5 + .6*(votes[label] - .5), .2, .8))

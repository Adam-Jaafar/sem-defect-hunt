"""Reference atlas for the proxy: the stand-in for the sandbox atlas of defect-free frames.

The live atlas (``lab.recog.reference.Atlas``) holds frames of each task region taken in the sandbox
at the hunt settings, one group per specimen seed. Here the same is rendered from copies of the
proxy environment with the target removed, and for the gold-particle specimen with the dust of
another seed, so that ``GoldenDetector`` runs unchanged in the lab. Tiles sit on a fixed grid per
magnification level and are rendered on first use; the live frame is resampled from them exactly as
from sandbox tiles (``Atlas.render``), including the coverage and pixel-ratio limits.

Lab only: it reads the environment, which no policy may do on the server.
"""

from __future__ import annotations

import copy
import math
from collections import OrderedDict

import numpy as np

from ..recog.core import HEIGHT, WIDTH, as_float, destreak, native_step
from ..recog.reference import Atlas, Tile

STAGE_HALF_M = 600e-6


class ProxyAtlas:
    def __init__(self, env, mags: tuple[float, ...] = (300.0, 1200.0, 4800.0), groups: int = 2,
                 step_frac: float = 0.9, detector: str = "etd", contrast: float = 60.0, brightness: float = 11.0,
                 seed: int = 0, cache: int = 48) -> None:
        self.mags = tuple(sorted(float(m) for m in mags))
        self.step_frac = step_frac
        self.clones = []
        for g in range(groups):
            e = copy.deepcopy(env)
            rng = np.random.default_rng((seed, g, 0xA71A5))
            e.rng = rng
            e.radius = -1.0                                # no target: the mask is zero everywhere
            if getattr(e, "debris", None):                 # other dust, same pads (pads have power 10)
                e.debris = [d for d in e.debris if d[6] >= 10.0]
                for _ in range(int(rng.integers(1, 5))):
                    e.debris.append((float(rng.uniform(-560e-6, 560e-6)), float(rng.uniform(-560e-6, 560e-6)),
                                     float(rng.uniform(1.5e-6, 6e-6)), float(rng.uniform(1.0, 3.0)),
                                     float(rng.uniform(0, math.pi)), float(rng.uniform(150.0, 230.0)), 3.0))
            e.controls.update(srot=0.0, rot=0.0, tilt=0.0, focus=e.true_focus, stigX=e.true_stig[0],
                              stigY=e.true_stig[1], res=f"{WIDTH}x{HEIGHT}", dwell=1.0e-6, detector=detector,
                              contrast=contrast, brightness=brightness)
            self.clones.append(e)
        self._cache: OrderedDict = OrderedDict()
        self._cache_n = cache

    def _step(self, mag: float) -> tuple[float, float]:
        fov = 0.127 / mag
        return self.step_frac * fov, self.step_frac * fov * HEIGHT / WIDTH

    def centres(self, mag: float) -> list[tuple[float, float]]:
        """Tile centres of the level nearest to ``mag`` within the stage range."""
        m = min(self.mags, key=lambda q: abs(math.log(q / mag)))
        sx, sy = self._step(m)
        nx, ny = int(STAGE_HALF_M // sx), int(STAGE_HALF_M // sy)
        return [(i * sx, j * sy) for i in range(-nx, nx + 1) for j in range(-ny, ny + 1)]

    def _tile(self, g: int, mag: float, i: int, j: int) -> Tile:
        key = (g, mag, i, j)
        t = self._cache.get(key)
        if t is not None:
            self._cache.move_to_end(key)
            return t
        sx, sy = self._step(mag)
        e = self.clones[g]
        e.controls.update(stageX=i * sx, stageY=j * sy, mag=mag)
        img, ro = e.render()
        a = as_float(img)
        t = Tile(destreak(a, native_step(a)), i * sx, j * sy, float(ro["pixel"]), f"proxy_{mag:.0f}_{i}_{j}", f"g{g}")
        self._cache[key] = t
        if len(self._cache) > self._cache_n:
            self._cache.popitem(last=False)
        return t

    def render_groups(self, x: float, y: float, pixel: float, max_ratio: float = 4.0,
                      min_cover: float = 0.6) -> list:
        out = []
        for g in range(len(self.clones)):
            tiles = []
            for mag in self.mags:
                tp = 0.127 / mag / WIDTH
                if tp > max_ratio * pixel or tp < 0.999 * pixel:
                    continue                               # too coarse, or finer than the live frame
                sx, sy = self._step(mag)
                i0, j0 = x / sx, y / sy
                for i in (math.floor(i0), math.ceil(i0)):
                    for j in (math.floor(j0), math.ceil(j0)):
                        tiles.append(self._tile(g, mag, int(i), int(j)))
            if not tiles:
                continue
            r = Atlas(tiles).render(x, y, pixel, max_ratio, min_cover)
            if r is not None:
                out.append(r)
        return out

    @property
    def groups(self) -> list[str]:
        return [f"g{g}" for g in range(len(self.clones))]

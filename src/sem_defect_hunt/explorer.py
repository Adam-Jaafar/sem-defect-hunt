"""Stage 2 hierarchical coarse-to-fine stage coverage planning."""

from __future__ import annotations

from dataclasses import dataclass

from .kinematics import STAGE_LIMIT_M, clamp_stage, hfw_from_mag


@dataclass(frozen=True)
class Waypoint:
    """Single stage target position in meters."""

    x_m: float
    y_m: float
    ring: int


class CoarseExplorer:
    """Generates outward spiral tile waypoints covering the +/-600 um stage."""

    def __init__(self, overlap: float = 0.15, stage_limit_m: float = STAGE_LIMIT_M) -> None:
        if not 0.0 <= overlap < 0.8:
            raise ValueError(f"overlap must be in [0, 0.8), got {overlap}")
        self.overlap = overlap
        self.stage_limit_m = stage_limit_m

    def generate_spiral_waypoints(
        self,
        mag: float,
        center_x_m: float = 0.0,
        center_y_m: float = 0.0,
        max_radius_m: float | None = None,
    ) -> list[Waypoint]:
        """Return outward square-spiral waypoints spaced by FOV with overlap."""
        hfw = hfw_from_mag(mag)
        step_x = hfw * (1.0 - self.overlap)
        step_y = (0.75 * hfw) * (1.0 - self.overlap)
        limit = self.stage_limit_m if max_radius_m is None else min(self.stage_limit_m, max_radius_m)

        nx = max(0, int(limit / max(step_x, 1e-9)))
        ny = max(0, int(limit / max(step_y, 1e-9)))
        max_ring = max(nx, ny)

        waypoints: list[Waypoint] = []
        seen: set[tuple[int, int]] = set()

        def _push(ix: int, iy: int, ring: int) -> None:
            if (ix, iy) in seen:
                return
            seen.add((ix, iy))
            wx = center_x_m + ix * step_x
            wy = center_y_m + iy * step_y
            if abs(wx) > limit + 0.5 * step_x or abs(wy) > limit + 0.5 * step_y:
                return
            cx, cy = clamp_stage(wx, wy, limit_m=self.stage_limit_m)
            waypoints.append(Waypoint(x_m=cx, y_m=cy, ring=ring))

        _push(0, 0, 0)
        for ring in range(1, max_ring + 1):
            for ix in range(-ring + 1, ring + 1):
                _push(ix, -ring, ring)
            for iy in range(-ring + 1, ring + 1):
                _push(ring, iy, ring)
            for ix in range(ring - 1, -ring - 1, -1):
                _push(ix, ring, ring)
            for iy in range(ring - 1, -ring - 1, -1):
                _push(-ring, iy, ring)
        return waypoints

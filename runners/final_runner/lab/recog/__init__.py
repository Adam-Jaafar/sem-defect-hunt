"""Target recognition and measurement on real frames of the SEM digital twin.

CPU only (numpy and scipy). Every function takes the delivered frame (768 x 1024, uint16 or
float) and the pixel size in metres, and assumes a levelled scan (srot = -rot, tilt = 0), so
that image axes are stage axes: a feature at pixel (u, v) is centred by the stage step
(-(u - 511.5) pixel, -(v - 383.5) pixel).

Entry points: ``lab.recog.api.find_target`` and ``lab.recog.api.measure``.
"""

from .core import Candidate, Measurement, stage_delta  # noqa: F401

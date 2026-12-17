"""nj_particle remeasure (Jie Fan's lab/jie/size.py): off by default; the port imports and keeps Jie's checks."""
import numpy as np

from lab.jie import size as jsize
from lab.policies.nj_particle import DEFAULTS


def test_remeasure_off_by_default():
    assert DEFAULTS["remeasure"] == ""


def test_size_port_clipped_and_limit():
    a = np.zeros((200, 200), np.float32)
    yy, xx = np.mgrid[:200, :200]
    disc = (yy - 100) ** 2 + (xx - 100) ** 2 < 40 ** 2
    a[disc] = 0.6
    assert jsize.clipped(a, 40) == 0.0            # grey rim: nothing white
    a[disc] = 1.0
    assert jsize.clipped(a, 40) > jsize.LIMIT     # white disc: the rim is clipped

import numpy as np
import pytest
from sem_defect_hunt.v8 import patches


def test_row_offset_removed_without_modifying_detector():
    a = np.tile(np.arange(50, 170, dtype=np.uint8)[:, None], (1, 160))
    saved = a.copy()
    assert np.all(patches.flatten(a) == 120)
    assert np.array_equal(a, saved)
    for task in ("unetched_film", "missing_pillars"):
        assert not patches.detect(a, 0.11, task)["accepted"]


def test_no_colour_frame():
    with pytest.raises(ValueError):
        patches.flatten(np.zeros((80, 80, 3), np.uint8))

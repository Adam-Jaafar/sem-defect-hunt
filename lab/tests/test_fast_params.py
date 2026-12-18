"""The fast parameter set (lab/data/live_params_fast.json): only the three tested hunts differ from live_params.json, and the
column alignment keeps its full scans unless asked."""
import inspect
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"


def test_fast_differs_only_in_tested_hunts():
    base = json.loads((DATA / "live_params.json").read_text())
    fast = json.loads((DATA / "live_params_fast.json").read_text())
    changed = sorted(k for k in fast if k.startswith("hunt-") and fast[k] != base.get(k))
    assert changed == ["hunt-gap-particle", "hunt-pad-crack", "hunt-track-crack", "hunt-track-short"]
    g = fast["hunt-gap-particle"]
    assert g["policy"] == "jie_gap" and g["params"]["col_stig_touch"] == 0.06 and g["params"]["col_stig_ext"] == 0
    assert sorted(k for k in base if k.startswith("hunt-")) == sorted(k for k in fast if k.startswith("hunt-"))
    for k in ("hunt-track-short", "hunt-track-crack"):
        assert fast[k]["flags"]["jie_column"] is True
        assert fast[k]["flags"]["jie_column_narrow"] is True and fast[k]["flags"]["jie_column_fine_rounds"] == 2
        assert fast[k]["policy"] == base[k]["policy"]


def test_fast_params_are_known_to_their_policies():
    from lab.policies.nj_fsm import DEFAULTS
    fast = json.loads((DATA / "live_params_fast.json").read_text())
    for k in ("hunt-track-short", "hunt-track-crack", "hunt-pad-crack"):
        assert fast[k]["policy"] == "nj_fsm"
        unknown = set(fast[k]["params"]) - set(DEFAULTS)
        assert not unknown, (k, unknown)


def test_column_defaults_unchanged():
    from lab.jie import column
    for f in (column.align, column.align_once):
        sig = inspect.signature(f)
        assert sig.parameters["fine_rounds"].default == 4
        assert sig.parameters["narrow"].default is False
    assert list(column.OFFS) == [0, -90, 90, -60, 60, -30, 30]


def test_grain_touch_off_by_default():
    from lab.jie import grain
    assert grain.STIG_TOUCH == 0.0

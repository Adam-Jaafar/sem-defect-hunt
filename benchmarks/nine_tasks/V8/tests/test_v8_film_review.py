import pytest
from sem_defect_hunt.v8.film_review import consensus


def record():
    return dict(
        task="unetched_film",
        steps=[
            dict(
                frame="F%03d" % i,
                check=dict(accepted=True, unit="um", stage_um=[0, i], value=s),
            )
            for i, s in enumerate((19.9, 20.1, 20.0), 1)
        ],
    )


def test_three_independent_sizes():
    item = record()
    assert consensus(item)["median_um"] == 20
    assert "result" not in item
    item["steps"][-1]["frame"] = "F001"
    assert consensus(item) is None


@pytest.mark.parametrize(
    "change",
    [{"value": 18}, {"stage_um": [0, 25]}, {"accepted": False}, {"unit": "rad"}],
)
def test_conflicts(change):
    item = record()
    item["steps"][1]["check"].update(change)
    assert consensus(item) is None

"""The viewer reads completed recordings only. No microscope or network is used."""

import base64
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from sem_defect_hunt.v7 import viewer


def fixture(folder, seed=None):
    """A blank raster is sufficient for packaging and reference-projection tests."""
    folder.mkdir(parents=True, exist_ok=True)

    def save(stem, data):
        (folder / (stem + ".json")).write_text(json.dumps(data))

    frames = []
    steps = []
    for i, role in enumerate(("survey", "supplement", "detail"), 1):
        name = f"F{i:03}"
        Image.new("L", (64, 48), i).save(folder / (name + ".png"))
        frames.append(
            dict(
                id=name,
                role=role,
                shape=[48, 64],
                sample="mems",
                x_um=0.0,
                y_um=0.0,
                tilt_deg=0.0,
                hfw_um=64.0,
                pixel_um=1.0,
                wall_s=0.1,
                focus_mm=10.0,
                readouts=dict(stage={"wd": 0.01}, focus=0.01),
            )
        )
        steps.append(dict(frame=name, action="Inspect", timing={"plan": 0.1}))
    result = dict(
        accepted=True, reason="</script><p>inspection</p>", stage_um=[-3.0, 2.0]
    )
    steps[1]["windows_um"] = [[0.0, 0.0, 4.0]]
    steps[2]["check"] = result
    save("frames", frames)
    save(
        "tasks",
        [
            dict(
                task="loose_particle",
                specimen="mems",
                steps=steps,
                result=result,
                wall_s=0.2,
                new_frames=1,
            )
        ],
    )
    if seed is None:
        save(
            "run", dict(mode="sandbox", total_s=1, complete=True, omit="private-marker")
        )
    else:
        save(
            "evaluator",
            dict(
                task=1,
                name="loose_particle",
                seed=seed,
                specimen="mems",
                start_um=[0.0, 0.0],
                setup_s=0.2,
                begin_s=0.3,
                inspect_s=0.2,
                total_s=0.7,
                site_x_um=3.0,
                site_z_um=-2.0,
                site_height_um=0.0,
                size_um=4.0,
                angle_rad=None,
            ),
        )


class TestViewer(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.runs, self.baseline, self.live = (
            self.root / n for n in ("runs", "v6", "live")
        )
        self.args = (self.runs, self.baseline, self.live)
        fixture(self.runs / "R00" / "T01", 5)
        fixture(self.runs / "R01" / "T01", 11)
        fixture(self.baseline / "task_01", 5)
        fixture(self.live)

    def test_matched_excluded_and_reference_after_search_only(self):
        data, images = viewer.collect(*self.args)
        self.assertEqual(
            (len(data["blind"]), len(data["matched"]), len(images)), (1, 1, 12)
        )
        case = data["blind"][0]
        self.assertEqual(case["grade"]["seed"], 11)
        self.assertTrue(case["grade"]["hit"])
        self.assertEqual(case["frames"][2]["ref"], [35.0, 22.0])
        self.assertTrue(all("ref" not in f for f in data["live"]["frames"]))
        self.assertEqual(case["trace"]["F002"][0]["windows_um"], [[0.0, 0.0, 4.0]])
        self.assertEqual(case["trace"]["F003"][0]["action"], "Inspect")

    def test_matched_seed_must_agree(self):
        fixture(self.baseline / "task_01", 77)
        with self.assertRaisesRegex(ValueError, "seed"):
            viewer.collect(*self.args)

    def test_embedded_jpegs_and_safe_text(self):
        path = self.root / "viewer.html"
        result = viewer.build(path, *self.args, max_bytes=100_000)
        self.assertEqual(result, (1, 1, 12))
        raw = path.read_text()
        self.assertNotIn("private-marker", raw)
        self.assertNotIn("</script><p>", raw)
        self.assertNotIn(str(self.root), raw)
        self.assertEqual(raw.count("</script>"), 1)
        self.assertLessEqual(path.stat().st_size, 100_000)
        payload = viewer._preview(self.live / "F001.png", 4000, 1.0)
        with Image.open(io.BytesIO(base64.b64decode(payload))) as im:
            self.assertEqual(im.format, "JPEG")
            self.assertEqual(im.size, (64, 48))

    def test_small_limit_preserves_previous_file(self):
        path = self.root / "viewer.html"
        path.write_text("prior result")
        with self.assertRaisesRegex(ValueError, "budget"):
            viewer.build(path, *self.args, max_bytes=100)
        self.assertEqual(path.read_text(), "prior result")

    def test_missing_image_is_reported(self):
        (self.live / "F003.png").unlink()
        with self.assertRaises(FileNotFoundError):
            viewer.collect(*self.args)

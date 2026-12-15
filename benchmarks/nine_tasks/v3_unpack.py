"""Restore complete lossless arrays. Does not overwrite an existing experiment."""

import hashlib
import json
from pathlib import Path

import numpy as np


def unpack(name):
    path = Path(f"work/{name}.npz")
    if path.exists():
        raise FileExistsError(path)
    directory = Path("arrays")
    with np.load(directory / (name + ".npz")) as data:
        images = dict(data)
    images["alt"] = images["hi"].copy()
    images["mask2"] = images["mask"].copy()
    is_angle = images["kind"] == 7
    images["alt"][is_angle] = images.pop("tilt")
    images["mask2"][is_angle] = images.pop("tilt_mask")
    checks = json.loads((directory / (name + ".json")).read_text())
    for key, value in images.items():
        if hashlib.sha256(value.tobytes()).hexdigest() != checks[key]:
            raise ValueError(key)
    path.parent.mkdir(exist_ok=True)
    np.savez(path, **images)


if __name__ == "__main__":
    for name in ("rotation", "sandbox", "legacy", "confirm"):
        unpack(name)
        print("Verified", name)

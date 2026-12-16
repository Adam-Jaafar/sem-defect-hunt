"""Train a small U-Net on reviewed, measured particles. Use raw frames only."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage as nd
from torch import nn
from torch.nn import functional as F


def block(d, h):
    return nn.Sequential(
        nn.Conv2d(d, h, 3, padding=1),
        nn.GroupNorm(2, h),
        nn.SiLU(),
        nn.Conv2d(h, h, 3, padding=1),
        nn.GroupNorm(2, h),
        nn.SiLU(),
    )


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = block(1, 8)
        self.b = block(8, 16)
        self.c = block(16, 32)
        self.d = block(48, 16)
        self.e = block(24, 8)
        self.out = nn.Conv2d(8, 1, 1)

    def forward(self, x):
        x = self.a(x)
        y = self.b(F.avg_pool2d(x, 2))
        z = self.c(F.avg_pool2d(y, 2))
        z = self.d(torch.cat([y, F.interpolate(z, scale_factor=2)], 1))
        return self.out(self.e(torch.cat([x, F.interpolate(z, scale_factor=2)], 1)))


def pair(root, r):
    # Fixed central 704px window omits partial particles on the frame edges.
    p = root / "frames" / (r["frame"] + ".png")
    a = np.array(Image.open(p), dtype=float)
    m = Image.new("L", (1024, 768), 0)
    ImageDraw.Draw(m).polygon([(round(x), round(y)) for x, y in r["polygon"]], fill=1)
    assert all(160 < x < 864 and 32 < y < 736 for x, y in r["polygon"])

    def down(b):
        return b[32:736, 160:864].reshape(88, 8, 88, 8).mean((1, 3))

    x = down(a)
    x = (x - x.mean()) / (x.std() + 1e-8)
    y = down(np.array(m))
    return np.stack([x, y]).astype("f")


def load(root):
    return [
        json.loads(x)
        for x in (root / "crops.jsonl").read_text().splitlines()
        if x.strip()
    ]


def run(root, mode, dest):
    torch.set_num_threads(1)
    torch.manual_seed(4187)
    examples = [
        r for r in load(root) if r["use"] == "measure" and r["source"] == "fresh"
    ]
    net = Net()
    if mode == "train":
        dest.mkdir(exist_ok=True, parents=True)
        train = [
            r
            for r in examples
            if r["seed"] == 491035 and r["frame"] in {"F0003", "F0004", "F0005"}
        ]
        assert len(train) == 3
        data = torch.from_numpy(np.stack([pair(root, r) for r in train]))
        x = data[:, :1]
        y = data[:, 1:]
        opt = torch.optim.AdamW(net.parameters(), lr=0.003)
        start = time.perf_counter()
        losses = []
        for step in range(120):
            opt.zero_grad()
            logits = net(x)
            p = logits.sigmoid()
            loss = (
                F.binary_cross_entropy_with_logits(logits, y)
                + 1
                - 2 * (p * y).sum() / (p + y).sum()
            )
            loss.backward()
            opt.step()
            losses.append(loss.item())
        info = {
            "train": [r["frame"] for r in train],
            "seed": 491035,
            "steps": len(losses),
            "training_s": time.perf_counter() - start,
            "losses": losses,
        }
        torch.save(net.state_dict(), dest / "weights.pt")
        info["sha256"] = hashlib.sha256((dest / "weights.pt").read_bytes()).hexdigest()
        (dest / "fit.json").write_text(json.dumps(info, indent=1))
        print(info["train"], info["training_s"], info["losses"][-1])
    else:
        net.load_state_dict(
            torch.load(dest / "weights.pt", map_location="cpu", weights_only=True)
        )
        net.eval()
        results = []
        for r in examples:
            if r["seed"] == 491035:
                continue
            x, y = pair(root, r)
            with torch.no_grad():
                prediction = (
                    net(torch.tensor(x)[None, None]).sigmoid().numpy()[0, 0] > 0.50
                )
            labels, n = nd.label(prediction)
            if n:
                prediction = labels == np.argmax(np.bincount(labels.ravel())[1:]) + 1
            gt = y > 0.5
            dice = 2 * (prediction & gt).sum() / (prediction.sum() + gt.sum())
            est = 2 * np.sqrt(prediction.sum() / np.pi) * 8 * r["pixel_nm"] / 1000
            results.append(
                {
                    "frame": r["frame"],
                    "seed": r["seed"],
                    "dice": float(dice),
                    "reference_um": r["diameter_um"],
                    "predicted_um": float(est),
                    "relative_error": float(abs(est / r["diameter_um"] - 1)),
                }
            )
            Image.fromarray(prediction.astype("uint8") * 255).save(
                dest / (r["frame"] + "_prediction.png")
            )
        (dest / "evaluation.json").write_text(json.dumps(results, indent=1))
        print("Independent seed checks", len(results), results[:2])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("mode", choices=["train", "evaluate"])
    parser.add_argument("dest", type=Path)
    a = parser.parse_args()
    run(a.root, a.mode, a.dest)

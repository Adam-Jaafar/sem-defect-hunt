"""CPU U-Net for finding candidate regions in native SEM detector frames.

Public interface: UNetDetector().predict(uint8_image) and .threshold.
No simulator internals, task IDs, stage settings, labels or coordinates are used.
"""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _pair(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False),
        nn.BatchNorm2d(o),
        nn.ReLU(True),
        nn.Conv2d(o, o, 3, padding=1, bias=False),
        nn.BatchNorm2d(o),
        nn.ReLU(True),
    )


class TinyUNet(nn.Module):
    """Three downsampling stages, skip connections and a binary logit map."""

    def __init__(self):
        super().__init__()
        self.start = _pair(2, 8)
        self.down1 = _pair(8, 16)
        self.down2 = _pair(16, 24)
        self.bottom = _pair(24, 40)
        self.up2 = _pair(40 + 24, 24)
        self.up1 = _pair(24 + 16, 16)
        self.up0 = _pair(16 + 8, 8)
        self.head = nn.Conv2d(8, 1, 1)

    @staticmethod
    def _skip(deep, skip):
        return torch.cat(
            (F.interpolate(deep, size=skip.shape[2:], mode="nearest"), skip), 1
        )

    def forward(self, x):
        a = self.start(x)
        b = self.down1(F.max_pool2d(a, 2))
        c = self.down2(F.max_pool2d(b, 2))
        y = self.bottom(F.max_pool2d(c, 2))
        y = self.up2(self._skip(y, c))
        y = self.up1(self._skip(y, b))
        return self.head(self.up0(self._skip(y, a)))


def encode(gray):
    """Pool 4x4 windows by mean and maximum to retain fine bright edges."""
    if gray.ndim != 2 or gray.dtype != np.uint8 or not gray.size:
        raise ValueError("Expected a nonempty uint8 HxW array")
    h, w = gray.shape
    if h % 4 or w % 4:
        gray = cv2.copyMakeBorder(gray, 0, -h % 4, 0, -w % 4, cv2.BORDER_REPLICATE)
    mean = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    peak = cv2.dilate(gray, np.ones((4, 4), np.uint8))[2::4, 2::4]
    return np.stack([mean, peak])


def to_tensor(a):
    return (
        torch.from_numpy(a)
        .float()
        .sub_(80)
        .div_(36)
        .contiguous(memory_format=torch.channels_last)
    )


class UNetDetector:
    """Frozen image-only proposal map. Scores are not calibrated probabilities."""

    def __init__(self, path=None, threads=1):
        if threads is not None:
            torch.set_num_threads(threads)
        source = path or Path(__file__).with_name("weights") / "unet.pt"
        obj = torch.load(source, map_location="cpu", weights_only=True)
        self.threshold = float(obj["threshold"])
        self.peak_threshold = float(obj.get("peak_threshold", self.threshold))
        self.net = TinyUNet().to(memory_format=torch.channels_last)
        self.net.load_state_dict(obj["state"])
        self.net.eval()

    @torch.inference_mode()
    def predict(self, gray: np.ndarray) -> np.ndarray:
        features = encode(gray)
        _, h, w = features.shape
        x = to_tensor(features[None])
        if min(w, h) < 8:
            x = F.pad(x, (0, max(0, 8 - w), 0, max(0, 8 - h)), mode="replicate")
        p = self.net(x).sigmoid()[0, 0, :h, :w].numpy()
        a = cv2.resize(p, (4 * w, 4 * h), interpolation=cv2.INTER_LINEAR)
        return a[: gray.shape[0], : gray.shape[1]].copy()

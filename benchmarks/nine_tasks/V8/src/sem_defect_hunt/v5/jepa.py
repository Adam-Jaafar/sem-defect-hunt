"""Dense detector fine-tuned jointly with masked latent prediction.

Input consists solely of an 8-bit detector image. No pose, specimen identifier or
task label enters the model. The validation threshold is stored with the weights.
"""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

WEIGHTS = Path(__file__).with_name("weights") / "jepa.pt"


def block(a, b, stride=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(
            a, b, 3, stride=stride, padding=dilation, dilation=dilation, bias=False
        ),
        nn.BatchNorm2d(b),
        nn.SiLU(),
    )


class ContextEncoder(nn.Module):
    """The initial representation has a six-pixel pitch in the input SEM."""

    def __init__(self):
        super().__init__()
        self.early = nn.Sequential(block(1, 16, 2), block(16, 16))
        self.context = nn.Sequential(
            block(16, 24, 2),
            block(24, 24),
            block(24, 32, dilation=2),
            block(32, 32, dilation=2),
        )

    def forward(self, x):
        edge = self.early(x)
        return edge, self.context(edge)


class Heatmap(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = ContextEncoder()
        self.readout = nn.Sequential(block(48, 16), block(16, 16), nn.Conv2d(16, 1, 1))

    def forward(self, x):
        edge, context = self.encoder(x)
        context = F.interpolate(
            context, size=edge.shape[-2:], mode="bilinear", align_corners=False
        )
        return self.readout(torch.cat([edge, context], 1))


def encode_input(batch):
    return (torch.as_tensor(batch, dtype=torch.float32).unsqueeze(1) - 85.0) / 48.0


class JEPADetector:
    """CPU inference for the compact masked-prediction + supervised detector."""

    def __init__(self, weights=None, threads=1):
        if threads is not None:
            torch.set_num_threads(threads)
        checkpoint = torch.load(
            weights or WEIGHTS, map_location="cpu", weights_only=True
        )
        self.threshold = float(checkpoint["threshold"])
        self.peak_threshold = float(checkpoint.get("peak_threshold", self.threshold))
        self.net = Heatmap()
        self.net.load_state_dict(checkpoint["model"])
        self.net.to(memory_format=torch.channels_last).eval()

    @torch.inference_mode()
    def predict(self, gray):
        gray = np.asarray(gray)
        if gray.ndim != 2 or gray.dtype != np.uint8 or not gray.size:
            raise ValueError("Expected an H×W uint8 SEM detector frame")
        h, w = gray.shape
        image = cv2.resize(
            gray,
            (max(1, round(w / 3)), max(1, round(h / 3))),
            interpolation=cv2.INTER_AREA,
        )
        p = self.net(encode_input(image[None])).sigmoid()[0, 0].numpy()
        return cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR)

"""Train a two-view SEM policy with paired supervised and latent prediction ablations.

Inspired by Sun et al. (arXiv:2607.26056, arXiv:2611.21596). Discrete tile
actions replace robot trajectories. The original JEPA teacher stays fixed.
"""

import csv
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

torch.set_num_threads(1)
SEEDS = (17, 29, 43)
MODES = ("direct", "intent", "sadl")


def excitation(x, gamma=9.0):
    n, d = x.shape
    m = min(n - 1, d)
    centered = x - x.mean(0)
    cov = centered.T @ centered / n
    energy = x.square().mean().clamp_min(1e-7)
    eye = torch.eye(d, dtype=x.dtype, device=x.device)
    return torch.linalg.slogdet(eye + gamma * cov / energy)[1] / (m * math.log1p(gamma * d / m))


def transmission(h, z, gamma=9.0, ridge=0.001):
    n = len(h)

    def whiten(x):
        centered = x - x.mean(0)
        cov = centered.T @ centered / n
        tau = cov.diag().mean().clamp_min(1e-7)
        eye = torch.eye(len(cov), dtype=x.dtype, device=x.device)
        chol = torch.linalg.cholesky(cov + ridge * tau * eye)
        return torch.linalg.solve_triangular(chol, centered.T, upper=False)

    k = whiten(h) @ whiten(z).T / n
    m = min(n - 1, *k.shape)
    eye = torch.eye(len(k), dtype=h.dtype, device=h.device)
    return torch.linalg.slogdet(eye + gamma * (k @ k.T))[1] / (m * math.log1p(gamma))


def capacities(h, z):
    # Eqs. 2-9, with a variance hinge for the demand regularizer.
    def demand(x):
        return (1.0 - torch.sqrt(x.var(0, unbiased=False) + 1e-4)).relu().mean()

    reg = demand(z)
    stopped = z.detach()
    q = ((1 - reg.detach() / 0.99).clamp(0, 1) * excitation(stopped).clamp(0, 1)).sqrt()
    ex, tr = excitation(h), transmission(h, stopped)
    supply = torch.minimum(ex, tr)
    deficit = torch.log((q + 1e-6) / (supply + 1e-6)).relu().square()
    return reg, deficit, q, ex, tr


def block(i, o, stride=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, stride, 1, bias=False), nn.BatchNorm2d(o), nn.SiLU())


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            block(3, 12), block(12, 16, 2), block(16, 24), block(24, 32, 2), block(32, 32)
        )
        self.predict = nn.Sequential(block(32, 48), nn.Conv2d(48, 48, 1), nn.BatchNorm2d(48))
        self.actor = nn.Sequential(block(48, 32), block(32, 24), nn.Conv2d(24, 8, 1))

    @staticmethod
    def input(x):
        x = x.float()[:, None]
        return torch.cat(
            [
                (x - 66) / 45,
                (x - x.median(3, keepdim=True).values) / 38,
                (x - F.avg_pool2d(x, 7, 1, 3, count_include_pad=False)) / 25,
            ],
            1,
        ).contiguous(memory_format=torch.channels_last)

    def read(self, z, k):
        logits = self.actor(z)[torch.arange(len(z)), k]
        score = logits.flatten(1).topk(4, dim=1).values.mean(1)
        return score, logits

    def forward(self, x, k):
        h = self.encoder(self.input(x))
        z = self.predict(h)
        score, logits = self.read(z, k)
        return score, logits, h, z


def actor_loss(scores, logits, y, choice):
    rank = F.cross_entropy(scores.view(-1, 4), choice)
    binary = F.binary_cross_entropy_with_logits(scores, y.amax((1, 2)))
    p = logits.sigmoid()
    focal = F.binary_cross_entropy_with_logits(logits, y, reduction="none") * (p - y).square()
    local = (focal * (1 + 14 * y)).mean()
    return rank + 0.35 * binary + 2.5 * local


def samples(x):
    return F.avg_pool2d(x, 6).permute(0, 2, 3, 1).reshape(-1, x.shape[1])


def get(mode, seed):
    net = Policy()
    net.load_state_dict(
        torch.load(f"checkpoints/{mode}_{seed}.pt", map_location="cpu", weights_only=True)
    )
    return net.eval().to(memory_format=torch.channels_last)


def train(mode, seed, steps=900, groups=6):
    assert mode in MODES
    path = Path("checkpoints")
    path.mkdir(exist_ok=True)
    dst = path / f"{mode}_{seed}.pt"
    if dst.exists():
        raise FileExistsError(dst)
    torch.manual_seed(seed)
    net = Policy().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.006)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0025, total_steps=steps, pct_start=0.12)
    with np.load("work/train.npz") as d:
        imgs = torch.from_numpy(d["lo"]).float()
        labels = F.max_pool2d(torch.from_numpy(d["mask"]).float()[:, None], 8)[:, 0]
        idx = torch.from_numpy(
            np.stack(
                [
                    [
                        np.flatnonzero((d["kind"] == k) & ((d["target"] >= 0) == p))
                        for p in (False, True)
                    ]
                    for k in range(8)
                ]
            )
        )
    detail = torch.from_numpy(np.load("work/teacher.npy"))
    start = time.monotonic()
    with open(dst.with_suffix(".csv"), "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(
            [
                "step",
                "total",
                "rank_aux",
                "teacher_mse",
                "var_hinge",
                "deficit",
                "q",
                "k_exc",
                "k_tr",
                "first",
                "seconds",
            ]
        )
        for step in range(1, steps + 1):
            task = torch.randint(8, (groups, 1))
            choice = torch.randint(4, (groups,))
            positive = F.one_hot(choice, 4)
            ids = idx[task, positive, torch.randint(idx.shape[-1], (groups, 4))].flatten()
            kinds = task.expand(-1, 4).reshape(-1)
            x, y, zref = imgs[ids], labels[ids], detail[ids]
            for dim in (-1, -2):
                if torch.rand(()) < 0.5:
                    x, y, zref = [a.flip(dim) for a in (x, y, zref)]
            if torch.rand(()) < 0.45:
                x = (
                    0.35 * x
                    + 0.65 * F.avg_pool2d(x[:, None], 3, 1, 1, count_include_pad=False)[:, 0]
                )
            size = (len(x), 1, 1)
            x = (
                x * (0.78 + 0.44 * torch.rand(size))
                + torch.randn(size) * 6
                + torch.randn_like(x) * torch.rand(size) * 8
            )
            sc, heat, h, z = net(x, kinds)
            main = actor_loss(sc, heat, y, choice)
            # The same actor maps predicted and observed detail features to tile choices.
            # The detailed view enters only this training loss. Never pass it at inference.
            aux = actor_loss(*net.read(zref, kinds), y, choice) if mode != "direct" else 0.0
            mse = F.mse_loss(z, zref)
            reg, deficit, q, ex, tr = capacities(samples(h), samples(z))
            loss = main + 0.06 * reg
            if mode != "direct":
                loss = loss + 0.25 * aux + 0.55 * mse
            if mode == "sadl":
                loss = loss + 0.06 * deficit
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2, error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            acc = (sc.view(-1, 4).argmax(1) == choice).float().mean()
            log.writerow(
                [
                    step,
                    *[
                        round(float(a.detach()), 7)
                        for a in (loss, main, mse, reg, deficit, q, ex, tr, acc)
                    ],
                    round(time.monotonic() - start, 4),
                ]
            )
            if step % 100 == 0 or step == 1:
                f.flush()
                print(
                    mode,
                    seed,
                    step,
                    round(float(loss.detach()), 4),
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
    torch.save(net.state_dict(), dst)


if __name__ == "__main__":
    for s in sys.argv[2:] or SEEDS:
        train(sys.argv[1], int(s))

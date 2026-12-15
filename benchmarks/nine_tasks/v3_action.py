"""Action-conditioned prediction for an SEM preview followed by a detail exposure.

The four-field ordering is frozen V2. Each field is a separate candidate. A
learned head selects a local move and magnification for that field. It sees
only the 48 px preview, the V2 representation and task, and proposed controls.
The target encoder is a fixed JEPA teacher on a sampled high-resolution image.
The simulated transitions approximate a reframe of the same specimen region.
They do not add new spatial frequencies, simulate a detector switch or measure
physical stage settling. Crop confidence is a model output, not a probability
of passing a task. The supervised utility rewards complete, centered targets.

Run from the benchmark data directory with weights/jepa.pt, three
checkpoints/sadl_*.pt and work/train.npz from the original scenes.py.
    python v3_action.py --train work/train.npz
"""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import intent

MOVES = [(47.5, 47.5, 1.0)] + [
    (x, y, 1.5) for y in (31.5, 47.5, 63.5) for x in (31.5, 47.5, 63.5)
]
PATH = Path("checkpoints/action.pt")
SEED = 177
HOLDOUT = 11717001


def grids(n):
    """align_corners=False, so the center of pixel zero is at -1+1/n."""
    axis = (torch.arange(n, dtype=torch.float32) + 0.5) * (2 / n) - 1
    xy = torch.stack(torch.meshgrid(axis, axis, indexing="xy"), -1)
    moves = torch.tensor(MOVES)
    shift = (moves[:, :2] - 47.5) / 48
    return shift[:, None, None] + xy[None] / moves[:, 2, None, None, None]


def actors_default():
    return [intent.get("sadl", seed) for seed in intent.SEEDS]


def preview(actors, images, kinds):
    """Preserve the original field ranking, pass spatial evidence to the new head."""
    values = [m(images, kinds) for m in actors]
    score, heat, pred = [torch.stack([v[i] for v in values]).mean(0) for i in (0, 1, 3)]
    return score, torch.cat([pred, heat[:, None].sigmoid()], dim=1)


class ActionHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("grid", grids(6))
        ctrl = torch.tensor(MOVES)
        xy = (ctrl[:, :2] - 47.5) / 16
        self.register_buffer("ctrl", torch.cat([xy, (ctrl[:, 2:] - 1) * 2], 1))
        self.predict = nn.Sequential(
            nn.Conv2d(52, 56, 1),
            nn.SiLU(),
            nn.Conv2d(56, 56, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(56, 48, 1),
        )
        # Read from the predicted *future* features plus V2's task-conditioned
        # evidence and a task indicator. No measured detail reaches this head.
        self.read = nn.Sequential(nn.Conv2d(49, 8, 1), nn.SiLU(), nn.Flatten())
        self.out = nn.Sequential(
            nn.Linear(8 * 6 * 6 + 11, 64), nn.SiLU(), nn.Linear(64, 2)
        )

    def forward(self, features, kinds, move):
        grid = self.grid[move]
        ctrl = self.ctrl[move]
        # Use a small max pool for task evidence so isolated defects stay visible.
        spatial = F.grid_sample(features[:, :48], grid, align_corners=False)
        evidence = F.grid_sample(
            F.max_pool2d(features[:, 48:], 3, 1, 1), grid, align_corners=False
        )
        context = torch.cat(
            [spatial, evidence, ctrl[:, :, None, None].expand(-1, -1, 6, 6)], 1
        )
        pred = self.predict(context)
        local = self.read(torch.cat([pred, evidence], 1))
        values = self.out(torch.cat([local, F.one_hot(kinds, 8).float(), ctrl], 1))
        return pred, values


def select(values, score, kinds):
    """Prefer a full view under uncertainty. Use fixed geometry for tilt pairs."""
    confidence, utility = values.sigmoid().unbind(-1)
    best = utility.masked_fill(confidence < 0.95, -1).argmax(-1)
    row = torch.arange(len(score))
    allowed = (score > 0) & (kinds != 7) & (utility[row, best] > utility[:, 0] + 0.08)
    chosen = torch.where(allowed, best, 0)
    return chosen, confidence[row, chosen], utility[row, chosen]


class Navigator:
    def __init__(self, actors=None, path=PATH):
        self.actors = actors_default() if actors is None else actors
        self.head = ActionHead()
        self.head.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True)
        )
        self.head.eval().to(memory_format=torch.channels_last)

    def plan(self, lo, kind):
        return self.plan_batch(np.asarray(lo)[None], [kind])[0]

    @torch.inference_mode()
    def plan_batch(self, lo, kinds):
        """Return routes in V2 rank order, one row per case, four dicts per row."""
        kinds = torch.as_tensor(np.asarray(kinds, dtype=np.int64).copy())
        x = np.asarray(lo)
        if kinds.ndim != 1 or not len(kinds) or x.shape != (len(kinds), 4, 48, 48):
            raise ValueError(
                "Expected a batch of four 48x48 previews per case and one kind per case"
            )
        if torch.any((kinds < 0) | (kinds > 7)):
            raise ValueError("Expected a kind from 0 to 7")
        out = []
        for i in range(0, len(kinds), 8):
            t = torch.from_numpy(x[i : i + 8].reshape(-1, 48, 48).copy())
            k = kinds[i : i + 8].repeat_interleave(4)
            scores, feats = preview(self.actors, t, k)
            count = len(MOVES)
            move = torch.arange(count).repeat(len(k))
            _, v = self.head(
                feats.repeat_interleave(count, 0), k.repeat_interleave(count), move
            )
            chosen, conf, utility = select(v.reshape(-1, count, 2), scores, k)
            for j, row in enumerate(scores.reshape(-1, 4)):
                route = []
                for field in torch.argsort(row, descending=True, stable=True).tolist():
                    ix = j * 4 + field
                    cx, cy, zoom = MOVES[int(chosen[ix])]
                    route.append(
                        {
                            "field": field,
                            "x": cx,
                            "y": cy,
                            "zoom": zoom,
                            "score": float(scores[ix]),
                            "utility": float(utility[ix]),
                            "confidence": float(conf[ix]),
                        }
                    )
                out.append(route)
        return out


def train_fields(path):
    with np.load(path, allow_pickle=False) as d:
        expected = np.array(
            [200001 + 1000 * k + i for k in range(8) for i in range(448)]
        )
        if not np.array_equal(d["seed"], expected):
            raise ValueError("Use the original training split from scenes.py")
        return {key: torch.from_numpy(d[key]) for key in ("lo", "hi", "kind", "mask")}


def holdout_fields():
    """Independent development diagnostic. No data from the scored benchmark."""
    from scenes import field

    data = []
    for k in range(8):
        for i in range(64):
            rng = np.random.default_rng(HOLDOUT + 1000 * k + i)
            hi, lo, mask = field(rng, k, i % 2 == 0)[:3]
            data.append((lo, hi, k, mask))
    return {
        key: torch.from_numpy(np.stack(a))
        for key, a in zip(("lo", "hi", "kind", "mask"), zip(*data))
    }


def supervision(mask):
    """Visibility requires margin. Utility additionally rewards scale and centering."""
    n = len(mask)
    ids, y, x = mask.nonzero(as_tuple=True)
    pts = torch.stack([x, y], -1).float()
    index = ids[:, None].expand_as(pts)
    lo = torch.full((n, 2), 96.0).scatter_reduce_(0, index, pts, "amin")
    hi = torch.full((n, 2), -1.0).scatter_reduce_(0, index, pts, "amax")
    moves = torch.tensor(MOVES)
    center, zoom = moves[None, :, :2], moves[None, :, 2]
    d = ((lo[:, None] + hi[:, None]) * 0.5 - center).norm(dim=-1) * zoom
    edge = torch.maximum(hi[:, None] - center, center - lo[:, None]).amax(-1) * zoom
    visible = ((edge <= 42) & (hi[:, :1] >= 0)).float()
    utility = visible * (0.72 + 0.56 * (zoom - 1)) * torch.exp(-0.5 * (d / 28) ** 2)
    return torch.stack([visible, utility], -1)


@torch.no_grad()
def encode(data, actors, teacher, full):
    lo, hi, k = data["lo"], data["hi"], data["kind"]
    n = len(k)
    ut = supervision(data["mask"])
    if full:
        moves = torch.arange(len(MOVES)).repeat(n, 1)
    else:
        # Always include the original field. Sample two random moves plus one
        # favorable action, or a random substitute on negative fields.
        opt = ut[:, 1:, 1].argmax(1) + 1
        opt = torch.where(ut[:, 1:, 1].amax(1) > 0, opt, torch.randint(1, 10, (n,)))
        moves = torch.cat(
            [
                torch.zeros(n, 1, dtype=torch.long),
                opt[:, None],
                torch.randint(1, 10, (n, 2)),
            ],
            1,
        )
    idx = torch.arange(n).repeat_interleave(moves.shape[1])
    actions = moves.flatten()
    scores, feats, target = [], [], []
    for sub in torch.arange(n).split(32):
        score, pred = preview(actors, lo[sub], k[sub])
        scores.append(score)
        feats.append(pred)
    grid = grids(96)
    from train import view

    for sub in torch.arange(len(idx)).split(32):
        detail = F.grid_sample(
            hi[idx[sub], None].float(),
            grid[actions[sub]],
            padding_mode="border",
            align_corners=False,
        )
        t = F.avg_pool2d(teacher(view(detail[:, 0]))[-1], 2)
        target.append(t)
    return (
        torch.cat(feats),
        torch.cat(scores),
        k,
        idx,
        actions,
        torch.cat(target),
        ut[idx, actions],
    )


def latent_loss(pred, ref):
    return (pred - ref).square().flatten(1).mean(1)


@torch.no_grad()
def write_routes(path, score, k, logits, targets, chosen):
    """One row for each proposed move of every development field."""
    probability = logits.reshape(-1, len(MOVES), 2).sigmoid().numpy()
    with Path(path).open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "kind",
                "seed",
                "action",
                "x_px",
                "y_px",
                "zoom",
                "field_score",
                "confidence",
                "utility",
                "in_margin",
                "true_utility",
                "selected",
            ]
        )
        for i, kind in enumerate(k.tolist()):
            seed = HOLDOUT + 1000 * kind + i % 64
            for j, move in enumerate(MOVES):
                writer.writerow(
                    [
                        kind,
                        seed,
                        j,
                        *move,
                        float(score[i]),
                        *probability[i, j],
                        int(targets[i, j, 0]),
                        float(targets[i, j, 1]),
                        int(j == int(chosen[i])),
                    ]
                )


@torch.no_grad()
def diagnostics(head, data, mu, sd):
    f, score, k, idx, a, target, y = data
    true = ((target - mu) / sd).clamp(-5, 5)
    outputs = {}
    for label, action in [
        ("matched", a),
        ("wrong_move", (a + 5) % len(MOVES)),
        ("zero_move", torch.zeros_like(a)),
    ]:
        pred, val = zip(
            *(
                head(f[idx[b]], k[idx[b]], action[b])
                for b in torch.arange(len(idx)).split(128)
            )
        )
        logits = torch.cat(val)
        err = latent_loss(torch.cat(pred), true)
        outputs[label] = {
            "latent_mse": float(err.mean()),
            "visibility_brier": float(
                (logits[:, 0].sigmoid() - y[:, 0]).square().mean()
            ),
            "utility_mae": float((logits[:, 1].sigmoid() - y[:, 1]).abs().mean()),
        }
        if label == "matched":
            chosen, _, _ = select(logits.reshape(-1, len(MOVES), 2), score, k)
            actual = y.reshape(-1, len(MOVES), 2)
            pos = actual[:, 0, 0].bool()
            selected = actual[torch.arange(len(k)), chosen]
            write_routes("results/action_routes.csv", score, k, logits, actual, chosen)
            outputs["choice"] = {
                "visible_after": int(selected[:, 0].sum()),
                "positive_fields": int(
                    len(k) // 2
                ),  # Alternating positive / control fields.
                "base_visible": int(pos.sum()),
                "zoomed": int((chosen > 0).sum()),
                "zoomed_initially_visible": int(((chosen > 0) & pos).sum()),
                "retained": int(selected[pos, 0].sum()),
                "base_utility": float(actual[pos, 0, 1].mean()),
                "chosen_utility": float(selected[pos, 1].mean()),
            }
    return outputs


def train(path, steps=750):
    from train import load

    start = perf_counter()
    torch.manual_seed(SEED)
    Path("results").mkdir(exist_ok=True)
    PATH.parent.mkdir(exist_ok=True)
    if PATH.exists():
        raise FileExistsError(PATH)
    actors, teacher = actors_default(), load("jepa").teacher.eval()
    f, _, k, idx, a, target, y = encode(train_fields(path), actors, teacher, False)
    mu = target.mean((0, 2, 3), keepdim=True)
    sd = target.std((0, 2, 3), keepdim=True).clamp_min(0.05)
    target = ((target - mu) / sd).clamp(-5, 5)
    encoded = perf_counter()
    print("training pairs", len(a), "ready", round(encoded - start, 2), flush=True)
    head = ActionHead().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(head.parameters(), lr=0.003, weight_decay=0.005)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 0.003, total_steps=steps)
    with open("results/action_fit.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["step", "latent_mse", "visibility_bce", "utility_mse", "elapsed_s"]
        )
        for step in range(1, steps + 1):
            b = torch.randint(len(idx), (96,))
            pred, values = head(f[idx[b]], k[idx[b]], a[b])
            latent = latent_loss(pred, target[b]).mean()
            vis = F.binary_cross_entropy_with_logits(values[:, 0], y[b, 0])
            utility = F.mse_loss(values[:, 1].sigmoid(), y[b, 1])
            loss = latent + 0.5 * vis + 2 * utility
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            schedule.step()
            writer.writerow(
                [
                    step,
                    float(latent.detach()),
                    float(vis.detach()),
                    float(utility.detach()),
                    perf_counter() - encoded,
                ]
            )
            if step % 150 == 0:
                file.flush()
                print(
                    step,
                    round(float(loss.detach()), 4),
                    round(perf_counter() - encoded, 2),
                    flush=True,
                )
    head.eval()
    torch.save(head.state_dict(), PATH)
    fitted = perf_counter()
    result = diagnostics(head, encode(holdout_fields(), actors, teacher, True), mu, sd)
    result.update(
        seed=SEED,
        steps=steps,
        train_fields=len(k),
        train_pairs=len(a),
        diagnostic_fields=512,
        diagnostic_pairs=512 * len(MOVES),
        encoding_s=encoded - start,
        optimization_s=fitted - encoded,
        diagnostic_s=perf_counter() - fitted,
    )
    Path("results/action_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    train(parser.parse_args().train)

"""Offline learned next-view selector. Outputs proposals only, never commands.

All coordinates are in one image grid. The policy takes ordinal evidence from a
survey and the observed detail tiles. It receives no field identity, mask,
absolute target position, or unseen detail score. A revisit uses a different
overlapping tile to check a candidate. It never reuses the same observation.
"""

import json
import math
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path

ACTIONS = ("scan", "diverse", "revisit", "accept", "abstain")
WEIGHTS = Path(__file__).with_name("weights") / "rl.json"
PEAK_BINS = (0.2, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999)
PRIOR_BINS = (0.2, 0.65, 0.95)


def decision_state(priorities, observed, tiles=None, peaks=None, tile_size=(384, 288)):
    """Return a discrete state and available action-to-tile mapping."""
    if len(priorities) == 0 or len(priorities) != len(observed):
        raise ValueError(
            "Provide a survey score and an observed score or None per tile"
        )
    for seq in (priorities, observed):
        if any(x is not None and not 0 <= x <= 1 for x in seq):
            raise ValueError("Scores must be finite and in [0, 1]")
    if any(x is None for x in priorities):
        raise ValueError("Every survey score is required")
    n = len(priorities)
    if any(seq is not None and len(seq) != n for seq in (tiles, peaks)):
        raise ValueError("Tile geometry and score arrays must match")
    w, h = tile_size
    if not 0 < w < math.inf or not 0 < h < math.inf:
        raise ValueError("Expected positive tile dimensions")
    seen = [i for i, s in enumerate(observed) if s is not None]
    remaining = [i for i, s in enumerate(observed) if s is None]
    choices = {}
    best = max(seen, key=observed.__getitem__, default=None)
    top = max(remaining, key=priorities.__getitem__, default=None)
    if top is not None:
        choices["scan"] = top
    support = 0
    if best is not None:
        if remaining and tiles is not None:

            def novelty(j):
                x, y = tiles[j]
                overlap = max(
                    max(0, 1 - abs(x - tiles[i][0]) / w)
                    * max(0, 1 - abs(y - tiles[i][1]) / h)
                    for i in seen
                )
                return priorities[j] - 0.60 * overlap

            fresh = max(remaining, key=novelty)
            if fresh != top:
                choices["diverse"] = fresh
        if (
            tiles is not None
            and peaks is not None
            and peaks[best] is not None
            and observed[best] >= 0.5
        ):
            x, y = peaks[best]
            # Consensus refers to two independently requested window predictions.
            # The detector pixels can overlap, so this is not independent evidence.
            support = int(
                any(
                    i != best
                    and observed[i] >= 0.5
                    and peaks[i] is not None
                    and abs(x - peaks[i][0]) <= 0.08 * w
                    and abs(y - peaks[i][1]) <= 0.08 * h
                    for i in seen
                )
            )
            check = []
            for j in remaining:
                u, v = tiles[j]
                p, q = (x - u) / w, (y - v) / h
                if 0 <= p < 1 and 0 <= q < 1:
                    margin = min(p, 1 - p, q, 1 - q)
                    check.append((margin + 0.3 * priorities[j], j))
            if check:
                tile = max(check)[1]
                if tile not in choices.values():
                    choices["revisit"] = tile
        choices["accept"] = best
        choices["abstain"] = None
    peak_bin = 0 if best is None else 1 + bisect_right(PEAK_BINS, observed[best])
    prior_bin = 0 if top is None else bisect_right(PRIOR_BINS, priorities[top])
    state = len(remaining) * 1000 + peak_bin * 100 + prior_bin * 10 + support
    return state, choices


@lru_cache(maxsize=4)
def load_policy(path=WEIGHTS):
    with Path(path).open(encoding="utf-8") as stream:
        policy = json.load(stream)
    if (
        policy["version"] != 1
        or policy["actions"] != list(ACTIONS)
        or policy["peak_bins"] != list(PEAK_BINS)
        or policy["prior_bins"] != list(PRIOR_BINS)
    ):
        raise ValueError("Q table does not match the policy interface")
    return policy


def select(policy, state, choices, observed):
    q = policy["q"].get(str(state))
    if q is not None:
        eligible = [a for a in choices if q[ACTIONS.index(a)] is not None]
        if eligible:
            winner = max(eligible, key=lambda a: q[ACTIONS.index(a)])
            return winner, choices[winner]
    # Unsupported states use the frozen survey-guided V5 rule.
    if "accept" in choices and observed[choices["accept"]] >= policy["fallback_cutoff"]:
        return "accept", choices["accept"]
    if "scan" in choices:
        return "scan", choices["scan"]
    return "abstain", None


def next_action(
    priorities, observed, tiles=None, peaks=None, tile_size=(384, 288), *, policy=None
):
    """Choose (action, tile index) or ('abstain', None) from observed scores.

    Priorities are V5 survey weights, observed is a parallel list of U-Net
    maxima or None for unvisited windows. Optional tiles are (left, top)
    anchors and peaks are corresponding (x, y) or None in the same pixel grid.
    The caller owns the acquisition budget and all physical safety checks.
    """
    if policy is None:
        policy = load_policy()
    state, choices = decision_state(priorities, observed, tiles, peaks, tile_size)
    return select(policy, state, choices, observed)

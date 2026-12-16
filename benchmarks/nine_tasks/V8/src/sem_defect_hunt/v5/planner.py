"""Constrained, optional task-level reasoning. There is no camera access here."""

import http.client
import json
import os
import re

from .experts import TASKS

# FOV in micrometres. No absolute stage coordinates.
WIDTHS = dict(
    zip(
        TASKS,
        [
            (95,),
            (95,),
            (238, 69),
            (205, 43, 13),
            (205, 43, 13),
            (206, 52),
            (206, 52),
            (216, 48, 13),
            (155, 24, 5),
        ],
    )
)
GROUPS = {
    "mems": TASKS[:2],
    "soimems": (TASKS[2], TASKS[7]),
    "asic": TASKS[3:5],
    "metalens": (TASKS[5], TASKS[6], TASKS[8]),
}
GOALS = dict(
    zip(
        TASKS,
        (
            "Locate an isolated loose particle on the device.",
            "Estimate the projected area-equivalent particle diameter in micrometres.",
            "Locate a crack in a metal contact pad.",
            "Locate a complete break in a vertical conductor.",
            "Locate a bridge contacting both adjacent horizontal conductors.",
            "Locate a patch of missing pillars in the array.",
            "Measure the side length of a square of residual film in micrometres.",
            "Locate a particle trapped in a gap between electrode fingers.",
            "Estimate the pillar sidewall angle from vertical in radians using two tilts.",
        ),
    )
)


def choose(task, scores, use_claude=False):
    """Choose an initial region. Local fallback on any missing/invalid response.

    The API can select one already screened region. It sees only a public task
    phrase and bounded numerical evidence. It cannot supply a command or URL.
    """
    if task not in TASKS or not 1 <= len(scores) <= 8:
        raise ValueError("Invalid ranking inputs")
    if not use_claude or len(scores) == 1:
        return 0, "local"
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not re.fullmatch(r"sk-ant-api[0-9]{2}-[a-zA-Z0-9_-]{20,200}", key):
        return 0, "local_unconfigured"
    options = [
        {
            k: round(max(0.0, min(1.0, float(z[k]))), 3)
            for k in ("morphology", "neural", "structure")
        }
        for z in scores
    ]
    message = (
        "Select the best zero-based region index for SEM inspection. "
        "Morphology measures target geometry, neural is generic anomaly support, "
        "structure measures presence of suitable surrounding material. "
        "Respond with only one digit. " + GOALS[task] + " " + json.dumps(options)
    )
    body = dict(
        model=os.environ.get("SEM_CLAUDE_MODEL", "claude-haiku-4-5-20251001"),
        max_tokens=8,
        messages=[dict(role="user", content=message)],
    )
    conn = http.client.HTTPSConnection("api.anthropic.com", timeout=5)
    try:
        conn.request(
            "POST",
            "/v1/messages",
            json.dumps(body).encode("utf-8"),
            {
                "x-api-key": key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
        )
        r = conn.getresponse()
        if r.status == 200:
            pick = json.loads(r.read(16384))["content"][0]["text"].strip()
            if re.fullmatch("[0-7]", pick) and int(pick) < len(scores):
                return int(pick), "claude"
    except (
        OSError,
        http.client.HTTPException,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
    ):
        pass
    finally:
        conn.close()
    return 0, "local_fallback"

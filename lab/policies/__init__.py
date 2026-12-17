"""Policy registry. A policy is ``run(session, task, rng) -> None``.

A policy drives a ``LabSession`` and may call ``session.submit`` once.
Raise ``PolicyUnsupported`` for tasks the policy does not handle.
"""

from __future__ import annotations

from typing import Callable


class PolicyUnsupported(Exception):
    """The policy has no procedure for this task type."""


def get_policy(name: str) -> Callable:
    if name == "oracle":
        from .baselines import oracle
        return oracle
    if name == "null":
        from .baselines import null
        return null
    if name == "adam_fsm":
        from .adam_fsm import run
        return run
    if name == "nj_fsm":
        from .nj_fsm import run
        return run
    if name == "nj_policy":
        from .nj_policy import run
        return run
    if name == "nj_square":
        from .nj_square import run
        return run
    if name == "nj_cone":
        from .nj_cone import run
        return run
    if name == "nj_cone_jie":
        from .nj_cone_jie import run
        return run
    if name == "nj_particle":
        from .nj_particle import run
        return run
    if name == "particle_size":
        from .particle_size import run
        return run
    if name == "jie_gap":
        from .jie_gap import run
        return run
    raise ValueError(f"Unknown policy {name!r}; available: {', '.join(POLICIES)}")


POLICIES = ("oracle", "null", "adam_fsm", "nj_fsm", "nj_policy", "nj_square", "nj_particle", "particle_size", "jie_gap")

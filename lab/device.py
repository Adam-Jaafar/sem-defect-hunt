"""Single place where model code obtains its compute device.

The environment variable NJ_DEVICE selects the device: ``cpu`` (default) or
``cuda``. Switching the whole project to a GPU is then one export, e.g.::

    export CUDA_VISIBLE_DEVICES=3 NJ_DEVICE=cuda
"""

from __future__ import annotations

import os

VALID_DEVICES = ("cpu", "cuda")


def device_name() -> str:
    """Return the requested device name, validated."""
    name = os.environ.get("NJ_DEVICE", "cpu").strip().lower() or "cpu"
    if name not in VALID_DEVICES:
        raise ValueError(f"NJ_DEVICE must be one of {VALID_DEVICES}, got {name!r}")
    return name


def get_device():
    """Return a ``torch.device``; fail loudly if CUDA is requested but unavailable."""
    import torch

    name = device_name()
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "NJ_DEVICE=cuda but torch sees no GPU. Check CUDA_VISIBLE_DEVICES "
            "(it is set to an empty string in CPU-only phases)."
        )
    return torch.device(name)


def worker_env() -> dict[str, str]:
    """Environment for CPU worker processes: one BLAS/OpenMP thread each.

    In CPU mode the GPUs are also hidden so no worker grabs one by accident.
    """
    env = {
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    if device_name() == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env

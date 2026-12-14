"""Torch device selection: Apple Silicon MPS when it is available, else CPU."""

from __future__ import annotations

import torch


def get_device() -> torch.device:
    """Return the best available torch device for this machine.

    MPS is the Apple Silicon backend. Machines without it, including this
    Linux CPU environment and any Mac where MPS is disabled, use CPU.
    """
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def describe_device(device: torch.device | None = None) -> str:
    device = get_device() if device is None else device
    if device.type == "mps":
        return "mps (Apple Silicon)"
    if device.type == "cuda":
        return "cuda"
    return "cpu"

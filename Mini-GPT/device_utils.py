"""Shared CPU/CUDA device selection for training and generation."""

import torch


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """Choose CPU/CUDA automatically or validate an explicitly requested device."""
    if device is None or str(device) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    selected_device = torch.device(device)
    if selected_device.type not in {"cpu", "cuda"}:
        raise ValueError("device must be 'cpu', 'cuda', 'auto', or None.")
    if selected_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but it is not available.")
    return selected_device

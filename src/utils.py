"""Small helpers shared by all modules."""
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sync_device(device: torch.device) -> None:
    """Wait for all queued CUDA kernels (needed for honest wall-clock timings)."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)

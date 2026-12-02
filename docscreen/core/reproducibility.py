"""Reproducibility controls for experiments and inference."""

import os
import random

import numpy as np


def set_seed(seed: int = 42) -> None:
    """Set deterministic seeds for Python, NumPy, and available ML backends."""
    if seed < 0:
        raise ValueError("seed must be non-negative")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)

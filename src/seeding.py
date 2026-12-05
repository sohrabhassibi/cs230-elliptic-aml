"""Deterministic seeding for reproducible, CPU-canonical numbers."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed Python, numpy, and torch, and request deterministic kernels.

    CPU is the canonical number source for the project. ``warn_only=True`` keeps
    the run alive if a specific op (e.g. a sparse kernel) has no deterministic
    implementation, rather than crashing; combined with a fixed seed this still
    gives run-to-run stability on CPU.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass

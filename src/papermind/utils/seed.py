"""Random seed helpers for reproducibility."""

from __future__ import annotations

import random

import numpy as np


def set_seed(seed: int) -> None:
    """Set the seed for common Python and NumPy randomness sources."""
    random.seed(seed)
    np.random.seed(seed)

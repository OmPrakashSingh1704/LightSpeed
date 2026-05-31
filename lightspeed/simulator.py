from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PhysicsConfig:
    """Knobs for the physics-aware optical model. Defaults give the ideal (lossless) case."""

    bits: int = 16          # detector ADC resolution
    noise_sigma: float = 0.0  # gaussian detector noise (normalized detector units)
    gamma: float = 1.0      # source/LC intensity nonlinearity exponent (1.0 = linear)
    dark_current: float = 0.0  # additive detector offset (normalized units)
    extinction_ratio: float = float("inf")  # polarizer quality; inf = perfect
    seed: int | None = None


def normalize(W: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Scale W and v into [-1, 1] so they can be encoded as bounded light levels.

    Returns (W_n, v_n, scale) where (W_n @ v_n) * scale == W @ v.
    """
    w_max = float(np.max(np.abs(W))) if W.size else 0.0
    v_max = float(np.max(np.abs(v))) if v.size else 0.0
    w_div = w_max if w_max > 0 else 1.0
    v_div = v_max if v_max > 0 else 1.0
    W_n = W / w_div
    v_n = v / v_div
    scale = w_div * v_div
    return W_n, v_n, scale

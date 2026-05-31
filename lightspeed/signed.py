from __future__ import annotations

import numpy as np


def split_sign(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decompose v = v_pos - v_neg with both parts non-negative (the ± input split)."""
    v_pos = np.clip(v, 0.0, None)
    v_neg = np.clip(-v, 0.0, None)
    return v_pos, v_neg


def weight_to_angle(w: np.ndarray) -> np.ndarray:
    """Map a normalized weight w in [-1, 1] to the LC rotation angle theta with w = cos(2theta)."""
    w = np.clip(w, -1.0, 1.0)
    return 0.5 * np.arccos(w)


def balanced_split(v_channel, w):
    """Per-channel balanced detection: returns (D+, D-) such that D+ - D- = v_channel * w.

    D+ = v * cos^2(theta), D- = v * sin^2(theta); cos^2 - sin^2 = cos(2theta) = w.
    """
    theta = weight_to_angle(np.asarray(w, dtype=float))
    d_plus = np.asarray(v_channel, dtype=float) * np.cos(theta) ** 2
    d_minus = np.asarray(v_channel, dtype=float) * np.sin(theta) ** 2
    return d_plus, d_minus

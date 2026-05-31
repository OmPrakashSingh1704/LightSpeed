from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .signed import split_sign, weight_to_angle
from .types import MacRequest, MacResult


@dataclass(frozen=True)
class PhysicsConfig:
    """Knobs for the physics-aware optical model. Defaults give the ideal (lossless) case."""

    bits: int = 16          # detector ADC resolution
    noise_sigma: float = 0.0  # gaussian detector noise (normalized detector units)
    gamma: float = 1.0      # source/LC intensity nonlinearity exponent (1.0 = linear)
    dark_current: float = 0.0  # additive detector offset (normalized units)
    extinction_ratio: float = float("inf")  # polarizer quality; inf = perfect
    input_full_scale: float = 1.0  # fixed DAC range; inputs are fractions of this and clip beyond it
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


class PhysicalSimulator:
    """Models the optical MAC pipeline: encode -> Malus multiply -> optical sum -> detect.

    Negative inputs use the ± split (two passes); negative weights use balanced detection.
    With an ideal PhysicsConfig the pipeline reduces to exact W @ v.
    """

    name = "simulator"

    def __init__(self, config: PhysicsConfig | None = None) -> None:
        self.config = config or PhysicsConfig()
        self._rng = np.random.default_rng(self.config.seed)

    def _detect(self, summed: np.ndarray, full_scale: float) -> np.ndarray:
        """Detector model: dark current -> quantize -> additive gaussian noise."""
        cfg = self.config
        x = summed + cfg.dark_current
        if cfg.bits < 16 and full_scale > 0:
            levels = (1 << cfg.bits) - 1
            x = np.round(x / full_scale * levels) / levels * full_scale
        if cfg.noise_sigma > 0:
            x = x + self._rng.normal(0.0, cfg.noise_sigma, size=np.shape(x))
        return x

    def _one_pass(self, W_n: np.ndarray, v_pos: np.ndarray) -> np.ndarray:
        """Compute (D+ - D-) per output row for a non-negative input vector."""
        cfg = self.config
        encoded = v_pos ** cfg.gamma  # source/LC intensity nonlinearity

        theta = weight_to_angle(W_n)
        cos2 = np.cos(theta) ** 2
        sin2 = np.sin(theta) ** 2

        if np.isfinite(cfg.extinction_ratio):
            er = cfg.extinction_ratio
            plus_coef = cos2 + sin2 / er   # imperfect polarizer leaks the orthogonal state
            minus_coef = sin2 + cos2 / er
        else:
            plus_coef, minus_coef = cos2, sin2

        d_plus = (plus_coef * encoded).sum(axis=1)
        d_minus = (minus_coef * encoded).sum(axis=1)
        n = W_n.shape[1]
        full_scale = float(n) if n else 1.0
        return self._detect(d_plus, full_scale) - self._detect(d_minus, full_scale)

    def mac(self, request: MacRequest) -> MacResult:
        cfg = self.config
        # Weights auto-fit the modulator's ±1 range (reprogrammed each matrix).
        W = request.W
        w_max = float(np.max(np.abs(W))) if W.size else 0.0
        w_div = w_max if w_max > 0 else 1.0
        W_n = W / w_div
        # Inputs pass through a FIXED-range DAC: fractions of input_full_scale, clipped beyond it.
        ifs = cfg.input_full_scale
        v_n = np.clip(request.v, -ifs, ifs) / ifs
        scale = w_div * ifs
        v_pos, v_neg = split_sign(v_n)
        out = self._one_pass(W_n, v_pos) - self._one_pass(W_n, v_neg)
        return MacResult(value=out * scale, backend=self.name, passes=2)

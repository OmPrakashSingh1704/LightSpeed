from __future__ import annotations

from typing import Callable

import numpy as np

from .types import Backend, MacRequest, MacResult


def _measure_response(backend: Backend, requested: np.ndarray) -> np.ndarray:
    """Send each requested level through a 1x1 identity weight, record measured output."""
    measured = np.empty_like(requested)
    for i, x in enumerate(requested):
        res = backend.mac(MacRequest(W=np.array([[1.0]]), v=np.array([float(x)])))
        measured[i] = res.value[0]
    return measured


def build_input_precompensation(
    backend: Backend, points: int = 33
) -> Callable[[np.ndarray], np.ndarray]:
    """Return pre(desired) -> input_to_send so that measured(input_to_send) ~= desired.

    Built by sweeping inputs, normalizing the measured curve to [0, 1], then inverting it.
    """
    requested = np.linspace(0.0, 1.0, points)
    measured = _measure_response(backend, requested)

    span = measured[-1] - measured[0]
    if abs(span) < 1e-12:
        normalized = requested.copy()
    else:
        normalized = (measured - measured[0]) / span
    normalized = np.clip(normalized, 0.0, 1.0)

    def pre(desired: np.ndarray) -> np.ndarray:
        desired = np.clip(np.asarray(desired, dtype=float), 0.0, 1.0)
        # invert: find the requested input whose normalized measurement equals `desired`
        return np.interp(desired, normalized, requested)

    return pre


class CalibratedBackend:
    """Wraps a backend, pre-distorting the input vector to linearize the device response."""

    def __init__(self, backend: Backend, precomp: Callable[[np.ndarray], np.ndarray]) -> None:
        self._backend = backend
        self._precomp = precomp
        self.name = f"calibrated({backend.name})"

    def mac(self, request: MacRequest) -> MacResult:
        # Inputs are fractions of the fixed DAC full-scale; pre-distort each magnitude
        # directly (no per-request renormalization, which would mask the nonlinearity).
        v = request.v
        corrected = np.sign(v) * self._precomp(np.abs(v))
        inner = self._backend.mac(MacRequest(W=request.W, v=corrected))
        return MacResult(value=inner.value, backend=self.name, passes=inner.passes)

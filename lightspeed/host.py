from __future__ import annotations

import numpy as np

from .ideal import IdealBackend
from .types import Backend, MacRequest, MacResult


class Host:
    """Front-end orchestrator: scales inputs into the device DAC range, drives a backend,
    and scores it against a reference."""

    def __init__(self, backend: Backend, reference: Backend | None = None) -> None:
        self._backend = backend
        self._reference = reference or IdealBackend()

    def _scaled_mac(self, W: np.ndarray, v: np.ndarray) -> MacResult:
        vmax = float(np.max(np.abs(v))) if v.size else 0.0
        vdiv = vmax if vmax > 0 else 1.0
        res = self._backend.mac(MacRequest(W=W, v=v / vdiv))
        return MacResult(value=res.value * vdiv, backend=res.backend, passes=res.passes)

    def compute(self, W: np.ndarray, v: np.ndarray) -> MacResult:
        return self._scaled_mac(np.asarray(W, dtype=float), np.asarray(v, dtype=float))

    def relative_error(self, W: np.ndarray, v: np.ndarray) -> float:
        W = np.asarray(W, dtype=float)
        v = np.asarray(v, dtype=float)
        got = self._scaled_mac(W, v).value
        ref = self._reference.mac(MacRequest(W=W, v=v)).value
        denom = np.linalg.norm(ref)
        if denom == 0:
            return float(np.linalg.norm(got - ref))
        return float(np.linalg.norm(got - ref) / denom)

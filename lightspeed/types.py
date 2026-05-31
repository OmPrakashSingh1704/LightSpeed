from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class MacRequest:
    """A matrix-vector multiply request: result = W @ v."""

    W: np.ndarray  # shape (m, n)
    v: np.ndarray  # shape (n,)

    def __post_init__(self) -> None:
        if self.W.ndim != 2:
            raise ValueError("W must be 2-D")
        if self.v.ndim != 1:
            raise ValueError("v must be 1-D")
        if self.W.shape[1] != self.v.shape[0]:
            raise ValueError(
                f"shape mismatch: W{self.W.shape} @ v{self.v.shape}"
            )


@dataclass(frozen=True)
class MacResult:
    """Result of a MAC plus metadata about how it was produced."""

    value: np.ndarray  # shape (m,)
    backend: str
    passes: int = 1  # optical passes used (the ± split uses 2)


class Backend(Protocol):
    """Anything that can compute W @ v. Simulator and hardware are interchangeable."""

    name: str

    def mac(self, request: MacRequest) -> MacResult: ...

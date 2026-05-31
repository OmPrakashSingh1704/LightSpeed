from __future__ import annotations

from .types import MacRequest, MacResult


class IdealBackend:
    """Exact W @ v in floating point — the correctness reference."""

    name = "ideal"

    def mac(self, request: MacRequest) -> MacResult:
        return MacResult(value=request.W @ request.v, backend=self.name)

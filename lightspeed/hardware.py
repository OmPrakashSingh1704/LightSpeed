from __future__ import annotations

from typing import Protocol

import numpy as np

from .protocol import pack_vector, unpack_vector
from .types import Backend, MacRequest, MacResult


class Transport(Protocol):
    """A byte link to a compute device. A real FPGA serial driver implements this."""

    def exchange(self, payload: bytes, rows: int, cols: int) -> bytes:
        """Send an encoded request (flattened W then v) and return encoded result bytes."""
        ...


class LoopbackTransport:
    """In-software transport: decodes the request, runs a simulator, re-encodes the result.

    Stands in for the FPGA + optics so the whole control loop is testable without hardware.
    """

    def __init__(self, backend: Backend, bits: int, vmax: float) -> None:
        self._backend = backend
        self._bits = bits
        self._vmax = vmax

    def exchange(self, payload: bytes, rows: int, cols: int) -> bytes:
        flat = unpack_vector(payload, count=rows * cols + cols, bits=self._bits, vmax=self._vmax)
        W = flat[: rows * cols].reshape(rows, cols)
        v = flat[rows * cols:]
        result = self._backend.mac(MacRequest(W=W, v=v))
        # result can exceed vmax (it is a sum); encode against a result-scaled range
        return pack_vector(result.value, bits=self._bits, vmax=self._vmax * cols)


class HardwareBackend:
    """Backend that talks to a device through a Transport using the serial codec."""

    name = "hardware"

    def __init__(self, transport: Transport, bits: int, vmax: float) -> None:
        self._transport = transport
        self._bits = bits
        self._vmax = vmax

    def mac(self, request: MacRequest) -> MacResult:
        rows, cols = request.W.shape
        # The codec clips to [-vmax, vmax]; reject data that would be silently clipped.
        data_range = max(
            float(np.max(np.abs(request.W))) if request.W.size else 0.0,
            float(np.max(np.abs(request.v))) if request.v.size else 0.0,
        )
        if data_range > self._vmax:
            raise ValueError(
                f"vmax={self._vmax} too small for data range {data_range}; "
                "increase vmax so the codec does not clip W or v"
            )
        payload = pack_vector(
            np.concatenate([request.W.reshape(-1), request.v]),
            bits=self._bits,
            vmax=self._vmax,
        )
        reply = self._transport.exchange(payload, rows=rows, cols=cols)
        value = unpack_vector(reply, count=rows, bits=self._bits, vmax=self._vmax * cols)
        return MacResult(value=value, backend=self.name, passes=2)

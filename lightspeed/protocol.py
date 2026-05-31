from __future__ import annotations

import struct

import numpy as np


def encode_value(x: float, bits: int, vmax: float) -> int:
    """Map a float in [-vmax, vmax] to an unsigned integer code of `bits` width (clamped)."""
    levels = 1 << bits
    x = max(-vmax, min(vmax, float(x)))
    norm = (x + vmax) / (2 * vmax)  # -> [0, 1]
    return min(int(round(norm * levels)), levels - 1)


def decode_code(code: int, bits: int, vmax: float) -> float:
    """Inverse of encode_value."""
    levels = 1 << bits
    if code == 0:
        return -vmax
    if code == levels - 1:
        return vmax
    norm = code / levels  # [0, 1)
    return norm * (2 * vmax) - vmax


def pack_vector(v: np.ndarray, bits: int, vmax: float) -> bytes:
    """Serialize a vector as a sequence of little-endian uint32 codes (one per element)."""
    codes = [encode_value(float(x), bits=bits, vmax=vmax) for x in v]
    return struct.pack(f"<{len(codes)}I", *codes)


def unpack_vector(blob: bytes, count: int, bits: int, vmax: float) -> np.ndarray:
    """Deserialize `count` uint32 codes back into a float vector."""
    codes = struct.unpack(f"<{count}I", blob)
    return np.array([decode_code(c, bits=bits, vmax=vmax) for c in codes])

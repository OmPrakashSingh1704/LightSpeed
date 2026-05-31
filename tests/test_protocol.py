import numpy as np
import pytest

from lightspeed.protocol import encode_value, decode_code, pack_vector, unpack_vector


def test_encode_decode_roundtrip_within_quantization():
    bits, vmax = 12, 4.0
    for x in (-4.0, -1.5, 0.0, 0.7, 3.99):
        code = encode_value(x, bits=bits, vmax=vmax)
        back = decode_code(code, bits=bits, vmax=vmax)
        assert abs(back - x) <= vmax / (2 ** bits)


def test_encode_clamps_out_of_range():
    code_hi = encode_value(99.0, bits=8, vmax=1.0)
    code_lo = encode_value(-99.0, bits=8, vmax=1.0)
    assert decode_code(code_hi, bits=8, vmax=1.0) == pytest.approx(1.0, abs=1e-6)
    assert decode_code(code_lo, bits=8, vmax=1.0) == pytest.approx(-1.0, abs=1e-6)


def test_pack_unpack_vector_roundtrip():
    v = np.array([-2.0, 0.0, 1.25, 3.5])
    blob = pack_vector(v, bits=12, vmax=4.0)
    assert isinstance(blob, (bytes, bytearray))
    out = unpack_vector(blob, count=len(v), bits=12, vmax=4.0)
    np.testing.assert_allclose(out, v, atol=4.0 / (2 ** 12))

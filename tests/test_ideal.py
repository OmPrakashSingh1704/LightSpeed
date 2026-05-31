import numpy as np

from lightspeed.ideal import IdealBackend
from lightspeed.types import MacRequest


def test_ideal_computes_exact_matrix_vector():
    W = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    v = np.array([7.0, 8.0, 9.0])
    res = IdealBackend().mac(MacRequest(W=W, v=v))
    np.testing.assert_allclose(res.value, W @ v)
    assert res.backend == "ideal"


def test_ideal_handles_negative_values_exactly():
    W = np.array([[1.0, -2.0], [-3.0, 4.0]])
    v = np.array([3.0, -5.0])
    res = IdealBackend().mac(MacRequest(W=W, v=v))
    np.testing.assert_allclose(res.value, W @ v)

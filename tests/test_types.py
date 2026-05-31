import numpy as np
import pytest

from lightspeed.types import MacRequest, MacResult


def test_macrequest_accepts_valid_shapes():
    req = MacRequest(W=np.eye(3), v=np.array([1.0, 2.0, 3.0]))
    assert req.W.shape == (3, 3)
    assert req.v.shape == (3,)


def test_macrequest_rejects_dim_mismatch():
    with pytest.raises(ValueError, match="shape mismatch"):
        MacRequest(W=np.ones((2, 3)), v=np.ones(4))


def test_macrequest_rejects_non_2d_W():
    with pytest.raises(ValueError, match="W must be 2-D"):
        MacRequest(W=np.ones(3), v=np.ones(3))


def test_macresult_defaults_to_one_pass():
    res = MacResult(value=np.array([1.0]), backend="ideal")
    assert res.passes == 1

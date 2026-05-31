import numpy as np

from lightspeed.host import Host
from lightspeed.ideal import IdealBackend
from lightspeed.simulator import PhysicalSimulator, PhysicsConfig


def test_host_compute_returns_backend_result():
    host = Host(PhysicalSimulator(PhysicsConfig()))
    W = np.array([[1.0, -2.0], [3.0, 4.0]])
    v = np.array([2.0, 1.0])
    res = host.compute(W, v)
    np.testing.assert_allclose(res.value, W @ v, atol=1e-6)


def test_host_relative_error_is_zero_for_ideal_backend():
    host = Host(IdealBackend())
    W = np.array([[1.0, 2.0], [3.0, 4.0]])
    v = np.array([1.0, 1.0])
    assert host.relative_error(W, v) == 0.0


def test_host_relative_error_grows_with_noise():
    clean = Host(PhysicalSimulator(PhysicsConfig()))
    noisy = Host(PhysicalSimulator(PhysicsConfig(noise_sigma=0.05, seed=3)))
    W = np.array([[1.0, 1.0], [1.0, 1.0]])
    v = np.array([1.0, 1.0])
    assert noisy.relative_error(W, v) > clean.relative_error(W, v)

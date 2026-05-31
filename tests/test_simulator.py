import numpy as np

from lightspeed.simulator import PhysicsConfig, normalize


def test_physics_config_defaults_are_ideal():
    cfg = PhysicsConfig()
    assert cfg.bits >= 16
    assert cfg.noise_sigma == 0.0
    assert cfg.gamma == 1.0
    assert cfg.dark_current == 0.0
    assert np.isinf(cfg.extinction_ratio)


def test_normalize_scales_into_unit_range_and_recovers():
    W = np.array([[2.0, -4.0], [6.0, -8.0]])
    v = np.array([3.0, -5.0])
    W_n, v_n, scale = normalize(W, v)
    assert np.max(np.abs(W_n)) <= 1.0 + 1e-12
    assert np.max(np.abs(v_n)) <= 1.0 + 1e-12
    np.testing.assert_allclose((W_n @ v_n) * scale, W @ v)


def test_normalize_handles_all_zero_inputs():
    W_n, v_n, scale = normalize(np.zeros((2, 2)), np.zeros(2))
    assert np.all(W_n == 0)
    assert scale == 0.0 or np.isfinite(scale)


from lightspeed.simulator import PhysicalSimulator
from lightspeed.types import MacRequest


def test_simulator_ideal_config_matches_exact_product():
    W = np.array([[1.0, -2.0, 3.0], [-4.0, 5.0, -6.0]])
    v = np.array([3.0, -5.0, 2.0])
    sim = PhysicalSimulator(PhysicsConfig())  # ideal defaults
    res = sim.mac(MacRequest(W=W, v=v))
    np.testing.assert_allclose(res.value, W @ v, atol=1e-9)
    assert res.backend == "simulator"
    assert res.passes == 2  # ± input split


def test_simulator_reports_two_passes():
    sim = PhysicalSimulator(PhysicsConfig())
    res = sim.mac(MacRequest(W=np.eye(2), v=np.array([1.0, 1.0])))
    assert res.passes == 2


def test_quantization_introduces_bounded_error():
    W = np.array([[1.0, 0.5], [0.25, 1.0]])
    v = np.array([1.0, 1.0])
    coarse = PhysicalSimulator(PhysicsConfig(bits=4))
    res = coarse.mac(MacRequest(W=W, v=v))
    exact = W @ v
    err = np.max(np.abs(res.value - exact))
    assert err > 0.0
    assert err < 0.5


def test_more_bits_means_less_error():
    W = np.array([[1.0, 0.5], [0.25, 1.0]])
    v = np.array([1.0, 1.0])
    req = MacRequest(W=W, v=v)
    exact = W @ v
    err4 = np.max(np.abs(PhysicalSimulator(PhysicsConfig(bits=4)).mac(req).value - exact))
    err10 = np.max(np.abs(PhysicalSimulator(PhysicsConfig(bits=10)).mac(req).value - exact))
    assert err10 < err4

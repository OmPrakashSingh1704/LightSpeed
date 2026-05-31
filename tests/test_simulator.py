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

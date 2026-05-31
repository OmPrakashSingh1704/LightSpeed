import numpy as np

from lightspeed.calibration import build_input_precompensation, CalibratedBackend
from lightspeed.simulator import PhysicalSimulator, PhysicsConfig
from lightspeed.types import MacRequest


def test_precompensation_is_monotonic_and_bounded():
    sim = PhysicalSimulator(PhysicsConfig(gamma=2.0))
    comp = build_input_precompensation(sim, points=33)
    xs = np.linspace(0, 1, 50)
    ys = comp(xs)
    assert np.all(ys >= -1e-9) and np.all(ys <= 1 + 1e-9)
    assert np.all(np.diff(comp(np.linspace(0, 1, 50))) >= -1e-9)  # non-decreasing


def test_calibrated_backend_beats_uncalibrated_on_nonlinear_device():
    sim = PhysicalSimulator(PhysicsConfig(gamma=2.0))
    W = np.array([[1.0, 1.0], [1.0, 1.0]])
    v = np.array([0.5, 0.5])
    req = MacRequest(W=W, v=v)
    exact = W @ v

    raw_err = np.max(np.abs(sim.mac(req).value - exact))
    cal = CalibratedBackend(sim, build_input_precompensation(sim, points=65))
    cal_err = np.max(np.abs(cal.mac(req).value - exact))

    assert cal_err < raw_err
    assert cal.name == "calibrated(simulator)"


def test_calibration_is_noop_for_linear_device():
    sim = PhysicalSimulator(PhysicsConfig())  # gamma == 1
    comp = build_input_precompensation(sim, points=17)
    xs = np.linspace(0, 1, 20)
    np.testing.assert_allclose(comp(xs), xs, atol=1e-6)

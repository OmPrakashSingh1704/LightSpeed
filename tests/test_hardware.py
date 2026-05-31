import numpy as np

from lightspeed.hardware import HardwareBackend, LoopbackTransport
from lightspeed.simulator import PhysicalSimulator, PhysicsConfig
from lightspeed.types import MacRequest


def test_hardware_backend_over_loopback_matches_simulator():
    sim = PhysicalSimulator(PhysicsConfig(bits=12))
    transport = LoopbackTransport(sim, bits=12, vmax=8.0)
    hw = HardwareBackend(transport, bits=12, vmax=8.0)

    W = np.array([[1.0, -2.0], [3.0, 1.0]])
    v = np.array([0.5, -0.25])  # in-range DAC inputs
    req = MacRequest(W=W, v=v)

    hw_res = hw.mac(req)
    sim_res = sim.mac(req)
    np.testing.assert_allclose(hw_res.value, sim_res.value, atol=8.0 / (2 ** 12) * 8)
    assert hw_res.backend == "hardware"


def test_hardware_backend_roundtrips_negative_and_zero():
    sim = PhysicalSimulator(PhysicsConfig(bits=12))
    transport = LoopbackTransport(sim, bits=12, vmax=8.0)
    hw = HardwareBackend(transport, bits=12, vmax=8.0)
    res = hw.mac(MacRequest(W=np.array([[1.0, 1.0]]), v=np.array([-0.5, 0.0])))
    np.testing.assert_allclose(res.value, np.array([-0.5]), atol=0.05)

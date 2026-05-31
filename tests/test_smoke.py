import lightspeed


def test_version_exposed():
    assert isinstance(lightspeed.__version__, str)
    assert lightspeed.__version__


def test_public_exports_available():
    from lightspeed import (
        Host,
        IdealBackend,
        PhysicalSimulator,
        PhysicsConfig,
        MacRequest,
        MacResult,
    )

    assert all(
        x is not None
        for x in (Host, IdealBackend, PhysicalSimulator, PhysicsConfig, MacRequest, MacResult)
    )

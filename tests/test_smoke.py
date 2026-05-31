import lightspeed


def test_version_exposed():
    assert isinstance(lightspeed.__version__, str)
    assert lightspeed.__version__

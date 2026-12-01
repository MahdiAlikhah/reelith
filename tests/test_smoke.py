from reelith import _engine


def test_extension_imports():
    assert _engine.version() == "0.0.1"

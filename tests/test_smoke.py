"""Smoke test: proves pytest runs and the package is importable."""

import shortsforge


def test_package_imports_and_has_version() -> None:
    assert isinstance(shortsforge.__version__, str)
    assert shortsforge.__version__ == "0.1.0"

from __future__ import annotations

import types

import pytest

import mmops


def _pyo3_is_compiled() -> bool:
    """Return True when the compiled `mmops._pyo3` extension is importable.

    A source install without a Rust toolchain exposes a placeholder instance
    instead; the real extension is a ``types.ModuleType``.
    """

    module = getattr(mmops, "_pyo3", None)
    return isinstance(module, types.ModuleType)


@pytest.mark.skipif(
    not _pyo3_is_compiled(),
    reason="mmops._pyo3 extension is not compiled; build with a Rust toolchain",
)
def test_pyo3_hello_returns_recognizable_string() -> None:
    assert mmops._pyo3.hello("world") == "hello from mmops pyo3, world"


@pytest.mark.skipif(
    not _pyo3_is_compiled(),
    reason="mmops._pyo3 extension is not compiled; build with a Rust toolchain",
)
def test_pyo3_hello_round_trips_arbitrary_input() -> None:
    assert mmops._pyo3.hello("daft") == "hello from mmops pyo3, daft"


@pytest.mark.skipif(
    _pyo3_is_compiled(),
    reason="mmops._pyo3 extension is compiled; placeholder fallback is inactive",
)
def test_pyo3_missing_falls_back_to_readable_import_error() -> None:
    with pytest.raises(ImportError, match="unavailable"):
        _ = mmops._pyo3.hello

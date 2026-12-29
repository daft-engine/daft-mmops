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
    not _pyo3_is_compiled(),
    reason="mmops._pyo3 extension is not compiled; build with a Rust toolchain",
)
def test_pyo3_special_characters_filter_arrow_returns_arrow_bitmaps() -> None:
    import pyarrow as pa

    values = pa.array(["hello", "abc!", "中。"], type=pa.string())
    validity_buffer, offsets_buffer, data_buffer = values.buffers()[:3]

    def view(buffer: pa.Buffer | None) -> memoryview:
        return memoryview(b"") if buffer is None else memoryview(buffer).cast("B")

    values_bytes, validity_bytes, null_count = (
        mmops._pyo3.special_characters_filter_arrow(
            view(data_buffer),
            view(offsets_buffer),
            None if validity_buffer is None else view(validity_buffer),
            values.offset,
            len(values),
            False,
            0.0,
            0.25,
        )
    )

    assert values_bytes == b"\x03"
    assert validity_bytes is None
    assert null_count == 0


@pytest.mark.skipif(
    _pyo3_is_compiled(),
    reason="mmops._pyo3 extension is compiled; placeholder fallback is inactive",
)
def test_pyo3_missing_falls_back_to_readable_import_error() -> None:
    with pytest.raises(ImportError, match="unavailable"):
        _ = mmops._pyo3.hello

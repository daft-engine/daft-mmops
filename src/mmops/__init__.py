"""Multimodal data processing operators and their authoring SDK."""

from ._decorators import batch, operator, row
from ._definitions import (
    BatchOutputError,
    DaftCompatibilityError,
    DefinitionError,
    EntrypointDefinition,
    MmopsError,
    OperatorDefinition,
    Resources,
)

__all__ = [
    "BatchOutputError",
    "DaftCompatibilityError",
    "DefinitionError",
    "EntrypointDefinition",
    "MmopsError",
    "OperatorDefinition",
    "Resources",
    "batch",
    "operator",
    "row",
]

# Native extension activation: _pyo3 ships with the default wheel and is loaded
# on import. A source install without compiled Rust artifacts may lack it; in
# that case bind a placeholder that raises a readable ImportError on attribute
# access, instead of crashing `import mmops` or silently exposing None.
_NATIVE_PYO3_UNAVAILABLE = (
    "mmops PyO3 extension `_pyo3` is unavailable; install a prebuilt "
    "daft-mmops wheel, or build the Rust extension locally (requires a Rust "
    "toolchain) so the PyO3 module can be imported."
)


class _Pyo3Unavailable:
    """Placeholder for `mmops._pyo3` when the PyO3 extension is missing."""

    def __getattr__(self, name):
        raise ImportError(_NATIVE_PYO3_UNAVAILABLE)


try:
    from . import _pyo3 as _pyo3
except ImportError:
    _pyo3 = _Pyo3Unavailable()

//! PyO3 bindings for mmops native kernels.
//!
//! Exposes the `mmops._pyo3` extension: the framework smoke function `hello`
//! plus the Arrow-string-buffer binding backing
//! `mmops.operators.text.special_characters_filter`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use mmops_kernel_text::{
    ArrowStringBuffers, special_characters_filter_arrow as run_special_characters_filter,
};

/// Smoke function: returns a recognizable string to confirm the extension is
/// loaded and Python <-> Rust argument marshalling works.
#[pyfunction]
fn hello(name: &str) -> String {
    format!("hello from mmops pyo3, {name}")
}

/// A byte buffer that is either borrowed from Python (PyArrow `pa.Buffer`
/// exposing `address`/`size`) or copied from another bytes-like object.
enum BufferSource {
    Borrowed { ptr: usize, len: usize },
    Owned(Vec<u8>),
}

impl BufferSource {
    fn borrowed(ptr: usize, len: usize) -> Self {
        if len == 0 {
            Self::Owned(Vec::new())
        } else {
            Self::Borrowed { ptr, len }
        }
    }

    /// # Safety
    /// Borrowed sources must stay alive and readable for the duration of the
    /// returned slice; the Python caller keeps the source buffers referenced
    /// until this synchronous binding returns.
    #[inline]
    unsafe fn as_slice(&self) -> &[u8] {
        match self {
            Self::Borrowed { ptr, len } => {
                // SAFETY: guaranteed by the caller's contract.
                unsafe { std::slice::from_raw_parts(*ptr as *const u8, *len) }
            }
            Self::Owned(bytes) => bytes.as_slice(),
        }
    }
}

/// Resolve a Python byte buffer into a source usable without the GIL.
///
/// PyArrow `pa.Buffer` objects expose `address` and `size`, which gives a
/// zero-copy view that stays valid while the Python object is alive. The
/// buffer protocol itself is unavailable under `abi3-py310`, so other
/// bytes-like objects (for example `memoryview`) fall back to a `bytes()`
/// copy.
fn buffer_source(py: Python<'_>, obj: &Bound<'_, PyAny>, name: &str) -> PyResult<BufferSource> {
    if let (Ok(address), Ok(size)) = (
        obj.getattr("address")
            .and_then(|value| value.extract::<usize>()),
        obj.getattr("size").and_then(|value| value.extract::<usize>()),
    ) {
        return Ok(BufferSource::borrowed(address, size));
    }

    let bytes = py
        .get_type::<PyBytes>()
        .call1((obj,))
        .map_err(|e| PyValueError::new_err(format!("expected a {name} byte buffer: {e}")))?;
    let bytes = bytes
        .cast::<PyBytes>()
        .map_err(|e| PyValueError::new_err(format!("expected a {name} byte buffer: {e}")))?;
    Ok(BufferSource::Owned(bytes.as_bytes().to_vec()))
}

/// Evaluate the `special_characters_filter` keep mask directly from Arrow
/// string buffers.
///
/// `data`, `offsets`, and optional `validity` are byte buffers taken from a
/// `string` or `large_string` Arrow array. PyArrow `pa.Buffer` objects are
/// read zero-copy through their `address`/`size` attributes; other bytes-like
/// objects (for example `memoryview(pa.Buffer).cast("B")`) are copied. Returns
/// `(values_bytes, validity_bytes_or_None, null_count)` where both bitmaps use
/// Arrow's LSB-first layout. Non-null rows are validated as UTF-8 and invalid
/// bytes raise `ValueError`. The GIL is released while the kernel runs.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn special_characters_filter_arrow<'py>(
    py: Python<'py>,
    data: &Bound<'_, PyAny>,
    offsets: &Bound<'_, PyAny>,
    validity: Option<&Bound<'_, PyAny>>,
    array_offset: usize,
    num_rows: usize,
    large_offsets: bool,
    min_ratio: f64,
    max_ratio: f64,
) -> PyResult<(Bound<'py, PyBytes>, Option<Bound<'py, PyBytes>>, usize)> {
    let data_buf = buffer_source(py, data, "data")?;
    let offsets_buf = buffer_source(py, offsets, "offsets")?;
    let validity_buf = match validity {
        Some(obj) => Some(buffer_source(py, obj, "validity")?),
        None => None,
    };

    let mask = py
        .detach(move || {
            // SAFETY: the Python buffer objects are still referenced by the
            // caller for the duration of this synchronous binding, and the
            // Python layer only passes immutable PyArrow buffers. Non-empty
            // borrowed slices use addresses and lengths read from `pa.Buffer`.
            let data_slice = unsafe { data_buf.as_slice() };
            let offsets_slice = unsafe { offsets_buf.as_slice() };
            let validity_slice = validity_buf
                .as_ref()
                .map(|buf| unsafe { buf.as_slice() });
            let buffers = ArrowStringBuffers {
                data: data_slice,
                offsets: offsets_slice,
                validity: validity_slice,
                array_offset,
                num_rows,
                large_offsets,
            };
            run_special_characters_filter(&buffers, min_ratio, max_ratio)
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let values = PyBytes::new(py, &mask.values);
    let validity = mask
        .validity
        .as_deref()
        .map(|bits| PyBytes::new(py, bits));
    Ok((values, validity, mask.null_count))
}

#[pymodule]
fn _pyo3(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(hello, m)?)?;
    m.add_function(wrap_pyfunction!(special_characters_filter_arrow, m)?)?;
    Ok(())
}

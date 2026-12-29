//! Shared Arrow string-buffer ABI layer used by every text kernel.
//!
//! This module owns the error type, the zero-copy buffer view and the boolean
//! keep-mask result that cross the PyO3 boundary. It carries no operator
//! semantics: a kernel validates the buffers through
//! [`validate_string_buffers`], decodes rows with [`read_offset`], and maps
//! each row to its output bitmap.

use std::fmt;

/// Error returned by an Arrow entry point, converted to `ValueError` by the
/// PyO3 binding layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub String);

impl Error {
    /// Construct an error from any value convertible into a [`String`].
    pub fn new(msg: impl Into<String>) -> Self {
        Error(msg.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

/// Arrow string buffers accepted by the text kernels.
///
/// Buffers must come from a PyArrow `string` or `large_string` array. The
/// validity bitmap, when present, uses Arrow's LSB-first layout and shares the
/// array's `array_offset`; offsets and validity buffers may cover a longer base
/// array than the sliced view represented by `array_offset` and `num_rows`.
/// Buffers are not trusted to hold valid UTF-8: kernels validate the rows they
/// access and return an error instead of decoding unchecked.
#[derive(Debug, Clone, Copy)]
pub struct ArrowStringBuffers<'a> {
    /// Value data buffer, or `&[]` for an empty array.
    pub data: &'a [u8],
    /// Raw Arrow offsets buffer (little-endian `i32` or `i64` entries).
    pub offsets: &'a [u8],
    /// Raw Arrow validity bitmap (LSB-first), if the array has one.
    pub validity: Option<&'a [u8]>,
    /// Logical offset of the sliced Arrow array.
    pub array_offset: usize,
    /// Number of rows in the sliced Arrow array.
    pub num_rows: usize,
    /// `true` for `large_string` (64-bit offsets), `false` for `string`.
    pub large_offsets: bool,
}

/// LSB-first boolean keep-mask produced by filter-style text kernels.
///
/// `values` has one bit per row and is zero for null rows. `validity` is
/// `None` when the input batch contains no nulls; otherwise it has one bit per
/// row where `1` marks a non-null output row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FilterMask {
    /// LSB-first boolean values bitmap with one bit per row.
    pub values: Vec<u8>,
    /// LSB-first validity bitmap; `None` when the filter output has no nulls.
    pub validity: Option<Vec<u8>>,
    /// Number of null rows in the output.
    pub null_count: usize,
}

/// Validate the offsets and validity buffer lengths for a sliced string view.
///
/// Returns the offset entry width in bytes (`4` for `string`, `8` for
/// `large_string`) so kernels can decode rows with [`read_offset`].
pub(crate) fn validate_string_buffers(buffers: &ArrowStringBuffers<'_>) -> Result<usize, Error> {
    let num_rows = buffers.num_rows;
    let width = if buffers.large_offsets { 8 } else { 4 };
    let row_end = buffers
        .array_offset
        .checked_add(num_rows)
        .ok_or_else(|| Error::new("Arrow string row range overflows usize"))?;
    let offset_count = row_end
        .checked_add(1)
        .ok_or_else(|| Error::new("Arrow string offsets count overflows usize"))?;
    let offset_bytes = offset_count
        .checked_mul(width)
        .ok_or_else(|| Error::new("Arrow string offsets byte length overflows usize"))?;
    if buffers.offsets.len() < offset_bytes {
        return Err(Error::new(format!(
            "Arrow string offsets buffer is too short: need {offset_bytes} bytes for \
             {num_rows} rows at array offset {}, got {}",
            buffers.array_offset,
            buffers.offsets.len()
        )));
    }
    if let Some(validity) = buffers.validity {
        let validity_bytes = row_end.div_ceil(8);
        if validity.len() < validity_bytes {
            return Err(Error::new(format!(
                "Arrow string validity buffer is too short: need {validity_bytes} bytes for \
                 {num_rows} rows at array offset {}, got {}",
                buffers.array_offset,
                validity.len()
            )));
        }
    }
    Ok(width)
}

/// Decode one little-endian Arrow offset entry at `index`.
pub(crate) fn read_offset(
    offsets: &[u8],
    index: usize,
    width: usize,
    row: usize,
) -> Result<usize, Error> {
    let start = index * width;
    let raw = if width == 8 {
        let mut raw = [0u8; 8];
        raw.copy_from_slice(&offsets[start..start + 8]);
        i64::from_le_bytes(raw)
    } else {
        let mut raw = [0u8; 4];
        raw.copy_from_slice(&offsets[start..start + 4]);
        i32::from_le_bytes(raw) as i64
    };
    if raw < 0 {
        return Err(Error::new(format!(
            "Arrow string offset for row {row} is negative: {raw}"
        )));
    }
    usize::try_from(raw).map_err(|_| {
        Error::new(format!(
            "Arrow string offset for row {row} exceeds addressable size: {raw}"
        ))
    })
}

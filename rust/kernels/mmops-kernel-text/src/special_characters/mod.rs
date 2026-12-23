//! Special-character filter kernel.
//!
//! Exposes a zero-copy Arrow-string-buffer entry point
//! ([`special_characters_filter_arrow`]) and a single-text classifier
//! ([`count_specials_and_chars`]) implementing the `special_characters_filter`
//! semantics:
//!
//! - a text is kept when `min_ratio <= special_ratio <= max_ratio` (closed interval);
//! - `special_ratio = special_codepoints / codepoint_count`, with `0.0` for empty text;
//! - null rows stay null in the output keep-mask (strict 1:1 cardinality).
//!
//! Non-ASCII character membership is backed by the generated bitmap in
//! [`data`] (fixed single-codepoint set + emoji 2.2.0 single codepoints). All
//! AArch64 algorithm and NEON work lives behind `#[cfg(target_arch = "aarch64")]`
//! in the `neon` module; other targets use the plain scalar reference below.

mod data;

#[cfg(target_arch = "aarch64")]
mod neon;

#[cfg(test)]
mod tests;

use super::arrow::{ArrowStringBuffers, Error, FilterMask, read_offset, validate_string_buffers};

/// ASCII special-character predicate: `string.punctuation ∪ digits ∪ whitespace`.
///
/// Python `string.whitespace` includes VT (`0x0B`), which Rust's ASCII
/// whitespace helpers omit, so the whitespace range is explicit here. The range
/// form is also what the NEON interval classifier in `neon` mirrors.
#[inline]
pub(crate) fn is_ascii_special_byte(b: u8) -> bool {
    (0x09..=0x0D).contains(&b)
        || b == 0x20
        || (0x21..=0x7E).contains(&b) && !(b.is_ascii_uppercase() || b.is_ascii_lowercase())
}

/// Single-codepoint membership for non-ASCII special characters.
///
/// BMP codepoints go through `BMP_PAGE_INDEX` (`0xFF` marks an empty page) and
/// `BMP_PAGE_BITS` (32 bytes per page); supplementary codepoints only exist in
/// the `0x1F000..=0x1FBFF` emoji window covered by `SUPP_BITS`.
#[inline]
pub(crate) fn is_non_ascii_special(cp: u32) -> bool {
    match cp {
        0x80..=0xFFFF => {
            let idx = cp - 0x80;
            let page = data::BMP_PAGE_INDEX[(idx >> 8) as usize];
            if page == 0xFF {
                return false;
            }
            let offset = (idx & 0xFF) as usize;
            let byte = data::BMP_PAGE_BITS[(page as usize) * 32 + (offset >> 3)];
            (byte >> (offset & 7)) & 1 != 0
        }
        0x1F000..=0x1FBFF => {
            let idx = (cp - 0x1F000) as usize;
            let byte = data::SUPP_BITS[idx >> 3];
            (byte >> (idx & 7)) & 1 != 0
        }
        _ => false,
    }
}

/// Single-codepoint membership in the full special-character set.
///
/// Kept for the crate's parity tests; production paths classify ASCII bytes and
/// non-ASCII codepoints separately to stay SIMD-friendly.
#[cfg(test)]
#[inline]
fn is_special_codepoint(cp: u32) -> bool {
    if cp < 0x80 {
        is_ascii_special_byte(cp as u8)
    } else {
        is_non_ascii_special(cp)
    }
}

/// Plain scalar reference: count `(special_codepoints, codepoint_count)` of a
/// valid UTF-8 string.
///
/// This is the fallback for non-AArch64 targets and non-ASIMD CPUs, the short
/// string path on AArch64 (measured faster than the byte-stepping tail on
/// AArch64), and the parity anchor for the AArch64 block pipeline.
fn count_specials_and_chars_scalar(text: &str) -> (usize, usize) {
    let mut specials = 0usize;
    let mut chars = 0usize;
    for ch in text.chars() {
        chars += 1;
        let cp = ch as u32;
        if cp < 0x80 {
            if is_ascii_special_byte(cp as u8) {
                specials += 1;
            }
        } else if is_non_ascii_special(cp) {
            specials += 1;
        }
    }
    (specials, chars)
}

/// Count `(special_codepoints, codepoint_count)` of a valid UTF-8 string.
///
/// On AArch64, strings of at least 16 bytes use the fused NEON block pipeline
/// when ASIMD is present; shorter strings use [`count_specials_and_chars_scalar`].
/// Other targets always use [`count_specials_and_chars_scalar`].
#[inline]
pub fn count_specials_and_chars(text: &str) -> (usize, usize) {
    #[cfg(target_arch = "aarch64")]
    {
        neon::count_specials_and_chars(text)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        count_specials_and_chars_scalar(text)
    }
}

/// Validate ratio bounds shared by the Rust kernel and the Python operator.
fn validate_ratio_bounds(min_ratio: f64, max_ratio: f64) -> Result<(), Error> {
    let valid = min_ratio.is_finite()
        && max_ratio.is_finite()
        && (0.0..=1.0).contains(&min_ratio)
        && (0.0..=1.0).contains(&max_ratio)
        && min_ratio <= max_ratio;
    if valid {
        Ok(())
    } else {
        Err(Error::new(format!(
            "ratio bounds must be finite and satisfy 0.0 <= min_ratio <= max_ratio <= 1.0, \
             got min_ratio={min_ratio}, max_ratio={max_ratio}"
        )))
    }
}

/// Evaluate the special-character keep mask over Arrow string buffers.
///
/// The output bitmap is written directly in Arrow's LSB-first layout, so the
/// Python layer can wrap it with `pa.BooleanArray.from_buffers` without a
/// whole-batch Python conversion. Sliced arrays are handled through
/// `array_offset`; null inputs produce null outputs.
pub fn special_characters_filter_arrow(
    buffers: &ArrowStringBuffers<'_>,
    min_ratio: f64,
    max_ratio: f64,
) -> Result<FilterMask, Error> {
    validate_ratio_bounds(min_ratio, max_ratio)?;
    let width = validate_string_buffers(buffers)?;

    let num_rows = buffers.num_rows;
    let bitmap_len = num_rows.div_ceil(8);
    let mut values = vec![0u8; bitmap_len];
    let mut validity_bits = buffers.validity.map(|_| vec![0u8; bitmap_len]);
    let mut null_count = 0usize;

    for row in 0..num_rows {
        let base_index = buffers.array_offset + row;
        let start = read_offset(buffers.offsets, base_index, width, row)?;
        let end = read_offset(buffers.offsets, base_index + 1, width, row)?;
        if start > end || end > buffers.data.len() {
            return Err(Error::new(format!(
                "Arrow string offsets for row {row} are invalid: start={start}, end={end}, \
                 data_len={}",
                buffers.data.len()
            )));
        }

        let is_valid = match buffers.validity {
            Some(validity) => {
                let byte = validity[base_index >> 3];
                (byte >> (base_index & 7)) & 1 != 0
            }
            None => true,
        };
        if let Some(bits) = validity_bits.as_mut() {
            if is_valid {
                bits[row >> 3] |= 1u8 << (row & 7);
            }
        }
        if !is_valid {
            null_count += 1;
            continue;
        }

        // Offsets were bounds-checked above; validate UTF-8 because callers can
        // hand in Arrow buffers built without validation (e.g. `from_buffers`
        // or `daft.from_arrow`), where unchecked decoding would read out of
        // bounds.
        let text = std::str::from_utf8(&buffers.data[start..end]).map_err(|error| {
            Error::new(format!(
                "Arrow string row {row} contains invalid UTF-8: {error}"
            ))
        })?;
        let (specials, chars) = count_specials_and_chars(text);
        let ratio = if chars == 0 {
            0.0
        } else {
            specials as f64 / chars as f64
        };
        if min_ratio <= ratio && ratio <= max_ratio {
            values[row >> 3] |= 1u8 << (row & 7);
        }
    }

    let validity = if null_count == 0 { None } else { validity_bits };
    Ok(FilterMask {
        values,
        validity,
        null_count,
    })
}

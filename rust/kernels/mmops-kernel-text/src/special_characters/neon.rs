//! AArch64 fused block pipeline for special-character classification.
//!
//! This module is compiled only for `target_arch = "aarch64"`. Its algorithms
//! are built around 16-byte NEON lanes and are not expressible as a scalar
//! fallback with the same structure:
//!
//! 1. **One pass, deferred reductions**: every 16-byte block accumulates
//!    special-lane counts and mixed-block lead counts in vector registers, and
//!    a horizontal reduction runs once per 250 blocks (or once at the end).
//!    There is no whole-string `is_ascii()` pre-pass: pure-ASCII strings are
//!    handled by the same loop, so they are read exactly once.
//! 2. **Pure-ASCII block shortcut inside mixed text**: if the vertical maximum
//!    of the loaded vector is below `0x80`, no lane has its high bit set, so
//!    the block skips all UTF-8 lead/mask work and counts `16` codepoints at
//!    once. This keeps long ASCII runs inside mixed strings cheap.
//! 3. **Interval compares for ASCII**: the special-byte predicate is evaluated
//!    with wrapping range checks (`(v - lo) <= span`) and one
//!    `(v | 0x20) - 'a' <= 25` letter test, instead of four separate
//!    interval compares.
//! 4. **Sparse marked-lane decode**: the compressed lead mask keeps one bit at
//!    bit `4 * lane`; `trailing_zeros() >> 2` walks only the non-ASCII lead
//!    lanes and decodes each lead with a bounds-checked scalar decoder.
//!    Measured on AArch64, this beats a dense 4x4-lane vector decoder at every
//!    achievable lead density, so no dense branch is kept.
//! 5. **Byte-stepping tail**: the `< 16` byte remainder of a long string
//!    skips continuation bytes because their lead was already counted, then
//!    decodes leads directly from the byte stream. Whole strings shorter than
//!    16 bytes use the shared scalar path, which measured faster on AArch64
//!    than entering the block pipeline for a short input.
//!
//! The shared bitmap predicate and ratio/buffer layer stay in the operator's
//! `mod.rs`; every
//! optimization above depends on NEON mask/lane operations and therefore lives
//! behind the AArch64 compile gate.

use std::arch::aarch64::*;

use super::{is_ascii_special_byte, is_non_ascii_special};

/// ASCII special-character mask (`0x00`/`0xFF` per lane) in byte domain.
///
/// Mirrors `is_ascii_special_byte`:
/// - whitespace: `0x09..=0x0D` (includes VT) or `0x20`;
/// - punctuation and digits: `0x20..=0x7E` excluding `A-Z` and `a-z`.
///
/// Wrapping `vsubq_u8` compares replace the lower-bound + upper-bound pairs:
/// `(v - lo) <= span` matches exactly `lo..=lo + span` in unsigned bytes, and
/// `(v | 0x20) - b'a' <= 25` folds both letter ranges into one test. Bytes
/// `>= 0x80` wrap outside every interval and never match.
///
/// # Safety
/// The caller must ensure ASIMD is available.
#[target_feature(enable = "neon")]
unsafe fn ascii_special_mask_neon(v: uint8x16_t) -> uint8x16_t {
    let printable = vcleq_u8(vsubq_u8(v, vdupq_n_u8(0x20)), vdupq_n_u8(0x5E));
    let whitespace = vcleq_u8(vsubq_u8(v, vdupq_n_u8(0x09)), vdupq_n_u8(0x04));
    let letter = vcleq_u8(
        vsubq_u8(vorrq_u8(v, vdupq_n_u8(0x20)), vdupq_n_u8(b'a')),
        vdupq_n_u8(25),
    );
    vandq_u8(vorrq_u8(printable, whitespace), vmvnq_u8(letter))
}

/// Decode the UTF-8 scalar starting at a non-ASCII lead byte `bytes[index]`.
///
/// Returns `None` when `index` is out of bounds or the sequence starting there
/// is truncated. Callers only pass lead bytes (`>= 0xC0`) of validated UTF-8,
/// so the bounds checks are a defensive guard against out-of-bounds reads
/// rather than a normal error path.
#[inline]
fn decode_non_ascii_at(bytes: &[u8], index: usize) -> Option<(u32, usize)> {
    let b0 = *bytes.get(index)?;
    if b0 < 0xE0 {
        let b1 = *bytes.get(index + 1)?;
        Some(((((b0 & 0x1F) as u32) << 6) | ((b1 & 0x3F) as u32), 2))
    } else if b0 < 0xF0 {
        let b1 = *bytes.get(index + 1)?;
        let b2 = *bytes.get(index + 2)?;
        Some((
            (((b0 & 0x0F) as u32) << 12) | (((b1 & 0x3F) as u32) << 6) | ((b2 & 0x3F) as u32),
            3,
        ))
    } else if b0 < 0xF8 {
        let b1 = *bytes.get(index + 1)?;
        let b2 = *bytes.get(index + 2)?;
        let b3 = *bytes.get(index + 3)?;
        Some((
            (((b0 & 0x07) as u32) << 18)
                | (((b1 & 0x3F) as u32) << 12)
                | (((b2 & 0x3F) as u32) << 6)
                | ((b3 & 0x3F) as u32),
            4,
        ))
    } else {
        None
    }
}

/// Byte-stepping scan used for the `< 16` byte tail of the NEON block loop.
///
/// Continuation bytes are skipped without counting because their lead byte was
/// already counted by an earlier block (or will be handled when the lead is
/// reached in this tail). Truncated sequences are skipped defensively.
#[inline]
fn scan_tail(bytes: &[u8], mut i: usize, specials: &mut usize, chars: &mut usize) {
    while i < bytes.len() {
        let b = bytes[i];
        if b < 0x80 {
            *chars += 1;
            if is_ascii_special_byte(b) {
                *specials += 1;
            }
            i += 1;
        } else if b < 0xC0 {
            i += 1;
        } else if let Some((cp, width)) = decode_non_ascii_at(bytes, i) {
            *chars += 1;
            if is_non_ascii_special(cp) {
                *specials += 1;
            }
            i += width;
        } else {
            i += 1;
        }
    }
}

/// Fused 16-byte NEON block loop plus byte-stepping tail.
///
/// Pure-ASCII blocks and mixed blocks share one loop and one pair of vector
/// accumulators (`special_acc`, `lead_acc`). Mask lanes are `0x00`/`0xFF`;
/// subtracting `0xFF` in wrapping `u8` arithmetic adds one per set lane, so no
/// per-block horizontal reduction is needed. Batches of 250 blocks cannot
/// overflow a lane (`<= 250`), and widening to `u16` before the reduction
/// keeps a full batch (`<= 4000`) in range.
///
/// # Safety
/// The caller must ensure ASIMD is available; `bytes` is expected to be valid
/// UTF-8 for accurate codepoint counts.
#[target_feature(enable = "neon")]
unsafe fn count_specials_and_chars_neon(bytes: &[u8]) -> (usize, usize) {
    let n = bytes.len();
    let ptr = bytes.as_ptr();
    let mut specials = 0usize;
    let mut chars = 0usize;
    let mut i = 0usize;

    unsafe {
        let mut special_acc = vdupq_n_u8(0);
        let mut lead_acc = vdupq_n_u8(0);
        let mut pending = 0u32;
        while i + 16 <= n {
            let v0 = vld1q_u8(ptr.add(i));
            let special = ascii_special_mask_neon(v0);
            special_acc = vsubq_u8(special_acc, special);

            // Pure-ASCII block: a vertical max below `0x80` means no lane has
            // its high bit set. 16 codepoints and byte-domain special counts
            // without touching UTF-8 decode.
            if vmaxvq_u8(v0) < 0x80 {
                chars += 16;
            } else {
                // `(b & 0xC0) == 0x80` marks continuation bytes; every codepoint
                // has exactly one lead/non-continuation byte, including the
                // continuation bytes of a sequence crossing the block boundary.
                let cont = vceqq_u8(vandq_u8(v0, vdupq_n_u8(0xC0)), vdupq_n_u8(0x80));
                let lead = vmvnq_u8(cont);
                lead_acc = vsubq_u8(lead_acc, lead);

                // Non-ASCII lead mask compressed to 16 nibbles (bit 0 of each
                // nibble survives the `0x1111...` mask, yielding one bit per lane).
                let na_lead = vandq_u8(vcgeq_u8(v0, vdupq_n_u8(0x80)), lead);
                let packed = vshrn_n_u16::<4>(vreinterpretq_u16_u8(na_lead));
                let nz = vget_lane_u64(vreinterpret_u64_u8(packed), 0) & 0x1111_1111_1111_1111;

                // Only marked lanes are decoded. The trailing zeros of each
                // surviving nibble bit give the lane index directly.
                let mut remaining = nz;
                while remaining != 0 {
                    let lane = (remaining.trailing_zeros() as usize) >> 2;
                    if let Some((cp, _)) = decode_non_ascii_at(bytes, i + lane) {
                        if is_non_ascii_special(cp) {
                            specials += 1;
                        }
                    }
                    remaining &= remaining - 1;
                }
            }
            i += 16;
            pending += 1;
            if pending == 250 {
                specials += vaddvq_u16(vpaddlq_u8(special_acc)) as usize;
                chars += vaddvq_u16(vpaddlq_u8(lead_acc)) as usize;
                special_acc = vdupq_n_u8(0);
                lead_acc = vdupq_n_u8(0);
                pending = 0;
            }
        }
        if pending != 0 {
            specials += vaddvq_u16(vpaddlq_u8(special_acc)) as usize;
            chars += vaddvq_u16(vpaddlq_u8(lead_acc)) as usize;
        }

        scan_tail(bytes, i, &mut specials, &mut chars);
    }
    (specials, chars)
}

/// Count `(special_codepoints, codepoint_count)` on AArch64.
///
/// Strings of at least 16 bytes use a NEON kernel when ASIMD is present;
/// shorter strings and non-ASIMD CPUs use the shared scalar path, which avoids
/// entering a vector kernel for tiny inputs.
pub(crate) fn count_specials_and_chars(text: &str) -> (usize, usize) {
    let bytes = text.as_bytes();
    if bytes.len() >= 16 && std::arch::is_aarch64_feature_detected!("asimd") {
        // SAFETY: ASIMD was detected at runtime and `text` is valid UTF-8.
        unsafe { count_specials_and_chars_neon(bytes) }
    } else {
        super::count_specials_and_chars_scalar(text)
    }
}

#[cfg(test)]
#[path = "tests/neon.rs"]
mod tests;

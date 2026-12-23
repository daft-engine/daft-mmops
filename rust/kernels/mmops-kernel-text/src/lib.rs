//! UTF-8 text kernels backing `mmops.operators.text.*` operators.
//!
//! Layout:
//!
//! - `arrow` — shared Arrow string-buffer ABI layer ([`ArrowStringBuffers`],
//!   [`FilterMask`], [`Error`]) with no operator semantics;
//! - `special_characters` — the `special_characters_filter` kernel, including
//!   its generated codepoint bitmap and AArch64 NEON path;
//!
//! Each operator lives in its own directory (`src/<operator>/`) with its
//! scalar implementation in `mod.rs`, optional `#[cfg(target_arch = "aarch64")]`
//! NEON code in `neon.rs`, operator-specific data in `data.rs`, and unit tests
//! in `tests/`. Only the public entry points are re-exported here.

mod arrow;
mod special_characters;

pub use arrow::{ArrowStringBuffers, Error, FilterMask};
pub use special_characters::{count_specials_and_chars, special_characters_filter_arrow};

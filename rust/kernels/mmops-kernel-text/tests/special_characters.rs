use mmops_kernel_text::{
    ArrowStringBuffers, FilterMask, count_specials_and_chars, special_characters_filter_arrow,
};

fn bit(bits: &[u8], index: usize) -> bool {
    (bits[index >> 3] >> (index & 7)) & 1 != 0
}

/// Encode rows as Arrow string buffers, returning
/// `(data, offsets, validity, num_rows, has_null)`.
fn encode_rows(rows: &[Option<&str>], large: bool) -> (Vec<u8>, Vec<u8>, Vec<u8>, usize, bool) {
    let mut data = Vec::new();
    let mut offsets = Vec::with_capacity(rows.len() + 1);
    let mut validity = vec![0u8; rows.len().div_ceil(8)];
    let mut has_null = false;
    offsets.push(0i64);
    for (index, row) in rows.iter().enumerate() {
        match row {
            Some(text) => {
                data.extend_from_slice(text.as_bytes());
                validity[index >> 3] |= 1u8 << (index & 7);
            }
            None => has_null = true,
        }
        offsets.push(data.len() as i64);
    }
    let offset_bytes = if large {
        offsets
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    } else {
        offsets
            .iter()
            .flat_map(|value| (*value as i32).to_le_bytes())
            .collect()
    };
    (data, offset_bytes, validity, rows.len(), has_null)
}

fn expected_keep_row(text: &str, min_ratio: f64, max_ratio: f64) -> bool {
    let (specials, chars) = count_specials_and_chars(text);
    let ratio = if chars == 0 {
        0.0
    } else {
        specials as f64 / chars as f64
    };
    min_ratio <= ratio && ratio <= max_ratio
}

fn run_rows(
    rows: &[Option<&str>],
    large: bool,
    array_offset: usize,
    num_rows: usize,
    min_ratio: f64,
    max_ratio: f64,
) -> FilterMask {
    let (data, offsets, validity, _, has_null) = encode_rows(rows, large);
    let buffers = ArrowStringBuffers {
        data: &data,
        offsets: &offsets,
        validity: has_null.then_some(validity.as_slice()),
        array_offset,
        num_rows,
        large_offsets: large,
    };
    special_characters_filter_arrow(&buffers, min_ratio, max_ratio)
        .expect("valid Arrow buffers should filter successfully")
}

fn assert_mask_matches_rows(
    mask: &FilterMask,
    rows: &[Option<&str>],
    min_ratio: f64,
    max_ratio: f64,
) {
    let mut expected_nulls = 0usize;
    for (index, row) in rows.iter().enumerate() {
        match row {
            Some(text) => {
                assert_eq!(
                    bit(&mask.values, index),
                    expected_keep_row(text, min_ratio, max_ratio),
                    "value bit mismatch at row {index} for {text:?}"
                );
                if let Some(validity) = &mask.validity {
                    assert!(bit(validity, index), "row {index} should be valid");
                }
            }
            None => {
                expected_nulls += 1;
                assert!(
                    !bit(&mask.values, index),
                    "null row {index} value must be 0"
                );
                let validity = mask.validity.as_ref().expect("null rows need validity");
                assert!(!bit(validity, index), "null row {index} validity must be 0");
            }
        }
    }
    assert_eq!(mask.null_count, expected_nulls);
    if expected_nulls == 0 {
        assert!(mask.validity.is_none());
    } else {
        let validity = mask.validity.as_ref().expect("null rows need validity");
        assert_eq!(validity.len(), mask.values.len());
    }
}

#[test]
fn arrow_filter_matches_unicode_golden_bounds() {
    for (min_ratio, max_ratio, expected) in [
        (0.0, 0.3, true),
        (0.0, 0.29, false),
        (0.3, 1.0, true),
        (0.31, 1.0, false),
    ] {
        let mask = run_rows(
            &[Some("Hello，世界！😀")],
            false,
            0,
            1,
            min_ratio,
            max_ratio,
        );
        assert_eq!(
            bit(&mask.values, 0),
            expected,
            "bounds [{min_ratio}, {max_ratio}]"
        );
    }
    let mask = run_rows(&[Some("😀")], false, 0, 1, 1.0, 1.0);
    assert!(bit(&mask.values, 0));
    let mask = run_rows(&[Some("一上士")], false, 0, 1, 1.0, 1.0);
    assert!(!bit(&mask.values, 0));
    let mask = run_rows(&[Some("中文测试没有特殊字符")], false, 0, 1, 0.0, 0.0);
    assert!(bit(&mask.values, 0));
}

#[test]
fn arrow_filter_excludes_letters_and_vowel_signs_of_living_scripts() {
    let rows = [
        Some("øıɪπΓه"),
        Some("नमस्ते"),
        Some("シーン一上士"),
        Some("مرحبا بالعالم"),
        Some("hello"),
    ];
    let mask = run_rows(&rows, false, 0, rows.len(), 0.0, 0.25);
    assert_mask_matches_rows(&mask, &rows, 0.0, 0.25);
    assert_eq!(
        (0..rows.len())
            .map(|i| bit(&mask.values, i))
            .collect::<Vec<_>>(),
        vec![true, true, true, true, true]
    );
    let mask = run_rows(&rows, false, 0, rows.len(), 1.0, 1.0);
    assert_eq!(
        (0..rows.len())
            .map(|i| bit(&mask.values, i))
            .collect::<Vec<_>>(),
        vec![false, false, false, false, false]
    );
}

#[test]
fn count_specials_and_chars_handles_known_strings() {
    let cases = [
        ("", (0, 0)),
        ("hello", (0, 5)),
        ("abc!", (1, 4)),
        ("中文", (0, 2)),
        ("中。", (1, 2)),
        ("😀", (1, 1)),
        ("©", (1, 1)),
        ("©®", (2, 2)),
        ("abc\t", (1, 4)),
        ("abc\x0B", (1, 4)),
        ("abc\x00", (0, 4)),
        ("a中文，b", (1, 5)),
    ];
    for (text, expected) in cases {
        assert_eq!(count_specials_and_chars(text), expected, "text {text:?}");
    }
}

#[test]
fn arrow_filter_matches_semantics_with_nulls_and_empty_strings() {
    let rows = [
        Some("hello"),
        None,
        Some(""),
        Some("abc!"),
        Some("ab!"),
        Some("中文"),
        Some("中。"),
        Some("😀"),
        Some("©"),
        Some("abc\t"),
        Some("abc\x0B"),
        Some("abc\x00"),
    ];

    let mask = run_rows(&rows, false, 0, rows.len(), 0.0, 0.25);
    assert_mask_matches_rows(&mask, &rows, 0.0, 0.25);
    assert_eq!(
        (0..rows.len())
            .map(|i| bit(&mask.values, i))
            .collect::<Vec<_>>(),
        vec![
            true, false, true, true, false, true, false, false, false, true, true, true
        ]
    );
}

#[test]
fn arrow_filter_supports_large_offsets_and_closed_interval_bounds() {
    let rows = [Some("abc"), None, Some("abc!"), Some("中。"), Some("😀")];
    for large in [false, true] {
        let mask = run_rows(&rows, large, 0, rows.len(), 0.25, 0.25);
        assert_mask_matches_rows(&mask, &rows, 0.25, 0.25);
        let mask = run_rows(&rows, large, 0, rows.len(), 0.5, 0.5);
        assert_mask_matches_rows(&mask, &rows, 0.5, 0.5);
        let mask = run_rows(&rows, large, 0, rows.len(), 0.0, 1.0);
        assert_mask_matches_rows(&mask, &rows, 0.0, 1.0);
    }
}

#[test]
fn arrow_filter_honours_non_zero_array_offset_for_values_and_validity() {
    let rows = [
        Some("😀"),
        None,
        Some("hello"),
        Some("abc!"),
        Some("中。"),
        Some("abc"),
    ];
    for large in [false, true] {
        for array_offset in [1usize, 3usize] {
            let num_rows = rows.len() - array_offset - 1;
            let slice = &rows[array_offset..array_offset + num_rows];
            let mask = run_rows(&rows, large, array_offset, num_rows, 0.0, 0.25);
            assert_mask_matches_rows(&mask, slice, 0.0, 0.25);
        }
    }
}

#[test]
fn arrow_filter_handles_empty_batches() {
    for large in [false, true] {
        let offsets: Vec<u8> = if large {
            0i64.to_le_bytes().to_vec()
        } else {
            0i32.to_le_bytes().to_vec()
        };
        let buffers = ArrowStringBuffers {
            data: &[],
            offsets: &offsets,
            validity: None,
            array_offset: 0,
            num_rows: 0,
            large_offsets: large,
        };
        let mask = special_characters_filter_arrow(&buffers, 0.0, 0.25).unwrap();
        assert!(mask.values.is_empty());
        assert!(mask.validity.is_none());
        assert_eq!(mask.null_count, 0);
    }
}

#[test]
fn arrow_filter_rejects_invalid_ratio_bounds() {
    let (data, offsets, validity, num_rows, _) = encode_rows(&[Some("hello")], false);
    let buffers = ArrowStringBuffers {
        data: &data,
        offsets: &offsets,
        validity: Some(&validity),
        array_offset: 0,
        num_rows,
        large_offsets: false,
    };
    for (min_ratio, max_ratio) in [
        (f64::NAN, 0.25),
        (0.0, f64::INFINITY),
        (-0.1, 0.25),
        (0.0, 1.1),
        (0.5, 0.25),
    ] {
        let error = special_characters_filter_arrow(&buffers, min_ratio, max_ratio)
            .expect_err("invalid bounds must fail");
        assert!(error.to_string().contains("ratio"), "{error}");
    }
}

#[test]
fn arrow_filter_rejects_short_offsets_buffer() {
    let (data, offsets, _, _, _) = encode_rows(&[Some("hello"), Some("abc!")], false);
    let short_offsets = &offsets[..offsets.len() - 2];
    let buffers = ArrowStringBuffers {
        data: &data,
        offsets: short_offsets,
        validity: None,
        array_offset: 0,
        num_rows: 2,
        large_offsets: false,
    };
    let error = special_characters_filter_arrow(&buffers, 0.0, 0.25).unwrap_err();
    assert!(
        error.to_string().contains("offsets buffer is too short"),
        "{error}"
    );
}

#[test]
fn arrow_filter_rejects_invalid_offsets() {
    let data = b"hello";
    let (_, offsets, _, _, _) = encode_rows(&[Some("hello")], false);

    let negative = [-1i32, 5]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    let buffers = ArrowStringBuffers {
        data,
        offsets: &negative,
        validity: None,
        array_offset: 0,
        num_rows: 1,
        large_offsets: false,
    };
    let error = special_characters_filter_arrow(&buffers, 0.0, 0.25).unwrap_err();
    assert!(error.to_string().contains("negative"), "{error}");

    let mut out_of_bounds = offsets.clone();
    out_of_bounds[4..8].copy_from_slice(&6i32.to_le_bytes());
    let buffers = ArrowStringBuffers {
        data,
        offsets: &out_of_bounds,
        validity: None,
        array_offset: 0,
        num_rows: 1,
        large_offsets: false,
    };
    let error = special_characters_filter_arrow(&buffers, 0.0, 0.25).unwrap_err();
    assert!(error.to_string().contains("invalid"), "{error}");

    let overlapping = [0i32, 5, 2]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>();
    let buffers = ArrowStringBuffers {
        data,
        offsets: &overlapping,
        validity: None,
        array_offset: 0,
        num_rows: 2,
        large_offsets: false,
    };
    let error = special_characters_filter_arrow(&buffers, 0.0, 0.25).unwrap_err();
    assert!(error.to_string().contains("invalid"), "{error}");
}

#[test]
fn arrow_filter_rejects_invalid_utf8_in_non_null_rows() {
    let data = b"a\xf0";
    let offsets = [0i32, 1, 2]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    let buffers = ArrowStringBuffers {
        data,
        offsets: &offsets,
        validity: None,
        array_offset: 0,
        num_rows: 2,
        large_offsets: false,
    };
    let error = special_characters_filter_arrow(&buffers, 0.0, 1.0).unwrap_err();
    assert!(error.to_string().contains("row 1"), "{error}");
    assert!(error.to_string().contains("invalid UTF-8"), "{error}");
}

#[test]
fn arrow_filter_skips_invalid_utf8_in_null_rows() {
    let data = b"\xf0";
    let offsets = [0i32, 1]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    let validity = [0u8];
    let buffers = ArrowStringBuffers {
        data,
        offsets: &offsets,
        validity: Some(&validity),
        array_offset: 0,
        num_rows: 1,
        large_offsets: false,
    };
    let mask = special_characters_filter_arrow(&buffers, 0.0, 1.0).unwrap();
    assert_eq!(mask.null_count, 1);
    assert!(!bit(&mask.values, 0));
    assert!(!bit(mask.validity.as_ref().unwrap(), 0));
}

#[test]
fn arrow_filter_rejects_short_validity_for_accessed_rows() {
    let rows = [Some("hello"); 9];
    let (data, offsets, _, num_rows, _) = encode_rows(&rows, false);
    let short_validity = [0xFFu8];
    let buffers = ArrowStringBuffers {
        data: &data,
        offsets: &offsets,
        validity: Some(&short_validity),
        array_offset: 0,
        num_rows,
        large_offsets: false,
    };
    let error = special_characters_filter_arrow(&buffers, 0.0, 0.25).unwrap_err();
    assert!(error.to_string().contains("validity"), "{error}");
}

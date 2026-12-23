use super::*;

#[test]
fn ascii_special_set_matches_python_string_classes() {
    let mut count = 0usize;
    for b in 0u8..0x80 {
        let expected = (0x09..=0x0D).contains(&b)
            || b == b' '
            || b.is_ascii_punctuation()
            || b.is_ascii_digit();
        assert_eq!(is_ascii_special_byte(b), expected, "byte 0x{b:02X}");
        if expected {
            count += 1;
        }
    }
    assert_eq!(count, 48);
    assert!(is_ascii_special_byte(b'\x0B'), "VT is in string.whitespace");
    assert!(!is_ascii_special_byte(b'\x00'));
    for b in 0u8..0x80 {
        assert!(
            !is_ascii_special_byte(b | 0x80),
            "non-ASCII byte 0x{:02X} must not match",
            b | 0x80
        );
    }
}

fn reference_count(text: &str) -> (usize, usize) {
    let mut specials = 0usize;
    let mut chars = 0usize;
    for ch in text.chars() {
        chars += 1;
        if is_special_codepoint(ch as u32) {
            specials += 1;
        }
    }
    (specials, chars)
}

#[test]
fn unicode_golden_cases_match_reference() {
    let cases: &[(&str, usize, usize)] = &[
        ("Hello，世界！😀", 3, 10),
        ("一上士", 0, 3),
        ("øıɪπΓه", 0, 6),
        ("नमस्ते", 0, 6),
        ("シーン一上士", 0, 6),
        ("👍🏽", 2, 2),
        ("👨‍👩‍👧", 3, 5),
        ("中文测试没有特殊字符", 0, 10),
        ("café—naïve…", 2, 11),
        ("αβγ①②③", 0, 6),
        ("a\u{00a0}b", 0, 3),
        ("\u{3000}全角空格", 1, 5),
        ("㊗️", 1, 2),
        ("☺️", 1, 2),
    ];
    for &(text, specials, chars) in cases {
        let expected = (specials, chars);
        assert_eq!(reference_count(text), expected, "reference: {text:?}");
        assert_eq!(
            count_specials_and_chars_scalar(text),
            expected,
            "scalar: {text:?}"
        );
        assert_eq!(
            count_specials_and_chars(text),
            expected,
            "dispatch: {text:?}"
        );
    }
}

#[test]
fn random_unicode_parity_matches_char_reference() {
    const ALPHABET: &[char] = &[
        'a', 'Z', '0', ' ', '\t', '\n', '.', ',', '!', '?', '-', '\'', '"', '_', '@', '中', '文',
        '一', '上', '士', 'é', '—', '…', '，', '。', '！', '「', '」', '¥', '→', '①', '☺',
        '\u{3000}', '\u{00a0}', '😀', '👍', '🏽', '\u{200d}', '❤', '㊗', '\u{fffd}',
    ];
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        seed
    };
    for len in 1..=120usize {
        for _ in 0..4 {
            let mut text = String::new();
            for _ in 0..len {
                text.push(ALPHABET[(next() as usize) % ALPHABET.len()]);
            }
            let expected = reference_count(&text);
            assert_eq!(
                count_specials_and_chars_scalar(&text),
                expected,
                "scalar: {text:?}"
            );
            assert_eq!(
                count_specials_and_chars(&text),
                expected,
                "dispatch: {text:?}"
            );
        }
    }
    for text in [
        "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx，yyyyyyyyyyyyyyyyyyyy！😀😀😀😀😀",
        "a😀bc，def一ghi—jkl☺mnopqrstuvwxyz👍",
        "😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀",
        "，，，，，，，，，，，，，，，，，，，，",
    ] {
        let expected = reference_count(text);
        assert_eq!(
            count_specials_and_chars_scalar(text),
            expected,
            "scalar: {text:?}"
        );
        assert_eq!(
            count_specials_and_chars(text),
            expected,
            "dispatch: {text:?}"
        );
    }
}

#[test]
fn generated_bitmap_has_expected_codepoint_counts() {
    let mut bmp = 0usize;
    let mut supplementary = 0usize;
    for cp in 0x80u32..=0x10FFFF {
        if is_non_ascii_special(cp) {
            if cp <= 0xFFFF {
                bmp += 1;
            } else {
                supplementary += 1;
            }
        }
    }
    assert_eq!(bmp, 334);
    assert_eq!(supplementary, 1216);
    assert_eq!(bmp + supplementary, 1550);
    assert_eq!(bmp + supplementary + 48, 1598);

    for cp in [
        0xFF0C, 0x3002, 0x3001, 0x2014, 0x2026, 0x1F600, 0xA9, 0x3000,
    ] {
        assert!(is_special_codepoint(cp), "U+{cp:04X} should be special");
    }
    for cp in [0x80, 0xA0, 0x61, 0xE9, 0x4E2D, 0x6587, 0x1F000] {
        assert!(
            !is_special_codepoint(cp),
            "U+{cp:04X} should not be special"
        );
    }
    for cp in [
        0xF8, 0x131, 0x26A, 0x3C0, 0x413, 0x647, 0x93E, 0x940, 0x947, 0x94D, 0x97D, 0x9BE, 0x30B7,
        0x30C3, 0x30C4, 0x30F3, 0x30FC, 0x4E00, 0x4E0A, 0x58EB,
    ] {
        assert!(
            !is_special_codepoint(cp),
            "living-script letter or vowel sign U+{cp:04X} must not be special"
        );
    }
}

#[test]
fn scalar_count_is_stable_across_block_boundaries() {
    let samples = [
        "a".repeat(15),
        "a".repeat(16),
        "a".repeat(17),
        "中".repeat(7) + "!",
        "😀".repeat(9),
        "！".repeat(24),
        "中😀a!~\x0B".repeat(5),
    ];
    for sample in samples {
        let (specials, chars) = count_specials_and_chars(&sample);
        assert_eq!((specials, chars), count_specials_and_chars_scalar(&sample));
    }
}

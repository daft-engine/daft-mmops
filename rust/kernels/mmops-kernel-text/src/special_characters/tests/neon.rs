use super::super::count_specials_and_chars_scalar;
use super::*;

const CHAR_POOL: [char; 26] = [
    'a', 'Z', '0', '_', '!', '~', ' ', '\t', '\n', '\x0B', '\x00', '©', '®', 'é', '中', '文', '。',
    '，', '！', '—', '…', '😀', '🚀', '👨', 'a', '!',
];

fn next_lcg(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *state
}

fn random_text(state: &mut u64, target_bytes: usize) -> String {
    let mut text = String::new();
    while text.len() < target_bytes {
        let index = (next_lcg(state) as usize) % CHAR_POOL.len();
        text.push(CHAR_POOL[index]);
    }
    text
}

fn assert_neon_matches_scalar(text: &str) {
    let expected = count_specials_and_chars_scalar(text);
    assert_eq!(
        count_specials_and_chars(text),
        expected,
        "dispatch: {text:?}"
    );
    if std::arch::is_aarch64_feature_detected!("asimd") {
        // SAFETY: ASIMD was detected at runtime and `text` is valid UTF-8.
        let actual = unsafe { count_specials_and_chars_neon(text.as_bytes()) };
        assert_eq!(actual, expected, "neon: {text:?}");
    }
}

#[test]
fn neon_matches_scalar_across_lengths_and_scripts() {
    let mut seed = 0x5EED_1234_ABCD_0001u64;
    for target in 0..140 {
        let text = random_text(&mut seed, target);
        assert_neon_matches_scalar(&text);
    }
}

#[test]
fn dense_multibyte_samples_match_scalar() {
    let samples = [
        "😀".repeat(5),
        "😀".repeat(20),
        "中。".repeat(9),
        "©®".repeat(20),
        "𠀀".repeat(8),
        "，！…—".repeat(7),
        "中文😀。".repeat(11),
    ];
    for sample in samples {
        assert_neon_matches_scalar(&sample);
    }
}

#[test]
fn marked_lane_and_consecutive_blocks_match_scalar() {
    let mut samples = vec![
        "a".repeat(15) + "。",
        "a".repeat(15) + "😀",
        "a".repeat(14) + "中",
        "a".repeat(12) + "😀",
        format!("{}{}{}", "a".repeat(40), "。", "b".repeat(40)),
        format!("{}{}{}", "a".repeat(40), "中", "b".repeat(40)),
        format!("{}{}{}", "a".repeat(31), "😀", "c".repeat(33)),
        format!("{}{}{}", "🌍", "d".repeat(115), "！"),
        format!("{}{}{}", "a".repeat(13), "😀", "b".repeat(18)),
        format!("{}{}{}", "a".repeat(14), "中文", "b".repeat(17)),
    ];
    // Exercise survivors whose lead lands on every lane offset in a block.
    for offset in 0..16usize {
        let mut sample = "a".repeat(16 + offset);
        sample.push_str("中😀©。");
        sample.push_str(&"b".repeat(19));
        samples.push(sample);
    }
    for sample in samples {
        assert_neon_matches_scalar(&sample);
    }
}

#[test]
fn pure_ascii_blocks_match_scalar() {
    let samples = [
        "a".repeat(64),
        "Hello, World! 123\t\n".repeat(4),
        "!".repeat(17),
        format!("{}{}{}", "Z".repeat(15), "!", "z".repeat(16)),
        "\x00\x0B\x0C\r\n ".repeat(5),
    ];
    for sample in samples {
        assert_neon_matches_scalar(&sample);
    }
}

#[test]
fn ascii_fast_path_matches_scalar() {
    let alphabet = b"aZ09 _!~\t\n\r\x0B\x00\x7F";
    for len in 0..=520usize {
        let mut seed = 0x1234_5678_9ABC_DEF0u64 ^ len as u64;
        let mut text = Vec::with_capacity(len);
        for _ in 0..len {
            let idx = (next_lcg(&mut seed) as usize) % alphabet.len();
            text.push(alphabet[idx]);
        }
        // SAFETY: `text` was built from ASCII bytes.
        let text = unsafe { String::from_utf8_unchecked(text) };
        assert_eq!(
            count_specials_and_chars(&text),
            count_specials_and_chars_scalar(&text),
            "dispatch: len={len}"
        );
        // SAFETY: ASIMD was detected at runtime and `text` is ASCII.
        if std::arch::is_aarch64_feature_detected!("asimd") {
            let count = unsafe { count_specials_and_chars_neon(text.as_bytes()) };
            assert_eq!(
                count,
                count_specials_and_chars_scalar(&text),
                "ascii kernel: len={len}"
            );
        }
    }
    // Cross many 250-block reduction batches; a narrow horizontal sum
    // would wrap here instead of reporting the full 6411 specials.
    for text in ["!".repeat(6411), "a!".repeat(3203), "a".repeat(8192)] {
        assert_eq!(
            count_specials_and_chars(&text),
            count_specials_and_chars_scalar(&text),
            "long ascii dispatch: len={}",
            text.len()
        );
    }
}

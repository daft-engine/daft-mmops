from __future__ import annotations

import daft
import pyarrow as pa
import pytest

import mmops.operators as operators
from mmops.operators import text as text_operators
from mmops.operators.text import special_characters_filter


def test_special_characters_filter_is_exported_from_operator_catalogs() -> None:
    assert operators.special_characters_filter is special_characters_filter
    assert text_operators.special_characters_filter is special_characters_filter


def test_special_characters_filter_defaults() -> None:
    values = pa.array(
        [
            "hello",
            None,
            "",
            "abc!",
            "ab!",
            "中文",
            "中。",
            "😀",
            "©",
            "abc\t",
            "abc\x0b",
            "abc\x00",
        ],
        type=pa.string(),
    )

    result = special_characters_filter(values)

    assert isinstance(result, pa.Array)
    assert result.type == pa.bool_()
    assert result.to_pylist() == [
        True,
        None,
        True,
        True,
        False,
        True,
        False,
        False,
        False,
        True,
        True,
        True,
    ]


def test_special_characters_filter_treats_bounds_as_closed_interval() -> None:
    values = pa.array(["abc", "abc!", "中。", "😀"], type=pa.string())

    assert special_characters_filter(
        values, min_ratio=0.25, max_ratio=0.25
    ).to_pylist() == [False, True, False, False]
    assert special_characters_filter(
        values, min_ratio=0.5, max_ratio=0.5
    ).to_pylist() == [False, False, True, False]
    assert special_characters_filter(
        values, min_ratio=0.0, max_ratio=1.0
    ).to_pylist() == [True, True, True, True]


def test_special_characters_filter_uses_ieee754_ratio_parity() -> None:
    values = pa.array(["ab!"], type=pa.string())
    one_third = 1 / 3

    assert special_characters_filter(
        values, min_ratio=one_third, max_ratio=one_third
    ).to_pylist() == [True]


def test_special_characters_filter_unicode_golden_cases() -> None:
    values = pa.array(
        [
            "Hello，世界！😀",
            "一上士",
            "øıɪπΓه",
            "नमस्ते",
            "シーン一上士",
            "👍🏽",
            "👨‍👩‍👧",
            "中文测试没有特殊字符",
            "café—naïve…",
            "αβγ①②③",
            "a\u00a0b",
            "\u3000全角空格",
            "㊗️",
            "☺️",
        ],
        type=pa.string(),
    )

    assert special_characters_filter(values).to_pylist() == [
        False,
        True,
        True,
        True,
        True,
        False,
        False,
        True,
        True,
        True,
        True,
        True,
        False,
        False,
    ]


def test_special_characters_filter_excludes_letters_and_vowel_signs_of_living_scripts() -> (
    None
):
    removed = [
        "ø",
        "ı",
        "ɪ",
        "π",
        "Г",
        "ه",
        "ा",
        "ी",
        "े",
        "्",
        "ॽ",
        "া",
        "シ",
        "ッ",
        "ツ",
        "ン",
        "ー",
        "一",
        "上",
        "士",
    ]
    for char in removed:
        values = pa.array([char], type=pa.string())
        assert special_characters_filter(
            values, min_ratio=1.0, max_ratio=1.0
        ).to_pylist() == [False], f"{char!r} must not be counted as special"
        assert special_characters_filter(
            values, min_ratio=0.0, max_ratio=0.0
        ).to_pylist() == [True], f"{char!r} must not be counted as special"

    sentences = pa.array(
        ["øıɪπΓه", "नमस्ते", "シーン一上士", "مرحبا بالعالم"], type=pa.string()
    )
    assert special_characters_filter(sentences).to_pylist() == [
        True,
        True,
        True,
        True,
    ]


def test_special_characters_filter_unicode_golden_bounds() -> None:
    mixed = pa.array(["Hello，世界！😀"], type=pa.string())
    assert special_characters_filter(
        mixed, min_ratio=0.0, max_ratio=0.3
    ).to_pylist() == [True]
    assert special_characters_filter(
        mixed, min_ratio=0.0, max_ratio=0.29
    ).to_pylist() == [False]
    assert special_characters_filter(
        mixed, min_ratio=0.3, max_ratio=1.0
    ).to_pylist() == [True]
    assert special_characters_filter(
        mixed, min_ratio=0.31, max_ratio=1.0
    ).to_pylist() == [False]
    assert special_characters_filter(
        pa.array(["😀"], type=pa.string()), min_ratio=1.0, max_ratio=1.0
    ).to_pylist() == [True]
    assert special_characters_filter(
        pa.array(["一上士"], type=pa.string()), min_ratio=1.0, max_ratio=1.0
    ).to_pylist() == [False]
    assert special_characters_filter(
        pa.array(["中文测试没有特殊字符"], type=pa.string()),
        min_ratio=0.0,
        max_ratio=0.0,
    ).to_pylist() == [True]


def test_special_characters_filter_native_and_fallback_match_on_unicode_mix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mmops.operators.text import special_characters as special_characters_module

    alphabet = [
        "a",
        "Z",
        "0",
        " ",
        "\t",
        "\n",
        ".",
        ",",
        "!",
        "?",
        "-",
        "'",
        '"',
        "_",
        "@",
        "中",
        "文",
        "一",
        "上",
        "士",
        "é",
        "ه",
        "π",
        "ा",
        "ー",
        "—",
        "…",
        "，",
        "。",
        "！",
        "「",
        "」",
        "¥",
        "→",
        "①",
        "☺",
        "\u3000",
        "\u00a0",
        "😀",
        "👍",
        "🏽",
        "\u200d",
        "❤",
        "㊗",
        "\ufffd",
    ]
    state = 0x9E3779B97F4A7C15
    mask = (1 << 64) - 1

    def next_value() -> int:
        nonlocal state
        state = (state * 6364136223846793005 + 1442695040888963407) & mask
        return state

    texts: list[str] = []
    for length in range(1, 81):
        for _ in range(2):
            texts.append(
                "".join(alphabet[next_value() % len(alphabet)] for _ in range(length))
            )
    values = pa.array(texts, type=pa.string())
    bounds = [(0.0, 0.25), (0.0, 0.5), (0.5, 1.0)]
    expected = [
        special_characters_filter(values, min_ratio=low, max_ratio=high).to_pylist()
        for low, high in bounds
    ]

    monkeypatch.setattr(special_characters_module, "_pyo3", None)
    fallback = [
        special_characters_module.special_characters_filter(
            values, min_ratio=low, max_ratio=high
        ).to_pylist()
        for low, high in bounds
    ]

    assert fallback == expected


def test_special_characters_filter_supports_large_string() -> None:
    values = pa.array(["hello", "abc!", "中。"], type=pa.large_string())

    result = special_characters_filter(values)

    assert result.type == pa.bool_()
    assert result.to_pylist() == [True, True, False]


def test_special_characters_filter_accounts_for_non_zero_array_offset() -> None:
    full = pa.array(
        ["😀", None, "hello", "abc!", "中。", "abc"],
        type=pa.string(),
    )
    sliced = full.slice(1, 4)

    result = special_characters_filter(sliced)

    assert result.to_pylist() == [None, True, True, False]


def test_special_characters_filter_accepts_empty_batches() -> None:
    assert special_characters_filter(pa.array([], type=pa.string())).to_pylist() == []
    assert (
        special_characters_filter(pa.array([], type=pa.large_string())).to_pylist()
        == []
    )


@pytest.mark.parametrize(
    ("min_ratio", "max_ratio", "error"),
    [
        (float("nan"), 0.25, ValueError),
        (0.0, float("inf"), ValueError),
        (-0.1, 0.25, ValueError),
        (0.0, 1.1, ValueError),
        (0.5, 0.25, ValueError),
        ("0.0", 0.25, TypeError),
    ],
)
def test_special_characters_filter_rejects_invalid_ratio_bounds(
    min_ratio: object, max_ratio: object, error: type[Exception]
) -> None:
    with pytest.raises(error, match="ratio"):
        special_characters_filter(
            pa.array(["hello"]), min_ratio=min_ratio, max_ratio=max_ratio
        )


def _invalid_utf8_string_array() -> pa.Array:
    offsets = pa.py_buffer(
        b"".join(int(value).to_bytes(4, "little", signed=True) for value in (0, 1, 2))
    )
    return pa.Array.from_buffers(
        pa.string(), 2, [None, offsets, pa.py_buffer(b"a\xf0")]
    )


def test_special_characters_filter_rejects_invalid_utf8(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mmops.operators.text import special_characters as special_characters_module

    values = _invalid_utf8_string_array()
    with pytest.raises(ValueError, match="invalid UTF-8"):
        special_characters_filter(values)

    monkeypatch.setattr(special_characters_module, "_pyo3", None)
    with pytest.raises(UnicodeDecodeError):
        special_characters_module.special_characters_filter(values)


def test_special_characters_filter_skips_invalid_utf8_in_null_rows() -> None:
    offsets = pa.py_buffer(
        int(0).to_bytes(4, "little", signed=True)
        + int(1).to_bytes(4, "little", signed=True)
    )
    values = pa.Array.from_buffers(
        pa.string(),
        1,
        [pa.py_buffer(b"\x00"), offsets, pa.py_buffer(b"\xf0")],
        null_count=1,
    )

    assert special_characters_filter(values).to_pylist() == [None]


def test_special_characters_filter_rejects_non_string_input() -> None:
    with pytest.raises(TypeError, match="string or large_string"):
        special_characters_filter(pa.array([1, 2, 3]))


def test_special_characters_filter_python_fallback_matches_native_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mmops.operators.text import special_characters as special_characters_module

    batches = [
        pa.array(["hello", None, "", "abc!", "中。", "😀"], type=pa.string()),
        pa.array(["hello", "abc!", "中。"], type=pa.large_string()),
        pa.array(["😀", None, "hello", "abc!", "中。", "abc"], type=pa.string()).slice(
            1, 4
        ),
        pa.array([], type=pa.string()),
    ]
    bounds = [(0.0, 0.25), (0.25, 0.25), (0.0, 1.0)]
    expected = [
        [
            special_characters_filter(values, min_ratio=low, max_ratio=high).to_pylist()
            for values in batches
        ]
        for low, high in bounds
    ]

    monkeypatch.setattr(special_characters_module, "_pyo3", None)
    fallback = [
        [
            special_characters_module.special_characters_filter(
                values, min_ratio=low, max_ratio=high
            ).to_pylist()
            for values in batches
        ]
        for low, high in bounds
    ]

    assert fallback == expected


def test_special_characters_filter_runs_in_a_real_daft_dataframe() -> None:
    df = daft.from_pydict(
        {
            "id": [0, 1, 2, 3, 4],
            "text": ["hello", None, "abc!", "中。", "😀"],
        }
    )

    selected = (
        df.select(
            daft.col("id"),
            special_characters_filter(df["text"]).alias("keep"),
        )
        .sort("id")
        .to_pydict()
    )
    filtered = (
        df.where(special_characters_filter(df["text"]))
        .select("id")
        .sort("id")
        .to_pydict()
    )

    assert selected == {"id": [0, 1, 2, 3, 4], "keep": [True, None, True, False, False]}
    assert filtered == {"id": [0, 2]}

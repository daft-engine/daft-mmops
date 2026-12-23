from __future__ import annotations

import math
from bisect import bisect_right
from typing import Any

import pyarrow as pa

from ... import _pyo3
from ..._decorators import batch

# Code points that match the special-character filter set. ASCII ranges
# cover string.punctuation + string.digits + string.whitespace; non-ASCII
# ranges cover the non-ASCII special-character set plus single-codepoint
# emoji 2.2.0 keys (1598 = 48 ASCII + 1550 non-ASCII). Letters and vowel
# signs of living scripts are excluded.
# Multi-codepoint emoji sequences do not match per-codepoint iteration and
# are excluded.
_ASCII_SPECIAL_RANGES = (
    (0x09, 0x0D),
    (0x20, 0x40),
    (0x5B, 0x60),
    (0x7B, 0x7E),
)
_NON_ASCII_SPECIAL_RANGES = (
    (0x81, 0x85),
    (0x91, 0x93),
    (0x95, 0x99),
    (0x9C, 0x9D),
    (0xA1, 0xAB),
    (0xAD, 0xB4),
    (0xB7, 0xBF),
    (0xD7, 0xD7),
    (0xF7, 0xF7),
    (0x2BA, 0x2BC),
    (0x2C8, 0x2C8),
    (0x2CC, 0x2CC),
    (0x2D0, 0x2D0),
    (0x2D8, 0x2D8),
    (0x2DA, 0x2DA),
    (0x2DC, 0x2DC),
    (0x60C, 0x60C),
    (0x66A, 0x66A),
    (0x66C, 0x66C),
    (0x6E9, 0x6E9),
    (0xE51, 0xE51),
    (0x2002, 0x2003),
    (0x2005, 0x2005),
    (0x2008, 0x200B),
    (0x2010, 0x2011),
    (0x2013, 0x2016),
    (0x2018, 0x201A),
    (0x201C, 0x2020),
    (0x2022, 0x2022),
    (0x2024, 0x2024),
    (0x2026, 0x2026),
    (0x202F, 0x2030),
    (0x2032, 0x2033),
    (0x2039, 0x203A),
    (0x203C, 0x203C),
    (0x203F, 0x203F),
    (0x2043, 0x2044),
    (0x2049, 0x2049),
    (0x20A8, 0x20A8),
    (0x20AA, 0x20AA),
    (0x20AC, 0x20AC),
    (0x2103, 0x2103),
    (0x2122, 0x2122),
    (0x2139, 0x2139),
    (0x2190, 0x2199),
    (0x21A9, 0x21AA),
    (0x21D3, 0x21D3),
    (0x2206, 0x2206),
    (0x2208, 0x2208),
    (0x2212, 0x2212),
    (0x221A, 0x221A),
    (0x221E, 0x221F),
    (0x223C, 0x223C),
    (0x2248, 0x2248),
    (0x2256, 0x2256),
    (0x2264, 0x2265),
    (0x2295, 0x2295),
    (0x22C5, 0x22C5),
    (0x231A, 0x231B),
    (0x2328, 0x2328),
    (0x23CF, 0x23CF),
    (0x23E9, 0x23F3),
    (0x23F8, 0x23FA),
    (0x24C2, 0x24C2),
    (0x2550, 0x2550),
    (0x25A0, 0x25A0),
    (0x25AA, 0x25AC),
    (0x25B2, 0x25B2),
    (0x25B4, 0x25B4),
    (0x25B6, 0x25B7),
    (0x25BA, 0x25BC),
    (0x25C0, 0x25C0),
    (0x25C6, 0x25C6),
    (0x25CF, 0x25CF),
    (0x25E6, 0x25E6),
    (0x25FB, 0x25FE),
    (0x2600, 0x2606),
    (0x260E, 0x260E),
    (0x2611, 0x2611),
    (0x2614, 0x2615),
    (0x2618, 0x2618),
    (0x261B, 0x261B),
    (0x261D, 0x261D),
    (0x2620, 0x2620),
    (0x2622, 0x2623),
    (0x2626, 0x2626),
    (0x262A, 0x262A),
    (0x262E, 0x262F),
    (0x2638, 0x263B),
    (0x2640, 0x2640),
    (0x2642, 0x2642),
    (0x2648, 0x2653),
    (0x265F, 0x2661),
    (0x2663, 0x2663),
    (0x2665, 0x2666),
    (0x2668, 0x2668),
    (0x266B, 0x266B),
    (0x267B, 0x267B),
    (0x267E, 0x267F),
    (0x2692, 0x2697),
    (0x2699, 0x2699),
    (0x269B, 0x269C),
    (0x26A0, 0x26A1),
    (0x26A7, 0x26A7),
    (0x26AA, 0x26AB),
    (0x26B0, 0x26B1),
    (0x26BD, 0x26BE),
    (0x26C4, 0x26C5),
    (0x26C8, 0x26C8),
    (0x26CE, 0x26CF),
    (0x26D1, 0x26D1),
    (0x26D3, 0x26D4),
    (0x26E9, 0x26EA),
    (0x26F0, 0x26F5),
    (0x26F7, 0x26FA),
    (0x26FD, 0x26FD),
    (0x2702, 0x2702),
    (0x2705, 0x2705),
    (0x2708, 0x270D),
    (0x270F, 0x270F),
    (0x2712, 0x2714),
    (0x2716, 0x2716),
    (0x271D, 0x271D),
    (0x2721, 0x2721),
    (0x2726, 0x2726),
    (0x2728, 0x2728),
    (0x2731, 0x2731),
    (0x2733, 0x2734),
    (0x2744, 0x2744),
    (0x2747, 0x2747),
    (0x274C, 0x274C),
    (0x274E, 0x274E),
    (0x2753, 0x2757),
    (0x2763, 0x2764),
    (0x2795, 0x2797),
    (0x27A1, 0x27A1),
    (0x27A4, 0x27A4),
    (0x27A9, 0x27A9),
    (0x27B0, 0x27B0),
    (0x27BF, 0x27BF),
    (0x2800, 0x2800),
    (0x2934, 0x2935),
    (0x2B05, 0x2B07),
    (0x2B1B, 0x2B1C),
    (0x2B50, 0x2B50),
    (0x2B55, 0x2B55),
    (0x3000, 0x3002),
    (0x300A, 0x300D),
    (0x3010, 0x3011),
    (0x3030, 0x3030),
    (0x303D, 0x303D),
    (0x309C, 0x309C),
    (0x30FB, 0x30FB),
    (0x3297, 0x3297),
    (0x3299, 0x3299),
    (0xFD3E, 0xFD3F),
    (0xFEFF, 0xFEFF),
    (0xFF01, 0xFF01),
    (0xFF08, 0xFF09),
    (0xFF0C, 0xFF0C),
    (0xFF0E, 0xFF0E),
    (0xFF11, 0xFF11),
    (0xFF1A, 0xFF1B),
    (0xFF1F, 0xFF1F),
    (0xFF3E, 0xFF3E),
    (0xFF5E, 0xFF5E),
    (0xFFFC, 0xFFFD),
    (0x1F004, 0x1F004),
    (0x1F0CF, 0x1F0CF),
    (0x1F170, 0x1F171),
    (0x1F17E, 0x1F17F),
    (0x1F18E, 0x1F18E),
    (0x1F191, 0x1F19A),
    (0x1F201, 0x1F202),
    (0x1F21A, 0x1F21A),
    (0x1F22F, 0x1F22F),
    (0x1F232, 0x1F23A),
    (0x1F250, 0x1F251),
    (0x1F300, 0x1F321),
    (0x1F324, 0x1F393),
    (0x1F396, 0x1F397),
    (0x1F399, 0x1F39B),
    (0x1F39E, 0x1F3F0),
    (0x1F3F3, 0x1F3F5),
    (0x1F3F7, 0x1F4FD),
    (0x1F4FF, 0x1F53D),
    (0x1F549, 0x1F54E),
    (0x1F550, 0x1F567),
    (0x1F56F, 0x1F570),
    (0x1F573, 0x1F57A),
    (0x1F587, 0x1F587),
    (0x1F58A, 0x1F58D),
    (0x1F590, 0x1F590),
    (0x1F595, 0x1F596),
    (0x1F5A4, 0x1F5A5),
    (0x1F5A8, 0x1F5A8),
    (0x1F5B1, 0x1F5B2),
    (0x1F5BC, 0x1F5BC),
    (0x1F5C2, 0x1F5C4),
    (0x1F5D1, 0x1F5D3),
    (0x1F5DC, 0x1F5DE),
    (0x1F5E1, 0x1F5E1),
    (0x1F5E3, 0x1F5E3),
    (0x1F5E8, 0x1F5E8),
    (0x1F5EF, 0x1F5EF),
    (0x1F5F3, 0x1F5F3),
    (0x1F5FA, 0x1F64F),
    (0x1F680, 0x1F6C5),
    (0x1F6CB, 0x1F6D2),
    (0x1F6D5, 0x1F6D7),
    (0x1F6DC, 0x1F6E5),
    (0x1F6E9, 0x1F6E9),
    (0x1F6EB, 0x1F6EC),
    (0x1F6F0, 0x1F6F0),
    (0x1F6F3, 0x1F6FC),
    (0x1F7E0, 0x1F7EB),
    (0x1F7F0, 0x1F7F0),
    (0x1F90C, 0x1F93A),
    (0x1F93C, 0x1F945),
    (0x1F947, 0x1F9FF),
    (0x1FA70, 0x1FA7C),
    (0x1FA80, 0x1FA88),
    (0x1FA90, 0x1FABD),
    (0x1FABF, 0x1FAC5),
    (0x1FACE, 0x1FADB),
    (0x1FAE0, 0x1FAE8),
    (0x1FAF0, 0x1FAF8),
)
_SPECIAL_RANGES = _ASCII_SPECIAL_RANGES + _NON_ASCII_SPECIAL_RANGES
_SPECIAL_RANGE_STARTS = tuple(start for start, _ in _SPECIAL_RANGES)
_SPECIAL_RANGE_ENDS = tuple(end for _, end in _SPECIAL_RANGES)


def _is_special_codepoint(codepoint: int) -> bool:
    index = bisect_right(_SPECIAL_RANGE_STARTS, codepoint) - 1
    return index >= 0 and codepoint <= _SPECIAL_RANGE_ENDS[index]


def _count_specials_and_chars(text: str) -> tuple[int, int]:
    specials = 0
    for character in text:
        if _is_special_codepoint(ord(character)):
            specials += 1
    return specials, len(text)


def _coerce_ratio(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    ratio = float(value)
    if not math.isfinite(ratio) or not 0.0 <= ratio <= 1.0:
        raise ValueError(f"{name} must be finite and within [0.0, 1.0], got {value!r}")
    return ratio


def _as_byte_view(buffer: pa.Buffer | None) -> memoryview:
    if buffer is None:
        return memoryview(b"")
    return memoryview(buffer).cast("B")


def _buffer_bytes(buffer: pa.Buffer | None) -> bytes:
    return b"" if buffer is None else _as_byte_view(buffer).tobytes()


def _run_native(text: pa.Array, min_ratio: float, max_ratio: float) -> pa.Array | None:
    if _pyo3 is None:
        return None
    try:
        kernel = _pyo3.special_characters_filter_arrow
    except (AttributeError, ImportError):
        return None

    validity_buffer, offsets_buffer, data_buffer = text.buffers()[:3]
    values_bytes, validity_bytes, null_count = kernel(
        data_buffer,
        offsets_buffer,
        validity_buffer,
        text.offset,
        len(text),
        pa.types.is_large_string(text.type),
        min_ratio,
        max_ratio,
    )
    return pa.BooleanArray.from_buffers(
        pa.bool_(),
        len(text),
        [
            None if validity_bytes is None else pa.py_buffer(validity_bytes),
            pa.py_buffer(values_bytes),
        ],
        null_count=null_count,
    )


def _run_fallback(text: pa.Array, min_ratio: float, max_ratio: float) -> pa.Array:
    length = len(text)
    if length == 0:
        return pa.array([], type=pa.bool_())

    validity_buffer, offsets_buffer, data_buffer = text.buffers()[:3]
    validity = None if validity_buffer is None else _buffer_bytes(validity_buffer)
    offsets = _buffer_bytes(offsets_buffer)
    data = _buffer_bytes(data_buffer)
    offset_width = 8 if pa.types.is_large_string(text.type) else 4
    base = text.offset

    keep: list[bool | None] = []
    for row in range(length):
        index = base + row
        if validity is not None:
            byte = validity[index >> 3]
            if ((byte >> (index & 7)) & 1) == 0:
                keep.append(None)
                continue
        offsets_at = index * offset_width
        start = int.from_bytes(
            offsets[offsets_at : offsets_at + offset_width],
            "little",
            signed=True,
        )
        end = int.from_bytes(
            offsets[offsets_at + offset_width : offsets_at + 2 * offset_width],
            "little",
            signed=True,
        )
        value = data[start:end].decode("utf-8")
        specials, chars = _count_specials_and_chars(value)
        ratio = 0.0 if chars == 0 else specials / chars
        keep.append(min_ratio <= ratio <= max_ratio)
    return pa.array(keep, type=pa.bool_())


@batch(return_dtype=pa.bool_(), batch_size=1024)
def special_characters_filter(
    text: pa.Array,
    min_ratio: float = 0.0,
    max_ratio: float = 0.25,
) -> pa.Array:
    """Filter strings by the ratio of special characters.

    Returns a boolean keep mask where ``min_ratio <= ratio <= max_ratio`` and
    ``ratio`` is the number of special code points divided by the total number
    of code points (empty strings have ratio 0.0). Null values remain null.
    """

    min_ratio_value = _coerce_ratio("min_ratio", min_ratio)
    max_ratio_value = _coerce_ratio("max_ratio", max_ratio)
    if min_ratio_value > max_ratio_value:
        raise ValueError(
            "min_ratio must not exceed max_ratio, got "
            f"{min_ratio_value} > {max_ratio_value}"
        )
    if not isinstance(text, pa.Array) or not (
        pa.types.is_string(text.type) or pa.types.is_large_string(text.type)
    ):
        actual = getattr(text, "type", type(text).__name__)
        raise TypeError(
            "special_characters_filter expects a PyArrow string or large_string "
            f"array, got {actual}"
        )

    native = _run_native(text, min_ratio_value, max_ratio_value)
    if native is not None:
        return native
    return _run_fallback(text, min_ratio_value, max_ratio_value)

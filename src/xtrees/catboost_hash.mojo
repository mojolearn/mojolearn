# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn.
"""Hash one categorical input for CatBoost's saved tables, on host or device."""
from std.memory import bitcast, stack_allocation
from core.category_map import CATEGORY_TAG_TEXT, CATEGORY_TAG_REAL, CATEGORY_INT_BIAS
from core.city import _hash_len_0_to_16, _hash_len_17_to_32

#: Valid category hashes occupy only the low 32 bits.
comptime CB_INVALID_HASH = UInt64(1) << 32


@always_inline
def cb_numeric_key(x: Float32) -> UInt64:
    # A dense float32 input can represent integers uniquely inside (-2^24,2^24).
    # Test the exponent and fraction directly, including subnormals, before
    # converting. A device that flushes a subnormal must not admit it as zero.
    var bits = bitcast[DType.uint32](x)
    var mag = bits & UInt32(0x7fffffff)
    if mag == 0:
        return UInt64(CATEGORY_INT_BIAS)
    var exponent = Int(mag >> 23)
    if exponent < 127 or exponent > 150:
        return CATEGORY_TAG_REAL
    var shift = UInt32(150 - exponent)
    var mantissa = (mag & UInt32(0x7fffff)) | UInt32(0x800000)
    if (mantissa & ((UInt32(1) << shift) - 1)) != 0:
        return CATEGORY_TAG_REAL
    var whole = Int(mantissa >> shift)
    return UInt64(CATEGORY_INT_BIAS - whole if (bits >> 31) != 0 else CATEGORY_INT_BIAS + whole)


@always_inline
def cb_hash_key(key: UInt64) -> UInt64:
    if (key & CATEGORY_TAG_TEXT) != 0:
        return UInt64(UInt32(key))
    if (key & CATEGORY_TAG_REAL) != 0:
        return CB_INVALID_HASH
    # Pool integer categories use the CityHash of their decimal spelling.
    # The input key is a signed integer biased by 2^61, hence at most 19
    # digits and one sign. Only the short-string CityHash forms apply.
    var negative = key < UInt64(CATEGORY_INT_BIAS)
    var magnitude = UInt64(CATEGORY_INT_BIAS) - key if negative else key - UInt64(CATEGORY_INT_BIAS)
    var digits = stack_allocation[20, UInt8]()
    var end = 20
    for _ in range(19):  # small-loop(decimal digits of one category)
        end -= 1
        digits[unsafe_offset=end] = UInt8(48) + UInt8(magnitude % 10)
        magnitude //= 10
        if magnitude == 0:
            break
    if negative:
        end -= 1
        digits[unsafe_offset=end] = 45
    var length = 20 - end
    var text = Span(unsafe_ptr=(digits.unsafe_offset(end)).as_imm(), length=length)
    if length <= 16:
        return UInt64(UInt32(_hash_len_0_to_16(text, length)))
    return UInt64(UInt32(_hash_len_17_to_32(text, length)))


@always_inline
def cb_code_hash(x: Float32) -> UInt64:
    """The word of a cell that holds a dense category code (this library's own GradientBoosting, whose tables are kept
    by code: xtrees/catboost_features.mojo `CatBoostFeatures.codes`): the code itself, so two categories never meet."""
    var key = cb_numeric_key(x)
    if (key & CATEGORY_TAG_REAL) != 0 or key < UInt64(CATEGORY_INT_BIAS):
        return CB_INVALID_HASH
    return key - UInt64(CATEGORY_INT_BIAS)

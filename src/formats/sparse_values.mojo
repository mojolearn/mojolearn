# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE VALUES OF THE SPARSE CONSTRUCTORS (lane w1000, 2026-12-28): a matrix' values are 64-bit words while it is made, a
float64's bits for float32 and float64 numbers and an int64 for integers, and take their dtype again in the answer. A
float32 widens exactly, and a product or a sum of two of them rounded to float32 at the end is the float32 operation's own
(a float64 has more than twice a float32's digits). An int32 wraps as the reference's does.

The dtype of an answer is NumPy's of the ones given: float32 with float32, float64 as soon as a float meets an integer or a
float64, int64 with any int64. Leaf; once per call; no state."""
from std.memory import bitcast
from core.d64_words import dw
from core.fn_entry_kit import FN_F32, FN_F64, FN_I32, FN_I64, fn_lent
from core.host_column import host_items
from core.member_dtypes import MEMBER_F16


@always_inline
def values_dtype_is_real(dtype: Int) -> Bool:
    return dtype == FN_F32 or dtype == FN_F64


def values_dtype_of(dtype: Int) -> Int:
    """The answer's dtype for one array's: float16 as float32, the narrow integers and booleans as int64."""
    if dtype == FN_F32 or dtype == FN_F64 or dtype == FN_I32 or dtype == FN_I64:
        return dtype
    return FN_F32 if dtype == MEMBER_F16 else FN_I64


def values_dtype_with(a: Int, b: Int) -> Int:
    """The dtype of two arrays' numbers together."""
    if a == b:
        return a
    if a == FN_F64 or b == FN_F64 or a == FN_F32 or b == FN_F32:
        return FN_F64
    return FN_I64


@always_inline
def word_of_f64(bits: UInt32) -> UInt64:
    """A float32's bits as the float64's."""
    return dw(Float64(bitcast[DType.float32](bits)))


@always_inline
def word_of_f32(w: UInt64) -> UInt32:
    """A float64's bits as the nearest float32's, a NaN as the one quiet NaN."""
    var x = bitcast[DType.float64](w)
    return UInt32(0x7FC00000) if x != x else bitcast[DType.uint32](Float32(x))


@always_inline
def _integer_word(v: Int, dtype: Int) -> UInt64:
    """An integer as a value of the integer `dtype`."""
    return UInt64(Int(Int32(v))) if dtype == FN_I32 else UInt64(v)


@always_inline
def real_as(x: Float64, dtype: Int) -> UInt64:
    """A number as a value of `dtype`: rounded to float32, or cut to an integer."""
    if dtype == FN_F64:
        return dw(x)
    if dtype == FN_F32:
        return word_of_f64(word_of_f32(dw(x)))
    return _integer_word(Int(x) if x > -9.2e18 and x < 9.2e18 else 0, dtype)


@always_inline
def whole_as(v: Int, dtype: Int) -> UInt64:
    if values_dtype_is_real(dtype):
        return real_as(Float64(v), dtype)
    return _integer_word(v, dtype)


def words_given(address: Int, given: Int, count: Int, dtype: Int) raises -> List[UInt64]:
    """The `count` numbers of dtype `given` (float32, float64, int32 or int64) at `address` as values of `dtype`; ones where
    there is no array (a pattern)."""
    var got = List[UInt64](length=count, fill=whole_as(1, dtype))
    if address == 0 or count == 0:
        return got^
    if given == FN_F64:
        var src = fn_lent[DType.float64](address, count)

        def f64(k: Int) {mut got, imm src, imm dtype}:
            got[k] = real_as(src[k], dtype)

        host_items(f64, count, 2 * count)
    elif given == FN_F32:
        var src = fn_lent[DType.float32](address, count)

        def f32(k: Int) {mut got, imm src, imm dtype}:
            got[k] = real_as(Float64(src[k]), dtype)

        host_items(f32, count, 2 * count)
    elif given == FN_I32:
        var src = fn_lent[DType.int32](address, count)

        def i32(k: Int) {mut got, imm src, imm dtype}:
            got[k] = whole_as(Int(src[k]), dtype)

        host_items(i32, count, 2 * count)
    elif given == FN_I64:
        var src = fn_lent[DType.int64](address, count)

        def i64(k: Int) {mut got, imm src, imm dtype}:
            got[k] = whole_as(Int(src[k]), dtype)

        host_items(i64, count, 2 * count)
    else:
        raise Error("TypeError: mojolearn.sparse: values are float32, float64, int32 or int64 numbers, got dtype code " + String(given))
    return got^

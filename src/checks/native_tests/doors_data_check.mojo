# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""Native checks of lane doors-data (2026-12-09; the deleted doors' behaviours put back into the core: D1, P10 and the
items after them). Each test calls the core body every public call reaches, in a process with no adapter, on a light
fixture (tens of values), and names its fail-proof edit. The tests are a handful of single calls each: nothing to split.

    test_label_dtypes_kept   D1: a dense uint8 y is encoded (classes int64 3, 7, 9), the presented label dtype is the
                             fit's uint8, and the decode writes uint8 / bool / int16 / float16 labels; an int64 class
                             a uint8 dst cannot hold is refused, never wrapped.
                             Fail-proof: drop the `member_keeps_label_dtype` return of `member_present_label_dtype`.
    test_narrow_rule         D1 / P10: member_narrows / member_fits for every integer width (uint64 2^63 into int64,
                             -1 into uint16, 300 into int8, 255 into uint8).
                             Fail-proof: answer True for `_is_unsigned[S]()` sources in `member_fits`.
    test_ids_not_wrapped     P10: a uint64 array holding 2^63 converted for an int64 argument, and an int64 array
                             holding 2^31 for an int32-only argument, are refused "holds an id outside ..." naming the
                             element; in-range ids convert exactly.
                             Fail-proof: answer False from `admission_int_checked`.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.admission_array import (
    admission_array, admission_int_checked, ADMIT_ACCEPT_CORE_REALS, ADMIT_RANK_1, ADMIT_STRIDED_WORDS,
    ADMIT_DTYPE_U64,
)
from core.cast_in import CAST_KIND_SIGNED, CAST_KIND_UNSIGNED
from core.member_abi import (
    MemberMatrix, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_BOOL, MEMBER_I16, MEMBER_F16, MEMBER_U16, MEMBER_U64,
)
from core.member_convert import member_narrows, member_fits, member_convert
from core.member_labels import member_labels_encode, member_labels_decode_rows
from core.member_present import member_present_label_dtype


def _desc(data: Int, dtype: Int, n: Int, item: Int) -> List[Int64]:
    """A rank-1 `mojolearn_strided` descriptor of `n` dense elements (core/admission_array.mojo module note)."""
    var w = List[Int64](length=ADMIT_STRIDED_WORDS, fill=Int64(0))
    w[0] = Int64(data)
    w[1] = Int64(dtype)
    w[2] = Int64(1)
    w[6] = Int64(n)
    w[14] = Int64(item)
    return w^


def test_label_dtypes_kept() raises:
    var y: List[UInt8] = [7, 3, 9, 3, 7, 9]
    var codes = List[Int32]()
    var labels = member_labels_encode(MemberMatrix(Int(y.unsafe_ptr()), 6, 1, MEMBER_U8), String("GaussianNB"), codes)
    require(labels.dtype == MEMBER_I64 and labels.count() == 3, "uint8 labels encode to three int64 classes")
    var cls = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=labels.address())
    require(cls[0] == 3 and cls[1] == 7 and cls[2] == 9, "classes sorted by value")
    require(codes[0] == 1 and codes[1] == 0 and codes[2] == 2, "codes are the class ranks")
    require(member_present_label_dtype(MEMBER_U8, MEMBER_I64) == MEMBER_U8, "classes_ / predict answer uint8")
    require(member_present_label_dtype(MEMBER_BOOL, MEMBER_I64) == MEMBER_BOOL, "a bool y answers bool")
    var predicted: List[Int32] = [2, 0, 1]
    var out8 = List[UInt8](length=3, fill=UInt8(0))
    member_labels_decode_rows(labels, Int(predicted.unsafe_ptr()), Int(out8.unsafe_ptr()), MEMBER_U8, 3, 1, False,
                              MEMBER_I32)
    require(out8[0] == 9 and out8[1] == 3 and out8[2] == 7, "uint8 labels decoded")
    var out16 = List[Int16](length=3, fill=Int16(0))
    member_labels_decode_rows(labels, Int(predicted.unsafe_ptr()), Int(out16.unsafe_ptr()), MEMBER_I16, 3, 1, False,
                              MEMBER_I32)
    require(out16[0] == 9 and out16[2] == 7, "int16 labels decoded")
    var outh = List[Float16](length=3, fill=Float16(0.0))
    member_labels_decode_rows(labels, Int(predicted.unsafe_ptr()), Int(outh.unsafe_ptr()), MEMBER_F16, 3, 1, False,
                              MEMBER_I32)
    require(outh[1] == Float16(3.0), "float16 labels decoded")
    # a class a uint8 dst cannot hold: refused before any row is written
    var big: List[Int64] = [3, 300]
    var bcodes = List[Int32]()
    var wide = member_labels_encode(MemberMatrix(Int(big.unsafe_ptr()), 2, 1, MEMBER_I64), String("GaussianNB"), bcodes)
    var refused = String("")
    try:
        member_labels_decode_rows(wide, Int(predicted.unsafe_ptr()), Int(out8.unsafe_ptr()), MEMBER_U8, 1, 1, False,
                                  MEMBER_I32)
    except e:
        refused = String(e)
    require(refused.startswith("OverflowError"), "300 into uint8 refused: " + refused)
    _ = y
    _ = big
    _ = predicted


def test_narrow_rule() raises:
    require(member_narrows[DType.uint64, DType.int64](), "uint64 into int64 narrows")
    require(not member_narrows[DType.uint32, DType.int64](), "uint32 into int64 widens")
    require(member_narrows[DType.int8, DType.uint16](), "a signed source narrows into unsigned")
    require(not member_narrows[DType.uint8, DType.int16](), "uint8 into int16 widens")
    require(not member_fits[DType.uint64, DType.int64](UInt64(1) << 63), "2^63 does not fit int64")
    require(member_fits[DType.uint64, DType.int64]((UInt64(1) << 63) - 1), "2^63 - 1 fits int64")
    require(not member_fits[DType.int64, DType.uint16](Int64(-1)), "-1 does not fit uint16")
    require(not member_fits[DType.int64, DType.int8](Int64(300)), "300 does not fit int8")
    require(member_fits[DType.int64, DType.uint8](Int64(255)), "255 fits uint8")
    require(not member_fits[DType.float64, DType.uint8](Float64(256.0)), "256.0 does not fit uint8")


def test_ids_not_wrapped() raises:
    require(admission_int_checked(CAST_KIND_UNSIGNED, 8, ADMIT_DTYPE_U64, MEMBER_I64), "uint64 -> int64 is checked")
    require(not admission_int_checked(CAST_KIND_SIGNED, 4, MEMBER_I32, MEMBER_I64), "int32 -> int64 is not")
    var ids: List[UInt64] = [1, 2, UInt64(1) << 63]
    var d = _desc(Int(ids.unsafe_ptr()), ADMIT_DTYPE_U64, 3, 8)
    var held = List[UInt64]()
    var refused = String("")
    try:
        _ = admission_array(Int(d.unsafe_ptr()), ADMIT_ACCEPT_CORE_REALS, ADMIT_RANK_1, String("indices"), True, False,
                            held)
    except e:
        refused = String(e)
    require(refused == "ValueError: mojolearn: indices holds an id outside int64 (element 3)", refused)
    var wide: List[Int64] = [5, Int64(1) << 31]
    var dw = _desc(Int(wide.unsafe_ptr()), MEMBER_I64, 2, 8)
    refused = String("")
    try:
        _ = admission_array(Int(dw.unsafe_ptr()), 1 << MEMBER_I32, ADMIT_RANK_1, String("rows"), True, False, held)
    except e:
        refused = String(e)
    require(refused == "ValueError: mojolearn: rows holds an id outside int32 (element 2)", refused)
    var fine: List[UInt64] = [1, 2, 3]
    var df = _desc(Int(fine.unsafe_ptr()), ADMIT_DTYPE_U64, 3, 8)
    var got = admission_array(Int(df.unsafe_ptr()), ADMIT_ACCEPT_CORE_REALS, ADMIT_RANK_1, String("indices"), True,
                              False, held)
    var p = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=got.address)
    require(got.dtype == MEMBER_I64 and p[0] == 1 and p[2] == 3, "in-range uint64 ids convert exactly")
    _ = d
    _ = dw
    _ = df
    _ = ids
    _ = wide
    _ = fine
    _ = held


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

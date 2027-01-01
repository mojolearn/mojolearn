# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE THIN4-CORE NATIVE CHECK (lane thin4-core, 2026-12-09): what the fourth adapter pass moved from the Python
adapter's runtime (python_capi/mojolearn_capi/_runtime.py, "STILL A DECISION" of thin3-core-RESULT.md) into the core,
checked on the host column through the core bodies the C library calls:

  ARRAY.ASTYPE (core/array_reduce.mojo `array_astype_into`): float -> int truncates toward zero, int -> float exact,
  float64 -> float32 rounds, out of range / NaN refused in words (never wrapped), the first refused element in
  storage order for a pass split across tasks.

Cost: no state, no fit: values built in memory. The tests are independent units, run by TestSuite (each its own case).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_I8
from core.array_reduce import array_astype_into, ARRAY_REDUCE_CHUNK
from core.member_result import member_result_pair_dict, member_result_reshape
from core.result_store import ResultArray
from core.abi.abi_core import MemberMatrix, member_keeps_label_dtype
from core.member_dtypes import MEMBER_BOOL, MEMBER_BOOL32, member_dtype_bytes
from core.member_convert import member_convert
from core.member_host_cast import member_host_cast


def _extent(n: Int) -> List[Int]:
    var e = List[Int](length=8, fill=0)
    e[0] = n
    return e^


def test_astype_float_to_int_truncates_toward_zero() raises:
    var src: List[Float64] = [2.9, -2.9, 0.5, -0.5, 127.99]
    var dst = List[Int8](length=5, fill=Int8(0))
    var ext = _extent(5)
    var wrote = array_astype_into(Int(src.unsafe_ptr()), MEMBER_F64, 1, MutPointer[Int, MutUntrackedOrigin](
        unsafe_from_address=Int(ext.unsafe_ptr())), MEMBER_I8, Int(dst.unsafe_ptr()), 5)
    _ = len(src)  # read through their addresses by the call above
    _ = len(ext)
    require(wrote == 5, "astype float64 -> int8 did not write 5 bytes")
    require(Int(dst[0]) == 2 and Int(dst[1]) == -2 and Int(dst[2]) == 0 and Int(dst[3]) == 0 and Int(dst[4]) == 127,
            "astype float64 -> int8 did not truncate toward zero")


def test_astype_int_to_float_and_float64_to_float32() raises:
    var src: List[Int64] = [9007199254740993, -3, 0]  # 2**53 + 1 rounds to 2**53 in float64
    var dst = List[Float64](length=3, fill=0.0)
    var ext = _extent(3)
    _ = array_astype_into(Int(src.unsafe_ptr()), MEMBER_I64, 1, MutPointer[Int, MutUntrackedOrigin](
        unsafe_from_address=Int(ext.unsafe_ptr())), MEMBER_F64, Int(dst.unsafe_ptr()), 24)
    require(dst[0] == 9007199254740992.0 and dst[1] == -3.0, "astype int64 -> float64 is not Python's float(int)")
    var wide: List[Float64] = [0.1, 1e300]
    var narrow = List[Float32](length=2, fill=Float32(0))
    var ext2 = _extent(2)
    _ = array_astype_into(Int(wide.unsafe_ptr()), MEMBER_F64, 1, MutPointer[Int, MutUntrackedOrigin](
        unsafe_from_address=Int(ext2.unsafe_ptr())), MEMBER_F32, Int(narrow.unsafe_ptr()), 8)
    _ = len(src)  # read through their addresses by the calls above
    _ = len(ext)
    _ = len(wide)
    _ = len(ext2)
    require(narrow[0] == Float32(0.1), "astype float64 -> float32 does not round to nearest")
    require(narrow[1] > Float32(3.0e38), "astype float64 -> float32 of 1e300 is not +inf (the old method's 'f' item)")


def test_astype_out_of_range_and_nan_refused() raises:
    var src: List[Int32] = [1, 300]
    var dst = List[UInt8](length=2, fill=UInt8(0))
    var ext = _extent(2)
    var refused = False
    try:
        _ = array_astype_into(Int(src.unsafe_ptr()), MEMBER_I32, 1, MutPointer[Int, MutUntrackedOrigin](
            unsafe_from_address=Int(ext.unsafe_ptr())), MEMBER_U8, Int(dst.unsafe_ptr()), 2)
    except e:
        refused = String(e).find("element 1 (300)") >= 0
    require(refused, "astype int32 -> uint8 of 300 was not refused with the element's index and value")
    var nan: List[Float32] = [Float32(1.0), Float32(0.0) / Float32(0.0)]
    var out = List[Int32](length=2, fill=Int32(0))
    refused = False
    try:
        _ = array_astype_into(Int(nan.unsafe_ptr()), MEMBER_F32, 1, MutPointer[Int, MutUntrackedOrigin](
            unsafe_from_address=Int(ext.unsafe_ptr())), MEMBER_I32, Int(out.unsafe_ptr()), 8)
    except e:
        refused = String(e).find("NaN") >= 0
    _ = len(src)  # read through their addresses by the calls above
    _ = len(dst)
    _ = len(nan)
    _ = len(out)
    _ = len(ext)
    require(refused, "astype float32 NaN -> int32 was not refused")


def test_astype_first_refusal_in_storage_order_across_tasks() raises:
    # three chunks, bad values in the second and third: the refusal names the second chunk's (the first in order)
    var n = 3 * ARRAY_REDUCE_CHUNK
    var src = List[Int64](length=n, fill=Int64(7))
    src[ARRAY_REDUCE_CHUNK + 5] = Int64(1000)
    src[2 * ARRAY_REDUCE_CHUNK + 1] = Int64(-1000)
    var dst = List[Int8](length=n, fill=Int8(0))
    var ext = _extent(n)
    var named = String("")
    try:
        _ = array_astype_into(Int(src.unsafe_ptr()), MEMBER_I64, 1, MutPointer[Int, MutUntrackedOrigin](
            unsafe_from_address=Int(ext.unsafe_ptr())), MEMBER_I8, Int(dst.unsafe_ptr()), n)
    except e:
        named = String(e)
    _ = len(src)  # read through their addresses by the call above
    _ = len(dst)
    _ = len(ext)
    require(named.find("element " + String(ARRAY_REDUCE_CHUNK + 5) + " (1000)") >= 0,
            "the refusal is not the first refused element in storage order: " + named)


def _f64_field(name: String, n: Int) -> ResultArray:
    var bytes = List[UInt8](length=max(n * 8, 8), fill=UInt8(0))
    return ResultArray(name.copy(), MEMBER_F64, 1, n, 0, bytes^)


def test_pair_dict_answer_and_reshape() raises:
    # Generator.dropout's (y, key): "values" -> "0", the key's fields "1.<name>" in the dict's order, the root a tuple
    var result = List[ResultArray]()
    result.append(_f64_field(String("values"), 6))
    result.append(_f64_field(String("seed"), 1))
    result.append(_f64_field(String("p"), 1))
    var names: List[String] = [String("p"), String("seed")]
    member_result_pair_dict(result, String("values"), names)
    require(result[0].name == "0" and result[1].name == "1.p" and result[2].name == "1.seed",
            "the pair answer's fields are not 0, 1.p, 1.seed in the dict's order")
    var nested = False
    for f in range(len(result)):  # small-loop(the answer's fields)
        if result[f].name == "@nesting":
            nested = True
    require(nested, "the pair answer declares no @nesting")
    # the answer laid out in X's shape (2, 1, 3): the bytes kept, rank 3
    var dims: List[Int] = [2, 1, 3]
    member_result_reshape(result[0], dims^)
    require(result[0].rank == 3 and result[0].rows == 2 and result[0].cols == 3 and result[0].count() == 6,
            "the answer is not laid out at (2, 1, 3)")


def test_bool_targets_cast_to_float32() raises:
    # MATLAB's logical y to a regressor (thin4-g2 check 1): the BOOL targets read as float32 0.0 / 1.0
    var y: List[UInt8] = [1, 0, 1, 1]
    var held = List[Float32]()
    var cast = member_host_cast(MemberMatrix(Int(y.unsafe_ptr()), 4, 1, MEMBER_BOOL), True, held, True)
    _ = len(y)  # read through its address by the cast
    require(cast.dtype == MEMBER_F32 and cast.rows == 4, "a BOOL y was not cast to float32 rows")
    var p = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=cast.data)
    require(p[0] == Float32(1.0) and p[1] == Float32(0.0) and p[3] == Float32(1.0), "the BOOL targets are not 1 / 0")
    _ = len(held)
    # lane thin5-core (D2 g): a BOOL X (not targets) passes through as given: k-NN / GP read boolean fingerprint rows
    var x_held = List[Float32]()
    var x = member_host_cast(MemberMatrix(Int(y.unsafe_ptr()), 2, 2, MEMBER_BOOL), True, x_held)
    _ = len(y)
    require(x.dtype == MEMBER_BOOL and x.data == Int(y.unsafe_ptr()) and len(x_held) == 0,
            "a BOOL X was cast; it passes through to the member as given")


def test_bool32_labels_widen_and_answer() raises:
    # R's logical (D2): 4-byte words read as int64 0 / 1, written back as 4-byte 0 / 1; 4 bytes a value
    require(member_dtype_bytes(MEMBER_BOOL32) == 4 and member_keeps_label_dtype(MEMBER_BOOL32),
            "MOJOLEARN_DTYPE_BOOL32 is not a 4-byte kept label dtype")
    var y: List[Int32] = [1, 0, 1]
    var wide = List[Int64](length=3, fill=Int64(-1))
    member_convert(Int(y.unsafe_ptr()), MEMBER_BOOL32, 1, Int(wide.unsafe_ptr()), MEMBER_I64, 3, 1, False)
    require(Int(wide[0]) == 1 and Int(wide[1]) == 0 and Int(wide[2]) == 1, "BOOL32 labels did not widen to 1, 0, 1")
    var back = List[Int32](length=3, fill=Int32(7))
    member_convert(Int(wide.unsafe_ptr()), MEMBER_I64, 1, Int(back.unsafe_ptr()), MEMBER_BOOL32, 3, 1, False)
    _ = wide^
    require(Int(back[1]) == 0 and Int(back[2]) == 1, "int64 labels were not written as BOOL32 words")
    _ = len(y)
    var targets: List[Int32] = [0, 1]
    var held = List[Float32]()
    var cast = member_host_cast(MemberMatrix(Int(targets.unsafe_ptr()), 2, 1, MEMBER_BOOL32), True, held, True)
    _ = len(targets)
    require(cast.dtype == MEMBER_F32 and MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=cast.data)[1]
            == Float32(1.0), "BOOL32 targets were not cast to float32")
    _ = len(held)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

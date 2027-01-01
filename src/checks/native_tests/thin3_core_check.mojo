# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE THIN3-CORE NATIVE CHECK (lane thin3-core, 2026-12-09): what the third adapter pass moved into the core or
fixed there, checked on the host column through the core bodies the C library calls:

  THE RAGGED X (core/member_call_forms.mojo `member_call_ragged`; adapters-dedup-PLAN.md row 31): a ragged method's
  items given as an ARRAY LIST are joined once into X (1 x total, the item dtype) with y their lengths (d x 1 int64);
  an item of another dtype is refused in words before anything is joined.
  THE LIST FORM'S DSTS BEFORE THE CALL (core/member_result.mojo `member_result_list_dsts_ready`): a wrong dst count or
  columns refused before the member runs.
  THE COLUMN-MAJOR N-D READ IN ONE PASS (core/result_store.mojo `_result_copy_column_major_nd`): a rank-3 int64 field
  read column-major as float64 (the dtype converted in the same pass); the walk it is read by, from every first element.
  THE PAIRS FORM ACROSS THE CORES (core/member_result.mojo `member_result_pairs`): every split's pair the same as its
  flat rows, for a window large enough to split across tasks.

Cost: no state, no fit: values built in memory. The tests are independent units, run by TestSuite (each its own case).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.member_dtypes import MEMBER_I64, MEMBER_U8, MEMBER_F64
from core.abi.abi_core import MemberCall, MemberMatrix
from core.device_route import DeviceRoute
from core.member_call_forms import member_call_ragged
from core.member_result import member_result_list_dsts_ready, member_result_pairs
from core.result_store import ResultArray, result_copy, AxisWalk, RESULT_LAYOUT_COLUMN_MAJOR


def _ints(name: String, values: List[Int]) -> ResultArray:
    """A rank-1 int64 field of `values`."""
    var n = len(values)
    var bytes = List[UInt8](length=max(n * 8, 8), fill=UInt8(0))
    var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))
    for i in range(n):  # small-loop(the test's values)
        words[i] = Int64(values[i])
    return ResultArray(name.copy(), MEMBER_I64, 1, n, 0, bytes^)


def test_ragged_items_are_joined_with_their_lengths() raises:
    # three documents "ab", "", "xyz" as U8 items (rank 1), the C block's words as an adapter lends them
    var a: List[UInt8] = [97, 98]
    var b: List[UInt8] = [0]  # (an empty item: its data is never read)
    var c: List[UInt8] = [120, 121, 122]
    var s0: List[Int64] = [2]
    var s1: List[Int64] = [0]
    var s2: List[Int64] = [3]
    var data: List[Int] = [Int(a.unsafe_ptr()), Int(b.unsafe_ptr()), Int(c.unsafe_ptr())]
    var ranks: List[Int64] = [1, 1, 1]
    var shapes: List[Int] = [Int(s0.unsafe_ptr()), Int(s1.unsafe_ptr()), Int(s2.unsafe_ptr())]
    var dtypes: List[Int64] = [Int64(MEMBER_U8), Int64(MEMBER_U8), Int64(MEMBER_U8)]
    var call = MemberCall(DeviceRoute(0))
    var held_x = List[UInt8]()
    var held_y = List[Int64]()
    var taken = member_call_ragged(String("BpeTokenizer"), MEMBER_U8, 3, 0, Int(data.unsafe_ptr()),
                                   Int(ranks.unsafe_ptr()), Int(shapes.unsafe_ptr()), Int(dtypes.unsafe_ptr()), call,
                                   held_x, held_y)
    require(taken and call.x.rows == 1 and call.x.cols == 5 and call.x.dtype == MEMBER_U8,
            "the ragged items were not joined into one 1 x 5 uint8 X")
    require(held_x[0] == 97 and held_x[1] == 98 and held_x[2] == 120 and held_x[4] == 122,
            "the joined X does not hold the items back to back")
    require(call.y.rows == 3 and call.y.cols == 1 and call.y.dtype == MEMBER_I64 and Int(held_y[0]) == 2
            and Int(held_y[1]) == 0 and Int(held_y[2]) == 3, "y is not the items' lengths (2, 0, 3)")
    _ = len(data)
    _ = len(shapes)
    _ = len(a)
    _ = len(b)
    _ = len(c)
    _ = len(s0)
    _ = len(s1)
    _ = len(s2)
    _ = len(ranks)
    _ = len(dtypes)


def test_ragged_item_of_another_dtype_is_refused() raises:
    var a: List[Int64] = [1, 2]
    var s0: List[Int64] = [2]
    var data: List[Int] = [Int(a.unsafe_ptr())]
    var ranks: List[Int64] = [1]
    var shapes: List[Int] = [Int(s0.unsafe_ptr())]
    var dtypes: List[Int64] = [Int64(MEMBER_I64)]
    var call = MemberCall(DeviceRoute(0))
    var held_x = List[UInt8]()
    var held_y = List[Int64]()
    var refused = False
    try:
        _ = member_call_ragged(String("BpeTokenizer"), MEMBER_U8, 1, 0, Int(data.unsafe_ptr()), Int(ranks.unsafe_ptr()),
                               Int(shapes.unsafe_ptr()), Int(dtypes.unsafe_ptr()), call, held_x, held_y)
    except error:
        refused = String(error).find("item 0 of X") >= 0
    require(refused and not call.x.given(), "an int64 item of a uint8 ragged X was not refused before the join")
    _ = len(data)
    _ = len(shapes)
    _ = len(a)
    _ = len(s0)
    _ = len(ranks)
    _ = len(dtypes)


def test_list_dsts_checked_before_the_call() raises:
    var sizes: List[Int] = [2, 3]
    var first = List[Int64](length=8, fill=Int64(-1))
    var dsts = List[MemberMatrix]()
    dsts.append(MemberMatrix(Int(first.unsafe_ptr()), 4, 2, MEMBER_I64))
    var refused = False
    try:
        member_result_list_dsts_ready(sizes, dsts)
    except error:
        refused = String(error).find("give 2 dsts") >= 0
    require(refused and Int(first[0]) == -1, "one dst for two outputs was not refused before the call")
    _ = len(first)


def test_rank3_column_major_read_converts_in_one_pass() raises:
    # a 2 x 3 x 2 int64 field holding 0 .. 11 in C order, read column-major as float64
    var values = List[Int]()
    for k in range(12):  # small-loop(the test's elements)
        values.append(k)
    var field = _ints(String("cube"), values)
    field.rank = 3
    field.rows = 2
    field.cols = 6
    field.shape = [2, 3, 2]
    var out = List[Float64](length=12, fill=Float64(-1.0))
    result_copy(field, Int(out.unsafe_ptr()), 12 * 8, MEMBER_F64 | RESULT_LAYOUT_COLUMN_MAJOR)
    require(out[0] == 0.0 and out[1] == 6.0 and out[2] == 2.0 and out[6] == 1.0 and out[11] == 11.0,
            "a rank-3 int64 field read column-major as float64 is not the Fortran-order values")
    _ = len(out)


def test_the_walk_of_an_array_from_any_element() raises:
    # audit w1374 (core/result_store.mojo AxisWalk): a (4, 2, 3) array walked from every element a task can start at. The
    # offset is index x stride summed over the axes, the fastest first: here i0 x 6 + i1 x 3 - i2 (a stride may be
    # negative), worked out beside the walk by three loops. Fails on a wrong first element and on a lost carry
    var offsets = List[Int]()
    for i2 in range(3):  # small-loop(the slowest axis)
        for i1 in range(2):  # small-loop(the axis between)
            for i0 in range(4):  # small-loop(the fastest axis)
                offsets.append(6 * i0 + 3 * i1 - i2)
    for first in range(24):  # small-loop(every element a task can start at)
        var extents: List[Int] = [4, 2, 3]
        var strides: List[Int] = [6, 3, -1]
        var walk = AxisWalk(first, extents^, strides^)
        for q in range(first, 24):  # small-loop(the elements from there on)
            require(walk.offset == offsets[q], "the walk from element " + String(first) + " is wrong at " + String(q))
            walk.step()
    # an array of no axis is one element, at offset 0
    var point = AxisWalk(0, List[Int](), List[Int]())
    require(point.offset == 0, "a scalar lies at offset 0")
    point.step()
    require(point.offset == 0, "a scalar has no next element")


def test_rank3_uint8_first_extent_one_reads_column_major() raises:
    # thin3-g2 NEEDS 3: a (1, 2, 3) uint8 field holding 0 .. 5 in C order read column-major: dst q = i1 + 2 i2
    var bytes: List[UInt8] = [0, 1, 2, 3, 4, 5, 0, 0]
    var field = ResultArray(String("cube"), MEMBER_U8, 3, 1, 6, bytes^)
    field.shape = [1, 2, 3]
    var out = List[UInt8](length=6, fill=UInt8(255))
    result_copy(field, Int(out.unsafe_ptr()), 6, MEMBER_U8 | RESULT_LAYOUT_COLUMN_MAJOR)
    require(out[0] == 0 and out[1] == 3 and out[2] == 1 and out[3] == 4 and out[4] == 2 and out[5] == 5,
            "a (1, 2, 3) uint8 field was not written in column-major order")
    _ = len(out)


def test_pairs_across_tasks_match_the_flat_rows() raises:
    # 3000 splits of one train row and one test row each: split j's train [j], test [j + 1]
    var n = 3000
    var train = List[Int]()
    var test = List[Int]()
    var ends = List[Int]()
    for j in range(n):  # small-loop(the test's splits)
        train.append(j)
        test.append(j + 1)
        ends.append(j + 1)
    var fields = List[ResultArray]()
    fields.append(_ints(String("train"), train))
    fields.append(_ints(String("train_ends"), ends))
    fields.append(_ints(String("test"), test))
    fields.append(_ints(String("test_ends"), ends))
    member_result_pairs(fields, String("train"), String("test"))
    var ok = len(fields) == 2 * n + 3
    for j in range(n):  # small-loop(the test's splits)
        var tr = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(fields[2 * j].data.unsafe_ptr()))
        var te = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(fields[2 * j + 1].data.unsafe_ptr()))
        if fields[2 * j].name != String(j) + ".0" or Int(tr[0]) != j or Int(te[0]) != j + 1:
            ok = False
    require(ok, "a split's pair across the tasks differs from its flat rows")
    _ = fields^  # (lane cxc-checks, 2026-12-11) the last split's tr / te loads follow fields' last named use


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

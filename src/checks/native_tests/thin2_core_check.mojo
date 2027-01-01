# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE THIN2-CORE NATIVE CHECK (lane thin2-core, 2026-12-09): what the second adapter wave moved into the core, checked
on the host column through the core bodies the C library calls:

  THE PAIRS FORM (core/member_result.mojo `member_result_pairs`; an "iterated" window method's "pairs":
  LeavePOut.split_window): the four flat fields (train, train_ends, test, test_ends) answered as the list of
  (train, test) pairs "<j>.0" / "<j>.1" with "@nesting" (each "<j>" a TUPLE of 2, the root a LIST), in split order, the
  RESULT's form FIELDS and nested; ends that pass their field are refused.
  THE LIST FORM IN PLACE (core/member_result.mojo `member_result_list_into`; capi mojolearn_member_list_counts and
  mojolearn_member_call_named with one dst per output): a several-output answer's columns cut straight into the
  caller's dsts, a dst of the wrong shape refused before anything is written.
  THE RESULT CONTAINERS (core/member_result.mojo, core/result_store.mojo; adapters-thin-TABLE.md rows 16-17, 32, 37):
  state handles as (family, handle) rows, a padded U8 text as one TEXT value, a rank-3 field read column-major.
  CONTAINER ITEMS IN THEIR CLASS (core/member_container_result.mojo `container_int_dtype`): an int item of an int32
  read is int32, of a float read int64.

Cost: no state, no fit: values built in memory. The tests are independent units, run by TestSuite (each its own case).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.member_dtypes import MEMBER_I64, MEMBER_I32, MEMBER_F64
from core.abi.abi_core import MemberMatrix
from core.member_schema_types import SCHEMA_ITEM_INT
from core.member_container_result import container_item, container_int_dtype
from core.result_store import ResultArray, FunctionResult, RESULT_ANSWER_FIELDS, RESULT_FORM_LIST, RESULT_FORM_TUPLE
from core.result_store import result_copy, RESULT_LAYOUT_COLUMN_MAJOR
from core.member_result import member_result_pairs, member_result_list_into
from core.member_result import member_result_text_value, member_result_state_rows


def _ints(name: String, values: List[Int]) -> ResultArray:
    """A rank-1 int64 field of `values`."""
    var n = len(values)
    var bytes = List[UInt8](length=max(n * 8, 8), fill=UInt8(0))
    var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))
    for i in range(n):  # small-loop(a handful of test values)
        words[i] = Int64(values[i])
    return ResultArray(name.copy(), MEMBER_I64, 1, n, 0, bytes^)


def _values(field: ResultArray) -> List[Int]:
    var out = List[Int]()
    var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(field.data.unsafe_ptr()))
    for i in range(field.count()):  # small-loop(a handful of test values)
        out.append(Int(words[i]))
    return out^


def _at(result: List[ResultArray], name: String) -> Int:
    for f in range(len(result)):  # small-loop(the test's fields)
        if result[f].name == name:
            return f
    return -1


def _same(a: List[Int], b: List[Int]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(a handful of test values)
        if a[i] != b[i]:
            return False
    return True


def test_pairs_form_cuts_the_window_into_train_test_pairs() raises:
    # three splits of LeavePOut(p=1) on 3 rows, scikit-learn's order: test [0], [1], [2]; train the other rows
    var fields = List[ResultArray]()
    var train: List[Int] = [1, 2, 0, 2, 0, 1]
    var train_ends: List[Int] = [2, 4, 6]
    var test: List[Int] = [0, 1, 2]
    var test_ends: List[Int] = [1, 2, 3]
    fields.append(_ints(String("train"), train))
    fields.append(_ints(String("train_ends"), train_ends))
    fields.append(_ints(String("test"), test))
    fields.append(_ints(String("test_ends"), test_ends))
    member_result_pairs(fields, String("train"), String("test"))
    require(_at(fields, String("train")) < 0 and _at(fields, String("test_ends")) < 0,
            "the four flat fields are still in the RESULT")
    var want_train: List[Int] = [1, 2]
    require(_same(_values(fields[_at(fields, String("0.0"))]), want_train), "split 0's train is not [1, 2]")
    var want_test: List[Int] = [2]
    require(_same(_values(fields[_at(fields, String("2.1"))]), want_test), "split 2's test is not [2]")
    var middle: List[Int] = [0, 2]
    require(_same(_values(fields[_at(fields, String("1.0"))]), middle), "split 1's train is not [0, 2]")
    # the nesting: "0", "1", "2" TUPLEs of 2, then the root "" a LIST of 3
    var forms = _values(fields[_at(fields, String("@nesting_forms"))])
    var counts = _values(fields[_at(fields, String("@nesting_counts"))])
    var want_forms: List[Int] = [RESULT_FORM_TUPLE, RESULT_FORM_TUPLE, RESULT_FORM_TUPLE, RESULT_FORM_LIST]
    var want_counts: List[Int] = [2, 2, 2, 3]
    require(_same(forms, want_forms) and _same(counts, want_counts), "the pairs' nesting is not 3 tuples in a list")
    var result = FunctionResult(-1, fields^)
    require(result.form == RESULT_ANSWER_FIELDS and result.nested and len(result.public) == 6,
            "the pairs RESULT is not the nested FIELDS form of six public fields")


def test_pairs_form_refuses_ends_past_the_field() raises:
    var fields = List[ResultArray]()
    var train: List[Int] = [1, 2]
    var train_ends: List[Int] = [3]
    var test: List[Int] = [0]
    var test_ends: List[Int] = [1]
    fields.append(_ints(String("train"), train))
    fields.append(_ints(String("train_ends"), train_ends))
    fields.append(_ints(String("test"), test))
    fields.append(_ints(String("test_ends"), test_ends))
    var refused = False
    try:
        member_result_pairs(fields, String("train"), String("test"))
    except error:
        refused = String(error).find("past its 2 rows") >= 0
    require(refused, "ends past the field were not refused in words")


def test_list_form_into_dsts_writes_each_output_in_place() raises:
    # a two-output fit's answer, 3 rows x (2 + 3) columns: row r, column c holds 10 r + c
    var answer = List[Int]()
    for r in range(3):  # small-loop(the test's rows)
        for c in range(5):  # small-loop(the test's columns)
            answer.append(10 * r + c)
    var whole = _ints(String("proba"), answer)
    whole.rank = 2
    whole.rows = 3
    whole.cols = 5
    var first = List[Int64](length=6, fill=Int64(-1))
    var second = List[Int64](length=9, fill=Int64(-1))
    var dsts = List[MemberMatrix]()
    dsts.append(MemberMatrix(Int(first.unsafe_ptr()), 3, 2, MEMBER_I64))
    dsts.append(MemberMatrix(Int(second.unsafe_ptr()), 3, 3, MEMBER_I64))
    var sizes: List[Int] = [2, 3]
    member_result_list_into(whole, sizes, dsts)
    require(Int(first[0]) == 0 and Int(first[1]) == 1 and Int(first[4]) == 20 and Int(first[5]) == 21,
            "output 0's dst is not the answer's first two columns")
    require(Int(second[0]) == 2 and Int(second[2]) == 4 and Int(second[3]) == 12 and Int(second[8]) == 24,
            "output 1's dst is not the answer's last three columns")
    _ = len(first)  # written through the dsts above
    _ = len(second)


def test_list_form_into_dsts_refuses_a_wrong_dst() raises:
    var answer: List[Int] = [0, 1, 2, 3]
    var whole = _ints(String("proba"), answer)
    whole.rank = 2
    whole.rows = 2
    whole.cols = 2
    var first = List[Int64](length=2, fill=Int64(-1))
    var second = List[Int64](length=4, fill=Int64(-1))
    var dsts = List[MemberMatrix]()
    dsts.append(MemberMatrix(Int(first.unsafe_ptr()), 2, 1, MEMBER_I64))
    dsts.append(MemberMatrix(Int(second.unsafe_ptr()), 2, 2, MEMBER_I64))  # the answer's second output is 2 x 1
    var sizes: List[Int] = [1, 1]
    var refused = False
    try:
        member_result_list_into(whole, sizes, dsts)
    except error:
        refused = String(error).find("dst 1 holds output 1") >= 0
    require(refused and Int(first[0]) == -1, "a dst of the wrong shape was not refused before any write")
    _ = len(first)
    _ = len(second)


def test_rank3_field_reads_column_major() raises:
    # row 37: a 2 x 3 x 2 int64 field holding 0 .. 11 in C order, read in Fortran order (the first axis fastest)
    var values = List[Int]()
    for k in range(12):  # small-loop(the test's elements)
        values.append(k)
    var field = _ints(String("cube"), values)
    field.rank = 3
    field.rows = 2
    field.cols = 6
    field.shape = [2, 3, 2]
    var out = List[Int64](length=12, fill=Int64(-1))
    result_copy(field, Int(out.unsafe_ptr()), 12 * 8, MEMBER_I64 | RESULT_LAYOUT_COLUMN_MAJOR)
    # dst q = i0 + 2 (i1 + 3 i2) holds src (i0 3 + i1) 2 + i2
    require(Int(out[0]) == 0 and Int(out[1]) == 6 and Int(out[2]) == 2 and Int(out[6]) == 1 and Int(out[11]) == 11,
            "a rank-3 field was not written in column-major order")
    _ = len(out)


def test_text_output_is_one_text_value() raises:
    # row 32: a U8 "json" output padded with NULs answered as ONE TEXT value, NUL-ended once
    var bytes: List[UInt8] = [123, 125, 0, 0, 0]  # "{}" and its padding
    var field = ResultArray(String("config"), 4, 1, 5, 0, bytes^)  # MEMBER_U8 4
    var text = member_result_text_value(field)
    require(text.dtype == 5 and text.rank == 0 and len(text.data) == 3 and text.data[0] == 123 and text.data[2] == 0,
            "a padded U8 text was not answered as the one TEXT value \"{}\"")


def test_state_handles_answered_as_family_handle_rows() raises:
    # rows 16-17: cross_validate's estimators (handles 11, 0, 13) with their families (57, 57, 57)
    var handles: List[Int] = [11, 0, 13]
    var families: List[Int] = [57, 57, 57]
    var rows = member_result_state_rows(_ints(String("estimator"), handles), _ints(String("estimator_family"), families))
    var words = _values(rows)
    var want: List[Int] = [57, 11, 57, 0, 57, 13]
    require(rows.rank == 2 and rows.rows == 3 and rows.cols == 2 and _same(words, want) and rows.name == "estimator",
            "the handles were not answered as (family, handle) rows")


def test_container_int_items_in_the_read_class() raises:
    # item 5: an "int" item of an int32 read is an int32 field, of a float read an int64 field (Python's int)
    require(container_int_dtype(MEMBER_I32) == MEMBER_I32 and container_int_dtype(MEMBER_F64) == MEMBER_I64,
            "the int item class is not the read's integer class")
    var item = container_item(String("0"), 0.0, Int64(7), True, SCHEMA_ITEM_INT, MEMBER_I32)
    require(item.dtype == MEMBER_I32 and len(item.data) == 4 and item.data[0] == 7 and item.rank == 0,
            "an int item of an int32 read is not one int32 element")
    var wide = container_item(String("1"), 3.0, Int64(0), False, SCHEMA_ITEM_INT)
    require(wide.dtype == MEMBER_I64 and len(wide.data) == 8 and wide.data[0] == 3,
            "an int item of a float read is not one int64 element")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""THE THIN2-CORE NATIVE CHECK (lane thin2-core, 2026-12-09): what the second adapter wave moved into the core, checked
on the host column through the core bodies the C library calls:

  THE PAIRS FORM (core/member_result.mojo `member_result_pairs`; an "iterated" window method's "pairs":
  LeavePOut.split_window): the four flat fields (train, train_ends, test, test_ends) answered as the list of
  (train, test) pairs "<j>.0" / "<j>.1" with "@nesting" (each "<j>" a TUPLE of 2, the root a LIST), in split order, the
  RESULT's form FIELDS and nested; ends that pass their field are refused.

Cost: no state, no fit: values built in memory. The tests are independent units, run by TestSuite (each its own case).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.member_abi import MEMBER_I64
from core.result_store import ResultArray, FunctionResult, RESULT_ANSWER_FIELDS, RESULT_FORM_LIST, RESULT_FORM_TUPLE
from core.member_result import member_result_pairs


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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

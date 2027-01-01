# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AlternatingLeastSquares.recommend / similar_items with an id that has no factor row (x_decomp/als_run.mojo
`als_id_check`, called by decomposition/xdecomp_member.mojo before N is read and again over the factor store).

  IN RANGE  ids 0 and rows - 1 pass.
  REFUSED   an id past the last row, a negative id and any id of an empty store are refused as IndexError with the
            method, the id, the row count and the valid range, word for word.

Fault arm (tools/identity_lanes/native_faults.checks, "als-id-range"): x_decomp/sabotage/als_id_range_last_row.patch
lets the id equal to the row count through; REFUSED fails.
  FILTER    implicit's filter_items as the skip row (`als_filter_row`): the listed ids marked, by hand, and an id
            outside the items refused. Fault arm "als-filter-items": x_decomp/sabotage/als_filter_items_ignored.patch
            marks nothing; FILTER fails.
  BATCH     implicit's batch form (an array of ids), every row's top N by hand on the host kit
            (`test_batch_rows`). Fault arm "als-batch-rows": x_decomp/sabotage/als_batch_rows_first_row.patch ranks
            row 0's scores for every id; BATCH fails.
  ONE BODY  a half-step over a dense matrix of confidences and over the listed entries mojolearn.recsys gives
            (`test_one_body`): the same bits. Fault arm "als-listed-weight":
            x_decomp/sabotage/als_listed_weight.patch; ONE BODY fails.
Cost: no fit; string checks, a five-item row, a 3-user x 4-item hand fixture and two rows solved twice.
"""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.entry_table import EntryRef, entry_ref_call, entry_ref_word
from x_decomp.als_cells import ALS_RAISED
from x_decomp.als_run import als_filter_row, als_id_check, als_recommend_rows_run
from x_decomp.cells import F32Ptr
from x_decomp.decomp_kit_run import DKit, DK_HAS_IDN_FLAGS
from x_decomp.descriptor_host import x_decomp_host_v1
from x_decomp.descriptor_schema import XD_ALS_ROWS, XD_OPERATION_COUNT
from x_decomp.host import HostExec


def _refusal(method: String, name: String, index: Int, rows: Int, what: String) -> String:
    try:
        als_id_check(method, name, index, rows, what)
    except error:
        return String(error)
    return String("")


def test_ids_in_range_pass() raises:
    require(_refusal("recommend", "userid", 0, 12, "users") == "", "userid 0 of 12 users passes")
    require(_refusal("recommend", "userid", 11, 12, "users") == "", "userid 11 of 12 users passes")
    require(_refusal("similar_items", "itemid", 2, 3, "items") == "", "itemid 2 of 3 items passes")


def test_ids_out_of_range_refused() raises:
    var past = _refusal("similar_items", "itemid", 3, 3, "items")
    require(past == "IndexError: similar_items: itemid 3 is out of range for the 3 items of the fit; valid ids are 0 to 2",
        "itemid 3 of 3 items: " + past)
    var negative = _refusal("recommend", "userid", -1, 12, "users")
    require(negative == "IndexError: recommend: userid -1 is out of range for the 12 users of the fit; valid ids are 0 to 11",
        "userid -1: " + negative)
    var empty = _refusal("similar_items", "itemid", 0, 0, "items")
    require(empty == "IndexError: similar_items: itemid 0 is out of range for the 0 items of the fit; there are none",
        "itemid 0 of no items: " + empty)


def test_filter_items_row() raises:
    """implicit's filter_items (`als_filter_row`): ids [3, 0, 3] over 5 items mark items 0 and 3 only (1.0), the
    rest 0.0; an id of 5, -1 or 1.5 is refused as an IndexError naming it."""
    var ids: List[Float64] = [3.0, 0.0, 3.0]
    var row = als_filter_row(Int(ids.unsafe_ptr()), 3, 5, String("recommend"), String("filter_items"), String("items"))
    _ = len(ids)
    var want: List[Float32] = [1.0, 0.0, 0.0, 1.0, 0.0]
    require(len(row) == 5, "the filter row spans the 5 items")
    for i in range(5):  # small-loop(five items)
        require(row[i] == want[i], "filter row item " + String(i) + ": " + String(row[i]))
    var past: List[Float64] = [5.0]
    var text = String("")
    try:
        _ = als_filter_row(Int(past.unsafe_ptr()), 1, 5, String("similar_items"), String("filter_items"), String("items"))
    except error:
        text = String(error)
    _ = len(past)
    require(text == "IndexError: similar_items: filter_items id 5 is out of range for the 5 items of the fit; "
        + "valid ids are 0 to 4", "filter_items id 5: " + text)
    var bads: List[Float64] = [-1.0, 1.5]
    for k in range(len(bads)):  # small-loop(two refused ids)
        var bad = bads[k]
        var one: List[Float64] = [bad]
        var refused = False
        try:
            _ = als_filter_row(Int(one.unsafe_ptr()), 1, 5, String("recommend"), String("filter_items"), String("items"))
        except error:
            refused = String(error).startswith("IndexError: recommend: filter_items id")
        _ = len(one)
        require(refused, "filter_items id " + String(bad) + " was not refused")


def _host_kit() -> DKit:
    """A kit over the host x_decomp image (the CPU column), as oracle_linalg_dense's."""
    return DKit(EntryRef(x_decomp_host_v1, entry_ref_word(Int(GLOBAL_NUMERIC_MODE), 0, XD_OPERATION_COUNT)), True,
                False, DK_HAS_IDN_FLAGS)


def _same_i(got: List[Int32], want: List[Int32]) -> Bool:
    if len(got) != len(want):
        return False
    for i in range(len(got)):  # small-loop(six answers)
        if got[i] != want[i]:
            return False
    return True


def _same_f(got: List[Float32], want: List[Float32]) -> Bool:
    if len(got) != len(want):
        return False
    for i in range(len(got)):  # small-loop(six answers)
        if got[i].to_bits() != want[i].to_bits():
            return False
    return True


def test_batch_rows() raises:
    """implicit's batch recommend / similar_items (`als_recommend_rows_run`, `als_similar_rows_run`, one top-N of
    every row), by hand. users u0 = (1, 0), u1 = (0, 1), u2 = (1, 1); items i0 = (3, 0), i1 = (0, 2), i2 = (1, 1),
    i3 = (2, 2). Scores: u2 -> (3, 2, 2, 4), u0 -> (3, 0, 1, 2). recommend([2, 0], N=3, filter_items=[3]): u2 ->
    ids 0, 1, 2 (scores 3, 2, 2; the tie 2 = 2 by the smaller id), u0 -> ids 0, 2, 1 (3, 1, 0). With user_items one
    row per id, u2's row liking item 0: u2 -> ids 1, 2, -1 (2, 2, -inf), u0 unchanged. Fault arm "als-batch-rows"
    ranks row 0's scores for every id; the second row then answers u2's order."""
    var u: List[Float32] = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    var it: List[Float32] = [3.0, 0.0, 0.0, 2.0, 1.0, 1.0, 2.0, 2.0]
    var fi: List[Float64] = [3.0]
    var frow = als_filter_row(Int(fi.unsafe_ptr()), 1, 4, String("recommend"), String("filter_items"), String("items"))
    var ids: List[Int] = [2, 0]
    var got_ids = List[Int32](length=6, fill=Int32(0))
    var got_scores = List[Float32](length=6, fill=Float32(0))
    var kit = _host_kit()
    var users = kit.borrow(Int(u.unsafe_ptr()), 3, 2)
    var items = kit.borrow(Int(it.unsafe_ptr()), 4, 2)
    als_recommend_rows_run(kit, users, items, ids, 3, -1, List[Int](), Int(frow.unsafe_ptr()),
                           Int(got_ids.unsafe_ptr()), Int(got_scores.unsafe_ptr()))
    var want_ids: List[Int32] = [0, 1, 2, 0, 2, 1]
    var want_scores: List[Float32] = [3.0, 2.0, 2.0, 3.0, 1.0, 0.0]
    require(_same_i(got_ids, want_ids), "recommend([2, 0], N=3, filter_items=[3]): ids")
    require(_same_f(got_scores, want_scores), "recommend([2, 0], N=3, filter_items=[3]): scores")
    # user_items one row per requested id: u2 likes item 0, u0 nothing
    var liked: List[Float32] = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    var r = kit.borrow(Int(liked.unsafe_ptr()), 2, 4)
    var skip_rows: List[Int] = [0, 1]
    als_recommend_rows_run(kit, users, items, ids, 3, r, skip_rows, Int(frow.unsafe_ptr()),
                           Int(got_ids.unsafe_ptr()), Int(got_scores.unsafe_ptr()))
    var neg_inf = bitcast[DType.float32](UInt32(0xFF800000))
    var want_ids2: List[Int32] = [1, 2, -1, 0, 2, 1]
    var want_scores2: List[Float32] = [2.0, 2.0, neg_inf, 3.0, 1.0, 0.0]
    require(_same_i(got_ids, want_ids2), "recommend with liked rows: ids")
    require(_same_f(got_scores, want_scores2), "recommend with liked rows: scores")
    kit.close()
    _ = len(u)
    _ = len(it)
    _ = len(fi)
    _ = len(frow)
    _ = len(liked)


def test_one_body() raises:
    """A dense matrix of confidences c (the estimator's form) and the listed numbers r = c - 1 with alpha 1 (recsys.als_fit's form,
    XD_ALS_ROWS) are one least-squares problem and one body: the same bits, exactly solved and by conjugate gradients. By hand, with
    Y = ((1, 0), (0, 1), (1, 1)), reg 1 and the rows (1, 0, 2), (0, 3, 0): ((6, 3), (3, 5)) x = (5, 3) gives (16, 3) / 21 and
    ((3, 1), (1, 6)) x = (0, 4) gives (-4, 12) / 17. Fault arm "als-listed-weight" counts a listed entry's weight once more."""
    var dense: List[Float32] = [2.0, 0.0, 3.0, 0.0, 4.0, 0.0]
    var numbers: List[Float32] = [1.0, 2.0, 3.0]
    var offsets: List[Int32] = [0, 2, 3]
    var places: List[Int32] = [0, 2, 1]
    var y: List[Float32] = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    var yty: List[Float32] = [2.0, 1.0, 1.0, 2.0]
    var want: List[Float32] = [0.7619048, 0.1428571, -0.2352941, 0.7058824]
    var entry = EntryRef(x_decomp_host_v1, entry_ref_word(Int(GLOBAL_NUMERIC_MODE), 0, XD_OPERATION_COUNT))
    for steps in range(0, 3, 2):  # small-loop(the exact solve, then two steps)
        var held = List[Float32](length=4, fill=Float32(0))
        var listed = List[Float32](length=4, fill=Float32(0))
        var flags = List[Float32](length=2, fill=Float32(0))
        var scratch = List[Float32](length=12, fill=Float32(0))
        var pc = F32Ptr(unsafe_from_address=Int(dense.unsafe_ptr()))
        var py = F32Ptr(unsafe_from_address=Int(y.unsafe_ptr()))
        var pg = F32Ptr(unsafe_from_address=Int(yty.unsafe_ptr()))
        var px = F32Ptr(unsafe_from_address=Int(held.unsafe_ptr()))
        var pf = F32Ptr(unsafe_from_address=Int(flags.unsafe_ptr()))
        if steps == 0:
            HostExec.als_rows(pc, py, pg, px, pf, 2, 3, 2, Float32(1))
        else:
            HostExec.als_cg_rows(pc, py, pg, px, pf, 2, 3, 2, Float32(1), steps)
        var words: List[Int] = [Int(numbers.unsafe_ptr()), Int(offsets.unsafe_ptr()), Int(places.unsafe_ptr()), Int(y.unsafe_ptr()),
                                Int(yty.unsafe_ptr()), Int(listed.unsafe_ptr()), Int(scratch.unsafe_ptr()), 2, 2, 2, ALS_RAISED, steps]
        var none = List[Int]()
        var floats: List[Float64] = [1.0, 1.0]
        _ = entry_ref_call(entry, XD_ALS_ROWS, none, words, floats)
        require(_same_f(listed, held), "listed and dense rows differ at " + String(steps) + " steps")
        for i in range(4):  # small-loop(four numbers)
            require(abs(listed[i] - want[i]) < Float32(3e-7) if steps == 0 else abs(listed[i] - want[i]) < Float32(2e-6),
                    "number " + String(i) + " at " + String(steps) + " steps: " + String(listed[i]))
        _ = len(flags)
        _ = len(scratch)
    _ = len(dense)
    _ = len(numbers)
    _ = len(offsets)
    _ = len(places)
    _ = len(y)
    _ = len(yty)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

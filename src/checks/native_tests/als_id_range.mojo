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
Cost: no fit; string checks only.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from x_decomp.als_run import als_id_check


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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

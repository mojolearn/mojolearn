# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""woe_binning's refusal of a class weight of 0 (audit w991a, 2026-12-28; survival/scorecard_fn_entry.mojo `_class_weights`):
the function's own entry `scorecard_fn_entry_v1`, called as the generic C function call calls it, with class_weight a dict of
numeric keys, a form the verify tests of a function cannot state. Of the shares of a class whose records weigh nothing there is
no weight of evidence, so the call is refused; so are a negative weight and one whose class count is no float32. The refusal
comes before the column's table is called."""
from std.math import nan
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.member_dtypes import MEMBER_I64
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from survival.scorecard_fn_entry import (
    SC_FN_ADDRESSES, SC_FN_FLOATS, SC_FN_INTS, SC_FN_TABLE_SLOT, SC_FN_WOE_BINNING, _NO_DIGITS, scorecard_fn_entry_v1,
)
from x_prep.host.scorecard_host import scorecard_ops_host_v1


def _words_of(weight: Float64) raises -> String:
    """The refusal of woe_binning(X, y, class_weight={0: weight, 1: 1.0}) for four records; "" when it is taken."""
    var x: List[Float32] = [1.0, 2.0, 3.0, 4.0]
    var y: List[Int64] = [0, 1, 0, 1]
    var weights: List[Float64] = [0.0, 1.0, weight, 1.0]  # the dict's keys, then their weights
    var table: NativeDescriptorCall = scorecard_ops_host_v1
    var addresses = List[Int](length=SC_FN_ADDRESSES, fill=0)
    addresses[SC_FN_TABLE_SLOT] = Int(MutPointer(to=table))
    addresses[1] = Int(x.unsafe_ptr())
    addresses[2] = Int(y.unsafe_ptr())
    addresses[7] = Int(weights.unsafe_ptr())
    # (the request's layout stands above `_woe_binning`)
    var ints = List[Int](length=SC_FN_INTS, fill=0)
    ints[0] = 4
    ints[1] = 1
    ints[2] = 4
    ints[4] = MEMBER_I64
    ints[7] = 20
    ints[18] = 2
    ints[19] = 4
    ints[26] = _NO_DIGITS
    var floats = List[Float64](length=SC_FN_FLOATS, fill=0.0)
    floats[0] = 0.05
    floats[5] = nan[DType.float64]()
    floats[6] = 100.0
    var entry: NativeDescriptorCall = scorecard_fn_entry_v1
    var said = String("")
    try:
        _ = native_descriptor_call(entry, SC_FN_WOE_BINNING, addresses, ints, floats)
    except problem:
        said = String(problem)
    _ = len(x)
    _ = len(y)
    _ = len(weights)
    _ = table
    return said^


def test_a_class_weight_of_zero_is_refused() raises:
    var weights: List[Float64] = [0.0, -1.0, 1.0e-30, 1.0e30, nan[DType.float64]()]
    for i in range(len(weights)):  # small-loop(five literal weights)
        var said = _words_of(weights[i])
        require("ValueError: woe_binning: class_weight must hold weights above 0" in said,
                "class_weight {0: " + String(weights[i]) + ", 1: 1.0}: " + said)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

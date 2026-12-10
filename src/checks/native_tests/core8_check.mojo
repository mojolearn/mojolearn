# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""THE CORE8 NATIVE CHECK (lane core8, 2026-12-09): the core mechanisms lane core8 finished, each reached directly.

  RFE'S FIT EXTRAS (core/member_set_run.mojo `member_fit_extras_apply`): group ids and pairs handed to the member in
  the dtype the caller gave them (int64 kept int64, never narrowed); a held-out TABLE X's keys and info rows handed as
  `eval_x_text` / `_info` on every column, refused in the member ABI's words on a column selection; cleared after.

Cost: no fit, no device: a few words in memory. Independent units, run by TestSuite.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.device_route import DeviceRoute, DEVICE_CPU
from core.member_abi import MemberCall, MEMBER_I64, MEMBER_I32
from core.member_set_run import MemberFitExtras, member_fit_extras_apply, member_fit_extras_clear


def test_extras_keep_the_given_id_dtypes() raises:
    var groups: List[Int64] = [0, 0, 1, 1]
    var pairs: List[Int64] = [0, 1, 2, 3]
    var extras = MemberFitExtras()
    extras.rows = 4
    extras.groups = Int(groups.unsafe_ptr())
    extras.groups_dtype = MEMBER_I64
    extras.pairs = Int(pairs.unsafe_ptr())
    extras.pair_count = 2
    extras.pairs_dtype = MEMBER_I64
    var call = MemberCall(DeviceRoute(DEVICE_CPU))
    var held = List[Float32]()
    member_fit_extras_apply(extras, call, 0, 0, False, held)
    require(call.groups.dtype == MEMBER_I64 and call.groups.rows == 4, "int64 group ids are handed as int64")
    require(call.pairs.dtype == MEMBER_I64 and call.pairs.rows == 2 and call.pairs.cols == 2,
            "int64 pairs are handed as int64, pairs x 2")
    var plain = MemberFitExtras()
    require(plain.groups_dtype == MEMBER_I32 and plain.pairs_dtype == MEMBER_I32, "the default stays int32")
    _ = len(groups)
    _ = len(pairs)


def test_extras_table_eval_x() raises:
    var eval_x = List[Float32](length=6, fill=Float32(0.5))  # 2 rows x 3 columns
    var eval_y: List[Float32] = [1.0, 0.0]
    var keys = List[Int64](length=2, fill=Int64(7))  # one keyed column x 2 rows
    var info = List[Int64](length=4, fill=Int64(0))  # one keyed column x 4 info words
    var extras = MemberFitExtras()
    extras.eval_x = Int(eval_x.unsafe_ptr())
    extras.eval_rows = 2
    extras.eval_cols = 3
    extras.eval_y = Int(eval_y.unsafe_ptr())
    extras.eval_text = Int(keys.unsafe_ptr())
    extras.eval_text_keyed = 1
    extras.eval_text_info = Int(info.unsafe_ptr())
    extras.eval_text_info_cols = 4
    var call = MemberCall(DeviceRoute(DEVICE_CPU))
    var held = List[Float32]()
    member_fit_extras_apply(extras, call, 0, 0, False, held)
    require(call.eval_x_text.rows == 1 and call.eval_x_text.cols == 2 and call.eval_x_text.dtype == MEMBER_I64,
            "a table eval X's keys are handed whole (keyed columns x eval rows)")
    require(call.eval_x_text_info.cols == 4, "its info rows are handed whole")
    member_fit_extras_clear(call)
    require(call.eval_x_text.rows == 0 and call.eval_x_text_info.rows == 0, "cleared after the fit")
    # a round on two of the three columns cannot read keys that cover every column
    var columns: List[Int32] = [0, 2]
    var refused = String("")
    try:
        member_fit_extras_apply(extras, call, Int(columns.unsafe_ptr()), 2, False, held)
    except error:
        refused = String(error)
    require("categorical keys cover every column" in refused, "a selection refuses the table's keys: " + refused)
    _ = len(eval_x)
    _ = len(eval_y)
    _ = len(keys)
    _ = len(info)
    _ = len(columns)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

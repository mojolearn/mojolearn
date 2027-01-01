# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE EXPLAINER MEMBER'S NATIVE CHECK (lane misc-a2, 2026-12-07): TreeExplainer made by name the way the C library
makes it (core/member_state_ops.mojo `member_state_new_named`: the fitted RandomForestRegressor copied by the
construction, its handle bits in NEW word 1, the background as matrix words), then shap_values through the core's
host call (core/member_host_door.mojo `member_host_call`), on the host column, against SHAP's additivity (a property
of exact TreeSHAP, no number from Mojolearn): for every row, the values plus expected_value equal the forest's own
prediction (to float32 rounding).

The fault arm misca2-explain-scales (tools/identity_lanes/native_faults.checks) gives each tree the weight
1 / (n_trees + 1) instead of 1 / n_trees; the values then add up to a scaled prediction and the test fails. Cost: one
three-tree forest on eight rows; serial by nature (one small case).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.abi.abi_core import (
    MemberCall, MemberMatrix, member_call, MEMBER_OP_PREDICT, MEMBER_OP_EXPORT, MEMBER_FAMILY_QUERY,
    MEMBER_BLOCK_FAMILY,
)
from core.member_dtypes import MEMBER_F32
from core.member_schema import schema_find
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_ESTIMATOR
from core.member_state_ops import member_state_new_named, member_state_free, member_state_nested_of, member_state_fit
from core.member_state_table import member_state_find
from core.member_host_door import member_host_call, member_host_call_result
from core.result_store import ResultArray

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


def test_tree_shap_values_add_up_to_the_prediction() raises:
    var x: List[Float32] = [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 5.0, 5.0, 5.0, 6.0, 6.0, 5.0, 6.0, 6.0]
    var y: List[Float32] = [0.0, 1.0, 1.0, 2.0, 10.0, 11.0, 11.0, 12.0]
    var keys: List[String] = [String("n_estimators"), String("random_state")]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_INT, 3.0, Int64(3), String("")))
    values.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(0), String("")))
    var rf = member_state_new_named(schema_find(String("RandomForestRegressor")), keys, values)
    var explainer = 0
    try:
        var entry = member_state_find(rf)
        var fit = MemberCall(entry[].plan.route, entry[].state)
        fit.x = MemberMatrix(Int(x.unsafe_ptr()), 8, 2, MEMBER_F32)
        fit.y = MemberMatrix(Int(y.unsafe_ptr()), 8, 1, MEMBER_F32)
        member_state_fit(entry, fit, 0, 8, 2, List[String](), List[SchemaValue]())
        # lane fix-trees-meta (native checks 193a89cbe1: "Input y contains NaN or infinity (RandomForestRegressor)"):
        # y's last named use was its address above, so Mojo freed it before the fit read it (AGENTS.md part 6)
        _ = len(y)
        var model = SchemaValue(SCHEMA_VALUE_ESTIMATOR, Float64(rf), Int64(rf), String(""))
        model.handles.append(Int64(rf))
        model.nested.append(member_state_nested_of(Int64(rf)))
        var background = List[Float64](capacity=16)
        for i in range(16):
            background.append(Float64(x[i]))
        var ekeys: List[String] = [String("model"), String("data")]
        var evalues = List[SchemaValue]()
        evalues.append(model^)
        evalues.append(SchemaValue(SCHEMA_VALUE_ARRAY, background^, 2, List[String]()))
        explainer = member_state_new_named(schema_find(String("TreeExplainer")), ekeys, evalues)
        # shap_values(X)
        var ex = member_state_find(explainer)
        var call = MemberCall(ex[].plan.route, ex[].state)
        call.flags = MEMBER_FAMILY_QUERY
        call.block = 1
        var arrays: List[Int] = [Int(x.unsafe_ptr())]
        var ranks: List[Int64] = [2]
        var dtypes: List[Int64] = [Int64(MEMBER_F32)]
        var shape: List[Int64] = [8, 2]
        var shapes: List[Int] = [Int(shape.unsafe_ptr())]
        call.arrays = Int(arrays.unsafe_ptr())
        call.array_count = 1
        call.array_ranks = Int(ranks.unsafe_ptr())
        call.array_shapes = Int(shapes.unsafe_ptr())
        call.array_dtypes = Int(dtypes.unsafe_ptr())
        var out = List[ResultArray]()
        member_host_call(ex[].plan, ex[].record, MEMBER_OP_PREDICT, call, List[String](), List[SchemaValue](),
                         MemberMatrix(), out)
        _ = len(arrays)
        _ = len(ranks)
        _ = len(shapes)  # (audit lane cxb-checks, 2026-12-11: call.array_shapes reads it through the call)
        _ = len(dtypes)
        _ = len(shape)
        require(len(out) == 1 and out[0].rows == 8 and out[0].cols == 2, "shap_values is (8, 2)")
        var phi = _F32P(unsafe_from_address=Int(out[0].data.unsafe_ptr()))
        # expected_value (block FAMILY, float32 [k])
        var ev_call = MemberCall(ex[].plan.route, ex[].state)
        ev_call.block = MEMBER_BLOCK_FAMILY
        _ = member_call(ex[].plan.member, MEMBER_OP_EXPORT, ev_call)
        var ev = _F32P(unsafe_from_address=ev_call.dst.data)[0]
        # the forest's own prediction
        var predict = MemberCall(entry[].plan.route, entry[].state)
        predict.x = MemberMatrix(Int(x.unsafe_ptr()), 8, 2, MEMBER_F32)
        var kept = List[ResultArray]()
        member_host_call_result(entry[].plan, entry[].record, MEMBER_OP_PREDICT, predict, List[String](),
                                List[SchemaValue](), kept)
        var pred = _F32P(unsafe_from_address=Int(kept[0].data.unsafe_ptr()))
        for i in range(8):
            var total = Float64(ev) + Float64(phi[i * 2]) + Float64(phi[i * 2 + 1])
            require(abs(total - Float64(pred[i])) < 1e-3, "row " + String(i) + ": values + expected_value = "
                    + String(total) + ", the prediction is " + String(pred[i]))
        _ = len(x)
        # lane smoke-rest: `phi` reads out's words and `pred` kept's: both named again past the loop (AGENTS.md
        # part 6: Mojo frees a local at its last named use, which was before the loop)
        _ = len(out)
        _ = len(kept)
    finally:
        if explainer != 0:
            member_state_free(member_state_find(explainer)[].family, explainer)
        member_state_free(member_state_find(rf)[].family, rf)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

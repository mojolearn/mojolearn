# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`apply` and `predict_with_leaves` answer scikit-learn's int64 leaf indices (ensemble/forest_member_run.mojo
`_auxiliary`, `_apply_dst`), on the C library's own route of this column (core/member_route_resolve.mojo
`member_route`: the forest entry and the x_trees glue in `third`), with the words of the oob check's forests
(checks/native_tests/mf_ada_fits.mojo `member_plan_of`) and its fixture (`fixtures/trees_ada/`, 120 x 4).

  TREE    DecisionTreeClassifier(max_depth=3, random_state=0) (the Tree family, one tree): apply writes an int64
          buffer of rows x 1 (scikit-learn's (n,)); every value is a node index within the tree whose left child is
          -1 (a leaf of `_left_child`); predict_with_leaves' leaves are the same int64 words; an int32 buffer is
          refused in words.
  FOREST  RandomForestClassifier(n_estimators=8, max_depth=3, random_state=0): apply writes int64 rows x 8, each
          value a leaf of its own tree (`_offsets`, `_left_child`), and predict_with_leaves' leaves equal it.

Fault arm (tools/identity_lanes/native_faults.checks, "trees-apply-int64"): ensemble/sabotage/
apply_int64_not_widened.patch leaves the int64 buffer unwritten (the int32 ids are not widened into it); TREE and
FOREST fail (the buffer keeps its -7 fill).
Cost: two fits of 120 x 4 (one tree, eight trees, depth 3) and four queries.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require, fixture_f32
from checks.native_tests.bm_rest_boost_fits import publish_host_images
from checks.native_tests.mf_ada_fits import publish_host_members, member_plan_of
from checks.native_tests.py2mojo_forest_fits import RfSpec, rf_config
from core.member_abi import (
    MemberCall, MemberMatrix, MemberPlan, member_call, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT,
    MEMBER_OP_PREDICT, MEMBER_OP_EXPORT, MEMBER_F32, MEMBER_I32, MEMBER_I64, MEMBER_BLOCK_FAMILY,
    MEMBER_FAMILY_QUERY,
)
from core.member_families import MEMBER_FAMILY_FOREST, MEMBER_FAMILY_TREE
from core.member_route_resolve import member_route, MEMBER_ROUTE_KIND_NONE
from core.member_route_rule import MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT

comptime DIR = "src/checks/native_tests/fixtures/trees_ada/"
comptime N = 120
comptime D = 4
#: ensemble/forest_member_run.mojo FM_QUERY_APPLY / FM_QUERY_WITH_LEAVES (schema queries 76 / 78)
comptime _APPLY = MEMBER_BLOCK_FAMILY + 12
comptime _WITH_LEAVES = MEMBER_BLOCK_FAMILY + 14


def _labels(x: List[Float32]) -> List[Int32]:
    var out = List[Int32](length=N, fill=Int32(0))
    for i in range(N):  # small-loop(fixture labels: one per row)
        out[i] = Int32(1) if x[i * D] + x[i * D + 1] > Float32(1.0) else Int32(0)
    return out^


def _plan(family: Int, trees: Int) raises -> MemberPlan:
    """The C library's route of `family` on this column with the forest member's words of a classifier of `trees`
    trees, max_depth 3, random_state 0."""
    var s = RfSpec(True, trees, 0)
    s.max_depth = 3
    var words = member_plan_of(rf_config(s), family, True)
    var plan = member_route(family, MEMBER_ROUTE_KIND_NONE, MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT,
                            -1)
    plan.kind = 0
    plan.params = words.params.copy()
    return plan^


def _fit(plan: MemberPlan, x: List[Float32], codes: List[Int32]) raises -> Int:
    var call = MemberCall(plan.route)
    call.params = Int(plan.params.unsafe_ptr())
    call.param_count = len(plan.params)
    _ = member_call(plan.member, MEMBER_OP_NEW, call)
    call.params = 0
    call.param_count = 0
    call.x = MemberMatrix(Int(x.unsafe_ptr()), N, D, MEMBER_F32)
    call.y = MemberMatrix(Int(codes.unsafe_ptr()), N, 1, MEMBER_I32)
    call.classes = 2
    _ = member_call(plan.member, MEMBER_OP_FIT, call)
    _ = len(x)
    _ = len(codes)
    return call.state


def _free(plan: MemberPlan, state: Int) raises:
    var call = MemberCall(plan.route)
    call.state = state
    _ = member_call(plan.member, MEMBER_OP_FREE, call)


def _block_i32(plan: MemberPlan, state: Int, block: Int) raises -> List[Int32]:
    var call = MemberCall(plan.route)
    call.state = state
    call.block = block
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var count = call.dst.rows * call.dst.cols
    var src = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
    var out = List[Int32](capacity=count)
    for i in range(count):  # small-loop(one exported block's words)
        out.append(src[i])
    return out^


def _apply(plan: MemberPlan, state: Int, x: List[Float32], trees: Int) raises -> List[Int64]:
    var leaves = List[Int64](length=N * trees, fill=Int64(-7))
    var call = MemberCall(plan.route)
    call.state = state
    call.flags = MEMBER_FAMILY_QUERY
    call.block = _APPLY
    call.x = MemberMatrix(Int(x.unsafe_ptr()), N, D, MEMBER_F32)
    call.dst = MemberMatrix(Int(leaves.unsafe_ptr()), N, trees, MEMBER_I64)
    _ = member_call(plan.member, MEMBER_OP_PREDICT, call)
    _ = len(x)
    return leaves^  # written through its address by the call above (its last named use)


def _with_leaves(plan: MemberPlan, state: Int, x: List[Float32], trees: Int) raises -> List[Int64]:
    var leaves = List[Int64](length=N * trees, fill=Int64(-7))
    var prediction = List[Float32](length=N * 2, fill=Float32(0.0))
    var call = MemberCall(plan.route)
    call.state = state
    call.flags = MEMBER_FAMILY_QUERY
    call.block = _WITH_LEAVES
    call.x = MemberMatrix(Int(x.unsafe_ptr()), N, D, MEMBER_F32)
    call.dst = MemberMatrix(Int(prediction.unsafe_ptr()), N, 2, MEMBER_F32)
    call.y = MemberMatrix(Int(leaves.unsafe_ptr()), N, trees, MEMBER_I64)
    _ = member_call(plan.member, MEMBER_OP_PREDICT, call)
    _ = len(x)
    _ = len(prediction)
    return leaves^


def _int32_refusal(plan: MemberPlan, state: Int, x: List[Float32], trees: Int) -> String:
    var narrow = List[Int32](length=N * trees, fill=Int32(0))
    var call = MemberCall(plan.route)
    call.state = state
    call.flags = MEMBER_FAMILY_QUERY
    call.block = _APPLY
    call.x = MemberMatrix(Int(x.unsafe_ptr()), N, D, MEMBER_F32)
    call.dst = MemberMatrix(Int(narrow.unsafe_ptr()), N, trees, MEMBER_I32)
    try:
        _ = member_call(plan.member, MEMBER_OP_PREDICT, call)
    except error:
        return String(error)
    _ = len(narrow)
    _ = len(x)
    return String("")


def _leaves_of_trees(name: String, leaves: List[Int64], offsets: List[Int32], left: List[Int32], trees: Int) raises:
    """Every value is a node index within its tree whose left child is -1 (a leaf)."""
    require(len(offsets) >= trees + 1, name + ": " + String(len(offsets)) + " offsets for " + String(trees)
        + " trees")
    for r in range(N):  # small-loop(the fixture's rows)
        for t in range(trees):
            var v = leaves[r * trees + t]
            var base = Int(offsets[t])
            var size = Int(offsets[t + 1]) - base
            require(v >= 0 and v < Int64(size), name + ": row " + String(r) + " tree " + String(t) + ": leaf index "
                + String(v) + " outside the tree's " + String(size) + " nodes")
            require(left[base + Int(v)] == -1, name + ": row " + String(r) + " tree " + String(t) + ": node "
                + String(v) + " is not a leaf")


def _case(name: String, family: Int, trees: Int) raises:
    var x = fixture_f32(DIR + "ada-x.f32", N * D)
    var codes = _labels(x)
    var plan = _plan(family, trees)
    var state = _fit(plan, x, codes)
    try:
        var applied = _apply(plan, state, x, trees)
        var offsets = _block_i32(plan, state, MEMBER_BLOCK_FAMILY)
        var left = _block_i32(plan, state, MEMBER_BLOCK_FAMILY + 3)
        _leaves_of_trees(name + ".apply", applied, offsets, left, trees)
        var with_leaves = _with_leaves(plan, state, x, trees)
        for i in range(len(applied)):  # small-loop(the fixture's leaf words)
            require(with_leaves[i] == applied[i], name + ": predict_with_leaves' leaf " + String(i) + " is "
                + String(with_leaves[i]) + ", apply's " + String(applied[i]))
        var refused = _int32_refusal(plan, state, x, trees)
        require(refused.find("int64") >= 0, name + ": an int32 leaf buffer is refused in words: " + refused)
    finally:
        _free(plan, state)
    _ = len(x)
    _ = len(codes)


def test_tree_apply_int64() raises:
    publish_host_images()
    publish_host_members()
    _case("DecisionTreeClassifier", MEMBER_FAMILY_TREE, 1)


def test_forest_apply_int64() raises:
    publish_host_images()
    publish_host_members()
    _case("RandomForestClassifier", MEMBER_FAMILY_FOREST, 8)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

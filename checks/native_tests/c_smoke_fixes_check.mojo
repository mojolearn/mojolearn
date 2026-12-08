# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""Native checks of three runtime fixes that only the C smoke caught (lane verify-forms, 2026-12-08; lane coverage
round 4's "C-smoke-only" list), each the Mojo driver of its fault arm in tools/identity_lanes/native_faults.checks
(block verify-forms), run through the same core steps the C entries run:

  - set_params on a holder whose nested estimator the caller freed (lane rt2 (1), core/member_host_params.mojo
    `_refreshed` reading the record's own handle through `tree_nested_of_held`; capi/tests/smoke_wire6.h:98-121
    `wire6_hold`): SplitConformalRegressor(estimator=LinearRegression()) made by name, the LinearRegression freed at
    once (the conformal state holds it: the free is deferred), set_params(estimator__fit_intercept=False) admitted and
    read back (arm core/sabotage/c_set_params_held_strict.patch refuses the held handle);
  - a SAME output's values-only sparse dst (lane rt-seq, core/sparse_admit.mojo `sparse_dst_desc_read`;
    capi/tests/smoke_sparse.h's CSC Log1pTransformer): a CSC descriptor with NULL pointers and indices is admitted as
    a dst and refused as an X (arm core/sabotage/c_sparse_dst_structure.patch refuses the dst too);
  - GaussianProcessRegressor's handle-valued kernel_ (lane rt-classical, gaussian_process/gp_member.mojo
    `_kernel_spec`; capi/tests/smoke_lacka.h:253-281): the default GP fitted on six rows answers kernel_ as a new
    state of class Product (ConstantKernel * RBF), made by core/member_host_door.mojo `member_host_attribute_state`
    as mojolearn_estimator_result makes it (arm gaussian_process/sabotage/c_gp_kernel_spec_kind.patch names the next
    kernel kind).

The fourth C-smoke-only fix, CausalLM.generate's ids (transformer/causal_member.mojo, arm
transformer/sabotage/c_generate_ids_shift.patch), needs a CausalLM made from a plan and its weights through the
member's state table; no core step makes one without a checkpoint on disk (the RESULT of lane verify-forms says what is
left).

Modelled on checks/native_tests/parity_core_reads_check.mojo (the form) and core/core_verify.mojo `_made` /
`_fixture_fit` (a state made by name and fitted through `member_state_fit`). Light fixtures (a few values); three
independent tests of one construction each: nothing to split.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.member_abi import MemberCall, MemberMatrix, MEMBER_F32, MEMBER_I32, MEMBER_OP_FREE, member_call
from core.member_schema import schema_find
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_run import schema_attribute_find
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_BOOL
from core.member_state_ops import (
    member_state_new_named, member_state_free, member_state_nested_of, member_state_fit, member_state_hold_callers,
)
from core.member_state_table import member_state_find
from core.member_host_params import member_host_set_params, member_host_param_value
from core.member_host_door import member_host_attribute_state
from core.sparse_admit import sparse_dst_desc_read, sparse_desc_read, SPARSE_CSC


def _made(name: String, keys: List[String], values: List[SchemaValue]) raises -> Int:
    """Schema estimator `name` made by name and minted (core/core_verify.mojo `_made`'s core step)."""
    var index = schema_find(name)
    require(index >= 0, "no estimator named " + name + " in the core schema")
    return member_state_new_named(index, keys, values)


def _family(name: String) raises -> Int:
    return schema_estimator_ref(schema_find(name))[].family


def test_set_params_held_nested() raises:
    var lr = _made(String("LinearRegression"), List[String](), List[SchemaValue]())
    var handles: List[Int64] = [Int64(lr)]
    var given = SchemaValue(SCHEMA_VALUE_ESTIMATOR, handles^, List[String]())
    given.nested.append(member_state_nested_of(Int64(lr)))
    var keys: List[String] = [String("estimator")]
    var values = List[SchemaValue]()
    values.append(given^)
    var holder = _made(String("SplitConformalRegressor"), keys, values)
    # the C caller frees its estimator at once: the conformal state holds it (the free is deferred)
    member_state_free(_family(String("LinearRegression")), lr)
    var entry = member_state_find(holder)
    var set_keys: List[String] = [String("estimator__fit_intercept")]
    var set_values = List[SchemaValue]()
    set_values.append(SchemaValue(SCHEMA_VALUE_BOOL, 0.0, String("")))
    try:
        # capi mojolearn_estimator_set_params' core steps
        member_host_set_params(entry[].plan, entry[].state, entry[].record, set_keys, set_values)
        member_state_hold_callers(entry)
    except error:
        member_state_free(_family(String("SplitConformalRegressor")), holder)
        raise Error("set_params(estimator__fit_intercept=False) on a holder of a freed (held) estimator refused: "
            + String(error))
    var got = member_host_param_value(entry[].record, String("estimator__fit_intercept"))
    member_state_free(_family(String("SplitConformalRegressor")), holder)
    require(got.number == 0.0, "set_params reached the held estimator (estimator__fit_intercept "
        + String(got.number) + ", want 0)")


def test_sparse_dst_values_only() raises:
    # a 3 x 2 CSC dst of two stored values: its data given, its pointers and indices NULL (the caller keeps X's
    # structure); the descriptor's twelve words (capi/mojolearn_core.h mojolearn_sparse)
    var data: List[Float32] = [1.0, 2.0]
    var words = List[Int64](length=12, fill=Int64(0))
    words[0] = Int64(SPARSE_CSC)
    words[1] = 3
    words[2] = 2
    words[3] = 2
    words[4] = Int64(Int(data.unsafe_ptr()))
    words[5] = Int64(MEMBER_F32)
    words[7] = Int64(MEMBER_I32)
    words[9] = Int64(MEMBER_I32)
    var d = sparse_dst_desc_read(Int(words.unsafe_ptr()), 3, 2, String("Log1pTransformer"))
    require(d.nnz == 2 and d.indices == 0 and d.pointers == 0, "a values-only CSC dst read back")
    var refused = False
    try:
        _ = sparse_desc_read(Int(words.unsafe_ptr()), 3, 2, String("Log1pTransformer"))
    except error:
        refused = String(error).find("names its pointers and indices") >= 0
    require(refused, "a sparse X with NULL pointers and indices is refused in its words")
    _ = len(words)  # read through the address above
    _ = len(data)


def test_gp_kernel_handle() raises:
    var gp = _made(String("GaussianProcessRegressor"), List[String](), List[SchemaValue]())
    var family = _family(String("GaussianProcessRegressor"))
    var x: List[Float32] = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    var y: List[Float32] = [0.0, 0.25, 0.75, 0.5, 1.0, 1.25]
    var name = String("")
    try:
        var entry = member_state_find(gp)
        var call = MemberCall(entry[].plan.route, entry[].state)
        call.x = MemberMatrix(Int(x.unsafe_ptr()), 6, 1, MEMBER_F32)
        call.y = MemberMatrix(Int(y.unsafe_ptr()), 6, 1, MEMBER_F32)
        call.weights = MemberMatrix()
        call.classes = 0
        call.flags = 0
        call.fit_output = 0
        member_state_fit(entry, call, 0, 6, 1, List[String](), List[SchemaValue]())
        _ = len(x)  # read through the fit's views
        _ = len(y)
        ref e = schema_estimator_ref(entry[].record.index)[]
        var which = schema_attribute_find(e, String("kernel_"))
        require(which >= 0, "GaussianProcessRegressor has an attribute kernel_")
        var made = member_host_attribute_state(entry[].plan, entry[].record, entry[].state, e, which, -1)
        name = made.record.name.copy()
        var free = MemberCall(made.plan.route, made.state)
        _ = member_call(made.plan.member, MEMBER_OP_FREE, free)
    except error:
        member_state_free(family, gp)
        raise error^
    member_state_free(family, gp)
    require(name == "Product", "GaussianProcessRegressor.kernel_ is a " + name + ", want Product")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

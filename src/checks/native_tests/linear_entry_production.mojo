# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""NET-P01: production member state -> device route -> actual host prediction.

The route (glm/linear_route.mojo) holds the host entries the route row names:
the fit entry reports the CPU's vendor and mode words, and an unresolved
route's entry refuses instead of calling anything. Independent lifetime
graphs (one per worker) use the full native host worker pool.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.numerics import GLOBAL_NUMERIC_MODE
from glm.linear_fit_types import LF_MODE, LF_VENDOR
from core.entry_table import EntryRef
from core.abi.abi_core import (
    MemberPlan, MemberRef, MemberCall, MemberMatrix, member_call, member_call_of, member_new, member_free,
    MEMBER_OP_IMPORT, MEMBER_OP_PREDICT, MEMBER_BLOCK_COEF, MEMBER_BLOCK_SCALARS, MEMBER_IMPORT_DONE,
)
from core.member_dtypes import MEMBER_F64
from core.member_families import MEMBER_FAMILY_LINEAR
from core.device_route import (
    DeviceRoute, DEVICE_CPU, DEVICE_GPU, DEVICE_INSTALL, device_code, device_installed,
)
from glm.linear_route import linear_route_slots
from core.native_descriptor_call import native_descriptor_call
from glm.host.linear_fit_native import linear_fit_host_v1
from glm.host.linear_predict_native import linear_predict_host_v1
from glm.linear_member import linear_member_v2

comptime LINEAR_ENTRY_PRODUCTION_CASES = 2


# (lane typed-core-L1, wave 4, 2026-12-04) The public LinearRegression / Ridge
# hold their fitted state as a LINEAR member state (the view hold,
# bindings/member_held_view_door.mojo); the LINEAR_STATES registry and
# `linear_lease_predict` it exercised are deleted. These fixtures drive the
# same production route through the member entry (glm/linear_member.mojo):
# a Ridge state imported from three coefficients and intercept 0.25.
def member_plan(route: DeviceRoute) -> MemberPlan:
    var plan = MemberPlan()
    plan.family = MEMBER_FAMILY_LINEAR
    plan.kind = 1
    plan.route = route
    plan.member = MemberRef(EntryRef(linear_member_v2, 0), 0)
    var words: List[Float64] = [1.0, 1.0, 0.0]
    plan.params = words^
    return plan^


def member_state(plan: MemberPlan, address: Int) raises -> Int:
    """A new member state holding coef at `address` (3 words) and intercept 0.25.
    The caller frees it (`member_free`)."""
    var scalars: List[Float64] = [0.25, 0.0]
    var call = member_new(plan)
    try:
        call.block = MEMBER_BLOCK_COEF
        call.x = MemberMatrix(address, 1, 3)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, 2, MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error^
    _ = len(scalars)
    return call.state


def member_predict(plan: MemberPlan, state: Int, x: Int, dst: Int, rows: Int) raises:
    var call = member_call_of(plan, state)
    call.x = MemberMatrix(x, rows, 3)
    call.dst = MemberMatrix(dst, rows, 1)
    _ = member_call(plan.member, MEMBER_OP_PREDICT, call)


def free_state(plan: MemberPlan, state: Int):
    var call = MemberCall(plan.route, state)
    member_free(plan, call)


def device_rules() raises:
    # `device=None` is the installation's device; an explicit gpu without a
    # GPU set is refused in words that name the CPU; cpu always runs.
    require(device_code("gpu") == DEVICE_GPU and device_code("cpu") == DEVICE_CPU
        and device_code("GPU") < 0 and device_code("") < 0, "device words are not exact")
    require(device_installed(DEVICE_INSTALL, 0) == DEVICE_CPU,
        "the default device of a CPU-only process is not the CPU")
    for vendor in range(1, 4):  # the three GPU vendor words
        require(device_installed(DEVICE_INSTALL, vendor) == DEVICE_GPU,
            "the default device of a GPU process is not the GPU")
        require(device_installed(DEVICE_GPU, vendor) == DEVICE_GPU
            and device_installed(DEVICE_CPU, vendor) == DEVICE_CPU,
            "an explicit device did not keep its word on a GPU process")
    require(device_installed(DEVICE_CPU, 0) == DEVICE_CPU, "cpu did not run on a CPU-only process")
    var refused = False
    try:
        _ = device_installed(DEVICE_GPU, 0)
    except problem:
        require(String(problem).find("device='cpu'") >= 0, "the gpu refusal does not name device='cpu'")
        refused = True
    require(refused, "an explicit gpu ran on a CPU-only process")


def route_metrics_default() raises:
    # Only a CPU route resolved beside a GPU set is given a metrics entry
    # (bindings/metrics_route_boundary_door.mojo). Every other route
    # scores on the process's table: it claims none, and its metrics ref
    # refuses a call instead of calling anything.
    for device in range(DEVICE_GPU, DEVICE_INSTALL + 1):  # the three device words
        var route = DeviceRoute(device)
        require(not route.has_fifth, "a new route claims a metrics entry")
        var refused = False
        try:
            _ = native_descriptor_call(route.fifth.call, 0, List[Int](), List[Int](), List[Float64]())
        except problem:
            require(String(problem).find("not resolved") >= 0, "wrong unresolved metrics entry refusal")
            refused = True
        require(refused, "an unresolved metrics entry answered")


def unresolved_route() raises:
    var coefficients: List[Float32] = [2, -1, 3]
    var source: List[Float32] = [1, 2, 1]
    var destination = List[Float32](length=1, fill=-37)
    var early_plan = member_plan(DeviceRoute(DEVICE_CPU))
    var state = member_state(early_plan, Int(coefficients.unsafe_ptr()))
    try:
        # A route that was never resolved holds a refusing entry, not a null
        # pointer: a call through it raises and writes nothing.
        var refused = False
        try:
            member_predict(member_plan(DeviceRoute(DEVICE_GPU)), state, Int(source.unsafe_ptr()),
                Int(destination.unsafe_ptr()), 1)
        except problem:
            require(String(problem).find("not resolved") >= 0, "wrong unresolved route refusal")
            refused = True
        require(refused and destination[0] == Float32(-37), "unresolved route wrote a prediction")
    finally:
        free_state(early_plan, state)
        _ = coefficients
        _ = source
        _ = destination


def fixture() raises:
    # The member state copies its blocks at IMPORT: the caller's buffers are
    # not read after the state is made.
    var coefficients: List[Float32] = [2, -1, 3]
    var replacement: List[Float32] = [4, 5, 6]
    var source: List[Float32] = [1, 2, 1, 2, 0, -1]
    var narrow = List[Float32](length=2, fill=-37)
    var destination = Int(narrow.unsafe_ptr())
    # Each fixture makes its own route, as each estimator does.
    var route = DeviceRoute(DEVICE_CPU)
    linear_route_slots(route, GLOBAL_NUMERIC_MODE, 0, linear_fit_host_v1, linear_predict_host_v1,
        GLOBAL_NUMERIC_MODE, 0)
    require(native_descriptor_call(route.entry.call, LF_VENDOR, List[Int](), List[Int](), List[Float64]()) == 0
        and native_descriptor_call(route.entry.call, LF_MODE, List[Int](), List[Int](), List[Float64]()) == route.mode,
        "the CPU fit entry does not report the CPU's vendor and mode")
    var plan = member_plan(route)
    var original = member_state(plan, Int(coefficients.unsafe_ptr()))
    var refitted = 0
    var released = False
    try:
        # A refit is a NEW state (the public door's view hold); the old one
        # lives until its owner frees it.
        refitted = member_state(plan, Int(replacement.unsafe_ptr()))
        member_predict(plan, refitted, Int(source.unsafe_ptr()), destination, 2)
        require(narrow[0] == Float32(20.25) and narrow[1] == Float32(2.25),
            "production member prediction did not use replacement coefficients")
        free_state(plan, refitted)
        released = True
        # Freeing the refitted state must not change the original state.
        member_predict(plan, original, Int(source.unsafe_ptr()), destination, 2)
        require(narrow[0] == Float32(3.25) and narrow[1] == Float32(1.25),
            "production member state lost its original prediction after a refit was freed")
        var refused = False
        try:
            member_predict(plan, refitted, Int(source.unsafe_ptr()), destination, 2)
        except:
            refused = True
        require(refused, "released production linear member state remained usable")
    finally:
        if not released and refitted != 0:
            free_state(plan, refitted)
        free_state(plan, original)
        _ = coefficients
        _ = replacement
        _ = source
        _ = narrow


def _fixture_case(unit: Int) raises:
    # Each unit runs its own lifetime graph (unit is the case index only).
    _ = unit
    fixture()


def test_rules_then_fixtures() raises:
    device_rules()
    route_metrics_default()
    unresolved_route()
    check_cases("fixture", LINEAR_ENTRY_PRODUCTION_CASES, _fixture_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

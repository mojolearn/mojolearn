# SPDX-License-Identifier: Apache-2.0
"""THE HOST DOOR OF A MEMBER CALL, ONCE, FOR EVERY ADAPTER WITH NO PYTHON (lane MOJOAPI, 2026-12-05): the three
steps a caller with no Python makes around a member FIT or a member operation, in the order the C library root
first wrote them (capi/mojolearn_core_capi.mojo `mojolearn_member_fit` / `mojolearn_member_call`), so that the
C API (capi/) and the Mojo API (mojo_api/) run the SAME admission and the SAME lifetime rule instead of a copy
each:

  member_host_mask(plan, state)            the state's kind-exact capability mask (MEMBER_OP_CAPABILITIES with
                                           the state: fixed at NEW)
  member_host_fit(plan, call)              admission (core/member_host_surface.mojo `member_host_admit`, the
                                           Python doors' words, the estimator named by the mask), then FIT, then
                                           THE LIFETIME RULE: a kind with MEMBER_BORROWS_FIT is sent
                                           MEMBER_EXPORT_OWN once, so the caller's arrays may go at once
                                           (core/member_abi.mojo THE LIFETIME RULE)
  member_host_apply(plan, operation, call) admission for `operation` (x and y; no weights), then the operation

`plan` is the route core/member_route_resolve.mojo `member_route_host` resolved; `call` the caller's
`MemberCall` with its views filled (`call.state` the member's state). A refusal raises the member's or the
admission's words unchanged. The Python adapter keeps its own doors (bindings/), unchanged.

Serial by nature: one member operation per call; the member's RUN and the admission's scans
(core/host_finite_scan.mojo) are split over the host's cores inside.
"""
from core.member_abi import (
    MemberCall, MemberMatrix, MemberPlan, member_call,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_FIT, MEMBER_OP_EXPORT, MEMBER_BORROWS_FIT, MEMBER_EXPORT_OWN,
)
from core.member_host_surface import member_host_admit, member_host_admit_weights, member_host_estimator
from core.member_schema import schema_check_on
from core.member_schema_types import (
    SchemaValue, SCHEMA_STAGE_FIT, SCHEMA_STAGE_FIT_XY, SCHEMA_STAGE_FIT_DATA,
)
from core.member_schema_table import schema_estimator


def member_host_mask(plan: MemberPlan, state: Int) raises -> Int:
    """The capability mask of `state`'s kind (one metadata call)."""
    var probe = MemberCall(plan.route, state)
    return member_call(plan.member, MEMBER_OP_CAPABILITIES, probe)


def member_host_fit(plan: MemberPlan, mut call: MemberCall) raises:
    """Admit, FIT, then make the fitted state own what it would otherwise read from the caller's arrays."""
    var mask = member_host_mask(plan, call.state)
    member_host_admit(plan.family, mask, MEMBER_OP_FIT, call.x, call.y, call.weights, call.classes,
                      member_host_estimator(plan.family, mask))
    _ = member_call(plan.member, MEMBER_OP_FIT, call)
    if (mask & MEMBER_BORROWS_FIT) != 0:
        var held = MemberCall(plan.route, call.state)
        held.flags = MEMBER_EXPORT_OWN
        _ = member_call(plan.member, MEMBER_OP_EXPORT, held)


def member_host_apply(plan: MemberPlan, operation: Int, mut call: MemberCall) raises:
    """Admit `operation`'s x (and y), then run it."""
    var mask = member_host_mask(plan, call.state)
    member_host_admit(plan.family, mask, operation, call.x, call.y, MemberMatrix(), 0,
                      member_host_estimator(plan.family, mask))
    _ = member_call(plan.member, operation, call)


def member_host_fit_named(plan: MemberPlan, mut call: MemberCall, index: Int, keys: List[String],
                          values: List[SchemaValue]) raises:
    """`member_host_fit` of a state made BY NAME (lane CAPI, the staged schema): the named parameters' fit
    stages run where the Python surface raises them (core/member_schema_types.mojo SCHEMA_STAGE_*): FIT before
    any data, FIT_XY after X and y, FIT_DATA after the weights, then FIT and THE LIFETIME RULE. The table is
    built once for the fit; nothing here runs on a predict."""
    var e = schema_estimator(index)
    schema_check_on(e, keys, values, SCHEMA_STAGE_FIT, True)
    var mask = member_host_mask(plan, call.state)
    member_host_admit(plan.family, mask, MEMBER_OP_FIT, call.x, call.y, MemberMatrix(), call.classes,
                      member_host_estimator(plan.family, mask))
    schema_check_on(e, keys, values, SCHEMA_STAGE_FIT_XY, True)
    member_host_admit_weights(plan.family, call.weights)
    schema_check_on(e, keys, values, SCHEMA_STAGE_FIT_DATA, True)
    _ = member_call(plan.member, MEMBER_OP_FIT, call)
    if (mask & MEMBER_BORROWS_FIT) != 0:
        var held = MemberCall(plan.route, call.state)
        held.flags = MEMBER_EXPORT_OWN
        _ = member_call(plan.member, MEMBER_OP_EXPORT, held)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A CLUSTERER FITTED INSIDE ANOTHER MEMBER'S FIT (audit w735a, 2026-12-23): the entry core/nested_clusterer.mojo calls
through the late-bound slot (its module note says why). core/member_host_params.mojo takes its address, once per
construction of a holder; no member, resolver or route row reaches this module.

ONE FIT: the route of the clusterer's family and kind on this library's column (core/member_route_resolve.mojo), a new
state from its words, FIT with the labels as its fit output (the member call of the class's own fit_predict: no option
words), its notices, the state freed on every path. The device's lock is held by the holder's call and nests
(core/device_work_lock.mojo). State: none; a CPU and a GPU library may both compile this file."""
from core.abi.abi_core import (
    MemberMatrix, member_call, member_new, member_free, MEMBER_OP_CAPABILITIES, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
)
from core.member_dtypes import MEMBER_I32
from core.member_notices import member_notices_take
from core.member_route_resolve import member_route
from core.member_route_rule import MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_entry
from core.nested_clusterer import NestedClustererFit, NESTED_CLUSTERER_LABELS


def _labels(mut ask: NestedClustererFit) raises:
    """The request's labels (module note)."""
    var plan = member_route(ask.family, ask.kind, MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT, -1)
    plan.params = ask.words.copy()
    var fit = member_new(plan)
    try:
        plan.member.capabilities = member_call(plan.member, MEMBER_OP_CAPABILITIES, fit)
        # as its own fit: no parameter words (they are NEW's), the rows, the labels' place
        fit.params = 0
        fit.param_count = 0
        fit.x = MemberMatrix(Int(ask.rows.unsafe_ptr()), ask.n, ask.d)
        fit.fit_output = MEMBER_OP_PREDICT
        fit.dst = MemberMatrix(Int(ask.labels.unsafe_ptr()), ask.n, 1, MEMBER_I32)
        _ = member_call(plan.member, MEMBER_OP_FIT, fit)
        member_notices_take(plan, fit.state, ask.notices)
    finally:
        member_free(plan, fit)


def _operation(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    if op != NESTED_CLUSTERER_LABELS or len(a) != 1 or a[0] == 0:
        raise Error("mojolearn: internal error (please report it): a nested clusterer takes its one request")
    _labels(MutPointer[NestedClustererFit, MutUntrackedOrigin](unsafe_from_address=a[0])[])
    return 0


def nested_clusterer_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """`NESTED_CLUSTERER_LABELS` (core/nested_clusterer.mojo: its request)."""
    return native_descriptor_entry(_operation, "nested clusterer", 0, operation, aa, na, pp, np, ff, nf, result, context,
                                   sink)

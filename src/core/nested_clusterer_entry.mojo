# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A CLUSTERER FITTED INSIDE ANOTHER MEMBER'S FIT (audit w735a, 2026-12-23): the entry core/nested_clusterer.mojo calls
through the late-bound slot (its module note says why). core/member_host_params.mojo takes its address, once per
construction of a holder; no member, resolver or route row reaches this module.

ONE FIT: the route of the clusterer's family and kind on this library's column (core/member_route_resolve.mojo), a new
state from its words, FIT with the labels as its fit output (the member call of the class's own fit_predict: no option
words), its notices, the state freed on every path. The device's lock is held by the holder's call and nests
(core/device_work_lock.mojo). State: none; a CPU and a GPU library may both compile this file."""
from core.member_abi import (
    MemberMatrix, member_call, member_new, member_free, MEMBER_I32, MEMBER_OP_CAPABILITIES, MEMBER_OP_FIT,
    MEMBER_OP_PREDICT,
)
from core.member_notices import member_notices_take
from core.member_route_resolve import member_route
from core.member_route_rule import MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.nested_clusterer import NESTED_CLUSTERER_LABELS, NESTED_CLUSTERER_ADDRESSES, NESTED_CLUSTERER_INTS


def _labels(family: Int, kind: Int, words: Int, count: Int, rows: Int, n: Int, d: Int, labels: Int,
            notices: Int) raises:
    """The clusterer's labels of the n x d float32 rows at address `rows` into the int32 words at `labels` (module
    note)."""
    var plan = member_route(family, kind, MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT, -1)
    var given = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=words)
    plan.params = List[Float64](capacity=count)
    for w in range(count):  # small-loop(the clusterer's construction words, once per grouping)
        plan.params.append(given[unsafe_offset=w])
    var fit = member_new(plan)
    try:
        plan.member.capabilities = member_call(plan.member, MEMBER_OP_CAPABILITIES, fit)
        # as its own fit: no parameter words (they are NEW's), the rows, the labels' place
        fit.params = 0
        fit.param_count = 0
        fit.x = MemberMatrix(rows, n, d)
        fit.fit_output = MEMBER_OP_PREDICT
        fit.dst = MemberMatrix(labels, n, 1, MEMBER_I32)
        _ = member_call(plan.member, MEMBER_OP_FIT, fit)
        member_notices_take(plan, fit.state, MutPointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=notices)[])
    finally:
        member_free(plan, fit)


def nested_clusterer_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """`NESTED_CLUSTERER_LABELS` (core/nested_clusterer.mojo: its words)."""
    try:
        if (operation != NESTED_CLUSTERER_LABELS or na != NESTED_CLUSTERER_ADDRESSES or np != NESTED_CLUSTERER_INTS
                or nf < 1):
            raise Error("member ABI: a nested clusterer takes its rows, labels and notices, four sizes and its words")
        var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        _labels(p[unsafe_offset=0], p[unsafe_offset=1], ff, nf, a[unsafe_offset=0], p[unsafe_offset=2], p[unsafe_offset=3], a[unsafe_offset=1], a[unsafe_offset=2])
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1

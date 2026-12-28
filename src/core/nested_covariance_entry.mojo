# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A COVARIANCE ESTIMATOR FITTED INSIDE ANOTHER MEMBER'S FIT (lane w993): the entry core/nested_covariance.mojo calls
through the late-bound slot (its module note says why). core/member_host_params.mojo takes its address, once per
construction of a holder; no member, resolver or route row reaches this module.

ONE CALL: the route of the estimator's family and kind on this library's column (core/member_route_resolve.mojo), one new
state from its words, then per group of rows a FIT (its own refit, as scikit-learn fits the one object it was given again
and again), the fit's notices and its covariance_ block copied out; the state freed on every path. A kind that reads a row
index (every one of them on a GPU column) takes the whole X and the group's row numbers and gathers on the device; on the
CPU column the group's rows are gathered across the cores. The device's lock is held by the holder's call and nests
(core/device_work_lock.mojo). State: none; a CPU and a GPU library may both compile this file."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.member_abi import (
    MemberMatrix, member_call, member_new, member_free, MEMBER_F32, MEMBER_I32, MEMBER_OP_CAPABILITIES, MEMBER_OP_FIT,
    MEMBER_OP_EXPORT, MEMBER_CAN_ROW_INDEX, MEMBER_BLOCK_FAMILY,
)
from core.member_families import MEMBER_FAMILY_COVARIANCE
from core.member_notices import member_notices_take
from core.member_route_resolve import member_route
from core.member_route_rule import MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.nested_covariance import NESTED_COVARIANCE_FIT, NESTED_COVARIANCE_ADDRESSES, NESTED_COVARIANCE_INTS

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]

#: covariance_ of the Covariance family (covariance/covariance_member.mojo COV_BLOCK_COVARIANCE) and of MinCovDet and
#: EllipticEnvelope (decomposition/xdecomp_member.mojo `_export_mcd`, block 4): the "FAMILY+1" and "FAMILY+4" of
#: core/schema/covariance.json and core/schema/xdecomp.json
comptime _COVARIANCE_BLOCK = MEMBER_BLOCK_FAMILY + 1
comptime _ROBUST_BLOCK = MEMBER_BLOCK_FAMILY + 4


def _gathered(x: _F32P, d: Int, rows: _I32P, count: Int) -> List[Float32]:
    """Rows `rows[0 .. count)` of X one after the other, split across the host's cores."""
    var part = List[Float32](length=count * d, fill=Float32(0))
    var tasks = host_predict_task_count_work(count, count * d)
    var chunk = host_predict_chunk(count, tasks)

    def take(t: Int) {imm x, imm d, imm rows, imm count, imm chunk, mut part}:
        for i in range(t * chunk, min(count, t * chunk + chunk)):  # native data loop (this task's rows)
            var row = Int(rows[unsafe_offset=i]) * d
            for c in range(d):
                part[i * d + c] = x[unsafe_offset=row + c]

    host_parallelize(take, tasks)
    return part^


def _fit(family: Int, kind: Int, words: _F64P, count: Int, x: Int, base_rows: Int, d: Int, rows: _I32P, starts: _I32P,
         groups: Int, covariances: _F32P, notices: Int) raises:
    """The estimator fitted on each group of rows (module note)."""
    var plan = member_route(family, kind, MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT, -1)
    plan.params = List[Float64](capacity=count)
    for w in range(count):  # small-loop(the estimator's construction words, once per holder's fit)
        plan.params.append(words[unsafe_offset=w])
    var block = _COVARIANCE_BLOCK if family == MEMBER_FAMILY_COVARIANCE else _ROBUST_BLOCK
    var fit = member_new(plan)
    try:
        plan.member.capabilities = member_call(plan.member, MEMBER_OP_CAPABILITIES, fit)
        var indexed = plan.member.can(MEMBER_CAN_ROW_INDEX)
        for g in range(groups):  # driver-loop: over the classes (and every row, the last group of an 'eigen' fit)
            var first = Int(starts[unsafe_offset=g])
            var held = Int(starts[unsafe_offset=g + 1]) - first
            var part = List[Float32]()
            # as its own fit: no parameter words (they are NEW's)
            fit.params = 0
            fit.param_count = 0
            fit.flags = 0
            fit.block = 0
            fit.dst = MemberMatrix()
            if indexed:
                fit.x = MemberMatrix(x, base_rows, d)
                fit.row_index = MemberMatrix(Int(rows.unsafe_offset(first)), held, 1, MEMBER_I32)
            else:
                part = _gathered(_F32P(unsafe_from_address=x), d, rows.unsafe_offset(first), held)
                fit.x = MemberMatrix(Int(part.unsafe_ptr()), held, d)
            _ = member_call(plan.member, MEMBER_OP_FIT, fit)
            _ = len(part)  # read through its address by the fit above
            member_notices_take(plan, fit.state,
                                MutPointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=notices)[])
            fit.x = MemberMatrix()
            fit.row_index = MemberMatrix()
            fit.flags = 0
            fit.block = block
            fit.dst = MemberMatrix()
            _ = member_call(plan.member, MEMBER_OP_EXPORT, fit)
            if not fit.dst.dense_host(MEMBER_F32) or fit.dst.rows != d or fit.dst.cols != d:
                raise Error("ValueError: the covariance_estimator does not have a covariance_ attribute")
            var fitted = _F32P(unsafe_from_address=fit.dst.data)
            for i in range(d * d):  # small-loop(one fitted d x d matrix, once per class)
                covariances[unsafe_offset=g * d * d + i] = fitted[unsafe_offset=i]
    finally:
        member_free(plan, fit)


def nested_covariance_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """`NESTED_COVARIANCE_FIT` (core/nested_covariance.mojo: its words)."""
    try:
        if (operation != NESTED_COVARIANCE_FIT or na != NESTED_COVARIANCE_ADDRESSES or np != NESTED_COVARIANCE_INTS
                or nf < 1):
            raise Error("member ABI: a nested covariance estimator takes X, its groups' rows and offsets, the "
                        + "covariances and notices, five sizes and its words")
        var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        _fit(p[unsafe_offset=0], p[unsafe_offset=1], _F64P(unsafe_from_address=ff), nf, a[unsafe_offset=0],
             p[unsafe_offset=2], p[unsafe_offset=3], _I32P(unsafe_from_address=a[unsafe_offset=1]),
             _I32P(unsafe_from_address=a[unsafe_offset=2]), p[unsafe_offset=4],
             _F32P(unsafe_from_address=a[unsafe_offset=3]), a[unsafe_offset=4])
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A COVARIANCE ESTIMATOR FITTED INSIDE ANOTHER MEMBER'S FIT (lane w993): the entry core/nested_covariance.mojo calls
through the late-bound slot (its module note says why). core/member_host_params.mojo takes its address, once per
construction of a holder; no member, resolver or route row reaches this module.

ONE CALL: the route of the estimator's family and kind on this library's column (core/member_route_resolve.mojo), one new
state from its words, then per group of rows a FIT (its own refit, as scikit-learn fits the one object it was given again
and again), the fit's notices and its covariance_ block copied out; the state freed on every path.

WHERE THE ROWS ARE. A member that reads a row index takes the whole X and the group's row numbers. On a GPU column every
kind reads one, and under the holder's resident scope (naive_bayes/discriminant_member.mojo `_fit_estimated`) X is put on
the device once and each group's rows are gathered there: no row passes through the host. On the CPU column a member that
reads no index gets the group's rows gathered across the cores (core/seq_member_rows.mojo's one host gather). Equal runs
of rows (`blocks`) are one FIT for them all (`_fit_runs`), read where they are: on the host by address, on the device
through one copy, device to device, into a hand-off slot (core/member_device_io.mojo `MemberLent`) freed after it. The device's
lock is held by the holder's call and nests (core/device_work_lock.mojo). State: none; a CPU and a GPU library may both
compile this file."""
from core.member_abi import (
    MemberMatrix, member_call, member_new, member_free, MEMBER_F32, MEMBER_I32, MEMBER_OP_CAPABILITIES, MEMBER_OP_FIT,
    MEMBER_OP_EXPORT, MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE, MEMBER_BLOCK_FAMILY, MEMBER_SCOPE_NONE, MEMBER_HOME_DEVICE,
    MEMBER_DEVICE_X_FIT, MEMBER_FIT_OPTIONS, MemberCall, MemberPlan,
)
from core.hostptr import read_f32
from core.member_device_io import MemberLent
from core.member_families import MEMBER_FAMILY_COVARIANCE
from core.member_notices import member_notices_take
from core.member_route_resolve import member_route
from core.member_route_rule import MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_entry
from core.nested_covariance import NestedCovarianceFit, NESTED_COVARIANCE_FIT
from core.seq_member_rows import _take_host

#: covariance_ of the Covariance family (covariance/covariance_member.mojo COV_BLOCK_COVARIANCE) and of MinCovDet and
#: EllipticEnvelope (decomposition/xdecomp_member.mojo `_export_mcd`, block 4): the "FAMILY+1" and "FAMILY+4" of
#: core/schema/covariance.json and core/schema/xdecomp.json
comptime _COVARIANCE_BLOCK = MEMBER_BLOCK_FAMILY + 1
comptime _ROBUST_BLOCK = MEMBER_BLOCK_FAMILY + 4
#: raw_covariance_ of the same two ("FAMILY+3")
comptime _ROBUST_RAW_BLOCK = MEMBER_BLOCK_FAMILY + 3


def _fit_whole(plan: MemberPlan, mut fit: MemberCall, x: MemberMatrix) raises:
    """One FIT on `x` where it stands (module note)."""
    if x.home != MEMBER_HOME_DEVICE:
        fit.x = x
        _ = member_call(plan.member, MEMBER_OP_FIT, fit)
        return
    if not plan.member.can(MEMBER_DEVICE_X_FIT):
        raise Error("RuntimeError: this covariance estimator does not read its samples on the device")
    var lent = MemberLent(plan.route, x.data, x.rows, x.cols)
    fit.x = lent.slot.view()
    _ = member_call(plan.member, MEMBER_OP_FIT, fit)
    _ = lent^  # (freed after the fit that read it)


@always_inline
def _fit_gathered(plan: MemberPlan, mut fit: MemberCall, x: MemberMatrix, numbers: Int, held: Int) raises:
    """One FIT on the `held` rows of `x` that the int32 words at `numbers` name, gathered on the host. The gathered rows
    are this function's, named again after the fit that reads them by address; the caller takes them out of `fit`."""
    var part = List[Float32](length=held * x.cols, fill=Float32(0))
    _take_host(numbers, False, held, x.rows, x.data, x.cols, Int(part.unsafe_ptr()))
    fit.x = MemberMatrix(Int(part.unsafe_ptr()), held, x.cols)
    _ = member_call(plan.member, MEMBER_OP_FIT, fit)
    _ = len(part)


def _fit_runs(plan: MemberPlan, mut fit: MemberCall, mut ask: NestedCovarianceFit) raises:
    """The raw covariance of each of the request's equal runs of rows in ONE FIT (decomposition/xdecomp_member.mojo
    `_fit_mcd`: a raw state's option word 0 is their number), whose searches share their launches and their waits, and one
    EXPORT of the d x d matrices, side by side."""
    var d = ask.x.cols
    var runs: List[Float64] = [Float64(ask.blocks)]
    fit.params = Int(runs.unsafe_ptr())
    fit.param_count = 1
    fit.flags = MEMBER_FIT_OPTIONS
    fit.dst = MemberMatrix()
    _fit_whole(plan, fit, ask.x)
    fit.params = 0
    fit.param_count = 0
    fit.flags = 0
    member_notices_take(plan, fit.state, ask.notices)
    fit.x = MemberMatrix()
    fit.block = _ROBUST_RAW_BLOCK
    _ = member_call(plan.member, MEMBER_OP_EXPORT, fit)
    _ = len(runs)  # kept alive to here: the fit read it through its address (a local is freed at its last named use)
    if not fit.dst.dense_host(MEMBER_F32) or fit.dst.rows != d or fit.dst.cols != ask.blocks * d:
        raise Error("RuntimeError: this covariance estimator does not fit runs of rows")
    ask.covariances = read_f32(fit.dst.data, ask.blocks * d * d)


def _fit(mut ask: NestedCovarianceFit) raises:
    """The request's estimator fitted on each of its groups (module note)."""
    var plan = member_route(ask.family, ask.kind, MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT, -1)
    plan.params = ask.words.copy()
    var block = _COVARIANCE_BLOCK if ask.family == MEMBER_FAMILY_COVARIANCE else _ROBUST_BLOCK
    var d = ask.x.cols
    var groups = len(ask.starts) - 1
    var fit = member_new(plan)
    try:
        plan.member.capabilities = member_call(plan.member, MEMBER_OP_CAPABILITIES, fit)
        if ask.blocks > 0:
            _fit_runs(plan, fit, ask)
            return
        var indexed = plan.member.can(MEMBER_CAN_ROW_INDEX)
        var scoped = ask.pin != 0 and plan.member.can(MEMBER_CAN_SCOPE)
        for g in range(groups):  # driver-loop: over the classes (and every row, the last of an 'eigen' fit)
            # as its own fit: no parameter words (they are NEW's)
            fit.params = 0
            fit.param_count = 0
            fit.flags = 0
            fit.block = 0
            fit.dst = MemberMatrix()
            var first = Int(ask.starts[g])
            var held = Int(ask.starts[g + 1]) - first
            var numbers = Int(ask.rows.unsafe_ptr()) + 4 * first  # (the group's own int32 row numbers, where they stand)
            if indexed:
                fit.x = ask.x
                fit.row_index = MemberMatrix(numbers, held, 1, MEMBER_I32)
                if scoped:
                    fit.scope = ask.scope
                    fit.pin = ask.pin
                _ = member_call(plan.member, MEMBER_OP_FIT, fit)  # (the row numbers are the holder's request's)
            else:
                _fit_gathered(plan, fit, ask.x, numbers, held)
            member_notices_take(plan, fit.state, ask.notices)
            fit.x = MemberMatrix()
            fit.row_index = MemberMatrix()
            fit.scope = MEMBER_SCOPE_NONE
            fit.pin = 0
            fit.pin_kept = 0  # (the pin is the scope's lent word: core/resident_scope.mojo RESIDENT_LENT_PIN)
            fit.flags = 0
            fit.block = block
            fit.dst = MemberMatrix()
            _ = member_call(plan.member, MEMBER_OP_EXPORT, fit)
            if not fit.dst.dense_host(MEMBER_F32) or fit.dst.rows != d or fit.dst.cols != d:
                raise Error("ValueError: the covariance_estimator does not have a covariance_ attribute")
            var fitted = read_f32(fit.dst.data, d * d)
            for i in range(d * d):  # small-loop(one fitted d x d matrix, once per class)
                ask.covariances[g * d * d + i] = fitted[i]
    finally:
        fit.x = MemberMatrix()  # (a fit that raised left it naming the group's rows, which are freed)
        member_free(plan, fit)


def _operation(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    if op != NESTED_COVARIANCE_FIT or len(a) != 1 or a[0] == 0:
        raise Error("mojolearn: internal error (please report it): a nested covariance estimator takes its one request")
    _fit(MutPointer[NestedCovarianceFit, MutUntrackedOrigin](unsafe_from_address=a[0])[])
    return 0


def nested_covariance_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """`NESTED_COVARIANCE_FIT` (core/nested_covariance.mojo: its request)."""
    return native_descriptor_entry(_operation, "nested covariance", 0, operation, aa, na, pp, np, ff, nf, result, context,
                                   sink)

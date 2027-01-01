# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A COVARIANCE ESTIMATOR FITTED INSIDE ANOTHER MEMBER'S FIT (lane w993): the entry core/nested_covariance.mojo calls
through the late-bound slot (its module note says why). core/member_host_params.mojo takes its address, once per
construction of a holder; no member, resolver or route row reaches this module.

ONE CALL: the route of the estimator's family and kind on this library's column (core/member_route_resolve.mojo), then per
group of rows a FIT, the fit's notices and its covariance_ block copied out, in one of three forms, each with every state
it made freed on every path:
- IN TURN (`_fit`'s loop): one new state from the words, refitted a group (as scikit-learn fits the one object it was given
  again and again). Every device route, whose fits share the device's queue one at a time (core/device_work_lock.mojo),
  and a CPU route with few large groups, where each fit splits its own rows across every core.
- THE GROUPS ACROSS THE CORES (`_fit_groups_split`): a CPU route with at least as many groups as cores, or with fits too
  small to split their rows. The groups are dealt to host tasks, a state a task, refitted a group; the matrices, the
  notices and the first refusal come out in group order, so the answer and the words are those of the fits in turn.
  WHY THE TASKS ARE SAFE: only for a kind whose capabilities carry MEMBER_GIL_FREE (core/member_abi.mojo: safe on parallel
  workers, its own locks), which is the contract a member set already fits such kinds under, a state a worker
  (core/member_set_run.mojo `_member_set_lane`); a CPU route takes no device lock; each task writes its own groups' words
  and nothing another reads. A kind without the bit is fitted in turn.
- THE RUNS (`_fit_runs`, below): equal runs of rows, one FIT for them all.

WHERE THE ROWS ARE. On a GPU column the holder took each group's rows out of X on the device
(naive_bayes/discriminant_member.mojo `_class_slots`), and the member is fitted on the group's slot: no row, and no row's
number, passes through the host. On the CPU column a member that reads a row index takes the whole X and the group's row
numbers, and one that reads none gets the group's rows gathered across the cores (core/seq_member_rows.mojo's one host
gather). Equal runs of rows (`blocks`) are one FIT for them all (`_fit_runs`), read where they are: on the host by address, on the device
through one copy, device to device, into a hand-off slot (core/member_device_io.mojo `MemberLent`) freed after it. The device's
lock is held by the holder's call and nests (core/device_work_lock.mojo). State: none; a CPU and a GPU library may both
compile this file."""
from core.abi.abi_core import (
    MemberMatrix, member_call, member_new, member_free, MEMBER_OP_CAPABILITIES, MEMBER_OP_FIT, MEMBER_OP_EXPORT,
    MEMBER_CAN_ROW_INDEX, MEMBER_BLOCK_FAMILY, MEMBER_HOME_DEVICE, MEMBER_FIT_OPTIONS, MemberCall, MemberPlan,
)
from core.member_dtypes import MEMBER_F32, MEMBER_I32
from core.abi.abi_residency import MEMBER_DEVICE_X_FIT
from core.hostptr import read_f32
# lane w1086a2: `_fit_groups_split`, the groups of a CPU route across the host's cores
from std.memory import unsafe_memcpy
from core.device_route import DEVICE_CPU
from core.host_parallel import host_parallelize
from core.abi.abi_core import MEMBER_GIL_FREE
from core.native_unit_os_threads_run import native_unit_cores
from core.host_predict_threads import host_predict_task_count_work
from core.io.io_lent import MemberLent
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


def _fit_groups_split(plan: MemberPlan, mut ask: NestedCovarianceFit, block: Int, groups: Int, indexed: Bool,
                      lanes: Int) raises:
    """THE CLASSES ARE THE UNITS (lane w1086a2), on a CPU route where that keeps more cores busy than fits in turn (`_fit`
    says when): no group's fit reads another's, so they are fitted on `lanes` host tasks, task t the groups t,
    t + lanes, .., each task with a state of its own refitted a group (what the loop in turn does with one; one task
    for a whole work below the grain). Every group writes its own d x d words and its own notices, which are put in
    group order after the join, and the refusal raised is the first group's that has one: the words of the fits in
    turn. A fit inside a task runs on that task's thread (core/host_parallel.mojo NESTED REGIONS).
    MEMORY: a state a task (a few d x d blocks), and for a member that reads no row index the gathered rows of the
    groups being fitted at once, together no more than one copy of X."""
    var d = ask.x.cols
    var x = ask.x
    ask.covariances = List[Float32](length=groups * d * d, fill=Float32(0))
    var told = List[List[Float64]](capacity=groups)
    var errors = List[String](capacity=groups)
    for _ in range(groups):  # small-loop(the groups: an empty record each)
        told.append(List[Float64]())
        errors.append(String(""))
    var failed = List[UInt8](length=groups, fill=UInt8(0))
    var told_at = Int(told.unsafe_ptr())
    var errors_at = Int(errors.unsafe_ptr())
    var failed_at = Int(failed.unsafe_ptr())
    var cov_at = Int(ask.covariances.unsafe_ptr())
    var starts_at = Int(ask.starts.unsafe_ptr())
    var rows_at = Int(ask.rows.unsafe_ptr())

    def _lane(t: Int) {imm plan, imm x, imm d, imm block, imm groups, imm indexed, imm lanes, imm told_at, imm errors_at,
                       imm failed_at, imm cov_at, imm starts_at, imm rows_at}:
        var starts = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=starts_at)
        var g = t
        try:
            var fit = member_new(plan)
            try:
                while g < groups:  # driver-loop: over this task's groups (one state, refitted a group)
                    var first = Int(starts[unsafe_offset=g])
                    var held = Int(starts[unsafe_offset=g + 1]) - first
                    var numbers = rows_at + 4 * first  # (the group's own int32 row numbers, where they stand)
                    fit.params = 0
                    fit.param_count = 0
                    fit.flags = 0
                    fit.block = 0
                    fit.dst = MemberMatrix()
                    if indexed:
                        fit.x = x
                        fit.row_index = MemberMatrix(numbers, held, 1, MEMBER_I32)
                        _ = member_call(plan.member, MEMBER_OP_FIT, fit)
                    else:
                        _fit_gathered(plan, fit, x, numbers, held)
                    var words = List[Float64]()
                    member_notices_take(plan, fit.state, words)
                    MutPointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=told_at)[unsafe_offset=g] = words^
                    fit.x = MemberMatrix()
                    fit.row_index = MemberMatrix()
                    fit.flags = 0
                    fit.block = block
                    fit.dst = MemberMatrix()
                    _ = member_call(plan.member, MEMBER_OP_EXPORT, fit)
                    if not fit.dst.dense_host(MEMBER_F32) or fit.dst.rows != d or fit.dst.cols != d:
                        raise Error("ValueError: the covariance_estimator does not have a covariance_ attribute")
                    unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=cov_at + 4 * g * d * d),
                                  src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=fit.dst.data),
                                  count=d * d)
                    g += lanes
            finally:
                fit.x = MemberMatrix()  # (a fit that raised left it naming the group's rows, which are freed)
                member_free(plan, fit)
        except error:
            if g < groups:  # (this task's later groups are left: the fits in turn stop at the first refusal too)
                MutPointer[String, MutUntrackedOrigin](unsafe_from_address=errors_at)[unsafe_offset=g] = String(error)
                MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=failed_at)[unsafe_offset=g] = UInt8(1)

    if lanes <= 1:
        _lane(0)
    else:
        host_parallelize(_lane, lanes)
    for g in range(groups):  # small-loop(the groups: the first refusal in group order)
        if failed[g] != UInt8(0):
            raise Error(errors[g].copy())
    for g in range(groups):  # small-loop(the groups: their notices in group order)
        ask.notices.extend(told[g].copy())
    _ = len(told)  # written through their addresses above
    _ = len(errors)
    _ = len(failed)


def _fit(mut ask: NestedCovarianceFit) raises:
    """The request's estimator fitted on each of its groups (module note)."""
    var plan = member_route(ask.family, ask.kind, MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT, -1)
    plan.params = ask.words.copy()
    var block = _COVARIANCE_BLOCK if ask.family == MEMBER_FAMILY_COVARIANCE else _ROBUST_BLOCK
    var d = ask.x.cols
    var there = len(ask.slots) > 0
    var groups = len(ask.slots) if there else max(len(ask.starts) - 1, 0)
    ask.covariances = List[Float32](capacity=groups * d * d)
    var fit = member_new(plan)
    try:
        plan.member.capabilities = member_call(plan.member, MEMBER_OP_CAPABILITIES, fit)
        if ask.blocks > 0:
            _fit_runs(plan, fit, ask)
            return
        var indexed = plan.member.can(MEMBER_CAN_ROW_INDEX)
        if there and not plan.member.can(MEMBER_DEVICE_X_FIT):
            raise Error("RuntimeError: this covariance estimator does not read its samples on the device")
        # lane w1086a2: WHICH WAY THE CORES ARE USED. On a device the fits share its queue, one at a time
        # (core/device_work_lock.mojo), so they are in turn. On a CPU route a fit in turn splits its own rows across the
        # cores when it is large enough to; the groups are the split instead (`_fit_groups_split`) where that keeps more
        # cores busy: there are at least as many groups as cores, or a group's fit is too small to split its rows
        # (the grain of core/host_predict_threads.mojo). The tasks are the cores, the groups and the grain's count for
        # the whole work, whichever is least. A few compares a fit
        if not there and groups >= 2 and plan.route.device == DEVICE_CPU and plan.member.can(MEMBER_GIL_FREE):
            var work = ask.x.rows * d * (d + 1)  # (a fit: its rows gathered, d words each, and their d x d sums)
            var small = host_predict_task_count_work(max(ask.x.rows // groups, 1), work // groups) <= 1
            if groups >= native_unit_cores() or small:
                _fit_groups_split(plan, ask, block, groups, indexed,
                                  max(min(groups, host_predict_task_count_work(groups, work)), 1))
                return
        for g in range(groups):  # driver-loop: over the classes, in turn (above), and every row, the last of an 'eigen' fit
            # as its own fit: no parameter words (they are NEW's)
            fit.params = 0
            fit.param_count = 0
            fit.flags = 0
            fit.block = 0
            fit.dst = MemberMatrix()
            var group = g
            if there:
                fit.x = ask.slots[group]
                _ = member_call(plan.member, MEMBER_OP_FIT, fit)
            else:
                var first = Int(ask.starts[group])
                var held = Int(ask.starts[group + 1]) - first
                var numbers = Int(ask.rows.unsafe_ptr()) + 4 * first  # (the group's own int32 row numbers, where they stand)
                if indexed:
                    fit.x = ask.x
                    fit.row_index = MemberMatrix(numbers, held, 1, MEMBER_I32)
                    _ = member_call(plan.member, MEMBER_OP_FIT, fit)  # (the row numbers are the holder's request's)
                else:
                    _fit_gathered(plan, fit, ask.x, numbers, held)
            member_notices_take(plan, fit.state, ask.notices)
            fit.x = MemberMatrix()
            fit.row_index = MemberMatrix()
            fit.flags = 0
            fit.block = block
            fit.dst = MemberMatrix()
            _ = member_call(plan.member, MEMBER_OP_EXPORT, fit)
            if not fit.dst.dense_host(MEMBER_F32) or fit.dst.rows != d or fit.dst.cols != d:
                raise Error("ValueError: the covariance_estimator does not have a covariance_ attribute")
            ask.covariances.extend(read_f32(fit.dst.data, d * d))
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

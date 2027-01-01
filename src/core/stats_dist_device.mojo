# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DISTRIBUTIONS' SUMMARIES ON A GPU COLUMN (lane w705b, 2026-12-23): the companion entry `stats_dist_device_v1` the
route row names on a GPU library (metricsfn/dist_row.mojo), called by core/stats_dist_entry.mojo once
per answered array with the plan it made. The request is core/stats_dist_host.mojo's.

THE DEVICE WORK, core/special_tails_device.mojo's form: one upload of the plan and of each present operand's elements as
lent, ONE launch (grid-stride, one thread per element, `dist_element[DIST, KIND]`, the host loop's step), one download of the
result. No host step touches an element, and a call of one element runs here as a call of many does. A LENT OPERAND (the
request's int 2; core/lent_operand.mojo) is read where it lies on the device, and the answer of a call with one is made there.

THE KERNELS (audit w745a): `k_dist_summary[DIST]` (mean, var, std, skewness, kurtosis, moment, entropy) and
`k_dist_expect[DIST]` (of x, x^2, log x); a quantile and a draw launch the tail table's quantile kernel
(`dist_method_device_v1`, through core/seam_tails.mojo). The distribution is a compile-time parameter, chosen here once per
call; the kind a kernel argument compared once per thread, outside the element loop. These functions' process context
(core/session_queue.mojo SPECIAL_TABLES_CTX_SLOT) under the device-work lock; no state.
"""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.native_descriptor_abi import NativeDescriptorError
from core.native_call_output import NativeCallOutput
from core.native_descriptor_call import native_descriptor_call_spans, native_descriptor_report
from core.session_queue import SPECIAL_TABLES_CTX_SLOT
from core.lent_operand import operand_up
from core.neural_context import process_ctx
from core.device_work_lock import DeviceWorkHold, device_work_entry
from core.device_write import land_words
from core.law_moments import LawMoments
from core.law_range_tables import check_range_tables
from core.law_table import LawTable
from core.seam_ids_tails import TAILS_METHOD_STRIDE
from core.seam_tails import seam_dist_method_device
from core.law_kinds import dist_discrete
from core.tails_ops import ST_AFFINE, ST_RVS
from core.words_up import TailsP
from core.tails_plan import TP_N
from core.tails_plan_up import plan_up
from core.tails_request import _operand_bytes, request_words
from core.stats_dist_eval import dist_element, family_kind, kind_family, DF_COUNT, DF_EXPECT, DF_SUMMARY
from core.stats_dist_words import DK_COUNT, DK_QUANTILE, DK_RVS, DK_STRIDE
from core.stats_dist_host import dist_kind_known, STATS_DIST_RUN_ADDRESSES, STATS_DIST_RUN_INTS

comptime _TPB = 128
#: the grid's block bound (the kernel strides over the rest)
comptime _MAX_BLOCKS = 65535


def k_dist_summary[T: LawTable, M: LawMoments, DIST: Int](
    plan: TailsP, o0: TailsP, o1: TailsP, o2: TailsP, o3: TailsP, o4: TailsP, o5: TailsP, dst: TailsP, n: Int64, kind: Int64,
):
    """One element per thread, grid-stride: `dist_element` of distribution DIST and the summary kind `kind`, which the thread
    compares once, before its elements."""
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    comptime for k in range(DK_COUNT):
        comptime if family_kind(DIST, DF_SUMMARY, k):
            if Int(kind) == k:
                while i < Int(n):
                    dist_element[T, M, DIST, k](plan, i, o0, o1, o2, o3, o4, o5, o5, dst)  # (a summary reads no slot 6)
                    i += stride


def k_dist_expect[T: LawTable, M: LawMoments, DIST: Int](
    plan: TailsP, o0: TailsP, o1: TailsP, o2: TailsP, o3: TailsP, o4: TailsP, o5: TailsP, o6: TailsP, dst: TailsP, n: Int64,
    kind: Int64,
):
    """`k_dist_summary` of expect's kinds, whose upper bound is slot 6."""
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    comptime for k in range(DK_COUNT):
        comptime if family_kind(DIST, DF_EXPECT, k):
            if Int(kind) == k:
                while i < Int(n):
                    dist_element[T, M, DIST, k](plan, i, o0, o1, o2, o3, o4, o5, o6, dst)
                    i += stride


def launch_dist_summary[T: LawTable, M: LawMoments, DIST: Int](
    ctx: DeviceContext, plan: TailsP, o0: TailsP, o1: TailsP, o2: TailsP, o3: TailsP, o4: TailsP, o5: TailsP, dst: TailsP, n: Int,
    kind: Int,
) raises:
    """The one launch of a distribution's summaries over n elements in device memory: this table's calls and the distribution
    objects' steps (core/dist_law_device.mojo). The caller holds the buffers to its wait."""
    ctx.enqueue_function[k_dist_summary[T, M, DIST]](
        plan, o0, o1, o2, o3, o4, o5, dst, Int64(n), Int64(kind),
        grid_dim=max(1, min(_MAX_BLOCKS, (n + _TPB - 1) // _TPB)), block_dim=_TPB,
    )


def _device_run[T: LawTable, M: LawMoments, DIST: Int, FAMILY: Int](ctx: DeviceContext, aa: Int, kind: Int, out_word: Int,
                                                                    lent: Int) raises:
    """Kind `kind` of family FAMILY of distribution DIST over the plan's n elements, float64; `out_word` and `lent` the
    request's ints 1 and 2."""
    var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
    var plan_host = request_words(aa, 0)
    var n = Int(plan_host[unsafe_offset=TP_N])
    if n <= 0:
        return
    var held = List[DeviceBuffer[DType.uint64]]()
    var plan = plan_up(ctx, a[unsafe_offset=0], lent, held)
    # driver work: the operand slots, each held in its own var for the launch (AGENTS.md part 6)
    var b0 = operand_up(ctx, a[unsafe_offset=1], _operand_bytes(plan_host, a, 0), lent, 0)
    var b1 = operand_up(ctx, a[unsafe_offset=2], _operand_bytes(plan_host, a, 1), lent, 1)
    var b2 = operand_up(ctx, a[unsafe_offset=3], _operand_bytes(plan_host, a, 2), lent, 2)
    var b3 = operand_up(ctx, a[unsafe_offset=4], _operand_bytes(plan_host, a, 3), lent, 3)
    var b4 = operand_up(ctx, a[unsafe_offset=5], _operand_bytes(plan_host, a, 4), lent, 4)
    var b5 = operand_up(ctx, a[unsafe_offset=6], _operand_bytes(plan_host, a, 5), lent, 5)
    var dst = ctx.enqueue_create_buffer[DType.uint8](n * 8)
    comptime if FAMILY == DF_EXPECT:
        var blocks = max(1, min(_MAX_BLOCKS, (n + _TPB - 1) // _TPB))
        # the upper bound's elements: address 8 (7 is the result's), 0 when it is not given
        var upper = _operand_bytes(plan_host, a, 6) if a[unsafe_offset=8] != 0 else 0
        var b6 = operand_up(ctx, a[unsafe_offset=8], upper, lent, 6)
        ctx.enqueue_function[k_dist_expect[T, M, DIST]](
            plan.unsafe_ptr().unsafe_bitcast[UInt64](), b0.unsafe_ptr().unsafe_bitcast[UInt64](), b1.unsafe_ptr().unsafe_bitcast[UInt64](),
            b2.unsafe_ptr().unsafe_bitcast[UInt64](), b3.unsafe_ptr().unsafe_bitcast[UInt64](), b4.unsafe_ptr().unsafe_bitcast[UInt64](),
            b5.unsafe_ptr().unsafe_bitcast[UInt64](), b6.unsafe_ptr().unsafe_bitcast[UInt64](), dst.unsafe_ptr().unsafe_bitcast[UInt64](),
            Int64(n), Int64(kind), grid_dim=blocks, block_dim=_TPB,
        )
        land_words[DType.uint8](ctx, dst, a[unsafe_offset=7], n * 8, out_word)
        ctx.synchronize()
        _ = b6^
    else:
        launch_dist_summary[T, M, DIST](
            ctx,
            plan.unsafe_ptr().unsafe_bitcast[UInt64]().unsafe_origin_cast[MutAnyOrigin](),
            b0.unsafe_ptr().unsafe_bitcast[UInt64]().unsafe_origin_cast[MutAnyOrigin](),
            b1.unsafe_ptr().unsafe_bitcast[UInt64]().unsafe_origin_cast[MutAnyOrigin](),
            b2.unsafe_ptr().unsafe_bitcast[UInt64]().unsafe_origin_cast[MutAnyOrigin](),
            b3.unsafe_ptr().unsafe_bitcast[UInt64]().unsafe_origin_cast[MutAnyOrigin](),
            b4.unsafe_ptr().unsafe_bitcast[UInt64]().unsafe_origin_cast[MutAnyOrigin](),
            b5.unsafe_ptr().unsafe_bitcast[UInt64]().unsafe_origin_cast[MutAnyOrigin](),
            dst.unsafe_ptr().unsafe_bitcast[UInt64]().unsafe_origin_cast[MutAnyOrigin](), n, kind,
        )
        land_words[DType.uint8](ctx, dst, a[unsafe_offset=7], n * 8, out_word)
        ctx.synchronize()
    # the buffers the launch and the copy read, named past the wait (AGENTS.md part 6)
    _ = dst^
    _ = plan^
    _ = len(held)
    _ = b0^
    _ = b1^
    _ = b2^
    _ = b3^
    _ = b4^
    _ = b5^


def _launch_summary_of[T: LawTable, M: LawMoments](operation: Int, ctx: DeviceContext, aa: Int, n: Int) raises -> Bool:
    """The launch of summary `operation` of a law of the table T (one compare a law of it, once per step); False: no such one here."""
    var dist = operation // DK_STRIDE
    comptime for d in range(T.FIRST, T.END):
        if dist == d:
            launch_dist_summary[T, M, d](
                ctx, request_words(aa, 1), request_words(aa, 2), request_words(aa, 3), request_words(aa, 4),
                request_words(aa, 5), request_words(aa, 6), request_words(aa, 7), request_words(aa, 8), n, operation % DK_STRIDE)
            return True
    return False


def dist_summary_launch_v1[RANGE: Int, A: LawTable, B: LawTable, M: LawMoments](operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """`launch_dist_summary` as a step of a distribution object calls it (core/seam_dists.mojo): operation DK_STRIDE d + kind, d a
    law of the range; addresses 0 the caller's DeviceContext, 1 the plan, 2 .. 7 the operands, 8 the answer, places in device
    memory; ints 0 the element count; every other word is unread. The caller holds the buffers to its wait, and the device-work
    lock."""
    try:
        check_range_tables[RANGE, A, B]()
        var ctx = MutPointer[DeviceContext, MutUntrackedOrigin](
            unsafe_from_address=MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)[unsafe_offset=0])
        var n = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)[unsafe_offset=0]
        if _launch_summary_of[A, M](operation, ctx[], aa, n):
            return 0
        comptime if B.FIRST >= A.END:
            if _launch_summary_of[B, M](operation, ctx[], aa, n):
                return 0
        raise Error("RuntimeError: mojolearn.stats distributions (device): unknown summary " + String(operation))
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def _device_family[T: LawTable, M: LawMoments](dist: Int, kind: Int, ctx: DeviceContext, aa: Int, out_word: Int,
                                               lent: Int) raises -> Bool:
    """Kind `kind` of distribution `dist`, a law of the table T (one compare a law of it, once per call); False: no such one here."""
    var family = kind_family(kind)
    comptime for d in range(T.FIRST, T.END):
        if dist == d:
            comptime for w in range(DF_COUNT):
                comptime if w != DF_EXPECT or not dist_discrete(d):
                    if family == w:
                        _device_run[T, M, d, w](ctx, aa, kind, out_word, lent)
                        return True
    return False


def _device_dispatch[RANGE: Int, A: LawTable, B: LawTable, M: LawMoments](operation: Int, aa: Int, pp: Int) raises:
    """The instantiated kernel of `operation` (one compare per distribution of the range and family, once per call); `pp` the
    request's ints."""
    var dist = operation // DK_STRIDE
    var kind = operation % DK_STRIDE
    var known = dist_kind_known(dist, kind)
    if known and (kind == DK_QUANTILE or kind == DK_RVS):
        # (lane w822) the tail table's compiled kernel, one call per answered array: it reads the request's first eight addresses
        # and its ints, which stand as its own
        var output = NativeCallOutput()
        _ = native_descriptor_call_spans(seam_dist_method_device[RANGE](),
            TAILS_METHOD_STRIDE * dist + (ST_RVS if kind == DK_RVS else ST_AFFINE), aa, STATS_DIST_RUN_ADDRESSES, pp,
            STATS_DIST_RUN_INTS, 0, 0, output)
        return
    if known:
        var q = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        var ctx = process_ctx[SPECIAL_TABLES_CTX_SLOT]()  # (the session's queue: core/session_queue.mojo)
        check_range_tables[RANGE, A, B]()
        if _device_family[A, M](dist, kind, ctx, aa, q[unsafe_offset=1], q[unsafe_offset=2]):
            return
        comptime if B.FIRST >= A.END:
            if _device_family[B, M](dist, kind, ctx, aa, q[unsafe_offset=1], q[unsafe_offset=2]):
                return
    raise Error("RuntimeError: mojolearn.stats distributions (device): unknown operation " + String(operation))


def stats_dist_device_v1[RANGE: Int, A: LawTable, B: LawTable, M: LawMoments](operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (core/device_work_lock.mojo): held around the body."""
    var hold = DeviceWorkHold(device_work_entry())
    var status = _stats_dist_device_body[RANGE, A, B, M](operation, aa, na, pp, np, result, context, sink)
    hold.give()
    return status


def _stats_dist_device_body[RANGE: Int, A: LawTable, B: LawTable, M: LawMoments](
    operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int, context: Int, sink: NativeDescriptorError,
) -> Int:
    try:
        if na != STATS_DIST_RUN_ADDRESSES or np != STATS_DIST_RUN_INTS or not aa or not pp or not result:
            raise Error("RuntimeError: mojolearn.stats distributions (device): the request layout differs")
        _device_dispatch[RANGE, A, B, M](operation, aa, pp)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = Int(request_words(aa, 0)[unsafe_offset=TP_N])
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE PUBLIC TAIL FUNCTIONS ON A GPU COLUMN (lane w530-t2, 2026-12-20): the companion entry
`special_tails_device_v1` the route row names on a GPU library (metricsfn/function_rows_special_tails.mojo), called once per
public call by core/special_tails_entry.mojo with the plan it made. The request is core/special_tails_host.mojo's.

THE DEVICE WORK. One upload of the plan (TAILS_PLAN_WORDS words) and of each present operand's elements as lent (its
bytes: a broadcast operand is never expanded), ONE launch (grid-stride, one thread per element, each element the host
loop's own element step, the binary64 words in the device's double unit on NVIDIA and AMD and in the soft binary64 of
core/soft_f64.mojo on Apple), one download of the result's bytes. No host step touches an element. A LENT OPERAND (the
request's int 2; core/lent_operand.mojo) is read where it lies on the device, and the answer of a call with one is made there.

THE KERNELS (audit w745a). A special function has its own, `k_special_tails[OP]`. A distribution has one per method family,
`k_dist_family[DIST, FAMILY]` of core/dist_method_loop.mojo (tail, quantile, density: special_tails_eval THE METHOD FAMILIES);
an entry holds those of one range of the laws (core/law_ranges.mojo), which the function's table names. The
distribution is a compile-time parameter, chosen here once per call (AGENTS.md part 6: a kernel does not choose among many
formulas by a run-time code); the family's method, one of at most four that share their bodies, is a kernel argument compared once per thread, outside the element loop.
studentized_range has a second one (core/special_tails_range.mojo `k_range_team[FAMILY]`, lane w810): up to a few thousand elements,
a block's threads form one element's integral together. THE LAWS are read through the range's tables A and B (core/law_table.mojo)
and that launch through its `Team` (core/dist_method_loop.mojo `RangeTeam`), compile-time words the caller names: this file
compiles no law (lane w1434).

These functions' process context (core/session_queue.mojo SPECIAL_TABLES_CTX_SLOT), which is the session's queue
(a lent operand is read where it lies with no choice of a context here), under the device-work lock
(core/device_work_lock.mojo, re-entrant: the function call already holds it). No state: a second binary compiling
this file holds nothing.
"""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.session_queue import SPECIAL_TABLES_CTX_SLOT
from core.lent_operand import operand_up
from core.neural_context import process_ctx
from core.device_work_lock import DeviceWorkHold, device_work_entry
from core.seam_ids_tails import TAILS_METHOD_STRIDE
from core.dist_method_loop import RangeTeam, launch_dist_family
from core.law_codes import ST_STUDENTIZED_RANGE
from core.law_ranges import LAW_RANGE_FIRST
from core.law_table import LawTable
from core.special_tails_eval import tails_element
from core.tails_ops import method_family, tails_op_known, ST_SPECIAL_COUNT, ST_DIST_BASE, TF_COUNT
from core.tails_plan import TAILS_PLAN_WORDS, TP_N, TP_OUT_F32
from core.tails_plan_up import plan_up
from core.special_tails_host import SPECIAL_TAILS_RUN_ADDRESSES, SPECIAL_TAILS_RUN_INTS
from core.law_range_tables import check_range_tables
from core.tails_request import _operand_bytes, request_words, TAILS_WHERE_OPERATION
from core.words_up import TailsP, _bytes_up
from core.ufunc_where import where_run
from core.device_write import land_words

comptime _TPB = 128
#: the grid's block bound (the kernel strides over the rest)
comptime _MAX_BLOCKS = 65535


def k_special_tails[OP: Int](plan: TailsP, o0: TailsP, o1: TailsP, o2: TailsP, dst: TailsP, n: Int64):
    """One element per thread, grid-stride: `tails_element[OP]`."""
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while i < Int(n):
        tails_element[OP](plan, i, o0, o1, o2, dst)
        i += stride


def _device_special[OP: Int](ctx: DeviceContext, aa: Int, out_word: Int, lent: Int) raises:
    """The special function OP over the plan's n elements; `out_word` and `lent` the request's ints 1 and 2."""
    var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
    var plan_host = request_words(aa, 0)
    var n = Int(plan_host[unsafe_offset=TP_N])
    if n <= 0:
        return
    var plan = _bytes_up(ctx, a[unsafe_offset=0], TAILS_PLAN_WORDS * 8)
    # driver work: the three operand slots, each held in its own var for the launch (AGENTS.md part 6)
    var b0 = operand_up(ctx, a[unsafe_offset=1], _operand_bytes(plan_host, a, 0), lent, 0)
    var b1 = operand_up(ctx, a[unsafe_offset=2], _operand_bytes(plan_host, a, 1), lent, 1)
    var b2 = operand_up(ctx, a[unsafe_offset=3], _operand_bytes(plan_host, a, 2), lent, 2)
    var out_bytes = n * (4 if Int(plan_host[unsafe_offset=TP_OUT_F32]) != 0 else 8)
    var dst = ctx.enqueue_create_buffer[DType.uint8](max(((out_bytes + 7) // 8) * 8, 8))
    var blocks = max(1, min(_MAX_BLOCKS, (n + _TPB - 1) // _TPB))
    ctx.enqueue_function[k_special_tails[OP]](
        plan.unsafe_ptr().unsafe_bitcast[UInt64](), b0.unsafe_ptr().unsafe_bitcast[UInt64](), b1.unsafe_ptr().unsafe_bitcast[UInt64](),
        b2.unsafe_ptr().unsafe_bitcast[UInt64](), dst.unsafe_ptr().unsafe_bitcast[UInt64](), Int64(n),
        grid_dim=blocks, block_dim=_TPB,
    )
    var view = dst.create_sub_buffer[DType.uint8](0, out_bytes)
    # (lane w701b: down into host memory, or device to device into a caller's device `out` or a lent call's answer)
    land_words[DType.uint8](ctx, view, a[unsafe_offset=7], out_bytes, out_word)
    ctx.synchronize()
    # the buffers the launch and the copy read, named past the wait (AGENTS.md part 6)
    _ = view^
    _ = dst^
    _ = plan^
    _ = b0^
    _ = b1^
    _ = b2^


def device_dist_family[T: LawTable, Team: RangeTeam, DIST: Int, FAMILY: Int](
    ctx: DeviceContext, aa: Int, method: Int, out_word: Int, lent: Int) raises:
    """Method `method` of family FAMILY of distribution DIST (of the table T) over the plan's n elements (the summaries' quantiles and draws
    come here too, through `dist_method_device_v1`). No distribution takes `out`: `out_word` is 0 for a host answer, or the
    word of a lent call's, which lies on the device."""
    var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
    var plan_host = request_words(aa, 0)
    var n = Int(plan_host[unsafe_offset=TP_N])
    if n <= 0:
        return
    # the plan, and what stands after it (lane w808: a fourth shape parameter's elements, poisson_binom's probabilities)
    var held = List[DeviceBuffer[DType.uint64]]()
    var plan = plan_up(ctx, a[unsafe_offset=0], lent, held)
    # driver work: the six operand slots, each held in its own var for the launch (AGENTS.md part 6); the sixth is lent
    # by ncf alone (one empty word otherwise)
    var b5 = operand_up(ctx, a[unsafe_offset=6], _operand_bytes(plan_host, a, 5), lent, 5)
    var b0 = operand_up(ctx, a[unsafe_offset=1], _operand_bytes(plan_host, a, 0), lent, 0)
    var b1 = operand_up(ctx, a[unsafe_offset=2], _operand_bytes(plan_host, a, 1), lent, 1)
    var b2 = operand_up(ctx, a[unsafe_offset=3], _operand_bytes(plan_host, a, 2), lent, 2)
    var b3 = operand_up(ctx, a[unsafe_offset=4], _operand_bytes(plan_host, a, 3), lent, 3)
    var b4 = operand_up(ctx, a[unsafe_offset=5], _operand_bytes(plan_host, a, 4), lent, 4)
    var out_bytes = n * (4 if Int(plan_host[unsafe_offset=TP_OUT_F32]) != 0 else 8)
    var dst = ctx.enqueue_create_buffer[DType.uint8](max(((out_bytes + 7) // 8) * 8, 8))
    # (lane w815, the merge of lanes w805 and w810) studentized_range's few elements go a block's threads together (lane
    # w810); every other launch is the one both this table and the distribution objects make (lane w805)
    comptime TEAMS = DIST == ST_STUDENTIZED_RANGE
    comptime assert not TEAMS or Team.ELEMENTS > 0, "core/special_tails_device.mojo: studentized_range's range names its team"
    comptime if TEAMS:
        if n <= Team.ELEMENTS:
            Team.launch[FAMILY](
                ctx,
                plan.unsafe_ptr().unsafe_bitcast[UInt64]().unsafe_origin_cast[MutAnyOrigin](),
                b0.unsafe_ptr().unsafe_bitcast[UInt64]().unsafe_origin_cast[MutAnyOrigin](),
                b1.unsafe_ptr().unsafe_bitcast[UInt64]().unsafe_origin_cast[MutAnyOrigin](),
                b2.unsafe_ptr().unsafe_bitcast[UInt64]().unsafe_origin_cast[MutAnyOrigin](),
                b3.unsafe_ptr().unsafe_bitcast[UInt64]().unsafe_origin_cast[MutAnyOrigin](),
                b4.unsafe_ptr().unsafe_bitcast[UInt64]().unsafe_origin_cast[MutAnyOrigin](),
                dst.unsafe_ptr().unsafe_bitcast[UInt64]().unsafe_origin_cast[MutAnyOrigin](), n, method,
            )
    if not TEAMS or n > Team.ELEMENTS:
        launch_dist_family[T, DIST, FAMILY](
            ctx,
            plan.unsafe_ptr().unsafe_bitcast[UInt64]().unsafe_origin_cast[MutAnyOrigin](),
            b0.unsafe_ptr().unsafe_bitcast[UInt64]().unsafe_origin_cast[MutAnyOrigin](),
            b1.unsafe_ptr().unsafe_bitcast[UInt64]().unsafe_origin_cast[MutAnyOrigin](),
            b2.unsafe_ptr().unsafe_bitcast[UInt64]().unsafe_origin_cast[MutAnyOrigin](),
            b3.unsafe_ptr().unsafe_bitcast[UInt64]().unsafe_origin_cast[MutAnyOrigin](),
            b4.unsafe_ptr().unsafe_bitcast[UInt64]().unsafe_origin_cast[MutAnyOrigin](),
            b5.unsafe_ptr().unsafe_bitcast[UInt64]().unsafe_origin_cast[MutAnyOrigin](),
            dst.unsafe_ptr().unsafe_bitcast[UInt64]().unsafe_origin_cast[MutAnyOrigin](), n, method,
        )
    var view = dst.create_sub_buffer[DType.uint8](0, out_bytes)
    land_words[DType.uint8](ctx, view, a[unsafe_offset=7], out_bytes, out_word)
    ctx.synchronize()
    # the buffers the launch and the copy read, named past the wait (AGENTS.md part 6)
    _ = view^
    _ = dst^
    _ = plan^
    _ = len(held)
    _ = b0^
    _ = b1^
    _ = b2^
    _ = b3^
    _ = b4^
    _ = b5^


def _device_method_of[T: LawTable, Team: RangeTeam](dist: Int, method: Int, aa: Int, out_word: Int, lent: Int) raises -> Bool:
    """Method `method` of distribution `dist` (one compare per distribution of the table and family, once per call); False: no
    such one here."""
    var family = method_family(method)
    comptime for d in range(T.FIRST, T.END):
        if dist == d:
            comptime for w in range(TF_COUNT):
                if family == w:
                    device_dist_family[T, Team, d, w](process_ctx[SPECIAL_TABLES_CTX_SLOT](), aa, method, out_word, lent)
                    return True
    return False


def _device_method[RANGE: Int, A: LawTable, B: LawTable, Team: RangeTeam](
    dist: Int, method: Int, aa: Int, out_word: Int, lent: Int) raises -> Bool:
    """`_device_method_of` over the range's tables: A, then B where it is another one (core/special_tails_host.mojo
    `check_range_tables`)."""
    check_range_tables[RANGE, A, B]()
    if _device_method_of[A, Team](dist, method, aa, out_word, lent):
        return True
    comptime if B.FIRST >= A.END:
        return _device_method_of[B, Team](dist, method, aa, out_word, lent)
    else:
        return False


def _device_dispatch[RANGE: Int, A: LawTable, B: LawTable, Team: RangeTeam](operation: Int, aa: Int, out_word: Int, lent: Int) raises:
    """The instantiated kernel of `operation` (one compare per special function or family, once per call)."""
    comptime if RANGE == LAW_RANGE_FIRST:
        if operation == TAILS_WHERE_OPERATION:
            where_run[True](Int(request_words(aa, 0)), Int(request_words(aa, 1)), Int(request_words(aa, 2)),
                            Int(request_words(aa, 7)), out_word, lent != 0)
            return
        comptime for k in range(ST_SPECIAL_COUNT):
            if operation == k:
                _device_special[k](process_ctx[SPECIAL_TABLES_CTX_SLOT](), aa, out_word, lent)
                return
    if tails_op_known(operation):
        if _device_method[RANGE, A, B, Team]((operation - ST_DIST_BASE) // 8, (operation - ST_DIST_BASE) % 8, aa, out_word, lent):
            return
    raise Error("RuntimeError: mojolearn.special tails (device): unknown operation " + String(operation))


def dist_method_device_v1[RANGE: Int, A: LawTable, B: LawTable, Team: RangeTeam](operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The method kernels as the summaries call them for a quantile and a draw (core/seam_tails.mojo): operation
    TAILS_METHOD_STRIDE d + m, d a law of the range; addresses this table's first eight, ints its three; every other word is
    unread. The caller holds the device-work lock."""
    try:
        var q = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        if not _device_method[RANGE, A, B, Team](
                operation // TAILS_METHOD_STRIDE, operation % TAILS_METHOD_STRIDE, aa, q[unsafe_offset=1], q[unsafe_offset=2]):
            raise Error("RuntimeError: mojolearn.special tails (device): unknown method " + String(operation))
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def special_tails_device_v1[RANGE: Int, A: LawTable, B: LawTable, Team: RangeTeam](operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (core/device_work_lock.mojo): held around the body."""
    var hold = DeviceWorkHold(device_work_entry())
    var status = _special_tails_device_body[RANGE, A, B, Team](operation, aa, na, pp, np, result, context, sink)
    hold.give()
    return status


def _special_tails_device_body[RANGE: Int, A: LawTable, B: LawTable, Team: RangeTeam](
    operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int, context: Int, sink: NativeDescriptorError) -> Int:
    try:
        if na != SPECIAL_TAILS_RUN_ADDRESSES or np != SPECIAL_TAILS_RUN_INTS or not aa or not pp or not result:
            raise Error("RuntimeError: mojolearn.special tails (device): the request layout differs")
        var q = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        _device_dispatch[RANGE, A, B, Team](operation, aa, q[unsafe_offset=1], q[unsafe_offset=2])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = Int(request_words(aa, 0)[unsafe_offset=TP_N])
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1

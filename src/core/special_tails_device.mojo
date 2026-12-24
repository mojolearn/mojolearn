# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE PUBLIC TAIL FUNCTIONS ON A GPU COLUMN (lane w530-t2, 2026-12-20): the companion entry
`special_tails_device_v1` the route row names on a GPU library (metricsfn/function_rows_special_tails.mojo), called once per
public call by core/special_tails_entry.mojo with the plan it made. The request is core/special_tails_host.mojo's.

THE DEVICE WORK. One upload of the plan (TAILS_PLAN_WORDS words) and of each present operand's elements as lent (its
bytes: a broadcast operand is never expanded), ONE launch (grid-stride, one thread per element, each element the host
loop's own element step, the binary64 words in the device's double unit on NVIDIA and AMD and in the soft binary64 of
core/soft_f64.mojo on Apple), one download of the result's bytes. No host step touches an element.

THE KERNELS (audit w745a). A special function has its own, `k_special_tails[OP]`. A distribution has one per method family,
`k_dist_family[DIST, FAMILY]` (tail, quantile, density: special_tails_eval THE METHOD FAMILIES): 3 for each of the 42
continuous distributions, 3 for each of the 7 discrete ones. The distribution is a compile-time parameter, chosen here once
per call (AGENTS.md part 6: a kernel does not choose among many formulas by a run-time code); the family's method, one of at
most four that share their bodies, is a kernel argument compared once per thread, outside the element loop.
studentized_range has a second one, `k_range_team[FAMILY]` (lane w810): up to _TEAM_ELEMENTS elements, a block's threads form
one element's integral together.

The core's process device context (core/core_devctx_slot.mojo CORE_DEVCTX_SLOT) under the device-work lock
(core/device_work_lock.mojo, re-entrant: the function call already holds it). No state: a second binary compiling
this file holds nothing.
"""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.memory import stack_allocation
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.neural_context import process_ctx
from core.core_devctx_slot import CORE_DEVCTX_SLOT
from core.device_work_lock import DeviceWorkHold, device_work_entry
from core.seam_ids_tails import TAILS_METHOD_STRIDE
from core.special_tails_eval import (
    TailsP, tails_element, dist_method_element, family_method, method_family, tails_op_known, TAILS_PLAN_WORDS, TP_N,
    TP_BEYOND, TP_OUT_F32, ST_SPECIAL_COUNT, ST_DIST_BASE, ST_DIST_COUNT, ST_STUDENTIZED_RANGE, TF_COUNT, TF_METHODS, put_word,
    range_element,
)
from core.contin_laws_integral import LineTeam
from core.d64_words import D64
from core.special_tails_host import SPECIAL_TAILS_RUN_ADDRESSES, SPECIAL_TAILS_RUN_INTS
from core.tails_request import _bytes_up, _operand_bytes, request_words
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


def k_dist_family[DIST: Int, FAMILY: Int](plan: TailsP, o0: TailsP, o1: TailsP, o2: TailsP, o3: TailsP, o4: TailsP,
                                          o5: TailsP, dst: TailsP, n: Int64, method: Int64):
    """One element per thread, grid-stride: `dist_method_element` of distribution DIST and the family's method `method`, which
    the thread compares once, before its elements."""
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    comptime for k in range(TF_METHODS):
        comptime M = family_method(DIST, FAMILY, k)
        comptime if M >= 0:
            if Int(method) == M:
                while i < Int(n):
                    dist_method_element[DIST, M](plan, i, o0, o1, o2, o3, o4, o5, dst)
                    i += stride


#: the threads of a block that share one element's integral, about the nodes on one side of its peak
comptime _TEAM = 32
#: studentized_range's elements up to which each has a block of its own. A tail's integral is some ten nodes that wait on each
#: other (the search of its peak) and some sixty that do not, thirty a side, each node an integral itself: a thread alone takes
#: about seventy node times an element, a team about thirteen, at 32 threads for 1. So a team answers sooner while the device
#: has threads to spare, and a thread an element does more work a second when it is full. Up to here a team's threads, 32
#: times 2048, are what the devices hold at once.
comptime _TEAM_ELEMENTS = 2048


struct BlockTeam(LineTeam):
    """The _TEAM threads of a block, the nodes' values in their shared memory. Every thread takes the same branches (they compare the
    same words), so all of them reach every `meet`."""
    comptime WIDTH = _TEAM
    var own: Int
    var values: UnsafePointer[UInt64, MutUntrackedOrigin, address_space=AddressSpace.SHARED]

    def __init__(out self, own: Int, values: UnsafePointer[UInt64, MutUntrackedOrigin, address_space=AddressSpace.SHARED]):
        self.own = own
        self.values = values

    @always_inline
    def holds(self, j: Int) -> Bool:
        return j == self.own

    @always_inline
    def put(mut self, j: Int, value: D64):
        self.values[j] = value

    @always_inline
    def value_at(self, j: Int) -> D64:
        return self.values[j]

    @always_inline
    def meet(self):
        barrier()


def k_range_team[FAMILY: Int](plan: TailsP, o0: TailsP, o1: TailsP, o2: TailsP, o3: TailsP, o4: TailsP, dst: TailsP, n: Int64,
                              method: Int64):
    """One element of studentized_range per block, grid-stride: `range_element` by the block's threads together, its first thread
    writing the word."""
    var team = BlockTeam(Int(thread_idx.x), stack_allocation[_TEAM, UInt64, address_space=AddressSpace.SHARED]())
    var i = Int(block_idx.x)
    comptime for k in range(TF_METHODS):
        comptime M = family_method(ST_STUDENTIZED_RANGE, FAMILY, k)
        comptime if M >= 0:
            if Int(method) == M:
                while i < Int(n):
                    var r = range_element[M](plan, i, o0, o1, o2, o3, o4, team)
                    if team.own == 0:
                        put_word(plan, i, r, dst)
                    i += Int(grid_dim.x)


def _device_special[OP: Int](ctx: DeviceContext, aa: Int, out_word: Int) raises:
    """The special function OP over the plan's n elements."""
    var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
    var plan_host = request_words(aa, 0)
    var n = Int(plan_host[TP_N])
    if n <= 0:
        return
    var plan = _bytes_up(ctx, a[0], TAILS_PLAN_WORDS * 8)
    # driver work: the three operand slots, each held in its own var for the launch (AGENTS.md part 6)
    var b0 = _bytes_up(ctx, a[1], _operand_bytes(plan_host, a, 0))
    var b1 = _bytes_up(ctx, a[2], _operand_bytes(plan_host, a, 1))
    var b2 = _bytes_up(ctx, a[3], _operand_bytes(plan_host, a, 2))
    var out_bytes = n * (4 if Int(plan_host[TP_OUT_F32]) != 0 else 8)
    var dst = ctx.enqueue_create_buffer[DType.uint8](max(((out_bytes + 7) // 8) * 8, 8))
    var blocks = max(1, min(_MAX_BLOCKS, (n + _TPB - 1) // _TPB))
    ctx.enqueue_function[k_special_tails[OP]](
        plan.unsafe_ptr().bitcast[UInt64](), b0.unsafe_ptr().bitcast[UInt64](), b1.unsafe_ptr().bitcast[UInt64](),
        b2.unsafe_ptr().bitcast[UInt64](), dst.unsafe_ptr().bitcast[UInt64](), Int64(n),
        grid_dim=blocks, block_dim=_TPB,
    )
    var view = dst.create_sub_buffer[DType.uint8](0, out_bytes)
    # (lane w701b: down into host memory, or device to device into a caller's device `out`)
    land_words[DType.uint8](ctx, view, a[7], out_bytes, out_word)
    ctx.synchronize()
    # the buffers the launch and the copy read, named past the wait (AGENTS.md part 6)
    _ = view^
    _ = dst^
    _ = plan^
    _ = b0^
    _ = b1^
    _ = b2^


def launch_dist_family[DIST: Int, FAMILY: Int](ctx: DeviceContext, plan: TailsP, o0: TailsP, o1: TailsP, o2: TailsP,
                                               o3: TailsP, o4: TailsP, o5: TailsP, dst: TailsP, n: Int, method: Int) raises:
    """The one launch of a distribution's family over n elements in device memory: this table's calls and the distribution
    objects' steps (core/dist_law_device.mojo). The caller holds the buffers to its wait."""
    ctx.enqueue_function[k_dist_family[DIST, FAMILY]](
        plan, o0, o1, o2, o3, o4, o5, dst, Int64(n), Int64(method),
        grid_dim=max(1, min(_MAX_BLOCKS, (n + _TPB - 1) // _TPB)), block_dim=_TPB,
    )


def device_dist_family[DIST: Int, FAMILY: Int](ctx: DeviceContext, aa: Int, method: Int) raises:
    """Method `method` of family FAMILY of distribution DIST over the plan's n elements (the summaries' quantiles and draws
    come here too, through `dist_method_device_v1`)."""
    var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
    var plan_host = request_words(aa, 0)
    var n = Int(plan_host[TP_N])
    if n <= 0:
        return
    # the plan, and what stands after it (lane w808: a fourth shape parameter's elements, poisson_binom's probabilities)
    var plan = _bytes_up(ctx, a[0], (TAILS_PLAN_WORDS + Int(plan_host[TP_BEYOND])) * 8)
    # driver work: the six operand slots, each held in its own var for the launch (AGENTS.md part 6); the sixth is lent
    # by ncf alone (one empty word otherwise)
    var b5 = _bytes_up(ctx, a[6], _operand_bytes(plan_host, a, 5))
    var b0 = _bytes_up(ctx, a[1], _operand_bytes(plan_host, a, 0))
    var b1 = _bytes_up(ctx, a[2], _operand_bytes(plan_host, a, 1))
    var b2 = _bytes_up(ctx, a[3], _operand_bytes(plan_host, a, 2))
    var b3 = _bytes_up(ctx, a[4], _operand_bytes(plan_host, a, 3))
    var b4 = _bytes_up(ctx, a[5], _operand_bytes(plan_host, a, 4))
    var out_bytes = n * (4 if Int(plan_host[TP_OUT_F32]) != 0 else 8)
    var dst = ctx.enqueue_create_buffer[DType.uint8](max(((out_bytes + 7) // 8) * 8, 8))
    # (lane w815, the merge of lanes w805 and w810) studentized_range's few elements go a block's threads together (lane
    # w810); every other launch is the one both this table and the distribution objects make (lane w805)
    comptime TEAMS = DIST == ST_STUDENTIZED_RANGE
    comptime if TEAMS:
        if n <= _TEAM_ELEMENTS:
            ctx.enqueue_function[k_range_team[FAMILY]](
                plan.unsafe_ptr().bitcast[UInt64](), b0.unsafe_ptr().bitcast[UInt64](), b1.unsafe_ptr().bitcast[UInt64](),
                b2.unsafe_ptr().bitcast[UInt64](), b3.unsafe_ptr().bitcast[UInt64](), b4.unsafe_ptr().bitcast[UInt64](),
                dst.unsafe_ptr().bitcast[UInt64](), Int64(n), Int64(method), grid_dim=n, block_dim=_TEAM,
            )
    if not TEAMS or n > _TEAM_ELEMENTS:
        launch_dist_family[DIST, FAMILY](
            ctx,
            plan.unsafe_ptr().bitcast[UInt64]().unsafe_origin_cast[MutAnyOrigin](),
            b0.unsafe_ptr().bitcast[UInt64]().unsafe_origin_cast[MutAnyOrigin](),
            b1.unsafe_ptr().bitcast[UInt64]().unsafe_origin_cast[MutAnyOrigin](),
            b2.unsafe_ptr().bitcast[UInt64]().unsafe_origin_cast[MutAnyOrigin](),
            b3.unsafe_ptr().bitcast[UInt64]().unsafe_origin_cast[MutAnyOrigin](),
            b4.unsafe_ptr().bitcast[UInt64]().unsafe_origin_cast[MutAnyOrigin](),
            b5.unsafe_ptr().bitcast[UInt64]().unsafe_origin_cast[MutAnyOrigin](),
            dst.unsafe_ptr().bitcast[UInt64]().unsafe_origin_cast[MutAnyOrigin](), n, method,
        )
    var view = dst.create_sub_buffer[DType.uint8](0, out_bytes)
    land_words[DType.uint8](ctx, view, a[7], out_bytes, 0)  # no distribution takes `out`: always host memory
    ctx.synchronize()
    # the buffers the launch and the copy read, named past the wait (AGENTS.md part 6)
    _ = view^
    _ = dst^
    _ = plan^
    _ = b0^
    _ = b1^
    _ = b2^
    _ = b3^
    _ = b4^
    _ = b5^


def _device_method(ctx: DeviceContext, dist: Int, method: Int, aa: Int) raises -> Bool:
    """Method `method` of distribution `dist` (one compare per distribution and family, once per call); False: no such one."""
    var family = method_family(method)
    comptime for d in range(ST_DIST_COUNT):
        if dist == d:
            comptime for w in range(TF_COUNT):
                if family == w:
                    device_dist_family[d, w](ctx, aa, method)
                    return True
    return False


def _device_dispatch(operation: Int, aa: Int, out_word: Int) raises:
    """The instantiated kernel of `operation` (one compare per special function or family, once per call)."""
    var ctx = process_ctx[CORE_DEVCTX_SLOT]()
    comptime for k in range(ST_SPECIAL_COUNT):
        if operation == k:
            _device_special[k](ctx, aa, out_word)
            return
    if tails_op_known(operation):
        if _device_method(ctx, (operation - ST_DIST_BASE) // 8, (operation - ST_DIST_BASE) % 8, aa):
            return
    raise Error("RuntimeError: mojolearn.special tails (device): unknown operation " + String(operation))


def dist_method_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The method kernels as the summaries call them (core/seam_tails.mojo): operation TAILS_METHOD_STRIDE d + m, addresses
    this table's first eight, on the process device context; every other word is unread. The caller holds the device-work lock."""
    try:
        if not _device_method(process_ctx[CORE_DEVCTX_SLOT](), operation // TAILS_METHOD_STRIDE,
                              operation % TAILS_METHOD_STRIDE, aa):
            raise Error("RuntimeError: mojolearn.special tails (device): unknown method " + String(operation))
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def dist_launch_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """`launch_dist_family` as the distribution objects' steps call it (core/seam_tails.mojo): operation TAILS_METHOD_STRIDE
    d + m; addresses 0 the caller's DeviceContext, 1 the plan, 2 .. 7 the operands, 8 the answer, places in device memory; ints
    0 the element count; every other word is unread. The caller holds the buffers to its wait, and the device-work lock."""
    try:
        var dist = operation // TAILS_METHOD_STRIDE
        var method = operation % TAILS_METHOD_STRIDE
        var family = method_family(method)
        var ctx = MutPointer[DeviceContext, MutUntrackedOrigin](
            unsafe_from_address=MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)[0])
        var n = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)[0]
        comptime for d in range(ST_DIST_COUNT):
            if dist == d:
                comptime for w in range(TF_COUNT):
                    if family == w:
                        launch_dist_family[d, w](
                            ctx[], request_words(aa, 1), request_words(aa, 2), request_words(aa, 3), request_words(aa, 4),
                            request_words(aa, 5), request_words(aa, 6), request_words(aa, 7), request_words(aa, 8), n, method)
                        return 0
        raise Error("RuntimeError: mojolearn.special tails (device): unknown method " + String(operation))
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def special_tails_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (core/device_work_lock.mojo): held around the body."""
    var hold = DeviceWorkHold(device_work_entry())
    var status = _special_tails_device_body(operation, aa, na, pp, np, result, context, sink)
    hold.give()
    return status


def _special_tails_device_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int, context: Int,
                               sink: NativeDescriptorError) -> Int:
    try:
        if na != SPECIAL_TAILS_RUN_ADDRESSES or np != SPECIAL_TAILS_RUN_INTS or not aa or not pp or not result:
            raise Error("RuntimeError: mojolearn.special tails (device): the request layout differs")
        _device_dispatch(operation, aa, MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)[1])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = Int(request_words(aa, 0)[TP_N])
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1

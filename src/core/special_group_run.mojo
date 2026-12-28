# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RUNS OF THE ELEMENTWISE SPECIAL FUNCTIONS' FAMILIES (out of core/special_elem_entry.mojo unchanged, lane w860,
2026-12-25): the kernels core/special_elem_eval.mojo `sx_group` puts in a group (1 .. 25), each a loop of its own on the host
and on a GPU column one launch a group, whose function word is compared once a thread (lane w766a). A run is
`special_group_run[DEVICE, FIRST, LAST]`, the groups FIRST .. LAST: what it instantiates is what its library compiles.

WHO COMPILES IT. Every kernel of a group is a long body inlined whole, a loop each on the host, and together they were the
largest part of the series library's compile. In a split library the units specialmore and speciallast compile a range of the
groups each and the unit special, which holds the entry, compiles none: core/seam_special_groups.mojo is the one caller.
Imported by that seam's single form and by the two units' roots.

COST (Care): `special_group_run` is entered once per answered call or result array and compares its kernel (a group, on a GPU
column) before its loop, as the entry did. No state: a second binary compiling this file holds nothing; the device context is
these functions' process context, the session's queue (core/session_queue.mojo SPECIAL_TABLES_CTX_SLOT)."""
from core.session_queue import SPECIAL_TABLES_CTX_SLOT
from core.device_write import land_words
from core.fn_entry_kit import fn_item_bytes
from core.host_parallel import host_parallelize
from core.lent_operand import operand_up
from core.neural_context import process_ctx
from core.special_elem_call import (
    SPECIAL_HOST_CHUNK, SPECIAL_MAX_BLOCKS, SPECIAL_PLACES, SPECIAL_TPB, SPECIAL_WORK_PER_ELEMENT, SpecialCall,
    special_operand_bytes,
)
from core.special_elem_eval import SX_ELLIPK, SX_GROUPS, SX_KERNEL_LIMIT, sx_group, sx_is_indexed, sx_is_kernel
from core.special_elem_wide import sx_element_any
from core.tails_plan import TAILS_PLAN_WORDS
from core.words_up import TailsP, _bytes_up
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext


def _host_run_grouped[OP: Int](call: SpecialCall, dst0: Int, rest: List[Int]) raises:
    """Kernel OP of a group (`sx_group`) over the call's units, in fixed chunks across the host's cores."""
    var plan = TailsP(unsafe_from_address=Int(call.plan.unsafe_ptr()))
    var o0 = TailsP(unsafe_from_address=call.addresses[0])
    var o1 = TailsP(unsafe_from_address=call.addresses[1])
    var o2 = TailsP(unsafe_from_address=call.addresses[2])
    var o3 = TailsP(unsafe_from_address=call.addresses[3])
    var o4 = TailsP(unsafe_from_address=call.addresses[4])
    var d0 = TailsP(unsafe_from_address=dst0)
    var d1 = TailsP(unsafe_from_address=rest[0])
    var d2 = TailsP(unsafe_from_address=rest[1])
    var d3 = TailsP(unsafe_from_address=rest[2])
    var n = call.units
    # a node of a rule walks the whole degree some sixty times: a unit of its own; a unit of an `_all` function walks its
    # degrees: fewer share a chunk; another element shares one with 1023
    comptime alone = sx_is_indexed(OP)
    var per_unit = max(call.count // max(n, 1), 1)
    var chunk = 1 if alone else max(1, SPECIAL_HOST_CHUNK // per_unit)
    var chunks = (n + chunk - 1) // chunk

    def one(c: Int) {imm plan, imm o0, imm o1, imm o2, imm o3, imm o4, imm d0, imm d1, imm d2, imm d3, imm n, imm chunk}:
        for i in range(c * chunk, min((c + 1) * chunk, n)):  # one chunk's units, each independent
            sx_element_any[OP](plan, i, o0, o1, o2, o3, o4, d0, d1, d2, d3)

    host_parallelize(one, chunks, n * (64 * n if alone else SPECIAL_WORK_PER_ELEMENT * per_unit))
    _ = len(call.plan)  # read through its address by the tasks: named again past the split


def k_special_group[G: Int](plan: TailsP, o0: TailsP, o1: TailsP, o2: TailsP, o3: TailsP, o4: TailsP, dst: TailsP,
                            second: Int64, n: Int64, which: Int32):
    """Function `which` of group G (`sx_group`), one unit per thread, grid-stride. The function is compared once a thread,
    outside the loop: a unit runs one `sx_element_any`, fixed at compile time. Place r of the results starts r `second` words
    into `dst`."""
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var step = Int(second)
    comptime for k in range(SX_ELLIPK, SX_KERNEL_LIMIT):
        comptime if sx_is_kernel(k) and sx_group(k) == G:
            if Int(which) == k:
                while i < Int(n):
                    sx_element_any[k](plan, i, o0, o1, o2, o3, o4, dst, dst.unsafe_offset(step), dst.unsafe_offset(2 * step), dst.unsafe_offset(3 * step))
                    i += stride


def _device_run_group[G: Int](ctx: DeviceContext, call: SpecialCall, dst0: Int, rest: List[Int], out_word: Int) raises:
    """`_device_run` (core/special_elem_entry.mojo) of a grouped kernel: a fourth and a fifth operand, and up to four results
    one after the other in one buffer. `out_word` is every place's: only a call of one result is given an `out`, and the answers
    of a lent call are all in device memory."""
    var n = call.units
    var plan = _bytes_up(ctx, Int(call.plan.unsafe_ptr()), TAILS_PLAN_WORDS * 8)
    var b0 = operand_up(ctx, call.addresses[0], special_operand_bytes(call, 0), call.lent, 0)
    var b1 = operand_up(ctx, call.addresses[1], special_operand_bytes(call, 1), call.lent, 1)
    var b2 = operand_up(ctx, call.addresses[2], special_operand_bytes(call, 2), call.lent, 2)
    var b3 = operand_up(ctx, call.addresses[3], special_operand_bytes(call, 3), call.lent, 3)
    var b4 = operand_up(ctx, call.addresses[4], special_operand_bytes(call, 4), call.lent, 4)
    var out_bytes = call.count * fn_item_bytes(call.dtype)
    var words = (out_bytes + 7) // 8
    var places = 1
    for p in range(SPECIAL_PLACES):  # driver-loop: over the results' places, four
        if call.widths[p] > 0:
            places = p + call.widths[p]
    var dst = ctx.enqueue_create_buffer[DType.uint8](words * 8 * places)
    var blocks = max(1, min(SPECIAL_MAX_BLOCKS, (n + SPECIAL_TPB - 1) // SPECIAL_TPB))
    ctx.enqueue_function[k_special_group[G]](
        plan.unsafe_ptr().unsafe_bitcast[UInt64](), b0.unsafe_ptr().unsafe_bitcast[UInt64](), b1.unsafe_ptr().unsafe_bitcast[UInt64](),
        b2.unsafe_ptr().unsafe_bitcast[UInt64](), b3.unsafe_ptr().unsafe_bitcast[UInt64](), b4.unsafe_ptr().unsafe_bitcast[UInt64](),
        dst.unsafe_ptr().unsafe_bitcast[UInt64](), Int64(words), Int64(n), Int32(call.kernel), grid_dim=blocks,
        block_dim=SPECIAL_TPB,
    )
    var views = List[DeviceBuffer[DType.uint8]]()
    for p in range(SPECIAL_PLACES):  # driver-loop: over the results' places, four
        if call.widths[p] > 0:
            var nbytes = out_bytes * call.widths[p]
            var view = dst.create_sub_buffer[DType.uint8](p * words * 8, nbytes)
            land_words[DType.uint8](ctx, view, dst0 if p == 0 else rest[p - 1], nbytes, out_word)
            views.append(view^)
    ctx.synchronize()
    # the buffers the launch and the copies read, named past the wait (AGENTS.md part 6)
    _ = len(views)
    _ = dst^
    _ = plan^
    _ = b0^
    _ = b1^
    _ = b2^
    _ = b3^
    _ = b4^
    _ = len(call.plan)


def special_group_run[DEVICE: Bool, FIRST: Int, LAST: Int](call: SpecialCall, dst0: Int, rest: List[Int],
                                                           out_word: Int) raises:
    """The instance of the call's kernel on this column, a kernel of the groups FIRST .. LAST (one compare per kernel, or per
    group of a device, once per call); `rest` the addresses of the second, third and fourth results (0: none)."""
    comptime assert FIRST >= 1 and LAST < SX_GROUPS, "no such groups of the special functions"
    comptime if DEVICE:
        var group = sx_group(call.kernel)
        comptime for g in range(FIRST, LAST + 1):
            if group == g:
                _device_run_group[g](process_ctx[SPECIAL_TABLES_CTX_SLOT](), call, dst0, rest, out_word)
                return
    else:
        comptime for k in range(SX_ELLIPK, SX_KERNEL_LIMIT):
            comptime if sx_is_kernel(k) and sx_group(k) >= FIRST and sx_group(k) <= LAST:
                if call.kernel == k:
                    _host_run_grouped[k](call, dst0, rest)
                    return
    raise Error("RuntimeError: mojolearn.special: unknown operation " + String(call.kernel))

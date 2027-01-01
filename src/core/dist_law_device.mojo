# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DISTRIBUTION OBJECTS' STEPS ON A GPU COLUMN (lane w805, 2026-12-23): the companion `dist_law_device_v1` the route row
names on a GPU library (metricsfn/function_rows_dist_law.mojo). The request is core/dist_law_host.mojo's.

THE DEVICE WORK: the head and the caller's arrays go up once into one buffer, the room; every step is one launch over it in the
order of the list, nothing comes back between two steps, and the answers come down at the end. A cell is one kernel
(`k_law_cell[CELL]`, core/dist_law_cells.mojo's unit, the host loop's), one thread a unit, grid-stride; a base law's method and
summary are the kernels of core/dist_method_loop.mojo (compiled into this library: a search repeats them) and
core/stats_dist_device.mojo (through core/seam_dists.mojo: none stands in a search), by their own launches. The cell
and the law are compile-time parameters chosen once per step.

A kernel takes places of the one buffer as pointers, each formed at its launch from the buffer's own; the buffer is held to the
wait. AN ARRAY THAT LIES ON THE DEVICE (core/lent_operand.mojo) goes into the room device to device, and the answers of such a
call are left there. These functions' process context, the session's queue, under the device-work lock; no state."""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from core.device_work_lock import DeviceWorkHold, device_work_entry
from core.device_write import land_words
from core.dist_law_cells import law_cell, law_cell_known
from core.dist_law_cell_words import DLC_COUNT
from core.dist_law_host import HostInts, HostWords, SummaryLoops
from core.dist_law_words import (
    LawArgs, DLR_ADDRESSES, DLR_ANSWERS, DLR_ARRAYS, DLR_HOME, DLR_INTS, DLR_LENT, DLR_OUT_WORD, DLS_CELL, DLS_REPEAT,
    DLS_SUMMARY, DLS_WORDS,
)
from core.dist_method_loop import launch_dist_family
from core.session_queue import SPECIAL_TABLES_CTX_SLOT
from core.lent_operand import words_up
from core.neural_context import process_ctx
from core.native_call_output import NativeCallOutput
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_call_spans, native_descriptor_report
from core.seam_dists import OBJECT_LOOPS_DRAW
from core.law_all import AllLaws
from core.law_codes import ST_DIST_COUNT, ST_POISSON_BINOM
from core.law_kinds import dist_discrete
from core.stats_dist_words import DK_STRIDE
from core.tails_ops import method_family, TF_COUNT
from core.words_up import TailsP

comptime _TPB = 128
#: the grid's block bound (the kernel strides over the rest)
comptime _MAX_BLOCKS = 65535


def k_law_cell[CELL: Int](w: TailsP, units: Int64, i0: Int64, i1: Int64, i2: Int64, i3: Int64, i4: Int64, i5: Int64,
                          i6: Int64, i7: Int64, i8: Int64, i9: Int64, i10: Int64, i11: Int64, i12: Int64):
    """One unit per thread, grid-stride: `law_cell[CELL]`."""
    var a = LawArgs(Int(i0), Int(i1), Int(i2), Int(i3), Int(i4), Int(i5), Int(i6), Int(i7), Int(i8), Int(i9), Int(i10),
                    Int(i11), Int(i12))
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while i < Int(units):
        law_cell[CELL](i, a, w)
        i += stride


def _launch_cell(ctx: DeviceContext, at: HostInts, w: TailsP) raises:
    var units = at[unsafe_offset=2]
    comptime for c in range(DLC_COUNT):
        comptime if law_cell_known(c):
            if at[unsafe_offset=1] == c:
                ctx.enqueue_function[k_law_cell[c]](
                    w, Int64(units), Int64(at[unsafe_offset=3]), Int64(at[unsafe_offset=4]), Int64(at[unsafe_offset=5]), Int64(at[unsafe_offset=6]), Int64(at[unsafe_offset=7]), Int64(at[unsafe_offset=8]),
                    Int64(at[unsafe_offset=9]), Int64(at[unsafe_offset=10]), Int64(at[unsafe_offset=11]), Int64(at[unsafe_offset=12]), Int64(at[unsafe_offset=13]), Int64(at[unsafe_offset=14]), Int64(at[unsafe_offset=15]),
                    grid_dim=max(1, min(_MAX_BLOCKS, (units + _TPB - 1) // _TPB)), block_dim=_TPB,
                )
                return
    raise Error("RuntimeError: mojolearn.stats distribution objects (device): unknown cell " + String(at[unsafe_offset=1]))


def _launch_law(ctx: DeviceContext, at: HostInts, w: TailsP, mut summaries: SummaryLoops) raises:
    """A base law's method or summary, by its own table's launch."""
    var discrete = dist_discrete(at[unsafe_offset=1])
    var summary = at[unsafe_offset=0] == DLS_SUMMARY
    var plan = w.unsafe_offset(at[unsafe_offset=4])
    var points = w.unsafe_offset(at[unsafe_offset=7])
    var s1 = w.unsafe_offset(at[unsafe_offset=5])
    var s2 = s1.unsafe_offset(at[unsafe_offset=6])
    var s3 = s2.unsafe_offset(at[unsafe_offset=6])
    var loc = w.unsafe_offset(at[unsafe_offset=8]) if summary else s1  # (read by a summary alone: the plan of a method has no operand 3)
    var scale = s3 if discrete else (w.unsafe_offset(at[unsafe_offset=9]) if summary else s1)
    var dst = w.unsafe_offset(at[unsafe_offset=10] if summary else at[unsafe_offset=8])
    if not summary:
        # (lane w828) poisson_binom is no base of a law (core/dist_law_words.mojo `law_parse`): no kernel of it here
        comptime for d in range(ST_DIST_COUNT):
            comptime if d != ST_POISSON_BINOM:
                if at[unsafe_offset=1] == d:
                    comptime for f in range(TF_COUNT):
                        if method_family(at[unsafe_offset=3]) == f:
                            launch_dist_family[AllLaws, d, f, OBJECT_LOOPS_DRAW](
                                ctx, plan, points, s1, s2, loc, scale, s3, dst, at[unsafe_offset=2], at[unsafe_offset=3])
                            return
    else:
        # (lane w822) a summary stands in no search (core/dist_law_run.mojo): the summaries' own compiled kernel, by the law's
        # range; the request on this frame
        var a = Array[Int, 9](uninitialized=True)
        a[0] = Int(Pointer(to=ctx))
        a[1] = Int(plan)
        a[2] = Int(points)
        a[3] = Int(s1)
        a[4] = Int(s2)
        a[5] = Int(loc)
        a[6] = Int(scale)
        a[7] = Int(s3)
        a[8] = Int(dst)
        var output = NativeCallOutput()
        _ = native_descriptor_call_spans(summaries.of[True](at[unsafe_offset=1]), DK_STRIDE * at[unsafe_offset=1] + at[unsafe_offset=3],
                                         Int(a.unsafe_ptr()), 9, Int(at.unsafe_offset(2)), 1, 0, 0, output)
        _ = a  # (read, with the context, through its address: named again past the call)
        _ = ctx
        return
    raise Error("RuntimeError: mojolearn.stats distribution objects (device): unknown law " + String(at[unsafe_offset=1]))


def _steps(ctx: DeviceContext, steps: HostInts, begin: Int, end: Int, w: TailsP, mut summaries: SummaryLoops) raises:
    """The launches of the steps from `begin` up to `end`, a repeat's own as often as it says."""
    var k = begin
    while k < end:  # driver-loop: over one method's steps
        var at = steps.unsafe_offset(k * DLS_WORDS)
        if at[unsafe_offset=0] == DLS_REPEAT:
            for _ in range(at[unsafe_offset=1]):  # driver-loop: over the rounds of a search
                _steps(ctx, steps, k + 1, k + 1 + at[unsafe_offset=2], w, summaries)
            k += at[unsafe_offset=2]
        elif at[unsafe_offset=0] == DLS_CELL:
            _launch_cell(ctx, at, w)
        else:
            _launch_law(ctx, at, w, summaries)
        k += 1


def _run(a: HostInts, q: HostInts) raises:
    var ctx = process_ctx[SPECIAL_TABLES_CTX_SLOT]()  # (the session's queue: core/session_queue.mojo)
    var room = ctx.enqueue_create_buffer[DType.uint64](q[unsafe_offset=1])
    var head = room.create_sub_buffer[DType.uint64](q[unsafe_offset=1] - q[unsafe_offset=0], q[unsafe_offset=0])
    ctx.enqueue_copy(dst_buf=head, src_ptr=HostWords(unsafe_from_address=a[unsafe_offset=0]))
    for k in range(DLR_ARRAYS):  # driver-loop: over the caller's arrays
        if q[unsafe_offset=4 + 2 * k] > 0:
            var part = room.create_sub_buffer[DType.uint64](q[unsafe_offset=3 + 2 * k], q[unsafe_offset=4 + 2 * k])
            if (q[unsafe_offset=DLR_LENT] >> k) & 1 != 0:  # it lies on the device: device to device
                var theirs = words_up[DType.uint64](ctx, a[unsafe_offset=2 + k], q[unsafe_offset=4 + 2 * k], q[unsafe_offset=DLR_LENT], k)
                ctx.enqueue_copy(dst_buf=part, src_buf=theirs)
                _ = theirs^  # a view: the memory is the caller's, alive until the function call returns
            else:
                ctx.enqueue_copy(dst_buf=part, src_ptr=HostWords(unsafe_from_address=a[unsafe_offset=2 + k]))
    var w: TailsP = room.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var summaries = SummaryLoops()
    _steps(ctx, HostInts(unsafe_from_address=a[unsafe_offset=1]), 0, q[unsafe_offset=2], w, summaries)
    for k in range(DLR_ANSWERS):  # driver-loop: over the answers
        var at = 3 + 2 * (DLR_ARRAYS + k)
        if q[unsafe_offset=at + 1] > 0:
            var part = room.create_sub_buffer[DType.uint64](q[unsafe_offset=at], q[unsafe_offset=at + 1])
            var word = q[unsafe_offset=DLR_OUT_WORD]
            word = 0 if (word >> (DLR_HOME + k)) & 1 != 0 else word & ((1 << DLR_HOME) - 1)
            land_words[DType.uint64](ctx, part, a[unsafe_offset=2 + DLR_ARRAYS + k], q[unsafe_offset=at + 1], word)
    ctx.synchronize()
    # the buffer every launch and copy reads, named past the wait (AGENTS.md part 6)
    _ = head^
    _ = room^


def dist_law_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (core/device_work_lock.mojo): held around the body."""
    var hold = DeviceWorkHold(device_work_entry())
    var status = _device_body(aa, na, pp, np, context, sink)
    hold.give()
    return status


def _device_body(aa: Int, na: Int, pp: Int, np: Int, context: Int, sink: NativeDescriptorError) -> Int:
    try:
        if na != DLR_ADDRESSES or np != DLR_INTS or not aa or not pp:
            raise Error("RuntimeError: mojolearn.stats distribution objects (device): the request layout differs")
        _run(HostInts(unsafe_from_address=aa), HostInts(unsafe_from_address=pp))
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1

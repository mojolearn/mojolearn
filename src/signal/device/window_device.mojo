# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A spectral call's window on the device (lane w778): signal/window_units.mojo's units, one thread a point, a run of the
sums or an output position; the host column is signal/host/window_host.mojo. Everything runs in stream order before the
segments and stays on the device but for the answer's axes and istft's NOLA word, whose copies down are enqueued: nothing
here waits (the caller's own window goes up once). The buffers go into `hold`, which the caller names after its wait. No module state."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.d64_words import D64_ONE, D64_ZERO, dmul
from core.device_lent import device_view  # lane w890: axes whose words are the answer's own device memory
from core.device_zero import enqueue_fill
from core.transfer import transfer_upload_ptr
from signal.design_words import DW
from signal.device.design_device import design_window_into
from signal.window_units import (
    AxisAsk, WindowPtr, axis_unit, istft_norm, window_scale, window_word, wsum_runs, wsum_unit, wsum_words,
)

comptime _TPB = 256
comptime _F32 = MutPointer[Float32, MutAnyOrigin]
comptime _I64 = MutPointer[Int64, MutAnyOrigin]


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _grid(total: Int) -> Int:
    return max((total + _TPB - 1) // _TPB, 1)


def window_sum_kernel[POINTS: Bool](n: Int32, runs: Int32, src: DW, dst: DW):
    var r = _tid()
    if r < Int(runs):
        wsum_unit[POINTS](r, Int(n), src, dst)


def window_pair_kernel(n: Int32, runs: Int32, sums: DW, src: Int32, dst: Int32):
    """A level above the first: its pairs and the ones below are two parts of one buffer."""
    var r = _tid()
    if r < Int(runs):
        wsum_unit[False](r, Int(n), sums.unsafe_offset(Int(src)), sums.unsafe_offset(Int(dst)))


def window_scale_kernel(form: Int32, fs: UInt64, sums: DW, at: Int32, scale: DW, narrow: _F32):
    """One thread: the scale as float64 and rounded once."""
    if _tid() == 0:
        var v = window_scale(Int(form), sums[unsafe_offset=Int(at)], sums[unsafe_offset=Int(at) + 1], fs)
        scale[unsafe_offset=0] = v
        narrow[unsafe_offset=0] = window_word(v)


def window_word_kernel[SCALED: Bool](n: Int32, win: DW, scale: DW, dst: _F32):
    """The window as the segment units read it; SCALED: times the scale (istft)."""
    var i = _tid()
    if i < Int(n):
        comptime if SCALED:
            dst[unsafe_offset=i] = window_word(dmul(win[unsafe_offset=i], scale[unsafe_offset=0]))
        else:
            dst[unsafe_offset=i] = window_word(win[unsafe_offset=i])


def istft_norm_kernel(n_out: Int32, win: DW, nperseg: Int32, nseg: Int32, step: Int32, crop: Int32, norm: _F32,
                      nola: _I64):
    """Output position j. Every position that fails SciPy's NOLA test stores the same word, 1."""
    var j = _tid()
    if j < Int(n_out):
        var sum = istft_norm(j, win, Int(nperseg), Int(nseg), Int(step), Int(crop))
        if sum == D64_ZERO:
            nola[unsafe_offset=0] = 1
            sum = D64_ONE
        norm[unsafe_offset=j] = window_word(sum)


def axis_kernel(count: Int32, wrap: Int32, period: Int32, step: Int32, first: UInt64, times: UInt64, over: UInt64,
                less: UInt64, dst: DW):
    var i = _tid()
    if i < Int(count):
        dst[unsafe_offset=i] = axis_unit(i, Int(wrap), Int(period), Int(step), first, times, over, less)


def axis_device(ctx: DeviceContext, ask: AxisAsk, there: Bool, mut hold: List[DeviceBuffer[DType.uint64]]) raises:
    """One axis of the answer (signal/window_units.mojo, THE AXES): one launch, copied down in stream order; the caller's
    words are filled at its wait. `there` (lane w890): they are device memory, which the launch writes itself (`axis_unit`
    answers the one NaN word, so there is nothing to publish)."""
    if ask.count == 0:
        return
    if there:
        var words = device_view[DType.uint64](ctx, Int(ask.at), ask.count)
        ctx.enqueue_function[axis_kernel](
            Int32(ask.count), Int32(ask.wrap), Int32(ask.period), Int32(ask.step), ask.first, ask.times, ask.over,
            ask.less, words.unsafe_ptr(), grid_dim=_grid(ask.count), block_dim=_TPB,
        )
        hold.append(words^)
        return
    var made = ctx.enqueue_create_buffer[DType.uint64](ask.count)
    ctx.enqueue_function[axis_kernel](
        Int32(ask.count), Int32(ask.wrap), Int32(ask.period), Int32(ask.step), ask.first, ask.times, ask.over, ask.less,
        made.unsafe_ptr(), grid_dim=_grid(ask.count), block_dim=_TPB,
    )
    ctx.enqueue_copy(dst_ptr=ask.at, src_buf=made)
    hold.append(made^)


def window_device[SCALED: Bool](
    ctx: DeviceContext, rq: WindowPtr, n: Int, mut words: DeviceBuffer[DType.float32],
    mut narrow: DeviceBuffer[DType.float32], mut hold: List[DeviceBuffer[DType.uint64]],
) raises -> DW:
    """The window's n float32 words into `words` (SCALED: times the scale), the scale into `narrow`'s one word and the
    request's axes to the caller. Returns the float64 points on the device (held in `hold`), for `istft_norm_device`."""
    if rq[].given_count != 0:
        hold.append(transfer_upload_ptr[DType.uint64](ctx, rq[].given, n, n))
    else:
        var made = ctx.enqueue_create_buffer[DType.uint64](n)
        var spare = ctx.enqueue_create_buffer[DType.uint64](1)
        design_window_into(ctx, rq[].code, rq[].p0, rq[].p1, rq[].count, rq[].center_none, n, rq[].sym, made, spare, hold)
        hold.append(spare^)
        hold.append(made^)
    var win: DW = hold[len(hold) - 1].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var sums = ctx.enqueue_create_buffer[DType.uint64](wsum_words(n))
    var scale = ctx.enqueue_create_buffer[DType.uint64](1)
    var runs = wsum_runs(n)
    ctx.enqueue_function[window_sum_kernel[True]](
        Int32(n), Int32(runs), win, sums.unsafe_ptr(), grid_dim=_grid(runs), block_dim=_TPB,
    )
    var at = 0
    while runs > 1:  # driver-loop: over the levels of the tree
        var below = runs
        runs = wsum_runs(runs)
        ctx.enqueue_function[window_pair_kernel](
            Int32(below), Int32(runs), sums.unsafe_ptr(), Int32(at), Int32(at + 2 * below), grid_dim=_grid(runs),
            block_dim=_TPB,
        )
        at += 2 * below
    ctx.enqueue_function[window_scale_kernel](
        Int32(rq[].scale), rq[].fs, sums.unsafe_ptr(), Int32(at), scale.unsafe_ptr(), narrow.unsafe_ptr(), grid_dim=1,
        block_dim=1,
    )
    ctx.enqueue_function[window_word_kernel[SCALED]](
        Int32(n), win, scale.unsafe_ptr(), words.unsafe_ptr(), grid_dim=_grid(n), block_dim=_TPB,
    )
    hold.append(sums^)
    hold.append(scale^)
    axis_device(ctx, rq[].axis0, rq[].axes_there, hold)
    axis_device(ctx, rq[].axis1, rq[].axes_there, hold)
    return win


def istft_norm_device(ctx: DeviceContext, win: DW, nperseg: Int, nseg: Int, step: Int, crop: Int, n_out: Int,
                      mut norm: DeviceBuffer[DType.float32], mut nola: DeviceBuffer[DType.int64]) raises:
    """The overlap-add norm into `norm`; `nola`'s one word 1 when a position fails SciPy's NOLA test."""
    enqueue_fill[DType.int64](ctx, nola, Int64(0))
    ctx.enqueue_function[istft_norm_kernel](
        Int32(n_out), win, Int32(nperseg), Int32(nseg), Int32(step), Int32(crop), norm.unsafe_ptr(),
        nola.unsafe_ptr(), grid_dim=_grid(n_out), block_dim=_TPB,
    )

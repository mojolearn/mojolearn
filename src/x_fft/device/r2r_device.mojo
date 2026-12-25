# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The cosine, sine and Hankel transforms on the GPU (lane w752, 2026-12-23): one upload, then per axis one launch
before the pass, the family's own pass (`fft_device_pass`) and one launch after it, one download. One thread writes one
element through x_fft/r2r_body.mojo, the host column's functions, so both columns answer the same words. A Hankel
transform's coefficients and biases are one table each, a launch of their own, read by every line.

CARE: once per call; the kind is a compile-time parameter of a kernel, chosen once per launch. The loop over the axes is
the driver loop; nothing waits inside it: every buffer is held until the one download's wait. An array lent where it lies
on the device is neither uploaded nor its answer downloaded (lane w880: `resident`). No state of its own (the
context, the table store and the download pool are x_fft/device/fft_device.mojo's)."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.d64_words import D64
from signal.design_words import DW, cw_get, cw_set
from x_fft.device.fft_device import (
    FFT_TPB, _grid, fft_answer_done, fft_answer_words, fft_device_pass, fft_input_words, fft_program_ctx,
)
from x_fft.fft_body import FftPtr
from x_fft.fft_plan import FftPass
from x_fft.r2r_body import (
    hankel_bias, hankel_coefficient, hankel_finish, hankel_multiply, hankel_start, r2r_after, r2r_before,
)
from x_fft.r2r_plan import HankelProgram, R2rLines, R2rProgram


@always_inline
def _gid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _at(buf: DeviceBuffer[DType.float32]) -> FftPtr:
    return buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


def r2r_before_kernel[KIND: Int, SINE: Bool](src: FftPtr, dst: FftPtr, source: Int64, inner: Int64, src_len: Int64,
                                             n: Int64, ortho: Int32, total: Int64):
    var e = _gid()
    if e < Int(total):
        var r = e // Int(inner)
        var o = r // Int(source)
        r2r_before[KIND, SINE](src, dst, o, r - o * Int(source), e - r * Int(inner), Int(src_len), Int(n), Int(inner),
                               ortho != 0)


def r2r_after_kernel[KIND: Int, SINE: Bool](src: FftPtr, dst: FftPtr, inner: Int64, n: Int64, scale: UInt64,
                                            ortho: Int32, total: Int64):
    var e = _gid()
    if e < Int(total):
        var r = e // Int(inner)
        var o = r // Int(n)
        r2r_after[KIND, SINE](src, dst, o, r - o * Int(n), e - r * Int(inner), Int(n), Int(inner), scale, ortho != 0)


def _axis[KIND: Int, SINE: Bool](ctx: DeviceContext, src: FftPtr, dst: FftPtr, g: R2rLines, scale: D64, ortho: Bool,
                                 mut hold: List[DeviceBuffer[DType.float32]]) raises:
    """One axis: before, the pass, after. Its work buffers go into `hold`."""
    comptime complex_in = KIND >= 3
    comptime real_out = KIND == 3
    var given = ctx.enqueue_create_buffer[DType.float32](g.before() * (2 if complex_in else 1))
    var made = ctx.enqueue_create_buffer[DType.float32](g.spectrum() * (1 if real_out else 2))
    var flag = Int32(1 if ortho else 0)
    ctx.enqueue_function[r2r_before_kernel[KIND, SINE]](
        src, _at(given), Int64(g.source), Int64(g.inner), Int64(g.src_len), Int64(g.n), flag, Int64(g.before()),
        grid_dim=(_grid(g.before()), 1, 1), block_dim=(FFT_TPB, 1, 1),
    )
    fft_device_pass(ctx, _at(given), not complex_in, g.extents(),
                    FftPass(1, g.length, g.keep, real_out, real_out, Float32(1), False), False, False, real_out,
                    _at(made), hold)
    ctx.enqueue_function[r2r_after_kernel[KIND, SINE]](
        _at(made), dst, Int64(g.inner), Int64(g.n), scale, flag, Int64(g.after()),
        grid_dim=(_grid(g.after()), 1, 1), block_dim=(FFT_TPB, 1, 1),
    )
    hold.append(given^)
    hold.append(made^)


def _axis_of[SINE: Bool](ctx: DeviceContext, kind: Int, src: FftPtr, dst: FftPtr, g: R2rLines, scale: D64, ortho: Bool,
                         mut hold: List[DeviceBuffer[DType.float32]]) raises:
    if kind == 1:
        _axis[1, SINE](ctx, src, dst, g, scale, ortho, hold)
    elif kind == 2:
        _axis[2, SINE](ctx, src, dst, g, scale, ortho, hold)
    elif kind == 3:
        _axis[3, SINE](ctx, src, dst, g, scale, ortho, hold)
    else:
        _axis[4, SINE](ctx, src, dst, g, scale, ortho, hold)


def r2r_run_device(p: R2rProgram) raises:
    var ctx = fft_program_ctx(p.resident)
    var dims = p.dims.copy()
    var count = 1
    for i in range(len(dims)):  # driver-loop: over the array's axes
        count *= dims[i]
    var cur = fft_input_words(ctx, p.in_addr, p.resident, count)
    var hold = List[DeviceBuffer[DType.float32]]()
    for i in range(len(p.passes)):  # driver-loop: over the transformed axes
        var one = p.passes[i]
        var g = R2rLines(dims, one, p.kind, p.sine)
        count = g.after()
        var dst = fft_answer_words(ctx, p.out_addr, p.resident and i == len(p.passes) - 1, count)
        if p.sine:
            _axis_of[True](ctx, p.kind, _at(cur), _at(dst), g, one.scale, p.ortho, hold)
        else:
            _axis_of[False](ctx, p.kind, _at(cur), _at(dst), g, one.scale, p.ortho, hold)
        dims[one.axis] = one.n
        hold.append(cur^)  # this axis's input, read by its queued launches
        cur = dst^
    if len(p.passes) == 0:  # (lane w880) a lent array transformed over no axis: its words as they are
        var same = fft_answer_words(ctx, p.out_addr, p.resident, count)
        ctx.enqueue_copy(dst_buf=same, src_buf=cur)
        hold.append(cur^)
        cur = same^
    fft_answer_done(ctx, cur, p.out_addr, p.resident, count)  # waits inside
    _ = hold^
    _ = cur^


def hankel_bias_kernel(weights: DW, n: Int64, rate: UInt64, shift: UInt64):
    var j = _gid()
    if j < Int(n):
        weights.unsafe_store(j, hankel_bias(j, Int(n), rate, shift))


def hankel_start_kernel(src: FftPtr, dst: FftPtr, weights: DW, n: Int64, total: Int64):
    var e = _gid()
    if e < Int(total):
        hankel_start(src, dst, e, Int(n), weights)


def hankel_coefficient_kernel(table: DW, n: Int64, dln: UInt64, xp: UInt64, xm: UInt64, log_step: UInt64,
                              log_scale: UInt64, first: UInt64):
    var m = _gid()
    if m < Int(n) // 2 + 1:
        cw_set(table, m, hankel_coefficient(m, Int(n), dln, xp, xm, log_step, log_scale, first))


def hankel_multiply_kernel(spectrum: FftPtr, dst: FftPtr, table: DW, half: Int64, inverse: Int32, total: Int64):
    var e = _gid()
    if e < Int(total):
        hankel_multiply(spectrum, dst, e, cw_get(table, e % Int(half)), inverse != 0)


def hankel_finish_kernel(back: FftPtr, dst: FftPtr, weights: DW, n: Int64, biased: Int32, total: Int64):
    var e = _gid()
    if e < Int(total):
        hankel_finish(back, dst, e, Int(n), biased != 0, weights)


def _weights(ctx: DeviceContext, n: Int, biased: Bool, rate: D64, shift: D64) raises -> DeviceBuffer[DType.uint64]:
    """The bias of each place of a line, queued (not biased: one word nobody reads)."""
    var made = ctx.enqueue_create_buffer[DType.uint64](n if biased else 1)
    if biased:
        ctx.enqueue_function[hankel_bias_kernel](
            made.unsafe_ptr(), Int64(n), rate, shift, grid_dim=(_grid(n), 1, 1), block_dim=(FFT_TPB, 1, 1))
    return made^


def hankel_run_device(p: HankelProgram) raises:
    var ctx = fft_program_ctx(p.resident)
    var n = p.n
    var half = n // 2 + 1
    var total = p.lines * n
    var hold = List[DeviceBuffer[DType.float32]]()
    var cur = fft_input_words(ctx, p.in_addr, p.resident, total)
    var before = _weights(ctx, n, p.biased, p.in_rate, p.in_shift)
    var after = _weights(ctx, n, p.biased, p.out_rate, p.out_shift)
    if p.biased:
        var given = ctx.enqueue_create_buffer[DType.float32](total)
        ctx.enqueue_function[hankel_start_kernel](
            _at(cur), _at(given), before.unsafe_ptr(), Int64(n), Int64(total),
            grid_dim=(_grid(total), 1, 1), block_dim=(FFT_TPB, 1, 1),
        )
        hold.append(cur^)
        cur = given^
    var spectrum = ctx.enqueue_create_buffer[DType.float32](2 * p.lines * half)
    var turned = ctx.enqueue_create_buffer[DType.float32](2 * p.lines * half)
    var back = ctx.enqueue_create_buffer[DType.float32](total)
    var answer = fft_answer_words(ctx, p.out_addr, p.resident, total)
    var dims: List[Int] = [p.lines, n]
    fft_device_pass(ctx, _at(cur), True, dims, FftPass(1, n, half, False, False, Float32(1), False), False, False, False,
                    _at(spectrum), hold)
    var table = ctx.enqueue_create_buffer[DType.uint64](2 * half)
    ctx.enqueue_function[hankel_coefficient_kernel](
        table.unsafe_ptr(), Int64(n), p.dln, p.xp, p.xm, p.log_step, p.log_scale, p.first,
        grid_dim=(_grid(half), 1, 1), block_dim=(FFT_TPB, 1, 1),
    )
    ctx.enqueue_function[hankel_multiply_kernel](
        _at(spectrum), _at(turned), table.unsafe_ptr(), Int64(half), Int32(1 if p.inverse else 0), Int64(p.lines * half),
        grid_dim=(_grid(p.lines * half), 1, 1), block_dim=(FFT_TPB, 1, 1),
    )
    var spectral: List[Int] = [p.lines, half]
    fft_device_pass(ctx, _at(turned), False, spectral,
                    FftPass(1, n, n, True, True, Float32(Float64(1) / Float64(n)), n != 1), False, False, True, _at(back),
                    hold)
    ctx.enqueue_function[hankel_finish_kernel](
        _at(back), _at(answer), after.unsafe_ptr(), Int64(n), Int32(1 if p.biased else 0), Int64(total),
        grid_dim=(_grid(total), 1, 1), block_dim=(FFT_TPB, 1, 1),
    )
    fft_answer_done(ctx, answer, p.out_addr, p.resident, total)  # waits inside
    _ = hold^
    _ = cur^
    _ = spectrum^
    _ = turned^
    _ = before^
    _ = after^
    _ = table^
    _ = back^
    _ = answer^

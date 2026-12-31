# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""scipy.fftpack's own transforms and operators on the GPU: one upload, the family's own passes (`fft_device_pass`) with one launch
between or beside them, one download. One thread writes one element through x_fft/fftpack_body.mojo, the host column's functions, so
both columns answer the same words. An operator's factors are one table, a launch of its own, read by every line.

Once per call; the operation is a compile-time parameter of the table's kernel, chosen once per launch. Nothing waits before the one
download's wait: every buffer is held until it. An array lent where it lies on the device is neither uploaded nor its answer
downloaded (`resident`). No state of its own (the context, the table store and the download pool are x_fft/device/fft_device.mojo's)."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.d64_words import D64, D64_NAN, D64_ZERO, dabs, dfrom_f32, dfrom_int, dmul
from core.launch_words import launch_tid as _gid
from signal.design_words import DW, cw_get, cw_set
from x_fft.device.fft_device import (
    FFT_TPB, _grid, fft_answer_done, fft_answer_words, fft_device_pass, fft_input_words, fft_program_ctx,
)
from x_fft.fft_body import FftPtr
from x_fft.fft_plan import FftPass
from x_fft.fftpack_body import (
    PACK_CC, PACK_CONVOLVE, PACK_CS, PACK_DIFF, PACK_FREQ, PACK_HILBERT, PACK_IHILBERT, PACK_IRFFT, PACK_ITILBERT, PACK_RFFT, PACK_SC,
    PACK_SHIFT, PACK_SS, PACK_TILBERT, PackProgram, convolve_point, pack_factor, pack_frequency, pack_point, unpack_point,
)
from x_fft.r2r_body import hankel_multiply


@always_inline
def _at(buf: DeviceBuffer[DType.float32]) -> FftPtr:
    return buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


def pack_kernel(src: FftPtr, dst: FftPtr, n: Int64, inner: Int64, total: Int64):
    var e = _gid()
    if e < Int(total):
        pack_point(src, dst, e, Int(n), Int(inner))


def unpack_kernel(src: FftPtr, dst: FftPtr, src_len: Int64, n: Int64, inner: Int64, total: Int64):
    var e = _gid()
    if e < Int(total):
        unpack_point(src, dst, e, Int(src_len), Int(n), Int(inner))


def pack_frequency_kernel(dst: FftPtr, n: Int64, length: UInt64):
    var k = _gid()
    if k < Int(n):
        pack_frequency(dst, k, length)


def pack_frequency_there_kernel(d: FftPtr, dst: FftPtr, n: Int64):
    """`pack_frequency_kernel` of a d that lies on the device; NaN for a d of 0."""
    var k = _gid()
    if k < Int(n):
        var wide = dfrom_f32(d.unsafe_load(0))
        pack_frequency(dst, k, D64_NAN if dabs(wide) == D64_ZERO else dmul(wide, dfrom_int(Int(n))))


def pack_factor_kernel[OP: Int](table: DW, n: Int64, order: Int64, a: UInt64, b: UInt64):
    var m = _gid()
    if m < Int(n) // 2 + 1:
        cw_set(table, m, pack_factor[OP](m, Int(n), Int(order), a, b))


def pack_multiply_kernel(spectrum: FftPtr, dst: FftPtr, table: DW, half: Int64, inner: Int64, total: Int64):
    var e = _gid()
    if e < Int(total):
        hankel_multiply(spectrum, dst, e, cw_get(table, e // Int(inner) % Int(half)), False)


def convolve_kernel(spectrum: FftPtr, dst: FftPtr, plain: FftPtr, turned: FftPtr, forms: Int64, n: Int64, total: Int64):
    var e = _gid()
    if e < Int(total):
        convolve_point(spectrum, dst, plain, turned, Int(forms), e, Int(n))


def _factors[OP: Int](ctx: DeviceContext, p: PackProgram) raises -> DeviceBuffer[DType.uint64]:
    """The factor of every frequency, queued."""
    var half = p.half()
    var table = ctx.enqueue_create_buffer[DType.uint64](2 * half)
    ctx.enqueue_function[pack_factor_kernel[OP]](
        table.unsafe_ptr(), Int64(p.n), Int64(p.order), p.a, p.b, grid_dim=(_grid(half), 1, 1), block_dim=(FFT_TPB, 1, 1))
    return table^


def _factors_of(ctx: DeviceContext, p: PackProgram) raises -> DeviceBuffer[DType.uint64]:
    if p.operation == PACK_DIFF:
        return _factors[PACK_DIFF](ctx, p)
    if p.operation == PACK_TILBERT:
        return _factors[PACK_TILBERT](ctx, p)
    if p.operation == PACK_ITILBERT:
        return _factors[PACK_ITILBERT](ctx, p)
    if p.operation == PACK_HILBERT:
        return _factors[PACK_HILBERT](ctx, p)
    if p.operation == PACK_IHILBERT:
        return _factors[PACK_IHILBERT](ctx, p)
    if p.operation == PACK_CS:
        return _factors[PACK_CS](ctx, p)
    if p.operation == PACK_SC:
        return _factors[PACK_SC](ctx, p)
    if p.operation == PACK_SS:
        return _factors[PACK_SS](ctx, p)
    if p.operation == PACK_CC:
        return _factors[PACK_CC](ctx, p)
    return _factors[PACK_SHIFT](ctx, p)


def _forward(ctx: DeviceContext, p: PackProgram, src: FftPtr, dst: FftPtr, mut hold: List[DeviceBuffer[DType.float32]]) raises:
    """The half spectra of the lines."""
    var dims: List[Int] = [p.outer, p.src_len, p.inner]
    fft_device_pass(ctx, src, True, dims, FftPass(1, p.n, p.half(), False, False, Float32(1), False), False, False, False, dst, hold)


def _back(ctx: DeviceContext, p: PackProgram, src: FftPtr, dst: FftPtr, mut hold: List[DeviceBuffer[DType.float32]]) raises:
    """The real lines of half spectra, times the program's scale."""
    var dims: List[Int] = [p.outer, p.half(), p.inner]
    var scale = p.scale()
    fft_device_pass(ctx, src, False, dims, FftPass(1, p.n, p.n, True, True, scale, scale != Float32(1)), False, False, True, dst, hold)


def pack_run_device(p: PackProgram) raises:
    var ctx = fft_program_ctx()
    var total = p.answer()
    var answer = fft_answer_words(ctx, p.out_addr, p.resident, total)
    if p.operation == PACK_FREQ:
        if p.in_addr != 0:
            var d = fft_input_words(ctx, p.in_addr, True, 1)
            ctx.enqueue_function[pack_frequency_there_kernel](
                _at(d), _at(answer), Int64(p.n), grid_dim=(_grid(p.n), 1, 1), block_dim=(FFT_TPB, 1, 1))
            _ = d^  # a view: the session owns the word the launch reads
        else:
            ctx.enqueue_function[pack_frequency_kernel](
                _at(answer), Int64(p.n), p.a, grid_dim=(_grid(p.n), 1, 1), block_dim=(FFT_TPB, 1, 1))
        fft_answer_done(ctx, answer, p.out_addr, p.resident, total)  # waits inside
        _ = answer^
        return
    var hold = List[DeviceBuffer[DType.float32]]()
    var given = fft_input_words(ctx, p.in_addr, p.resident, p.given())
    var count = p.spectrum()
    var spectrum = ctx.enqueue_create_buffer[DType.float32](2 * count)
    if p.operation == PACK_IRFFT:
        ctx.enqueue_function[unpack_kernel](
            _at(given), _at(spectrum), Int64(p.src_len), Int64(p.n), Int64(p.inner), Int64(count),
            grid_dim=(_grid(count), 1, 1), block_dim=(FFT_TPB, 1, 1))
        _back(ctx, p, _at(spectrum), _at(answer), hold)
    elif p.operation == PACK_RFFT:
        _forward(ctx, p, _at(given), _at(spectrum), hold)
        ctx.enqueue_function[pack_kernel](
            _at(spectrum), _at(answer), Int64(p.n), Int64(p.inner), Int64(total),
            grid_dim=(_grid(total), 1, 1), block_dim=(FFT_TPB, 1, 1))
    elif p.operation >= PACK_CONVOLVE:
        _forward(ctx, p, _at(given), _at(spectrum), hold)
        # (weights that are not given stand for the others: `forms` says which are read)
        var has_plain = p.plain != 0
        var has_turned = p.turned != 0
        var plain = fft_input_words(ctx, p.plain if has_plain else p.turned, p.plain_resident if has_plain else p.turned_resident, p.n)
        var other = plain.copy()
        if has_plain and has_turned:
            other = fft_input_words(ctx, p.turned, p.turned_resident, p.n)
        var turned = ctx.enqueue_create_buffer[DType.float32](2 * count)
        ctx.enqueue_function[convolve_kernel](
            _at(spectrum), _at(turned), _at(plain), _at(other), Int64(p.forms()), Int64(p.n), Int64(count),
            grid_dim=(_grid(count), 1, 1), block_dim=(FFT_TPB, 1, 1))
        _back(ctx, p, _at(turned), _at(answer), hold)
        fft_answer_done(ctx, answer, p.out_addr, p.resident, total)  # waits inside
        _ = plain^
        _ = other^
        _ = turned^
        _ = hold^
        _ = spectrum^
        _ = given^
        _ = answer^
        return
    else:
        _forward(ctx, p, _at(given), _at(spectrum), hold)
        var table = _factors_of(ctx, p)
        var turned = ctx.enqueue_create_buffer[DType.float32](2 * count)
        ctx.enqueue_function[pack_multiply_kernel](
            _at(spectrum), _at(turned), table.unsafe_ptr(), Int64(p.half()), Int64(p.inner), Int64(count),
            grid_dim=(_grid(count), 1, 1), block_dim=(FFT_TPB, 1, 1))
        _back(ctx, p, _at(turned), _at(answer), hold)
        fft_answer_done(ctx, answer, p.out_addr, p.resident, total)  # waits inside
        _ = table^
        _ = turned^
        _ = hold^
        _ = spectrum^
        _ = given^
        _ = answer^
        return
    fft_answer_done(ctx, answer, p.out_addr, p.resident, total)  # waits inside
    _ = hold^
    _ = spectrum^
    _ = given^
    _ = answer^

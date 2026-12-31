# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""scipy.fftpack's own transforms and operators on the host column: the steps of x_fft/device/fftpack_device.mojo with every launch a
split over the host's cores in the family's fixed chunks, each element made by the same function of x_fft/fftpack_body.mojo, so both
columns answer the same words. The passes are `fft_host_pass`. Once per call; the operation is a compile-time parameter of the table's
split, chosen before it. No state."""
from core.host_parallel import host_parallelize
from core.hostptr import f32_ptr
from signal.design import words_dw
from signal.design_words import cw_get, cw_set
from x_fft.fft_body import FftPtr
from x_fft.fft_plan import FFT_HOST_CHUNK, FftPass, fft_chunks
from x_fft.fftpack_body import (
    PACK_CC, PACK_CONVOLVE, PACK_CS, PACK_DIFF, PACK_FREQ, PACK_HILBERT, PACK_IHILBERT, PACK_IRFFT, PACK_ITILBERT, PACK_RFFT, PACK_SC,
    PACK_SHIFT, PACK_SS, PACK_TILBERT, PackProgram, convolve_point, pack_factor, pack_frequency, pack_point, unpack_point,
)
from x_fft.host.fft_host import fft_host_pass
from x_fft.r2r_body import hankel_multiply


def _at(mut words: List[Float32]) -> FftPtr:
    return words.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


def _factors[OP: Int](p: PackProgram) -> List[UInt64]:
    """The factor of every frequency, two words each."""
    var half = p.half()
    var made = List[UInt64](length=2 * half, fill=UInt64(0))
    var table = words_dw(made)
    var n = p.n
    var order = p.order
    var a = p.a
    var b = p.b

    def task(c: Int) {imm table, imm half, imm n, imm order, imm a, imm b}:
        for m in range(c * FFT_HOST_CHUNK, min(half, (c + 1) * FFT_HOST_CHUNK)):  # the task's frequencies
            cw_set(table, m, pack_factor[OP](m, n, order, a, b))

    host_parallelize(task, fft_chunks(half), 128 * half)
    return made^


def _factors_of(p: PackProgram) -> List[UInt64]:
    if p.operation == PACK_DIFF:
        return _factors[PACK_DIFF](p)
    if p.operation == PACK_TILBERT:
        return _factors[PACK_TILBERT](p)
    if p.operation == PACK_ITILBERT:
        return _factors[PACK_ITILBERT](p)
    if p.operation == PACK_HILBERT:
        return _factors[PACK_HILBERT](p)
    if p.operation == PACK_IHILBERT:
        return _factors[PACK_IHILBERT](p)
    if p.operation == PACK_CS:
        return _factors[PACK_CS](p)
    if p.operation == PACK_SC:
        return _factors[PACK_SC](p)
    if p.operation == PACK_SS:
        return _factors[PACK_SS](p)
    if p.operation == PACK_CC:
        return _factors[PACK_CC](p)
    return _factors[PACK_SHIFT](p)


def _forward(p: PackProgram, src: FftPtr, dst: FftPtr) raises:
    """The half spectra of the lines."""
    var dims: List[Int] = [p.outer, p.src_len, p.inner]
    fft_host_pass(src, True, dims, FftPass(1, p.n, p.half(), False, False, Float32(1), False), False, False, False, dst)


def _back(p: PackProgram, src: FftPtr, dst: FftPtr) raises:
    """The real lines of half spectra, times the program's scale."""
    var dims: List[Int] = [p.outer, p.half(), p.inner]
    var scale = p.scale()
    fft_host_pass(src, False, dims, FftPass(1, p.n, p.n, True, True, scale, scale != Float32(1)), False, False, True, dst)


def pack_run_host(p: PackProgram) raises:
    var dst: FftPtr = f32_ptr(p.out_addr).unsafe_origin_cast[MutAnyOrigin]()
    var n = p.n
    if p.operation == PACK_FREQ:
        var length = p.a

        def places(c: Int) {imm dst, imm n, imm length}:
            for k in range(c * FFT_HOST_CHUNK, min(n, (c + 1) * FFT_HOST_CHUNK)):  # the task's places
                pack_frequency(dst, k, length)

        host_parallelize(places, fft_chunks(n), 8 * n)
        return
    var src: FftPtr = f32_ptr(p.in_addr).unsafe_origin_cast[MutAnyOrigin]()
    var inner = p.inner
    var half = p.half()
    var count = p.spectrum()
    var spectrum = List[Float32](unsafe_uninit_length=2 * count)
    var sp = _at(spectrum)
    if p.operation == PACK_IRFFT:
        var src_len = p.src_len

        def unpack(c: Int) {imm src, imm sp, imm src_len, imm n, imm inner, imm count}:
            for e in range(c * FFT_HOST_CHUNK, min(count, (c + 1) * FFT_HOST_CHUNK)):  # the task's elements
                unpack_point(src, sp, e, src_len, n, inner)

        host_parallelize(unpack, fft_chunks(count), 8 * count)
        _back(p, sp, dst)
        _ = len(spectrum)  # read by the pass above
        return
    _forward(p, src, sp)
    if p.operation == PACK_RFFT:
        var total = p.answer()

        def pack(c: Int) {imm sp, imm dst, imm n, imm inner, imm total}:
            for e in range(c * FFT_HOST_CHUNK, min(total, (c + 1) * FFT_HOST_CHUNK)):  # the task's elements
                pack_point(sp, dst, e, n, inner)

        host_parallelize(pack, fft_chunks(total), 8 * total)
        _ = len(spectrum)  # read by the split above
        return
    var turned = List[Float32](unsafe_uninit_length=2 * count)
    var tp = _at(turned)
    if p.operation >= PACK_CONVOLVE:
        var forms = p.forms()
        var plain: FftPtr = f32_ptr(p.plain if p.plain != 0 else p.turned).unsafe_origin_cast[MutAnyOrigin]()
        var other: FftPtr = f32_ptr(p.turned if p.turned != 0 else p.plain).unsafe_origin_cast[MutAnyOrigin]()

        def weigh(c: Int) {imm sp, imm tp, imm plain, imm other, imm forms, imm n, imm count}:
            for e in range(c * FFT_HOST_CHUNK, min(count, (c + 1) * FFT_HOST_CHUNK)):  # the task's elements
                convolve_point(sp, tp, plain, other, forms, e, n)

        host_parallelize(weigh, fft_chunks(count), 32 * count)
        _ = len(spectrum)  # read by the split above
        _back(p, tp, dst)
        _ = len(turned)  # read by the pass above
        return
    var factors = _factors_of(p)
    var table = words_dw(factors)

    def multiply(c: Int) {imm sp, imm tp, imm table, imm half, imm inner, imm count}:
        for e in range(c * FFT_HOST_CHUNK, min(count, (c + 1) * FFT_HOST_CHUNK)):  # the task's elements
            hankel_multiply(sp, tp, e, cw_get(table, e // inner % half), False)

    host_parallelize(multiply, fft_chunks(count), 32 * count)
    _ = len(spectrum)  # read by the split above
    _ = len(factors)
    _back(p, tp, dst)
    _ = len(turned)  # read by the pass above

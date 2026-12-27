# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The cosine, sine and Hankel transforms on the host column (lane w752, 2026-12-23): the sequence of
x_fft/device/r2r_device.mojo with every launch a split over the host's cores in the family's fixed chunks, each element
made by the same function of x_fft/r2r_body.mojo, so both columns answer the same words. The pass is `fft_host_pass`.

CARE: once per call; the kind is a compile-time parameter of each split, chosen before it. No state."""
from core.host_parallel import host_parallelize
from core.hostptr import f32_ptr
from core.d64_words import D64
from signal.design import words_dw
from x_fft.fft_body import FftPtr
from x_fft.fft_plan import FFT_HOST_CHUNK, FftPass, fft_chunks
from x_fft.host.fft_host import fft_host_pass
from x_fft.r2r_body import (
    hankel_bias, hankel_coefficient, hankel_finish, hankel_multiply, hankel_start, r2r_after, r2r_before,
)
from x_fft.r2r_plan import HankelProgram, R2rLines, R2rProgram


def _at(mut words: List[Float32]) -> FftPtr:
    return words.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


def _before[KIND: Int, SINE: Bool](src: FftPtr, dst: FftPtr, g: R2rLines, ortho: Bool):
    var total = g.before()
    var source = g.source
    var inner = g.inner
    var src_len = g.src_len
    var n = g.n

    def task(c: Int) {imm src, imm dst, imm source, imm inner, imm src_len, imm n, imm ortho, imm total}:
        for e in range(c * FFT_HOST_CHUNK, min(total, (c + 1) * FFT_HOST_CHUNK)):  # the task's elements
            var r = e // inner
            var o = r // source
            r2r_before[KIND, SINE](src, dst, o, r - o * source, e - r * inner, src_len, n, inner, ortho)

    host_parallelize(task, fft_chunks(total), 32 * total)


def _after[KIND: Int, SINE: Bool](src: FftPtr, dst: FftPtr, g: R2rLines, scale: D64, ortho: Bool):
    var total = g.after()
    var inner = g.inner
    var n = g.n

    def task(c: Int) {imm src, imm dst, imm inner, imm n, imm scale, imm ortho, imm total}:
        for e in range(c * FFT_HOST_CHUNK, min(total, (c + 1) * FFT_HOST_CHUNK)):  # the task's elements
            var r = e // inner
            var o = r // n
            r2r_after[KIND, SINE](src, dst, o, r - o * n, e - r * inner, n, inner, scale, ortho)

    host_parallelize(task, fft_chunks(total), 32 * total)


def _axis[KIND: Int, SINE: Bool](src: FftPtr, dst: FftPtr, g: R2rLines, scale: D64, ortho: Bool) raises:
    """One axis: before, the pass, after."""
    comptime complex_in = KIND >= 3
    comptime real_out = KIND == 3
    var given = List[Float32](unsafe_uninit_length=g.before() * (2 if complex_in else 1))
    var gp = _at(given)
    _before[KIND, SINE](src, gp, g, ortho)
    var made = List[Float32](unsafe_uninit_length=g.spectrum() * (1 if real_out else 2))
    var mp = _at(made)
    fft_host_pass(gp, not complex_in, g.extents(),FftPass(1, g.length, g.keep, real_out, real_out, Float32(1), False),
                  False, False, real_out, mp)
    _ = len(given)  # read by the pass above
    _after[KIND, SINE](mp, dst, g, scale, ortho)
    _ = len(made)  # read by the split above


def _axis_of[SINE: Bool](kind: Int, src: FftPtr, dst: FftPtr, g: R2rLines, scale: D64, ortho: Bool) raises:
    if kind == 1:
        _axis[1, SINE](src, dst, g, scale, ortho)
    elif kind == 2:
        _axis[2, SINE](src, dst, g, scale, ortho)
    elif kind == 3:
        _axis[3, SINE](src, dst, g, scale, ortho)
    else:
        _axis[4, SINE](src, dst, g, scale, ortho)


def r2r_run_host(p: R2rProgram) raises:
    var dims = p.dims.copy()
    var src: FftPtr = f32_ptr(p.in_addr).unsafe_origin_cast[MutAnyOrigin]()
    var answer: FftPtr = f32_ptr(p.out_addr).unsafe_origin_cast[MutAnyOrigin]()
    var held = List[Float32]()
    for i in range(len(p.passes)):  # driver-loop: over the transformed axes
        var one = p.passes[i]
        var g = R2rLines(dims, one, p.kind, p.sine)
        var last = i == len(p.passes) - 1
        var staged = List[Float32](unsafe_uninit_length=1 if last else g.after())
        var dst = answer if last else _at(staged)
        if p.sine:
            _axis_of[True](p.kind, src, dst, g, one.scale, p.ortho)
        else:
            _axis_of[False](p.kind, src, dst, g, one.scale, p.ortho)
        _ = len(held)  # the previous axis's answer, read by this one
        dims[one.axis] = one.n
        held = staged^
        src = _at(held)


def _weights(n: Int, rate: D64, shift: D64) -> List[UInt64]:
    """The bias of each place of a line."""
    var made = List[UInt64](length=n, fill=0)

    def part(c: Int) {mut made, imm n, imm rate, imm shift}:
        for j in range(c * FFT_HOST_CHUNK, min(n, (c + 1) * FFT_HOST_CHUNK)):  # the task's places
            made[j] = hankel_bias(j, n, rate, shift)

    host_parallelize(part, fft_chunks(n), 4096 * n)
    return made^


def hankel_run_host(p: HankelProgram) raises:
    var n = p.n
    var lines = p.lines
    var half = n // 2 + 1
    var src: FftPtr = f32_ptr(p.in_addr).unsafe_origin_cast[MutAnyOrigin]()
    var dst: FftPtr = f32_ptr(p.out_addr).unsafe_origin_cast[MutAnyOrigin]()
    var total = lines * n
    var given = List[Float32](unsafe_uninit_length=total if p.biased else 1)
    if p.biased:
        var gp = _at(given)
        var before = _weights(n, p.in_rate, p.in_shift)
        var wp = words_dw(before)

        def bias_in(c: Int) {imm src, imm gp, imm wp, imm n, imm total}:
            for e in range(c * FFT_HOST_CHUNK, min(total, (c + 1) * FFT_HOST_CHUNK)):  # the task's elements
                hankel_start(src, gp, e, n, wp)

        host_parallelize(bias_in, fft_chunks(total), 16 * total)
        _ = len(before)  # read by the split above
        src = gp
    var spectrum = List[Float32](unsafe_uninit_length=2 * lines * half)
    var sp = _at(spectrum)
    var dims: List[Int] = [lines, n]
    fft_host_pass(src, True, dims, FftPass(1, n, half, False, False, Float32(1), False), False, False, False, sp)
    _ = len(given)  # read by the pass above
    var turned = List[Float32](unsafe_uninit_length=2 * lines * half)
    var tp = _at(turned)
    var dln = p.dln
    var xp = p.xp
    var xm = p.xm
    var log_step = p.log_step
    var log_scale = p.log_scale
    var first = p.first
    var inverse = p.inverse

    # a coefficient per frequency, used by every line
    def multiply(m: Int) {imm sp, imm tp, imm lines, imm half, imm n, imm dln, imm xp, imm xm, imm log_step, imm log_scale,
                          imm first, imm inverse}:
        var u = hankel_coefficient(m, n, dln, xp, xm, log_step, log_scale, first)
        for line in range(lines):  # parallel: this task's frequency
            hankel_multiply(sp, tp, line * half + m, u, inverse)

    host_parallelize(multiply, half, half * (lines + 64) * 64)
    _ = len(spectrum)  # read by the split above
    var back = List[Float32](unsafe_uninit_length=total)
    var bp = _at(back)
    var spectral: List[Int] = [lines, half]
    fft_host_pass(tp, False, spectral, FftPass(1, n, n, True, True, Float32(Float64(1) / Float64(n)), n != 1), False,
                  False, True, bp)
    _ = len(turned)  # read by the pass above
    var biased = p.biased
    var after = _weights(n if biased else 0, p.out_rate, p.out_shift)
    var ap = words_dw(after)

    def finish(c: Int) {imm bp, imm dst, imm ap, imm n, imm biased, imm total}:
        for e in range(c * FFT_HOST_CHUNK, min(total, (c + 1) * FFT_HOST_CHUNK)):  # the task's elements
            hankel_finish(bp, dst, e, n, biased, ap)

    host_parallelize(finish, fft_chunks(total), 16 * total)
    _ = len(back)  # read by the split above
    _ = len(after)

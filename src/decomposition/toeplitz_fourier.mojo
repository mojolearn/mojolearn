# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""linalg.matmul_toeplitz AND linalg.solve_circulant (lane w746, 2026-12-23), float32, on the FFT the library has (x_fft/
fft_plan.mojo's program, run by the host pass or by the device pass: fft.rfft's and fft.irfft's own) and the kit's
elementwise products, so the words are the same on every column.

  matmul_toeplitz  T is the upper left corner of a circulant matrix of order p = rows + columns - 1: T x is the start of
                   irfft(rfft(c, reversed r) rfft(x)), as SciPy
  solve_circulant  x = irfft(rfft(b) / rfft(c)); a frequency of c at or below the tolerance is singular: refused, or (the
                   least-squares answer) left out. c is first scaled by a power of two, so that the squares of its spectrum
                   stay in float32's range.

CARE: once per call. Host loops are over the first column and row being laid out, index words, or one tolerance per
circulant matrix; every scaling, product and reduction is the column's own (the kit, XD_NORM). No state."""
from std.memory import unsafe_memcpy
from decomposition.eig_general_cells import GE_EPS
from decomposition.planar_kit import KitPair, MxF32Ptr, MxIntPtr, mx_at, mx_lend, mx_pairs, mx_parts, mx_take
from decomposition.tri_wave_run import Planar
from gemm.linalg_fn_entry import _kit
from x_decomp.cells import OP_SQRT
from x_decomp.eigh_tridiag_cells import td_pow2_exponent, tf_ldexp, tf_mul
from x_decomp.linalg_ops_kit_run import LinKit, OP_ADD, OP_MUL, OP_RECIP, OP_SCALE, OP_SELECT, OP_SUB
from x_decomp.matrix_norm_run import norm_reduce_into
from x_decomp.norm_cell import NORM_MAXABS, NORM_MINABS
from x_fft.device.fft_device import fft_run_device
from x_fft.fft_plan import FFT_MAX_N, FFT_OP_TRANSFORM, FftPass, FftProgram
from x_fft.host.fft_host import fft_run_host


def _transform[DEVICE: Bool](program: FftProgram) raises:
    comptime if DEVICE:
        fft_run_device(program)
    else:
        fft_run_host(program)


def ft_forward[DEVICE: Bool](src: Int, rows: Int, cols: Int, axis: Int, n: Int) raises -> Planar:
    """rfft of length n (the lines padded with zeros) along `axis` of the real rows x cols words at `src`."""
    var half = n // 2 + 1
    var out_rows = half if axis == 0 else rows
    var out_cols = cols if axis == 0 else half
    var words = List[Float32](length=2 * out_rows * out_cols, fill=Float32(0.0))
    var program = FftProgram()
    program.op = FFT_OP_TRANSFORM
    program.in_addr = src
    program.out_addr = Int(words.unsafe_ptr())
    program.in_real = True
    program.dims = [rows, cols]
    program.passes.append(FftPass(axis, n, half, False, False, Float32(1.0), False))
    _transform[DEVICE](program)
    var parts = mx_parts(Int(words.unsafe_ptr()), out_rows, out_cols)
    _ = len(words)  # written and read through its address above
    return parts^


def ft_inverse[DEVICE: Bool](spectrum: Planar, axis: Int, n: Int) raises -> List[Float32]:
    """irfft of length n along `axis`: the real words, the axis n long."""
    var rows = n if axis == 0 else spectrum.rows
    var cols = spectrum.cols if axis == 0 else n
    var words = List[Float32](length=2 * spectrum.rows * spectrum.cols, fill=Float32(0.0))
    mx_pairs(spectrum, mx_at(words))
    var real = List[Float32](length=rows * cols, fill=Float32(0.0))
    var program = FftProgram()
    program.op = FFT_OP_TRANSFORM
    program.in_addr = Int(words.unsafe_ptr())
    program.out_addr = Int(real.unsafe_ptr())
    program.out_real = True
    program.dims = [spectrum.rows, spectrum.cols]
    program.passes.append(FftPass(axis, n, n, True, True, Float32(Float64(1) / Float64(n)), True))
    _transform[DEVICE](program)
    _ = len(words)  # read through its address above
    return real^


def tf_product[DEVICE: Bool](a: MxIntPtr, c: MxF32Ptr, c_len: Int, r: MxF32Ptr, r_len: Int, x: Int, cols: Int,
                             dst: MxF32Ptr) raises:
    """T x into dst (c_len x cols): T's first column c, its first row r (r[0] unread), x r_len x cols."""
    var p = c_len + r_len - 1
    if p > FFT_MAX_N:
        raise Error("ValueError: mojolearn.linalg.matmul_toeplitz: the matrix has more than 2**30 diagonals")
    var ring = List[Float32](length=p, fill=Float32(0.0))
    for i in range(c_len):  # small-loop(the ring's words, one copy each)
        ring[i] = c.unsafe_load(i)
    for i in range(1, r_len):  # small-loop(the ring's words, one copy each)
        ring[p - i] = r.unsafe_load(i)
    var fc = ft_forward[DEVICE](Int(ring.unsafe_ptr()), p, 1, 0, p)
    _ = len(ring)  # read through its address above
    var fx = ft_forward[DEVICE](x, r_len, cols, 0, p)
    var made = Planar(0, 0, False)
    var kit = _kit(a)
    try:
        var ck = mx_lend(kit, fc)
        var xk = mx_lend(kit, fx)
        var re = kit.ew(OP_MUL, xk.re, ck.re)
        var im = -1
        if xk.im >= 0:
            im = kit.ew(OP_MUL, xk.im, ck.re)
        if ck.im >= 0:
            var cross = kit.ew(OP_MUL, xk.re, ck.im)
            if xk.im >= 0:
                var both = kit.ew(OP_MUL, xk.im, ck.im)
                re = kit.ew(OP_SUB, re, both)
                im = kit.ew(OP_ADD, im, cross)
            else:
                im = cross
        made = mx_take(kit, KitPair(re, im))
        _ = len(fc.re)  # lent to the kit above
        _ = len(fx.re)
    finally:
        kit.close()
    var real = ft_inverse[DEVICE](made, 0, p)
    var from_words = mx_at(real)

    unsafe_memcpy(dest=dst, src=from_words, count=c_len * cols)
    _ = len(real)  # read through its pointer above


def _gathered(mut kit: LinKit, x: Int, lines: List[Int]) raises -> Int:
    """The rows `lines` of x."""
    var index = kit.zeros(1, len(lines))
    var p = kit.ptr(index)
    for k in range(len(lines)):  # small-loop(one index per system)
        p[k] = Float32(lines[k])
    return kit.take_rows(x, index)


def tf_circulant[DEVICE: Bool](a: MxIntPtr, c: Int, c_lines: Int, b: Int, b_lines: Int, n: Int, c_of: List[Int],
                               b_of: List[Int], tol_given: Bool, tol: Float64, least: Bool) raises -> List[Float32]:
    """The systems C_k x_k = b_k, k a pair (c_of[k], b_of[k]) of the c_lines x n words at `c` (first columns) and the
    b_lines x n words at `b`: the solutions, a row each. least: the least-squares answer of a singular system."""
    var half = n // 2 + 1
    var made = Planar(0, 0, False)
    var fc = Planar(0, 0, False)
    var by = 0
    var kit = _kit(a)
    try:
        var top = List[Float32](length=1, fill=Float32(0.0))
        norm_reduce_into(kit.entry, c, mx_at(top), 1, c_lines * n, 1, NORM_MAXABS, Float32(0.0))
        # (2^-126 is the smallest power that is a normal float32)
        by = max(td_pow2_exponent(top[0]), -126)
        var given = kit.borrow(c, c_lines, n)
        var scaled = kit.ew(OP_SCALE, given, scalar=Float64(tf_ldexp(Float32(1.0), by)))
        fc = ft_forward[DEVICE](kit.addr(scaled), c_lines, n, 1, n)
        var fb = ft_forward[DEVICE](b, b_lines, n, 1, n)
        var ck = mx_lend(kit, fc)
        var bk = mx_lend(kit, fb)
        var square = kit.ew(OP_MUL, ck.re, ck.re)
        if ck.im >= 0:
            var other = kit.ew(OP_MUL, ck.im, ck.im)
            square = kit.ew(OP_ADD, square, other)
        var size = kit.ew(OP_SQRT, square)
        var cuts = List[Float32](length=c_lines, fill=Float32(0.0))
        var most = List[Float32](length=c_lines, fill=Float32(0.0))
        var small = List[Float32](length=c_lines, fill=Float32(0.0))
        var size_at = kit.addr(size)
        norm_reduce_into(kit.entry, size_at, mx_at(most), c_lines, half, 1, NORM_MAXABS, Float32(0.0))
        norm_reduce_into(kit.entry, size_at, mx_at(small), c_lines, half, 1, NORM_MINABS, Float32(0.0))
        for i in range(c_lines):  # small-loop(one tolerance per circulant matrix)
            var cut = tf_mul(most[i], tf_mul(Float32(n), GE_EPS))
            if tol_given:
                cut = tf_ldexp(Float32(tol), by)
            cuts[i] = cut
            if small[i] <= cut and not least:
                raise Error("LinAlgError: near singular circulant matrix.")
        # 1 / |c|^2 where |c| is above its matrix's tolerance, else 0
        var limits = kit.borrow(Int(cuts.unsafe_ptr()), c_lines, 1)
        var above = kit.ew(OP_SUB, size, limits)
        var zero = kit.zeros(1, 1)
        var kept = kit.ew(OP_SELECT, above, square, zero, 0.0)
        var weight = kit.ew(OP_RECIP, kept)
        var gr = kit.ew(OP_MUL, ck.re, weight)
        var gather_c = _gathered(kit, gr, c_of)
        var br = _gathered(kit, bk.re, b_of)
        var re = kit.ew(OP_MUL, br, gather_c)
        var im = -1
        if bk.im >= 0:
            var bi = _gathered(kit, bk.im, b_of)
            im = kit.ew(OP_MUL, bi, gather_c)
            if ck.im >= 0:
                var gi = kit.ew(OP_MUL, ck.im, weight)
                var gather_i = _gathered(kit, gi, c_of)
                var one = kit.ew(OP_MUL, bi, gather_i)
                re = kit.ew(OP_ADD, re, one)
                var two = kit.ew(OP_MUL, br, gather_i)
                im = kit.ew(OP_SUB, im, two)
        elif ck.im >= 0:
            var gi = kit.ew(OP_MUL, ck.im, weight)
            var gather_i = _gathered(kit, gi, c_of)
            var two = kit.ew(OP_MUL, br, gather_i)
            var none = kit.zeros(len(c_of), half)
            im = kit.ew(OP_SUB, none, two)
        made = mx_take(kit, KitPair(re, im))
        _ = len(cuts)  # lent to the kit above
        _ = len(fc.re)
        _ = len(fb.re)
    finally:
        kit.close()
    var x = ft_inverse[DEVICE](made, 1, n)
    if by == 0:
        return x^
    var last = _kit(a)
    try:
        # c was scaled by 2^by, so is the solution
        var xk = last.borrow(Int(x.unsafe_ptr()), len(c_of), n)
        var undone = last.ew(OP_SCALE, xk, scalar=Float64(tf_ldexp(Float32(1.0), by)))
        var answer = mx_take(last, KitPair(undone, -1))
        _ = len(x)  # lent to the kit above
        return answer.re.copy()
    finally:
        last.close()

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
from core.device_lent import LentAnswers, answer_land, device_view, lent_words
from core.fn_entry_kit import FN_F32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.neural_context import process_ctx
from decomposition.eig_general_cells import GE_EPS
from decomposition.eig_general_run import GE_TPB, _dfp, _gid, _grid
from decomposition.planar_kit import (
    KitPair, MxF32Ptr, MxIntPtr, mx_address, mx_at, mx_end, mx_joined, mx_joined_there, mx_keep, mx_lend, mx_on, mx_pairs,
    mx_pairs_on, mx_parts, mx_split_there,
)
from decomposition.tri_wave_run import Planar, planar_on
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from gemm.linalg_fn_entry import LINALG_FN_CALL, _kit
from x_decomp.cells import F32Ptr, OP_SQRT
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


def ft_forward[DEVICE: Bool](a: MxIntPtr, src: Int, there: Bool, rows: Int, cols: Int, axis: Int,
                             n: Int) raises -> Planar:
    """rfft of length n (the lines padded with zeros) along `axis` of the real rows x cols words at `src` (there: device
    memory). On a GPU the spectrum is left on the device."""
    var half = n // 2 + 1
    var out_rows = half if axis == 0 else rows
    var out_cols = cols if axis == 0 else half
    var program = FftProgram()
    program.op = FFT_OP_TRANSFORM
    program.in_addr = src
    program.in_device = there
    program.in_real = True
    program.dims = [rows, cols]
    program.passes.append(FftPass(axis, n, half, False, False, Float32(1.0), False))
    comptime if DEVICE:
        var pairs = planar_on(process_ctx[TD_CTX_SLOT](), out_rows * out_cols, 2, False, False)
        program.out_addr = pairs.at(0)
        program.out_device = True
        _transform[DEVICE](program)
        return mx_split_there(a, pairs.there[0], out_rows, out_cols)
    else:
        var words = List[Float32](length=2 * out_rows * out_cols, fill=Float32(0.0))
        program.out_addr = Int(words.unsafe_ptr())
        _transform[DEVICE](program)
        var parts = mx_parts(a, Int(words.unsafe_ptr()), out_rows, out_cols)
        _ = len(words)  # written and read through its address above
        return parts^


def ft_inverse[DEVICE: Bool](a: MxIntPtr, spectrum: Planar, axis: Int, n: Int) raises -> Planar:
    """irfft of length n along `axis`: the real matrix, the axis n long, left on the device of a GPU."""
    var rows = n if axis == 0 else spectrum.rows
    var cols = spectrum.cols if axis == 0 else n
    var program = FftProgram()
    program.op = FFT_OP_TRANSFORM
    program.out_real = True
    program.dims = [spectrum.rows, spectrum.cols]
    program.passes.append(FftPass(axis, n, n, True, True, Float32(Float64(1) / Float64(n)), True))
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var pairs = planar_on(ctx, spectrum.rows * spectrum.cols, 2, False, False)
        var kit = _kit(a)
        try:
            var both = mx_pairs_on(kit, spectrum)
            kit.land(both, pairs.at(0))
        finally:
            kit.close()
        var real = planar_on(ctx, rows, cols, False, False)
        program.in_addr = pairs.at(0)
        program.in_device = True
        program.out_addr = real.at(0)
        program.out_device = True
        _transform[DEVICE](program)
        _ = pairs^  # read by the program, which has waited
        return real^
    else:
        var words = List[Float32](length=2 * spectrum.rows * spectrum.cols, fill=Float32(0.0))
        mx_pairs(a, spectrum, mx_at(words))
        var real = Planar(rows, cols, False)
        program.in_addr = Int(words.unsafe_ptr())
        program.out_addr = Int(real.re.unsafe_ptr())
        _transform[DEVICE](program)
        _ = len(words)  # read through its address above
        return real^


def tf_ring_kernel(c: F32Ptr, r: F32Ptr, ring: F32Ptr, c_len: Int64, p: Int64):
    """Word t of the circulant matrix' first column: c, then the first row from its last word back to r[1]."""
    var t = _gid()
    if t < Int(p):
        ring.unsafe_store(t, c.unsafe_load(t) if t < Int(c_len) else r.unsafe_load(Int(p) - t))


def _ring_there(c: Int, c_there: Bool, c_len: Int, r: Int, r_there: Bool, r_len: Int) raises -> Planar:
    """The ring of c (c_len words) and r (r_len), one of which or both lie on the device, made there."""
    var p = c_len + r_len - 1
    var ctx = process_ctx[TD_CTX_SLOT]()
    var ring = planar_on(ctx, p, 1, False, False)
    var cb = lent_words[DType.float32](ctx, c, c_len, c_there)
    var rb = lent_words[DType.float32](ctx, r, r_len, r_there)
    ctx.enqueue_function[tf_ring_kernel](_dfp(cb), _dfp(rb), _dfp(ring.there[0]), Int64(c_len), Int64(p),
                                         grid_dim=_grid(p), block_dim=GE_TPB)
    ctx.synchronize()
    _ = cb^  # read by the launch: named after the wait
    _ = rb^
    return ring^


def _first_words(p: Planar, count: Int, dst: Int, there: Bool) raises:
    """The first `count` words of the real matrix p, a product's rows, to the answer at `dst` (there: the answer's device
    memory; the transform has published the words). One copy."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if p.on_device():
            var ctx = process_ctx[TD_CTX_SLOT]()
            var words = p.there[0].create_sub_buffer[DType.float32](0, count)
            if there:
                var field = device_view[DType.float32](ctx, dst, count)
                ctx.enqueue_copy(dst_buf=field, src_buf=words)
            else:
                answer_land(ctx, words, dst, count, False, FN_F32)
            ctx.synchronize()
            _ = words^  # read by the copy: named after the wait
            return
    unsafe_memcpy(dest=MxF32Ptr(unsafe_from_address=dst), src=mx_at(p.re), count=count)


def ft_pairs[DEVICE: Bool](src: Int, there: Bool, rows: Int, cols: Int, axis: Int, n: Int, inverse: Bool) raises -> Planar:
    """fft (or ifft) of length n along `axis` of the complex64 rows x cols words at `src` (there: device memory), the lines
    padded with zeros, the axis n long (lane w797: the complex operands of both functions): the (re, im) pairs as a real
    matrix, one a row, left on the device of a GPU."""
    var program = FftProgram()
    program.op = FFT_OP_TRANSFORM
    program.in_addr = src
    program.in_device = there
    var lines = n * (cols if axis == 0 else rows)
    var words = Planar(0, 0, False)
    comptime if DEVICE:
        words = planar_on(process_ctx[TD_CTX_SLOT](), lines, 2, False, False)
    else:
        words = Planar(lines, 2, False)
    program.out_addr = words.at(0)
    program.out_device = words.on_device()
    program.dims = [rows, cols]
    program.passes.append(FftPass(axis, n, n, inverse, False, Float32(Float64(1) / Float64(n)) if inverse else Float32(1.0),
                                  inverse))
    _transform[DEVICE](program)
    return words^


def tf_pair_ring_kernel(c: F32Ptr, r: F32Ptr, ring: F32Ptr, c_len: Int64, p: Int64, conj_r: Int32):
    """Number t of `tf_ring_kernel`'s ring of (re, im) pairs, the row's conjugated when conj_r says so."""
    var t = _gid()
    if t < Int(c_len):
        ring.unsafe_store(2 * t, c.unsafe_load(2 * t))
        ring.unsafe_store(2 * t + 1, c.unsafe_load(2 * t + 1))
    elif t < Int(p):
        var i = Int(p) - t
        var im = r.unsafe_load(2 * i + 1)
        ring.unsafe_store(2 * t, r.unsafe_load(2 * i))
        ring.unsafe_store(2 * t + 1, -im if conj_r != Int32(0) else im)


def _pair_ring_there(c: Int, c_len: Int, r: Int, r_len: Int, conj_r: Bool) raises -> Planar:
    """The ring of complex64 c and r, both on the device, made there."""
    var p = c_len + r_len - 1
    var ctx = process_ctx[TD_CTX_SLOT]()
    var ring = planar_on(ctx, p, 2, False, False)
    ctx.enqueue_function[tf_pair_ring_kernel](F32Ptr(unsafe_from_address=c), F32Ptr(unsafe_from_address=r),
                                              _dfp(ring.there[0]), Int64(c_len), Int64(p), Int32(1 if conj_r else 0),
                                              grid_dim=_grid(p), block_dim=GE_TPB)
    ctx.synchronize()
    return ring^


def tf_pair_product[DEVICE: Bool](a: MxIntPtr, there: Bool, c: Int, c_len: Int, r: Int, r_len: Int, conj_r: Bool, x: Int,
                                  cols: Int, dst: Int) raises:
    """`tf_product` of complex64 operands (there: the three and dst are device memory): the start of ifft(fft(c, reversed r)
    fft(x)). conj_r: the row is r's conjugate (SciPy's row of a T given by its column alone). On a GPU the spectra, their
    product and its transform stay on the device."""
    var p = c_len + r_len - 1
    if p > FFT_MAX_N:
        raise Error("ValueError: mojolearn.linalg.matmul_toeplitz: the matrix has more than 2**30 diagonals")
    var cw = Planar(0, 0, False)
    var made_there = False
    comptime if DEVICE:
        if there:
            var whole = _pair_ring_there(c, c_len, r, r_len, conj_r)
            cw = ft_pairs[DEVICE](whole.at(0), True, p, 1, 0, p, False)
            _ = whole^  # read by the transform, which has waited
            made_there = True
    if not made_there:
        var ring = List[Float32](length=2 * p, fill=Float32(0.0))
        unsafe_memcpy(dest=mx_at(ring), src=MxF32Ptr(unsafe_from_address=c), count=2 * c_len)
        var row = MxF32Ptr(unsafe_from_address=r)
        for i in range(1, r_len):  # small-loop(the ring's words, one copy each)
            var im = row.unsafe_load(2 * i + 1)
            ring[2 * (p - i)] = row.unsafe_load(2 * i)
            ring[2 * (p - i) + 1] = -im if conj_r else im
        cw = ft_pairs[DEVICE](Int(ring.unsafe_ptr()), False, p, 1, 0, p, False)
        _ = len(ring)  # read through its address above
    var xw = ft_pairs[DEVICE](x, there, r_len, cols, 0, p, False)
    var fc = mx_parts(a, cw.at(0), p, 1, cw.on_device())
    var fx = mx_parts(a, xw.at(0), p, cols, xw.on_device())
    _ = len(cw.re)  # read through their addresses above
    _ = len(xw.re)
    var made = Planar(0, 0, False)
    var kit = _kit(a)
    try:
        var c_re = mx_on(kit, fc.at(0), p, 1, fc.on_device())
        var c_im = mx_on(kit, fc.at(1), p, 1, fc.on_device())
        var x_re = mx_on(kit, fx.at(0), p, cols, fx.on_device())
        var x_im = mx_on(kit, fx.at(1), p, cols, fx.on_device())
        var rr = kit.ew(OP_MUL, x_re, c_re)
        var ii = kit.ew(OP_MUL, x_im, c_im)
        var ri = kit.ew(OP_MUL, x_re, c_im)
        var ir = kit.ew(OP_MUL, x_im, c_re)
        made = mx_keep(kit, KitPair(kit.ew(OP_SUB, rr, ii), kit.ew(OP_ADD, ir, ri)))
        _ = len(fc.re)  # lent to the kit above
        _ = len(fx.re)
    finally:
        kit.close()
    var whole = _pairs_back[DEVICE](a, made, 0, p)
    _first_words(whole, 2 * c_len * cols, dst, there)


def _pairs_back[DEVICE: Bool](a: MxIntPtr, spectrum: Planar, axis: Int, n: Int) raises -> Planar:
    """ifft of length n along `axis` of a complex spectrum whose axis is n long: `ft_pairs`' answer."""
    comptime if DEVICE:
        var pairs = mx_joined_there(a, spectrum)
        var made = ft_pairs[DEVICE](Int(pairs.unsafe_ptr()), True, spectrum.rows, spectrum.cols, axis, n, True)
        _ = pairs^  # read by the transform, which has waited
        return made^
    else:
        var pairs = mx_joined(a, spectrum)
        var made = ft_pairs[DEVICE](Int(pairs.unsafe_ptr()), False, spectrum.rows, spectrum.cols, axis, n, True)
        _ = len(pairs)  # read through its address above
        return made^


def tf_product[DEVICE: Bool](a: MxIntPtr, c: Int, c_there: Bool, c_len: Int, r: Int, r_there: Bool, r_len: Int, x: Int,
                             x_there: Bool, cols: Int, dst: Int, dst_there: Bool) raises:
    """T x into dst (c_len x cols): T's first column c, its first row r (r[0] unread), x r_len x cols, each by address
    (.._there: device memory). On a GPU the spectra, their product and its transform stay on the device; two flag words come
    home (a spectrum's imaginary part of zeros is left out)."""
    var p = c_len + r_len - 1
    if p > FFT_MAX_N:
        raise Error("ValueError: mojolearn.linalg.matmul_toeplitz: the matrix has more than 2**30 diagonals")
    var fc = Planar(0, 0, False)
    var made_there = False
    comptime if DEVICE:
        if c_there or r_there:
            var whole = _ring_there(c, c_there, c_len, r, r_there, r_len)
            fc = ft_forward[DEVICE](a, whole.at(0), True, p, 1, 0, p)
            _ = whole^  # read by the transform, which has waited
            made_there = True
    if not made_there:
        var ring = List[Float32](length=p, fill=Float32(0.0))
        unsafe_memcpy(dest=mx_at(ring), src=MxF32Ptr(unsafe_from_address=c), count=c_len)
        var row = MxF32Ptr(unsafe_from_address=r)
        for i in range(1, r_len):  # small-loop(the ring's words, one copy each)
            ring[p - i] = row.unsafe_load(i)
        fc = ft_forward[DEVICE](a, Int(ring.unsafe_ptr()), False, p, 1, 0, p)
        _ = len(ring)  # read through its address above
    var fx = ft_forward[DEVICE](a, x, x_there, r_len, cols, 0, p)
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
        made = mx_keep(kit, KitPair(re, im))
        _ = len(fc.re)  # lent to the kit above
        _ = len(fx.re)
    finally:
        kit.close()
    var real = ft_inverse[DEVICE](a, made, 0, p)
    _first_words(real, c_len * cols, dst, dst_there)


def _gathered(mut kit: LinKit, x: Int, lines: List[Int]) raises -> Int:
    """The rows `lines` of x."""
    var index = kit.zeros(1, len(lines))
    var p = kit.ptr(index)
    for k in range(len(lines)):  # small-loop(one index per system)
        p[unsafe_offset=k] = Float32(lines[k])
    return kit.take_rows(x, index)


def _line_norms(mut kit: LinKit, x: Int, lines: Int, kind: Int) raises -> List[Float32]:
    """The norm (x_decomp/norm_cell.mojo NORM_*) of each of the `lines` lines the words of the kit matrix x make, on the host:
    the one reduction XD_NORM, of a matrix where it lies."""
    var found = List[Float32](length=lines, fill=Float32(0.0))
    var length = kit.n(x) // lines
    if kit.resident:
        var made = kit.norm(x, lines, length, 1, kind)
        unsafe_memcpy(dest=mx_at(found), src=kit.ptr(made), count=lines)
    else:
        norm_reduce_into(kit.entry, kit.addr(x), mx_at(found), lines, length, 1, kind, Float32(0.0))
    return found^


def tf_circulant[DEVICE: Bool](a: MxIntPtr, c: Int, c_there: Bool, c_lines: Int, b: Int, b_there: Bool, b_lines: Int, n: Int,
                               c_of: List[Int], b_of: List[Int], tol_given: Bool, tol: Float64, least: Bool,
                               pairs: Bool = False) raises -> Planar:
    """The systems C_k x_k = b_k, k a pair (c_of[k], b_of[k]) of the c_lines x n words at `c` (first columns) and the
    b_lines x n words at `b` (c_there, b_there: device memory): the solutions, a row each, as a real matrix (`mx_end`). least:
    the least-squares answer of a singular system. pairs: c, b and the solutions are complex64 words, and the transforms the
    complex ones. On a GPU the host reads c's largest magnitude, the largest and the
    smallest of each spectrum (is the system singular) and two flags."""
    var half = n if pairs else n // 2 + 1
    var words = 2 * n if pairs else n  # float32 words of a line
    var made = Planar(0, 0, False)
    var fc = Planar(0, 0, False)
    var by = 0
    var rooms = LentAnswers(True)
    var kit = _kit(a)
    try:
        var given = mx_on(kit, c, c_lines, words, c_there)
        var top = _line_norms(kit, given, 1, NORM_MAXABS)
        # (2^-126 is the smallest power that is a normal float32)
        by = max(td_pow2_exponent(top[0]), -126)
        var scaled = kit.ew(OP_SCALE, given, scalar=Float64(tf_ldexp(Float32(1.0), by)))
        var fb = Planar(0, 0, False)
        var scaled_at = mx_address(kit, scaled, rooms)
        if pairs:
            var cw = ft_pairs[DEVICE](scaled_at, kit.resident, c_lines, n, 1, n, False)
            var bw = ft_pairs[DEVICE](b, b_there, b_lines, n, 1, n, False)
            fc = mx_parts(a, cw.at(0), c_lines, n, cw.on_device())
            fb = mx_parts(a, bw.at(0), b_lines, n, bw.on_device())
            _ = len(cw.re)  # read through their addresses above
            _ = len(bw.re)
        else:
            fc = ft_forward[DEVICE](a, scaled_at, kit.resident, c_lines, n, 1, n)
            fb = ft_forward[DEVICE](a, b, b_there, b_lines, n, 1, n)
        var ck = mx_lend(kit, fc)
        var bk = mx_lend(kit, fb)
        var square = kit.ew(OP_MUL, ck.re, ck.re)
        if ck.im >= 0:
            var other = kit.ew(OP_MUL, ck.im, ck.im)
            square = kit.ew(OP_ADD, square, other)
        var size = kit.ew(OP_SQRT, square)
        var cuts = List[Float32](length=c_lines, fill=Float32(0.0))
        var most = _line_norms(kit, size, c_lines, NORM_MAXABS)
        var small = _line_norms(kit, size, c_lines, NORM_MINABS)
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
        made = mx_keep(kit, KitPair(re, im))
        _ = len(cuts)  # lent to the kit above
        _ = len(fc.re)
        _ = len(fb.re)
    finally:
        kit.close()
    _ = rooms^  # read by the transform of c, which has waited
    var x = Planar(0, 0, False)
    if pairs:
        x = _pairs_back[DEVICE](a, made, 1, n)
    else:
        x = ft_inverse[DEVICE](a, made, 1, n)
    if by == 0 and x.on_device() == (a[unsafe_offset=LINALG_FN_CALL] != 0):
        return x^
    var last = _kit(a)
    try:
        var xk = mx_on(last, x.at(0), len(c_of), words, x.on_device())
        if by != 0:
            # c was scaled by 2^by, so is the solution
            xk = last.ew(OP_SCALE, xk, scalar=Float64(tf_ldexp(Float32(1.0), by)))
        var answer = mx_end(a, last, KitPair(xk, -1))
        _ = len(x.re)  # lent to the kit above
        return answer^
    finally:
        last.close()

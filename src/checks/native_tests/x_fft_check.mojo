# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# fast-check: compile only: its device words must be the host column's, bit for bit
"""The FFT family (lane fft-1, 2026-11-29; x_fft/) through RUN on this binary's column: the host column on the CPU
build; on the GPU build the device column, whose words must equal the host column's bit for bit.

    the twiddle rule: W_n^0 = (1, -0), W_n^{n/4} = (-0, -1), W_n^{n/2} = (-1, +0) exactly; every word of n = 7,
        16, 30, 1000 within 1e-7 of the float64 exp(-2 pi i t / n)
    the radix rule: 8 -> [4, 2], 12 -> [4, 3], 15 -> [3, 5], 30 -> [2, 3, 5], 7 -> Bluestein m = 16
    fft of every length 1 .. 40 (each radix mix and Bluestein's 7, 11, 13, 14, 17, ...), two rows, against the
        check's own float64 DFT: relative RMS error below the stated bound
    ifft(fft(x)) returns x to 1e-5; norm ortho preserves the energy
    rfft (half size for even n, Bluestein at half size for 14), the real-input fft and ifft, against the float64
        DFT; irfft(rfft(x)) returns x for even and odd n (lane fft-2)
    a second call of the same lengths (the kept tables) returns the same words; a leased SHT table (GPU build)
        returns the per-call upload's words
    a transform along axis 0 of a (5, 3) array equals the transform of its columns
    fftshift of an odd (3, 5) array is numpy.roll by (1, 2); ifftshift undoes it
    fftfreq(8, 0.25) and rfftfreq(9) are numpy's values
    the spherical grids: weights sum to 2, nodes descend, Gauss-Legendre integrates x^4 and x^16 exactly; a constant
        field has only a00 = c sqrt(4 pi) (ortho); RealSHT(InverseRealSHT(c)) returns band-limited coefficients
    the vector tables (lane ref-gaps-2): dP_1^0/dtheta and P_1^1 / sin in closed form; the vector round trip
"""
from std.testing import TestSuite
from std.math import cos, sin, sqrt
from std.memory import bitcast
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require, assert_same_words, assert_close
from x_fft.fft_plan import (
    FFT_OP_TRANSFORM, FFT_OP_SHIFT, FFT_OP_FREQ, FFT_OP_SHT_FORWARD, FFT_OP_SHT_INVERSE, FFT_SCALE_ONE, fft_program_read, fft_radices,
    fft_bluestein_length, fft_twiddle, FFT_OP_VSHT_FORWARD, FFT_OP_VSHT_INVERSE,
)
from x_fft.host.fft_host import fft_run_host
from x_fft.sht_plan import (
    sht_nodes, sht_table, vsht_table, SHT_GRID_LEGENDRE_GAUSS, SHT_GRID_EQUIANGULAR, SHT_GRID_LOBATTO, SHT_NORM_ORTHO,
)
from x_fft.device.fft_device import fft_run_device, x_fft_sht_lease_open, XFftShtLease

comptime _PI = 3.14159265358979323846


def _run_words(words: List[Int64]) raises:
    var p = fft_program_read(Int(words.unsafe_ptr()), len(words))
    comptime if CPU_COLUMN_BUILD:
        fft_run_host(p)
    else:
        fft_run_device(p)
    _ = len(words)


def _host_words(words: List[Int64]) raises:
    fft_run_host(fft_program_read(Int(words.unsafe_ptr()), len(words)))
    _ = len(words)


def _transform(x: List[Float32], dims: List[Int], in_real: Bool, out_real: Bool, axis: Int, n: Int, keep: Int,
               inverse: Bool, herm: Bool, scale_bits: Int, out_count: Int) raises -> List[Float32]:
    """One pass through this binary's column; on the GPU build also through the host column, the words compared."""
    var out = List[Float32](length=out_count, fill=Float32(-7))
    var words: List[Int64] = [Int64(FFT_OP_TRANSFORM), Int64(Int(x.unsafe_ptr())), Int64(Int(out.unsafe_ptr())),
                              Int64(1 if in_real else 0), Int64(1 if out_real else 0), 0, 0, Int64(len(dims)), 1]
    for i in range(len(dims)):  # small-loop: the array's axes
        words.append(Int64(dims[i]))
    words.append(Int64(axis))
    words.append(Int64(n))
    words.append(Int64(keep))
    words.append(Int64(1 if inverse else 0))
    words.append(Int64(1 if herm else 0))
    words.append(Int64(scale_bits))
    _run_words(words)
    comptime if not CPU_COLUMN_BUILD:
        var host = List[Float32](length=out_count, fill=Float32(-7))
        words[2] = Int64(Int(host.unsafe_ptr()))
        _host_words(words)
        assert_same_words[DType.float32](out, host, "device vs host column, n " + String(n))
    _ = len(x)
    return out^


def _bits(v: Float32) -> Int:
    return Int(bitcast[DType.uint32](v))


def _signal(rows: Int, n: Int, complex: Bool) -> List[Float32]:
    var width = 2 if complex else 1
    var x = List[Float32](length=rows * n * width, fill=Float32(0))
    for i in range(len(x)):  # small-loop: the fixture's words
        x[i] = Float32(sin(Float64(i) * 0.731 + 0.2) + 0.25 * cos(Float64(i * i % 17)))
    return x^


def _dft(x: List[Float32], rows: Int, n: Int, inverse: Bool) -> List[Float64]:
    """The check's own float64 DFT of `rows` complex lines (no scaling)."""
    var out = List[Float64](length=2 * rows * n, fill=0.0)
    var sign = 1.0 if inverse else -1.0
    for r in range(rows):  # small-loop: the rows
        for k in range(n):  # small-loop: the frequencies
            var re = 0.0
            var im = 0.0
            for j in range(n):  # small-loop: the samples
                var a = sign * 2.0 * _PI * Float64((j * k) % n) / Float64(n)
                var xr = Float64(x[2 * (r * n + j)])
                var xi = Float64(x[2 * (r * n + j) + 1])
                re += xr * cos(a) - xi * sin(a)
                im += xr * sin(a) + xi * cos(a)
            out[2 * (r * n + k)] = re
            out[2 * (r * n + k) + 1] = im
    return out^


def _rel_rms(got: List[Float32], want: List[Float64]) -> Float64:
    var num = 0.0
    var den = 0.0
    for i in range(len(want)):  # small-loop: the words
        var d = Float64(got[i]) - want[i]
        num += d * d
        den += want[i] * want[i]
    return sqrt(num / max(den, 1e-30))


def test_twiddle_rule() raises:
    var w0 = fft_twiddle(0, 12)
    require(_bits(w0[0]) == 0x3F800000 and _bits(w0[1]) == 0x80000000, "W^0 is not (1, -0)")
    var w4 = fft_twiddle(3, 12)
    require(_bits(w4[0]) == 0x80000000 and _bits(w4[1]) == 0xBF800000, "W^{n/4} is not (-0, -1)")
    var w2 = fft_twiddle(6, 12)
    require(_bits(w2[0]) == 0xBF800000 and w2[1] == Float32(0), "W^{n/2} is not (-1, 0)")
    var lengths: List[Int] = [7, 16, 30, 1000]
    for li in range(len(lengths)):  # small-loop: the lengths
        var n = lengths[li]
        for t in range(n):  # small-loop: the table
            var w = fft_twiddle(t, n)
            var a = -2.0 * _PI * Float64(t) / Float64(n)
            require(abs(Float64(w[0]) - cos(a)) < 1e-7 and abs(Float64(w[1]) - sin(a)) < 1e-7,
                    "twiddle " + String(t) + " of " + String(n))


def test_radix_rule() raises:
    var rest = 0
    var r8 = fft_radices(8, rest)
    require(len(r8) == 2 and r8[0] == 4 and r8[1] == 2 and rest == 1, "8")
    var r12 = fft_radices(12, rest)
    require(len(r12) == 2 and r12[0] == 4 and r12[1] == 3 and rest == 1, "12")
    var r15 = fft_radices(15, rest)
    require(len(r15) == 2 and r15[0] == 3 and r15[1] == 5 and rest == 1, "15")
    var r30 = fft_radices(30, rest)
    require(len(r30) == 3 and r30[0] == 2 and r30[1] == 3 and r30[2] == 5 and rest == 1, "30")
    _ = fft_radices(7, rest)
    require(rest == 7 and fft_bluestein_length(7) == 16, "7 is Bluestein's with m = 16")


def test_fft_lengths_against_dft() raises:
    for n in range(1, 41):  # small-loop: every length 1 .. 40
        var x = _signal(2, n, True)
        var got = _transform(x, [2, n], False, False, 1, n, n, False, False, FFT_SCALE_ONE, 4 * n)
        var want = _dft(x, 2, n, False)
        var err = _rel_rms(got, want)
        require(err < 5e-6, "fft length " + String(n) + ": relative RMS error " + String(err))


def test_roundtrip_and_ortho() raises:
    var n = 21
    var x = _signal(3, n, True)
    var f = _transform(x, [3, n], False, False, 1, n, n, False, False, FFT_SCALE_ONE, 6 * n)
    var inv_bits = _bits(Float32(1.0 / Float64(n)))
    var back = _transform(f, [3, n], False, False, 1, n, n, True, False, inv_bits, 6 * n)
    assert_close[DType.float32](back, x, 1e-5, 1e-5, "ifft(fft(x))")
    var o = _transform(x, [3, n], False, False, 1, n, n, False, False, _bits(Float32(1.0 / sqrt(Float64(n)))),
                       6 * n)
    var ex = 0.0
    var eo = 0.0
    for i in range(len(x)):  # small-loop: the words
        ex += Float64(x[i]) * Float64(x[i])
        eo += Float64(o[i]) * Float64(o[i])
    require(abs(ex - eo) < 1e-4 * ex, "ortho energy " + String(eo) + " vs " + String(ex))


def test_real_forms() raises:
    # lane fft-2: the even lengths run at half size (12; 14 through Bluestein at h = 7; 2), the odd ones at full
    # size (11); each against the float64 DFT of the real words as complex, and the real-input fft (all n terms,
    # the upper half by symmetry) too
    var ns: List[Int] = [12, 11, 14, 2]
    for which in range(len(ns)):  # small-loop: the lengths
        var n = ns[which]
        var h = n // 2 + 1
        var x = _signal(2, n, False)
        var half = _transform(x, [2, n], True, False, 1, n, h, False, False, FFT_SCALE_ONE, 4 * h)
        var xc = List[Float32](length=4 * n, fill=Float32(0))
        for i in range(2 * n):  # small-loop: the real words as complex
            xc[2 * i] = x[i]
        var want = _dft(xc, 2, n, False)
        var want_half = List[Float64](length=4 * h, fill=0.0)
        for r in range(2):  # small-loop: the rows
            for k in range(h):  # small-loop: the kept terms
                want_half[2 * (r * h + k)] = want[2 * (r * n + k)]
                want_half[2 * (r * h + k) + 1] = want[2 * (r * n + k) + 1]
        var err = _rel_rms(half, want_half)
        require(err < 5e-6, "rfft length " + String(n) + ": relative RMS error " + String(err))
        var full = _transform(x, [2, n], True, False, 1, n, n, False, False, FFT_SCALE_ONE, 4 * n)
        var ferr = _rel_rms(full, want)
        require(ferr < 5e-6, "fft of a real input, length " + String(n) + ": relative RMS error " + String(ferr))
        var inv = _transform(x, [2, n], True, False, 1, n, n, True, False, FFT_SCALE_ONE, 4 * n)
        var ierr = _rel_rms(inv, _dft(xc, 2, n, True))
        require(ierr < 5e-6, "ifft of a real input, length " + String(n) + ": relative RMS error " + String(ierr))
        var back = _transform(half, [2, h], False, True, 1, n, n, True, True, _bits(Float32(1.0 / Float64(n))),
                              2 * n)
        assert_close[DType.float32](back, x, 1e-5, 1e-5, "irfft(rfft(x)) n " + String(n))


def test_inner_axis() raises:
    var x = _signal(5, 3, True)  # a (5, 3) complex array
    var got = _transform(x, [5, 3], False, False, 0, 5, 5, False, False, FFT_SCALE_ONE, 30)
    for c in range(3):  # small-loop: the columns
        var col = List[Float32](length=10, fill=Float32(0))
        for r in range(5):  # small-loop: the rows
            col[2 * r] = x[2 * (r * 3 + c)]
            col[2 * r + 1] = x[2 * (r * 3 + c) + 1]
        var want = _transform(col, [1, 5], False, False, 1, 5, 5, False, False, FFT_SCALE_ONE, 10)
        for r in range(5):  # small-loop: the rows
            require(got[2 * (r * 3 + c)] == want[2 * r] and got[2 * (r * 3 + c) + 1] == want[2 * r + 1],
                    "axis 0 column " + String(c))


def _shift(x: List[Float32], s0: Int, s1: Int) raises -> List[Float32]:
    var out = List[Float32](length=15, fill=Float32(-7))
    var words: List[Int64] = [Int64(FFT_OP_SHIFT), Int64(Int(x.unsafe_ptr())), Int64(Int(out.unsafe_ptr())), 2, 3,
                              5, Int64(s0), Int64(s1)]
    _run_words(words)
    _ = len(x)
    return out^


def test_shift() raises:
    var x = List[Float32](length=15, fill=Float32(0))
    for i in range(15):  # small-loop: the words
        x[i] = Float32(i)
    var s = _shift(x, 1, 2)  # fftshift of (3, 5): roll by (3 // 2, 5 // 2)
    for r in range(3):  # small-loop: the rows
        for c in range(5):  # small-loop: the columns
            var want = Float32(((r + 2) % 3) * 5 + (c + 3) % 5)
            require(s[r * 5 + c] == want, "fftshift (" + String(r) + ", " + String(c) + ")")
    var back = _shift(s, 2, 3)  # ifftshift: roll by (3 - 1, 5 - 2)
    assert_same_words[DType.float32](back, x, "ifftshift(fftshift(x))")


def test_freq() raises:
    var out = List[Float32](length=8, fill=Float32(-7))
    var val = Float32(1.0 / (8.0 * 0.25))
    var words: List[Int64] = [Int64(FFT_OP_FREQ), 0, Int64(Int(out.unsafe_ptr())), 8, 8, 4, Int64(_bits(val))]
    _run_words(words)
    var want: List[Float32] = [0.0, 0.5, 1.0, 1.5, -2.0, -1.5, -1.0, -0.5]
    assert_same_words[DType.float32](out, want, "fftfreq(8, 0.25)")
    var rout = List[Float32](length=5, fill=Float32(-7))
    var rval = Float32(1.0 / 9.0)
    var rwords: List[Int64] = [Int64(FFT_OP_FREQ), 0, Int64(Int(rout.unsafe_ptr())), 9, 5, 5, Int64(_bits(rval))]
    _run_words(rwords)
    for k in range(5):  # small-loop: the frequencies
        require(abs(Float64(rout[k]) - Float64(k) / 9.0) < 1e-7, "rfftfreq(9) term " + String(k))


def _sht(op: Int, x: List[Float32], table: List[Float32], batch: Int, nlat: Int, nlon: Int, lmax: Int, mmax: Int,
         scale: Float32, out_count: Int) raises -> List[Float32]:
    var out = List[Float32](length=out_count, fill=Float32(-7))
    var words: List[Int64] = [Int64(op), Int64(Int(x.unsafe_ptr())), Int64(Int(out.unsafe_ptr())),
                              Int64(Int(table.unsafe_ptr())), Int64(batch), Int64(nlat), Int64(nlon), Int64(lmax),
                              Int64(mmax), Int64(_bits(scale)), 0]
    _run_words(words)
    comptime if not CPU_COLUMN_BUILD:
        var host = List[Float32](length=out_count, fill=Float32(-7))
        words[2] = Int64(Int(host.unsafe_ptr()))
        _host_words(words)
        assert_same_words[DType.float32](out, host, "sht device vs host column")
    _ = len(x)
    _ = len(table)
    return out^


def test_sht_grids() raises:
    var grids: List[Int] = [SHT_GRID_LEGENDRE_GAUSS, SHT_GRID_EQUIANGULAR, SHT_GRID_LOBATTO]
    for gi in range(3):  # small-loop: the three grids
        var x = List[Float64]()
        var w = List[Float64]()
        sht_nodes(9, grids[gi], x, w)
        var total = 0.0
        for k in range(9):  # small-loop: the nodes
            total += w[k]
            require(k == 0 or x[k] < x[k - 1], "nodes descend (theta ascends)")
        require(abs(total - 2.0) < 1e-13, "quadrature weights sum to 2, got " + String(total))
    var x = List[Float64]()
    var w = List[Float64]()
    sht_nodes(9, SHT_GRID_LEGENDRE_GAUSS, x, w)
    var cubic = 0.0  # the fourth moment
    var eighth = 0.0
    for k in range(9):  # small-loop: the nodes
        var x2 = x[k] * x[k]
        var x4 = x2 * x2
        var x8 = x4 * x4
        cubic += w[k] * x4
        eighth += w[k] * x8 * x8
    require(abs(cubic - 2.0 / 5.0) < 1e-13 and abs(eighth - 2.0 / 17.0) < 1e-13, "Gauss-Legendre exact to degree 17")
    # lane fft-2: Gauss-Lobatto on 9 nodes has the poles and is exact to degree 2 x 9 - 3 = 15
    var lx = List[Float64]()
    var lw = List[Float64]()
    sht_nodes(9, SHT_GRID_LOBATTO, lx, lw)
    require(lx[0] == 1.0 and lx[8] == -1.0, "Lobatto nodes include the poles")
    var m14 = 0.0
    for k in range(9):  # small-loop: the nodes
        var x2 = lx[k] * lx[k]
        var x4 = x2 * x2
        m14 += lw[k] * x4 * x4 * x4 * x2
    require(abs(m14 - 2.0 / 15.0) < 1e-13, "Gauss-Lobatto exact to degree 15, got " + String(m14))


def test_sht_constant_and_roundtrip() raises:
    var nlat = 6
    var nlon = 12
    var lmax = 6
    var mmax = 6
    var fwd = sht_table(nlat, lmax, mmax, SHT_GRID_LEGENDRE_GAUSS, SHT_NORM_ORTHO, True, False)
    var inv = sht_table(nlat, lmax, mmax, SHT_GRID_LEGENDRE_GAUSS, SHT_NORM_ORTHO, True, True)
    var scale = Float32(2.0 * _PI / Float64(nlon))
    var field = List[Float32](length=nlat * nlon, fill=Float32(2))
    var a = _sht(FFT_OP_SHT_FORWARD, field, fwd, 1, nlat, nlon, lmax, mmax, scale, 2 * lmax * mmax)
    require(abs(Float64(a[0]) - 2.0 * sqrt(4.0 * _PI)) < 1e-5, "a00 of a constant field " + String(a[0]))
    for i in range(2, len(a)):  # small-loop: every other coefficient
        require(abs(Float64(a[i])) < 1e-5, "coefficient word " + String(i) + " of a constant field")
    # a band-limited field: coefficients for l >= m, m < nlon / 2, the m = 0 imaginary parts 0
    var c = List[Float32](length=2 * lmax * mmax, fill=Float32(0))
    for l in range(lmax):  # small-loop: the degrees
        for m in range(min(l + 1, mmax)):  # small-loop: the orders
            c[2 * (l * mmax + m)] = Float32(sin(Float64(3 * l + 7 * m) + 0.5))
            if m > 0:
                c[2 * (l * mmax + m) + 1] = Float32(cos(Float64(5 * l + m)))
    var y = _sht(FFT_OP_SHT_INVERSE, c, inv, 1, nlat, nlon, lmax, mmax, Float32(1), nlat * nlon)
    var back = _sht(FFT_OP_SHT_FORWARD, y, fwd, 1, nlat, nlon, lmax, mmax, scale, 2 * lmax * mmax)
    assert_close[DType.float32](back, c, 1e-4, 1e-4, "RealSHT(InverseRealSHT(c))")


def test_vsht_table_closed_forms() raises:
    """Lane ref-gaps-2 (torch_harmonics/legendre.py:152-215): on the inverse ortho table without the phase,
    dP_1^0/dtheta = -sqrt(3 / (4 pi)) sin(theta) and 1 P_1^1 / sin(theta) = sqrt(3 / (8 pi)) at every node; the
    phase negates the odd order only; the forward table is the inverse one times the weight and 1 / (l (l + 1)),
    its second plane negated."""
    var nlat = 6
    var lmax = 3
    var mmax = 3
    var x = List[Float64]()
    var w = List[Float64]()
    sht_nodes(nlat, SHT_GRID_LEGENDRE_GAUSS, x, w)
    var inv = vsht_table(nlat, lmax, mmax, SHT_GRID_LEGENDRE_GAUSS, SHT_NORM_ORTHO, False, True)
    var ph = vsht_table(nlat, lmax, mmax, SHT_GRID_LEGENDRE_GAUSS, SHT_NORM_ORTHO, True, True)
    var fwd = vsht_table(nlat, lmax, mmax, SHT_GRID_LEGENDRE_GAUSS, SHT_NORM_ORTHO, False, False)
    var plane = mmax * lmax * nlat
    for k in range(nlat):  # small-loop: the nodes
        var s = sqrt(1.0 - x[k] * x[k])
        var d0 = Float64(inv[(0 * lmax + 1) * nlat + k])
        var d1 = Float64(inv[plane + (1 * lmax + 1) * nlat + k])
        require(abs(d0 + sqrt(3.0 / (4.0 * _PI)) * s) < 2e-6, "dP_1^0/dtheta at node " + String(k))
        require(abs(d1 - sqrt(3.0 / (8.0 * _PI))) < 2e-6, "P_1^1 / sin at node " + String(k))
        require(ph[plane + (1 * lmax + 1) * nlat + k] == -inv[plane + (1 * lmax + 1) * nlat + k], "odd order phase")
        require(ph[(0 * lmax + 1) * nlat + k] == inv[(0 * lmax + 1) * nlat + k], "even order no phase")
        var f0 = Float64(fwd[(0 * lmax + 1) * nlat + k])
        var f1 = Float64(fwd[plane + (1 * lmax + 1) * nlat + k])
        require(abs(f0 - d0 * w[k] / 2.0) < 2e-6, "forward plane 0 = inverse x weight / (l (l + 1))")
        require(abs(f1 + d1 * w[k] / 2.0) < 2e-6, "forward plane 1 negated")
        require(inv[(0 * lmax + 0) * nlat + k] == Float32(0) and inv[plane + (0 * lmax + 0) * nlat + k] == Float32(0),
                "degree 0 has no vector harmonic")


def test_vsht_roundtrip() raises:
    """Lane ref-gaps-2: RealVectorSHT(InverseRealVectorSHT(S, T)) returns band-limited spheroidal and toroidal
    coefficients (degrees 1 .. lmax - 1, orders m <= l, the m = 0 imaginary parts 0) on a Gauss-Legendre grid wider
    than the band; every word on the GPU build equals the host column's."""
    var nlat = 8
    var nlon = 16
    var lmax = 5
    var mmax = 5
    var fwd = vsht_table(nlat, lmax, mmax, SHT_GRID_LEGENDRE_GAUSS, SHT_NORM_ORTHO, True, False)
    var inv = vsht_table(nlat, lmax, mmax, SHT_GRID_LEGENDRE_GAUSS, SHT_NORM_ORTHO, True, True)
    var scale = Float32(2.0 * _PI / Float64(nlon))
    var c = List[Float32](length=2 * 2 * lmax * mmax, fill=Float32(0))
    for which in range(2):  # small-loop: spheroidal, toroidal
        for l in range(1, lmax):  # small-loop: the degrees
            for m in range(min(l + 1, mmax)):  # small-loop: the orders
                var at = 2 * ((which * lmax + l) * mmax + m)
                c[at] = Float32(sin(Float64(3 * l + 7 * m + 11 * which) + 0.5))
                if m > 0:
                    c[at + 1] = Float32(cos(Float64(5 * l + m + 2 * which)))
    var v = _sht(FFT_OP_VSHT_INVERSE, c, inv, 1, nlat, nlon, lmax, mmax, Float32(1), 2 * nlat * nlon)
    var back = _sht(FFT_OP_VSHT_FORWARD, v, fwd, 1, nlat, nlon, lmax, mmax, scale, 2 * 2 * lmax * mmax)
    assert_close[DType.float32](back, c, 1e-4, 1e-4, "RealVectorSHT(InverseRealVectorSHT(S, T))")


def test_tables_kept() raises:
    """Lane fft-2: a second call of the same lengths reads the kept twiddle, chirp, real-twiddle and filter tables
    and returns the first call's words (a complex Bluestein length, an even real length through Bluestein at half
    size, and its inverse)."""
    var z = _signal(2, 13, True)
    var a = _transform(z, [2, 13], False, False, 1, 13, 13, False, False, FFT_SCALE_ONE, 52)
    var b = _transform(z, [2, 13], False, False, 1, 13, 13, False, False, FFT_SCALE_ONE, 52)
    assert_same_words[DType.float32](a, b, "fft 13 twice")
    var x = _signal(3, 26, False)
    var r1 = _transform(x, [3, 26], True, False, 1, 26, 14, False, False, FFT_SCALE_ONE, 84)
    var r2 = _transform(x, [3, 26], True, False, 1, 26, 14, False, False, FFT_SCALE_ONE, 84)
    assert_same_words[DType.float32](r1, r2, "rfft 26 twice")
    var i1 = _transform(r1, [3, 14], False, True, 1, 26, 26, True, True, FFT_SCALE_ONE, 78)
    var i2 = _transform(r1, [3, 14], False, True, 1, 26, 26, True, True, FFT_SCALE_ONE, 78)
    assert_same_words[DType.float32](i1, i2, "irfft 26 twice")


def test_sht_resident_table() raises:
    """Lane fft-2: on the GPU build, a leased spherical transform reads its kept device table (uploaded at the
    first call) and returns the words of the per-call upload, at every call."""
    comptime if not CPU_COLUMN_BUILD:
        var nlat = 6
        var nlon = 12
        var fwd = sht_table(nlat, 6, 7, SHT_GRID_LEGENDRE_GAUSS, SHT_NORM_ORTHO, True, False)
        var scale = Float32(2.0 * _PI / Float64(nlon))
        var field = _signal(2, nlat * nlon // 2, True)  # 2 x 72 real words
        var plain = _sht(FFT_OP_SHT_FORWARD, field, fwd, 2, nlat, nlon, 6, 7, scale, 2 * 2 * 6 * 7)
        var lease = x_fft_sht_lease_open()
        for _ in range(2):  # small-loop: the first call uploads, the second reads the kept copy
            var out = List[Float32](length=2 * 2 * 6 * 7, fill=Float32(-7))
            var words: List[Int64] = [Int64(FFT_OP_SHT_FORWARD), Int64(Int(field.unsafe_ptr())),
                                      Int64(Int(out.unsafe_ptr())), Int64(Int(fwd.unsafe_ptr())), 2, Int64(nlat),
                                      Int64(nlon), 6, 7, Int64(_bits(scale)), Int64(lease)]
            _run_words(words)
            assert_same_words[DType.float32](out, plain, "leased SHT vs the per-call upload")
        _ = XFftShtLease(lease)  # closes the lease
        _ = len(field)
        _ = len(fwd)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

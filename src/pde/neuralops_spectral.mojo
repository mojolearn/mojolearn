# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The Fourier neural operator's spectral convolution (`mojolearn.neuralops.spectral_conv1d`, lane nf-neural-ops,
2026-12-01): the mode bodies, beside the PDE family's spectral solvers whose complex layout, real <-> complex moves
(`pde_real_to_complex_point`, `pde_complex_real_point`) and FFT passes it shares. Called through
neuralops/no_body.mojo `no_step_point` by both columns. No GPU import.

THE LAYER (neuraloperator's SpectralConv, 1-D): x (B, Cin, N) real; X = the DFT of every (b, i) line (the FFT
family's complex forward pass, no scale); Y[b, o, k] = sum_i X[b, i, k] W[i, o, k] for the kept modes k < m, and
Y[b, o, N - k] = conj(Y[b, o, k]) for 1 <= k < m (every other mode 0); y = the real part of the inverse DFT of Y
(scaled 1 / N). With m <= N // 2 (the door refuses more) this is torch.fft.irfft of the truncated rfft product,
which neuraloperator computes: the imaginary part of Y[b, o, 0] does not reach y, as irfft ignores it.

THE BACKWARD (derived in docs/families/neuralops.md): G = the DFT of the output gradient g; Gamma[b, o, k] =
G[b, o, k] * 2 / N for 1 <= k < m and Re G[b, o, 0] / N (imaginary part 0) for k = 0; dX[b, i, k] = sum_o
Gamma[b, o, k] conj(W[i, o, k]) for k < m, 0 above; dx = the real part of the UNSCALED inverse DFT of dX;
dW[i, o, k] = sum_b Gamma[b, o, k] conj(X[b, i, k]).

Complex words are interleaved (re, im): X and Y are (B, C, N) complex, W and dW are (Cin, Cout, m) complex, which
is the float32 layout of a (Cin, Cout, m, 2) array (torch.view_as_real of neuraloperator's complex weight).
Every complex product's two real products are pinned multiplies, combined in the order written; the channel and
batch sums are `NoFold` folds (neuralops/no_fold.mojo) over i, o or b in ascending order, real and imaginary parts
each its own fold (neuralops/no_fold.mojo, the pinned GEMM contract's fold).
"""
from checks.numerics import ftz, identical_mul
from neuralops.no_fold import NoFold
from pde.pde_body import pde_real_to_complex_point, pde_complex_real_point

comptime SpecPtr = MutPointer[Float32, MutAnyOrigin]


@always_inline
def no_r2c_point(i: Int, src: SpecPtr, dst: SpecPtr):
    """Complex element i = (src[i], 0): the PDE family's body."""
    pde_real_to_complex_point(src, dst, i)


@always_inline
def no_c2r_point(i: Int, src: SpecPtr, dst: SpecPtr):
    """The real part of complex element i: the PDE family's body."""
    pde_complex_real_point(src, dst, i)


@always_inline
def _cmul_re(ar: Float32, ai: Float32, br: Float32, bi: Float32) -> Float32:
    """Re(a b) = ar br - ai bi."""
    return ftz(ftz(identical_mul(ar, br)) - ftz(identical_mul(ai, bi)))


@always_inline
def _cmul_im(ar: Float32, ai: Float32, br: Float32, bi: Float32) -> Float32:
    """Im(a b) = ar bi + ai br."""
    return ftz(ftz(identical_mul(ar, bi)) + ftz(identical_mul(ai, br)))


@always_inline
def _cmulc_re(ar: Float32, ai: Float32, br: Float32, bi: Float32) -> Float32:
    """Re(a conj(b)) = ar br + ai bi."""
    return ftz(ftz(identical_mul(ar, br)) + ftz(identical_mul(ai, bi)))


@always_inline
def _cmulc_im(ar: Float32, ai: Float32, br: Float32, bi: Float32) -> Float32:
    """Im(a conj(b)) = ai br - ar bi."""
    return ftz(ftz(identical_mul(ai, br)) - ftz(identical_mul(ar, bi)))


@always_inline
def no_spec_mul_point(i: Int, x: SpecPtr, w: SpecPtr, y: SpecPtr, batch: Int, cin: Int, cout: Int, n: Int,
                      modes: Int):
    """Complex element (b, o, k) of Y (module docstring): a kept mode k < m is the fold over i of X W; a mirrored
    mode N - k (1 <= k < m) is the conjugate of mode k's fold (the same words, its imaginary part negated); every
    other mode is 0 (hazard row 3: the truncation is an integer test on k)."""
    var row = i // n  # b * cout + o
    var k = i - row * n
    var b = row // cout
    var o = row - b * cout
    var kk = k
    var mirrored = False
    if k >= modes:
        kk = n - k
        mirrored = True
    if kk >= modes or (mirrored and kk == 0):
        y[unsafe_offset=2 * i] = Float32(0)
        y[unsafe_offset=2 * i + 1] = Float32(0)
        return
    var fr = NoFold(cin)
    var fi = NoFold(cin)
    for c in range(cin):  # the input channels, in order
        var xa = 2 * ((b * cin + c) * n + kk)
        var wa = 2 * ((c * cout + o) * modes + kk)
        fr.push(_cmul_re(x[unsafe_offset=xa], x[unsafe_offset=xa + 1], w[unsafe_offset=wa], w[unsafe_offset=wa + 1]))
        fi.push(_cmul_im(x[unsafe_offset=xa], x[unsafe_offset=xa + 1], w[unsafe_offset=wa], w[unsafe_offset=wa + 1]))
    var re = fr.result()
    var im = fi.result()
    y[unsafe_offset=2 * i] = re
    y[unsafe_offset=2 * i + 1] = -im if mirrored else im


@always_inline
def no_spec_grad_point(i: Int, g: SpecPtr, gam: SpecPtr, n: Int, modes: Int, c0: Float32, c1: Float32):
    """Gamma[b, o, k] for k < m from G (complex (B, Cout, N)): mode 0 keeps Re G * c0 (c0 = 1 / N, the word made on
    the host) with imaginary part 0; modes 1 .. m - 1 are G * c1 (c1 = 2 / N), both parts."""
    var row = i // modes
    var k = i - row * modes
    var ga = 2 * (row * n + k)
    if k == 0:
        gam[unsafe_offset=2 * i] = ftz(identical_mul(g[unsafe_offset=ga], c0))
        gam[unsafe_offset=2 * i + 1] = Float32(0)
    else:
        gam[unsafe_offset=2 * i] = ftz(identical_mul(g[unsafe_offset=ga], c1))
        gam[unsafe_offset=2 * i + 1] = ftz(identical_mul(g[unsafe_offset=ga + 1], c1))


@always_inline
def no_spec_dx_point(i: Int, gam: SpecPtr, w: SpecPtr, dx: SpecPtr, cin: Int, cout: Int, n: Int, modes: Int):
    """Complex element (b, i, k) of dX: the fold over o of Gamma conj(W) for k < m, 0 above."""
    var row = i // n  # b * cin + c
    var k = i - row * n
    if k >= modes:
        dx[unsafe_offset=2 * i] = Float32(0)
        dx[unsafe_offset=2 * i + 1] = Float32(0)
        return
    var b = row // cin
    var c = row - b * cin
    var fr = NoFold(cout)
    var fi = NoFold(cout)
    for o in range(cout):  # the output channels, in order
        var ga = 2 * ((b * cout + o) * modes + k)
        var wa = 2 * ((c * cout + o) * modes + k)
        fr.push(_cmulc_re(gam[unsafe_offset=ga], gam[unsafe_offset=ga + 1], w[unsafe_offset=wa], w[unsafe_offset=wa + 1]))
        fi.push(_cmulc_im(gam[unsafe_offset=ga], gam[unsafe_offset=ga + 1], w[unsafe_offset=wa], w[unsafe_offset=wa + 1]))
    dx[unsafe_offset=2 * i] = fr.result()
    dx[unsafe_offset=2 * i + 1] = fi.result()


@always_inline
def no_spec_dw_point(i: Int, gam: SpecPtr, x: SpecPtr, dw: SpecPtr, batch: Int, cin: Int, cout: Int, n: Int,
                     modes: Int):
    """Complex element (i, o, k) of dW: the fold over b of Gamma conj(X)."""
    var row = i // modes  # c * cout + o
    var k = i - row * modes
    var c = row // cout
    var o = row - c * cout
    var fr = NoFold(batch)
    var fi = NoFold(batch)
    for b in range(batch):  # the batch, in order
        var ga = 2 * ((b * cout + o) * modes + k)
        var xa = 2 * ((b * cin + c) * n + k)
        fr.push(_cmulc_re(gam[unsafe_offset=ga], gam[unsafe_offset=ga + 1], x[unsafe_offset=xa], x[unsafe_offset=xa + 1]))
        fi.push(_cmulc_im(gam[unsafe_offset=ga], gam[unsafe_offset=ga + 1], x[unsafe_offset=xa], x[unsafe_offset=xa + 1]))
    dw[unsafe_offset=2 * i] = fr.result()
    dw[unsafe_offset=2 * i + 1] = fi.result()


# ---------------------------------------------------------------- the 2-D layer (lane nf-neural-ops, round 2)
#
# neuraloperator's SpectralConv with n_modes=(m1, m2) over x (B, Cin, H, W): rfft2, the kept modes are the two
# corner blocks k1 in [0, m1) and [H - m1, H) by k2 in [0, m2) (2 m1 <= H, m2 <= W // 2, the door refuses more),
# the weight (Cin, Cout, 2 m1, m2) complex as (..., 2): row r < m1 is k1 = r, row r >= m1 is k1 = H - 2 m1 + r
# (FNO2d's weights1 then weights2). Done on the full complex DFT: Y[k1, k2] = sum_i X W for the kept modes,
# Y[(H - k1) % H, W - k2] = conj(Y[k1, k2]) for 1 <= k2 < m2, every other mode 0; y = the real part of the inverse
# 2-D DFT (scaled 1 / (H W)), which is irfft2 of the kept rfft2 product (the k2 = 0 column is not mirrored, as
# irfft ignores the imaginary part of its first column after the inverse along the first axis).
# The backward: Gamma = G (k2 = 0) or 2 G (k2 >= 1), over H W; dX = sum_o Gamma conj(W) on the kept modes;
# dx = the real part of the unscaled inverse 2-D DFT of dX; dW = sum_b Gamma conj(X).


@always_inline
def _spec2_row(k1: Int, h: Int, m1: Int) -> Int:
    """The weight row of mode k1, or -1 when k1 is in neither corner block."""
    if k1 < m1:
        return k1
    if k1 >= h - m1:
        return k1 - h + 2 * m1
    return -1


@always_inline
def _spec2_k1(r: Int, h: Int, m1: Int) -> Int:
    return r if r < m1 else h - 2 * m1 + r


# THE 3-D LAYER IS THE 2-D ONE OVER FLATTENED ROWS (lane S7, 2027-01-01). n_modes=(m0, m1, m2) over x (B, Cin, D, H, W): the
# kept modes are the four corner blocks of the two leading axes by k2 in [0, m2), the weight (Cin, Cout, 2 m0, 2 m1, m2)
# complex. With h = D H rows k = k0 H + k1 and 2 * (2 m0 m1) weight rows r = r0 (2 m1) + r1, every index of a field, of a
# weight and of Gamma below is the 2-D one; what differs is which row of the weight a mode's row has, and its mirror. So the
# bodies take THREE, and for it `sides` = H * 65536 + m1 (fn_entry and the layer refuse an H of 32768 or more). THREE
# False compiles to the 2-D body of before.


@always_inline
def spec3_sides(h: Int, m1: Int) -> Int:
    """The word `sides` of a 3-D step."""
    return h * 65536 + m1


@always_inline
def _spec_row[THREE: Bool](k: Int, h: Int, m1: Int, sides: Int) -> Int:
    """The weight row of field row k, or -1 outside the corner blocks."""
    comptime if THREE:
        var inner = sides // 65536
        var mi = sides - inner * 65536
        var k0 = k // inner
        var r0 = _spec2_row(k0, h // inner, m1 // (2 * mi))
        var r1 = _spec2_row(k - k0 * inner, inner, mi)
        if r0 < 0 or r1 < 0:
            return -1
        return r0 * 2 * mi + r1
    else:
        return _spec2_row(k, h, m1)


@always_inline
def _spec_k[THREE: Bool](r: Int, h: Int, m1: Int, sides: Int) -> Int:
    """The field row of weight row r."""
    comptime if THREE:
        var inner = sides // 65536
        var mi = sides - inner * 65536
        var r0 = r // (2 * mi)
        return _spec2_k1(r0, h // inner, m1 // (2 * mi)) * inner + _spec2_k1(r - r0 * 2 * mi, inner, mi)
    else:
        return _spec2_k1(r, h, m1)


@always_inline
def _spec_mirror[THREE: Bool](k: Int, h: Int, sides: Int) -> Int:
    """The field row of the conjugate mode: each leading index negated."""
    comptime if THREE:
        var inner = sides // 65536
        var outer = h // inner
        var k0 = k // inner
        return ((outer - k0) % outer) * inner + (inner - (k - k0 * inner)) % inner
    else:
        return (h - k) % h


@always_inline
def _spec2_fold(x: SpecPtr, w: SpecPtr, b: Int, o: Int, k1: Int, k2: Int, r: Int, cin: Int, cout: Int, h: Int,
                wd: Int, m1: Int, m2: Int) -> SIMD[DType.float32, 2]:
    """(re, im) of sum_i X[b, i, k1, k2] W[i, o, r, k2], i in order (two folds)."""
    var fr = NoFold(cin)
    var fi = NoFold(cin)
    for c in range(cin):  # the input channels, in order
        var xa = 2 * (((b * cin + c) * h + k1) * wd + k2)
        var wa = 2 * (((c * cout + o) * 2 * m1 + r) * m2 + k2)
        fr.push(_cmul_re(x[unsafe_offset=xa], x[unsafe_offset=xa + 1], w[unsafe_offset=wa], w[unsafe_offset=wa + 1]))
        fi.push(_cmul_im(x[unsafe_offset=xa], x[unsafe_offset=xa + 1], w[unsafe_offset=wa], w[unsafe_offset=wa + 1]))
    return SIMD[DType.float32, 2](fr.result(), fi.result())


@always_inline
def no_spec2_mul_point[THREE: Bool = False](
    i: Int, x: SpecPtr, w: SpecPtr, y: SpecPtr, batch: Int, cin: Int, cout: Int, h: Int, wd: Int, m1: Int, m2: Int,
    sides: Int = 0,
):
    """Complex element (b, o, k1, k2) of Y (the comment above): a kept mode's fold, a mirrored mode the conjugate
    of its source's fold (the same words), else 0 (integer tests on the mode indices)."""
    var plane = h * wd
    var row = i // plane  # b * cout + o
    var rest = i - row * plane
    var k1 = rest // wd
    var k2 = rest - k1 * wd
    var b = row // cout
    var o = row - b * cout
    y[unsafe_offset=2 * i] = Float32(0)
    y[unsafe_offset=2 * i + 1] = Float32(0)
    if k2 < m2:
        var r = _spec_row[THREE](k1, h, m1, sides)
        if r >= 0:
            var v = _spec2_fold(x, w, b, o, k1, k2, r, cin, cout, h, wd, m1, m2)
            y[unsafe_offset=2 * i] = v[0]
            y[unsafe_offset=2 * i + 1] = v[1]
    elif wd - k2 < m2:
        var s2 = wd - k2
        var s1 = _spec_mirror[THREE](k1, h, sides)
        var r = _spec_row[THREE](s1, h, m1, sides)
        if r >= 0:
            var v = _spec2_fold(x, w, b, o, s1, s2, r, cin, cout, h, wd, m1, m2)
            y[unsafe_offset=2 * i] = v[0]
            y[unsafe_offset=2 * i + 1] = -v[1]


@always_inline
def no_spec2_grad_point[THREE: Bool = False](
    i: Int, g: SpecPtr, gam: SpecPtr, h: Int, wd: Int, m1: Int, m2: Int, c0: Float32, c1: Float32, sides: Int = 0,
):
    """Gamma[b, o, r, k2] = G[b, o, k1(r), k2] times c0 = 1 / (H W) for k2 = 0, c1 = 2 / (H W) above, both parts."""
    var block = 2 * m1 * m2
    var row = i // block
    var rest = i - row * block
    var r = rest // m2
    var k2 = rest - r * m2
    var k1 = _spec_k[THREE](r, h, m1, sides)
    var ga = 2 * ((row * h + k1) * wd + k2)
    var c = c0 if k2 == 0 else c1
    gam[unsafe_offset=2 * i] = ftz(identical_mul(g[unsafe_offset=ga], c))
    gam[unsafe_offset=2 * i + 1] = ftz(identical_mul(g[unsafe_offset=ga + 1], c))


@always_inline
def no_spec2_dx_point[THREE: Bool = False](
    i: Int, gam: SpecPtr, w: SpecPtr, dx: SpecPtr, cin: Int, cout: Int, h: Int, wd: Int, m1: Int, m2: Int, sides: Int = 0,
):
    """Complex element (b, i, k1, k2) of dX: sum_o Gamma conj(W) on the kept modes, 0 elsewhere."""
    var plane = h * wd
    var row = i // plane  # b * cin + c
    var rest = i - row * plane
    var k1 = rest // wd
    var k2 = rest - k1 * wd
    dx[unsafe_offset=2 * i] = Float32(0)
    dx[unsafe_offset=2 * i + 1] = Float32(0)
    if k2 >= m2:
        return
    var r = _spec_row[THREE](k1, h, m1, sides)
    if r < 0:
        return
    var b = row // cin
    var c = row - b * cin
    var fr = NoFold(cout)
    var fi = NoFold(cout)
    for o in range(cout):  # the output channels, in order
        var ga = 2 * (((b * cout + o) * 2 * m1 + r) * m2 + k2)
        var wa = 2 * (((c * cout + o) * 2 * m1 + r) * m2 + k2)
        fr.push(_cmulc_re(gam[unsafe_offset=ga], gam[unsafe_offset=ga + 1], w[unsafe_offset=wa], w[unsafe_offset=wa + 1]))
        fi.push(_cmulc_im(gam[unsafe_offset=ga], gam[unsafe_offset=ga + 1], w[unsafe_offset=wa], w[unsafe_offset=wa + 1]))
    dx[unsafe_offset=2 * i] = fr.result()
    dx[unsafe_offset=2 * i + 1] = fi.result()


@always_inline
def no_spec2_dw_point[THREE: Bool = False](
    i: Int, gam: SpecPtr, x: SpecPtr, dw: SpecPtr, batch: Int, cin: Int, cout: Int, h: Int, wd: Int, m1: Int, m2: Int,
    sides: Int = 0,
):
    """Complex element (i, o, r, k2) of dW: sum_b Gamma conj(X[b, i, k1(r), k2]), b in order."""
    var block = 2 * m1 * m2
    var row = i // block  # c * cout + o
    var rest = i - row * block
    var r = rest // m2
    var k2 = rest - r * m2
    var c = row // cout
    var o = row - c * cout
    var k1 = _spec_k[THREE](r, h, m1, sides)
    var fr = NoFold(batch)
    var fi = NoFold(batch)
    for b in range(batch):  # the batch, in order
        var ga = 2 * (((b * cout + o) * 2 * m1 + r) * m2 + k2)
        var xa = 2 * (((b * cin + c) * h + k1) * wd + k2)
        fr.push(_cmulc_re(gam[unsafe_offset=ga], gam[unsafe_offset=ga + 1], x[unsafe_offset=xa], x[unsafe_offset=xa + 1]))
        fi.push(_cmulc_im(gam[unsafe_offset=ga], gam[unsafe_offset=ga + 1], x[unsafe_offset=xa], x[unsafe_offset=xa + 1]))
    dw[unsafe_offset=2 * i] = fr.result()
    dw[unsafe_offset=2 * i + 1] = fi.result()

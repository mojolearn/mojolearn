# SPDX-License-Identifier: Apache-2.0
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
each its own fold.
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
        y[2 * i] = Float32(0)
        y[2 * i + 1] = Float32(0)
        return
    var fr = NoFold()
    var fi = NoFold()
    for c in range(cin):  # the input channels, in order
        var xa = 2 * ((b * cin + c) * n + kk)
        var wa = 2 * ((c * cout + o) * modes + kk)
        fr.push(_cmul_re(x[xa], x[xa + 1], w[wa], w[wa + 1]))
        fi.push(_cmul_im(x[xa], x[xa + 1], w[wa], w[wa + 1]))
    var re = fr.result()
    var im = fi.result()
    y[2 * i] = re
    y[2 * i + 1] = -im if mirrored else im


@always_inline
def no_spec_grad_point(i: Int, g: SpecPtr, gam: SpecPtr, n: Int, modes: Int, c0: Float32, c1: Float32):
    """Gamma[b, o, k] for k < m from G (complex (B, Cout, N)): mode 0 keeps Re G * c0 (c0 = 1 / N, the word made on
    the host) with imaginary part 0; modes 1 .. m - 1 are G * c1 (c1 = 2 / N), both parts."""
    var row = i // modes
    var k = i - row * modes
    var ga = 2 * (row * n + k)
    if k == 0:
        gam[2 * i] = ftz(identical_mul(g[ga], c0))
        gam[2 * i + 1] = Float32(0)
    else:
        gam[2 * i] = ftz(identical_mul(g[ga], c1))
        gam[2 * i + 1] = ftz(identical_mul(g[ga + 1], c1))


@always_inline
def no_spec_dx_point(i: Int, gam: SpecPtr, w: SpecPtr, dx: SpecPtr, cin: Int, cout: Int, n: Int, modes: Int):
    """Complex element (b, i, k) of dX: the fold over o of Gamma conj(W) for k < m, 0 above."""
    var row = i // n  # b * cin + c
    var k = i - row * n
    if k >= modes:
        dx[2 * i] = Float32(0)
        dx[2 * i + 1] = Float32(0)
        return
    var b = row // cin
    var c = row - b * cin
    var fr = NoFold()
    var fi = NoFold()
    for o in range(cout):  # the output channels, in order
        var ga = 2 * ((b * cout + o) * modes + k)
        var wa = 2 * ((c * cout + o) * modes + k)
        fr.push(_cmulc_re(gam[ga], gam[ga + 1], w[wa], w[wa + 1]))
        fi.push(_cmulc_im(gam[ga], gam[ga + 1], w[wa], w[wa + 1]))
    dx[2 * i] = fr.result()
    dx[2 * i + 1] = fi.result()


@always_inline
def no_spec_dw_point(i: Int, gam: SpecPtr, x: SpecPtr, dw: SpecPtr, batch: Int, cin: Int, cout: Int, n: Int,
                     modes: Int):
    """Complex element (i, o, k) of dW: the fold over b of Gamma conj(X)."""
    var row = i // modes  # c * cout + o
    var k = i - row * modes
    var c = row // cout
    var o = row - c * cout
    var fr = NoFold()
    var fi = NoFold()
    for b in range(batch):  # the batch, in order
        var ga = 2 * ((b * cout + o) * modes + k)
        var xa = 2 * ((b * cin + c) * n + k)
        fr.push(_cmulc_re(gam[ga], gam[ga + 1], x[xa], x[xa + 1]))
        fi.push(_cmulc_im(gam[ga], gam[ga + 1], x[xa], x[xa + 1]))
    dw[2 * i] = fr.result()
    dw[2 * i + 1] = fi.result()

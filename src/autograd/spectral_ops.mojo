# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE KERNELS OF THE SPECTRAL FAMILY ON THE TAPE (lane fft-2, 2026-11-29): the steps of one FFT pass
# (x_fft/fft_body.mojo, the bodies `mojolearn.fft` runs on both of its columns) as tape operations, plus the two
# helpers the backward rules need (a per-term weight and a crop / zero-pad along one axis).
#
# Codes OP_SPX_FIRST..OP_SPX_LAST (7420..7439), a range no other family uses; sequence/dispatch.mojo routes them
# after every other range, so no existing opcode's dispatch changes. Every body is one thread per element (or per
# butterfly) with no order to declare: each writes only its own words from the words it reads, through the one body
# of x_fft/fft_body.mojo, so HostExec and DeviceExec (and the `mojolearn.fft` columns) write the same words.
#
# _SAB is the sabotage arm's kernel (autograd/spectral_api.mojo SPX_SABOTAGE): a recorder launches it only under the
# sabotage switch, chosen at compile time, so the product's kernels are the plain codes' bodies.
from sequence.ops import FP, Args, ld, st, mul
from checks.numerics import ftz
from x_fft.fft_body import (
    FftPtr, fft_stage_point, fft_gather_point, fft_scatter_point, fft_pointwise_point, fft_real_gather_point,
    fft_real_scatter_point, fft_herm_gather_point, fft_herm_scatter_point, c_load, c_store, C32,
)

comptime OP_SPX_GATHER = 7420
comptime OP_SPX_STAGE = 7421
comptime OP_SPX_POINTWISE = 7422
comptime OP_SPX_SCATTER = 7423
comptime OP_SPX_REAL_GATHER = 7424
comptime OP_SPX_REAL_SCATTER = 7425
comptime OP_SPX_HERM_GATHER = 7426
comptime OP_SPX_HERM_SCATTER = 7427
comptime OP_SPX_WEIGHT = 7428
comptime OP_SPX_RESIZE = 7429
comptime OP_SPX_SCATTER_SAB = 7430
comptime OP_SPX_FIRST = 7420
comptime OP_SPX_LAST = 7439


@always_inline
def _p(p: FP) -> FftPtr:
    return p.unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def op_spx_gather(t: Int, a: Args):
    """p0 source, p1 work lines, p2 chirp. i0 src_real, i1 src_len, i2 inner, i3 n, i4 line_len, i5 herm,
    i6 conj_pre, i7 bluestein. Thread t = work element (line x line_len + i)."""
    var line = t // a.i4
    fft_gather_point(_p(a.p0), a.i0 != 0, a.i1, a.i2, _p(a.p1), _p(a.p2), line, t - line * a.i4, a.i3, a.i4,
                     a.i5 != 0, a.i6 != 0, a.i7 != 0)


@always_inline
def op_spx_stage(t: Int, a: Args):
    """p0 source lines, p1 destination lines, p2 twiddles. i0 butterflies per line, i1 line length, i2 radix,
    i3 ns, i4 inverse. Thread t = butterfly (line x per_line + j)."""
    var line = t // a.i0
    fft_stage_point(_p(a.p0), _p(a.p1), _p(a.p2), line, t - line * a.i0, a.i1, a.i2, a.i3, a.i4 != 0)


@always_inline
def op_spx_pointwise(t: Int, a: Args):
    """p0 work lines (in place), p1 the filter spectrum. i0 line_len. Thread t = work element."""
    var line = t // a.i0
    fft_pointwise_point(_p(a.p0), _p(a.p1), line, t - line * a.i0, a.i0)


@always_inline
def op_spx_scatter[CONJ_FLIP: Bool](t: Int, a: Args):
    """p0 work lines, p1 destination, p2 chirp. i0 line_len, i1 keep, i2 inner, i3 bluestein, i4 scaled,
    i5 conj_post, i6 dst_real; f0 1/m, f1 scale. Thread t = output element (line x keep + i). CONJ_FLIP is the
    sabotage arm (every complex output conjugated)."""
    var line = t // a.i1
    var conj = a.i5 != 0
    comptime if CONJ_FLIP:
        conj = not conj
    fft_scatter_point(_p(a.p0), _p(a.p1), _p(a.p2), line, t - line * a.i1, a.i0, a.i1, a.i2, a.i3 != 0, a.f0, a.f1,
                      a.i4 != 0, conj, a.i6 != 0)


@always_inline
def op_spx_real_gather(t: Int, a: Args):
    """p0 real source, p1 work lines, p2 chirp. i0 src_len, i1 inner, i2 h, i3 line_len, i4 bluestein."""
    var line = t // a.i3
    fft_real_gather_point(_p(a.p0), a.i0, a.i1, _p(a.p1), _p(a.p2), line, t - line * a.i3, a.i2, a.i3, a.i4 != 0)


@always_inline
def op_spx_real_scatter(t: Int, a: Args):
    """p0 work lines, p1 destination, p2 chirp, p3 real twiddles. i0 h, i1 line_len, i2 keep, i3 inner,
    i4 bluestein, i5 scaled, i6 conj_out; f0 1/m, f1 scale."""
    var line = t // a.i2
    fft_real_scatter_point(_p(a.p0), _p(a.p1), _p(a.p2), _p(a.p3), line, t - line * a.i2, a.i0, a.i1, a.i2, a.i3,
                           a.i4 != 0, a.f0, a.f1, a.i5 != 0, a.i6 != 0)


@always_inline
def op_spx_herm_gather(t: Int, a: Args):
    """p0 source, p1 work lines, p2 chirp, p3 real twiddles. i0 src_real, i1 src_len, i2 inner, i3 h,
    i4 line_len, i5 conj_pre, i6 bluestein."""
    var line = t // a.i4
    fft_herm_gather_point(_p(a.p0), a.i0 != 0, a.i1, a.i2, _p(a.p1), _p(a.p2), _p(a.p3), line, t - line * a.i4, a.i3,
                          a.i4, a.i5 != 0, a.i6 != 0)


@always_inline
def op_spx_herm_scatter(t: Int, a: Args):
    """p0 work lines, p1 real destination, p2 chirp. i0 line_len, i1 keep, i2 inner, i3 bluestein, i4 scaled;
    f0 1/m, f1 scale."""
    var line = t // a.i1
    fft_herm_scatter_point(_p(a.p0), _p(a.p1), _p(a.p2), line, t - line * a.i1, a.i0, a.i1, a.i2, a.i3 != 0, a.f0,
                           a.f1, a.i4 != 0)


@always_inline
def op_spx_weight(t: Int, a: Args):
    """p0 complex source, p1 complex destination (may be p0). i0 the axis length h, i1 inner, i2 the transform
    length n; f0 the factor. Thread t = complex element: term k = (t / inner) mod h is multiplied by f0 unless it
    is the zero-frequency term or (even n) the Nyquist term, which keep their words. The factor is 0.5 or 2: an
    exact power-of-two product."""
    var k = (t // a.i1) % a.i0
    var v = c_load(_p(a.p0), t)
    if k != 0 and 2 * k != a.i2:
        v = C32(mul(v[0], a.f0), mul(v[1], a.f0))
    c_store(_p(a.p1), t, v)


@always_inline
def op_spx_resize(t: Int, a: Args):
    """p0 source, p1 destination. i0 source axis length, i1 destination axis length, i2 inner (in words: a
    complex array counts its pair), so element t = (o, i, q) of the destination is the source's (o, i, q) when
    i < i0, else +0. Thread t = destination word."""
    var per = a.i1 * a.i2
    var o = t // per
    var r = t - o * per
    var i = r // a.i2
    var q = r - i * a.i2
    var v = Float32(0)
    if i < a.i0:
        v = ld(a.p0, (o * a.i0 + i) * a.i2 + q)
    st(a.p1, t, v)


# ---------------------------------------------------------------- AFNO2D's spectral MLP (autograd/spectral_afno.mojo)
# The block-diagonal complex two-layer MLP of FourCastNet's AFNO2D on the rfft2 modes, its soft shrink, and their
# VJPs. Shared integer words of every AFNO kernel: i0 positions P (= B x H x Wf), i1 blocks, i2 block size,
# i3 hidden size per block, i4 H, i5 Wf, i6 r0, i7 r1, i8 c1: the kept modes are the rows r0 <= h < r1 and the
# columns w < c1 (FourCastNet's hard thresholding); every other mode's output and gradients are +0. Complex values
# are (re, im) pairs; the weights are (2, blocks, in, out): plane 0 the real parts, plane 1 the imaginary parts.
# Every fold runs over its index ascending in one fixed order; one thread writes only its own words.
comptime OP_SPX_AFNO_L1 = 7431
comptime OP_SPX_AFNO_L2 = 7432
comptime OP_SPX_AFNO_G2 = 7433
comptime OP_SPX_AFNO_G1 = 7434
comptime OP_SPX_AFNO_GX = 7435
comptime OP_SPX_AFNO_GW = 7436
comptime OP_SPX_AFNO_GB = 7437


@always_inline
def _afno_kept(pos: Int, a: Args) -> Bool:
    var w = pos % a.i5
    var h = (pos // a.i5) % a.i4
    return h >= a.i6 and h < a.i7 and w < a.i8


@always_inline
def op_spx_afno_l1(t: Int, a: Args):
    """p0 modes x (P, blocks x bs complex), p1 w1 (2, blocks, bs, hd), p2 b1 (2, blocks, hd), p3 o1 (P, blocks x hd
    complex). Thread t = (pos, block, j): o1 = relu(x_block w1 + b1) per part (re: sum_i xr w1r - xi w1i; im:
    sum_i xi w1r + xr w1i, ascending i, then + b1)."""
    var nb = a.i1
    var bs = a.i2
    var hd = a.i3
    var j = t % hd
    var blk = (t // hd) % nb
    var pos = t // (hd * nb)
    var re = Float32(0)
    var im = Float32(0)
    if _afno_kept(pos, a):
        var plane = nb * bs * hd
        for i in range(bs):  # the fold over the block's inputs, ascending
            var xc = 2 * ((pos * nb + blk) * bs + i)
            var xr = ld(a.p0, xc)
            var xi = ld(a.p0, xc + 1)
            var wi = (blk * bs + i) * hd + j
            var wr = ld(a.p1, wi)
            var wm = ld(a.p1, plane + wi)
            re = ftz(re + ftz(mul(xr, wr) - mul(xi, wm)))
            im = ftz(im + ftz(mul(xi, wr) + mul(xr, wm)))
        re = ftz(re + ld(a.p2, blk * hd + j))
        im = ftz(im + ld(a.p2, nb * hd + blk * hd + j))
        re = re if re > Float32(0) else Float32(0)
        im = im if im > Float32(0) else Float32(0)
    var oc = 2 * ((pos * nb + blk) * hd + j)
    st(a.p3, oc, re)
    st(a.p3, oc + 1, im)


@always_inline
def _shrink(v: Float32, lam: Float32) -> Float32:
    if v > lam:
        return ftz(v - lam)
    if v < -lam:
        return ftz(v + lam)
    return Float32(0)


@always_inline
def op_spx_afno_l2(t: Int, a: Args):
    """p0 o1, p1 w2 (2, blocks, hd, bs), p2 b2 (2, blocks, bs), p3 o2 (kept for the VJP), p4 y; f0 the shrink
    threshold. Thread t = (pos, block, c): o2 = o1_block w2 + b2 (the complex product of layer 1's form), y its
    soft shrink per part."""
    var nb = a.i1
    var bs = a.i2
    var hd = a.i3
    var c = t % bs
    var blk = (t // bs) % nb
    var pos = t // (bs * nb)
    var re = Float32(0)
    var im = Float32(0)
    if _afno_kept(pos, a):
        var plane = nb * hd * bs
        for j in range(hd):  # the fold over the block's hidden units, ascending
            var oc = 2 * ((pos * nb + blk) * hd + j)
            var o_r = ld(a.p0, oc)
            var o_i = ld(a.p0, oc + 1)
            var wi = (blk * hd + j) * bs + c
            var wr = ld(a.p1, wi)
            var wm = ld(a.p1, plane + wi)
            re = ftz(re + ftz(mul(o_r, wr) - mul(o_i, wm)))
            im = ftz(im + ftz(mul(o_i, wr) + mul(o_r, wm)))
        re = ftz(re + ld(a.p2, blk * bs + c))
        im = ftz(im + ld(a.p2, nb * bs + blk * bs + c))
    var yc = 2 * ((pos * nb + blk) * bs + c)
    st(a.p3, yc, re)
    st(a.p3, yc + 1, im)
    if _afno_kept(pos, a):
        st(a.p4, yc, _shrink(re, a.f0))
        st(a.p4, yc + 1, _shrink(im, a.f0))
    else:
        st(a.p4, yc, Float32(0))
        st(a.p4, yc + 1, Float32(0))


@always_inline
def op_spx_afno_g2(t: Int, a: Args):
    """p0 upstream gy, p1 o2, p2 g2; f0 the threshold. Thread t = one word: gy where |o2| > threshold at a kept
    mode, else +0 (the soft shrink's derivative)."""
    var pos = (t // 2) // (a.i1 * a.i2)
    var v = Float32(0)
    if _afno_kept(pos, a):
        var o = ld(a.p1, t)
        if o > a.f0 or o < -a.f0:
            v = ld(a.p0, t)
    st(a.p2, t, v)


@always_inline
def op_spx_afno_g1(t: Int, a: Args):
    """p0 g2, p1 w2, p2 o1, p3 g1. Thread t = (pos, block, j): the gradient of o1 (re: sum_c g2r w2r + g2i w2i;
    im: sum_c g2i w2r - g2r w2i, ascending c), times relu's derivative (o1 > 0) per part; +0 off the kept modes."""
    var nb = a.i1
    var bs = a.i2
    var hd = a.i3
    var j = t % hd
    var blk = (t // hd) % nb
    var pos = t // (hd * nb)
    var re = Float32(0)
    var im = Float32(0)
    var oc = 2 * ((pos * nb + blk) * hd + j)
    if _afno_kept(pos, a):
        var plane = nb * hd * bs
        for c in range(bs):  # the fold over the block's outputs, ascending
            var gc = 2 * ((pos * nb + blk) * bs + c)
            var gr = ld(a.p0, gc)
            var gi = ld(a.p0, gc + 1)
            var wi = (blk * hd + j) * bs + c
            var wr = ld(a.p1, wi)
            var wm = ld(a.p1, plane + wi)
            re = ftz(re + ftz(mul(gr, wr) + mul(gi, wm)))
            im = ftz(im + ftz(mul(gi, wr) - mul(gr, wm)))
        if not (ld(a.p2, oc) > Float32(0)):
            re = Float32(0)
        if not (ld(a.p2, oc + 1) > Float32(0)):
            im = Float32(0)
    st(a.p3, oc, re)
    st(a.p3, oc + 1, im)


@always_inline
def op_spx_afno_gx(t: Int, a: Args):
    """p0 g1, p1 w1, p2 gx. Thread t = (pos, block, i): the gradient of the modes (re: sum_j g1r w1r + g1i w1i;
    im: sum_j g1i w1r - g1r w1i, ascending j); +0 off the kept modes."""
    var nb = a.i1
    var bs = a.i2
    var hd = a.i3
    var i = t % bs
    var blk = (t // bs) % nb
    var pos = t // (bs * nb)
    var re = Float32(0)
    var im = Float32(0)
    if _afno_kept(pos, a):
        var plane = nb * bs * hd
        for j in range(hd):  # the fold over the block's hidden units, ascending
            var gc = 2 * ((pos * nb + blk) * hd + j)
            var gr = ld(a.p0, gc)
            var gi = ld(a.p0, gc + 1)
            var wi = (blk * bs + i) * hd + j
            var wr = ld(a.p1, wi)
            var wm = ld(a.p1, plane + wi)
            re = ftz(re + ftz(mul(gr, wr) + mul(gi, wm)))
            im = ftz(im + ftz(mul(gi, wr) - mul(gr, wm)))
    var xc = 2 * ((pos * nb + blk) * bs + i)
    st(a.p2, xc, re)
    st(a.p2, xc + 1, im)


# THE PARAMETER FOLDS OVER THE POSITIONS (lane devices-gaps-b, 2026-11-29): a weight or bias gradient cell sums its
# terms over every position P (B x H x Wf, up to millions), and one thread per cell folding all of them left a bias
# gradient (blocks x d cells) on a few hundred threads. Now two levels in one fixed order on every column: the
# positions in `afno_fold_chunks` consecutive chunks of `afno_fold_span` (a function of P and the cell count only:
# at least AFNO_FOLD_MIN positions a chunk, at most AFNO_FOLD_WORDS partial words in all), one thread per (chunk,
# cell) folding its chunk ascending from +0 (GW, GB), then one thread per cell folding the chunk partials ascending
# from +0 (FOLD). One chunk (P <= AFNO_FOLD_MIN, or a weight too large to split) is the old single fold's words.
comptime OP_SPX_AFNO_FOLD = 7438
comptime AFNO_FOLD_MIN = 256
comptime AFNO_FOLD_WORDS = 1 << 24


@always_inline
def afno_fold_chunks(positions: Int, cells: Int) -> Int:
    """The chunk count of a parameter fold of `cells` complex cells over `positions` positions."""
    var by_len = (positions + AFNO_FOLD_MIN - 1) // AFNO_FOLD_MIN
    var by_mem = AFNO_FOLD_WORDS // max(2 * cells, 1)
    return max(min(by_len, by_mem), 1)


@always_inline
def afno_fold_span(positions: Int, chunks: Int) -> Int:
    """Positions per chunk (the last chunk takes the rest)."""
    return (positions + chunks - 1) // chunks


@always_inline
def op_spx_afno_gw(t: Int, a: Args):
    """p0 the layer's output gradient g (P, blocks x dout complex), p1 the layer's input u (P, blocks x din
    complex), p2 the chunk partials (chunks, 2, blocks, din, dout); i9 din, i10 dout, i11 the chunk count. Thread
    t = (chunk, block, i, o): over the chunk's positions ascending, re += g_r u_r + g_i u_i and im += g_i u_r -
    g_r u_i (the conjugate product: the weight of u -> g is complex). Off-mode positions contribute their +0
    gradients. OP_SPX_AFNO_FOLD folds the partials into the weight gradient."""
    var din = a.i9
    var dout = a.i10
    var nb = a.i1
    var cells = nb * din * dout
    var c = t // cells
    var cell = t - c * cells
    var o = cell % dout
    var i = (cell // dout) % din
    var blk = cell // (dout * din)
    var span = afno_fold_span(a.i0, a.i11)
    var re = Float32(0)
    var im = Float32(0)
    for pos in range(c * span, min((c + 1) * span, a.i0)):  # the fold over the chunk's positions, ascending
        var gc = 2 * ((pos * nb + blk) * dout + o)
        var uc = 2 * ((pos * nb + blk) * din + i)
        var gr = ld(a.p0, gc)
        var gi = ld(a.p0, gc + 1)
        var ur = ld(a.p1, uc)
        var ui = ld(a.p1, uc + 1)
        re = ftz(re + ftz(mul(gr, ur) + mul(gi, ui)))
        im = ftz(im + ftz(mul(gi, ur) - mul(gr, ui)))
    st(a.p2, 2 * c * cells + cell, re)
    st(a.p2, (2 * c + 1) * cells + cell, im)


@always_inline
def op_spx_afno_gb(t: Int, a: Args):
    """p0 the layer's output gradient g (P, blocks x d complex), p1 the chunk partials (chunks, 2, blocks, d); i9 d,
    i11 the chunk count. Thread t = (chunk, block, k): the sums over the chunk's positions, ascending, of g's
    parts. OP_SPX_AFNO_FOLD folds the partials into the bias gradient."""
    var d = a.i9
    var nb = a.i1
    var cells = nb * d
    var c = t // cells
    var cell = t - c * cells
    var span = afno_fold_span(a.i0, a.i11)
    var re = Float32(0)
    var im = Float32(0)
    for pos in range(c * span, min((c + 1) * span, a.i0)):  # the fold over the chunk's positions, ascending
        var gc = 2 * (pos * nb * d + cell)
        re = ftz(re + ld(a.p0, gc))
        im = ftz(im + ld(a.p0, gc + 1))
    st(a.p1, 2 * c * cells + cell, re)
    st(a.p1, (2 * c + 1) * cells + cell, im)


@always_inline
def op_spx_afno_fold(t: Int, a: Args):
    """p0 the chunk partials (chunks, 2, cells), p1 the gradient (2, cells); i0 cells, i1 chunks. Thread t = cell:
    the real and the imaginary partials over the chunks, ascending from +0."""
    var cells = a.i0
    var re = Float32(0)
    var im = Float32(0)
    for c in range(a.i1):  # the fold over the chunks, ascending
        re = ftz(re + ld(a.p0, 2 * c * cells + t))
        im = ftz(im + ld(a.p0, (2 * c + 1) * cells + t))
    st(a.p1, t, re)
    st(a.p1, cells + t, im)


@always_inline
def apply_spectral[OP: Int](t: Int, a: Args):
    comptime if OP == OP_SPX_GATHER:
        op_spx_gather(t, a)
    elif OP == OP_SPX_STAGE:
        op_spx_stage(t, a)
    elif OP == OP_SPX_POINTWISE:
        op_spx_pointwise(t, a)
    elif OP == OP_SPX_SCATTER:
        op_spx_scatter[False](t, a)
    elif OP == OP_SPX_REAL_GATHER:
        op_spx_real_gather(t, a)
    elif OP == OP_SPX_REAL_SCATTER:
        op_spx_real_scatter(t, a)
    elif OP == OP_SPX_HERM_GATHER:
        op_spx_herm_gather(t, a)
    elif OP == OP_SPX_HERM_SCATTER:
        op_spx_herm_scatter(t, a)
    elif OP == OP_SPX_WEIGHT:
        op_spx_weight(t, a)
    elif OP == OP_SPX_RESIZE:
        op_spx_resize(t, a)
    elif OP == OP_SPX_SCATTER_SAB:
        op_spx_scatter[True](t, a)
    elif OP == OP_SPX_AFNO_L1:
        op_spx_afno_l1(t, a)
    elif OP == OP_SPX_AFNO_L2:
        op_spx_afno_l2(t, a)
    elif OP == OP_SPX_AFNO_G2:
        op_spx_afno_g2(t, a)
    elif OP == OP_SPX_AFNO_G1:
        op_spx_afno_g1(t, a)
    elif OP == OP_SPX_AFNO_GX:
        op_spx_afno_gx(t, a)
    elif OP == OP_SPX_AFNO_GW:
        op_spx_afno_gw(t, a)
    elif OP == OP_SPX_AFNO_GB:
        op_spx_afno_gb(t, a)
    elif OP == OP_SPX_AFNO_FOLD:
        op_spx_afno_fold(t, a)

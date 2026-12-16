# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# AFNO2D's spectral MLP node: its launches forward and its VJP (lane fft-2, 2026-11-29; autograd/spectral_afno.mojo
# makes the block, autograd/spectral_api.mojo SpectralRules answers the node's tag 206 with saved kind SPX_AFNO_KIND
# by `afno_mlp_backward`). The kernels are autograd/spectral_ops.mojo OP_SPX_AFNO_*.
from sequence.exec_trait import Exec
from sequence.ops import FP, Args
from autograd.spectral_ops import (
    OP_SPX_AFNO_L1, OP_SPX_AFNO_L2, OP_SPX_AFNO_G2, OP_SPX_AFNO_G1, OP_SPX_AFNO_GX, OP_SPX_AFNO_GW, OP_SPX_AFNO_GB,
    OP_SPX_AFNO_FOLD, afno_fold_chunks,
)

#: The saved kind word of the MLP node (the transforms are kinds 0..3).
comptime SPX_AFNO_KIND = 4


def afno_args(positions: Int, blocks: Int, bs: Int, hd: Int, h: Int, wf: Int, r0: Int, r1: Int, c1: Int,
              threshold: Float32) -> Args:
    """The kernels' shared words (autograd/spectral_ops.mojo, the AFNO note)."""
    var a = Args()
    a.i0 = positions
    a.i1 = blocks
    a.i2 = bs
    a.i3 = hd
    a.i4 = h
    a.i5 = wf
    a.i6 = r0
    a.i7 = r1
    a.i8 = c1
    a.f0 = threshold
    return a


def afno_saved_words(a: Args) -> Args:
    """The node's saved words: the shared words moved up one slot behind the kind (i0 SPX_AFNO_KIND)."""
    var s = Args()
    s.i0 = SPX_AFNO_KIND
    s.i1 = a.i0
    s.i2 = a.i1
    s.i3 = a.i2
    s.i4 = a.i3
    s.i5 = a.i4
    s.i6 = a.i5
    s.i7 = a.i6
    s.i8 = a.i7
    s.i9 = a.i8
    s.f0 = a.f0
    return s


def _from_saved(s: Args) -> Args:
    return afno_args(s.i1, s.i2, s.i3, s.i4, s.i5, s.i6, s.i7, s.i8, s.i9, s.f0)


def afno_mlp_forward[E: Exec](mut ex: E, base: Args, x: FP, w1: FP, b1: FP, w2: FP, b2: FP, o1: FP, o2: FP,
                              y: FP) raises:
    """Layer 1 (relu) into o1, layer 2 into o2 and its soft shrink into y: two launches over every mode."""
    var a = base
    a.p0 = x
    a.p1 = w1
    a.p2 = b1
    a.p3 = o1
    ex.launch[OP_SPX_AFNO_L1](a, base.i0 * base.i1 * base.i3)
    var c = base
    c.p0 = o1
    c.p1 = w2
    c.p2 = b2
    c.p3 = o2
    c.p4 = y
    ex.launch[OP_SPX_AFNO_L2](c, base.i0 * base.i1 * base.i2)


def afno_mlp_backward[E: Exec](mut ex: E, saved: Args, upstream: FP, inputs: List[FP], gradients: List[FP]) raises:
    """The VJP into the five destinations (modes, w1, b1, w2, b2), each written in full: the shrink's mask, layer
    2's input gradient with relu's mask, layer 1's input gradient, and the four parameter folds over every
    position."""
    var base = _from_saved(saved)
    var p = base.i0
    var nb = base.i1
    var bs = base.i2
    var hd = base.i3
    var o1 = saved.p0
    var o2 = saved.p1
    var g2 = ex.alloc(2 * p * nb * bs)
    var g1 = ex.alloc(2 * p * nb * hd)
    var a = base
    a.p0 = upstream
    a.p1 = o2
    a.p2 = g2
    ex.launch[OP_SPX_AFNO_G2](a, 2 * p * nb * bs)
    var b = base
    b.p0 = g2
    b.p1 = inputs[3]
    b.p2 = o1
    b.p3 = g1
    ex.launch[OP_SPX_AFNO_G1](b, p * nb * hd)
    var c = base
    c.p0 = g1
    c.p1 = inputs[1]
    c.p2 = gradients[0]
    ex.launch[OP_SPX_AFNO_GX](c, p * nb * bs)
    # the four parameter folds, two levels each (autograd/spectral_ops.mojo, the fold note): the chunk partials
    # into one scratch sized for the largest, then the fold of each into its destination
    var w_cells = nb * bs * hd
    var w_chunks = afno_fold_chunks(p, w_cells)
    var b1_chunks = afno_fold_chunks(p, nb * hd)
    var b2_chunks = afno_fold_chunks(p, nb * bs)
    var part_words = max(2 * w_chunks * w_cells, max(2 * b1_chunks * nb * hd, 2 * b2_chunks * nb * bs))
    var part = ex.alloc(part_words)
    var d = base
    d.p0 = g1
    d.p1 = inputs[0]
    d.p2 = part
    d.i9 = bs
    d.i10 = hd
    d.i11 = w_chunks
    ex.launch[OP_SPX_AFNO_GW](d, w_chunks * w_cells)
    _afno_fold(ex, part, gradients[1], w_cells, w_chunks)
    var e = base
    e.p0 = g1
    e.p1 = part
    e.i9 = hd
    e.i11 = b1_chunks
    ex.launch[OP_SPX_AFNO_GB](e, b1_chunks * nb * hd)
    _afno_fold(ex, part, gradients[2], nb * hd, b1_chunks)
    var f = base
    f.p0 = g2
    f.p1 = o1
    f.p2 = part
    f.i9 = hd
    f.i10 = bs
    f.i11 = w_chunks
    ex.launch[OP_SPX_AFNO_GW](f, w_chunks * w_cells)
    _afno_fold(ex, part, gradients[3], w_cells, w_chunks)
    var g = base
    g.p0 = g2
    g.p1 = part
    g.i9 = bs
    g.i11 = b2_chunks
    ex.launch[OP_SPX_AFNO_GB](g, b2_chunks * nb * bs)
    _afno_fold(ex, part, gradients[4], nb * bs, b2_chunks)
    ex.free(part)
    ex.free(g2)
    ex.free(g1)


def _afno_fold[E: Exec](mut ex: E, part: FP, dst: FP, cells: Int, chunks: Int) raises:
    """The second level of a parameter fold: each cell's chunk partials into `dst` (2, cells)."""
    var a = Args()
    a.p0 = part
    a.p1 = dst
    a.i0 = cells
    a.i1 = chunks
    ex.launch[OP_SPX_AFNO_FOLD](a, cells)

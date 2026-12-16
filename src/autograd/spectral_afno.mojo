# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# FOURCASTNET'S AFNO2D BLOCK ON THE TAPE (lane fft-2, 2026-11-29): the adaptive Fourier neural operator mixer of
# Guibas et al. (2021) as FourCastNet's `AFNO2D.forward` computes it, for an input x of shape (B, H, W, C):
#   modes = rfft2(x, axes (1, 2), norm "ortho")                     (B, H, W // 2 + 1, C) complex
#   per block of C / num_blocks channels, at the kept modes (rows total - kept <= h < total + kept, columns
#   w < kept, total = H // 2 + 1, kept = int(total x hard_thresholding_fraction)):
#     o1 = relu(modes w1 + b1)   (relu of the real and imaginary parts, a complex product per block)
#     o2 = o1 w2 + b2
#     y  = softshrink(o2, sparsity_threshold)                       (every other mode: 0)
#   out = irfft2(y, s = (H, W), axes (1, 2), norm "ortho") + x
# w1 (2, num_blocks, block_size, block_size x hidden_size_factor), b1 (2, num_blocks, block_size x factor),
# w2 (2, num_blocks, block_size x factor, block_size), b2 (2, num_blocks, block_size): plane 0 the real parts,
# plane 1 the imaginary parts (FourCastNet's parameter shapes). The transforms are autograd/spectral_api.mojo's
# (their rules are the transforms' adjoints); the MLP is one custom node (tag 206, saved kind SPX_AFNO_KIND) whose
# rule is autograd/spectral_afno_rules.mojo; the residual is the tape's add. Every fold has one fixed order.
from sequence.exec_trait import Exec
from autograd.tape import Tape, Tensor
from autograd.rankn import ShapeN
from autograd.rankn_api import rn_as_shape
from autograd.spectral_api import spx_transform, SPX_TAG, SPX_RFFT, SPX_IRFFT, SPX_NORM_ORTHO
from autograd.spectral_afno_rules import afno_args, afno_saved_words, afno_mlp_forward


def _need_shape(tape: Tape, t: Tensor, want: List[Int], what: String) raises:
    var got = tape.shape_of(t).dims()
    var same = len(got) == len(want)
    if same:
        for i in range(len(want)):  # driver-loop: over the parameter's axes (at most 4)
            if got[i] != want[i]:
                same = False
    if not same:
        var text = String("(")
        for i in range(len(want)):  # driver-loop: over the parameter's axes (at most 4)
            text += String(want[i]) + (", " if i + 1 < len(want) else "")
        raise Error("ValueError: ops: afno2d: " + what + " must have shape " + text + ")")


def afno2d_forward[E: Exec](
    mut tape: Tape, mut ex: E, x: Tensor, w1: Tensor, b1: Tensor, w2: Tensor, b2: Tensor, num_blocks: Int,
    sparsity_threshold: Float32, hard_thresholding_fraction: Float32,
) raises -> Tensor:
    """The block (module note) on x (B, H, W, C) with its four parameter tensors."""
    var xs = tape.shape_of(x)
    if xs.ndim != 4:
        raise Error("ValueError: ops: afno2d: x must have shape (B, H, W, C)")
    var bsz = xs.d[0]
    var h = xs.d[1]
    var w = xs.d[2]
    var c = xs.d[3]
    if num_blocks < 1 or c % num_blocks != 0:
        raise Error("ValueError: ops: afno2d: hidden_size " + String(c) + " should be divisible by num_blocks "
                    + String(num_blocks))
    if not (sparsity_threshold >= Float32(0)):
        raise Error("ValueError: ops: afno2d: sparsity_threshold must be non-negative")
    if not (hard_thresholding_fraction >= Float32(0) and hard_thresholding_fraction <= Float32(1)):
        raise Error("ValueError: ops: afno2d: hard_thresholding_fraction must be between 0 and 1")
    var bs = c // num_blocks
    var ws = tape.shape_of(w1)
    if ws.ndim != 4 or ws.d[2] != bs:
        raise Error("ValueError: ops: afno2d: w1 must have shape (2, num_blocks, block_size, hidden)")
    var hd = ws.d[3]
    _need_shape(tape, w1, [2, num_blocks, bs, hd], "w1")
    _need_shape(tape, b1, [2, num_blocks, hd], "b1")
    _need_shape(tape, w2, [2, num_blocks, hd, bs], "w2")
    _need_shape(tape, b2, [2, num_blocks, bs], "b2")
    var wf = w // 2 + 1
    var total = h // 2 + 1
    # FourCastNet: kept_modes = int(total_modes * hard_thresholding_fraction), formed in float64 here
    var kept = Int(Float64(total) * Float64(hard_thresholding_fraction))
    var r0 = max(total - kept, 0)
    var r1 = min(total + kept, h)
    var c1 = min(kept, wf)
    var modes = spx_transform(tape, ex, SPX_RFFT, x, [1, 2], [h, w], SPX_NORM_ORTHO)
    var positions = bsz * h * wf
    var base = afno_args(positions, num_blocks, bs, hd, h, wf, r0, r1, c1, sparsity_threshold)
    var o1 = tape.reserve(ex, 2 * positions * num_blocks * hd)
    var o2 = tape.reserve(ex, 2 * positions * c)
    var y = tape.reserve(ex, 2 * positions * c)
    var mp = tape.value_of(ex, modes)
    var w1p = tape.value_of(ex, w1)
    var b1p = tape.value_of(ex, b1)
    var w2p = tape.value_of(ex, w2)
    var b2p = tape.value_of(ex, b2)
    afno_mlp_forward(ex, base, mp, w1p, b1p, w2p, b2p, o1, o2, y)
    var saved = afno_saved_words(base)
    saved.p0 = o1
    saved.p1 = o2
    var modes_shape = tape.shape_of(modes)
    var mixed = tape.custom_nd(ex, [modes, w1, b1, w2, b2], y, modes_shape, SPX_TAG, saved)
    var back = spx_transform(tape, ex, SPX_IRFFT, mixed, [1, 2], [h, w], SPX_NORM_ORTHO)
    var summed = tape.add(ex, back, x)
    return rn_as_shape(tape, ex, summed, xs)

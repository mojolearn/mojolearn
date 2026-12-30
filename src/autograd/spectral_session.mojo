# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE SPECTRAL FAMILY'S SESSION OPERATIONS (lane fft-2, 2026-11-29): session codes 260..269, routed from
# autograd/ops_api.mojo after every other family's range (after the special functions' 240..249 and the codes
# 250..259 lane scvi-2 holds), so no existing operation pays a compare.
#
#   260 fft(x)    261 ifft(x)    262 rfft(x)    263 irfft(x)      autograd/spectral_api.mojo spx_transform
#       ints [norm, axes count (-1: every axis), axes..., lengths count, lengths...] (-1 length: the input's)
#   264 afno2d(x, w1, b1, w2, b2)                                  autograd/spectral_afno.mojo afno2d_forward
#       ints [num_blocks]; floats [sparsity_threshold, hard_thresholding_fraction]
#   265 .. 268 the adjoint of 260 .. 263 over one axis             autograd/spectral_api.mojo spx_adjoint
#       ints [norm, axis, length, the logical dims of the transform's input...]; floats the three numbers of the pass's
#       derivative (x_fft/fft_rule.mojo `fft_adjoint_pass`); the tensor is the gradient of the transform's output. No public method: the backward programs of the fft functions hold it
#       (signal/rules_linear.mojo), so those functions and the operations above have one derivative.
# 269 reserved.
from sequence.exec_trait import Exec
from autograd.tape import Tape, Tensor
from autograd.spectral_api import (
    spx_transform, spx_adjoint, spx_name, SPX_FFT, SPX_IRFFT, SPX_MAX_AXES,
)
from autograd.spectral_afno import afno2d_forward

comptime OPS_SPX_FFT = 260
comptime OPS_SPX_RFFT = 262
comptime OPS_SPX_IRFFT = 263
comptime OPS_SPX_AFNO2D = 264
comptime OPS_SPX_ADJOINT = 265
comptime OPS_SPX_ADJOINT_LAST = 268
comptime OPS_SPX_FIRST = 260
comptime OPS_SPX_LAST = 269


def spx_session_name(code: Int) -> String:
    if code >= OPS_SPX_FFT and code <= OPS_SPX_IRFFT:
        return spx_name(code - OPS_SPX_FFT)
    if code == OPS_SPX_AFNO2D:
        return "afno2d"
    if code >= OPS_SPX_ADJOINT and code <= OPS_SPX_ADJOINT_LAST:
        return spx_name(code - OPS_SPX_ADJOINT) + " adjoint"
    return "op_" + String(code)


def spx_session_op[E: Exec](
    mut tape: Tape, mut ex: E, code: Int, x: List[Tensor], ints: List[Int], fs: List[Float32],
) raises -> Tensor:
    var name = spx_session_name(code)
    if code >= OPS_SPX_FFT and code <= OPS_SPX_IRFFT:
        if len(x) != 1 or len(fs) != 0 or len(ints) < 3:
            raise Error("ValueError: ops: " + name + " takes one tensor and its axis words")
        var norm = ints[0]
        var ka = ints[1]
        var at = 2
        var axes = List[Int]()
        var every = ka == -1
        if ka < -1 or ka > SPX_MAX_AXES or len(ints) < at + max(ka, 0) + 1:
            raise Error("ValueError: ops: " + name + ": malformed axis words")
        for i in range(max(ka, 0)):  # driver-loop: over the named axes (at most 3)
            axes.append(ints[at + i])
        at += max(ka, 0)
        var ks = ints[at]
        at += 1
        if ks < 0 or ks > SPX_MAX_AXES or len(ints) != at + ks:
            raise Error("ValueError: ops: " + name + ": malformed length words")
        var s = List[Int]()
        for i in range(ks):  # driver-loop: over the given lengths (at most 3)
            s.append(ints[at + i])
        if every:
            # every logical axis (torch's fftn with dim=None and s=None)
            var shape = tape.shape_of(x[0])
            var rank = shape.ndim - (0 if code == OPS_SPX_RFFT else 1)
            if rank > SPX_MAX_AXES:
                raise Error("ValueError: ops: " + name + ": at most 3 axes per transform; name them with dim")
            for i in range(rank):  # driver-loop: over the tensor's logical axes
                axes.append(i)
        return spx_transform(tape, ex, code - OPS_SPX_FFT, x[0], axes, s, norm)
    if code == OPS_SPX_AFNO2D:
        if len(x) != 5 or len(ints) != 1 or len(fs) != 2:
            raise Error("ValueError: ops: afno2d takes (x, w1, b1, w2, b2), num_blocks and two floats")
        return afno2d_forward(tape, ex, x[0], x[1], x[2], x[3], x[4], ints[0], fs[0], fs[1])
    if code >= OPS_SPX_ADJOINT and code <= OPS_SPX_ADJOINT_LAST:
        if len(x) != 1 or len(fs) != 3 or len(ints) < 4:
            raise Error("ValueError: ops: " + name + " takes one tensor, its axis words and the three numbers of its pass")
        var dims = List[Int](capacity=len(ints) - 3)
        for i in range(3, len(ints)):  # driver-loop: over the logical axes (at most 8)
            dims.append(ints[i])
        return spx_adjoint(tape, ex, code - OPS_SPX_ADJOINT, x[0], dims, ints[1], ints[2], ints[0], fs)
    raise Error("ops: unknown operation code " + String(code))

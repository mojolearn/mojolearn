# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE INTERPOLATE MODES WITHOUT A KERNEL OF THEIR OWN (2026-12-16): torch.nn.functional.interpolate with
antialias=True ('bilinear', 'bicubic'), 'bicubic', 'trilinear', 'area' and 'nearest-exact', for (N, C, L),
(N, C, H, W) and (N, C, D, H, W) inputs as torch takes them.

ONE GENERAL BODY. Every one of these modes is separable: along each spatial axis the output is a fixed linear map
of the input, y = W x with W an (out, in) weight matrix that depends only on the sizes, the scale and the filter
(torch's own formulas: area_pixel_compute_scale and _source_index, the cubic convolution with A = -0.75, the
antialias triangle and cubic (a = -0.5) filters with their support scaled when downsampling and their weights
normalized, nearest-exact's floor((o + 0.5) scale), area's adaptive windows). W is built on the executor (one
launch: a thread per output index, the filter a compile-time parameter of its own code, autograd/
session_ops_extra_ops.mojo OP_SOX_RS_*), and applied axis by axis with the tape's matmul (the axis moved last as a
view, the GEMM, moved back), so the forward, the gradient (W^T, through the matmul's rule) and the bits across
vendors are the tape's. Clamped reads at the borders are the weights a border index collects.

The modes interpolate had before ('nearest', 'linear', 'bilinear' without antialias) keep their kernels
(autograd/session_ops_resize.mojo): the admission chooses this body per call only for the modes above.

Cost: W holds out x in words per axis (small: sizes, not data); the GEMM reads every input word once per axis.
Work splits across the executor's threads (one per output index for W; the GEMM's own split).
"""
from sequence.exec_trait import Exec
from sequence.ops import Args
from autograd.tape import Tape, Tensor
from autograd.rankn import ShapeN
from autograd.rankn_api import rn_inverse
from autograd.rankn_bmm import rankn_matmul
from autograd.nn_conv import up_scale
from autograd.nn_conv_blocks import _up_out
from autograd.session_ops_extra_ops import (
    OP_SOX_RS_LINEAR, OP_SOX_RS_LINEAR_AA, OP_SOX_RS_CUBIC, OP_SOX_RS_CUBIC_AA, OP_SOX_RS_NEAREST_EXACT,
    OP_SOX_RS_AREA,
)

#: the session operation code (autograd/session_ops_resize.mojo's family, 150..159)
comptime OPS_RESAMPLE = 155

#: the filter words of OPS_RESAMPLE's first integer
comptime RS_LINEAR = 0          # 'linear' / 'bilinear' / 'trilinear' without antialias
comptime RS_LINEAR_AA = 1       # 'linear' / 'bilinear' with antialias=True
comptime RS_CUBIC = 2           # 'bicubic'
comptime RS_CUBIC_AA = 3        # 'bicubic' with antialias=True
comptime RS_NEAREST_EXACT = 4   # 'nearest-exact'
comptime RS_AREA = 5            # 'area'


def _weights[E: Exec](
    mut tape: Tape, mut ex: E, kind: Int, isize: Int, osize: Int, align: Bool, scale: Float32,
) raises -> Tensor:
    """The (isize, osize) transposed weight matrix of one axis, a constant: W (osize, isize) built on the executor,
    then its transpose view (the matmul reads x (.., isize) @ W^T)."""
    var w = tape.reserve(ex, osize * isize)
    var a = Args()
    a.p0 = w
    a.i0 = isize
    a.i1 = osize
    a.i2 = 1 if align else 0
    a.f0 = scale
    if kind == RS_LINEAR:
        ex.launch[OP_SOX_RS_LINEAR](a, osize)
    elif kind == RS_LINEAR_AA:
        ex.launch[OP_SOX_RS_LINEAR_AA](a, osize)
    elif kind == RS_CUBIC:
        ex.launch[OP_SOX_RS_CUBIC](a, osize)
    elif kind == RS_CUBIC_AA:
        ex.launch[OP_SOX_RS_CUBIC_AA](a, osize)
    elif kind == RS_NEAREST_EXACT:
        ex.launch[OP_SOX_RS_NEAREST_EXACT](a, osize)
    elif kind == RS_AREA:
        ex.launch[OP_SOX_RS_AREA](a, osize)
    else:
        raise Error("ValueError: interpolate: unknown resampling filter word " + String(kind))
    var wt = tape.variable(ex, w, osize, isize, False)
    return tape.transpose(ex, wt)


def session_resample[E: Exec](mut tape: Tape, mut ex: E, x: Tensor, ints: List[Int], fs: List[Float32]) raises -> Tensor:
    """OPS_RESAMPLE: ints [filter word, align_corners, recompute_scale_factor, sizes given (0 or the spatial axes'
    count, -1 one size for every axis), size 0, size 1, size 2, scales given (likewise)], floats [scale_factor 0,
    1, 2]. The output size of an axis is its size, or floor(input * scale_factor) (torch's rule); its source scale
    torch's, from the scale_factor unless recompute_scale_factor."""
    if len(ints) != 8 or len(fs) != 3:
        raise Error("ops: interpolate (resample) takes one tensor, 8 integers and 3 floats")
    var kind = ints[0]
    var align = ints[1] == 1
    var recompute = ints[2] == 1
    var s = tape.shape_of(x)
    var n = s.ndim - 2
    if n < 1 or n > 3:
        raise Error("ValueError: interpolate: x must be (N, C, L), (N, C, H, W) or (N, C, D, H, W), got a "
                    + String(s.ndim) + "-D tensor")
    if (kind == RS_LINEAR_AA or kind == RS_CUBIC or kind == RS_CUBIC_AA) and n != 2:
        raise Error("ValueError: interpolate: 'bicubic' and antialias take a 4-D input (N, C, H, W), as torch")
    var sizes_given = ints[3]
    var scales_given = ints[7]
    if (sizes_given == 0) == (scales_given == 0):
        raise Error("ValueError: interpolate: give exactly one of size or scale_factor")
    if sizes_given > 0 and sizes_given != n:
        raise Error("ValueError: interpolate: size must have " + String(n) + " values for a " + String(n + 2)
                    + "-D input, got " + String(sizes_given))
    if scales_given > 0 and scales_given != n:
        raise Error("ValueError: interpolate: scale_factor must have " + String(n) + " values for a " + String(n + 2)
                    + "-D input, got " + String(scales_given))
    var y = x
    var nearest_like = kind == RS_NEAREST_EXACT
    for k in range(n):  # driver-loop: over the spatial axes (at most 3)
        var axis = 2 + k
        var isize = s.d[axis]
        var osize: Int
        var sf = Float64(0)
        if sizes_given != 0:
            osize = ints[4] if sizes_given == -1 else ints[4 + k]
        else:
            var f = fs[0] if scales_given == -1 else fs[k]
            if not (f > Float32(0)):
                raise Error("ValueError: interpolate: scale_factor must be positive")
            osize = _up_out(isize, 0, f)
            if not recompute:
                sf = Float64(f)
        if osize < 1:
            raise Error("ValueError: interpolate: the output size must be positive")
        var scale = up_scale(isize, osize, sf, align and not nearest_like, nearest_like)
        var wt = _weights(tape, ex, kind, isize, osize, align and not nearest_like, scale)
        # the axis moved last (a view), the GEMM against W^T, moved back (a view)
        var p = List[Int](capacity=s.ndim)
        for q in range(s.ndim):  # small-loop(ndim: at most 5 axes): shape metadata, no data
            if q != axis:
                p.append(q)
        p.append(axis)
        var moved = tape.permute(ex, y, p)
        var z = rankn_matmul(tape, ex, moved, wt)
        y = tape.permute(ex, z, rn_inverse(p))
    return y

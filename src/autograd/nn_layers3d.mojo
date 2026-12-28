# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The 3-D decoder layers of a Sequential description (lane nn-layers-3d, 2026-11-29): layer codes 79 and 80.

  code  layer              arguments (a0 .. a5; a triple is dhw_pack's one integer; f the scalar)      tape op
  79    conv_transpose3d   out_channels, kernel, stride, padding (10-bit triples), output_padding     nn_conv_transpose3d
                           (7-bit triple) | bias << 21, dilation (7-bit triple) | groups << 21; f 0
  80    upsample3d         out depth, out height, out width (0: from the scale), mode (0 nearest,       nn_upsample3d
                           1 trilinear), align_corners (0, 1), 0; f = scale_factor (0: the sizes)

The input of each is a (channels, depth, height, width) sample. autograd/model_blocks.mojo answers these codes
through the functions here (its `# nn-layers-3d` groups, tested after every older code); the ops are
autograd/nn_conv.mojo's, whose backward is NnConvRules (the transposed convolution's tag and VJP are the 2-D
ones, depth-aware through the descriptor words; the upsampling has its own tag NNC_TAG_UPSAMPLE3). Parameters:
a conv_transpose3d's weight (in_channels, out_channels // groups, kd, kh, kw) then its bias (out_channels),
PyTorch's layout and init (uniform in +-1/sqrt(fan_in), fan_in = out_channels // groups * kd kh kw, both).
Host work here is shape metadata, once per recorded node: no loop over data.
"""
from std.math import isfinite
from autograd.tape import Tape, Tensor
from autograd.rankn import ShapeN
from autograd.rankn_api import rn_shape
from autograd.rankn_conv import _shape5
from autograd.nn_conv3d import Dhw
from autograd.nn_conv import nn_conv_transpose3d, nn_upsample3d, up_scale
from sequence.exec_trait import Exec
from sequence.ops import FP
from checks.numerics import ftz, identical_div, identical_sqrt

comptime LAYER_CONV_TRANSPOSE3D = 79
comptime LAYER_UPSAMPLE3D = 80
comptime _ARGS = 6


def is_nn_layers3d(code: Int) -> Bool:
    return code >= LAYER_CONV_TRANSPOSE3D and code <= LAYER_UPSAMPLE3D


def _x(xargs: List[Int], i: Int, k: Int) -> Int:
    return xargs[_ARGS * i + k]


def _t(xargs: List[Int], i: Int, k: Int) -> Dhw:
    return Dhw.unpack(_x(xargs, i, k))


comptime CT3_BITS = 7
comptime CT3_MASK = (1 << CT3_BITS) - 1
comptime CT3_FLAG = 3 * CT3_BITS


def ct3_pack(d: Int, h: Int, w: Int) -> Int:
    """A 7-bit (d, h, w) triple (output_padding, dilation of a conv_transpose3d), each 0 .. 127."""
    return d | (h << CT3_BITS) | (w << (2 * CT3_BITS))


def _t7(xargs: List[Int], i: Int, k: Int) -> Dhw:
    var v = _x(xargs, i, k)
    return Dhw(v & CT3_MASK, (v >> CT3_BITS) & CT3_MASK, (v >> (2 * CT3_BITS)) & CT3_MASK)


def ct3_bias(xargs: List[Int], i: Int) -> Bool:
    return ((_x(xargs, i, 4) >> CT3_FLAG) & 1) == 1


def ct3_groups(xargs: List[Int], i: Int) -> Int:
    var g = _x(xargs, i, 5) >> CT3_FLAG
    return g if g > 0 else 1


def _ct_out(isize: Int, k: Int, s: Int, p: Int, op: Int, d: Int) -> Int:
    return (isize - 1) * s - 2 * p + d * (k - 1) + op + 1


def _up_out(isize: Int, size: Int, f: Float32) -> Int:
    if size > 0:
        return size
    # PyTorch's floor(input_size * scale_factor), in float64 (autograd/nn_conv_blocks.mojo _up_out's rule)
    return Int(Float64(isize) * Float64(f))


def _sample5(B: Int, cur: ShapeN) -> ShapeN:
    return _shape5(B, cur.d[0], cur.d[1], cur.d[2], cur.d[3])


# ---------------------------------------------------------------- description
def nn_layers3d_shape(code: Int, xargs: List[Int], i: Int, f: Float32, cur: ShapeN, name: String) raises -> ShapeN:
    """Validate layer i on its per-sample input shape `cur` (C, D, H, W); its output shape."""
    var dims = List[Int]()
    if code == LAYER_CONV_TRANSPOSE3D:
        var what = name + " (ConvTranspose3d)"
        if cur.ndim != 4:
            raise Error(what + ": the input must be (channels, depth, height, width)")
        var oc = _x(xargs, i, 0)
        var k = _t(xargs, i, 1)
        var s = _t(xargs, i, 2)
        var p = _t(xargs, i, 3)
        var op = _t7(xargs, i, 4)
        var dl = _t7(xargs, i, 5)
        var g = ct3_groups(xargs, i)
        if oc < 1 or k.d < 1 or k.h < 1 or k.w < 1 or s.d < 1 or s.h < 1 or s.w < 1:
            raise Error(what + ": out_channels, kernel_size and stride must be positive")
        if dl.d < 1 or dl.h < 1 or dl.w < 1:
            raise Error(what + ": dilation must be positive")
        if op.d >= s.d or op.h >= s.h or op.w >= s.w:
            raise Error(what + ": output_padding must be smaller than stride")
        if cur.d[0] % g != 0 or oc % g != 0:
            raise Error(what + ": groups must divide the input channels and out_channels")
        var od = _ct_out(cur.d[1], k.d, s.d, p.d, op.d, dl.d)
        var oh = _ct_out(cur.d[2], k.h, s.h, p.h, op.h, dl.h)
        var ow = _ct_out(cur.d[3], k.w, s.w, p.w, op.w, dl.w)
        if od < 1 or oh < 1 or ow < 1:
            raise Error(what + ": the output would be empty (padding too large)")
        dims = [oc, od, oh, ow]
    elif code == LAYER_UPSAMPLE3D:
        var what = name + " (Upsample3d)"
        if cur.ndim != 4:
            raise Error(what + ": the input must be (channels, depth, height, width)")
        var mode = _x(xargs, i, 3)
        var align = _x(xargs, i, 4)
        if (mode != 0 and mode != 1) or (align != 0 and align != 1) or (mode == 0 and align == 1):
            raise Error(what + ": mode must be nearest or trilinear; align_corners only with trilinear")
        var sized = _x(xargs, i, 0) > 0 or _x(xargs, i, 1) > 0 or _x(xargs, i, 2) > 0
        if sized == (f > Float32(0)):
            raise Error(what + ": give either size or scale_factor")
        if sized and (_x(xargs, i, 0) < 1 or _x(xargs, i, 1) < 1 or _x(xargs, i, 2) < 1):
            raise Error(what + ": size must give the depth, height and width")
        if not sized and not isfinite(f):
            raise Error(what + ": scale_factor must be finite")
        dims = [cur.d[0], _up_out(cur.d[1], _x(xargs, i, 0), f), _up_out(cur.d[2], _x(xargs, i, 1), f),
                _up_out(cur.d[3], _x(xargs, i, 2), f)]
        if dims[1] < 1 or dims[2] < 1 or dims[3] < 1:
            raise Error(what + ": the output would be empty")
    else:
        raise Error(name + ": unknown 3-D layer code " + String(code))
    return rn_shape(dims, name)


def _taps(xargs: List[Int], i: Int) -> Int:
    return _t(xargs, i, 1).volume()


def nn_layers3d_sizes(code: Int, xargs: List[Int], i: Int, cur: ShapeN) -> List[Int]:
    """The element counts of layer i's parameter tensors (a conv_transpose3d's weight, then its bias)."""
    var out = List[Int]()
    if code == LAYER_CONV_TRANSPOSE3D:
        var oc = _x(xargs, i, 0)
        out.append(cur.d[0] * (oc // ct3_groups(xargs, i)) * _taps(xargs, i))
        if ct3_bias(xargs, i):
            out.append(oc)
    return out^


def nn_layers3d_names(code: Int, xargs: List[Int], i: Int) -> List[String]:
    """The checkpoint names of nn_layers3d_sizes' tensors, one per tensor (no ".bias" without a bias)."""
    var out = List[String]()
    if code == LAYER_CONV_TRANSPOSE3D:
        out.append(".weight")
        if ct3_bias(xargs, i):
            out.append(".bias")
    return out^


def nn_layers3d_bounds(code: Int, xargs: List[Int], i: Int, cur: ShapeN) -> List[Float32]:
    """PyTorch's ConvTranspose3d init: weight and bias uniform in +-1 / sqrt(fan_in), fan_in = out_channels //
    groups * kd kh kw (the weight's second dimension times its receptive field)."""
    var out = List[Float32]()
    if code == LAYER_CONV_TRANSPOSE3D:
        var fan = (_x(xargs, i, 0) // ct3_groups(xargs, i)) * _taps(xargs, i)
        var b = ftz(identical_div(Float32(1), identical_sqrt(Float32(fan))))
        out.append(b)
        if ct3_bias(xargs, i):
            out.append(b)
    return out^


def nn_layers3d_dims(code: Int, xargs: List[Int], i: Int, cur: ShapeN, slot: Int) -> List[Int]:
    """The shape of the layer's tensor `slot`, the same in PyTorch's layout and params_' own."""
    var out = List[Int]()
    if code == LAYER_CONV_TRANSPOSE3D:
        if slot == 0:
            var k = _t(xargs, i, 1)
            out.append(cur.d[0])
            out.append(_x(xargs, i, 0) // ct3_groups(xargs, i))
            out.append(k.d)
            out.append(k.h)
            out.append(k.w)
        else:
            out.append(_x(xargs, i, 0))
    return out^


# ---------------------------------------------------------------- forward
def _p[E: Exec](mut tape: Tape, mut ex: E, P: FP, Gr: FP, off: Int, rows: Int, cols: Int, train: Bool) raises -> Tensor:
    if train:
        return tape.variable_into(ex, P.unsafe_offset(off), Gr.unsafe_offset(off), rows, cols)
    return tape.variable(ex, P.unsafe_offset(off), rows, cols, False)


def nn_layers3d_forward[E: Exec](
    mut tape: Tape, mut ex: E, code: Int, xargs: List[Int], i: Int, f: Float32, cur: ShapeN,
    P: FP, Gr: FP, off: Int, h: Tensor, train: Bool,
) raises -> Tensor:
    """Record 3-D layer i on the tape from h ((B,) + cur)."""
    var B = tape.rows(h) * tape.cols(h) // cur.count()
    var x = tape.view_nd(ex, h, _sample5(B, cur))
    if code == LAYER_CONV_TRANSPOSE3D:
        var C = cur.d[0]
        var oc = _x(xargs, i, 0)
        var g = ct3_groups(xargs, i)
        var k = _t(xargs, i, 1)
        var ocg = oc // g
        var w2 = _p(tape, ex, P, Gr, off, C, ocg * k.volume(), train)
        var w = tape.view_nd(ex, w2, _shape5(C, ocg, k.d, k.h, k.w))
        var bias = Optional[Tensor]()
        if ct3_bias(xargs, i):
            var b2 = _p(tape, ex, P, Gr, off + C * ocg * k.volume(), 1, oc, train)
            var bdims: List[Int] = [oc]
            bias = Optional[Tensor](tape.view_nd(ex, b2, rn_shape(bdims, "model")))
        var s = _t(xargs, i, 2)
        var p = _t(xargs, i, 3)
        var op = _t7(xargs, i, 4)
        var dl = _t7(xargs, i, 5)
        return nn_conv_transpose3d(tape, ex, x, w, bias, s.d, s.h, s.w, p.d, p.h, p.w, op.d, op.h, op.w,
                                   dl.d, dl.h, dl.w, g)
    if code == LAYER_UPSAMPLE3D:
        var trilinear = _x(xargs, i, 3) == 1
        var align = _x(xargs, i, 4) == 1
        var sized = _x(xargs, i, 0) > 0
        var sf = Float64(0) if sized else Float64(f)
        var D = cur.d[1]
        var H = cur.d[2]
        var W = cur.d[3]
        var OD = _up_out(D, _x(xargs, i, 0), f)
        var OH = _up_out(H, _x(xargs, i, 1), f)
        var OW = _up_out(W, _x(xargs, i, 2), f)
        return nn_upsample3d(tape, ex, x, OD, OH, OW, up_scale(D, OD, sf, align, not trilinear),
                             up_scale(H, OH, sf, align, not trilinear), up_scale(W, OW, sf, align, not trilinear),
                             trilinear, align)
    raise Error("model: unknown 3-D layer code " + String(code))

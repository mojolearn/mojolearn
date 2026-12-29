# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# THE DIRECT 3-D CONVOLUTION AND TRANSPOSED CONVOLUTION OF THE TAPE (lane conv3d-direct-1, 2026-11-29).
#
# MEMORY OF THE COLUMN PATH (autograd/rankn_conv.mojo _rankn_conv, autograd/nn_conv.mojo _conv_transpose), Float32
# words held in tape storage from the forward to the backward, per node:
#   conv3d            cols   rows x C KK          (OP_RNV_IM2COL, kept for dW)
#                     dcols  rows x C KK          (reserved at the forward when x needs a gradient)
#                     y2     rows x OC, out N OC OD OH OW, the bias fold's partials
#                     rows = N OD OH OW, KK = KD KH KW: peak ~ 4 bytes x (2 rows C KK + 2 rows OC)
#   conv_transpose3d  dcols  N D H W x C_out KK  (the forward's product), the upstream's im2col of the same size
#                     (when x or w needs a gradient), xrows and dx rows N D H W x C_in, out
# A 128^3 volume at 32 channels and 27 taps is 2^21 x 864 words = 7.2 GB of cols, 14.5 GB with dcols, per sample.
#
# THE DIRECT PATH (autograd/rankn_conv_ops.mojo OP_RNV_DIRECT_*, VJPs autograd/rules_conv2d.mojo tags
# RN_CONV_DIRECT 180 / RN_CT_DIRECT 181) forms each column word in registers: it holds the output, plus the
# output-sized row copy of the upstream when the bias needs a gradient and the dW split partials (at most
# SK_MAX_S x OC Cg KK words) when that product splits. Its words are the column path's (rankn_conv_ops.mojo
# header "ORDER"): the route changes memory and time, never a bit, on the host and every vendor.
#
# THE ROUTE RULE (conv_direct_chosen). The direct path when the columns of ONE SAMPLE exceed
# CONV_DIRECT_COLUMN_WORDS = 2^26 words (256 MiB); the column path otherwise (the measured path, unchanged).
#  - Memory: the column path keeps two column buffers a node (cols, dcols) from the forward to the backward, so a
#    sample above the bound holds over 512 MiB a layer: a 3-D network of eight such layers at batch two needs 8 GiB
#    for columns alone, half of the smallest device we target (16 GB unified on the M2 Pro); the bound grows with
#    nothing but the layer's own shape.
#  - Time: above 256 MiB the columns exceed every last-level cache we run on (L40S L2 96 MB, MI300X Infinity Cache
#    256 MB, M2 Pro SLC), so their write and their reads (forward GEMM, dW GEMM, col2im) go to DRAM: the column path
#    moves at least 3 x columns extra DRAM words that the direct path does not, which outweighs the tiled GEMM's
#    operand reuse; below the bound the columns stay cache-resident and the tiled GEMM's reuse keeps the column
#    path ahead (an estimate from cost; the A/B is the MOJOLEARN_CONV3D_DIRECT_ALL row of
#    docs/apple-fast/EXPERIMENTS.md).
# The rule reads the layer's per-sample shape only (no batch size, no device memory, no dataset), so a layer takes
# one path for every batch, on every vendor and the host. It is monotone in size: neighbouring shapes go the same
# way except across the one bound.
#
# Host work here is shape metadata and descriptor words, once per recorded node: no loop over data.
from std.sys.compile import is_defined
from autograd.tape import Tape, Tensor
from autograd.rankn import ShapeN
from autograd.fold import fold_partials
from autograd.ops import AXIS_ROWS
from autograd.rankn_conv import _words, _shape5, rn_flat_depth
from autograd.rules_conv2d import (
    RN_CONV_DIRECT, RN_CT_DIRECT, rn_direct_split, rn_direct_blocks, rn_direct_fwd, rn_direct_dx,
)
from sequence.exec_trait import Exec
from sequence.ops import FP, Args, dummy_ptr
from x_cnn.ops import conv_params, CP_OH, CP_OW

#: a forced route (tests and checks pass one; every product call site passes CONV_ROUTE_AUTO)
comptime CONV_ROUTE_AUTO = 0
comptime CONV_ROUTE_IM2COL = 1
comptime CONV_ROUTE_DIRECT = 2
#: the per-sample column bound of the route rule (header): 2^26 Float32 words, 256 MiB
comptime CONV_DIRECT_COLUMN_WORDS = 1 << 26
#: TEST BUILDS ONLY, never a default: every 3-D convolution and transposed convolution takes the direct path, so the
#: existing identity lanes (sequence-composed-conv3d, -conv-transpose3d, -unet3d) can be recorded through it and
#: must give the default build's hashes (the two paths give the same words).
comptime CONV3D_DIRECT_ALL = is_defined["MOJOLEARN_CONV3D_DIRECT_ALL"]()


def conv_direct_chosen(route: Int, columns_per_sample: Int) -> Bool:
    """True when a 3-D convolution node takes the direct path: the forced route, else the rule (header)."""
    if route == CONV_ROUTE_DIRECT:
        return True
    if route == CONV_ROUTE_IM2COL:
        return False
    comptime if CONV3D_DIRECT_ALL:
        return True
    return columns_per_sample > CONV_DIRECT_COLUMN_WORDS


def _axis_out(size: Int, k: Int, p: Int, s: Int, d: Int) -> Int:
    if s < 1:
        return 0
    return (size + 2 * p - d * (k - 1) - 1) // s + 1


def conv3d_columns(sx: ShapeN, sw: ShapeN, sd: Int, sh: Int, sw_: Int, pd: Int, ph: Int, pw: Int, dd: Int, dh: Int,
                   dw: Int) -> Int:
    """The column words of one sample of a conv3d of x (N, C, D, H, W) by weight (OC, C // g, KD, KH, KW): OD OH OW
    x C KD KH KW; 0 when the shapes are not a 3-D convolution's (the column path then raises its own error)."""
    if sx.ndim != 5 or sw.ndim != 5:
        return 0
    var od = _axis_out(sx.d[2], sw.d[2], pd, sd, dd)
    var oh = _axis_out(sx.d[3], sw.d[3], ph, sh, dh)
    var ow = _axis_out(sx.d[4], sw.d[4], pw, sw_, dw)
    if od < 1 or oh < 1 or ow < 1:
        return 0
    return od * oh * ow * sx.d[1] * sw.d[2] * sw.d[3] * sw.d[4]


def conv_transpose3d_columns(sx: ShapeN, sw: ShapeN, groups: Int) -> Int:
    """The column words of one sample of a conv_transpose3d of x (N, C_in, D, H, W) by weight (C_in, C_out // g,
    KD, KH, KW): D H W x C_out KD KH KW (its forward's dcols); 0 when the shapes are not a 3-D transposed
    convolution's."""
    if sx.ndim != 5 or sw.ndim != 5 or groups < 1:
        return 0
    return sx.d[2] * sx.d[3] * sx.d[4] * sw.d[1] * groups * sw.d[2] * sw.d[3] * sw.d[4]


def rankn_conv3d_direct[E: Exec](
    mut tape: Tape, mut ex: E, x: Tensor, weight: Tensor, bias: Optional[Tensor],
    stride_d: Int, stride_h: Int, stride_w: Int, padding_d: Int, padding_h: Int, padding_w: Int,
    dilation_d: Int, dilation_h: Int, dilation_w: Int, groups: Int,
) raises -> Tensor:
    """The 3-D convolution of autograd/rankn_conv.mojo _rankn_conv (the same checks, words, output and gradients)
    without its column buffers: one OP_RNV_DIRECT_FWD launch, recorded as RN_CONV_DIRECT."""
    var sx = tape.shape_of(x)
    var sw = tape.shape_of(weight)
    if sx.ndim != 5:
        raise Error("conv3d: x must be a rank-5 tensor")
    if sw.ndim != 5:
        raise Error("conv3d: weight must be a rank-5 tensor")
    var N = sx.d[0]
    var C = sx.d[1]
    var D = sx.d[2]
    var H = sx.d[3]
    var W = sx.d[4]
    var OC = sw.d[0]
    var KD = sw.d[2]
    var KH = sw.d[3]
    var KW = sw.d[4]
    if groups < 1:
        raise Error("conv3d: groups must be positive")
    if groups == 1 and sw.d[1] != C:
        raise Error("conv3d: weight's second dimension must equal x's channels")
    if groups > 1:
        if C % groups != 0 or OC % groups != 0:
            raise Error("conv3d: groups must divide the input channels and out_channels")
        if sw.d[1] * groups != C:
            raise Error("conv3d: weight's second dimension must equal x's channels // groups")
    if stride_h <= 0 or stride_w <= 0 or padding_h < 0 or padding_w < 0 or stride_d <= 0 or padding_d < 0:
        raise Error("conv3d: stride must be positive and padding non-negative")
    if dilation_h < 1 or dilation_w < 1 or dilation_d < 1:
        raise Error("conv3d: dilation must be positive")
    var has_bias = Bool(bias)
    if has_bias:
        var b = bias.value()
        if tape.rows(b) * tape.cols(b) != OC:
            raise Error("conv3d: bias must hold out_channels values")
    var raw: List[Int] = [N, C, H, W, OC, KH, KW, stride_h, stride_w, padding_h, padding_w, dilation_h,
                          dilation_w, 0, 0, 1 if has_bias else 0]
    var block = conv_params(raw)
    var rawd: List[Int] = [N, C, D, 1, OC, KD, 1, stride_d, 1, padding_d, 0, dilation_d, 1, 0, 0, 0]
    var OD = Int(conv_params(rawd)[CP_OH])
    var depth: List[Int] = [D, KD, stride_d, padding_d, dilation_d, OD]
    var OH = Int(block[CP_OH])
    var OW = Int(block[CP_OW])
    var KK = KD * KH * KW
    var cgkk = (C // groups) * KK
    var ckk = C * KK
    var rows = N * OD * OH * OW
    var count = N * OC * OD * OH * OW
    var desc = tape.descriptor(ex, _words(block, depth))
    var xv = tape.value_of(ex, x)
    var wv = tape.value_of(ex, weight)
    var bv = dummy_ptr()
    if has_bias:
        bv = tape.value_of(ex, bias.value())
    var out = tape.reserve(ex, count)
    rn_direct_fwd(ex, out, xv, wv, bv, desc, count, groups, rn_direct_split(rows, OC, ckk, groups), cgkk)
    var rec = tape.is_recording()
    var need_x = rec and tape.requires_grad(x)
    var need_w = rec and tape.requires_grad(weight)
    var need_b = rec and has_bias and tape.requires_grad(bias.value())
    var saved = Args()
    if need_b:
        saved.p2 = tape.reserve(ex, rows * OC)
        saved.p5 = tape.reserve(ex, fold_partials(rows, OC, AXIS_ROWS))
    if need_w:
        var R = rn_direct_split(OC, ckk, rows, groups)
        if R > 0:
            saved.p6 = tape.reserve(ex, rn_direct_blocks(rows, R) * OC * cgkk)
    saved.p11 = desc
    saved.i0 = 1 if has_bias else 0
    saved.i1 = rows
    saved.i2 = cgkk
    saved.i3 = OC
    saved.i4 = sx.count()
    saved.i5 = 1 if need_x else 0
    saved.i6 = 1 if need_w else 0
    saved.i7 = 1 if need_b else 0
    saved.i8 = groups
    saved.i9 = KK
    var inputs: List[Tensor] = [x, weight]
    if has_bias:
        inputs.append(bias.value())
    return tape.custom_nd(ex, inputs, out, _shape5(N, OC, OD, OH, OW), RN_CONV_DIRECT, saved)


def conv_transpose3d_direct[E: Exec](
    mut tape: Tape, mut ex: E, x: Tensor, weight: Tensor, bias: Optional[Tensor],
    stride_d: Int, stride_h: Int, stride_w: Int, padding_d: Int, padding_h: Int, padding_w: Int,
    out_pad_d: Int, out_pad_h: Int, out_pad_w: Int, dilation_d: Int, dilation_h: Int, dilation_w: Int, groups: Int,
) raises -> Tensor:
    """The 3-D transposed convolution of autograd/nn_conv.mojo _conv_transpose[VOL = True] (the same checks,
    descriptor, output and gradients) without its column buffers: one OP_RNV_DIRECT_DX launch with the bias,
    recorded as RN_CT_DIRECT."""
    var sx = tape.shape_of(x)
    var sw = tape.shape_of(weight)
    if sx.ndim != 5 or sw.ndim != 5:
        raise Error("conv_transpose3d: x and weight must be rank-5 tensors")
    var N = sx.d[0]
    var Cin = sx.d[1]
    var D = sx.d[2]
    var H = sx.d[3]
    var W = sx.d[4]
    var KD = sw.d[2]
    var KH = sw.d[3]
    var KW = sw.d[4]
    if groups < 1 or Cin % groups != 0 or sw.d[0] != Cin:
        raise Error("conv_transpose: weight's first dimension must equal x's channels, and groups divide it")
    var Cout = sw.d[1] * groups
    if stride_h < 1 or stride_w < 1 or dilation_h < 1 or dilation_w < 1 or padding_h < 0 or padding_w < 0:
        raise Error("conv_transpose: stride and dilation must be positive and padding non-negative")
    if out_pad_h < 0 or out_pad_w < 0 or out_pad_h >= stride_h or out_pad_w >= stride_w:
        raise Error("conv_transpose: output_padding must be non-negative and smaller than stride")
    if stride_d < 1 or dilation_d < 1 or padding_d < 0 or out_pad_d < 0 or out_pad_d >= stride_d:
        raise Error("conv_transpose3d: the depth's stride and dilation must be positive, padding non-negative "
                    + "and output_padding smaller than stride")
    var OD = (D - 1) * stride_d - 2 * padding_d + dilation_d * (KD - 1) + out_pad_d + 1
    var OH = (H - 1) * stride_h - 2 * padding_h + dilation_h * (KH - 1) + out_pad_h + 1
    var OW = (W - 1) * stride_w - 2 * padding_w + dilation_w * (KW - 1) + out_pad_w + 1
    if OH < 1 or OW < 1 or OD < 1:
        raise Error("conv_transpose: the output would be empty (padding too large)")
    var has_bias = Bool(bias)
    if has_bias:
        var b = bias.value()
        if tape.rows(b) * tape.cols(b) != Cout:
            raise Error("conv_transpose: bias must hold out_channels values")
    # the convolution whose input is this output (C = C_out, OC = C_in), CP_BIAS 0 (_conv_transpose's words)
    var raw: List[Int] = [N, Cout, OH, OW, Cin, KH, KW, stride_h, stride_w, padding_h, padding_w,
                          dilation_h, dilation_w, 0, 0, 0]
    var block = conv_params(raw)
    if Int(block[CP_OH]) != H or Int(block[CP_OW]) != W:
        raise Error("conv_transpose: the geometry does not invert (output_padding must be smaller than stride)")
    var rawd: List[Int] = [N, Cout, OD, 1, Cin, KD, 1, stride_d, 1, padding_d, 0, dilation_d, 1, 0, 0, 0]
    if Int(conv_params(rawd)[CP_OH]) != D:
        raise Error("conv_transpose3d: the depth's geometry does not invert (output_padding must be smaller "
                    + "than stride)")
    var depth: List[Int] = [OD, KD, stride_d, padding_d, dilation_d, D]
    var rows = N * D * H * W
    var taps = KD * KH * KW
    var ckk = Cout * taps
    var cgkk = (Cout // groups) * taps
    var desc = tape.descriptor(ex, _words(block, depth))
    var xv = tape.value_of(ex, x)
    var wv = tape.value_of(ex, weight)
    var bv = dummy_ptr()
    if has_bias:
        bv = tape.value_of(ex, bias.value())
    var count = N * Cout * OD * OH * OW
    var out = tape.reserve(ex, count)
    rn_direct_dx(ex, out, xv, wv, bv, desc, count, groups, rn_direct_split(rows, ckk, Cin, groups), has_bias,
                 (Cin // groups) * taps)
    var rec = tape.is_recording()
    var need_x = rec and tape.requires_grad(x)
    var need_w = rec and tape.requires_grad(weight)
    var need_b = rec and has_bias and tape.requires_grad(bias.value())
    var orows = N * OD * OH * OW
    var saved = Args()
    if need_b:
        saved.p3 = tape.reserve(ex, orows * Cout)
        saved.p5 = tape.reserve(ex, fold_partials(orows, Cout, AXIS_ROWS))
        # a 1x1x1 convolution over the output: its words put the upstream in row layout (_conv_transpose's)
        var braw: List[Int] = [N, Cout, OH, OW, Cout, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0]
        var bdepth: List[Int] = [OD, 1, 1, 0, 1, OD]
        saved.p4 = tape.descriptor(ex, _words(conv_params(braw), bdepth))
    if need_w:
        var R = rn_direct_split(Cin, ckk, rows, groups)
        if R > 0:
            saved.p6 = tape.reserve(ex, rn_direct_blocks(rows, R) * Cin * cgkk)
    saved.p11 = desc
    saved.i0 = 1 if has_bias else 0
    saved.i1 = rows
    saved.i2 = cgkk
    saved.i3 = Cin
    saved.i4 = N * Cin * D * H * W
    saved.i5 = 1 if need_x else 0
    saved.i6 = 1 if need_w else 0
    saved.i7 = 1 if need_b else 0
    saved.i8 = groups
    saved.i9 = orows
    saved.i10 = Cout
    saved.i11 = taps
    var inputs: List[Tensor] = [x, weight]
    if has_bias:
        inputs.append(bias.value())
    return tape.custom_nd(ex, inputs, out, _shape5(N, Cout, OD, OH, OW), RN_CT_DIRECT, saved)

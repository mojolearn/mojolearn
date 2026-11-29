# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The image resampling family's plans (lane image-resample, 2026-11-29): the typed words one operation of the
table "mojolearn.image.v1" carries (image/image_native.mojo, image/host/image_native.mojo), turned into the plan
words the bodies read (image/resample_body.mojo `IW_*`, `FW_*`). Shared by both columns, so both read the same
plan. Everything here is derived from lengths and parameters, never from data: per-axis scales, padding, the
Gaussian taps of the anti-aliasing filter, Pillow's tap bound. No GPU import.

THE TABLE'S OPERATIONS (addresses, integer words, Float64 scalars; IMG_MAX_RANK = 5 slots per per-axis group,
unused axes length 1):

    op  operation        addresses       ints                                              floats
    0   numeric mode     -               -                                                 -
    1   zoom             x, y            rank, mode, rule, prefilter, clip, preserve,      cval, in_scale, in_offset,
                                         fmode, stages, mode2, groups, in[5], mid[5],      sigma[5]
                                         out[5], ord1[5], ord2[5]
    2   map_coordinates  x, coords, y    rank, mode, order, prefilter, n_points, in[5]     cval
    3   spline_filter    x, y            rank, mode, order, axis_mask, in[5]               -
    4   pil              x, y            rank, filter, in[5], out[5], need[5]              box0[5], box1[5]
    5   area             x, y            rank, in[5], out[5]                               -
    6   labels           x, y            rank, stages, in[5], mid[5], out[5], ord1[5],     -
                                         ord2[5]

A per-axis order of -1 marks an identity axis (the output index is the input's: an axis the call does not resample,
a channel axis). `zoom` with two stages is nnU-Net's separate-z resampling: stage 1 in -> mid with ord1 (and the
clip, one range per group of the `groups` axes: nnU-Net resizes each channel and slice with its own call), stage 2
mid -> out with ord2 in mode2, no clip. `labels` is the label (segmentation) resample: orders 0 and 1,
stage 1 thresholded `>= 0.5`, stage 2 `> 0.5`.
"""
from image.resample_body import (
    IMG_MAX_RANK, IMG_NPAD, IMG_MODE_NEAREST, IMG_MODE_GRID_CONSTANT, IMG_RULE_GRID, IMG_RULE_ALIGNED,
    IW_RANK, IW_MODE, IW_RULE, IW_NPAD, IW_PIL, IW_IN, IW_OUT, IW_ACT, IW_ORD, IW_CDIM, IW_LEN, FW_CVAL, FW_SCALE,
    FW_LEN,
)
from checks.numerics import identical_exp64, identical_mul64

comptime IMG_OP_NUMERIC_MODE = 0
comptime IMG_OP_ZOOM = 1
comptime IMG_OP_MAP_COORDINATES = 2
comptime IMG_OP_SPLINE_FILTER = 3
comptime IMG_OP_PIL = 4
comptime IMG_OP_AREA = 5
comptime IMG_OP_LABELS = 6
comptime IMG_OPERATIONS = 7

comptime IMAGE_NATIVE_ABI_NAME = "mojolearn.image.v1"

# the int word layouts (the table above)
comptime ZW_RANK = 0
comptime ZW_MODE = 1
comptime ZW_RULE = 2
comptime ZW_PREFILTER = 3
comptime ZW_CLIP = 4
comptime ZW_PRESERVE = 5
comptime ZW_FMODE = 6
comptime ZW_STAGES = 7
comptime ZW_MODE2 = 8
comptime ZW_GROUPS = 9  # the clip's group axes (bit a; 0: one group), image/resample_body.mojo `img_group_*`
comptime ZW_IN = 10
comptime ZW_MID = ZW_IN + IMG_MAX_RANK
comptime ZW_OUT = ZW_MID + IMG_MAX_RANK
comptime ZW_ORD1 = ZW_OUT + IMG_MAX_RANK
comptime ZW_ORD2 = ZW_ORD1 + IMG_MAX_RANK
comptime ZW_LEN = ZW_ORD2 + IMG_MAX_RANK
comptime ZF_CVAL = 0
comptime ZF_IN_SCALE = 1
comptime ZF_IN_OFFSET = 2
comptime ZF_SIGMA = 3
comptime ZF_LEN = ZF_SIGMA + IMG_MAX_RANK

comptime MW_RANK = 0
comptime MW_MODE = 1
comptime MW_ORDER = 2
comptime MW_PREFILTER = 3
comptime MW_POINTS = 4
comptime MW_IN = 5
comptime MW_LEN = MW_IN + IMG_MAX_RANK

comptime SW_RANK = 0
comptime SW_MODE = 1
comptime SW_ORDER = 2
comptime SW_AXES = 3
comptime SW_IN = 4
comptime SW_LEN = SW_IN + IMG_MAX_RANK

comptime PW_RANK = 0
comptime PW_FILTER = 1
comptime PW_IN = 2
comptime PW_OUT = PW_IN + IMG_MAX_RANK
comptime PW_NEED = PW_OUT + IMG_MAX_RANK
comptime PW_LEN = PW_NEED + IMG_MAX_RANK
comptime PF_BOX0 = 0
comptime PF_BOX1 = IMG_MAX_RANK
comptime PF_LEN = 2 * IMG_MAX_RANK

comptime AW_RANK = 0
comptime AW_IN = 1
comptime AW_OUT = AW_IN + IMG_MAX_RANK
comptime AW_LEN = AW_OUT + IMG_MAX_RANK

comptime LW_RANK = 0
comptime LW_STAGES = 1
comptime LW_IN = 2
comptime LW_MID = LW_IN + IMG_MAX_RANK
comptime LW_OUT = LW_MID + IMG_MAX_RANK
comptime LW_ORD1 = LW_OUT + IMG_MAX_RANK
comptime LW_ORD2 = LW_ORD1 + IMG_MAX_RANK
comptime LW_LEN = LW_ORD2 + IMG_MAX_RANK

#: scipy `gaussian_filter`'s default truncate (radius = int(truncate * sigma + 0.5)).
comptime IMG_GAUSS_TRUNCATE = Float64(4.0)
#: The largest Gaussian radius the family forms (a sigma of about 1024 samples).
comptime IMG_GAUSS_MAX_RADIUS = 4096


struct ImgStage(Copyable, Movable):
    """One spline gather's plan: the device words (`pi`, `pf`), the input, coefficient and output element
    counts, the axes the prefilter runs along (bit a), and the mode."""
    var pi: List[Int32]
    var pf: List[Float32]
    var n_in: Int
    var n_coef: Int
    var n_out: Int
    var pre_mask: Int
    var npad: Int
    var mode: Int
    var rank: Int

    def __init__(out self):
        self.pi = List[Int32](length=IW_LEN, fill=Int32(1))
        self.pf = List[Float32](length=FW_LEN, fill=Float32(0))
        self.n_in = 1
        self.n_coef = 1
        self.n_out = 1
        self.pre_mask = 0
        self.npad = 0
        self.mode = 0
        self.rank = 0


def img_dims(p: List[Int], at: Int, rank: Int, what: String) raises -> List[Int]:
    """IMG_MAX_RANK length words at p[at ...]: the first `rank` positive, the rest 1."""
    var d = List[Int](length=IMG_MAX_RANK, fill=1)
    for a in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
        var v = p[at + a]
        if a < rank:
            if v < 1:
                raise Error("image native ABI: " + what + " length " + String(a) + " must be positive, got " + String(v))
            d[a] = v
    return d^


def img_count(d: List[Int], rank: Int) -> Int:
    var n = 1
    for a in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        n *= d[a]
    return n


def img_check_rank(rank: Int) raises:
    if rank < 1 or rank > IMG_MAX_RANK:
        raise Error("image native ABI: rank must be 1.." + String(IMG_MAX_RANK) + ", got " + String(rank))


def img_axis_scale(n_in: Int, n_out: Int, rule: Int) -> Float32:
    """scipy zoom's per-axis zoom: in / out with grid_mode, (in - 1) / (out - 1) without (1 when out is 1), one
    float64 quotient rounded to float32 once (the same word on every column: the host computes it)."""
    if rule == IMG_RULE_GRID:
        return Float32(Float64(n_in) / Float64(n_out))
    if n_out <= 1:
        return Float32(1)
    return Float32(Float64(n_in - 1) / Float64(n_out - 1))


def img_stage(rank: Int, in_d: List[Int], out_d: List[Int], orders: List[Int], mode: Int, rule: Int,
              prefilter: Bool, cval: Float32) raises -> ImgStage:
    """The plan of one zoom-type gather: per axis an order (-1 identity) and the coordinate scale; the padding
    of 'nearest' and 'grid-constant' when a prefilter runs (scipy pads by 12 before filtering)."""
    var s = ImgStage()
    s.rank = rank
    s.mode = mode
    var any_pre = False
    for a in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        var o = orders[a]
        if o < -1 or o > 5:
            raise Error("image native ABI: spline order must be 0..5, got " + String(o))
        if o >= 2 and prefilter:
            any_pre = True
    var npad = IMG_NPAD if (any_pre and (mode == IMG_MODE_NEAREST or mode == IMG_MODE_GRID_CONSTANT)) else 0
    s.npad = npad
    s.pi[IW_RANK] = Int32(rank)
    s.pi[IW_MODE] = Int32(mode)
    s.pi[IW_RULE] = Int32(rule)
    s.pi[IW_NPAD] = Int32(npad)
    s.pi[IW_PIL] = Int32(0)
    s.pf[FW_CVAL] = cval
    for a in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
        var active = a < rank and orders[a] >= 0
        var n = in_d[a]
        s.pi[IW_IN + a] = Int32(n)
        s.pi[IW_OUT + a] = Int32(out_d[a])
        s.pi[IW_ACT + a] = Int32(1 if active else 0)
        s.pi[IW_ORD + a] = Int32(orders[a] if active else 0)
        var cd = n + 2 * npad if (active and npad > 0) else n
        s.pi[IW_CDIM + a] = Int32(cd)
        s.pf[FW_SCALE + a] = img_axis_scale(n, out_d[a], rule) if active else Float32(1)
        if active and orders[a] >= 2 and prefilter:
            s.pre_mask |= 1 << a
        if a >= rank and out_d[a] != 1:
            raise Error("image native ABI: an axis past the rank must have length 1")
    s.n_in = img_count(in_d, rank)
    s.n_out = img_count(out_d, rank)
    var nc = 1
    for a in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        nc *= Int(s.pi[IW_CDIM + a])
    s.n_coef = nc
    return s^


def img_gauss_radius(sigma: Float64) -> Int:
    """scipy `gaussian_filter1d`'s radius: int(truncate * sigma + 0.5)."""
    return Int(identical_mul64(IMG_GAUSS_TRUNCATE, sigma) + Float64(0.5))


def img_gauss_weights(sigma: Float64) raises -> List[Float32]:
    """scipy `_gaussian_kernel1d(sigma, 0, radius)`: exp(-0.5 / sigma^2 * x^2) for x = -radius .. radius, divided by
    their sum (summed from -radius), in float64 through the portable exp, then rounded to float32 once. Formed
    once per call from the parameter, on the host of either column (the same words on both)."""
    var r = img_gauss_radius(sigma)
    if r > IMG_GAUSS_MAX_RADIUS:
        raise Error("image native ABI: anti-aliasing sigma " + String(sigma) + " gives a radius above "
                    + String(IMG_GAUSS_MAX_RADIUS))
    var c = Float64(-0.5) / identical_mul64(sigma, sigma)
    var phi = List[Float64](length=2 * r + 1, fill=Float64(0))
    var total = Float64(0)
    for k in range(2 * r + 1):  # driver-loop: over the filter's taps (a parameter, not data)
        var x = Float64(k - r)
        var v = identical_exp64(identical_mul64(c, identical_mul64(x, x)))
        phi[k] = v
        total = total + v
    var w = List[Float32](length=2 * r + 1, fill=Float32(0))
    for k in range(2 * r + 1):  # driver-loop: over the filter's taps (a parameter, not data)
        w[k] = Float32(phi[k] / total)
    return w^


def img_pil_ksize(n_in: Int, n_out: Int, box0: Float32, box1: Float32, support: Float32) -> Int:
    """Pillow's tap bound of one axis: (int)ceil(support * max((box1 - box0) / out, 1)) * 2 + 1."""
    var scale = Float64(box1 - box0) / Float64(n_out)
    var fs = scale if scale >= Float64(1) else Float64(1)
    var sup = Float64(support) * fs
    var c = Int(sup)
    if Float64(c) < sup:
        c += 1
    return c * 2 + 1

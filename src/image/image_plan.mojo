# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
    7   pil, reduced     x, y            the pil words (in = the input's), red[5], fac[5],  box0[5], box1[5] (in
                                         start[5], stop[5]                                 reduced coordinates)

A per-axis order of -1 marks an identity axis (the output index is the input's: an axis the call does not resample,
a channel axis). `zoom` with two stages is nnU-Net's separate-z resampling: stage 1 in -> mid with ord1 (and the
clip, one range per group of the `groups` axes: nnU-Net resizes each channel and slice with its own call), stage 2
mid -> out with ord2 in mode2, no clip. `labels` is the label (segmentation) resample: orders 0..5 per stage
(0 the nearest gather, 1 the label vote, 2..5 the label splines: per-label one-hot masks resampled by the spline,
largest passing label; lane ref-gaps-2), stage 1 thresholded `>= 0.5`, stage 2 `> 0.5`.
"""
from image.resample_body import (
    IMG_MAX_RANK, IMG_NPAD, IMG_MODE_NEAREST, IMG_MODE_GRID_CONSTANT, IMG_RULE_GRID, IMG_RULE_ALIGNED,
    IMG_MODE_WRAP, IMG_MODE_REFLECT, IMG_MODE_MIRROR, IMG_MODE_CONSTANT, IMG_MODE_GRID_WRAP,
    IMG_FMODE_NEAREST, IMG_FMODE_WRAP, IMG_FMODE_REFLECT, IMG_FMODE_MIRROR, IMG_FMODE_CONSTANT,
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
comptime IMG_OP_PIL_REDUCED = 7  # lane ref-gaps-2: Pillow resize with reducing_gap (reduce, then the pil passes)
comptime IMG_OPERATIONS = 8
#: lane w912: where in the operation's word a device table reads which of its addresses are device memory (bit k: address k)
comptime IMG_LENT_SHIFT = 8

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
# op 7 (pil after Pillow's reduce): the pil words (PW_*, `in` the ORIGINAL lengths), then the reduced lengths, the
# per-axis reduce factors and the reduce box [start, stop) per axis; the floats are the pil box in reduced coordinates
comptime RW_RED = PW_LEN
comptime RW_FAC = RW_RED + IMG_MAX_RANK
comptime RW_START = RW_FAC + IMG_MAX_RANK
comptime RW_STOP = RW_START + IMG_MAX_RANK
comptime RW_LEN = RW_STOP + IMG_MAX_RANK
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


#: The most label values (integers from the smallest to the largest label word) a label spline resample takes.
comptime IMG_LABEL_MAX_VALUES = 65536
#: The float32 words one chunk of the label splines may hold (the one-hot stack, its padded coefficients and the
#: resampled masks): 2^27 words, 512 MiB. A memory bound from the lengths alone, never from the data's values.
comptime IMG_LABEL_BUDGET = 134217728


def img_label_stack_stage(rank: Int, in_d: List[Int], out_d: List[Int], orders: List[Int], k: Int) raises -> ImgStage:
    """The gather plan of a stack of `k` one-hot masks (image/resample_body.mojo "label splines"): a leading label
    axis, an identity axis, before the data's axes when the rank leaves room; at IMG_MAX_RANK the label axis is
    merged into axis 0, which must then be an identity axis (the flat layout is the same). skimage resize's gather:
    mode 'edge' (scipy 'nearest', padded by 12 before the prefilter), the grid rule, the prefilter, cval 0."""
    var sin = List[Int](length=IMG_MAX_RANK, fill=1)
    var sout = List[Int](length=IMG_MAX_RANK, fill=1)
    var so = List[Int](length=IMG_MAX_RANK, fill=-1)
    var r2 = rank
    if rank < IMG_MAX_RANK:
        r2 = rank + 1
        sin[0] = k
        sout[0] = k
        for a in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
            sin[a + 1] = in_d[a]
            sout[a + 1] = out_d[a]
            so[a + 1] = orders[a]
    else:
        if orders[0] >= 0 or in_d[0] != out_d[0]:
            raise Error("ValueError: mojolearn.image.resample_to_spacing: a label resample of order 2..5 over "
                        + String(IMG_MAX_RANK) + " axes needs axis 0 left unresampled (a channel axis)")
        for a in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
            sin[a] = in_d[a]
            sout[a] = out_d[a]
            so[a] = orders[a]
        sin[0] = k * in_d[0]
        sout[0] = k * out_d[0]
    return img_stage(r2, sin, sout, so, IMG_MODE_NEAREST, IMG_RULE_GRID, True, Float32(0))


def img_label_count(lo: Float32, hi: Float32, ok: Bool) raises -> Int:
    """The number of label values from the smallest label word `lo` to the largest `hi`, after the scan said
    whether every word is a finite integer below 2^24 in magnitude (`ok`)."""
    if not ok:
        raise Error("ValueError: mojolearn.image.resample_to_spacing: a label resample of order 2..5 takes finite"
                    + " integer label values below 2^24 in magnitude")
    var n = Int(hi) - Int(lo) + 1
    if n > IMG_LABEL_MAX_VALUES:
        raise Error("ValueError: mojolearn.image.resample_to_spacing: a label resample of order 2..5 takes at most "
                    + String(IMG_LABEL_MAX_VALUES) + " label values from the smallest label to the largest, got "
                    + String(n))
    return n


def img_label_chunk(rank: Int, in_d: List[Int], out_d: List[Int], orders: List[Int], n_labels: Int) raises -> Int:
    """How many masks one chunk resamples: as many as IMG_LABEL_BUDGET holds (one mask's stack, coefficient and
    output words each), at least 1, at most `n_labels`."""
    var one = img_label_stack_stage(rank, in_d, out_d, orders, 1)
    var per = one.n_in + one.n_coef + one.n_out
    var k = IMG_LABEL_BUDGET // max(per, 1)
    if k < 1:
        k = 1
    if k > n_labels:
        k = n_labels
    return k


def img_gauss_radius(sigma: Float64) -> Int:
    """scipy `gaussian_filter1d`'s radius: int(truncate * sigma + 0.5)."""
    return Int(identical_mul64(IMG_GAUSS_TRUNCATE, sigma) + Float64(0.5))


def img_gauss_weights(sigma: Float64) raises -> List[Float32]:
    """The Gaussian of scipy's own radius (`img_gauss_kernel`, order 0)."""
    var r = img_gauss_radius(sigma)
    if r > IMG_GAUSS_MAX_RADIUS:
        raise Error("image native ABI: anti-aliasing sigma " + String(sigma) + " gives a radius above "
                    + String(IMG_GAUSS_MAX_RADIUS))
    return img_gauss_kernel(sigma, 0, r)


def img_gauss_kernel(sigma: Float64, order: Int, r: Int) -> List[Float32]:
    """scipy `_gaussian_kernel1d(sigma, order, r)` as `correlate1d` takes it (reversed): exp(-0.5 / sigma^2 * x^2) for
    x = -r .. r, divided by their sum (summed from -r), times the polynomial q of the derivative of `order` (q_0 = 1,
    q_{k+1} = q_k' - x q_k / sigma^2) at -x, in float64 through the portable exp, then rounded to float32 once. Formed
    once per call from the parameters, on the host of either column (the same words on both). (lane w753: `order` and
    the radius, which ndimage.gaussian_filter takes.)"""
    var c = Float64(-0.5) / identical_mul64(sigma, sigma)
    var phi = List[Float64](length=2 * r + 1, fill=Float64(0))
    var total = Float64(0)
    for k in range(2 * r + 1):  # driver-loop: over the filter's taps (a parameter, not data)
        var x = Float64(k - r)
        var v = identical_exp64(identical_mul64(c, identical_mul64(x, x)))
        phi[k] = v
        total = total + v
    var w = List[Float32](length=2 * r + 1, fill=Float32(0))
    if order == 0:
        for k in range(2 * r + 1):  # driver-loop: over the filter's taps (a parameter, not data)
            w[k] = Float32(phi[k] / total)
        return w^
    # q's coefficients, one derivative a step
    var fall = Float64(-1) / identical_mul64(sigma, sigma)
    var q = List[Float64](length=order + 1, fill=Float64(0))
    q[0] = Float64(1)
    for _ in range(order):  # driver-loop: over the derivatives (a parameter)
        var grown = List[Float64](length=order + 1, fill=Float64(0))
        for i in range(order + 1):  # driver-loop: over the polynomial's coefficients (a parameter)
            var word = identical_mul64(Float64(i + 1), q[i + 1]) if i < order else Float64(0)
            if i > 0:
                word = word + identical_mul64(fall, q[i - 1])
            grown[i] = word
        q = grown^
    for k in range(2 * r + 1):  # driver-loop: over the filter's taps (a parameter, not data)
        var x = Float64(r - k)
        var value = q[order]
        for i in range(order - 1, -1, -1):  # driver-loop: over the polynomial's coefficients (a parameter)
            value = identical_mul64(value, x) + q[i]
        w[k] = Float32(identical_mul64(value, phi[k] / total))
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


# ---------------------------------------------------------------------------------------------------- the scipy requests
# The typed words of zoom, map_coordinates, spline_filter and spline_filter1d, formed ONCE per call from the admitted
# values (the door bindings/x_image_door.mojo calls these; so does the oracle check
# checks/native_tests/oracle_image.mojo). Lane oracle-G7, 2026-12-04: moved out of the door's inline code, the same
# words in the same order.


def img_scipy_mode_word(m: String) -> Int:
    """scipy.ndimage's boundary mode name as its IMG_MODE_* word ('grid-mirror' is 'reflect'); -1 for an unknown
    name (the door refuses it with the caller's value)."""
    if m == "nearest":
        return IMG_MODE_NEAREST
    if m == "wrap":
        return IMG_MODE_WRAP
    if m == "reflect" or m == "grid-mirror":
        return IMG_MODE_REFLECT
    if m == "mirror":
        return IMG_MODE_MIRROR
    if m == "constant":
        return IMG_MODE_CONSTANT
    if m == "grid-wrap":
        return IMG_MODE_GRID_WRAP
    if m == "grid-constant":
        return IMG_MODE_GRID_CONSTANT
    return -1


def img_round_half_even(x: Float64) -> Int:
    """Python's round() of a non-negative float64 (half to even)."""
    var r = Int(x)
    var d = x - Float64(r)
    if d > Float64(0.5):
        return r + 1
    if d < Float64(0.5):
        return r
    return r if r % 2 == 0 else r + 1


def img_identity_ok(order: Int, prefilter: Bool, mode: Int) -> Bool:
    """Whether an axis whose length does not change may be read as the identity (exactly the interpolating
    spline at the grid points): order <= 1, or a prefiltered spline, in every mode but scipy's legacy 'wrap'
    (its prefilter assumes a mirror boundary its taps do not follow, so even a unit zoom changes the edges)."""
    return (order <= 1 or prefilter) and mode != IMG_MODE_WRAP


def img_dims_words(mut ints: List[Int], d: List[Int]):
    for a in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
        ints.append(d[a] if a < len(d) else 1)


def img_zoom_out_dims(in_d: List[Int], zooms: List[Float64], where: String) raises -> List[Int]:
    """scipy.ndimage.zoom's output shape: round(n * zoom) per axis (half to even), refused when a zoom is not
    positive or an axis would be empty."""
    var out_d = List[Int]()
    for a in range(len(in_d)):  # small-loop(rank <= IMG_MAX_RANK)
        if not (zooms[a] > Float64(0)):
            raise Error("ValueError: " + where + ": zoom must be positive, got " + String(zooms[a]))
        var n = img_round_half_even(Float64(in_d[a]) * zooms[a])
        if n < 1:
            raise Error("ValueError: " + where + ": zoom " + String(zooms[a]) + " gives an empty axis " + String(a))
        out_d.append(n)
    return out_d^


def img_zoom_ints(in_d: List[Int], out_d: List[Int], order: Int, mode: Int, grid: Bool, prefilter: Bool) -> List[Int]:
    """IMG_OP_ZOOM's integer words for scipy.ndimage.zoom (no clip, no Gaussian, one pass)."""
    var rank = len(in_d)
    var ints = List[Int]()
    ints.append(rank)
    ints.append(mode)
    ints.append(IMG_RULE_GRID if grid else IMG_RULE_ALIGNED)
    ints.append(1 if prefilter else 0)
    ints.append(0)  # no clip
    ints.append(0)
    ints.append(0)
    ints.append(1)
    ints.append(mode)
    ints.append(0)
    img_dims_words(ints, in_d)
    img_dims_words(ints, out_d)
    img_dims_words(ints, out_d)
    for a in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
        if a >= rank or (in_d[a] == out_d[a] and img_identity_ok(order, prefilter, mode)):
            ints.append(-1)
        else:
            ints.append(order)
    for _ in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
        ints.append(-1)
    return ints^


def img_zoom_floats(cval: Float64) -> List[Float64]:
    """IMG_OP_ZOOM's float words for scipy.ndimage.zoom: cval, unit scale, no shift, no Gaussian."""
    var floats = List[Float64]()
    floats.append(cval)
    floats.append(Float64(1))
    floats.append(Float64(0))
    for _ in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
        floats.append(Float64(0))
    return floats^


def img_map_ints(in_d: List[Int], npts: Int, order: Int, mode: Int, prefilter: Bool) -> List[Int]:
    """IMG_OP_MAP_COORDINATES's integer words."""
    var ints = List[Int]()
    ints.append(len(in_d))
    ints.append(mode)
    ints.append(order)
    ints.append(1 if prefilter else 0)
    ints.append(npts)
    img_dims_words(ints, in_d)
    return ints^


def img_spline_ints(in_d: List[Int], order: Int, mode: Int, mask: Int) -> List[Int]:
    """IMG_OP_SPLINE_FILTER's integer words: `mask` the filtered axes (all of them for spline_filter, one bit for
    spline_filter1d)."""
    var ints = List[Int]()
    ints.append(len(in_d))
    ints.append(mode)
    ints.append(order)
    ints.append(mask)
    img_dims_words(ints, in_d)
    return ints^


# ---------------------------------------------------------------------------------------------------- the door's
# typed rules (typed-core L6b): moved out of bindings/x_image_door.mojo (same expressions).

def img_skimage_mode(m: String, where: String, mut fmode: Int) raises -> Int:
    """skimage `_to_ndimage_mode` (the numpy.pad names) with scipy's grid modes, and its filter mode."""
    if m == "constant":
        fmode = IMG_FMODE_CONSTANT
        return IMG_MODE_GRID_CONSTANT
    if m == "edge":
        fmode = IMG_FMODE_NEAREST
        return IMG_MODE_NEAREST
    if m == "symmetric":
        fmode = IMG_FMODE_REFLECT
        return IMG_MODE_REFLECT
    if m == "reflect":
        fmode = IMG_FMODE_MIRROR
        return IMG_MODE_MIRROR
    if m == "wrap":
        fmode = IMG_FMODE_WRAP
        return IMG_MODE_GRID_WRAP
    raise Error("ValueError: " + where + ": Unknown mode, or cannot translate mode. The mode should be one of"
                + " 'constant', 'edge', 'symmetric', 'reflect', or 'wrap'. Got " + m)


def img_lowres_axes(spacing: List[Float64]) -> List[Int]:
    """nnU-Net `get_lowres_axis`: the axes whose spacing is the largest (max / s == 1)."""
    var m = spacing[0]
    for a in range(len(spacing)):  # small-loop(the spatial axes)
        if spacing[a] > m:
            m = spacing[a]
    var out = List[Int]()
    for a in range(len(spacing)):  # small-loop(the spatial axes)
        if m / spacing[a] == Float64(1):
            out.append(a)
    return out^


def img_anisotropic(spacing: List[Float64], thr: Float64) -> Bool:
    """nnU-Net `get_do_separate_z`: max(spacing) / min(spacing) > threshold."""
    var lo = spacing[0]
    var hi = spacing[0]
    for a in range(len(spacing)):  # small-loop(the spatial axes)
        if spacing[a] < lo:
            lo = spacing[a]
        if spacing[a] > hi:
            hi = spacing[a]
    return hi / lo > thr


def img_spacing_length(current: Float64, target: Float64, n: Int) -> Int:
    """nnU-Net compute_new_shape: int(round(old_spacing / new_spacing * old_shape)), at least 1."""
    var m = img_round_half_even((current / target) * Float64(n))
    return m if m > 1 else 1


def img_separate_z(forced_given: Bool, forced: Bool, current: List[Float64], target: List[Float64], thr: Float64,
                   spatial: Int) -> Int:
    """nnU-Net's separate-z rule: the spatial index of the one low-resolution axis resampled on its own, or -1.
    A caller's `force_separate_z` decides when given (`forced` is read only then); otherwise an anisotropic
    current, then target, spacing. Two or three low-resolution axes resample together; a 2-D image has no z."""
    var sep = False
    var axes = List[Int]()
    if forced_given:
        sep = forced
        if sep:
            axes = img_lowres_axes(current)
    elif img_anisotropic(current, thr):
        sep = True
        axes = img_lowres_axes(current)
    elif img_anisotropic(target, thr):
        sep = True
        axes = img_lowres_axes(target)
    if sep and (len(axes) != 1 or spatial != 3):
        sep = False
    return axes[0] if sep else -1

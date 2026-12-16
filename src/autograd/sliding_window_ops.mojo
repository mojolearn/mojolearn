# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# THE SLIDING-WINDOW INFERENCE KERNELS (lane nn-3d-infer, 2026-11-29; autograd/sliding_window.mojo drives them).
#
# Codes OP_SWI_FIRST..OP_SWI_LAST (7140..7159), a family of their own in sequence/dispatch.mojo, tested after every
# family of before (a comptime chain: no existing launch pays anything). Shared by HostExec and DeviceExec, so the
# host column runs these same bodies.
#
# THE GEOMETRY DESCRIPTOR (p11, int32 bit patterns read with rn_word, uploaded once per call):
#   word 0 r (spatial rank, 1..3), 1 N (volumes), 2 C (input channels), 3 OC (output channels), 4 PR (window
#   voxels), 5 PSP (padded volume voxels), 6 PS (volume voxels), 7 unused;
#   axis k (k = 0 .. r - 1, base 8 + 8 k): R (window), S (volume), Sp = max(S, R) (padded), pad_lo, I (step),
#   n (windows along the axis), c (colours along the axis), unused.
#
# WINDOWS AND THEIR ORDER. Along axis k window i starts at min(i * I, Sp - R) (MONAI's dense_patch_slices); the
# windows are coloured i mod c, with c the smallest count for which windows of one colour never overlap
# (autograd/sliding_window.mojo swi_colours). A colour class (one colour per axis, classes in lexicographic order,
# axis 0 slowest) holds, per volume, the windows of those colours, numbered lexicographically (axis 0 slowest),
# volume n's before volume n + 1's. One BLEND launch covers patches of ONE class, which never overlap, so every
# voxel is written by at most one thread of a launch (no atomics), and the launches run in class order.
#
# THE ORDER THAT DECIDES THE BITS. Each padded voxel's sums are
#   num = (((0 + w_1 q_1) + w_2 q_2) + ...),  den = (((0 + w_1) + w_2) + ...)
# over the windows covering it, in ascending colour-class order (each class covers a voxel at most once), each
# product rounded once (identical_mul), each sum rounded once, ftz on every store; the result is num / den
# (identical_div). q is the window's prediction, or with mirror test-time augmentation the mean of the predictions
# over the mirror combinations: ((p_0 + p_1') + p_2') + ... in the combination order of
# autograd/sliding_window.mojo swi_mirror_masks (p_m' is prediction m flipped back), then one identical_div by
# their count. The Gaussian weight of window voxel e is (g_0(e_0) g_1(e_1)) g_2(e_2), g_k(x) =
# exp((x - (R_k - 1) / 2)^2 / den_k) with den_k = -2 sigma_k^2 rounded to float32 once on the host, every product
# rounded once, then clamped below at max(that map's minimum, 1e-3) as MONAI's compute_importance_map does.
from sequence.ops import FP, Args, ld, st, add, mul
from autograd.rankn import rn_word
from checks.numerics import ftz, identical_div, identical_exp

comptime OP_SWI_WEIGHTS = 7140
comptime OP_SWI_EXTRACT = 7141
comptime OP_SWI_TTA = 7142
comptime OP_SWI_BLEND = 7143
comptime OP_SWI_FINISH = 7144
comptime OP_SWI_FIRST = OP_SWI_WEIGHTS
comptime OP_SWI_LAST = 7159

comptime SWD_R = 0
comptime SWD_N = 1
comptime SWD_C = 2
comptime SWD_OC = 3
comptime SWD_PR = 4
comptime SWD_PSP = 5
comptime SWD_PS = 6
comptime SWD_AXIS = 8
comptime SWD_AXIS_WORDS = 8
comptime SWA_R = 0
comptime SWA_S = 1
comptime SWA_SP = 2
comptime SWA_PAD = 3
comptime SWA_STEP = 4
comptime SWA_N = 5
comptime SWA_C = 6
comptime SWD_WORDS = SWD_AXIS + 3 * SWD_AXIS_WORDS

#: padding modes (MONAI's PytorchPadMode, torch.nn.functional.pad's): a window that reaches past a volume smaller
#: than it reads the constant `cval`, the mirror without the edge (reflect), the edge (replicate) or the wrap
comptime SWI_PAD_CONSTANT = 0
comptime SWI_PAD_REFLECT = 1
comptime SWI_PAD_REPLICATE = 2
comptime SWI_PAD_CIRCULAR = 3

#: blend modes (MONAI's BlendMode)
comptime SWI_BLEND_CONSTANT = 0
comptime SWI_BLEND_GAUSSIAN = 1


@always_inline
def _ax(d: FP, k: Int, w: Int) -> Int:
    return rn_word(d, SWD_AXIS + SWD_AXIS_WORDS * k + w)


@always_inline
def swi_members(d: FP, k: Int, colour: Int) -> Int:
    """The windows of colour `colour` along axis k: ceil((n - colour) / c)."""
    var c = _ax(d, k, SWA_C)
    return (_ax(d, k, SWA_N) - colour + c - 1) // c


@always_inline
def swi_start(d: FP, k: Int, cls: Int, m: Int) -> Int:
    """The start along axis k of member m (of one volume) of colour class `cls`: the class's colour and the
    member's index along k decoded lexicographically (axis 0 slowest), then min(i * I, Sp - R)."""
    var r = rn_word(d, SWD_R)
    var cdiv = 1
    var mdiv = 1
    for q in range(k + 1, r):  # small-loop(r - k - 1: at most 2 later axes): index decode, no data
        cdiv *= _ax(d, q, SWA_C)
    var colour = (cls // cdiv) % _ax(d, k, SWA_C)
    for q in range(k + 1, r):  # small-loop(r - k - 1: at most 2 later axes): index decode, no data
        var cq = (cls // _swi_cdiv(d, q, r)) % _ax(d, q, SWA_C)
        mdiv *= swi_members(d, q, cq)
    var member = (m // mdiv) % swi_members(d, k, colour)
    var i = colour + _ax(d, k, SWA_C) * member
    var s = i * _ax(d, k, SWA_STEP)
    var last = _ax(d, k, SWA_SP) - _ax(d, k, SWA_R)
    return s if s < last else last


@always_inline
def _swi_cdiv(d: FP, k: Int, r: Int) -> Int:
    var cdiv = 1
    for q in range(k + 1, r):  # small-loop(r - k - 1: at most 2 later axes): index decode, no data
        cdiv *= _ax(d, q, SWA_C)
    return cdiv


@always_inline
def _swi_gauss(d: FP, k: Int, e: Int, den: Float32) -> Float32:
    """g_k(e) = exp((e - (R - 1) / 2)^2 / den), den = -2 sigma^2 (float32); (e - (R - 1) / 2) is a multiple of
    1/2, exact in float32, and so is its square for any window under 2^11."""
    var x = Float32(2 * e - (_ax(d, k, SWA_R) - 1)) * Float32(0.5)
    return ftz(identical_exp(ftz(identical_div(mul(x, x), den))))


@always_inline
def _swi_den(a: Args, k: Int) -> Float32:
    if k == 0:
        return a.f1
    if k == 1:
        return a.f2
    return a.f3


@always_inline
def op_swi_weights(t: Int, a: Args):
    """p0[t] = the weight of window voxel t (row-major over the window axes). i0 the blend mode; f1..f3 den_k."""
    if a.i0 == SWI_BLEND_CONSTANT:
        st(a.p0, t, Float32(1))
        return
    var d = a.p11
    var r = rn_word(d, SWD_R)
    var w = Float32(1)
    var corner = Float32(1)
    var rem = t
    var e0 = 0
    var e1 = 0
    var e2 = 0
    # the voxel's window coordinates, last axis fastest
    for q in range(r):  # small-loop(r: at most 3 axes): index decode, no data
        var k = r - 1 - q
        var rk = _ax(d, k, SWA_R)
        var ek = rem % rk
        rem = rem // rk
        if k == 0:
            e0 = ek
        elif k == 1:
            e1 = ek
        else:
            e2 = ek
    # the products in axis order, as MONAI's (g_0 * g_1) * g_2; the corner (e = 0 on every axis) is the map's
    # minimum (every factor is largest at the centre and the products are monotone)
    for k in range(r):  # small-loop(r: at most 3 axes): the window's separable weight, no data
        var ek = e0 if k == 0 else (e1 if k == 1 else e2)
        var den = _swi_den(a, k)
        w = mul(w, _swi_gauss(d, k, ek, den)) if k > 0 else _swi_gauss(d, k, ek, den)
        corner = mul(corner, _swi_gauss(d, k, 0, den)) if k > 0 else _swi_gauss(d, k, 0, den)
    var floor = corner if corner > Float32(1.0e-3) else Float32(1.0e-3)
    st(a.p0, t, w if w > floor else floor)


@always_inline
def _swi_source(o: Int, s: Int, mode: Int, mut outside: Bool) -> Int:
    """The volume coordinate a padded coordinate o reads along an axis of size s (o may lie outside [0, s))."""
    if o >= 0 and o < s:
        return o
    if mode == SWI_PAD_REFLECT:
        return -o if o < 0 else 2 * (s - 1) - o
    if mode == SWI_PAD_REPLICATE:
        return 0 if o < 0 else s - 1
    if mode == SWI_PAD_CIRCULAR:
        return ((o % s) + s) % s
    outside = True
    return 0


@always_inline
def op_swi_extract(t: Int, a: Args):
    """p1[t] = word t of the batch's patches (B, C, *R) cut from the volumes p0 (N, C, *S), each window read
    flipped along the axes of mask i3 (mirror test-time augmentation; 0 none). i0 the colour class, i1 the first
    member of the batch, i5 the class's members per volume, i4 the padding mode, f0 cval."""
    var d = a.p11
    var r = rn_word(d, SWD_R)
    var C = rn_word(d, SWD_C)
    var PR = rn_word(d, SWD_PR)
    var PS = rn_word(d, SWD_PS)
    var b = t // (C * PR)
    var rest = t - b * C * PR
    var c = rest // PR
    var e = rest - c * PR
    var j = a.i1 + b
    var n = j // a.i5
    var m = j - n * a.i5
    var offset = 0
    var stride = 1
    var outside = False
    for q in range(r):  # small-loop(r: at most 3 axes): index decode, no data
        var k = r - 1 - q
        var rk = _ax(d, k, SWA_R)
        var ek = e % rk
        e = e // rk
        if (a.i3 >> k) & 1 == 1:
            ek = rk - 1 - ek
        var o = swi_start(d, k, a.i0, m) + ek - _ax(d, k, SWA_PAD)
        var sk = _ax(d, k, SWA_S)
        offset += _swi_source(o, sk, a.i4, outside) * stride
        stride *= sk
    var v = a.f0
    if not outside:
        v = ld(a.p0, (n * C + c) * PS + offset)
    st(a.p1, t, v)


@always_inline
def op_swi_tta(t: Int, a: Args):
    """p0[t] (the batch's (B, OC, *R) prediction sum) = p1[t'] when i4 is 1 (the first combination), else
    p0[t] + p1[t']: t' is t flipped along the axes of mask i3, the prediction of a flipped patch flipped back."""
    var d = a.p11
    var r = rn_word(d, SWD_R)
    var PR = rn_word(d, SWD_PR)
    var line = t // PR
    var e = t - line * PR
    var src = 0
    var stride = 1
    for q in range(r):  # small-loop(r: at most 3 axes): index decode, no data
        var k = r - 1 - q
        var rk = _ax(d, k, SWA_R)
        var ek = e % rk
        e = e // rk
        if (a.i3 >> k) & 1 == 1:
            ek = rk - 1 - ek
        src += ek * stride
        stride *= rk
    var p = ld(a.p1, line * PR + src)
    if a.i4 == 1:
        st(a.p0, t, p)
    else:
        st(a.p0, t, add(ld(a.p0, t), p))


@always_inline
def op_swi_blend(t: Int, a: Args):
    """Window voxel e of batch patch b (t = b PR + e): p3[n, pos] += w and p2[n, oc, pos] += w q for every output
    channel, q = p0[b, oc, e] / i2 (i2 the mirror combinations; no division for 1), w = p1[e]. The patches of one
    launch are of one colour class and never overlap, so no two threads write one word. i0 the class, i1 the
    first member, i5 the members per volume."""
    var d = a.p11
    var r = rn_word(d, SWD_R)
    var OC = rn_word(d, SWD_OC)
    var PR = rn_word(d, SWD_PR)
    var PSP = rn_word(d, SWD_PSP)
    var b = t // PR
    var e = t - b * PR
    var j = a.i1 + b
    var n = j // a.i5
    var m = j - n * a.i5
    var pos = 0
    var stride = 1
    var rem = e
    for q in range(r):  # small-loop(r: at most 3 axes): index decode, no data
        var k = r - 1 - q
        var rk = _ax(d, k, SWA_R)
        var ek = rem % rk
        rem = rem // rk
        pos += (swi_start(d, k, a.i0, m) + ek) * stride
        stride *= _ax(d, k, SWA_SP)
    var w = ld(a.p1, e)
    st(a.p3, n * PSP + pos, add(ld(a.p3, n * PSP + pos), w))
    var count = Float32(a.i2)
    for oc in range(OC):  # small-loop(OC: the model's output channels, model structure): one voxel's channels
        var q = ld(a.p0, (b * OC + oc) * PR + e)
        if a.i2 > 1:
            q = ftz(identical_div(q, count))
        var at = (n * OC + oc) * PSP + pos
        st(a.p2, at, add(ld(a.p2, at), mul(w, q)))


@always_inline
def op_swi_finish(t: Int, a: Args):
    """p2[t] (the (N, OC, *S) result) = p0[n, oc, pos] / p1[n, pos], pos the padded voxel of volume voxel t."""
    var d = a.p11
    var r = rn_word(d, SWD_R)
    var OC = rn_word(d, SWD_OC)
    var PS = rn_word(d, SWD_PS)
    var PSP = rn_word(d, SWD_PSP)
    var line = t // PS
    var e = t - line * PS
    var n = line // OC
    var pos = 0
    var stride = 1
    for q in range(r):  # small-loop(r: at most 3 axes): index decode, no data
        var k = r - 1 - q
        var sk = _ax(d, k, SWA_S)
        var ek = e % sk
        e = e // sk
        pos += (ek + _ax(d, k, SWA_PAD)) * stride
        stride *= _ax(d, k, SWA_SP)
    st(a.p2, t, ftz(identical_div(ld(a.p0, line * PSP + pos), ld(a.p1, n * PSP + pos))))


@always_inline
def apply_sliding_window[OP: Int](t: Int, a: Args):
    comptime if OP == OP_SWI_WEIGHTS:
        op_swi_weights(t, a)
    elif OP == OP_SWI_EXTRACT:
        op_swi_extract(t, a)
    elif OP == OP_SWI_TTA:
        op_swi_tta(t, a)
    elif OP == OP_SWI_BLEND:
        op_swi_blend(t, a)
    elif OP == OP_SWI_FINISH:
        op_swi_finish(t, a)

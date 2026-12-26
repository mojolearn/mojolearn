# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A RANGE OF ONE LAUNCH'S ELEMENTS ON THE HOST (lane w944, 2026-12-26; the one caller is sequence/exec.mojo's
`HostExec`, no GPU unit imports it). Three element bodies spend most of an element on finding out where it is: they read
a descriptor of twenty words and divide by its extents, for one copied word or a chain of nine products. A device thread
has to; a host task owns contiguous elements, so it decodes its first one and steps to the next by additions.

The words are the element bodies', element for element:
  OP_RNV_IM2COL    autograd/rankn_conv_ops.mojo `op_rnv_im2col`: a copy (flushed), +0.0 in the padding
  OP_RNV_CONV_OUT  `op_rnv_conv_out`: `conv_out_val`, the value body both call
  OP_RN_BMM        autograd/rankn_bmm_ops.mojo `op_rn_bmm`: `_rnb_chain`, the chain both call; a product with outer
                   contraction axes (a broadcast operand's gradient) runs `op_rn_bmm` itself
Elements are independent and each is written once, so where a range starts or ends moves no bit
(checks/native_tests/host_grain_check.mojo compares every split against `op_*` element by element)."""
from autograd.rankn import rn_word
from autograd.rankn_bmm_ops import OP_RN_BMM, RNB_HEAD, RNB_REC, _rnb_chain, op_rn_bmm
from autograd.rankn_conv_ops import (
    NN_CONV3D_SABOTAGE_CONV, OP_RNV_CONV_OUT, OP_RNV_IM2COL, RN_DEPTH_D, RN_DEPTH_DD, RN_DEPTH_KD, RN_DEPTH_OD,
    RN_DEPTH_PD, RN_DEPTH_SD, SEQ_BLOCKS_SABOTAGE_CONV, _xd, _xf,
)
from checks.numerics import ftz
from sequence.ops import Args, st
from x_cnn.ops import canon, conv_out_val
from x_cnn.shape_words import (
    CP_C, CP_DH, CP_DW, CP_H, CP_KH, CP_KW, CP_LEN, CP_OC, CP_OH, CP_OW, CP_PH, CP_PW, CP_SH, CP_SW, CP_W,
)

#: The most free axes of a batched product's descriptor (autograd/rankn_bmm_ops.mojo's header).
comptime _RNB_AXES = 8


@always_inline
def host_range_served[OP: Int]() -> Bool:
    """(compile time) OP has a range form here."""
    return OP == OP_RNV_IM2COL or OP == OP_RNV_CONV_OUT or OP == OP_RN_BMM


@always_inline
def host_range[OP: Int](lo: Int, hi: Int, a: Args):
    """Elements lo .. hi - 1 of OP (`host_range_served`)."""
    comptime if OP == OP_RNV_IM2COL:
        _im2col(lo, hi, a)
    elif OP == OP_RNV_CONV_OUT:
        _conv_out(lo, hi, a)
    elif OP == OP_RN_BMM:
        _bmm(lo, hi, a)


def host_bmm_weight(a: Args) -> Int:
    """The scalar operations of one word of OP_RN_BMM: two a term of its chain, the outer coordinates' terms included.
    Read from the descriptor, once a launch."""
    var d = a.p11
    var base = RNB_HEAD + RNB_REC * rn_word(d, 0)
    var terms = max(rn_word(d, 2), 1)
    for c in range(rn_word(d, 1)):  # small-loop(tensor rank, at most 8): the outer contraction's extents
        terms *= max(rn_word(d, base + RNB_REC * c), 1)
    return 2 * terms + 4


def _im2col(lo: Int, hi: Int, a: Args):
    """cols[r, q]: r = ((n OD + od) OH + oh) OW + ow, q = ((c KD + kd) KH + kh) KW + kw. A row's place is decoded once;
    along it the taps step by additions, KW words a run."""
    var d = a.p11
    var C = rn_word(d, CP_C)
    var H = rn_word(d, CP_H)
    var W = rn_word(d, CP_W)
    var KH = rn_word(d, CP_KH)
    var KW = rn_word(d, CP_KW)
    var OH = rn_word(d, CP_OH)
    var OW = rn_word(d, CP_OW)
    var SH = rn_word(d, CP_SH)
    var SW = rn_word(d, CP_SW)
    var PH = rn_word(d, CP_PH)
    var PW = rn_word(d, CP_PW)
    var DH = rn_word(d, CP_DH)
    var DW = rn_word(d, CP_DW)
    var D = rn_word(d, CP_LEN + RN_DEPTH_D)
    var KD = rn_word(d, CP_LEN + RN_DEPTH_KD)
    var SD = rn_word(d, CP_LEN + RN_DEPTH_SD)
    var PD = rn_word(d, CP_LEN + RN_DEPTH_PD)
    var DD = rn_word(d, CP_LEN + RN_DEPTH_DD)
    var OD = rn_word(d, CP_LEN + RN_DEPTH_OD)
    var ckk = C * KD * KH * KW
    var sp = OH * OW
    var t = lo
    var r = lo // ckk
    var q = lo - r * ckk
    while t < hi:  # the rows of the range
        var nd = r // sp
        var rem = r - nd * sp
        var oh = rem // OW
        var n = nd // OD
        var z0 = (nd - n * OD) * SD - PD
        var h0 = oh * SH - PH
        var w0 = (rem - oh * OW) * SW - PW
        var end = min(hi, t + ckk - q)
        var cd = q // (KH * KW)
        var k = q - cd * KH * KW
        var kh = k // KW
        var kw = k - kh * KW
        var c = cd // KD
        var kd = cd - c * KD
        while t < end:  # the row's taps, a run along the width at a time
            var tap = kd
            comptime if NN_CONV3D_SABOTAGE_CONV:
                tap = KD - 1 - kd
            var z = z0 + tap * DD
            var h = h0 + kh * DH
            var stop = min(KW - kw, end - t)
            if z >= 0 and z < D and h >= 0 and h < H:
                var base = (((n * C + c) * D + z) * H + h) * W
                for j in range(stop):
                    var w = w0 + (kw + j) * DW
                    a.p1.unsafe_store(t + j, ftz(a.p0.unsafe_load(base + w)) if w >= 0 and w < W else Float32(0))
            else:
                for j in range(stop):
                    a.p1.unsafe_store(t + j, Float32(0))
            t += stop
            kw = 0
            kh += 1
            if kh == KH:
                kh = 0
                kd += 1
                if kd == KD:
                    kd = 0
                    c += 1
        q = 0
        r += 1


def _conv_out(lo: Int, hi: Int, a: Args):
    """out[n, oc, s] = y2[n S + s, oc] (+ bias[oc]): along the flat output position s the source steps OC words."""
    var d = a.p11
    var OC = rn_word(d, CP_OC)
    var S = rn_word(d, CP_LEN + RN_DEPTH_OD) * rn_word(d, CP_OH) * rn_word(d, CP_OW)
    var plane = lo // S
    var s = lo - plane * S
    var n = plane // OC
    var oc = plane - n * OC
    var t = lo
    while t < hi:  # the planes of the range
        var stop = min(S - s, hi - t)
        var at = (n * S + s) * OC + oc
        for j in range(stop):
            var y = a.p0.unsafe_load(at + j * OC)
            comptime if SEQ_BLOCKS_SABOTAGE_CONV:
                a.p2.unsafe_store(t + j, canon(ftz(y)))
            else:
                a.p2.unsafe_store(t + j, conv_out_val(y, _xf(a.p1), oc, _xd(d)))
        t += stop
        s = 0
        oc += 1
        if oc == OC:
            oc = 0
            n += 1


def _bmm(lo: Int, hi: Int, a: Args):
    """C[t], one chain of products a word: the operands' offsets step with the free axes, the last fastest."""
    var d = a.p11
    var nf = rn_word(d, 0)
    if rn_word(d, 1) > 0:
        for t in range(lo, hi):
            op_rn_bmm(t, a)
        return
    var K = rn_word(d, 2)
    var sak = rn_word(d, 3)
    var sbk = rn_word(d, 4)
    var extent = Array[Int, _RNB_AXES](fill=1)
    var step_a = Array[Int, _RNB_AXES](fill=0)
    var step_b = Array[Int, _RNB_AXES](fill=0)
    var at = Array[Int, _RNB_AXES](fill=0)
    var at_a = a.i0
    var at_b = a.i1
    var rem = lo
    var j = nf - 1
    while j >= 0:  # small-loop(nf: tensor rank, at most 8): the first word's place
        var w = RNB_HEAD + RNB_REC * j
        extent[j] = rn_word(d, w)
        step_a[j] = rn_word(d, w + 1)
        step_b[j] = rn_word(d, w + 2)
        at[j] = rem % extent[j]
        rem = rem // extent[j]
        at_a += at[j] * step_a[j]
        at_b += at[j] * step_b[j]
        j -= 1
    for t in range(lo, hi):
        st(a.p2, t, _rnb_chain(a, at_a, sak, at_b, sbk, K, Float32(0.0)))
        j = nf - 1
        while j >= 0:  # small-loop(nf): one step of the last axis; an axis at its end starts again and steps the next
            at[j] += 1
            at_a += step_a[j]
            at_b += step_b[j]
            if at[j] < extent[j]:
                break
            at_a -= extent[j] * step_a[j]
            at_b -= extent[j] * step_b[j]
            at[j] = 0
            j -= 1

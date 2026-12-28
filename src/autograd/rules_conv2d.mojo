# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# The backward rules of the tape's rank-4 conv2d and pools (lane
# ag-rankn-conv, plan AUTOGRAD_RANKN (git history) section 2.8). The forwards are
# autograd/rankn_conv.mojo; the kernels autograd/rankn_conv_ops.mojo.
#
# Custom tags 176..191 are this lane's block (RN_CONV2D 176, RN_MAXPOOL2D
# 177, RN_AVGPOOL2D 178; 179..191 reserved). The x_cnn rules (99..111) run on
# cnn_ctx; these are tape-executor rules on any Exec.
#
# SAVED ARGS (written by the forwards):
#   RN_CONV2D   p0 cols [rows, C KH KW] (the forward's im2col, kept), p2 the
#               GEMM scratch y2 [rows, OC] (reused as grow: the forward no
#               longer reads it), p4 dcols [rows, C KH KW] (when x needs a
#               gradient), p5 the bias fold's partials (when b needs one),
#               p11 the CP_* descriptor; i0 1 with a bias, i1 rows = N OH OW,
#               i2 C KH KW, i3 OC, i4 x's element count, i5 / i6 / i7 x / w /
#               b need a gradient, i8 groups (1 for an ungrouped
#               convolution); with groups > 1, p6 the dW product's OP_RN_BMM
#               descriptor (when w needs a gradient) and p7 the dcols
#               product's (when x needs one).
#   RN_MAXPOOL2D p10 the winners (int32 patterns), p11 the PP_* descriptor;
#               i4 x's element count, i5 x needs a gradient.
#   RN_AVGPOOL2D p11 the PP_* descriptor; i4, i5 as the max pool.
#
# VJP LAUNCHES (every destination word written once, so no zero fill:
# zeroed_destination False everywhere; an input that needs no gradient is
# never touched).
#   conv2d: OP_RNV_CONV_GROWS (grow = dout in rows layout, a copy), then
#     dW [OC, C KH KW] = grow^T @ cols (OP_GEMM), db = the tape's blocked
#     fold of grow over its rows (AXIS_ROWS, factor 1: the tape's column-sum
#     order), dcols = grow @ W (OP_GEMM), dx = OP_RNV_COL2IM (each pixel's
#     taps in (kh, kw) ascending order). Up to 5 launches plus the fold's.
#     groups > 1: the same launches with the two OP_GEMMs replaced by one
#     OP_RN_BMM each over every group (dW block g = grow's block g ^T @
#     cols's block g, k = rows ascending; dcols block g = grow's block g @
#     W block g, k = OC / groups ascending), each word one fma chain from
#     +0.0 (op_gemm's chain over that group's terms).
#   max_pool2d: OP_RNV_MAXPOOL_VJP (one thread an x word). 1 launch.
#   avg_pool2d: OP_RNV_AVGPOOL_VJP. 1 launch.
from autograd.tape import BackwardRules
from autograd.fold import blocked_fold
from autograd.ops import AXIS_ROWS
from autograd.rankn_conv_ops import (
    OP_RNV_CONV_GROWS, OP_RNV_COL2IM, OP_RNV_MAXPOOL_VJP, OP_RNV_AVGPOOL_VJP,
    OP_RNV_BN_RED, OP_RNV_BN_RED_FIN, OP_RNV_BN_DX, OP_RNV_BN_DX_EVAL,
    OP_RNV_DIRECT_FWD, OP_RNV_DIRECT_DW, OP_RNV_DIRECT_FIN, OP_RNV_DIRECT_DX,
)
from sequence.exec_trait import Exec
from autograd.rankn_bmm_ops import OP_RN_BMM
from sequence.ops import FP, Args, OP_GEMM, dummy_ptr
from sequence.gemm_split import gemm_split_shape, gemm_split_block

comptime RN_CONV2D = 176
comptime RN_MAXPOOL2D = 177
comptime RN_AVGPOOL2D = 178
# Sequential's batch norm (lane seq-blocks-3; autograd/rankn_conv.mojo rankn_batch_norm)
comptime RN_BATCH_NORM = 179
# lane conv3d-direct-1: the direct (column-free) 3-D convolution and transposed convolution
# (autograd/rankn_conv_direct.mojo; their VJPs below)
comptime RN_CONV_DIRECT = 180
comptime RN_CT_DIRECT = 181

# the three grouped products of a grouped convolution (rn_conv_group_words)
comptime RNG_FWD = 0
comptime RNG_DW = 1
comptime RNG_DCOLS = 2


# ---------------------------------------------------------------- direct convolution launches (lane conv3d-direct-1)
def rn_direct_split(M: Int, N: Int, K: Int, groups: Int) -> Int:
    """The block length R of the tape GEMM's split order for the ungrouped M x N x K product the column path would
    launch (sequence/gemm_split.mojo gemm_split_shape / gemm_split_block), or 0 for one chain (every grouped
    product: OP_RN_BMM never splits). Shape only, so the host and every vendor choose alike."""
    if groups != 1 or not gemm_split_shape(M, N, K):
        return 0
    return gemm_split_block(K)


def rn_direct_blocks(K: Int, R: Int) -> Int:
    """The number of split blocks of a K-term chain of block length R (1 for one chain)."""
    if R <= 0:
        return 1
    return (K + R - 1) // R


def rn_direct_fwd[E: Exec](
    mut ex: E, dst: FP, xv: FP, wv: FP, bv: FP, desc: FP, count: Int, groups: Int, R: Int, chain: Int,
) raises:
    """dst (output space, count words) = the direct forward (OP_RNV_DIRECT_FWD): one launch, one thread a word."""
    var a = Args()
    a.p0 = xv
    a.p1 = wv
    a.p2 = dst
    a.p3 = bv
    a.p11 = desc
    a.i0 = groups
    a.i2 = R
    a.i9 = chain
    ex.launch[OP_RNV_DIRECT_FWD](a, count)


def rn_direct_dw[E: Exec](
    mut ex: E, dst: FP, gy: FP, xv: FP, desc: FP, scratch: FP, groups: Int, rows: Int, cells: Int, R: Int,
) raises:
    """dst (cells = OC Cg KK words) = the direct weight gradient: R = 0 one launch of one chain a word; otherwise
    one launch of every (block, word) partial into scratch (S cells words) and OP_RNV_DIRECT_FIN's ordered fold."""
    var a = Args()
    a.p0 = gy
    a.p1 = xv
    a.p11 = desc
    a.i0 = groups
    a.i3 = cells
    a.i4 = rows
    if R <= 0:
        a.p2 = dst
        a.i2 = rows
        a.i9 = rows
        ex.launch[OP_RNV_DIRECT_DW](a, cells)
        return
    var S = rn_direct_blocks(rows, R)
    a.p2 = scratch
    a.i2 = R
    a.i9 = R
    ex.launch[OP_RNV_DIRECT_DW](a, S * cells)
    var f = Args()
    f.p0 = scratch
    f.p2 = dst
    f.i0 = S
    f.i3 = cells
    f.i9 = S
    ex.launch[OP_RNV_DIRECT_FIN](f, cells)


def rn_direct_dx[E: Exec](
    mut ex: E, dst: FP, gy: FP, wv: FP, bv: FP, desc: FP, count: Int, groups: Int, R: Int, with_bias: Bool,
    chain: Int,
) raises:
    """dst (input space, count words) = the direct input gradient (OP_RNV_DIRECT_DX), + bias when with_bias (the
    transposed convolution's output): one launch, one thread a word."""
    var a = Args()
    a.p0 = gy
    a.p1 = wv
    a.p2 = dst
    a.p3 = bv
    a.p11 = desc
    a.i0 = groups
    a.i1 = 1 if with_bias else 0
    a.i2 = R
    a.i9 = chain
    ex.launch[OP_RNV_DIRECT_DX](a, count)


def rn_conv_gemm[E: Exec](
    mut ex: E, dst: FP, a: FP, b: FP, m: Int, n: Int, k: Int,
    sam: Int, sak: Int, sbk: Int, sbn: Int,
) raises:
    """dst[m, n] (dense, row stride n) = sum over k ascending of A(m, k) B(k, n),
    A(m, k) = a[m sam + k sak], B(k, n) = b[k sbk + n sbn]: one OP_GEMM
    launch, the tape's GEMM word (tape.mojo _gemm's arguments)."""
    var args = Args()
    args.p0 = a
    args.p1 = b
    args.p2 = dst
    args.i0 = m
    args.i1 = n
    args.i2 = k
    args.i3 = sam
    args.i4 = sak
    args.i5 = sbk
    args.i6 = sbn
    args.i8 = n
    ex.launch[OP_GEMM](args, m * n)


def rn_conv_group_words(which: Int, rows: Int, C: Int, OC: Int, KK: Int, groups: Int) raises -> List[Int]:
    """The OP_RN_BMM descriptor (autograd/rankn_bmm_ops.mojo header: nf,
    nc, K, sak, sbk, then extent, A stride, B stride per free axis) of one
    of a grouped convolution's three products, over G = groups blocks of
    Cg = C / G input channels and OCg = OC / G outputs; cols is
    [rows, C KK] (group g's taps the columns g Cg KK ..), W [OC, Cg KK],
    grow [rows, OC]. Shape words only.

    RNG_FWD   y2[r, g, o]   = sum_q cols[r, g Cg KK + q] W[g OCg + o, q]
    RNG_DW    dW[g, o, q]   = sum_r grow[r, g OCg + o] cols[r, g Cg KK + q]
    RNG_DCOLS dcols[r, g, q] = sum_o grow[r, g OCg + o] W[g OCg + o, q]
    """
    if groups < 1 or C % groups != 0 or OC % groups != 0:
        raise Error("conv2d: groups must divide the input channels and out_channels")
    var G = groups
    var ckk = C * KK
    var cgkk = (C // G) * KK
    var ocg = OC // G
    var w = List[Int]()
    w.append(3)
    w.append(0)
    if which == RNG_FWD:
        # A = cols, B = W; K = Cg KK
        w.append(cgkk); w.append(1); w.append(1)
        w.append(rows); w.append(ckk); w.append(0)
        w.append(G); w.append(cgkk); w.append(ocg * cgkk)
        w.append(ocg); w.append(0); w.append(cgkk)
    elif which == RNG_DW:
        # A = grow, B = cols; K = rows
        w.append(rows); w.append(OC); w.append(ckk)
        w.append(G); w.append(ocg); w.append(cgkk)
        w.append(ocg); w.append(1); w.append(0)
        w.append(cgkk); w.append(0); w.append(1)
    elif which == RNG_DCOLS:
        # A = grow, B = W; K = OCg
        w.append(ocg); w.append(1); w.append(cgkk)
        w.append(rows); w.append(OC); w.append(0)
        w.append(G); w.append(ocg); w.append(ocg * cgkk)
        w.append(cgkk); w.append(0); w.append(1)
    else:
        raise Error("conv2d: unknown grouped product")
    return w^


def rn_conv_group_gemm[E: Exec](mut ex: E, dst: FP, a: FP, b: FP, desc: FP, count: Int) raises:
    """dst (dense, count words) = the grouped product `desc` describes
    (rn_conv_group_words), A from a, B from b: one OP_RN_BMM launch, one
    thread a word."""
    var args = Args()
    args.p0 = a
    args.p1 = b
    args.p2 = dst
    args.p11 = desc
    args.i0 = 0
    args.i1 = 0
    args.i10 = 0
    ex.launch[OP_RN_BMM](args, count)


@fieldwise_init
struct Conv2dRules(BackwardRules, ImplicitlyCopyable, Movable):
    """The backward of conv2d, max_pool2d and avg_pool2d recorded on the tape."""

    def supports(self, tag: Int) -> Bool:
        return (tag == RN_CONV2D or tag == RN_MAXPOOL2D or tag == RN_AVGPOOL2D or tag == RN_BATCH_NORM
                or tag == RN_CONV_DIRECT or tag == RN_CT_DIRECT)

    def zeroed_destination(self, tag: Int, saved: Args, edge: Int) -> Bool:
        # every destination this rule touches is written word for word; the
        # others belong to inputs that need no gradient
        return False

    def writes_total(self, tag: Int, saved: Args, edge: Int) -> Bool:
        return False

    def reads(self, tag: Int, saved: Args, edge: Int, k: Int) -> Bool:
        # `BackwardRules.reads` (the version counter; audit of lane w1009), from the launches of `apply` below and the
        # buffers each forward saved (autograd/rankn_conv.mojo):
        #   conv2d (the column form)  dX reads the weight (inputs[1]). dW reads the forward's own im2col copy of x
        #                             (saved.p0, tape storage no caller writes) and the bias gradient the upstream
        #                             alone: neither reads x's words, so a write of x refuses nothing here and the
        #                             gradient is the one of the x the forward saw
        #   the pools                 the upstream, and the max pool's own winners (saved.p10): no value
        #   batch norm                x's own words (saved.p0 is x's value) with the statistics and the copy of gamma
        #                             the forward kept (aux): x alone, into every operand
        #   the direct convolutions   dX reads the weight, dW reads x (inputs[1], inputs[0]); the bias the upstream
        # None reads its result.
        if tag == RN_CONV2D:
            return edge == 0 and k == 1
        if tag == RN_MAXPOOL2D or tag == RN_AVGPOOL2D:
            return False
        if tag == RN_BATCH_NORM:
            return k == 0
        if tag == RN_CONV_DIRECT or tag == RN_CT_DIRECT:
            return (edge == 0 and k == 1) or (edge == 1 and k == 0)
        return True

    def apply[E: Exec](
        self, mut ex: E, tag: Int, saved: Args, output: FP, upstream: FP,
        inputs: List[FP], gradients: List[FP], rows: List[Int], cols: List[Int],
    ) raises:
        if tag == RN_CONV2D:
            _conv2d_vjp(ex, saved, upstream, inputs, gradients)
        elif tag == RN_MAXPOOL2D:
            if saved.i5 != 0:
                var a = Args()
                a.p0 = upstream
                a.p1 = saved.p10
                a.p2 = gradients[0]
                a.p11 = saved.p11
                ex.launch[OP_RNV_MAXPOOL_VJP](a, saved.i4)
        elif tag == RN_AVGPOOL2D:
            if saved.i5 != 0:
                var a = Args()
                a.p0 = upstream
                a.p1 = gradients[0]
                a.p11 = saved.p11
                ex.launch[OP_RNV_AVGPOOL_VJP](a, saved.i4)
        elif tag == RN_BATCH_NORM:
            _batch_norm_vjp(ex, saved, upstream, gradients)
        elif tag == RN_CONV_DIRECT:
            _conv_direct_vjp(ex, saved, upstream, inputs, gradients)
        elif tag == RN_CT_DIRECT:
            _ct_direct_vjp(ex, saved, upstream, inputs, gradients)
        else:
            raise Error("conv2d rules: unknown tag")


def _batch_norm_vjp[E: Exec](mut ex: E, saved: Args, upstream: FP, gradients: List[FP]) raises:
    """rankn_batch_norm's VJP: the per-channel sums of g and g xhat (blocked), their totals with
    d gamma = sum g xhat and d beta = sum g, then dx (the training formula, or g invstd gamma
    for a call that normalized with the running statistics). inputs: x, gamma, beta."""
    var r = Args()
    r.p0 = saved.p0
    r.p1 = upstream
    r.p2 = saved.p1
    r.p3 = saved.p2
    r.p11 = saved.p11
    ex.launch[OP_RNV_BN_RED](r, saved.i1)
    var f = Args()
    f.p0 = saved.p2
    f.p1 = saved.p1
    f.p2 = gradients[1] if saved.i6 != 0 else saved.p2
    f.p3 = gradients[2] if saved.i7 != 0 else saved.p2
    f.p11 = saved.p11
    f.i0 = saved.i6
    f.i1 = saved.i7
    ex.launch[OP_RNV_BN_RED_FIN](f, saved.i2)
    if saved.i5 != 0:
        var d = Args()
        d.p0 = saved.p0
        d.p1 = upstream
        d.p2 = saved.p1
        d.p3 = gradients[0]
        d.p11 = saved.p11
        if saved.i3 != 0:
            ex.launch[OP_RNV_BN_DX](d, saved.i0)
        else:
            ex.launch[OP_RNV_BN_DX_EVAL](d, saved.i0)


def _conv2d_vjp[E: Exec](
    mut ex: E, saved: Args, upstream: FP, inputs: List[FP], gradients: List[FP],
) raises:
    """conv2d's VJP (the launches in the header). inputs: x, w[, b]."""
    var rows = saved.i1
    var ckk = saved.i2
    var oc = saved.i3
    var grow = saved.p2
    var grouped = saved.i8 > 1
    var g = Args()
    g.p0 = upstream
    g.p1 = grow
    g.p11 = saved.p11
    ex.launch[OP_RNV_CONV_GROWS](g, rows * oc)
    if saved.i6 != 0:
        if grouped:
            # dW[OC, Cg KK], group by group in one launch
            rn_conv_group_gemm(ex, gradients[1], grow, saved.p0, saved.p6, oc * (ckk // saved.i8))
        else:
            # dW(oc, q) = sum over r of grow[r, oc] cols[r, q]
            rn_conv_gemm(ex, gradients[1], grow, saved.p0, oc, ckk, rows, 1, oc, ckk, 1)
    if saved.i0 != 0 and saved.i7 != 0:
        blocked_fold(ex, gradients[2], grow, rows, oc, AXIS_ROWS, Float32(1), saved.p5)
    if saved.i5 != 0:
        if grouped:
            # dcols[rows, C KK], every group's block in one launch
            rn_conv_group_gemm(ex, saved.p4, grow, inputs[1], saved.p7, rows * ckk)
        else:
            # dcols(r, q) = sum over oc of grow[r, oc] W[oc, q]
            rn_conv_gemm(ex, saved.p4, grow, inputs[1], rows, ckk, oc, oc, 1, ckk, 1)
        var c = Args()
        c.p0 = saved.p4
        c.p1 = gradients[0]
        c.p11 = saved.p11
        ex.launch[OP_RNV_COL2IM](c, saved.i4)


def _conv_direct_vjp[E: Exec](
    mut ex: E, saved: Args, upstream: FP, inputs: List[FP], gradients: List[FP],
) raises:
    """The direct convolution's VJP (lane conv3d-direct-1; autograd/rankn_conv_direct.mojo rankn_conv3d_direct
    writes `saved`). inputs: x, w[, b]. dW = OP_RNV_DIRECT_DW (+ FIN when the column path's dW GEMM splits),
    db = OP_RNV_CONV_GROWS and the tape's blocked fold (the column path's two launches), dx = OP_RNV_DIRECT_DX.
    SAVED: p2 grow [rows, OC] and p5 the fold's partials (b needs a gradient), p6 the dW partials (w needs one and
    its product splits), p11 the descriptor; i0 1 with a bias, i1 rows, i2 Cg KK, i3 OC, i4 x's element count,
    i5 / i6 / i7 x / w / b need a gradient, i8 groups, i9 KK."""
    var rows = saved.i1
    var cgkk = saved.i2
    var oc = saved.i3
    var G = saved.i8
    var ckk = cgkk * G
    if saved.i0 != 0 and saved.i7 != 0:
        var g = Args()
        g.p0 = upstream
        g.p1 = saved.p2
        g.p11 = saved.p11
        ex.launch[OP_RNV_CONV_GROWS](g, rows * oc)
        blocked_fold(ex, gradients[2], saved.p2, rows, oc, AXIS_ROWS, Float32(1), saved.p5)
    if saved.i6 != 0:
        rn_direct_dw(ex, gradients[1], upstream, inputs[0], saved.p11, saved.p6, G, rows, oc * cgkk,
                     rn_direct_split(oc, ckk, rows, G))
    if saved.i5 != 0:
        rn_direct_dx(ex, gradients[0], upstream, inputs[1], dummy_ptr(), saved.p11, saved.i4, G,
                     rn_direct_split(rows, ckk, oc, G), False, (oc // G) * saved.i9)


def _ct_direct_vjp[E: Exec](
    mut ex: E, saved: Args, upstream: FP, inputs: List[FP], gradients: List[FP],
) raises:
    """The direct 3-D transposed convolution's VJP (lane conv3d-direct-1; rankn_conv_direct.mojo
    conv_transpose3d_direct writes `saved`), the adjoint pairing of _conv_transpose_vjp: dx = the convolution's
    forward of the upstream (OP_RNV_DIRECT_FWD, no bias: the descriptor's CP_BIAS is 0), dW = the convolution's
    weight gradient with x in the output-gradient role (OP_RNV_DIRECT_DW), db = OP_RNV_CONV_GROWS over the 1x1x1
    descriptor and the blocked fold (_conv_transpose_vjp's launches). inputs: x, weight[, bias].
    SAVED: p3 the upstream in row layout, p4 its 1x1x1 descriptor and p5 the fold's partials (b needs a gradient),
    p6 the dW partials (w needs one and its product splits), p11 the convolution's descriptor; i0 1 with a bias,
    i1 rows = N D H W, i2 (C_out / groups) KD KH KW, i3 C_in, i4 x's element count, i5 / i6 / i7 x / w / b need a
    gradient, i8 groups, i9 the output's rows, i10 C_out, i11 KD KH KW."""
    var rows = saved.i1
    var cgkk = saved.i2
    var cin = saved.i3
    var G = saved.i8
    var ckk = cgkk * G
    if saved.i5 != 0:
        rn_direct_fwd(ex, gradients[0], upstream, inputs[1], dummy_ptr(), saved.p11, saved.i4, G,
                      rn_direct_split(rows, cin, ckk, G), cgkk)
    if saved.i6 != 0:
        rn_direct_dw(ex, gradients[1], inputs[0], upstream, saved.p11, saved.p6, G, rows, cin * cgkk,
                     rn_direct_split(cin, ckk, rows, G))
    if saved.i0 != 0 and saved.i7 != 0:
        var b = Args()
        b.p0 = upstream
        b.p1 = saved.p3
        b.p11 = saved.p4
        ex.launch[OP_RNV_CONV_GROWS](b, saved.i9 * saved.i10)
        blocked_fold(ex, gradients[2], saved.p3, saved.i9, saved.i10, AXIS_ROWS, Float32(1), saved.p5)

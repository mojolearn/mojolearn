# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Prediction of an imported tree model (xtrees/tree_import.mojo): the one
body of each step, called by the device kernels
(xtrees/tree_import_device.mojo) and the host runner
(xtrees/tree_import_host.mojo), so every column computes the same bits.

THE UNITS AND THEIR FIXED ORDERS:
  * `imp_margin_unit` (row r, output j): the margin = base[j] (flushed),
    then, for every tree t in [t0, t1) of output j, ASCENDING t,
    `acc + value(leaf) * weight[t]` (a rounded multiply, never contracted,
    then a rounded add; weight 1 for gbtree and LightGBM, `weight_drop` for
    DART), divided at the end by the iteration count for LightGBM's
    `average_output`. The only fold: no chunking or geometry moves a bit.
    XGBOOST EXACTNESS (lane shap-interact-1): XGBoost's CPU predictor
    starts each row's output j at the base margin and adds each tree's
    float32 leaf value, trees in model order (`PredictBatchByBlockOfRows
    Kernel`: out_preds[row * num_group + group] += leaf). For a gbtree
    model this unit is that float32 sequence (the weight is 1, and a
    rounded product by 1 is the value itself), rows in parallel and trees in
    order per row, so the margin equals XGBoost's bit for bit, with two
    stated exceptions: a partial sum below 2^-126 is flushed to zero here
    (every column flushes; XGBoost keeps the subnormal), and the base margin
    of a logit- or log-link objective comes through `identical_log`
    (xtrees/tree_import.mojo `_xgb_objective`).
    THE MULTI-CLASS RULE (lane gbdt-gaps-1): output j is base[j] followed by
    every tree whose `tree_info` is j, in model order and only those, so a
    class's sum never meets another class's trees; an iteration is
    num_class * num_parallel_tree consecutive trees and iteration_range
    selects whole iterations. The native check holds it on sums whose float32
    result depends on the order (2^24 + 1 + 1 against 1 + 1 + 2^24).
    THE DART RULE (lane gbdt-gaps-1): output j is base[j], then for every
    tree of output j in model order the leaf times its weight_drop, rounded
    once, added and rounded: XGBoost's CPU predictor adds
    `leaf * tree_weight` to the float32 output, trees in model order
    (XGBoost 3.5 `src/predictor/cpu_predictor.cc:98-99`
    `out_predt(predict_offset + i, gid) += PredValueByOneTree(...) *
    tree_weight`; the weights are `GBTreeModel::TreeWeights()`, the model's
    `weight_drop`, or 1, `cpu_predictor.cc:507-510`; checked by lane
    final-trees against the source), the same two roundings; where XGBoost's compiler
    fuses that multiply-add (arm64 builds) its margin can differ in the last
    place. XGBoost's GPU
    predictor sums a single-output row's trees from zero before adding the
    base, which is not this order either: the CPU predictor is the
    reference. LightGBM models use `imp_margin_ff_unit` (below), and
    `imp_margin_ff_linear_unit` when the model has linear trees.
  * `imp_transform_unit` (row r): the objective's output transform of the
    row's margins (softmax: the max, exp(m - max), their sum ascending j,
    each quotient; several expectiles: p_0 = m_0, then ascending j
    p_j = p_(j-1) + (log(1 + exp(m_j)) + 1e-6)).
  * `imp_leaf_unit` (row r, tree t): the source library's leaf id of the
    leaf row r reaches in tree t.
A walk takes at most the tree's node count of steps (the load checked that
every tree is a tree, xtrees/tree_import.mojo `_check_tree`).
"""
from std.math import isnan, isinf
from checks.numerics import ftz, identical_mul, identical_div, identical_exp, identical_sigmoid, identical_softplus
from core.two_sum32 import two_sum_err  # the one body of the flushed TwoSum's error (lane w1078)
from xtrees.tree_import import (
    IMP_F_DEFAULT_LEFT, IMP_F_CAT, IMP_F_LGB, IMP_F_MT_SHIFT, IMP_MT_ZERO, IMP_MT_NAN, IMP_XGB_MAX_CAT,
    IMP_OBJ_IDENTITY, IMP_OBJ_SIGMOID, IMP_OBJ_SOFTMAX, IMP_OBJ_EXP, IMP_OBJ_ARGMAX, IMP_OBJ_HINGE,
    IMP_OBJ_LOG1PEXP, IMP_OBJ_SIGN_SQUARE, IMP_OBJ_ASCENDING, IMP_OBJ_VARIANCE,
    IMP_OBJ_EXPECTILES, IMP_EXPECTILE_GAP,
)
from core.nan_canon import nan_f32

comptime F32P = MutPointer[Float32, MutAnyOrigin]
comptime I32P = MutPointer[Int32, MutAnyOrigin]
comptime U32P = MutPointer[UInt32, MutAnyOrigin]

#: LightGBM's kZeroThreshold (1e-35f): |x| <= it is a zero for missing type Zero
comptime IMP_ZERO_THRESHOLD = Float32(1e-35)


@always_inline
def _in_set(cats: U32P, off: Int, words: Int, c: Int) -> Bool:
    var w = c >> 5
    if w >= words:
        return False
    return ((cats[unsafe_offset=off + w] >> UInt32(c & 31)) & 1) != 0


@always_inline
def imp_child(g: Int, xv: Float32, missing: Float32, missing_set: Bool, thr: F32P, left: I32P, right: I32P,
              flags: I32P, cat_off: I32P, cat_len: I32P, cats: U32P) -> Int:
    """The child of split node g (global index) for the flushed input xv,
    by the source library's rule (xtrees/tree_import.mojo)."""
    var fl = Int(flags[unsafe_offset=g])
    var l = Int(left[unsafe_offset=g])
    var r = Int(right[unsafe_offset=g])
    if (fl & IMP_F_LGB) != 0:
        if (fl & IMP_F_CAT) != 0:
            # CategoricalDecision: NaN and negative ints go right; the int is
            # C's truncation toward zero; a value past every word is not in
            # the set
            if isnan(xv) or xv >= Float32(2147483648.0) or xv <= Float32(-1.0):
                return r
            var c = Int(xv)
            if c < 0:
                return r
            return l if _in_set(cats, Int(cat_off[unsafe_offset=g]), Int(cat_len[unsafe_offset=g]), c) else r
        var mt = (fl >> IMP_F_MT_SHIFT) & 3
        var v = xv
        if isnan(v) and mt != IMP_MT_NAN:
            v = 0.0
        if (mt == IMP_MT_ZERO and v >= -IMP_ZERO_THRESHOLD and v <= IMP_ZERO_THRESHOLD) or (mt == IMP_MT_NAN and isnan(v)):
            return l if (fl & IMP_F_DEFAULT_LEFT) != 0 else r
        return l if v <= ftz(thr[unsafe_offset=g]) else r
    if isnan(xv) or (missing_set and xv == missing):
        return l if (fl & IMP_F_DEFAULT_LEFT) != 0 else r
    if (fl & IMP_F_CAT) != 0:
        # common::Decision: an invalid category goes left; a category in the
        # node's set goes right.
        # THE INVALID-CATEGORY RULE (lane shap-interact-1, from the format's
        # definition): XGBoost encodes a category as a float32 input and
        # tests `InvalidCat(x) = x < 0 or x >= 2^24` (2^24 =
        # 1 << numeric_limits<float>::digits, `OutOfRangeCat`: above it not
        # every integer is a float32, so no category id is stored there); an
        # invalid category takes the "not in the set" branch, LEFT, as does
        # a valid one past the node's bitset words. A valid category is the
        # input truncated toward zero (`AsCat`, a C cast), here `Int(xv)` of
        # a float32 in [0, 2^24). NaN never reaches this test: missing goes
        # to the default child first. Checked against the XGBoost 3.5 source
        # by lane final-trees: `src/common/categorical.h:32-35`
        # (OutOfRangeCat = 16777217 - 1 = 2^24), `:37-43` (InvalidCat
        # `cat < 0 || cat >= kMaxCat`), `:50-64` (Decision: invalid -> left,
        # past the bit field -> left, else left iff NOT in the set),
        # `src/predictor/predict_fn.h:39-47` (NaN -> DefaultChild first).
        # LightGBM's rule above is `include/LightGBM/tree.h:376-392`
        # (CategoricalDecision: NaN and a negative int -> right, in the
        # bitset -> left) and `utils/common.h:843-850` (FindInBitset).
        if xv < 0 or xv >= Float32(IMP_XGB_MAX_CAT):
            return l
        return r if _in_set(cats, Int(cat_off[unsafe_offset=g]), Int(cat_len[unsafe_offset=g]), Int(xv)) else l
    return l if xv < ftz(thr[unsafe_offset=g]) else r


@always_inline
def imp_leaf(t: Int, x: F32P, xr: Int, missing: Float32, missing_set: Bool, off: I32P, feat: I32P, thr: F32P,
             left: I32P, right: I32P, flags: I32P, cat_off: I32P, cat_len: I32P, cats: U32P) -> Int:
    """The global index of the leaf that the row at x[xr ..] reaches in tree t."""
    var lo = Int(off[unsafe_offset=t])
    var count = Int(off[unsafe_offset=t + 1]) - lo
    var node = 0
    for _ in range(count):
        var g = lo + node
        var f = Int(feat[unsafe_offset=g])
        if f < 0:
            return g
        node = imp_child(g, ftz(x[unsafe_offset=xr + f]), missing, missing_set, thr, left, right, flags, cat_off,
                         cat_len, cats)
    return lo + node


@always_inline
def imp_margin_unit(u: Int, d: Int, k: Int, t0: Int, t1: Int, avg: Float32, x: F32P, missing: Float32,
                    missing_set: Bool, base: F32P, tgroup: I32P, tweight: F32P, off: I32P, feat: I32P, thr: F32P,
                    left: I32P, right: I32P, flags: I32P, value: F32P, cat_off: I32P, cat_len: I32P, cats: U32P,
                    margin: F32P):
    """Unit u = r * k + j: margin[u] of row r, output j (avg > 0: divided by it)."""
    var r = u // k
    var j = u - r * k
    var acc = ftz(base[unsafe_offset=j])
    var xr = r * d
    for t in range(t0, t1):
        if Int(tgroup[unsafe_offset=t]) != j:
            continue
        var g = imp_leaf(t, x, xr, missing, missing_set, off, feat, thr, left, right, flags, cat_off, cat_len, cats)
        acc = ftz(acc + ftz(identical_mul(ftz(value[unsafe_offset=g]), ftz(tweight[unsafe_offset=t]))))
    if avg > 0:
        acc = ftz(identical_div(acc, avg))
    margin[unsafe_offset=u] = acc


# ------------------------------------------------ LightGBM's double sums --
# Lane shap-interact-1 (2026-11-29). LightGBM sums its double leaves in
# double, in tree order, then divides by the iteration count for
# average_output. Metal has no float64, so no vendor sums in double here:
# every column sums float-float pairs (hi, lo) with the error-free
# transformations below (Knuth's TwoSum, Dekker's Fast2Sum and TwoProduct
# with Veltkamp's split; the pair sum is Joldes, Muller and Popescu 2017,
# Algorithm 6, relative error <= 3 * 2^-48 per add), every operation
# flushed (`ftz`) and never contracted, so every vendor and the host get the
# same bits. THE BOUND against LightGBM's double margin S: our pair sum Z of
# the T leaves of a row satisfies |Z - S| <= eps = 3 * 2^-48 * sum_t |Z_t|
# (Z_t the partial sums) + 2^-53 * sum_t |S_t| (LightGBM's own roundings) +
# 2^-49 * sum_t |v_t| (each leaf's pair carries 48 bits of its double) +
# T * 2^-126 (flushed subnormal error terms), all bounded by about
# T * 2^-46 * sum_t |v_t| (an absolute bound: a margin that cancels to near
# zero is not claimed exact); the returned float32 margin
# round32(Z) therefore equals round32(S), the float32 nearest to LightGBM's
# result, unless S lies within eps of a float32 rounding boundary, and then
# differs from it by one unit in the last place. A plain float32 sum would
# carry T * 2^-24 relative error instead.

@always_inline
def _two_sum(a: Float32, b: Float32) -> Tuple[Float32, Float32]:
    var s = ftz(a + b)
    return (s, two_sum_err(a, b, s))


@always_inline
def _fast_two_sum(a: Float32, b: Float32) -> Tuple[Float32, Float32]:
    """|a| >= |b| (or a == 0)."""
    var s = ftz(a + b)
    var e = ftz(b - ftz(s - a))
    return (s, e)


@always_inline
def imp_ff_add(xh: Float32, xl: Float32, yh: Float32, yl: Float32) -> Tuple[Float32, Float32]:
    """(xh, xl) + (yh, yl) as a normalized float-float pair (AccurateDWPlusDW)."""
    var s = _two_sum(xh, yh)
    var t = _two_sum(xl, yl)
    var c = ftz(s[1] + t[0])
    var v = _fast_two_sum(s[0], c)
    var w = ftz(t[1] + v[1])
    return _fast_two_sum(v[0], w)


@always_inline
def _split(a: Float32) -> Tuple[Float32, Float32]:
    """Veltkamp's split of a float32 into two 12-bit halves."""
    var c = ftz(identical_mul(Float32(4097.0), a))
    var ah = ftz(c - ftz(c - a))
    return (ah, ftz(a - ah))


@always_inline
def _two_prod(a: Float32, b: Float32) -> Tuple[Float32, Float32]:
    """a * b = p + e exactly (Dekker; no fused multiply-add)."""
    var p = ftz(identical_mul(a, b))
    var sa = _split(a)
    var sb = _split(b)
    var e = ftz(ftz(identical_mul(sa[0], sb[0])) - p)
    e = ftz(e + ftz(identical_mul(sa[0], sb[1])))
    e = ftz(e + ftz(identical_mul(sa[1], sb[0])))
    e = ftz(e + ftz(identical_mul(sa[1], sb[1])))
    return (p, e)


@always_inline
def imp_ff_div_round(xh: Float32, xl: Float32, y: Float32) -> Float32:
    """(xh, xl) / y rounded to float32 (DWDivFP3 of Joldes et al.)."""
    var th = ftz(identical_div(xh, y))
    var p = _two_prod(th, y)
    var dh = ftz(xh - p[0])
    var dt = ftz(dh - p[1])
    var dd = ftz(dt + xl)
    var tl = ftz(identical_div(dd, y))
    return ftz(th + tl)


@always_inline
def imp_margin_ff_unit(u: Int, d: Int, k: Int, t0: Int, t1: Int, avg: Float32, x: F32P, base: F32P, tgroup: I32P,
                       off: I32P, feat: I32P, thr: F32P, left: I32P, right: I32P, flags: I32P, value: F32P,
                       value_lo: F32P, cat_off: I32P, cat_len: I32P, cats: U32P, margin: F32P):
    """`imp_margin_unit` for a LightGBM model (every tree weight 1, no DMatrix
    missing value): the margin of row r, output j (u = r * k + j) as the
    float-float sum of base[j] and the (value, value_lo) pairs of its leaves,
    trees ascending, divided by avg when avg > 0, rounded once to float32."""
    var r = u // k
    var j = u - r * k
    var zh = ftz(base[unsafe_offset=j])
    var zl = Float32(0.0)
    var xr = r * d
    for t in range(t0, t1):
        if Int(tgroup[unsafe_offset=t]) != j:
            continue
        var g = imp_leaf(t, x, xr, Float32(0.0), False, off, feat, thr, left, right, flags, cat_off, cat_len, cats)
        var z = imp_ff_add(zh, zl, ftz(value[unsafe_offset=g]), ftz(value_lo[unsafe_offset=g]))
        zh = z[0]
        zl = z[1]
    if avg > 0:
        margin[unsafe_offset=u] = imp_ff_div_round(zh, zl, avg)
    else:
        margin[unsafe_offset=u] = ftz(zh + zl)


@always_inline
def imp_linear_leaf(g: Int, xr: Int, x: F32P, value: F32P, value_lo: F32P, lin_off: I32P, lin_len: I32P,
                    lin_feat: I32P, lin_hi: F32P, lin_lo: F32P) -> Tuple[Float32, Float32]:
    """Leaf g's output as a float-float pair (lane gbdt-gaps-1): for a linear leaf, LightGBM's `leaf_const +
    sum_q leaf_coeff[q] * x[leaf_features[q]]`, the terms in the file's order, each product exact as a pair
    (Dekker's TwoProduct of the coefficient's high part, plus the low part's rounded product) and added as a
    pair; LightGBM's `leaf_value` when any of the leaf's features is NaN; the leaf value for a leaf of a tree
    that is not linear. An infinite input gives the infinite product (its error terms are dropped)."""
    var cnt = Int(lin_len[unsafe_offset=g])
    if cnt == 0:
        return (ftz(value[unsafe_offset=g]), ftz(value_lo[unsafe_offset=g]))
    var o = Int(lin_off[unsafe_offset=g])
    var oh = ftz(lin_hi[unsafe_offset=o])
    var ol = ftz(lin_lo[unsafe_offset=o])
    for q in range(o + 1, o + cnt):
        var xv = ftz(x[unsafe_offset=xr + Int(lin_feat[unsafe_offset=q])])
        if isnan(xv):
            return (ftz(value[unsafe_offset=g]), ftz(value_lo[unsafe_offset=g]))
        var p = _two_prod(ftz(lin_hi[unsafe_offset=q]), xv)
        var e = Float32(0.0)
        if not isinf(p[0]):
            e = ftz(p[1] + ftz(identical_mul(ftz(lin_lo[unsafe_offset=q]), xv)))
        var pn = _fast_two_sum(p[0], e)
        var s = imp_ff_add(oh, ol, pn[0], pn[1])
        oh = s[0]
        ol = s[1]
    return (oh, ol)


@always_inline
def imp_margin_ff_linear_unit(u: Int, d: Int, k: Int, t0: Int, t1: Int, avg: Float32, x: F32P, base: F32P,
                              tgroup: I32P, off: I32P, feat: I32P, thr: F32P, left: I32P, right: I32P, flags: I32P,
                              value: F32P, value_lo: F32P, cat_off: I32P, cat_len: I32P, cats: U32P, lin_off: I32P,
                              lin_len: I32P, lin_feat: I32P, lin_hi: F32P, lin_lo: F32P, margin: F32P):
    """`imp_margin_ff_unit` for a LightGBM model with linear trees (lane gbdt-gaps-1; chosen once per call, so a
    model without them runs `imp_margin_ff_unit` unchanged): each leaf's pair is `imp_linear_leaf`'s. The same
    fold order, the same rounding at the end."""
    var r = u // k
    var j = u - r * k
    var zh = ftz(base[unsafe_offset=j])
    var zl = Float32(0.0)
    var xr = r * d
    for t in range(t0, t1):
        if Int(tgroup[unsafe_offset=t]) != j:
            continue
        var g = imp_leaf(t, x, xr, Float32(0.0), False, off, feat, thr, left, right, flags, cat_off, cat_len, cats)
        var v = imp_linear_leaf(g, xr, x, value, value_lo, lin_off, lin_len, lin_feat, lin_hi, lin_lo)
        var z = imp_ff_add(zh, zl, v[0], v[1])
        zh = z[0]
        zl = z[1]
    if avg > 0:
        margin[unsafe_offset=u] = imp_ff_div_round(zh, zl, avg)
    else:
        margin[unsafe_offset=u] = ftz(zh + zl)


@always_inline
def imp_transform_unit(r: Int, k: Int, objective: Int, scale: Float32, margin: F32P, dst: F32P):
    """Row r's output from its k margins: k values, one (ARGMAX)."""
    var m0 = r * k
    if objective == IMP_OBJ_ARGMAX:
        var best = 0
        var bv = margin[unsafe_offset=m0]
        for j in range(1, k):
            var v = margin[unsafe_offset=m0 + j]
            if v > bv:
                bv = v
                best = j
        dst[unsafe_offset=r] = Float32(best)
        return
    if objective == IMP_OBJ_SOFTMAX:
        var mx = margin[unsafe_offset=m0]
        for j in range(1, k):
            var v = margin[unsafe_offset=m0 + j]
            if v > mx:
                mx = v
        var s = Float32(0.0)
        for j in range(k):
            var e = ftz(identical_exp(ftz(margin[unsafe_offset=m0 + j] - mx)))
            dst[unsafe_offset=m0 + j] = e
            s = ftz(s + e)
        for j in range(k):
            dst[unsafe_offset=m0 + j] = ftz(identical_div(dst[unsafe_offset=m0 + j], s))
        return
    for j in range(k):
        var m = margin[unsafe_offset=m0 + j]
        var o = m
        if objective == IMP_OBJ_SIGMOID:
            o = ftz(identical_sigmoid(ftz(identical_mul(scale, m))))
        elif objective == IMP_OBJ_EXP:
            o = ftz(identical_exp(m))
        elif objective == IMP_OBJ_HINGE:
            o = Float32(1.0) if m > 0 else Float32(0.0)
        elif objective == IMP_OBJ_LOG1PEXP:
            o = ftz(identical_softplus(m))  # log(1 + e^m), finite where e^m is past float32
        elif objective == IMP_OBJ_SIGN_SQUARE:
            var sq = ftz(identical_mul(m, m))
            o = sq if m > 0 else (-sq if m < 0 else Float32(0.0))
        elif objective == IMP_OBJ_VARIANCE:
            if j == 1:
                o = ftz(identical_exp(ftz(m + m)))
        elif objective == IMP_OBJ_ASCENDING:
            # m goes to its place among the j values before it, which are in order (k is a model's few alphas)
            var i = j
            while i > 0 and dst[unsafe_offset=m0 + i - 1] > m:
                dst[unsafe_offset=m0 + i] = dst[unsafe_offset=m0 + i - 1]
                i -= 1
            dst[unsafe_offset=m0 + i] = m
            o = dst[unsafe_offset=m0 + j]
        elif objective == IMP_OBJ_EXPECTILES:
            # each column after the first is a step above the one before it: the sum runs left to right over the row
            if j > 0:
                o = ftz(dst[unsafe_offset=m0 + j - 1] + ftz(ftz(identical_softplus(m)) + IMP_EXPECTILE_GAP))
        dst[unsafe_offset=m0 + j] = o


@always_inline
def imp_linear_unit(u: Int, d: Int, nf: Int, k: Int, x: F32P, missing: Float32, missing_set: Bool, coef: F32P,
                    base: F32P, margin: F32P):
    """XGBoost's linear booster, unit u = r * k + j: margin[u] = the bias of output j plus its base margin, then
    x[r, f] * weight[f, j] (rounded, then added and rounded) for each feature f ascending that is not missing: XGBoost's
    own float32 sequence, which skips an absent feature."""
    var r = u // k
    var j = u - r * k
    var acc = ftz(ftz(coef[unsafe_offset=nf * k + j]) + ftz(base[unsafe_offset=j]))
    for f in range(nf):
        var xv = ftz(x[unsafe_offset=r * d + f])
        if isnan(xv) or (missing_set and xv == missing):
            continue
        acc = ftz(acc + ftz(identical_mul(xv, ftz(coef[unsafe_offset=f * k + j]))))
    margin[unsafe_offset=u] = acc


@always_inline
def imp_linear_contrib_unit(u: Int, d: Int, nf: Int, k: Int, x: F32P, missing: Float32, missing_set: Bool, coef: F32P,
                            base: F32P, dst: F32P):
    """The contributions of the linear booster, one cell a unit, in XGBoost's layout: n x k x (nf + 1), feature f's
    product x[r, f] * weight[f, j] (0 when missing) and, last, the bias plus the base margin."""
    var w = nf + 1
    var c = u % w
    var q = u // w
    var j = q % k
    var r = q // k
    if c == nf:
        dst[unsafe_offset=u] = ftz(ftz(coef[unsafe_offset=nf * k + j]) + ftz(base[unsafe_offset=j]))
        return
    var xv = ftz(x[unsafe_offset=r * d + c])
    if isnan(xv) or (missing_set and xv == missing):
        dst[unsafe_offset=u] = 0.0
        return
    dst[unsafe_offset=u] = ftz(identical_mul(xv, ftz(coef[unsafe_offset=c * k + j])))


@always_inline
def imp_missing_unit(u: Int, missing: Float32, x: F32P):
    """An XGBoost model's extra missing value in the copy of X the contributions walk: a cell equal to it becomes NaN,
    the missing value those walks know (`imp_child` takes the same branch for either)."""
    if ftz(x[unsafe_offset=u]) == missing:
        x[unsafe_offset=u] = nan_f32()


@always_inline
def imp_leaf_unit[STEP: Bool = False](u: Int, d: Int, nt: Int, t0: Int, x: F32P, missing: Float32, missing_set: Bool, off: I32P,
                  feat: I32P, thr: F32P, left: I32P, right: I32P, flags: I32P, leaf_id: I32P, cat_off: I32P,
                  cat_len: I32P, cats: U32P, dst: I32P, step: Int = 1):
    """Unit u = r * nt + i: the leaf id of row r in tree t0 + i; STEP: in tree t0 + i * step (a model that holds each
    tree of its file `step` times, one an output)."""
    var r = u // nt
    var i = u - r * nt
    comptime if STEP:
        i *= step
    var g = imp_leaf(t0 + i, x, r * d, missing, missing_set, off, feat, thr, left, right, flags, cat_off, cat_len,
                     cats)
    dst[unsafe_offset=u] = leaf_id[unsafe_offset=g]

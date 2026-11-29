# SPDX-License-Identifier: Apache-2.0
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
  * `imp_transform_unit` (row r): the objective's output transform of the
    row's margins (softmax: the max, exp(m - max), their sum ascending j,
    each quotient).
  * `imp_leaf_unit` (row r, tree t): the source library's leaf id of the
    leaf row r reaches in tree t.
A walk takes at most the tree's node count of steps (the load checked that
every tree is a tree, xtrees/tree_import.mojo `_check_tree`).
"""
from std.math import isnan
from checks.numerics import ftz, identical_mul, identical_div, identical_exp, identical_sigmoid, identical_log1p
from xtrees.tree_import import (
    IMP_F_DEFAULT_LEFT, IMP_F_CAT, IMP_F_LGB, IMP_F_MT_SHIFT, IMP_MT_ZERO, IMP_MT_NAN, IMP_XGB_MAX_CAT,
    IMP_OBJ_IDENTITY, IMP_OBJ_SIGMOID, IMP_OBJ_SOFTMAX, IMP_OBJ_EXP, IMP_OBJ_ARGMAX, IMP_OBJ_HINGE,
    IMP_OBJ_LOG1PEXP, IMP_OBJ_SIGN_SQUARE,
)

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
        # node's set goes right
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
            o = ftz(identical_log1p(ftz(identical_exp(m))))
        elif objective == IMP_OBJ_SIGN_SQUARE:
            var sq = ftz(identical_mul(m, m))
            o = sq if m > 0 else (-sq if m < 0 else Float32(0.0))
        dst[unsafe_offset=m0 + j] = o


@always_inline
def imp_leaf_unit(u: Int, d: Int, nt: Int, t0: Int, x: F32P, missing: Float32, missing_set: Bool, off: I32P,
                  feat: I32P, thr: F32P, left: I32P, right: I32P, flags: I32P, leaf_id: I32P, cat_off: I32P,
                  cat_len: I32P, cats: U32P, dst: I32P):
    """Unit u = r * nt + i: the leaf id of row r in tree t0 + i."""
    var r = u // nt
    var i = u - r * nt
    var g = imp_leaf(t0 + i, x, r * d, missing, missing_set, off, feat, thr, left, right, flags, cat_off, cat_len,
                     cats)
    dst[unsafe_offset=u] = leaf_id[unsafe_offset=g]

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""TreeSHAP and SHAP interaction values over an imported XGBoost / LightGBM
model (xtrees/tree_import.mojo `ImportedForest`; lane shap-interact-1,
2026-11-29): the units that the host runner (xtrees/tree_import_shap_host.mojo)
and the device kernels (xtrees/tree_import_shap_device.mojo) both call.

The algorithm is xtrees/shap.mojo's: each leaf's merged root path, then the
per-leaf bodies written there once (`shap_values_leaf`, `shap_inter_leaf`).
Only what the imported representation changes is here: explicit left and
right children, the source library's decision for the row
(xtrees/tree_import_units.mojo `imp_child`: default directions, missing
types, categorical sets), float covers, one value per leaf for the tree's
output group (`tree_group`), and the tree scale (DART weight_drop, divided by
the iteration count for LightGBM's average_output).

COVERS. With background rows (`TreeExplainer(model, data)`): the count of
background rows reaching each node, as for the flat forests. Without
(`data=None`): the covers the model file stores, which are the ones XGBoost's
own `pred_contribs` / `pred_interactions` and LightGBM's `pred_contrib` use:
XGBoost's per-node hessian sums (`sum_hessian`), LightGBM's per-node training
counts (`internal_count`, `leaf_count`).

THE UNITS AND THEIR FIXED ORDERS (the folds are xtrees/shap.mojo's):
  * `shap_imp_parent_unit` (node u): parents of u's children, u's feature
    marked in its tree's row (then xtrees/shap.mojo `shap_depth_unit` and
    `shap_slot_unit`).
  * `shap_imp_cover_unit` (tree t, background row r): +1 on every node r's
    walk visits (integer atomics, order free); `shap_imp_cover_f32_unit`
    (node) the float cover.
  * `shap_imp_scale_unit` (tree t): the tree scale.
  * `shap_imp_ev_part_unit` (tree t): sum over the tree's leaves, ascending
    node index, of value * cover / root cover * scale;
    `shap_imp_ev_fold_unit` (output j): the base margin (divided by the
    iteration count for average_output) plus the shares of the trees of
    output j, ascending tree index.
  * `shap_imp_tree_unit` / `shap_imp_inter_tree_unit` (row r, tree t): the
    leaves ascending, the (r, t, slot) cells of width 1; folded by
    xtrees/shap.mojo `shap_group_fold_unit` and `shap_inter_fold_unit`
    (grouped), the diagonal by `shap_inter_diag_unit`.
"""
from std.atomic import Atomic
from checks.numerics import ftz, identical_exp, identical_log1p, identical_sigmoid
from xtrees.shap import (
    F32P, I32P, SHAP_META_BAD, _tree_of, _q, _a, _m, _s, shap_merge_element, shap_values_leaf, shap_inter_leaf,
    shap_group_cell, shap_inter_cell,
)
from xtrees.tree_import_units import U32P, imp_child, imp_ff_add, imp_ff_div_round
from xtrees.catboost_predict import catboost_node_right

# THE DECISION RULE AND THE SPLIT IDENTITY (lane cxc-catboost), a compile-time choice per model, so the units of an
# XGBoost or LightGBM model are the statements they were:
#   SHAP_IMP_RULE_SOURCE    `imp_child` of the flushed input, as the scorer's `imp_leaf` (XGBoost, LightGBM,
#                           GradientBoosting); a split's identity on the path is its column.
#   SHAP_IMP_RULE_CATBOOST  xtrees/catboost_predict.mojo `catboost_node_right` of the RAW input (never flushed), the
#                           scorers' own body, so a subnormal input takes the branch predict takes; identity: its
#                           column (a CatBoost model whose splits are all numerical).
#   SHAP_IMP_RULE_CB_SPLIT  the CatBoost rule on a column of the prepared matrix (one-hot and CTR columns after the
#                           input's); the identity is the split's combination class (`sfeat`,
#                           xtrees/tree_import.mojo `ImportedForest.shap_feat`), and the folded class values are
#                           spread to the input columns by `shap_imp_class_spread_unit`.
comptime SHAP_IMP_RULE_SOURCE = 0
comptime SHAP_IMP_RULE_CATBOOST = 1
comptime SHAP_IMP_RULE_CB_SPLIT = 2


@always_inline
def _shap_child[CB: Int](g: Int, xv: Float32, thr: F32P, left: I32P, right: I32P, flags: I32P, cat_off: I32P,
                         cat_len: I32P, cats: U32P) -> Int:
    """The child (tree-relative) of split node g (global) for the raw input xv, by the model's rule (above)."""
    comptime if CB != SHAP_IMP_RULE_SOURCE:
        return Int(right[unsafe_offset=g]) if catboost_node_right(g, xv, thr, flags) else Int(left[unsafe_offset=g])
    return imp_child(g, ftz(xv), Float32(0.0), False, thr, left, right, flags, cat_off, cat_len, cats)


@always_inline
def shap_imp_parent_unit(u: Int, off: I32P, n_trees: Int, feat: I32P, left: I32P, right: I32P, d: Int,
                         parent: I32P, mark: I32P, meta: I32P):
    """Node u (global): parent[child] = u (tree-relative) for both children
    and mark[t * d + feat[u]] = 1 (parent -1 filled, mark zero filled)."""
    var f = Int(feat[unsafe_offset=u])
    if f < 0:
        return
    var t = _tree_of(off, n_trees, u)
    var lo = Int(off[unsafe_offset=t])
    var count = Int(off[unsafe_offset=t + 1]) - lo
    var l = Int(left[unsafe_offset=u])
    var r = Int(right[unsafe_offset=u])
    if l < 1 or l >= count or r < 1 or r >= count or f >= d:
        meta[unsafe_offset=SHAP_META_BAD] = 1
        return
    parent[unsafe_offset=lo + l] = Int32(u - lo)
    parent[unsafe_offset=lo + r] = Int32(u - lo)
    mark[unsafe_offset=t * d + f] = 1


@always_inline
def shap_imp_cover_unit[CB: Int](u: Int, nb: Int, off: I32P, feat: I32P, thr: F32P, left: I32P, right: I32P,
                                 flags: I32P, cat_off: I32P, cat_len: I32P, cats: U32P, bg: F32P, d: Int, count: I32P,
                                 meta: I32P):
    """Unit u = t * nb + r: background row r's walk down tree t (the source
    library's decisions, NaN missing; `_shap_child[CB]`), +1 on every node
    it visits. d: the row stride of bg (the prepared width for
    SHAP_IMP_RULE_CB_SPLIT)."""
    var t = u // nb
    var r = u - t * nb
    var lo = Int(off[unsafe_offset=t])
    var size = Int(off[unsafe_offset=t + 1]) - lo
    var node = 0
    for _ in range(size + 1):
        var g = lo + node
        _ = Atomic.fetch_add(count.unsafe_offset(g), Int32(1))
        var f = Int(feat[unsafe_offset=g])
        if f < 0:
            return
        if f >= d:
            meta[unsafe_offset=SHAP_META_BAD] = 3
            return
        node = _shap_child[CB](g, bg[unsafe_offset=r * d + f], thr, left, right, flags, cat_off, cat_len, cats)
        if node < 0 or node >= size:
            meta[unsafe_offset=SHAP_META_BAD] = 3
            return
    meta[unsafe_offset=SHAP_META_BAD] = 4


@always_inline
def shap_imp_cover_f32_unit(g: Int, count: I32P, cover: F32P):
    cover[unsafe_offset=g] = Float32(Int(count[unsafe_offset=g]))


@always_inline
def shap_imp_scale_unit(t: Int, tweight: F32P, avg: Float32, tscale: F32P):
    """Tree t's scale: its weight (1, or DART's weight_drop), divided by the
    iteration count when avg > 0 (LightGBM's average_output)."""
    var s = ftz(tweight[unsafe_offset=t])
    if avg > 0:
        s = _q(s, avg)
    tscale[unsafe_offset=t] = s


@always_inline
def shap_imp_ev_part_unit(t: Int, off: I32P, feat: I32P, value: F32P, cover: F32P, tscale: F32P, part: F32P):
    """Tree t's share of the expected value of its output."""
    var lo = Int(off[unsafe_offset=t])
    var hi = Int(off[unsafe_offset=t + 1])
    var root = ftz(cover[unsafe_offset=lo])
    var e = Float32(0.0)
    if root != 0:
        var sc = ftz(tscale[unsafe_offset=t])
        for g in range(lo, hi):
            if feat[unsafe_offset=g] >= 0:
                continue
            var frac = _q(ftz(cover[unsafe_offset=g]), root)
            e = _a(e, _m(_m(ftz(value[unsafe_offset=g]), frac), sc))
    part[unsafe_offset=t] = e


@always_inline
def shap_imp_ev_fold_unit(j: Int, n_trees: Int, tgroup: I32P, base: F32P, avg: Float32, part: F32P, ev: F32P):
    """ev[j] = the base margin of output j (divided by avg when avg > 0)
    plus the shares of the trees of output j, ascending tree index."""
    var acc = ftz(base[unsafe_offset=j])
    if avg > 0:
        acc = _q(acc, avg)
    for t in range(n_trees):
        if Int(tgroup[unsafe_offset=t]) == j:
            acc = _a(acc, part[unsafe_offset=t])
    ev[unsafe_offset=j] = acc


@always_inline
def shap_imp_merge[W: Int, CB: Int](g: Int, lo: Int, feat: I32P, sfeat: I32P, thr: F32P, left: I32P, right: I32P,
                                    flags: I32P, cat_off: I32P, cat_len: I32P, cats: U32P, parent: I32P, cover: F32P,
                                    x: F32P, xr: Int, mut mf: Array[Int32, W], mut mz: Array[Float32, W],
                                    mut mo: Array[Float32, W], meta: I32P) -> Int:
    """xtrees/shap.mojo `shap_flat_merge` for the imported forest: leaf g's
    merged root path for the row at x[xr ..] (walk order, deepest first);
    the element count, -1 when too wide. The row's direction at each split
    is the source library's (`_shap_child[CB]`, NaN missing); a split's
    path identity is its column, or sfeat[a] under SHAP_IMP_RULE_CB_SPLIT
    (sfeat is not read otherwise)."""
    var n = 0
    var c = g - lo
    var p = Int(parent[unsafe_offset=g])
    while p != -1:
        var a = lo + p
        var f = feat[unsafe_offset=a]
        var ca = ftz(cover[unsafe_offset=a])
        var z = Float32(0.0)
        if ca != 0:
            z = _q(ftz(cover[unsafe_offset=lo + c]), ca)
        var hot = _shap_child[CB](a, x[unsafe_offset=xr + Int(f)], thr, left, right, flags, cat_off, cat_len, cats)
        var o = Float32(1.0) if c == hot else Float32(0.0)
        var fid = f
        comptime if CB == SHAP_IMP_RULE_CB_SPLIT:
            fid = sfeat[unsafe_offset=a]
        if not shap_merge_element[W](fid, z, o, n, mf, mz, mo, meta):
            return -1
        c = p
        p = Int(parent[unsafe_offset=a])
    return n


@always_inline
def shap_imp_tree_unit[W: Int, CB: Int](
    u: Int, rows: Int, d: Int, xd: Int, slots: Int, off: I32P, feat: I32P, sfeat: I32P, thr: F32P, left: I32P,
    right: I32P, flags: I32P, cat_off: I32P, cat_len: I32P, cats: U32P, value: F32P, parent: I32P, cover: F32P,
    tscale: F32P, slot: I32P, x: F32P, buf: F32P, meta: I32P,
):
    """Unit u = t * rows + r: the SHAP value cells (r, t, s) =
    buf[(t * slots + s) * rows + r] of row r of x through tree t (zeroed
    first), leaves ascending. d: the width of the slot table (the input
    columns, or the combination classes under SHAP_IMP_RULE_CB_SPLIT); xd:
    the row stride of x (d, or the prepared width)."""
    _shap_imp_walk[W, CB, False](u, rows, d, xd, slots, off, feat, sfeat, thr, left, right, flags, cat_off, cat_len,
                                 cats, value, parent, cover, tscale, slot, x, buf, buf, meta)


@always_inline
def shap_imp_inter_tree_unit[W: Int, CB: Int](
    u: Int, rows: Int, d: Int, xd: Int, slots: Int, off: I32P, feat: I32P, sfeat: I32P, thr: F32P, left: I32P,
    right: I32P, flags: I32P, cat_off: I32P, cat_len: I32P, cats: U32P, value: F32P, parent: I32P, cover: F32P,
    tscale: F32P, slot: I32P, x: F32P, vbuf: F32P, ibuf: F32P, meta: I32P,
):
    """Unit u = t * rows + r of the interaction values: the values cells
    into vbuf (width 1, `shap_imp_tree_unit`'s statements) and the
    off-diagonal (r, t, slot c, slot i) cells into ibuf, each leaf's path
    merged once for both (zeroed first), leaves ascending. d, xd and sfeat
    are `shap_imp_tree_unit`'s: under SHAP_IMP_RULE_CB_SPLIT the slots are
    the combination classes, whose pairs `shap_imp_pair_spread_unit`
    credits to the input columns."""
    _shap_imp_walk[W, CB, True](u, rows, d, xd, slots, off, feat, sfeat, thr, left, right, flags, cat_off, cat_len,
                                cats, value, parent, cover, tscale, slot, x, vbuf, ibuf, meta)


@always_inline
def _shap_imp_walk[W: Int, CB: Int, INTER: Bool](
    u: Int, rows: Int, d: Int, xd: Int, slots: Int, off: I32P, feat: I32P, sfeat: I32P, thr: F32P, left: I32P,
    right: I32P, flags: I32P, cat_off: I32P, cat_len: I32P, cats: U32P, value: F32P, parent: I32P, cover: F32P,
    tscale: F32P, slot: I32P, x: F32P, vbuf: F32P, ibuf: F32P, meta: I32P,
):
    """The one body of `shap_imp_tree_unit` and `shap_imp_inter_tree_unit` (lane cxd-catboost: they were two copies
    of the same walk): zero the unit's cells, then each leaf's merged path (ascending) into the values cells and,
    when INTER (compile time), the interaction cells (ibuf is not read otherwise)."""
    var t = u // rows
    var r = u - t * rows
    for s in range(slots):
        vbuf[unsafe_offset=(t * slots + s) * rows + r] = 0.0
        comptime if INTER:
            for s2 in range(slots):
                ibuf[unsafe_offset=((t * slots + s) * slots + s2) * rows + r] = 0.0
    var lo = Int(off[unsafe_offset=t])
    var hi = Int(off[unsafe_offset=t + 1])
    var sc = ftz(tscale[unsafe_offset=t])
    var xr = r * xd
    var pf = Array[Int32, W](fill=Int32(-1))
    var pz = Array[Float32, W](fill=Float32(0.0))
    var po = Array[Float32, W](fill=Float32(0.0))
    var pw = Array[Float32, W](fill=Float32(0.0))
    var mf = Array[Int32, W](fill=Int32(-1))
    var mz = Array[Float32, W](fill=Float32(0.0))
    var mo = Array[Float32, W](fill=Float32(0.0))
    for g in range(lo, hi):
        if feat[unsafe_offset=g] >= 0:
            continue
        var n = shap_imp_merge[W, CB](g, lo, feat, sfeat, thr, left, right, flags, cat_off, cat_len, cats, parent,
                                      cover, x, xr, mf, mz, mo, meta)
        if n < 0:
            return
        var lv = value.unsafe_offset(g)
        if not shap_values_leaf[W](n, mf, mz, mo, pf, pz, po, pw, sc, t, r, rows, d, 1, slots, slot, lv, vbuf,
                                   meta):
            return
        comptime if INTER:
            if not shap_inter_leaf[W](n, mf, mz, mo, pf, pz, po, pw, sc, t, r, rows, d, 1, slots, slot, lv, ibuf,
                                      meta):
                return


# ------------------------------------------------- Saabas' approximation (lane w1060)
# XGBoost's approx_contribs and shap's approximate=True: the row's one path down each tree, each split credited with the
# change of the node mean (the cover-weighted mean of the leaves below a node, a leaf's own value at a leaf). The cells are
# the exact values' cells, so the folds, the class spread, the bias and the diagonal are the same units.


@always_inline
def shap_imp_level_unit(u: Int, off: I32P, n_trees: Int, parent: I32P, level: I32P):
    """Node u's depth in its tree (the parents were checked by xtrees/shap.mojo `shap_depth_unit`)."""
    var lo = Int(off[unsafe_offset=_tree_of(off, n_trees, u)])
    var p = Int(parent[unsafe_offset=u])
    var depth = 0
    while p != -1:
        depth += 1
        p = Int(parent[unsafe_offset=lo + p])
    level[unsafe_offset=u] = Int32(depth)


@always_inline
def shap_imp_mean_unit(u: Int, at: Int, off: I32P, n_trees: Int, feat: I32P, left: I32P, right: I32P, value: F32P,
                       cover: F32P, level: I32P, mean: F32P):
    """Node u, when it is at depth `at` (the depths run deepest first, so its children are done): a leaf's value; a
    split's left mean * left cover plus right mean * right cover, divided by its own cover (0 with no cover)."""
    if Int(level[unsafe_offset=u]) != at:
        return
    if feat[unsafe_offset=u] < 0:
        mean[unsafe_offset=u] = ftz(value[unsafe_offset=u])
        return
    var lo = Int(off[unsafe_offset=_tree_of(off, n_trees, u)])
    var l = lo + Int(left[unsafe_offset=u])
    var r = lo + Int(right[unsafe_offset=u])
    var whole = ftz(cover[unsafe_offset=u])
    var m = Float32(0.0)
    if whole != 0:
        m = _q(_a(_m(mean[unsafe_offset=l], ftz(cover[unsafe_offset=l])),
                  _m(mean[unsafe_offset=r], ftz(cover[unsafe_offset=r]))), whole)
    mean[unsafe_offset=u] = m


@always_inline
def shap_imp_saabas_unit[CB: Int](
    u: Int, rows: Int, d: Int, xd: Int, slots: Int, off: I32P, feat: I32P, sfeat: I32P, thr: F32P, left: I32P,
    right: I32P, flags: I32P, cat_off: I32P, cat_len: I32P, cats: U32P, tscale: F32P, slot: I32P, x: F32P,
    mean: F32P, buf: F32P, meta: I32P,
):
    """Unit u = t * rows + r: the cells (r, t, s) of `shap_imp_tree_unit`, zeroed, then for each split on row r's path
    down tree t, the root first, (mean of the child taken - mean of the split) * the tree's scale added to the split's
    slot."""
    var t = u // rows
    var r = u - t * rows
    for s in range(slots):
        buf[unsafe_offset=(t * slots + s) * rows + r] = 0.0
    var lo = Int(off[unsafe_offset=t])
    var count = Int(off[unsafe_offset=t + 1]) - lo
    var sc = ftz(tscale[unsafe_offset=t])
    var g = lo
    for _ in range(count):
        var f = Int(feat[unsafe_offset=g])
        if f < 0:
            return
        var c = lo + _shap_child[CB](g, x[unsafe_offset=r * xd + f], thr, left, right, flags, cat_off, cat_len, cats)
        var fid = f
        comptime if CB == SHAP_IMP_RULE_CB_SPLIT:
            fid = Int(sfeat[unsafe_offset=g])
        var sl = Int(slot[unsafe_offset=t * d + fid])
        if sl < 0 or sl >= slots:
            meta[unsafe_offset=SHAP_META_BAD] = 6
            return
        var o = (t * slots + sl) * rows + r
        buf[unsafe_offset=o] = _a(buf[unsafe_offset=o], _m(_s(mean[unsafe_offset=c], mean[unsafe_offset=g]), sc))
        g = c


# ------------------------------------------- the interventional values (lane w1060)
# shap's feature_perturbation='interventional': for a row x and a background row b, the Shapley values of the game whose
# value for a set S of features is the model at x's values on S and b's elsewhere, averaged over the background rows
# (Lundberg et al. 2020, "From local explanations to global understanding with explainable AI for trees", the
# interventional algorithm). In one tree a leaf is reached by the sets that hold every feature on its path where only x
# goes the leaf's way (a of them) and none where only b does (c of them), so it gives each of the first
# value * (a - 1)! c! / (a + c)! and each of the second -value * a! (c - 1)! / (a + c)!; a leaf that needs a feature
# where neither goes its way is reached by no set, and a feature where both do changes nothing.
#   `shap_imp_indep_unit` (tree t, background row b, row r): one walk of the tree, the leaves reached in a fixed order (at a
#       split where the rows part, x's side first), into the cells (t, b, slot, r).
#   `shap_imp_indep_fold_unit` (row, slot column, output): background rows ascending, in each the trees ascending from +0;
#       each row's sum times its factor is added to a float-float pair, which every launch continues, so how the
#       background is cut into launches moves no bit. The factors are `shap_imp_indep_factor_unit`'s, a (row, background
#       row, output) once a launch, for every feature.
#   `shap_imp_indep_mean_unit`: the pair divided by the number of background rows, rounded once.
# THE EXPLAINED OUTPUT: the raw margin; its logistic transform; or a loss at the row's label y (squared error, or the
# negative log likelihood of a log-odds margin). shap scales a background row's values by the change of the transformed
# output over the change of the margin, so that they add up to the transformed output.

#: the transforms (shap's identity, logistic, logistic_nlogloss, squared_loss)
comptime SHAP_OUT_RAW = 0
comptime SHAP_OUT_LOGISTIC = 1
comptime SHAP_OUT_LOG_LOSS = 2
comptime SHAP_OUT_SQUARED = 3


def shap_indep_weights(width: Int) -> List[Float32]:
    """The weights a! c! / (a + c + 1)! at [a * width + c], in float64 by one product and one quotient a step (the same
    words on every host), each rounded once. Once per values call, on the host."""
    var out = List[Float32](length=width * width, fill=0.0)
    for a in range(width):  # small-loop(a path's width: 8 to 256)
        var w = 1.0 / Float64(a + 1)
        out[a * width] = Float32(w)
        for c in range(1, width):  # small-loop(a path's width)
            w = (w * Float64(c)) / Float64(a + c + 1)
            out[a * width + c] = Float32(w)
    return out^


@always_inline
def shap_out_value[OUT: Int](margin: Float32, y: Float32, scale: Float32) -> Float32:
    """The explained output of a margin (the note above); the log loss log(1 + exp(m)) - y m as max(m, 0) +
    log(1 + exp(-|m|)) - y m, which no margin overflows. scale: LightGBM's `sigmoid` (1 for every other model), the
    log odds a margin of 1 stands for. OUT is chosen once a launch."""
    comptime if OUT == SHAP_OUT_LOGISTIC:
        return ftz(identical_sigmoid(_m(scale, margin)))
    elif OUT == SHAP_OUT_LOG_LOSS:
        var m = _m(scale, margin)
        var up = m if m > 0 else Float32(0.0)
        var down = -m if m > 0 else m
        return _s(_a(up, ftz(identical_log1p(ftz(identical_exp(down))))), _m(y, m))
    elif OUT == SHAP_OUT_SQUARED:
        var e = _s(margin, y)
        return _m(e, e)
    else:
        return margin


@always_inline
def shap_imp_margin_unit[CB: Int](u: Int, k: Int, xd: Int, n_trees: Int, off: I32P, tgroup: I32P, feat: I32P, thr: F32P,
                                  left: I32P, right: I32P, flags: I32P, cat_off: I32P, cat_len: I32P, cats: U32P,
                                  value: F32P, tscale: F32P, base: F32P, avg: Float32, x: F32P, margin: F32P):
    """Unit u = r * k + j: row r's margin of output j as the values explain it: the base (over the iteration count for
    average_output), then every tree of output j, ascending, its leaf's value times the tree's scale."""
    var r = u // k
    var j = u - r * k
    var acc = ftz(base[unsafe_offset=j])
    if avg > 0:
        acc = _q(acc, avg)
    for t in range(n_trees):
        if Int(tgroup[unsafe_offset=t]) != j:
            continue
        var lo = Int(off[unsafe_offset=t])
        var g = lo
        for _ in range(Int(off[unsafe_offset=t + 1]) - lo):
            var f = Int(feat[unsafe_offset=g])
            if f < 0:
                break
            g = lo + _shap_child[CB](g, x[unsafe_offset=r * xd + f], thr, left, right, flags, cat_off, cat_len, cats)
        acc = _a(acc, _m(ftz(value[unsafe_offset=g]), ftz(tscale[unsafe_offset=t])))
    margin[unsafe_offset=u] = acc


@always_inline
def shap_imp_indep_unit[W: Int, CB: Int](
    u: Int, rows: Int, bgs: Int, d: Int, xd: Int, slots: Int, off: I32P, feat: I32P, sfeat: I32P, thr: F32P,
    left: I32P, right: I32P, flags: I32P, cat_off: I32P, cat_len: I32P, cats: U32P, value: F32P, tscale: F32P,
    slot: I32P, weights: F32P, x: F32P, bg: F32P, buf: F32P, meta: I32P,
):
    """Unit u = (t * bgs + b) * rows + r: the cells buf[((t * bgs + b) * slots + s) * rows + r] of row r of x against
    row b of bg through tree t (zeroed first). The stack is the path's features where the rows part: which side was
    taken (True: x's), and the split to come back to. Each node is met at most once, so the tree's node count bounds
    the walk."""
    var tb = u // rows
    var r = u - tb * rows
    var t = tb // bgs
    var b = tb - t * bgs
    for s in range(slots):
        buf[unsafe_offset=(tb * slots + s) * rows + r] = 0.0
    var lo = Int(off[unsafe_offset=t])
    var count = Int(off[unsafe_offset=t + 1]) - lo
    var sc = ftz(tscale[unsafe_offset=t])
    var pf = Array[Int32, W](fill=Int32(-1))
    var ps = Array[Int32, W](fill=Int32(0))
    var pn = Array[Int32, W](fill=Int32(0))
    var m = 0   # the features where the rows part, na of them on x's side
    var na = 0
    var g = lo
    for _ in range(count):
        var f = Int(feat[unsafe_offset=g])
        if f >= 0:
            var cx = _shap_child[CB](g, x[unsafe_offset=r * xd + f], thr, left, right, flags, cat_off, cat_len, cats)
            var cb = _shap_child[CB](g, bg[unsafe_offset=b * xd + f], thr, left, right, flags, cat_off, cat_len, cats)
            if cx == cb:
                g = lo + cx
                continue
            var fid = feat[unsafe_offset=g]
            comptime if CB == SHAP_IMP_RULE_CB_SPLIT:
                fid = sfeat[unsafe_offset=g]
            var i = 0
            while i < m and pf[i] != fid:
                i += 1
            if i == m:
                if m >= W:
                    meta[unsafe_offset=SHAP_META_BAD] = 5
                    return
                pf[m] = fid
                ps[m] = 1
                pn[m] = Int32(g)
                m += 1
                na += 1
            g = lo + (cx if ps[i] != 0 else cb)
            continue
        if m > 0:
            var v = _m(ftz(value[unsafe_offset=g]), sc)
            var nc = m - na
            var up = _m(v, ftz(weights[unsafe_offset=(na - 1) * W + nc])) if na > 0 else Float32(0.0)
            var down = _m(v, ftz(weights[unsafe_offset=na * W + nc - 1])) if nc > 0 else Float32(0.0)
            for i in range(m):
                var sl = Int(slot[unsafe_offset=t * d + Int(pf[i])])
                if sl < 0 or sl >= slots:
                    meta[unsafe_offset=SHAP_META_BAD] = 6
                    return
                var o = (tb * slots + sl) * rows + r
                if ps[i] != 0:
                    buf[unsafe_offset=o] = _a(buf[unsafe_offset=o], up)
                else:
                    buf[unsafe_offset=o] = _s(buf[unsafe_offset=o], down)
        while m > 0 and ps[m - 1] == 0:  # both sides of these splits are done
            m -= 1
        if m == 0:
            return
        ps[m - 1] = 0
        na -= 1
        g = Int(pn[m - 1])
        g = lo + _shap_child[CB](g, bg[unsafe_offset=b * xd + Int(feat[unsafe_offset=g])], thr, left, right, flags,
                                 cat_off, cat_len, cats)


@always_inline
def shap_imp_indep_factor_unit[OUT: Int](u: Int, r0: Int, b0: Int, bgs: Int, k: Int, scale: Float32, mx: F32P,
                                         mb: F32P, y: F32P, factor: F32P):
    """Unit u = (r * bgs + b) * k + j: what row r0 + r's values against background row b0 + b are scaled by for output
    j, the change of the explained output over the change of the margin (1 where the margins are equal). mx and mb hold
    the margins of x's and the background's rows, y the labels (read for a loss only). One body for every feature of
    the pair, which `shap_imp_indep_fold_unit` reads."""
    var j = u % k
    var q = u // k
    var r = q // bgs
    var b = q - r * bgs
    var a = mx[unsafe_offset=(r0 + r) * k + j]
    var c = mb[unsafe_offset=(b0 + b) * k + j]
    var by = Float32(1.0)
    if a != c:
        var yr = Float32(0.0)
        comptime if OUT != SHAP_OUT_LOGISTIC:
            yr = ftz(y[unsafe_offset=r0 + r])
        by = _q(_s(shap_out_value[OUT](a, yr, scale), shap_out_value[OUT](c, yr, scale)), _s(a, c))
    factor[unsafe_offset=u] = by


@always_inline
def shap_imp_indep_fold_unit[SCALED: Bool](u: Int, r0: Int, rows: Int, bgs: Int, n_trees: Int, d: Int, k: Int,
                             slots: Int, slot: I32P, tgroup: I32P, buf: F32P, factor: F32P, hi: F32P, lo: F32P):
    """Unit u = (f * k + j) * rows + r: the pair (hi, lo)[r0 + r, f, j] goes on over the launch's bgs background rows,
    each its trees' cells summed from +0, trees ascending, times its factor (SCALED: `shap_imp_indep_factor_unit`'s;
    the raw output has none)."""
    var r = u % rows
    var fj = u // rows
    var j = fj % k
    var f = fj // k
    var at = ((r0 + r) * d + f) * k + j
    var h = hi[unsafe_offset=at]
    var l = lo[unsafe_offset=at]
    for b in range(bgs):
        var acc = Float32(0.0)
        for t in range(n_trees):
            if Int(tgroup[unsafe_offset=t]) != j:
                continue
            var s = Int(slot[unsafe_offset=t * d + f])
            if s >= 0:
                acc = _a(acc, buf[unsafe_offset=((t * bgs + b) * slots + s) * rows + r])
        comptime if SCALED:
            acc = _m(acc, factor[unsafe_offset=(r * bgs + b) * k + j])
        var z = imp_ff_add(h, l, acc, Float32(0.0))
        h = z[0]
        l = z[1]
    hi[unsafe_offset=at] = h
    lo[unsafe_offset=at] = l


@always_inline
def shap_imp_indep_mean_unit(u: Int, nb: Int, hi: F32P, lo: F32P, dst: F32P):
    """dst[u] = the pair's mean over the nb background rows, rounded once."""
    dst[unsafe_offset=u] = imp_ff_div_round(hi[unsafe_offset=u], lo[unsafe_offset=u], Float32(nb))


@always_inline
def shap_imp_out_mean_unit[OUT: Int](j: Int, nb: Int, k: Int, scale: Float32, mb: F32P, ev: F32P):
    """ev[j] = the mean over the background of the explained output of output j (no loss: it has no label), a
    float-float sum in row order divided once."""
    var h = Float32(0.0)
    var l = Float32(0.0)
    for b in range(nb):
        var z = imp_ff_add(h, l, shap_out_value[OUT](mb[unsafe_offset=b * k + j], Float32(0.0), scale), Float32(0.0))
        h = z[0]
        l = z[1]
    ev[unsafe_offset=j] = imp_ff_div_round(h, l, Float32(nb))


@always_inline
def shap_imp_two_classes_unit(u: Int, phi: F32P, dst: F32P):
    """A binary model's probability explained as predict_proba's two columns: the values of class 1, and before them
    their negatives for class 0."""
    var v = phi[unsafe_offset=u]
    dst[unsafe_offset=2 * u] = -v
    dst[unsafe_offset=2 * u + 1] = v


# Lane shap-gbdt-1 (2026-11-29): a GradientBoosting model (xtrees/tree_import.mojo
# `gbdt_text_load`) refuses a NaN on a feature that held none in training, as
# its predict does; the check runs once per call over the rows, only for a
# forest whose `nan_refuse` list is not empty (every other imported model
# skips it by one length test per call).

#: the "no NaN" word of `shap_imp_nan_unit` (the integer min folds feature ids into it)
comptime SHAP_IMP_NAN_NONE = 2147483647


@always_inline
def shap_imp_nan_unit(r: Int, d: Int, x: F32P, refuse: I32P, nref: Int, first: I32P):
    """Row r: the smallest refused feature (refuse ascending) whose value is
    NaN, folded into first[0] by an integer atomic min (order free), so the
    refusal names the smallest such feature on every column."""
    for i in range(nref):
        var f = Int(refuse[unsafe_offset=i])
        var v = x[unsafe_offset=r * d + f]
        if v != v:
            _ = Atomic.min(first, Int32(f))
            return


def shap_imp_nan_refusal(first: Int) raises:
    """predict's refusal (gbdt/gbdt_host_predict.mojo), for the word
    `shap_imp_nan_unit` left."""
    if first != SHAP_IMP_NAN_NONE:
        raise Error("ValueError: There are NaNs in feature number " + String(first)
                    + " but there were no NaNs in the learn dataset")


# ------------------------------------------------- the model's own layout
# Lane api-gaps-tab (2026-11-29): `ImportedTreeModel.predict(pred_contribs=,
# pred_contrib=, pred_interactions=)` writes the contributions straight into
# XGBoost's layout (core.py:2463-2482: (n, k, d + 1) and (n, k, d + 1, d + 1),
# the bias the last column / the last row and column, the expected value in
# the bias cell), which is also LightGBM's pred_contrib layout (basic.py:4867:
# n x (d + 1) k, one block of d + 1 per output, the bias last in each block).
# The cells are the same folds as `shap_group_fold_unit`,
# `shap_inter_fold_unit` (grouped) and `shap_inter_diag_unit`, the same
# statements in the same order into another index: the same words as the
# explainer's (n, d, k) / (n, d, d, k) arrays, with no re-layout pass on the
# host or the device. The explainer's own path is unchanged.


@always_inline
def _cidx(r: Int, j: Int, f: Int, d: Int, k: Int) -> Int:
    """(r, j, f) of an n x k x (d + 1) contributions array."""
    return (r * k + j) * (d + 1) + f


@always_inline
def _iidx(r: Int, j: Int, c: Int, i: Int, d: Int, k: Int) -> Int:
    """(r, j, c, i) of an n x k x (d + 1) x (d + 1) interactions array."""
    return ((r * k + j) * (d + 1) + c) * (d + 1) + i


@always_inline
def shap_imp_contrib_fold_unit(u: Int, r0: Int, rows: Int, n_trees: Int, d: Int, k: Int, slots: Int, slot: I32P,
                               tgroup: I32P, buf: F32P, dst: F32P):
    """xtrees/shap.mojo `shap_group_fold_unit` (unit u = (f * k + j) * rows
    + r, the same fold) into dst[r0 + r, j, f] of the n x k x (d + 1)
    layout."""
    var r = u % rows
    var fj = u // rows
    var j = fj % k
    var f = fj // k
    dst[unsafe_offset=_cidx(r0 + r, j, f, d, k)] = shap_group_cell(r, j, f, rows, n_trees, d, slots, slot, tgroup, buf)


@always_inline
def shap_imp_inter_contrib_fold_unit(u: Int, r0: Int, rows: Int, n_trees: Int, d: Int, k: Int, slots: Int,
                                     slot: I32P, tgroup: I32P, ibuf: F32P, dst: F32P):
    """xtrees/shap.mojo `shap_inter_fold_unit` with grouped cells (unit u =
    ((c * d + i) * k + j) * rows + r, the same fold) into dst[r0 + r, j, c,
    i] of the n x k x (d + 1) x (d + 1) layout; the diagonal +0 here."""
    var r = u % rows
    var q = u // rows
    var j = q % k
    q = q // k
    var i = q % d
    var c = q // d
    dst[unsafe_offset=_iidx(r0 + r, j, c, i, d, k)] = shap_inter_cell(r, j, c, i, rows, n_trees, d, k, slots, slot,
                                                                      True, tgroup, ibuf)


@always_inline
def shap_imp_inter_contrib_diag_unit(u: Int, d: Int, k: Int, phi: F32P, dst: F32P):
    """xtrees/shap.mojo `shap_inter_diag_unit` (unit u = (r * d + c) * k + j,
    phi n x d x k, the same order) on the n x k x (d + 1) x (d + 1) layout."""
    var j = u % k
    var rc = u // k
    var c = rc % d
    var r = rc // d
    var acc = ftz(phi[unsafe_offset=(r * d + c) * k + j])
    for i in range(d):
        if i != c:
            acc = _s(acc, dst[unsafe_offset=_iidx(r, j, c, i, d, k)])
    dst[unsafe_offset=_iidx(r, j, c, c, d, k)] = acc


@always_inline
def shap_imp_class_spread_unit(u: Int, d: Int, k: Int, nc: Int, own: Bool, feat_off: I32P, feat_cls: I32P,
                               cls_off: I32P, phic: F32P, dst: F32P):
    """Lane cxc-catboost, SHAP_IMP_RULE_CB_SPLIT: unit u = (r * d + f) * k + j. Input column f's value is +0 plus,
    for each combination class c that credits f (ascending c), the class's folded value phic[r, c, j] (phic n x nc x
    k, `shap_group_fold_unit` over the class slots) divided by the class's column count: CatBoost's
    UnpackInternalShaps splits a class's value equally among its columns (a class of one column is its value
    exactly). Written into the explainer's n x d x k array, or (own) the model's n x k x (d + 1) layout (the bias
    cells: `shap_imp_contrib_bias_unit`). A column no split credits is +0."""
    var j = u % k
    var rf = u // k
    var f = rf % d
    var r = rf // d
    var acc = Float32(0.0)
    for q in range(Int(feat_off[unsafe_offset=f]), Int(feat_off[unsafe_offset=f + 1])):
        var c = Int(feat_cls[unsafe_offset=q])
        var size = Float32(Int(cls_off[unsafe_offset=c + 1]) - Int(cls_off[unsafe_offset=c]))
        acc = _a(acc, _q(ftz(phic[unsafe_offset=(r * nc + c) * k + j]), size))
    if own:
        dst[unsafe_offset=_cidx(r, j, f, d, k)] = acc
    else:
        dst[unsafe_offset=(r * d + f) * k + j] = acc


@always_inline
def shap_imp_pair_spread_unit(u: Int, r0: Int, d: Int, k: Int, nc: Int, own: Bool, feat_off: I32P, feat_cls: I32P,
                              cls_off: I32P, psi: F32P, dst: F32P):
    """Lane w1060, SHAP_IMP_RULE_CB_SPLIT's interaction values: unit u = ((r * d + f) * d + i) * k + j of a chunk whose
    first row is r0. The columns f != i get +0 plus, for each class c that credits f and each class e that credits i
    (both ascending), psi[r, c, e, j] over the product of the two classes' column counts: a class shares each of its
    interactions, and its own main effect (c = e, for a combination of columns), equally among its columns, as
    `shap_imp_class_spread_unit` shares its value, so a column's row sums to its SHAP value. psi (rows x nc x nc x k)
    holds the class matrix with its diagonal. The diagonal f = i is +0 here; the layout's diagonal unit sets it."""
    var j = u % k
    var q = u // k
    var i = q % d
    q = q // d
    var f = q % d
    var r = q // d
    var acc = Float32(0.0)
    if f != i:
        for a in range(Int(feat_off[unsafe_offset=f]), Int(feat_off[unsafe_offset=f + 1])):
            var c = Int(feat_cls[unsafe_offset=a])
            var nf = Int(cls_off[unsafe_offset=c + 1]) - Int(cls_off[unsafe_offset=c])
            for b in range(Int(feat_off[unsafe_offset=i]), Int(feat_off[unsafe_offset=i + 1])):
                var e = Int(feat_cls[unsafe_offset=b])
                var size = nf * (Int(cls_off[unsafe_offset=e + 1]) - Int(cls_off[unsafe_offset=e]))
                acc = _a(acc, _q(ftz(psi[unsafe_offset=((r * nc + c) * nc + e) * k + j]), Float32(size)))
    if own:
        dst[unsafe_offset=_iidx(r0 + r, j, f, i, d, k)] = acc
    else:
        dst[unsafe_offset=(((r0 + r) * d + f) * d + i) * k + j] = acc


@always_inline
def shap_imp_contrib_bias_unit(u: Int, d: Int, k: Int, inter: Bool, ev: F32P, dst: F32P):
    """Unit u = r * k + j: the bias cells of row r, output j. Contributions:
    [r, j, d] = ev[j]. Interactions: the bias row and column 0 and [r, j, d,
    d] = ev[j] (XGBoost: each row sums to that feature's SHAP value, the
    whole matrix to the margin)."""
    var j = u % k
    var r = u // k
    var e = ftz(ev[unsafe_offset=j])
    if not inter:
        dst[unsafe_offset=_cidx(r, j, d, d, k)] = e
        return
    for c in range(d):
        dst[unsafe_offset=_iidx(r, j, d, c, d, k)] = 0.0
        dst[unsafe_offset=_iidx(r, j, c, d, d, k)] = 0.0
    dst[unsafe_offset=_iidx(r, j, d, d, d, k)] = e

# SPDX-License-Identifier: Apache-2.0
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
from checks.numerics import ftz
from xtrees.shap import (
    F32P, I32P, SHAP_META_BAD, _tree_of, _q, _a, _m, shap_merge_element, shap_values_leaf, shap_inter_leaf,
)
from xtrees.tree_import_units import U32P, imp_child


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
def shap_imp_cover_unit(u: Int, nb: Int, off: I32P, feat: I32P, thr: F32P, left: I32P, right: I32P, flags: I32P,
                        cat_off: I32P, cat_len: I32P, cats: U32P, bg: F32P, d: Int, count: I32P, meta: I32P):
    """Unit u = t * nb + r: background row r's walk down tree t (the source
    library's decisions, NaN missing), +1 on every node it visits."""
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
        node = imp_child(g, ftz(bg[unsafe_offset=r * d + f]), Float32(0.0), False, thr, left, right, flags,
                         cat_off, cat_len, cats)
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
def shap_imp_merge[W: Int](g: Int, lo: Int, feat: I32P, thr: F32P, left: I32P, right: I32P, flags: I32P,
                           cat_off: I32P, cat_len: I32P, cats: U32P, parent: I32P, cover: F32P, x: F32P, xr: Int,
                           mut mf: Array[Int32, W], mut mz: Array[Float32, W], mut mo: Array[Float32, W],
                           meta: I32P) -> Int:
    """xtrees/shap.mojo `shap_flat_merge` for the imported forest: leaf g's
    merged root path for the row at x[xr ..] (walk order, deepest first);
    the element count, -1 when too wide. The row's direction at each split
    is the source library's (`imp_child`, NaN missing)."""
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
        var hot = imp_child(a, ftz(x[unsafe_offset=xr + Int(f)]), Float32(0.0), False, thr, left, right, flags,
                            cat_off, cat_len, cats)
        var o = Float32(1.0) if c == hot else Float32(0.0)
        if not shap_merge_element[W](f, z, o, n, mf, mz, mo, meta):
            return -1
        c = p
        p = Int(parent[unsafe_offset=a])
    return n


@always_inline
def shap_imp_tree_unit[W: Int](
    u: Int, rows: Int, d: Int, slots: Int, off: I32P, feat: I32P, thr: F32P, left: I32P, right: I32P,
    flags: I32P, cat_off: I32P, cat_len: I32P, cats: U32P, value: F32P, parent: I32P, cover: F32P, tscale: F32P,
    slot: I32P, x: F32P, buf: F32P, meta: I32P,
):
    """Unit u = t * rows + r: the SHAP value cells (r, t, s) =
    buf[(t * slots + s) * rows + r] of row r of x through tree t (zeroed
    first), leaves ascending."""
    var t = u // rows
    var r = u - t * rows
    for s in range(slots):
        buf[unsafe_offset=(t * slots + s) * rows + r] = 0.0
    var lo = Int(off[unsafe_offset=t])
    var hi = Int(off[unsafe_offset=t + 1])
    var sc = ftz(tscale[unsafe_offset=t])
    var xr = r * d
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
        var n = shap_imp_merge[W](g, lo, feat, thr, left, right, flags, cat_off, cat_len, cats, parent, cover, x,
                                  xr, mf, mz, mo, meta)
        if n < 0:
            return
        if not shap_values_leaf[W](n, mf, mz, mo, pf, pz, po, pw, sc, t, r, rows, d, 1, slots, slot,
                                   value.unsafe_offset(g), buf, meta):
            return


@always_inline
def shap_imp_inter_tree_unit[W: Int](
    u: Int, rows: Int, d: Int, slots: Int, off: I32P, feat: I32P, thr: F32P, left: I32P, right: I32P,
    flags: I32P, cat_off: I32P, cat_len: I32P, cats: U32P, value: F32P, parent: I32P, cover: F32P, tscale: F32P,
    slot: I32P, x: F32P, vbuf: F32P, ibuf: F32P, meta: I32P,
):
    """Unit u = t * rows + r of the interaction values: the values cells
    into vbuf (width 1, `shap_imp_tree_unit`'s statements) and the
    off-diagonal (r, t, slot c, slot i) cells into ibuf, each leaf's path
    merged once for both (zeroed first), leaves ascending."""
    var t = u // rows
    var r = u - t * rows
    for s in range(slots):
        vbuf[unsafe_offset=(t * slots + s) * rows + r] = 0.0
        for s2 in range(slots):
            ibuf[unsafe_offset=((t * slots + s) * slots + s2) * rows + r] = 0.0
    var lo = Int(off[unsafe_offset=t])
    var hi = Int(off[unsafe_offset=t + 1])
    var sc = ftz(tscale[unsafe_offset=t])
    var xr = r * d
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
        var n = shap_imp_merge[W](g, lo, feat, thr, left, right, flags, cat_off, cat_len, cats, parent, cover, x,
                                  xr, mf, mz, mo, meta)
        if n < 0:
            return
        var lv = value.unsafe_offset(g)
        if not shap_values_leaf[W](n, mf, mz, mo, pf, pz, po, pw, sc, t, r, rows, d, 1, slots, slot, lv, vbuf,
                                   meta):
            return
        if not shap_inter_leaf[W](n, mf, mz, mo, pf, pz, po, pw, sc, t, r, rows, d, 1, slots, slot, lv, ibuf,
                                  meta):
            return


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

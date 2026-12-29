# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""TreeSHAP over this library's flat forests: the per-unit chains that the
device kernels (xtrees/shap_device.mojo, the GPU binding) and the host runner
(xtrees/shap_host.mojo, the CPU-only binding) both call (lane gap-treeshap,
2026-10-02). One spelling of every arithmetic statement, so the host column
and every GPU column produce the same bits.

Reference: the `shap` package's exact path-dependent algorithm,
`shap/cext/tree_shap.h` (`extend_path`, `unwound_path_sum`; Lundberg et al.
2020, Algorithm 2), which `shap/explainers/_tree.py` calls for
`feature_perturbation="tree_path_dependent"`, in the per-leaf formulation of
GPUTreeShap (Mitchell et al. 2022, `gpu_treeshap.h`): the recursion's state
at a leaf depends only on that leaf's root path, so each leaf rebuilds its
path (the repeated features merged, as `unwind_path` merges them), extends
it, and adds its unwound sums. The same polynomial as the recursion; the
association differs from shap's in the last bits only.

FLOAT32 (Metal has no float64 on the device; mojolearn hardware limits).
Every product is `identical_mul` (never contracted) and every result is
flushed (`ftz`, row 10); every quotient is `identical_div`. Inputs are
flushed where they are read, including both sides of the split compare
(Metal compares flush their operands).

THE UNITS AND THEIR FIXED ORDERS:
  * `shap_parent_unit` (node u): the tree-relative parent of u's children,
    and u's split feature marked in its tree's feature row.
  * `shap_depth_unit` (node u): u's depth, folded by an integer atomic max
    (order free).
  * `shap_cover_unit` (tree t, background row r): +1 on every node r's walk
    visits, integer atomics (order free). cover = the count of background
    rows reaching the node. Without background data (2026-12-15) this unit
    does not run: cover is GIVEN, each node's training row count the fit kept
    (shap's `node_sample_weight` of tree_path_dependent with data=None), and
    every later unit reads it unchanged.
  * `shap_slot_unit` (tree t): the tree's split features, ascending, numbered
    0, 1, ... (its slots); -1 elsewhere. The widest tree's slot count by an
    integer atomic max.
  * `shap_ev_part_unit` (tree t, output j): sum over the tree's leaves,
    ascending node index, of value * cover / root cover * scale.
    `shap_ev_fold_unit` (output j): ev[j] (the caller's init) plus those
    partials, ascending tree index.
  * `shap_tree_unit` (row r, tree t): for each leaf, ascending node index,
    the leaf's terms added into the (row, tree, slot) cells of its path's
    features, each cell a chain from +0. `shap_fold_unit` (row r, feature
    f, output j): +0 plus the (r, t, slot of f in t) cells of every tree t
    that splits on f, ASCENDING TREE INDEX. These are the only folds, so a
    SHAP value is the same sum on every vendor and on the host, at every
    chunking and launch geometry.
  * the interaction values (lane shap-interact-1, 2026-11-29):
    `shap_inter_tree_unit` (row r, tree t) writes the values cells (the
    statements of `shap_tree_unit`) and the off-diagonal (r, t, slot c, slot
    i, j) cells (`shap_inter_leaf`: the `condition` = +1 / -1 recursion of
    `tree_shap.h` in the per-leaf form); `shap_inter_fold_unit` (row, c, i,
    output) folds them over trees ASCENDING; `shap_inter_diag_unit` (row,
    c, output) sets the diagonal to the SHAP value minus the row's other
    entries, ascending i.

DEVIATIONS. The node cover is the background count or the given training
count (above), int32. The given count equals scikit-learn's
`weighted_n_node_samples` (shap's cover) for a fit without row weights (bootstrap
draws counted with their multiplicity); for a fit over a weighted objective
(sample_weight or class_weight without a weight-drawn bootstrap) it is each
node's summed row weights in the fit's fixed-point weight units, that is
`weighted_n_node_samples` times one constant (the weight scale, a power of
two): every unit reads a cover only as its ratio to another node's of the
same tree (child over parent, node over root), so the constant falls out;
the weights are the fit's quantized ones (a weight is truncated to the
scale's unit, as in the fit's own split and leaf sums). A forest whose
weights steer its bootstrap draw fits the drawn rows by count: its covers
are the draws' counts. A model that holds no counts (an older model file, a
forest made by from_arrays given none) is refused without background data
(xtrees/explain_member.mojo `_NO_COUNTS`); a node no
background row reaches gives both children a zero fraction where shap would
divide 0 / 0; a leaf whose merged path holds an element with zero and one
fractions both zero contributes exactly zero and is skipped (the recursion
returns there; its unwind would divide 0 / 0). The interaction values carry
the same deviations; their diagonal is computed from this module's SHAP
values (the per-row units' statements), as `shap` computes it from its own.

The flat forest (ensemble/flatnode.mojo): tree t is nodes offsets[t] ..
offsets[t+1]; a leaf has left == -1; children are left and left + 1,
tree-relative; `x[colid] <= quesval` goes LEFT.
"""
from std.atomic import Atomic
from checks.numerics import ftz, identical_div, identical_mul

comptime F32P = MutPointer[Float32, MutAnyOrigin]
comptime I32P = MutPointer[Int32, MutAnyOrigin]

#: meta words written by the preparation units: [widest slot count, deepest
#: leaf depth, malformed-forest flag]. The flag is a reason code: 1 a split
#: node's children or column out of range (parent unit), 2 a parent cycle
#: (depth unit), 3 a visited node's children or column out of range and 4 a
#: walk cycle (cover unit), 5 a merged path wider than the compiled width
#: and 6 a path feature with no slot (tree unit).
comptime SHAP_META_SLOTS = 0
comptime SHAP_META_DEPTH = 1
comptime SHAP_META_BAD = 2
comptime SHAP_META_WORDS = 3

#: the path widths the tree unit is compiled for (the merged path of a leaf
#: holds at most min(depth, slot count) features): SHAP_PATH_WIDTHS powers of
#: two from 8. A unit keeps seven words a feature of the width in its own
#: frame, and a forest runs the least width that holds it, so the widths past
#: 256 (lane w1089b) cost a narrower forest nothing
comptime SHAP_PATH_WIDTHS = 8
comptime SHAP_MAX_PATH = 8 << (SHAP_PATH_WIDTHS - 1)
#: the least width whose unwound sums are solved from both ends (`_unwound_sum`)
comptime SHAP_TWO_ENDED_WIDTH = 32


# TOMBSTONE: MOJOLEARN_TREES_T45_LINEAR_UNWIND (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-46-trees; code recoverable at f2de2ddf8b.
# Restore: git apply experiments/removed/MOJOLEARN_TREES_T45_LINEAR_UNWIND.patch; record in docs/TOMBSTONES.md.

@always_inline
def _m(a: Float32, b: Float32) -> Float32:
    return ftz(identical_mul(a, b))


@always_inline
def _a(a: Float32, b: Float32) -> Float32:
    return ftz(a + b)


@always_inline
def _s(a: Float32, b: Float32) -> Float32:
    return ftz(a - b)


@always_inline
def _q(a: Float32, b: Float32) -> Float32:
    return ftz(identical_div(a, b))


def shap_path_width(depth: Int, slots: Int) -> Int:
    """The compiled path width for a forest whose deepest leaf is `depth`
    and widest tree has `slots` split features; 0 = too wide."""
    var need = min(depth, slots) + 1
    var w = 8
    while w < need:
        w *= 2
    return w if w <= SHAP_MAX_PATH else 0


@always_inline
def _tree_of(offsets: I32P, n_trees: Int, g: Int) -> Int:
    """The tree holding node g: the largest t with offsets[t] <= g."""
    var lo = 0
    var hi = n_trees - 1
    while lo < hi:
        var mid = (lo + hi + 1) // 2
        if Int(offsets[unsafe_offset=mid]) <= g:
            lo = mid
        else:
            hi = mid - 1
    return lo


@always_inline
def shap_parent_unit(u: Int, offsets: I32P, n_trees: Int, colid: I32P, left: I32P, d: Int,
                     parent: I32P, mark: I32P, meta: I32P):
    """Node u: parent[child] = u (tree-relative) for both children, and
    mark[t * d + colid[u]] = 1. parent is -1 filled by the caller (a root
    keeps it), mark zero filled."""
    var t = _tree_of(offsets, n_trees, u)
    var lo = Int(offsets[unsafe_offset=t])
    var count = Int(offsets[unsafe_offset=t + 1]) - lo
    var l = Int(left[unsafe_offset=u])
    if l == -1:
        return
    var c = Int(colid[unsafe_offset=u])
    if l < 1 or l + 1 >= count or c < 0 or c >= d:
        meta[unsafe_offset=SHAP_META_BAD] = 1
        return
    parent[unsafe_offset=lo + l] = Int32(u - lo)
    parent[unsafe_offset=lo + l + 1] = Int32(u - lo)
    mark[unsafe_offset=t * d + c] = 1


@always_inline
def shap_depth_unit(u: Int, offsets: I32P, n_trees: Int, parent: I32P, meta: I32P):
    """Node u's depth into meta[SHAP_META_DEPTH] by integer max."""
    var t = _tree_of(offsets, n_trees, u)
    var lo = Int(offsets[unsafe_offset=t])
    var count = Int(offsets[unsafe_offset=t + 1]) - lo
    var p = Int(parent[unsafe_offset=u])
    var depth = 0
    while p != -1:
        depth += 1
        if depth > count:
            meta[unsafe_offset=SHAP_META_BAD] = 2
            return
        p = Int(parent[unsafe_offset=lo + p])
    _ = Atomic[Int32].max(meta.unsafe_offset(SHAP_META_DEPTH), Int32(depth))


@always_inline
def shap_cover_unit(u: Int, nb: Int, offsets: I32P, colid: I32P, quesval: F32P, left: I32P,
                    bg: F32P, d: Int, cover: I32P, meta: I32P):
    """Unit u = t * nb + r: background row r's walk down tree t, +1 on every
    node it visits (cover zero filled by the caller)."""
    var t = u // nb
    var r = u - t * nb
    var lo = Int(offsets[unsafe_offset=t])
    var count = Int(offsets[unsafe_offset=t + 1]) - lo
    var node = 0
    var steps = 0
    while True:
        _ = Atomic.fetch_add(cover.unsafe_offset(lo + node), Int32(1))
        var l = Int(left[unsafe_offset=lo + node])
        if l == -1:
            return
        var c = Int(colid[unsafe_offset=lo + node])
        if c < 0 or c >= d or l < 1 or l + 1 >= count:
            meta[unsafe_offset=SHAP_META_BAD] = 3
            return
        if ftz(bg[unsafe_offset=r * d + c]) <= ftz(quesval[unsafe_offset=lo + node]):
            node = l
        else:
            node = l + 1
        steps += 1
        if steps > count:
            meta[unsafe_offset=SHAP_META_BAD] = 4
            return


@always_inline
def shap_slot_unit(t: Int, d: Int, slot: I32P, meta: I32P):
    """Tree t's row of `slot` (the marks of `shap_parent_unit`) becomes its
    slot numbers: marked features ascending 0, 1, ..., the rest -1."""
    var c = 0
    for f in range(d):
        if slot[unsafe_offset=t * d + f] != 0:
            slot[unsafe_offset=t * d + f] = Int32(c)
            c += 1
        else:
            slot[unsafe_offset=t * d + f] = -1
    _ = Atomic[Int32].max(meta.unsafe_offset(SHAP_META_SLOTS), Int32(c))


@always_inline
def shap_ev_part_unit(u: Int, k: Int, offsets: I32P, left: I32P, leaves: F32P, cover: I32P, tscale: F32P,
                      part: F32P):
    """Unit u = t * k + j: tree t's share of the expected value of output j."""
    var t = u // k
    var j = u - t * k
    var lo = Int(offsets[unsafe_offset=t])
    var hi = Int(offsets[unsafe_offset=t + 1])
    var root = Int(cover[unsafe_offset=lo])
    var e = Float32(0.0)
    if root != 0:
        var rootf = Float32(root)
        var sc = ftz(tscale[unsafe_offset=t])
        for g in range(lo, hi):
            if left[unsafe_offset=g] != -1:
                continue
            var frac = _q(Float32(Int(cover[unsafe_offset=g])), rootf)
            e = _a(e, _m(_m(ftz(leaves[unsafe_offset=g * k + j]), frac), sc))
    part[unsafe_offset=u] = e


@always_inline
def shap_ev_fold_unit(j: Int, n_trees: Int, k: Int, part: F32P, ev: F32P):
    """ev[j] (the caller's init) plus every tree's share, ascending."""
    var acc = ftz(ev[unsafe_offset=j])
    for t in range(n_trees):
        acc = _a(acc, part[unsafe_offset=t * k + j])
    ev[unsafe_offset=j] = acc


@always_inline
def _unwound_sum[W: Int](pz: Array[Float32, W], po: Array[Float32, W], pw: Array[Float32, W],
                         dd: Int, pi: Int) -> Float32:
    """`unwound_path_sum` of path element pi on the path 0 .. dd.

    THE TWO ENDS (lane w1089c; the widths from SHAP_TWO_ENDED_WIDTH). With
    q the weights without the element, pw[i] (dd + 1) = z (dd - i) q[i] +
    o i q[i - 1], and shap's loop solves it for q from the last weight down.
    A step down carries the error of the step before times z (dd - i - 1) /
    (o (i + 1)), a step up from the first weight times o i / (z (dd - i)):
    the first is above 1 below i = dd z / (o + z), the second past it. Down
    all the way the errors of the middle weights grow by up to the binomial
    dd over dd / 2 times z^(dd / 2): a factor of 760,000 for 24 features of
    z = 0.9 and of 5e26 for 100, past any float32 and, from some 60 features
    of a z near 1, any float64 value. Each side is solved where its factor is below 1, so
    what is left is the rounding of the sums, some 5 dd units in the last
    place: 7e-6 of a value at 24 features, 3e-4 at 1023. A path of the
    narrower widths grows its errors 6,435 times at most and keeps the one
    loop it had."""
    var of = po[pi]
    var zf = pz[pi]
    var next_one = pw[dd]
    var total = Float32(0.0)
    var d1 = Float32(dd + 1)
    var low = 0  # the weights solved from the first one up
    comptime if W >= SHAP_TWO_ENDED_WIDTH:
        if of != 0 and zf != 0:
            low = min(Int(_q(_m(Float32(dd), zf), _a(of, zf))), dd)
            var below = Float32(0.0)
            for k in range(low):
                below = _q(_m(_s(pw[k], _q(_m(_m(of, below), Float32(k)), d1)), d1), _m(zf, Float32(dd - k)))
                total = _a(total, below)
    var i = dd - 1
    while i >= low:
        if of != 0:
            var tmp = _q(_m(next_one, d1), _m(Float32(i + 1), of))
            total = _a(total, tmp)
            next_one = _s(pw[i], _m(_m(tmp, zf), _q(Float32(dd - i), d1)))
        elif zf != 0:
            total = _a(total, _q(_q(pw[i], zf), _q(Float32(dd - i), d1)))
        i -= 1
    return total


# ------------------------------------------- the per-leaf bodies (one copy)
# Lane shap-interact-1 (2026-11-29): the statements of a leaf's work, written
# once and called by every unit that does it: `shap_tree_unit` (the flat
# forest's values, below), `shap_inter_tree_unit` (the flat forest's
# interaction values) and the imported forest's units
# (xtrees/shap_imported.mojo). `shap_tree_unit`'s statements moved into
# `shap_flat_merge` and `shap_values_leaf` unchanged, in the same order on the
# same operands (inlined: the same work and the same bits as before). The
# leaf table's units (`shap_table_unit`, below) keep their own copy of the
# extend loop, as before (a pre-existing duplicate; see the lane's report).

@always_inline
def shap_extend_path[W: Int](pz: Array[Float32, W], po: Array[Float32, W], mut pw: Array[Float32, W], n: Int):
    """`extend_path` for path elements 0 .. n (element 0 the root, fractions
    1, 1): pw = the path's weights."""
    for dd in range(n + 1):
        var zf = pz[dd]
        var of = po[dd]
        pw[dd] = 1.0 if dd == 0 else 0.0
        var d1 = Float32(dd + 1)
        var i = dd - 1
        while i >= 0:
            pw[i + 1] = _a(pw[i + 1], _q(_m(_m(of, pw[i]), Float32(i + 1)), d1))
            pw[i] = _q(_m(_m(zf, pw[i]), Float32(dd - i)), d1)
            i -= 1


@always_inline
def shap_merge_element[W: Int](f: Int32, z: Float32, o: Float32, mut n: Int, mut mf: Array[Int32, W],
                               mut mz: Array[Float32, W], mut mo: Array[Float32, W], meta: I32P) -> Bool:
    """One ancestor (split feature f, zero fraction z, one fraction o) of a
    leaf's root path, walked up: a feature seen again (shallower) merges into
    its deepest element (`unwind_path`'s merge: the zero fractions multiplied
    deeper * shallower, the one fractions both required). False: the merged
    path is wider than the compiled width (meta reason 5)."""
    var i = 0
    while i < n and mf[i] != f:
        i += 1
    if i < n:
        mz[i] = _m(mz[i], z)
        if o == 0:
            mo[i] = 0.0
    else:
        if n + 1 >= W:
            # wider than the compiled path: refused by the caller
            meta[unsafe_offset=SHAP_META_BAD] = 5
            return False
        mf[i] = f
        mz[i] = z
        mo[i] = o
        n += 1
    return True


@always_inline
def shap_flat_merge[W: Int](g: Int, lo: Int, colid: I32P, quesval: F32P, left: I32P, parent: I32P, cover: I32P,
                            x: F32P, xr: Int, mut mf: Array[Int32, W], mut mz: Array[Float32, W],
                            mut mo: Array[Float32, W], meta: I32P) -> Int:
    """Leaf g (global) of the flat forest tree starting at node lo: its
    merged root path for the row at x[xr ..] into mf / mz / mo (walk order,
    deepest first); returns the element count, -1 when too wide."""
    var n = 0
    var c = g - lo
    var p = Int(parent[unsafe_offset=g])
    while p != -1:
        var a = lo + p
        var f = colid[unsafe_offset=a]
        var ca = Int(cover[unsafe_offset=a])
        var z = Float32(0.0)
        if ca != 0:
            z = _q(Float32(Int(cover[unsafe_offset=lo + c])), Float32(ca))
        var l = Int(left[unsafe_offset=a])
        var hot = l if ftz(x[unsafe_offset=xr + Int(f)]) <= ftz(quesval[unsafe_offset=a]) else l + 1
        var o = Float32(1.0) if c == hot else Float32(0.0)
        if not shap_merge_element[W](f, z, o, n, mf, mz, mo, meta):
            return -1
        c = p
        p = Int(parent[unsafe_offset=a])
    return n


@always_inline
def _dead_path[W: Int](n: Int, mz: Array[Float32, W], mo: Array[Float32, W]) -> Bool:
    """A merged element with both fractions zero: the leaf adds exactly zero
    (the recursion returns there)."""
    var dead = False
    for i in range(n):
        if mz[i] == 0 and mo[i] == 0:
            dead = True
    return dead


@always_inline
def shap_values_leaf[W: Int](
    n: Int, mf: Array[Int32, W], mz: Array[Float32, W], mo: Array[Float32, W],
    mut pf: Array[Int32, W], mut pz: Array[Float32, W], mut po: Array[Float32, W], mut pw: Array[Float32, W],
    sc: Float32, t: Int, r: Int, rows: Int, d: Int, k: Int, slots: Int, slot: I32P, lv: F32P, buf: F32P,
    meta: I32P,
) -> Bool:
    """A leaf's SHAP terms (its merged path, n elements in walk order; its k
    values at lv[0 .. k)) added into the (r, t, slot, j) cells
    buf[((t * slots + s) * k + j) * rows + r], path elements ascending.
    False: a path feature with no slot (meta reason 6)."""
    if _dead_path[W](n, mz, mo):
        return True
    # the path in the recursion's order (ascending last appearance),
    # after the root element (feature -1, fractions 1, 1)
    pf[0] = -1
    pz[0] = 1.0
    po[0] = 1.0
    for i in range(n):
        pf[i + 1] = mf[n - 1 - i]
        pz[i + 1] = mz[n - 1 - i]
        po[i + 1] = mo[n - 1 - i]
    shap_extend_path[W](pz, po, pw, n)
    for i in range(1, n + 1):
        var w = _unwound_sum[W](pz, po, pw, n, i)
        var s = _m(_m(w, _s(po[i], pz[i])), sc)
        var sl = Int(slot[unsafe_offset=t * d + Int(pf[i])])
        if sl < 0 or sl >= slots:
            meta[unsafe_offset=SHAP_META_BAD] = 6
            return False
        for j in range(k):
            var o = ((t * slots + sl) * k + j) * rows + r
            buf[unsafe_offset=o] = _a(buf[unsafe_offset=o], _m(s, ftz(lv[unsafe_offset=j])))
    return True


@always_inline
def shap_inter_leaf[W: Int](
    n: Int, mf: Array[Int32, W], mz: Array[Float32, W], mo: Array[Float32, W],
    mut pf: Array[Int32, W], mut pz: Array[Float32, W], mut po: Array[Float32, W], mut pw: Array[Float32, W],
    sc: Float32, t: Int, r: Int, rows: Int, d: Int, k: Int, slots: Int, slot: I32P, lv: F32P, ibuf: F32P,
    meta: I32P,
) -> Bool:
    """A leaf's SHAP interaction terms: `shap`'s `tree_shap` with
    condition +1 and -1 on each feature c of the path, halved and
    differenced (`dense_tree_interactions_path_dependent`), in the per-leaf
    form: conditioning on c removes c's element from the path and scales the
    leaf by c's one fraction (condition +1) or zero fraction (condition -1),
    so the leaf adds, for every other element i,
        w_i(path without c) * (o_i - z_i) * (o_c - z_c) / 2 * scale * value
    into the off-diagonal (r, t, slot c, slot i, j) cell
    ibuf[(((t * slots + sc) * slots + si) * k + j) * rows + r]. Fixed order:
    c ascending in walk order (deepest first), i ascending in recursion
    order. The diagonal is not written here (`shap_inter_diag_unit`).
    False: a path feature with no slot (meta reason 6)."""
    if _dead_path[W](n, mz, mo):
        return True
    for c in range(n):
        var dc = _s(mo[c], mz[c])
        if dc == 0:
            continue
        var slc = Int(slot[unsafe_offset=t * d + Int(mf[c])])
        if slc < 0 or slc >= slots:
            meta[unsafe_offset=SHAP_META_BAD] = 6
            return False
        var half = _m(_m(dc, sc), Float32(0.5))
        pf[0] = -1
        pz[0] = 1.0
        po[0] = 1.0
        var m = 0
        for q in range(n):
            var e = n - 1 - q
            if e == c:
                continue
            m += 1
            pf[m] = mf[e]
            pz[m] = mz[e]
            po[m] = mo[e]
        shap_extend_path[W](pz, po, pw, m)
        for i in range(1, m + 1):
            var w = _unwound_sum[W](pz, po, pw, m, i)
            var s = _m(_m(w, _s(po[i], pz[i])), half)
            var sli = Int(slot[unsafe_offset=t * d + Int(pf[i])])
            if sli < 0 or sli >= slots:
                meta[unsafe_offset=SHAP_META_BAD] = 6
                return False
            for j in range(k):
                var o = (((t * slots + slc) * slots + sli) * k + j) * rows + r
                ibuf[unsafe_offset=o] = _a(ibuf[unsafe_offset=o], _m(s, ftz(lv[unsafe_offset=j])))
    return True


@always_inline
def shap_tree_unit[W: Int](
    u: Int, rows: Int, d: Int, k: Int, slots: Int,
    offsets: I32P, colid: I32P, quesval: F32P, left: I32P, leaves: F32P,
    parent: I32P, cover: I32P, tscale: F32P, slot: I32P, x: F32P, buf: F32P, meta: I32P,
):
    """Unit u = t * rows + r: row r of `x` (rows x d) through tree t. The
    (r, t, s, j) cell is buf[((t * slots + s) * k + j) * rows + r]; this unit
    zeroes the tree's cells, then adds each leaf's terms, leaves ascending.
    W (>= the merged path length + 1) is a register width only: no bit
    depends on it."""
    var t = u // rows
    var r = u - t * rows
    for s in range(slots):
        for j in range(k):
            buf[unsafe_offset=((t * slots + s) * k + j) * rows + r] = 0.0
    var lo = Int(offsets[unsafe_offset=t])
    var hi = Int(offsets[unsafe_offset=t + 1])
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
        if left[unsafe_offset=g] != -1:
            continue
        var n = shap_flat_merge[W](g, lo, colid, quesval, left, parent, cover, x, xr, mf, mz, mo, meta)
        if n < 0:
            return
        if not shap_values_leaf[W](n, mf, mz, mo, pf, pz, po, pw, sc, t, r, rows, d, k, slots, slot,
                                   leaves.unsafe_offset(g * k), buf, meta):
            return


@always_inline
def shap_inter_tree_unit[W: Int](
    u: Int, rows: Int, d: Int, k: Int, slots: Int,
    offsets: I32P, colid: I32P, quesval: F32P, left: I32P, leaves: F32P,
    parent: I32P, cover: I32P, tscale: F32P, slot: I32P, x: F32P, vbuf: F32P, ibuf: F32P, meta: I32P,
):
    """Unit u = t * rows + r of the interaction values (lane
    shap-interact-1): `shap_tree_unit`'s values cells into vbuf (the same
    statements, so the same bits as `shap_values`) and the off-diagonal
    interaction cells into ibuf (`shap_inter_leaf`), each leaf's path merged
    once for both, leaves ascending. This unit zeroes its cells first."""
    var t = u // rows
    var r = u - t * rows
    for s in range(slots):
        for j in range(k):
            vbuf[unsafe_offset=((t * slots + s) * k + j) * rows + r] = 0.0
        for s2 in range(slots):
            for j in range(k):
                ibuf[unsafe_offset=(((t * slots + s) * slots + s2) * k + j) * rows + r] = 0.0
    var lo = Int(offsets[unsafe_offset=t])
    var hi = Int(offsets[unsafe_offset=t + 1])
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
        if left[unsafe_offset=g] != -1:
            continue
        var n = shap_flat_merge[W](g, lo, colid, quesval, left, parent, cover, x, xr, mf, mz, mo, meta)
        if n < 0:
            return
        var lv = leaves.unsafe_offset(g * k)
        if not shap_values_leaf[W](n, mf, mz, mo, pf, pz, po, pw, sc, t, r, rows, d, k, slots, slot, lv, vbuf,
                                   meta):
            return
        if not shap_inter_leaf[W](n, mf, mz, mo, pf, pz, po, pw, sc, t, r, rows, d, k, slots, slot, lv, ibuf,
                                  meta):
            return


@always_inline
def shap_fold_unit(u: Int, r0: Int, rows: Int, n_trees: Int, d: Int, k: Int, slots: Int, slot: I32P, buf: F32P,
                   phi: F32P):
    """Unit u = (f * k + j) * rows + r: phi[r0 + r, f, j] = +0 plus the
    (r, t, slot of f in t, j) cells, ascending tree index."""
    var r = u % rows
    var fj = u // rows
    var j = fj % k
    var f = fj // k
    var acc = Float32(0.0)
    for t in range(n_trees):
        var s = Int(slot[unsafe_offset=t * d + f])
        if s >= 0:
            acc = _a(acc, buf[unsafe_offset=((t * slots + s) * k + j) * rows + r])
    phi[unsafe_offset=((r0 + r) * d + f) * k + j] = acc


@always_inline
def shap_group_fold_unit(u: Int, r0: Int, rows: Int, n_trees: Int, d: Int, k: Int, slots: Int, slot: I32P,
                         tgroup: I32P, buf: F32P, phi: F32P):
    """`shap_fold_unit` for the imported forest (xtrees/shap_imported.mojo),
    whose tree t has ONE value per leaf, for output tgroup[t]: its cells are
    (r, t, s) = buf[(t * slots + s) * rows + r]. Unit u = (f * k + j) * rows
    + r: phi[r0 + r, f, j] = +0 plus the cells of every tree of output j
    that splits on f, ascending tree index."""
    var r = u % rows
    var fj = u // rows
    var j = fj % k
    var f = fj // k
    phi[unsafe_offset=((r0 + r) * d + f) * k + j] = shap_group_cell(r, j, f, rows, n_trees, d, slots, slot, tgroup,
                                                                    buf)


@always_inline
def shap_group_cell(r: Int, j: Int, f: Int, rows: Int, n_trees: Int, d: Int, slots: Int, slot: I32P, tgroup: I32P,
                    buf: F32P) -> Float32:
    """The fold of `shap_group_fold_unit` for chunk row r, output j, slot-table column f: +0 plus the width-1 cells
    of every tree of output j that splits on f, ascending tree index. The one body of that fold (lane cxd-catboost):
    the explainer's layout (`shap_group_fold_unit`) and the model's own layout (xtrees/shap_imported.mojo
    `shap_imp_contrib_fold_unit`) call it and differ only in the cell they write."""
    var acc = Float32(0.0)
    for t in range(n_trees):
        if Int(tgroup[unsafe_offset=t]) != j:
            continue
        var s = Int(slot[unsafe_offset=t * d + f])
        if s >= 0:
            acc = _a(acc, buf[unsafe_offset=(t * slots + s) * rows + r])
    return acc


@always_inline
def shap_inter_fold_unit(u: Int, r0: Int, rows: Int, n_trees: Int, d: Int, k: Int, slots: Int, slot: I32P,
                         grouped: Bool, tgroup: I32P, ibuf: F32P, dst: F32P):
    """Unit u = ((c * d + i) * k + j) * rows + r of the interaction values:
    dst[r0 + r, c, i, j] (dst is n x d x d x k) = +0 plus the (r, t, slot
    of c, slot of i, j) cells of every tree that splits on both c and i,
    ASCENDING TREE INDEX (the only fold over trees). `grouped` (the
    imported forest): only the trees of output j, whose cells have width 1
    (tgroup is not read otherwise). The diagonal (c == i) is written +0
    here; `shap_inter_diag_unit` sets it after every chunk."""
    var r = u % rows
    var q = u // rows
    var j = q % k
    q = q // k
    var i = q % d
    var c = q // d
    dst[unsafe_offset=(((r0 + r) * d + c) * d + i) * k + j] = shap_inter_cell(r, j, c, i, rows, n_trees, d, k, slots,
                                                                              slot, grouped, tgroup, ibuf)


@always_inline
def shap_inter_cell(r: Int, j: Int, c: Int, i: Int, rows: Int, n_trees: Int, d: Int, k: Int, slots: Int,
                    slot: I32P, grouped: Bool, tgroup: I32P, ibuf: F32P) -> Float32:
    """The fold of `shap_inter_fold_unit` for chunk row r, output j, features c != i (+0 on the diagonal). The one
    body of that fold (lane cxd-catboost): the explainer's layout and the model's own layout (xtrees/shap_imported.mojo
    `shap_imp_inter_contrib_fold_unit`, grouped) call it and differ only in the cell they write."""
    var acc = Float32(0.0)
    if c != i:
        var kc = 1 if grouped else k
        var jc = 0 if grouped else j
        for t in range(n_trees):
            if grouped and Int(tgroup[unsafe_offset=t]) != j:
                continue
            var sc = Int(slot[unsafe_offset=t * d + c])
            var si = Int(slot[unsafe_offset=t * d + i])
            if sc >= 0 and si >= 0:
                acc = _a(acc, ibuf[unsafe_offset=(((t * slots + sc) * slots + si) * kc + jc) * rows + r])
    return acc


@always_inline
def shap_inter_diag_unit(u: Int, d: Int, k: Int, phi: F32P, dst: F32P):
    """Unit u = (r * d + c) * k + j: dst[r, c, c, j] = phi[r, c, j] (the
    SHAP value) minus dst[r, c, i, j] for every i != c, ascending i: `shap`'s
    diagonal, so each row of the interaction matrix sums to the feature's
    SHAP value (up to the float32 rounding of that sum)."""
    var j = u % k
    var rc = u // k
    var c = rc % d
    var r = rc // d
    var acc = ftz(phi[unsafe_offset=(r * d + c) * k + j])
    for i in range(d):
        if i != c:
            acc = _s(acc, dst[unsafe_offset=((r * d + c) * d + i) * k + j])
    dst[unsafe_offset=((r * d + c) * d + c) * k + j] = acc


# ------------------------------------------- the leaf table (FAST experiment)
# MOJOLEARN_TREESHAP_FAST_TABLE (xtrees/shap_device.mojo). A leaf's merged
# path (its features and zero fractions) does not depend on the row; only
# its one fractions do, and each is 0 or 1. So the terms a leaf adds are a
# function of the n-bit pattern of its one fractions: `shap_table_unit`
# runs `shap_tree_unit`'s per-leaf statements once per (leaf, pattern), and
# `shap_table_row_unit` (row, tree) finds each leaf's pattern by walking its
# path and adds the stored terms. Every term is the same statement sequence
# on the same operands as `shap_tree_unit`'s, added into the same cells in
# the same order (leaves ascending, path elements ascending), so the
# values are the same bits as the per-row recursion.
@always_inline
def shap_table_unit[W: Int](
    u: Int, M: Int, NM: Int, offsets: I32P, n_trees: Int, colid: I32P, left: I32P, parent: I32P, cover: I32P,
    tscale: F32P, leaf_mf: I32P, leaf_n: I32P, table: F32P, dead: I32P, meta: I32P,
):
    """Unit u = g * M + m: leaf g's terms for the one-fraction pattern m
    (bit i = element i of the leaf's merged path in walk order, deepest
    first). leaf_n[g] = the leaf's element count (-1 for a split node) and
    leaf_mf its features, written by the m == 0 unit; dead[g * M + m] = 1
    where `shap_tree_unit` skips the leaf; table[(g * M + m) * NM + i - 1]
    = the term of path element i (recursion order)."""
    var g = u // M
    var m = u - g * M
    if left[unsafe_offset=g] != -1:
        if m == 0:
            leaf_n[unsafe_offset=g] = -1
        return
    var t = _tree_of(offsets, n_trees, g)
    var lo = Int(offsets[unsafe_offset=t])
    var sc = ftz(tscale[unsafe_offset=t])
    var pf = Array[Int32, W](fill=Int32(-1))
    var pz = Array[Float32, W](fill=Float32(0.0))
    var po = Array[Float32, W](fill=Float32(0.0))
    var pw = Array[Float32, W](fill=Float32(0.0))
    var mf = Array[Int32, W](fill=Int32(-1))
    var mz = Array[Float32, W](fill=Float32(0.0))
    var mo = Array[Float32, W](fill=Float32(0.0))
    var n = 0
    var c = g - lo
    var p = Int(parent[unsafe_offset=g])
    while p != -1:
        var a = lo + p
        var f = colid[unsafe_offset=a]
        var ca = Int(cover[unsafe_offset=a])
        var z = Float32(0.0)
        if ca != 0:
            z = _q(Float32(Int(cover[unsafe_offset=lo + c])), Float32(ca))
        var i = 0
        while i < n and mf[i] != f:
            i += 1
        if i < n:
            mz[i] = _m(mz[i], z)
        else:
            if n + 1 >= W or n + 1 > NM:
                meta[unsafe_offset=SHAP_META_BAD] = 5
                return
            mf[i] = f
            mz[i] = z
            n += 1
        c = p
        p = Int(parent[unsafe_offset=a])
    if m == 0:
        leaf_n[unsafe_offset=g] = Int32(n)
        for i in range(n):
            leaf_mf[unsafe_offset=g * NM + i] = mf[i]
    if m >= (1 << n):
        return
    var is_dead = False
    for i in range(n):
        mo[i] = Float32(1.0) if ((m >> i) & 1) != 0 else Float32(0.0)
        if mz[i] == 0 and mo[i] == 0:
            is_dead = True
    dead[unsafe_offset=g * M + m] = Int32(1) if is_dead else Int32(0)
    if is_dead:
        return
    pf[0] = -1
    pz[0] = 1.0
    po[0] = 1.0
    for i in range(n):
        pf[i + 1] = mf[n - 1 - i]
        pz[i + 1] = mz[n - 1 - i]
        po[i + 1] = mo[n - 1 - i]
    for dd in range(n + 1):
        var zf = pz[dd]
        var of = po[dd]
        pw[dd] = 1.0 if dd == 0 else 0.0
        var d1 = Float32(dd + 1)
        var i = dd - 1
        while i >= 0:
            pw[i + 1] = _a(pw[i + 1], _q(_m(_m(of, pw[i]), Float32(i + 1)), d1))
            pw[i] = _q(_m(_m(zf, pw[i]), Float32(dd - i)), d1)
            i -= 1
    var base = (g * M + m) * NM
    for i in range(1, n + 1):
        var w = _unwound_sum[W](pz, po, pw, n, i)
        table[unsafe_offset=base + i - 1] = _m(_m(w, _s(po[i], pz[i])), sc)


@always_inline
def shap_table_row_unit[ACC: Int](
    u: Int, rows: Int, d: Int, k: Int, slots: Int, M: Int, NM: Int,
    offsets: I32P, colid: I32P, quesval: F32P, left: I32P, leaves: F32P, parent: I32P, slot: I32P,
    leaf_mf: I32P, leaf_n: I32P, table: F32P, dead: I32P, x: F32P, buf: F32P, meta: I32P,
):
    """Unit u = t * rows + r: `shap_tree_unit`'s cells from the leaf table.
    ACC > 0 (slots * k <= ACC) keeps the tree's cells in registers and
    stores them once; the adds are the same in the same order."""
    var t = u // rows
    var r = u - t * rows
    var lo = Int(offsets[unsafe_offset=t])
    var hi = Int(offsets[unsafe_offset=t + 1])
    var xr = r * d
    var acc = Array[Float32, max(ACC, 1)](fill=Float32(0.0))
    comptime if ACC == 0:
        for s in range(slots):
            for j in range(k):
                buf[unsafe_offset=((t * slots + s) * k + j) * rows + r] = 0.0
    for g in range(lo, hi):
        var n = Int(leaf_n[unsafe_offset=g])
        if n < 0:
            continue
        var mask = (1 << n) - 1
        var c = g - lo
        var p = Int(parent[unsafe_offset=g])
        while p != -1:
            var a = lo + p
            var f = colid[unsafe_offset=a]
            var l = Int(left[unsafe_offset=a])
            var hot = l if ftz(x[unsafe_offset=xr + Int(f)]) <= ftz(quesval[unsafe_offset=a]) else l + 1
            if c != hot:
                var e = 0
                while e < n and leaf_mf[unsafe_offset=g * NM + e] != f:
                    e += 1
                mask &= ~(1 << e)
            c = p
            p = Int(parent[unsafe_offset=a])
        if dead[unsafe_offset=g * M + mask] != 0:
            continue
        var base = (g * M + mask) * NM
        for i in range(1, n + 1):
            var s = table[unsafe_offset=base + i - 1]
            var sl = Int(slot[unsafe_offset=t * d + Int(leaf_mf[unsafe_offset=g * NM + n - i])])
            if sl < 0 or sl >= slots:
                meta[unsafe_offset=SHAP_META_BAD] = 6
                return
            for j in range(k):
                comptime if ACC > 0:
                    var o = sl * k + j
                    acc[o] = _a(acc[o], _m(s, ftz(leaves[unsafe_offset=g * k + j])))
                else:
                    var o = ((t * slots + sl) * k + j) * rows + r
                    buf[unsafe_offset=o] = _a(buf[unsafe_offset=o], _m(s, ftz(leaves[unsafe_offset=g * k + j])))
    comptime if ACC > 0:
        for s in range(slots):
            for j in range(k):
                buf[unsafe_offset=((t * slots + s) * k + j) * rows + r] = acc[s * k + j]

# ------------------------------------------- the model-agnostic explainers
def block_mean(
    y: MutPointer[Float32, MutUntrackedOrigin], m: Int, nb: Int, k: Int,
    res: MutPointer[Float64, MutUntrackedOrigin],
):
    """res[s, j] = mean over the nb background rows of y[(s * nb + r), j],
    summed in row order."""
    for s in range(m):
        for j in range(k):
            var acc: Float64 = 0.0
            for r in range(nb):
                # DEVIATION 5602: background rows folded in order.
                acc = acc + Float64(y[unsafe_offset=(s * nb + r) * k + j])
            res[unsafe_offset=s * k + j] = acc / Float64(nb)

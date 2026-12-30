# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""BisectingKMeans (lane/algos-cluster). Reference: scikit-learn
`sklearn/cluster/_bisect_k_means.py` (`_BisectingTree` :20-80, `_bisect`
:300-360, `fit` :362-450, `_predict_recursive` :490-540).

The data are centered on their column means (sklearn's `_X_mean`); from the
one-leaf tree, `n_clusters - 1` times: the leaf with the highest score (the
first in depth-first left-to-right order on a tie, a strict `>`) is split by
2-means, `n_init` restarts keeping `inertia < best * (1 - 1e-6)`. THE 2-MEANS
IS THE REPOSITORY'S K-MEANS through `ClusterOps.kmeans` (cuVS's Lloyd,
`cluster/estimator.mojo::kmeans_fit` on the device and its host oracle on the
CPU), so its tolerance is cuVS's centroid-shift rule, not sklearn's
variance-scaled one (NOT_IMPLEMENTED.tsv). Each split's restart seed is the
next draw of the lane's splitmix64 stream. The scores are the per-child
inertia ('biggest_inertia') or size ('largest_cluster'). Leaves in
depth-first order are the labels; `predict` descends the tree on the device
(`bodies.tree_descend`)."""
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632


from core.classical_fast_nvamd import CF_IDN_BISECT_DEVICE_SCORES, CF_IDN_BISECT_DEVICE_CENTER
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL, ftz
from cluster.impl.kmeans_params import INIT_KMEANS_PLUS_PLUS, INIT_RANDOM
from x_cluster.bodies import SplitMix64
from x_cluster.common import gather_rows
from x_cluster.ops import ClusterOps
from cluster.plus_plus_cells import FM_PROD, FM_VAL
from core.fit_history import history_at

# fam2-cluster (2026-10-04), IDENTICAL, default ON, BOTH COLUMNS (this is the
# one driver): BisectingKMeans' child scores and final inertia folded where
# the rows are. Each split computed the m x 2 distances, read them back and
# summed its children's on the host (Float64 chains); the fit ended with the
# n x k distance matrix read back whole to pick one value a row. Now a row's
# distance to its OWN center only (`ops.dist_sel`) and `post_bodies`'
# float-float fold on the device: two 2-float reads a split, one for the
# inertia, no n-sized readback and k times less distance work at the end.
# BITS: the scores and `inertia_` are the float-float fold's value where
# they were Float64 chains (the same on the device and the host column; a
# split pick moves only where two leaf scores agreed to a double's last
# bits). Labels and centers are untouched unless a pick moves.
# FAST keeps the readbacks.
# TOMBSTONE: MOJOLEARN_IDN_BISECT_DEVICE_SCORES_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-14-cluster; code recoverable at d70760e0e8.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_BISECT_DEVICE_SCORES_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-14-cluster (non-owner; owner expdel2-37-series); code recoverable at 5648a4a2e2.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-14-cluster.patch; record in docs/TOMBSTONES.md.
# lane fast-2-classical (2026-12-02): `or CF_IDN_BISECT_DEVICE_SCORES` gives the NVIDIA and AMD fast set this route too (it is faster
# than what fast ran; fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime IDN_BISECT_DEVICE_SCORES = (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL) or CF_IDN_BISECT_DEVICE_SCORES

# lane fix-c1-cluster (2026-10-04), IDENTICAL, default ON, BOTH COLUMNS (this
# is the one driver): the column means and the centered matrix on the device.
# X goes up once (`ops.put`), `ops.center_cols` folds each column with the
# float-float blocked-then-tree fold (`post_bodies.ff_col_fold_host` is the
# host column's walk of the same lanes) and writes ftz(ftz(x) - ftz(mean))
# into a resident slot the splits gather from; the final inertia reuses the
# uploaded X. Only the d means come back (the child centers add them). The
# weighted path gathers its rows on the device too and reads the m x d rows
# once for `ops.kmeans`. BITS: each mean is the float-float fold's quotient
# where it was a Float64 ascending chain, so a centered word, and anything
# downstream, can move in the last place; the device and the host column
# move together. FAST keeps the host centering.
# TOMBSTONE: MOJOLEARN_IDN_BISECT_DEVICE_CENTER_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-14-cluster; code recoverable at 9510cb8ef2.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_BISECT_DEVICE_CENTER_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-14-cluster (non-owner; owner expdel2-37-series); code recoverable at 5648a4a2e2.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-14-cluster.patch; record in docs/TOMBSTONES.md.
# lane fast-2-classical (2026-12-02): `or CF_IDN_BISECT_DEVICE_CENTER` gives the NVIDIA and AMD fast set this route too (it is faster
# than what fast ran; fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime IDN_BISECT_DEVICE_CENTER = (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL) or CF_IDN_BISECT_DEVICE_CENTER


struct BisectTree(Movable):
    """Nodes in creation order; node 0 is the root. `centers` are UNCENTERED
    (the data mean added back), as sklearn compares against in predict."""

    var centers: List[Float32]
    var left: List[Int]
    var right: List[Int]
    var label: List[Int]
    var score: List[Float64]
    var rows: List[List[Int]]

    def __init__(out self):
        self.centers = List[Float32]()
        self.left = List[Int]()
        self.right = List[Int]()
        self.label = List[Int]()
        self.score = List[Float64]()
        self.rows = List[List[Int]]()

    def add(mut self, center: List[Float32], score: Float64, var rows: List[Int]) -> Int:
        for v in center:
            self.centers.append(v)
        self.left.append(-1)
        self.right.append(-1)
        self.label.append(-1)
        self.score.append(score)
        self.rows.append(rows^)
        return len(self.left) - 1

    def leaves(self) -> List[Int]:
        """Depth-first, left before right (`iter_leaves`)."""
        var out = List[Int]()
        var stack = List[Int]()
        stack.append(0)
        while len(stack) > 0:
            var t = stack.pop()
            if self.left[t] < 0:
                out.append(t)
            else:
                stack.append(self.right[t])
                stack.append(self.left[t])
        return out^


def bisect_fit[O: ClusterOps](
    mut ops: O, x: List[Float32], n: Int, d: Int, k: Int, n_init: Int, init: Int,
    max_iter: Int, tol: Float64, seed: UInt64, largest_cluster: Bool,
    mut tree: BisectTree, mut labels: List[Int32], mut centers: List[Float32],
    weights: List[Float32] = List[Float32](), x_slot: Int = -1, history: Int = 0, w_slot: Int = -1,
) raises -> Float64:
    """`history` (store_history, lane w530-t11b): the member's FitHistory address; each bisection adds one row [the
    chosen split's 2-means inertia (the value its n_init restarts compared), the bisected leaf's score (the value
    compared to pick the leaf), the leaf's row count], values the split already holds on the host; 0 keeps none
    (one compare per bisection: a driver loop over the tree).
    Returns the inertia against the leaf centers. `weights` (empty: unit)
    are sklearn's sample_weight: the data mean stays unweighted (sklearn's
    `_X_mean`), each 2-means is weighted, and so are the inertia scores and
    the inertia; 'largest_cluster' counts rows. `x_slot` (the device entry,
    x_cluster/device_execution.mojo: every IDENTICAL fit, and a `fast` fit of
    a model-selection fold's slot, lane vdf2-tail): the float slot that
    already holds X's n * d words; `x` is then a placeholder and is never
    read (the device centering below runs for it in every mode, so every read
    of X is of its device slot). `w_slot` (lane w1132c; beside `x_slot`): the
    float slot that holds the n weights, `weights` then empty: each split's are
    gathered there as its rows are."""
    from checks.numerics import identical_mul64

    var weighted = len(weights) > 0 or w_slot >= 0
    var w_all = w_slot  # (the weights' slot, once they have one)
    if k < 1 or k > n:
        raise Error("BisectingKMeans: n_samples=" + String(n) + " should be >= n_clusters=" + String(k))
    var mean: List[Float32]
    var xc: List[Float32]
    var xs_all = -1
    var xc_s = -1
    # IDN_BISECT_DEVICE_CENTER, or a slot handed in (a `fast` fold fit: its X exists only on the device)
    var dev_center = IDN_BISECT_DEVICE_CENTER or x_slot >= 0
    if dev_center:
        # IDN_BISECT_DEVICE_CENTER: X up once, the means and the centered
        # matrix on the device; `xc` is a one-word placeholder (kmeans_rows
        # fits the gathered slot and only keeps its `x` alive)
        xs_all = x_slot if x_slot >= 0 else ops.put(x)
        if weighted and w_all < 0:
            w_all = ops.put(weights)
        var mean_s = ops.zeros(d)
        xc_s = ops.alloc(n * d)
        ops.center_cols(xs_all, n, d, mean_s, xc_s)
        mean = ops.get(mean_s, d)
        xc = List[Float32](length=1, fill=Float32(0))
    else:
        # the column means: one ascending Float64 chain per column, the chains
        # advanced row by row (lane/neural-pass108: one pass over the rows in
        # memory order, not d strided passes; each chain's adds are unchanged)
        var acc = List[Float64](length=d, fill=Float64(0))
        for r in range(n):
            var row = r * d
            for f in range(d):
                acc[f] = acc[f] + Float64(x[row + f])
        mean = List[Float32](capacity=d)
        for f in range(d):
            mean.append(Float32(acc[f] / Float64(n)))
        xc = List[Float32](length=n * d, fill=Float32(0))
        for r in range(n):
            var row = r * d
            for f in range(d):
                xc[row + f] = ftz(ftz(x[row + f]) - ftz(mean[f]))
    var rng = SplitMix64(seed)
    var all_rows = List[Int](capacity=n)
    for r in range(n):
        all_rows.append(r)
    # the root's center is the data's mean, uncentered as every node's (with n_clusters=1 the root is the one leaf, and
    # its center is cluster_centers_)
    var root_center = List[Float32](capacity=d)
    for f in range(d):
        root_center.append(ftz(mean[f]))
    _ = tree.add(root_center, Float64(0), all_rows^)
    var kinit = INIT_RANDOM if init == INIT_RANDOM else INIT_KMEANS_PLUS_PLUS
    # TOMBSTONE: MOJOLEARN_C39_RETAIN_STATE (unmeasured opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-14-cluster (non-owner; owner expdel2-05-base); code recoverable at 867d82964a.
    # Restore: git apply experiments/removed/MOJOLEARN_C39_RETAIN_STATE.expdel2-14-cluster.patch; record in docs/TOMBSTONES.md.
    for _split in range(k - 1):
        var leaves = tree.leaves()
        var pick = leaves[0]
        for t in range(1, len(leaves)):
            if tree.score[leaves[t]] > tree.score[pick]:
                pick = leaves[t]
        var rows = tree.rows[pick].copy()
        var m = len(rows)
        if m < 2:
            raise Error("BisectingKMeans: a cluster of " + String(m) + " sample cannot be bisected")
        var sub_w = List[Float32]()
        var sub_ws = -1  # (the split's weights in a slot: `dev_center`)
        var best_c = List[Float32]()
        var best_l = List[Int32]()
        var best_inertia = Float64(0)
        var sub_s: Int
        if weighted and dev_center:
            # the rows and their weights gathered from the resident slots, and fitted there (lane w1132c: every split read
            # its m x d rows home and sent them, and m weights, up again; the same fit of the same words)
            var widx = List[Int32](capacity=m)
            for r in rows:
                widx.append(Int32(r))
            var widx_s = ops.put_i(widx)
            sub_s = ops.empty(m * d)
            ops.gather_rows(xc_s, d, widx_s, m, sub_s)
            sub_ws = ops.empty(m)
            ops.gather_rows(w_all, 1, widx_s, m, sub_ws)
            for it in range(n_init):
                var c = List[Float32]()
                var l = List[Int32]()
                var inertia = ops.kmeans_slot(sub_s, m, d, 2, max_iter, tol, rng.next() >> 1, 1, kinit, c, l, sub_ws)
                if it == 0 or inertia < best_inertia * (1 - 1e-6):
                    best_inertia = inertia
                    best_c = c^
                    best_l = l^
        elif weighted:
            for r in rows:
                sub_w.append(weights[r])
            var sub = gather_rows(xc, d, rows)
            for it in range(n_init):
                var c = List[Float32]()
                var l = List[Int32]()
                var inertia = ops.kmeans(sub, m, d, 2, max_iter, tol, rng.next() >> 1, 1, kinit, c, l, sub_w)
                if it == 0 or inertia < best_inertia * (1 - 1e-6):
                    best_inertia = inertia
                    best_c = c^
                    best_l = l^
            sub_s = ops.put(sub)
        else:
            # the cluster's rows gathered on the device from the one upload
            # of the centered data (lane/neural-pass108: a host gather and two
            # uploads per split were 6 s of a 13 s istella 1M x 220 fit)
            if xc_s < 0:
                xc_s = ops.put(xc)
            var idx = List[Int32](capacity=m)
            for r in rows:
                idx.append(Int32(r))
            var idx_s = ops.put_i(idx)
            sub_s = ops.empty(m * d)
            ops.gather_rows(xc_s, d, idx_s, m, sub_s)
            for it in range(n_init):
                var c = List[Float32]()
                var l = List[Int32]()
                var inertia = ops.kmeans_rows(sub_s, xc, rows, d, 2, max_iter, tol, rng.next() >> 1, 1, kinit, c, l)
                if it == 0 or inertia < best_inertia * (1 - 1e-6):
                    best_inertia = inertia
                    best_c = c^
                    best_l = l^
        if history != 0:
            # store_history: this bisection's row, once per split (both columns run this one driver)
            history_at(history)[].add(best_inertia, tree.score[pick], Float64(m))
        # per-child scores and rows
        var sc = List[Float64](length=2, fill=Float64(0))
        var child_rows = List[List[Int]]()
        child_rows.append(List[Int]())
        child_rows.append(List[Int]())
        comptime if IDN_BISECT_DEVICE_SCORES:
            for t in range(m):
                var j = Int(best_l[t])
                child_rows[j].append(rows[t])
                if largest_cluster:
                    sc[j] = sc[j] + 1
            if not largest_cluster:
                # each child's inertia folded where the rows are: the row's
                # distance to its own center (0 for the other child's rows),
                # the float-float fold, two 2-float reads in one wait
                var cs = ops.put(best_c)
                var lab_s = ops.put_i(best_l)
                var dsel = ops.alloc(m)
                var ws_s = sub_ws
                if weighted and ws_s < 0:
                    ws_s = ops.put(sub_w)
                var e0 = ops.zeros(2)
                var e1 = ops.zeros(2)
                ops.dist_sel(sub_s, m, cs, d, lab_s, 0, dsel)
                ops.fold_into(dsel, ws_s, -1, m, FM_PROD if weighted else FM_VAL, e0)
                ops.dist_sel(sub_s, m, cs, d, lab_s, 1, dsel)
                ops.fold_into(dsel, ws_s, -1, m, FM_PROD if weighted else FM_VAL, e1)
                var ee = ops.gets([e0, e1], [2, 2])
                sc[0] = Float64(ee[0][0]) + Float64(ee[0][1])
                sc[1] = Float64(ee[1][0]) + Float64(ee[1][1])
                ops.shrink(dsel)
        else:
            var cs = ops.put(best_c)
            var ds = ops.zeros(m * 2)
            ops.sqdist(sub_s, m, cs, 2, d, ds)
            var dd = ops.get(ds, m * 2)
            if weighted and sub_ws >= 0:
                sub_w = ops.get(sub_ws, m)
            for t in range(m):
                var j = Int(best_l[t])
                child_rows[j].append(rows[t])
                if largest_cluster:
                    sc[j] = sc[j] + 1
                elif weighted:
                    sc[j] = sc[j] + identical_mul64(Float64(sub_w[t]), Float64(dd[t * 2 + j]))
                else:
                    sc[j] = sc[j] + Float64(dd[t * 2 + j])
        var ids = List[Int]()
        for j in range(2):
            var cen = List[Float32](capacity=d)
            for f in range(d):
                cen.append(ftz(ftz(best_c[j * d + f]) + ftz(mean[f])))
            ids.append(tree.add(cen, sc[j], child_rows[j].copy()))
        ops.shrink(sub_s)
        if sub_ws >= 0:
            ops.shrink(sub_ws)
        tree.left[pick] = ids[0]
        tree.right[pick] = ids[1]
        tree.rows[pick] = List[Int]()
    var leaves = tree.leaves()
    labels = List[Int32](length=n, fill=Int32(-1))
    centers = List[Float32](capacity=k * d)
    for i in range(len(leaves)):
        var t = leaves[i]
        tree.label[t] = i
        for r in tree.rows[t]:
            labels[r] = Int32(i)
        for f in range(d):
            centers.append(tree.centers[t * d + f])
    # inertia against the (uncentered) leaf centers, one Float64 chain
    var xs: Int
    if xs_all >= 0:
        xs = xs_all
    else:
        xs = ops.put(x)
    var cs = ops.put(centers)
    var inertia = Float64(0)
    comptime if IDN_BISECT_DEVICE_SCORES:
        # each row against its own leaf center only (n distances, not
        # n x k), folded on the device: one 2-float read
        var lab_all = ops.put_i(labels)
        ops.leave_i(lab_all, n)  # (the tree's own labels, which this scoring reads: no upload of their own)
        var dn = ops.alloc(n)
        ops.dist_sel(xs, n, cs, d, lab_all, -1, dn)
        if weighted:
            if w_all < 0:
                w_all = ops.put(weights)
            inertia = ops.sum_ff(dn, w_all, -1, n, FM_PROD)
        else:
            inertia = ops.sum_ff(dn, -1, -1, n, FM_VAL)
    else:
        var ds = ops.zeros(n * k)
        ops.sqdist(xs, n, cs, k, d, ds)
        var dd = ops.get(ds, n * k)
        var each = ops.get(w_all, n) if weighted and w_all >= 0 else weights.copy()
        for r in range(n):
            if weighted:
                inertia = inertia + identical_mul64(Float64(each[r]), Float64(dd[r * k + Int(labels[r])]))
            else:
                inertia = inertia + Float64(dd[r * k + Int(labels[r])])
    return inertia


def bisect_predict[O: ClusterOps](
    mut ops: O, x: List[Float32], n: Int, d: Int, tree_centers: List[Float32], nodes: List[Int32]
) raises -> List[Int32]:
    var xs = ops.put(x)
    return bisect_predict_slot(ops, xs, n, d, tree_centers, nodes)


def bisect_predict_slot[O: ClusterOps](
    mut ops: O, xs: Int, n: Int, d: Int, tree_centers: List[Float32], nodes: List[Int32], labels_word: Int = 0
) raises -> List[Int32]:
    """`bisect_predict` over rows already in float slot `xs` (the device
    tree predict uploads them straight from the caller's words). `labels_word`
    (lane w1132b): a hand-off slot's negative word: the labels go there on the
    device, as int32 words, and the list is empty."""
    var cs = ops.put(tree_centers)
    var ns = ops.put_i(nodes)
    var ls = ops.zeros_i(n)
    ops.descend(xs, n, d, cs, ns, ls)
    if labels_word < 0:
        ops.emit_i(ls, n, labels_word)  # waits
        return List[Int32]()
    return ops.get_i(ls, n)

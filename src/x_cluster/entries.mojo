# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CLUSTER LANE'S ENTRY POINTS, generic over the column (lane/algos-cluster).

Both bindings (`bindings/_mojolearn_x_cluster.mojo`, `..._host.mojo`) read
their Python arguments, call ONE of these with their own `ClusterOps`, and
hand the `ClusterOut` back. The integer and float parameter lists are
documented per entry and mirrored in `python/mojolearn/_x_cluster_impl.py`."""
from x_cluster.affinity import affinity_fit
from core.member_schema_text import schema_float_fixed
from x_cluster.agglo import agglo_tree, nearest_graph_tree, pair_metric_tree
from x_cluster.bgmm import BgmmPriors, BgmmState, bgmm_fit, bgmm_score
from x_cluster.bisect import BisectTree, bisect_fit, bisect_predict
from x_cluster.common import distances_to, nearest_all
from x_cluster.meanshift import meanshift_fit
from neighbors.impl.distance.detail.distance_cells import PD_HAMMING
from x_cluster.bodies import SplitMix64, LINK_SINGLE, METRIC_MATCHING, METRIC_PAIR, metric_pair_walked
from x_cluster.minibatch import MiniBatchParams, minibatch_fit, minibatch_partial
from x_cluster.ops import ClusterOps
from x_cluster.optics import optics_dbscan_ops, optics_graph, optics_xi_ops
from x_cluster.out import ClusterOut
from cluster.plus_plus_cells import FM_PROD, FM_VAL
from checks.numerics import portable_log64
from x_cluster.tree_cut import tree_labels
from x_cluster.spectral_assign import ASSIGN_CLUSTER_QR, ASSIGN_DISCRETIZE


def nearest_entry[O: ClusterOps](mut ops: O, x: List[Float32], c: List[Float32], ip: List[Int]) raises -> ClusterOut:
    """ip = [n, k, d]. i = [labels], f = [squared distance to the nearest].
    ip[3] = 1 (lane apple-fast-py2mojo-cluster: `score` summed them in
    Python): s = [the float-float fold of the distances]; ip[4] (lane w1347, optional; 0: none): the address of the
    score's n float32 sample weights, each distance multiplied by its row's (exact products), as the fits' inertia."""
    var n = ip[0]
    var k = ip[1]
    var d = ip[2]
    var xs = ops.put(x)
    var labels = List[Int32]()
    var dist = List[Float32]()
    var out = ClusterOut()
    if len(ip) > 3 and ip[3] != 0:
        var cs = ops.put(c)
        var ls = ops.zeros_i(n)
        var ds = ops.zeros(n)
        ops.nearest(xs, n, cs, k, d, ls, ds)
        var ws = ops.lend(ip[4], n, False) if len(ip) > 4 and ip[4] != 0 else -1
        out.s.append(ops.sum_ff(ds, ws, -1, n, FM_PROD if ws >= 0 else FM_VAL))
        ops.get_if(ls, n, ds, n, labels, dist)
    else:
        nearest_all(ops, xs, n, c, k, d, labels, dist)
    out.i.append(labels^)
    out.f.append(dist^)
    return out^


def distances_entry[O: ClusterOps](mut ops: O, x: List[Float32], c: List[Float32], ip: List[Int]) raises -> ClusterOut:
    """ip = [n, k, d]. f = [n x k euclidean distances]."""
    var n = ip[0]
    var k = ip[1]
    var d = ip[2]
    var xs = ops.put(x)
    var out = ClusterOut()
    out.f.append(distances_to(ops, xs, n, c, k, d))
    return out^


def _mb_weights_slot[O: ClusterOps](mut ops: O, address: Int, block: List[Float32], head: Int, n: Int) raises -> Int:
    """The float slot of a MiniBatchKMeans request's n sample weights: the host words at `address`, or, when it is 0,
    those after the first `head` words of the auxiliary block."""
    if address != 0:
        return ops.lend(address, n, False)
    if len(block) < head + n:
        raise Error("x_cluster: a MiniBatchKMeans request's sample_weight words end early")
    var words = List[Float32](capacity=n)
    words.extend(Span(block)[head : head + n])
    return ops.put(words)


def minibatch_entry[O: ClusterOps](
    mut ops: O, x: List[Float32], init: List[Float32], ip: List[Int], fp: List[Float64]
) raises -> ClusterOut:
    """ip = [n, d, k, max_iter, batch_size, max_no_improvement (-1 None),
    init_size (0 default), n_init, has_init, seed, init_random (optional),
    has_weights (optional), scan (optional), history (optional: store_history's FitHistory address, lane
    w530-t11b), compute_labels (optional: 1), the sample weights' host address (optional; 0: in `init`)]; fp = [tol,
    reassignment_ratio]; `init` is the
    init array (k x d) when has_init, then the n sample weights when
    has_weights and no address is given. X and the weights are put in slots
    of the column once. f = [centers, counts], i = [labels],
    s = [inertia, n_steps, n_iter]."""
    var n = ip[0]
    var d = ip[1]
    var p = MiniBatchParams(
        k=ip[2], max_iter=ip[3], batch_size=ip[4], tol=fp[0], max_no_improvement=ip[5],
        init_size=ip[6], n_init=ip[7], reassignment_ratio=fp[1], seed=UInt64(ip[9]),
        has_init=ip[8] != 0, init_random=len(ip) > 10 and ip[10] != 0,
        history=ip[13] if len(ip) > 13 else 0, labels=len(ip) <= 14 or ip[14] != 0,
    )
    var k = ip[2]
    var has_w = len(ip) > 11 and ip[11] != 0
    var n_c = k * d if ip[8] != 0 else 0
    var centers = List[Float32](capacity=n_c)
    for t in range(n_c):
        centers.append(init[t])
    var xs = ops.put(x)
    var ws = -1
    if has_w:
        ws = _mb_weights_slot(ops, ip[15] if len(ip) > 15 else 0, init, n_c, n)
    var labels = List[Int32]()
    var counts = List[Float32]()
    var r = minibatch_fit(ops, xs, n, d, p, centers, labels, counts, ws)
    var out = ClusterOut()
    out.f.append(centers^)
    out.f.append(counts^)
    out.i.append(labels^)
    out.s.append(r.inertia)
    out.s.append(Float64(r.n_steps))
    out.s.append(Float64(r.n_iter))
    # the fit loop's nanoseconds (lane ab-loop-mode; iterations = n_steps)
    out.s.append(Float64(r.loop_ns))
    return out^


def bisect_entry[O: ClusterOps](
    mut ops: O, x: List[Float32], w: List[Float32], ip: List[Int], fp: List[Float64], x_slot: Int = -1, w_slot: Int = -1
) raises -> ClusterOut:
    """ip = [n, d, k, n_init, init (0 k-means++, 1 random), max_iter, seed,
    largest_cluster, history (optional: store_history's FitHistory address, lane w530-t11b)]; fp = [tol]; `w` the
    sample weights (empty: unit). f = [centers, tree_centers], i = [labels,
    nodes (left, right, label) per node], s = [inertia]. `x_slot`: X already
    in a float slot of `ops` (`bisect_fit`), `x` then a placeholder; `w_slot`:
    the weights in another, `w` then empty."""
    var n = ip[0]
    var d = ip[1]
    var tree = BisectTree()
    var labels = List[Int32]()
    var centers = List[Float32]()
    var inertia = bisect_fit(
        ops, x, n, d, ip[2], ip[3], ip[4], ip[5], fp[0], UInt64(ip[6]), ip[7] != 0, tree, labels, centers, w, x_slot,
        ip[8] if len(ip) > 8 else 0, w_slot,
    )
    var nodes = List[Int32]()
    for t in range(len(tree.left)):
        nodes.append(Int32(tree.left[t]))
        nodes.append(Int32(tree.right[t]))
        nodes.append(Int32(tree.label[t]))
    var out = ClusterOut()
    out.f.append(centers^)
    out.f.append(tree.centers.copy())
    out.i.append(labels^)
    out.i.append(nodes^)
    out.s.append(inertia)
    return out^


def bisect_predict_entry[O: ClusterOps](
    mut ops: O, x: List[Float32], tree_centers: List[Float32], ip: List[Int]
) raises -> ClusterOut:
    """ip = [n, d, then the nodes (left, right, label) flattened]. i = [labels]."""
    var nodes = List[Int32]()
    for t in range(2, len(ip)):
        nodes.append(Int32(ip[t]))
    var out = ClusterOut()
    out.i.append(bisect_predict(ops, x, ip[0], ip[1], tree_centers, nodes))
    return out^


def meanshift_entry[O: ClusterOps](
    mut ops: O, x: List[Float32], seeds: List[Float32], ip: List[Int], fp: List[Float64], x_slot: Int = -1
) raises -> ClusterOut:
    """ip = [n, d, n_seeds (0: the rows), cluster_all, max_iter, bin_seeding,
    min_bin_freq] (the last two optional, default off and 1); fp =
    [bandwidth (<= 0: estimated)]. f = [centers], i = [labels],
    s = [bandwidth, n_iter, n_centers]."""
    var n = ip[0]
    var d = ip[1]
    var centers = List[Float32]()
    var labels = List[Int32]()
    var bw = Float32(0)
    var n_iter = 0
    var bin_seeding = len(ip) > 5 and ip[5] != 0
    var min_bin_freq = ip[6] if len(ip) > 6 else 1
    meanshift_fit(
        ops, x, n, d, Float32(fp[0]), seeds, ip[2], ip[3] != 0, ip[4], bin_seeding, min_bin_freq, centers, labels,
        bw, n_iter, x_slot,
    )
    var out = ClusterOut()
    var kc = len(centers) // d
    out.f.append(centers^)
    out.i.append(labels^)
    out.s.append(Float64(bw))
    out.s.append(Float64(n_iter))
    out.s.append(Float64(kc))
    return out^


def _i32(v: List[Int]) -> List[Int32]:
    var out = List[Int32](capacity=len(v))
    for t in v:
        out.append(Int32(t))
    return out^


def optics_entry[O: ClusterOps](
    mut ops: O, x: List[Float32], ip: List[Int], fp: List[Float64], x_slot: Int = -1,
    knn_given: List[Float32] = List[Float32](), knn_slot: Int = -1,
) raises -> ClusterOut:
    """ip = [n, d, min_samples, min_cluster_size, method (0 xi, 1 dbscan),
    predecessor_correction, metric (optional: -1 euclidean by the squared
    distance, 0-4 bodies.pdist_cell, 5 precomputed)]; fp = [max_eps, xi, eps,
    minkowski p (optional)]. f = [core_distances,
    reachability], i = [ordering, predecessor, labels, clusters (start, end)
    flattened]. `knn_given` (lane w749b; the entry's auxiliary block, empty
    for every caller before it): `optics_graph`'s, a tree word's k-NN
    distances."""
    var n = ip[0]
    var d = ip[1]
    var ordering = List[Int]()
    var core = List[Float32]()
    var reach = List[Float32]()
    var pred = List[Int]()
    var metric = ip[6] if len(ip) > 6 else -1
    var pw = Float32(fp[3]) if len(fp) > 3 else Float32(2)
    var slots = List[Int]()
    # (`knn_slot`, lane w997: the same distances in a float slot of `ops`, `optics_graph`'s; -1 for every other caller)
    optics_graph(ops, x, n, d, ip[2], Float32(fp[0]), ordering, core, reach, pred, slots, metric, pw, x_slot,
                 knn_given, knn_slot)
    var labels = List[Int32]()
    var clusters = List[Int32]()
    if ip[4] == 0:
        clusters = optics_xi_ops(ops, slots, n, fp[1], ip[2], ip[3], ip[5] != 0, labels)
    else:
        labels = optics_dbscan_ops(ops, ordering, reach, core, Float32(fp[2]))
    var out = ClusterOut()
    out.f.append(core^)
    out.f.append(reach^)
    out.i.append(_i32(ordering))
    out.i.append(_i32(pred))
    out.i.append(labels^)
    out.i.append(clusters^)
    return out^


def affinity_entry[O: ClusterOps](
    mut ops: O, x: List[Float32], pref: List[Float32], ip: List[Int], fp: List[Float64], x_slot: Int = -1
) raises -> ClusterOut:
    """ip = [n, d, precomputed, pref_mode (0 median, 1 scalar, 2 array),
    max_iter, convergence_iter, seed, optional: the hand-off word (< 0) the
    affinity matrix stays in, f[0] then empty]; fp = [damping, preference scalar].
    i = [cluster_centers_indices, labels], f = [affinity_matrix, the final
    diagonals of A then R, the exemplar rows (none when precomputed)],
    s = [n_iter]."""
    var centers = List[Int32]()
    var labels = List[Int32]()
    var n_iter = 0
    var aff = List[Float32]()
    var ar_diag = List[Float32]()
    affinity_fit(
        ops, x, ip[0], ip[1], ip[2] != 0, ip[3], Float32(fp[1]), pref, Float32(fp[0]), ip[4], ip[5],
        UInt64(ip[6]), centers, labels, n_iter, aff, ar_diag, x_slot, ip[7] if len(ip) > 7 else 0,
    )
    # f[2]: the exemplar rows of x (cluster_centers_) unless precomputed, a
    # row copy per exemplar (lane pyglue-numeric: a Python gather)
    var d = ip[1]
    var rows = List[Float32]()
    if ip[2] == 0 and x_slot >= 0:
        # THE FOLD X WORD (lane vdf-scope-cluster6): the exemplar rows gathered on the device from X's slot,
        # only exemplars x d words come back (the same words as the host row copy below).
        var m = len(centers)
        if m > 0:
            var idx = ops.put_i(centers)
            var dst = ops.alloc(m * d)
            ops.gather_rows(x_slot, d, idx, m, dst)
            rows = ops.get(dst, m * d)
    elif ip[2] == 0:
        rows = List[Float32](capacity=len(centers) * d)
        for c in centers:
            var r = Int(c)
            for f in range(d):
                rows.append(x[r * d + f])
    var out = ClusterOut()
    out.i.append(centers^)
    out.i.append(labels^)
    out.f.append(aff^)
    out.f.append(ar_diag^)
    out.f.append(rows^)
    out.s.append(Float64(n_iter))
    return out^


def _f32_of(v: List[Float64]) -> List[Float32]:
    var out = List[Float32](capacity=len(v))
    for t in v:
        out.append(Float32(t))
    return out^


def _by_cov_type(full: List[Float64], kc: Int, d: Int, ct: Int) -> List[Float32]:
    """`full` (kc x d x d) in the covariance type's shape: 0 full as it is,
    1 tied the first d x d, 2 diag the diagonals (kc x d), 3 spherical each
    component's [0, 0] (kc). Fewer words than kc x d x d: as it is."""
    var out = List[Float32]()
    if len(full) < kc * d * d or ct == 0:
        for t in range(len(full)):
            out.append(Float32(full[t]))
    elif ct == 1:
        for t in range(d * d):
            out.append(Float32(full[t]))
    elif ct == 2:
        for c in range(kc):
            for r in range(d):
                out.append(Float32(full[c * d * d + r * d + r]))
    else:
        for c in range(kc):
            out.append(Float32(full[c * d * d]))
    return out^


def bgmm_entry[O: ClusterOps](
    mut ops: O, x: List[Float32], a: List[Float32], ip: List[Int], fp: List[Float64], x_slot: Int = -1
) raises -> ClusterOut:
    """ip = [n, d, n_components, dirichlet_process, max_iter, n_init,
    init (0 kmeans, 1 random, 2 k-means++, 3 random_from_data), seed,
    has_mean_prior, has_covariance_prior, covariance_type (optional: 0 full,
    1 tied, 2 diag, 3 spherical; the covariance prior always as a full d x d),
    warm, plain (1: the EM GaussianMixture), has_weights_init, has_means_init,
    has_precisions_init (full d x d per component)];
    fp =
    [weight_concentration_prior (< 0 None), mean_precision_prior (< 0 None),
    degrees_of_freedom_prior (< 0 None), reg_covar, tol]; a = the mean prior
    (d) then the covariance prior (d x d), each when given.
    f = [weights, means, covariances, precisions_cholesky, wc0, wc1,
    mean_precision, degrees_of_freedom, constants, mean_prior,
    covariance_prior], i = [labels], s = [lower_bound, n_iter, converged,
    wcp, mpp, dofp, then (w520-s2-audit) the n_iter per-iteration lower bounds of the best init (lower_bounds_)]."""
    var n = ip[0]
    var d = ip[1]
    var kc = ip[2]
    # the caller's priors; the defaults (X's mean, np.cov(X.T), its mean
    # variance times I when spherical) are the device's (`bgmm_fit`)
    var off = 0
    var mean_prior = List[Float64]()
    if ip[8] != 0:
        for f in range(d):
            mean_prior.append(Float64(a[f]))
        off = d
    var cov_prior = List[Float64]()
    # the words of the covariance prior in `a` (fam2-cluster: ip[9] == 2 is
    # the diag prior's d values, 3 the spherical prior's one, expanded to
    # the full d x d here and no longer in the Python glue)
    var cpl = 0
    if ip[9] == 2:
        cpl = d
        for r in range(d):
            for c in range(d):
                cov_prior.append(Float64(a[off + r]) if r == c else Float64(0))
    elif ip[9] == 3:
        cpl = 1
        for r in range(d):
            for c in range(d):
                cov_prior.append(Float64(a[off]) if r == c else Float64(0))
    elif ip[9] != 0:
        cpl = d * d
        for t in range(d * d):
            cov_prior.append(Float64(a[off + t]))
    var cov_type = ip[10] if len(ip) > 10 else 0
    var wcp = fp[0] if fp[0] >= 0 else 1.0 / Float64(kc)
    var mpp = fp[1] if fp[1] >= 0 else 1.0
    var dofp = fp[2] if fp[2] >= 0 else Float64(d)
    if dofp <= Float64(d) - 1.0:
        # scikit-learn's text: "... greater than %d, but got %.3f." (sklearn/mixture/_bayesian_mixture.py); the
        # float through core's exact '%.3f' (lane CFIX-2: String(Float64) printed Mojo's own digits)
        raise Error("The parameter 'degrees_of_freedom_prior' should be greater than " + String(d - 1) + ", but got " + schema_float_fixed(dofp, 3) + ".")
    var plain = len(ip) > 12 and ip[12] != 0
    var pr = BgmmPriors(kc, d, ip[3] != 0, wcp, mpp, mean_prior.copy(), dofp, cov_prior.copy(), cov_type, not plain)
    var best = BgmmState()
    var warm = len(ip) > 11 and ip[11] != 0
    var warm_lb = Float64(0)
    if warm:
        # the previous fit's state after the priors in `a`: nk, wc0, wc1,
        # mean_precision (k each), means (k x d), dof (k), cov and pchol
        # (k x d x d, full), then the lower bound (fp[5])
        var o = (d if ip[8] != 0 else 0) + cpl
        for t in range(kc):
            best.nk.append(Float64(a[o + t]))
            best.wc0.append(Float64(a[o + kc + t]))
            best.wc1.append(Float64(a[o + 2 * kc + t]))
            best.mean_prec.append(Float64(a[o + 3 * kc + t]))
        o += 4 * kc
        for t in range(kc * d):
            best.means.append(Float64(a[o + t]))
        o += kc * d
        for t in range(kc):
            best.dof.append(Float64(a[o + t]))
        o += kc
        for t in range(kc * d * d):
            best.cov.append(Float64(a[o + t]))
        o += kc * d * d
        for t in range(kc * d * d):
            best.pchol.append(Float64(a[o + t]))
        warm_lb = fp[5]
    # GaussianMixture's weights_init, means_init, precisions_init (full
    # d x d per component), after the priors and any warm state
    var o2 = (d if ip[8] != 0 else 0) + cpl
    if warm:
        o2 += 4 * kc + kc * d + kc + 2 * kc * d * d
    var w_init = List[Float64]()
    var m_init = List[Float64]()
    var p_init = List[Float64]()
    if len(ip) > 13 and ip[13] != 0:
        for t in range(kc):
            w_init.append(Float64(a[o2 + t]))
        o2 += kc
    if len(ip) > 14 and ip[14] != 0:
        for t in range(kc * d):
            m_init.append(Float64(a[o2 + t]))
        o2 += kc * d
    if len(ip) > 15 and ip[15] != 0:
        # fam2-cluster: ip[15] == 2 is the tied precision (one d x d), 3 the
        # diag precisions (k x d), 4 the spherical ones (k), expanded to the
        # full d x d per component here and no longer in the Python glue
        var pm = ip[15]
        for c in range(kc):
            for r in range(d):
                for q in range(d):
                    if pm == 2:
                        p_init.append(Float64(a[o2 + r * d + q]))
                    elif pm == 3:
                        p_init.append(Float64(a[o2 + c * d + r]) if r == q else Float64(0))
                    elif pm == 4:
                        p_init.append(Float64(a[o2 + c]) if r == q else Float64(0))
                    else:
                        p_init.append(Float64(a[o2 + c * d * d + r * d + q]))
    var labels = List[Int32]()
    var r = bgmm_fit(
        ops, x, n, d, pr, Float32(fp[3]), fp[4], ip[4], ip[5], ip[6], UInt64(ip[7]), best, labels, warm, warm_lb,
        w_init, m_init, p_init, x_slot,
    )
    var out = ClusterOut()
    out.f.append(_f32_of(best.weights))
    out.f.append(_f32_of(best.means))
    out.f.append(_f32_of(best.cov))
    out.f.append(_f32_of(best.pchol))
    out.f.append(_f32_of(best.wc0))
    out.f.append(_f32_of(best.wc1))
    out.f.append(_f32_of(best.mean_prec))
    out.f.append(_f32_of(best.dof))
    out.f.append(best.consts.copy())
    out.f.append(_f32_of(best.mean_prior))
    out.f.append(_f32_of(best.cov_prior))
    out.f.append(_f32_of(best.nk))
    # f[12]: log_det_chol_, sum_j log(pchol[c, j, j]) per component (the
    # portable log, ascending j; lane pyglue-numeric: a Python loop over
    # the components and features)
    var ld = List[Float32](capacity=kc)
    for c in range(kc):
        var acc = Float64(0)
        for j in range(d):
            acc += portable_log64(best.pchol[c * d * d + j * d + j])
        ld.append(Float32(acc))
    out.f.append(ld^)
    # f[13], f[14], f[15] (fam2-cluster): the covariances, the precision
    # factors and the covariance prior in the covariance type's own shape
    # (the Python glue picked the diagonals out of the full matrices)
    out.f.append(_by_cov_type(best.cov, kc, d, cov_type))
    out.f.append(_by_cov_type(best.pchol, kc, d, cov_type))
    out.f.append(_by_cov_type(best.cov_prior, 1, d, cov_type))
    out.i.append(labels^)
    out.s.append(r.lower_bound)
    out.s.append(Float64(r.n_iter))
    out.s.append(Float64(1) if r.converged else Float64(0))
    out.s.append(wcp)
    out.s.append(mpp)
    out.s.append(dofp)
    for t in range(len(r.lower_bounds)):  # small-loop(the iterations run: lower_bounds_ after the six scalars)
        out.s.append(r.lower_bounds[t])
    return out^


def bgmm_score_entry[O: ClusterOps](
    mut ops: O, x: List[Float32], a: List[Float32], ip: List[Int], x_slot: Int = -1
) raises -> ClusterOut:
    """ip = [n, d, n_components]; a = means (k x d), precisions_cholesky
    (k x d x d), constants (k). f = [log_resp (n x k), log_prob_norm (n)];
    i = [labels (n), each row's first largest log responsibility].
    ip[3] (optional, lane apple-fast-py2mojo-cluster): bit 0 adds f[2] =
    predict_proba (the pinned exp of log_resp), bit 1 adds s = [the
    float-float fold of log_prob_norm]. ip[4] (optional, without bit 1): a
    hand-off slot's negative word, which takes predict_proba (bit 0),
    log_prob_norm (bit 2) or the labels (neither) on the device; every
    answered block is then empty."""
    var n = ip[0]
    var d = ip[1]
    var kc = ip[2]
    var means = List[Float32](capacity=kc * d)
    var pchol = List[Float32](capacity=kc * d * d)
    var c = List[Float32](capacity=kc)
    for t in range(kc * d):
        means.append(a[t])
    for t in range(kc * d * d):
        pchol.append(a[kc * d + t])
    for t in range(kc):
        c.append(a[kc * d + kc * d * d + t])
    var lr = List[Float32]()
    var lpn = List[Float32]()
    var labels = List[Int32]()
    var flags = ip[3] if len(ip) > 3 else 0
    var proba = List[Float32]()
    var total = Float64(0)
    bgmm_score(ops, x, n, d, kc, means, pchol, c, lr, lpn, labels, flags, proba, total, x_slot,
               min(ip[4], 0) if len(ip) > 4 and (flags & 2) == 0 else 0)
    var out = ClusterOut()
    out.f.append(lr^)
    out.f.append(lpn^)
    if flags & 1:
        out.f.append(proba^)
    if flags & 2:
        out.s.append(total)
    out.i.append(labels^)
    return out^


def minibatch_partial_entry[O: ClusterOps](
    mut ops: O, x: List[Float32], a: List[Float32], ip: List[Int], fp: List[Float64], x_slot: Int = -1,
    w_slot: Int = -1,
) raises -> ClusterOut:
    """ip = [n, d, k, first, init_mode (0 k-means++, 1 random, 2 array),
    init_size, batch_size_eff, since_reassign, state_hi, state_lo,
    has_weights, the weights' host address (optional; 0: in `a`)]; fp =
    [reassignment_ratio]; a = the centers (k x d) and the
    counts (k) when not first (the init array alone when first with
    init_mode 2), then the n weights when has_weights and no address is
    given. `x_slot`, `w_slot` >= 0 (audit w1011a): X and the weights are
    those float slots of `ops` already; `x` unread.
    f = [centers, counts], i = [labels], s = [inertia, since_reassign,
    state_hi, state_lo]."""
    var n = ip[0]
    var d = ip[1]
    var k = ip[2]
    var first = ip[3] != 0
    var off = 0
    var centers = List[Float32]()
    var counts = List[Float32]()
    if not first or ip[4] == 2:
        for t in range(k * d):
            centers.append(a[t])
        off = k * d
    if not first:
        for t in range(k):
            counts.append(a[off + t])
        off += k
    var xs = x_slot if x_slot >= 0 else ops.put(x)
    var ws = w_slot
    if ip[10] != 0 and ws < 0:
        ws = _mb_weights_slot(ops, ip[11] if len(ip) > 11 else 0, a, off, n)
    var rng = SplitMix64((UInt64(ip[8]) << 32) | UInt64(ip[9]))
    var since = ip[7]
    var labels = List[Int32]()
    var inertia = minibatch_partial(
        ops, xs, n, d, k, ws, first, ip[4], ip[5], ip[6], fp[0], rng, since, centers, counts, labels
    )
    var out = ClusterOut()
    out.f.append(centers^)
    out.f.append(counts^)
    out.i.append(labels^)
    out.s.append(inertia)
    out.s.append(Float64(since))
    out.s.append(Float64(Int(rng.state >> 32)))
    out.s.append(Float64(Int(rng.state & UInt64(0xFFFFFFFF))))
    return out^


def agglo_entry[O: ClusterOps](
    mut ops: O, x: List[Float32], edges: List[Float32], ip: List[Int], fp: List[Float64], x_slot: Int = -1,
    edges_slot: Int = -1, labels_there: Int = 0
) raises -> ClusterOut:
    """ip = [n, d, linkage (0 ward, 1 complete, 2 average, 3 single), metric
    (-1 euclidean, 0-4 bodies.pdist_cell, 5 precomputed, bodies.METRIC_PAIR
    on: a metric of the public distance functions), n_edges (-1: no
    connectivity), n_merges]; fp = [minkowski p]; `edges` = the n_edges
    (row, col) pairs. i = [children (n_merges x 2)], f = [distances],
    s = [n_connected_components]. `x_slot` >= 0 (lane vdf-scope-cluster8): X
    is that float slot of `ops` already (a fold on the device); `x` unread. `edges_slot` the same of the connectivity's
    words (lane w1090), on a GPU column alone.

    Optional (lane apple-fast-py2mojo-cluster, what `_hierarchy_impl.py`
    computed in Python): ip[6] = edge_mode (0 the pairs above, 1 `edges` is
    the dense n x n connectivity matrix, 2 its COO rows, columns and values
    concatenated, n_edges counting the cells / entries; 3 the graph of each row's n_edges nearest, `edges` empty), ip[7] = cut (-1 none;
    0 a partial tree's roots; >= 1 `_hc_cut` with that n_clusters), ip[8] = 1
    when the cut's n_clusters is the count of distances >= fp[1] plus one.
    With a cut: i += [labels (n)], s += [n_clusters]. `labels_there` below 0
    (lane w1144): the slot the labels are left in instead, `i`'s then empty."""
    var children = List[Int32]()
    var dist = List[Float32]()
    var n_cc = 1
    var edge_mode = ip[6] if len(ip) > 6 else 0
    # lane w702: scikit-learn's walk for the single linkage it runs by its own spanning tree walk: no connectivity
    # graph, and a metric of its DistanceMetric (euclidean -1, the pdist_cell ones but cosine 4; cosine and a
    # precomputed matrix go to SciPy's linkage there, whose lower-id-first order is the loop's)
    var single_walk = ip[2] == LINK_SINGLE and ip[4] < 0 and ip[3] < 4 and ip[5] == ip[0] - 1
    if edge_mode == 3:
        # connectivity='knn' (lane w1289c): ip[4] is the neighbors of a row, and the graph is formed here
        nearest_graph_tree(ops, x, x_slot, ip[0], ip[1], ip[2], METRIC_PAIR + PD_HAMMING if ip[3] == METRIC_MATCHING else ip[3],
                           ip[4], ip[5], children, dist, n_cc)
    elif ip[3] >= METRIC_PAIR:
        if ip[4] >= 0:
            raise Error("ValueError: AgglomerativeClustering: with a connectivity graph the metric must be one of 'cityblock', "
                + "'cosine', 'euclidean', 'l1', 'l2', 'manhattan' or 'precomputed', the distances scikit-learn takes "
                + "between paired rows")
        # 'matching' is SciPy's other name of 'hamming'; scikit-learn's DistanceMetric has no such name, so its single
        # linkage is SciPy's, which orders equal distances otherwise than the walk
        var metric = METRIC_PAIR + PD_HAMMING if ip[3] == METRIC_MATCHING else ip[3]
        pair_metric_tree(ops, x, x_slot, ip[0], ip[1], ip[2], metric, metric_pair_walked(ip[3]), ip[5], children, dist)
    else:
        agglo_tree(
            ops, x, ip[0], ip[1], ip[2], ip[3], Float32(fp[0]), edges, ip[4], ip[5], children, dist, n_cc, edge_mode,
            x_slot, single_walk, -1, -1, edges_slot,
        )
    var out = ClusterOut()
    var cut = ip[7] if len(ip) > 7 else -1
    var labels = List[Int32]()
    var k = 0
    if cut >= 0:
        var use_thr = len(ip) > 8 and ip[8] != 0
        k = tree_labels(ops, children, dist, ip[0], ip[5], cut, fp[1] if use_thr else 0.0, use_thr, labels, labels_there)
    out.i.append(children^)
    out.f.append(dist^)
    out.s.append(Float64(n_cc))
    if cut >= 0:
        out.i.append(labels^)
        out.s.append(Float64(k))
    return out^


def spectral_assign_entry[O: ClusterOps](mut ops: O, x_word: Int, count: Int, ip: List[Int],
                                         labels_there: Int) raises -> ClusterOut:
    """SpectralClustering assign_labels (x_cluster/spectral_assign.mojo): the
    `count` words of the n x k embedding at `x_word`; ip = [n, k, method (0
    discretize, 1 cluster_qr), seed, max_svd_restarts, n_iter_max]. i =
    [labels], s = [n_iter] (0 for cluster_qr). Called by the assignment's own
    column (x_cluster/spectral_assignment_device.mojo, _host.mojo), not by
    `run_entry`. (lane w1144) On a device `x_word` may be a slot's negative word
    and `labels_there` one the labels are left in (i = [an empty list]): no row
    of either visits the host."""
    var n = ip[0]
    var k = ip[1]
    if n < 1 or k < 1 or count != n * k:
        raise Error("x_cluster spectral_assign: the embedding is not n x k")
    var out = ClusterOut()
    if ip[2] == ASSIGN_CLUSTER_QR:
        # lane m3-linalg-and-housekeeping: float-float on the binding's
        # column (the device on the GPU binding), was binary64 on the host
        out.i.append(ops.spectral_cluster_qr(x_word, n, k, labels_there))
        out.s.append(0)
    elif ip[2] == ASSIGN_DISCRETIZE:
        var it = 0
        # lane n9b-device-svd-qr: float-float on the binding's column (the
        # device on the GPU binding), was the binary64 host algorithm
        out.i.append(ops.spectral_discretize(x_word, n, k, UInt64(ip[3]), ip[4], ip[5], it, labels_there))
        out.s.append(Float64(it))
    else:
        raise Error("x_cluster spectral_assign: unknown method " + String(ip[2]))
    return out^


# ---------------------------------------------------------------- dispatcher
comptime ENTRY_NEAREST = 0
comptime ENTRY_DISTANCES = 1
comptime ENTRY_MINIBATCH = 2
comptime ENTRY_BISECT = 3
comptime ENTRY_BISECT_PREDICT = 4
comptime ENTRY_MEANSHIFT = 5
comptime ENTRY_OPTICS = 6
comptime ENTRY_AFFINITY = 7
comptime ENTRY_BGMM = 8
comptime ENTRY_BGMM_SCORE = 9
comptime ENTRY_MINIBATCH_PARTIAL = 10
# 11 and 12: unused (`run_entry`'s notes)


def run_entry[O: ClusterOps](
    mut ops: O, which: Int, x: List[Float32], a: List[Float32], ip: List[Int], fp: List[Float64]
) raises -> ClusterOut:
    """THE ONE CALL both bindings export as `x_cluster_call(which, x_addr,
    x_len, a_addr, a_len, ip, fp)`; `which` names the entry above."""
    if which == ENTRY_NEAREST:
        return nearest_entry(ops, x, a, ip)
    if which == ENTRY_DISTANCES:
        return distances_entry(ops, x, a, ip)
    if which == ENTRY_MINIBATCH:
        return minibatch_entry(ops, x, a, ip, fp)
    if which == ENTRY_BISECT:
        return bisect_entry(ops, x, a, ip, fp)
    if which == ENTRY_BISECT_PREDICT:
        return bisect_predict_entry(ops, x, a, ip)
    if which == ENTRY_MEANSHIFT:
        return meanshift_entry(ops, x, a, ip, fp)
    if which == ENTRY_OPTICS:
        return optics_entry(ops, x, ip, fp, -1, a)  # lane w749b: the auxiliary block is a tree word's k-NN distances
    if which == ENTRY_AFFINITY:
        return affinity_entry(ops, x, a, ip, fp)
    if which == ENTRY_BGMM:
        return bgmm_entry(ops, x, a, ip, fp)
    if which == ENTRY_BGMM_SCORE:
        return bgmm_score_entry(ops, x, a, ip)
    if which == ENTRY_MINIBATCH_PARTIAL:
        return minibatch_partial_entry(ops, x, a, ip, fp)
    # (11, `agglo_entry`, has no branch: no caller named it here. AgglomerativeClustering's provider calls the function
    # itself, hierarchy/cluster_descriptor_impl.mojo, in the density unit; the branch made the cluster unit and, through
    # the spectral assignment, the spectral unit compile the agglomerative trees too. Lane w1083)
    # (12, the spectral assignment, has none either: its own columns call `spectral_assign_entry`. Lane w1144)
    raise Error("x_cluster: unknown entry " + String(which))
# (13 to 17 were the fits' steps as scikit-learn's functions, over host lists; they are x_cluster/cluster_fn.mojo's, over
# slots, since lane w913b)

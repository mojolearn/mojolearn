# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE CLUSTER LANE'S IDENTITY LANES.
#
# Owned by the `cluster` expansion lane. tools/identity_break.py executes this
# file in ITS OWN namespace after every helper and registry exists
# (`_load_lane_fragments`), so a lane here is written exactly like a lane there:
#
#     @lane("cluster-example")
#     def _(ml, X, yc, yr, Xh=None):
#         m = ml.Example().fit(X)
#         return _fit(dict(out=_h(m.transform(X[:256]))), m, lambda e: (e.transform(Xh[:256]),))
#
#     _batch_decl(_rows_calls("transform", sl=slice(0, 256)), "cluster-example")
#
# Rules the loader enforces: spell every lane name literally; add only your
# own lanes (to LANES and the per-lane registries); rebind no existing name;
# prefix your own helpers with `_cluster_`. No imports are needed: np, _h,
# _fit, _rows_calls and the rest are this module's.


@lane("x-cluster-minibatch-kmeans")
def _(ml, X, yc, yr, Xh=None):
    """MiniBatchKMeans (bindings/mojolearn/_expansion_cluster.py): 3000 x 8
    rows, batch 256 so the fit takes many steps, reassignment and the
    early stop reachable."""
    m = ml.MiniBatchKMeans(n_clusters=6, batch_size=256, max_iter=5, random_state=3).fit(X[:3000, :8])
    return _fit(dict(centers=_h(m.cluster_centers_), labels=_h(m.labels_), counts=_h(m.counts_),
                     steps=_h(np.asarray([m.n_steps_, m.n_iter_], dtype=np.int64)),
                     inertia=_h(np.float64(m.inertia_))),
                m, lambda e: (e.predict(Xh[:256, :8]), e.transform(Xh[:256, :8])))


_batch_decl(_rows_calls("predict", "transform", sl=np.s_[:256, :8]), "x-cluster-minibatch-kmeans")


@lane("x-cluster-bisecting-kmeans")
def _(ml, X, yc, yr, Xh=None):
    """BisectingKMeans (bindings/mojolearn/_expansion_cluster.py): 2000 x 6
    rows, five leaves by biggest inertia, two restarts per split; infer is
    the tree descent and the distances to the leaf centers."""
    m = ml.BisectingKMeans(n_clusters=5, n_init=2, random_state=3).fit(X[:2000, :6])
    return _fit(dict(centers=_h(m.cluster_centers_), labels=_h(m.labels_), tree=_h(m.tree_nodes_),
                     inertia=_h(np.float64(m.inertia_))),
                m, lambda e: (e.predict(Xh[:256, :6]), e.transform(Xh[:256, :6])))


_batch_decl(_rows_calls("predict", "transform", sl=np.s_[:256, :6]), "x-cluster-bisecting-kmeans")


@lane("x-cluster-meanshift")
def _(ml, X, yc, yr, Xh=None):
    """MeanShift (bindings/mojolearn/_expansion_cluster.py): 1200 rows of columns 1-3 (two of them subnormal on the denormal fixtures),
    the estimated bandwidth (the device's row order statistic), every row a
    seed, cluster_all off so the -1 arm is reached; infer is predict."""
    m = ml.MeanShift(cluster_all=False).fit(X[:1200, 1:4])
    # the estimated bandwidth of rows whose squared distances are exact only
    # in the features-ascending fold (identity_break._fold_order_rows)
    f = ml.MeanShift().fit(_fold_order_rows())
    return _fit(dict(centers=_h(m.cluster_centers_), labels=_h(m.labels_),
                     bandwidth=_h(np.float64(m.bandwidth_)), n_iter=_h(np.int64(m.n_iter_)),
                     fold_order=_h(np.float64(f.bandwidth_), f.cluster_centers_)),
                m, lambda e: (e.predict(Xh[:256, 1:4]),))


_batch_decl(_rows_calls("predict", sl=np.s_[:256, 1:4]), "x-cluster-meanshift")


@lane("x-cluster-optics")
def _(ml, X, yc, yr, Xh=None):
    """OPTICS (bindings/mojolearn/_expansion_cluster.py): 1500 rows of
    columns 1-4, xi extraction with predecessor correction, then the same
    graph cut by the dbscan extraction at a finite max_eps (the inf branches
    and the eps cut both reached). Transductive: no infer."""
    m = ml.OPTICS(min_samples=8).fit(X[:1500, 1:5])
    parts = dict(order=_h(m.ordering_), core=_h(m.core_distances_), reach=_h(m.reachability_),
                 pred=_h(m.predecessor_), labels=_h(m.labels_), hierarchy=_h(m.cluster_hierarchy_))
    eps = float(np.median(np.asarray(m.core_distances_)))
    m2 = ml.OPTICS(min_samples=8, max_eps=eps * 3, cluster_method="dbscan", eps=eps).fit(X[:1500, 1:5])
    parts.update(dbscan_labels=_h(m2.labels_), dbscan_reach=_h(m2.reachability_))
    return _fit(parts, m, "n/a:transductive (OPTICS has no predict, in the reference and in scikit-learn alike)")


_batch_decl("n/a:transductive (OPTICS labels the fitted rows only)", "x-cluster-optics")


@lane("x-cluster-affinity-propagation")
def _(ml, X, yc, yr, Xh=None):
    """AffinityPropagation (bindings/mojolearn/_expansion_cluster.py): 400
    rows of columns 1-4, the median preference (the device order statistic),
    the seeded tie noise, damping 0.7; infer is predict."""
    m = ml.AffinityPropagation(damping=0.7, random_state=3).fit(X[:400, 1:5])
    return _fit(dict(centers=_h(m.cluster_centers_indices_), labels=_h(m.labels_),
                     affinity=_h(m.affinity_matrix_), n_iter=_h(np.int64(m.n_iter_))),
                m, lambda e: (e.predict(Xh[:256, 1:5]),))


_batch_decl(_rows_calls("predict", sl=np.s_[:256, 1:5]), "x-cluster-affinity-propagation")


@lane("x-cluster-bgmm")
def _(ml, X, yc, yr, Xh=None):
    """BayesianGaussianMixture (bindings/mojolearn/_expansion_cluster.py):
    2000 rows of columns 1-4, five components under the Dirichlet-process
    prior (k-means start, 30 iterations), then a Dirichlet-distribution fit
    from the random start; infer is score_samples, predict and
    predict_proba."""
    m = ml.BayesianGaussianMixture(n_components=5, max_iter=30, random_state=3).fit(X[:2000, 1:5])
    m2 = ml.BayesianGaussianMixture(n_components=3, max_iter=15, init_params="random", random_state=3,
                                    weight_concentration_prior_type="dirichlet_distribution").fit(X[:2000, 1:5])
    return _fit(dict(weights=_h(m.weights_), means=_h(m.means_), cov=_h(m.covariances_),
                     pchol=_h(m.precisions_cholesky_), dof=_h(m.degrees_of_freedom_),
                     lb=_h(np.float64(m.lower_bound_)), n_iter=_h(np.int64(m.n_iter_)),
                     labels=_h(m.predict(X[:2000, 1:5])),
                     dd_weights=_h(m2.weights_), dd_means=_h(m2.means_), dd_lb=_h(np.float64(m2.lower_bound_))),
                m, lambda e: (e.score_samples(Xh[:256, 1:5]), e.predict(Xh[:256, 1:5]), e.predict_proba(Xh[:256, 1:5])))


_batch_decl(_rows_calls("score_samples", "predict", "predict_proba", sl=np.s_[:256, 1:5]), "x-cluster-bgmm")


def _cluster_weights(X, n):
    """Positive sample weights from a column the lanes do not cluster on."""
    return (np.abs(X[:n, 7]).astype(np.float32) + np.float32(0.25)).astype(np.float32)


@lane("x-cluster-minibatch-options")
def _(ml, X, yc, yr, Xh=None):
    """MiniBatchKMeans options (option parity): init='random' (weighted draw
    of distinct init rows, n_init 3 by 'auto') and sample_weight (the batch
    draw, the potentials and the inertia weighted)."""
    w = _cluster_weights(X, 3000)
    m = ml.MiniBatchKMeans(n_clusters=6, init="random", batch_size=256, max_iter=4, random_state=5).fit(
        X[:3000, :8], sample_weight=w)
    m2 = ml.MiniBatchKMeans(n_clusters=5, batch_size=200, max_iter=3, random_state=6).fit(X[:3000, :8], sample_weight=w)
    return _fit(dict(centers=_h(m.cluster_centers_), labels=_h(m.labels_), inertia=_h(np.float64(m.inertia_)),
                     pp_centers=_h(m2.cluster_centers_), pp_inertia=_h(np.float64(m2.inertia_))),
                m, lambda e: (e.predict(Xh[:256, :8]),))


_batch_decl(_rows_calls("predict", sl=np.s_[:256, :8]), "x-cluster-minibatch-options")


@lane("x-cluster-bisecting-options")
def _(ml, X, yc, yr, Xh=None):
    """BisectingKMeans options: sample_weight through the weighted 2-means and
    scores, and bisecting_strategy='largest_cluster' with init='k-means++'."""
    w = _cluster_weights(X, 2000)
    m = ml.BisectingKMeans(n_clusters=5, random_state=4).fit(X[:2000, :6], sample_weight=w)
    m2 = ml.BisectingKMeans(n_clusters=4, init="k-means++", bisecting_strategy="largest_cluster",
                            random_state=4).fit(X[:2000, :6])
    return _fit(dict(centers=_h(m.cluster_centers_), labels=_h(m.labels_), inertia=_h(np.float64(m.inertia_)),
                     lc_centers=_h(m2.cluster_centers_), lc_labels=_h(m2.labels_)),
                m, lambda e: (e.predict(Xh[:256, :6]),))


_batch_decl(_rows_calls("predict", sl=np.s_[:256, :6]), "x-cluster-bisecting-options")


@lane("x-cluster-meanshift-binned")
def _(ml, X, yc, yr, Xh=None):
    """MeanShift(bin_seeding=True, min_bin_freq=3): the half-to-even binning
    at the bandwidth and the frequency cut, then the device seed loop."""
    m = ml.MeanShift(bin_seeding=True, min_bin_freq=3, bandwidth=0.9).fit(X[:1500, 1:4])
    return _fit(dict(centers=_h(m.cluster_centers_), labels=_h(m.labels_), n_iter=_h(np.int64(m.n_iter_))),
                m, lambda e: (e.predict(Xh[:256, 1:4]),))


_batch_decl(_rows_calls("predict", sl=np.s_[:256, 1:4]), "x-cluster-meanshift-binned")


@lane("x-cluster-optics-metrics")
def _(ml, X, yc, yr, Xh=None):
    """OPTICS under every non-euclidean metric it carries (manhattan,
    chebyshev, minkowski p=3, cosine) and a precomputed matrix."""
    Z = X[:600, 1:5]
    parts = {}
    for name, kw in (("l1", dict(metric="manhattan")), ("linf", dict(metric="chebyshev")),
                     ("p3", dict(metric="minkowski", p=3)), ("cos", dict(metric="cosine"))):
        m = ml.OPTICS(min_samples=6, **kw).fit(Z)
        parts[name + "_order"] = _h(m.ordering_)
        parts[name + "_reach"] = _h(m.reachability_)
        parts[name + "_labels"] = _h(m.labels_)
    D = np.abs(Z[:, None, 0] - Z[None, :, 0]).astype(np.float32) + np.abs(Z[:, None, 1] - Z[None, :, 1]).astype(np.float32)
    m = ml.OPTICS(min_samples=6, metric="precomputed").fit(D.astype(np.float32))
    parts["pre_order"] = _h(m.ordering_)
    parts["pre_labels"] = _h(m.labels_)
    return _fit(parts, m, "n/a:transductive (OPTICS has no predict, in the reference and in scikit-learn alike)")


_batch_decl("n/a:transductive (OPTICS labels the fitted rows only)", "x-cluster-optics-metrics")


@lane("x-cluster-ap-precomputed")
def _(ml, X, yc, yr, Xh=None):
    """AffinityPropagation(affinity='precomputed') on a similarity matrix with
    positive entries: the median preference by the host sort."""
    Z = X[:300, 1:5]
    # ELEMENTWISE, FIXED ORDER, NO BLAS: `Z @ Z.T` would hand each box's BLAS
    # order to the lane as input (identity_break.labels_for says why)
    S = np.zeros((Z.shape[0], Z.shape[0]), dtype=np.float32)
    for c in range(Z.shape[1]):
        S = (S + Z[:, None, c] * Z[None, :, c]).astype(np.float32)
    m = ml.AffinityPropagation(affinity="precomputed", damping=0.8, random_state=2).fit(S)
    return _fit(dict(centers=_h(m.cluster_centers_indices_), labels=_h(m.labels_), n_iter=_h(np.int64(m.n_iter_)),
                     messages=_h(m.message_diag_)),
                m, "n/a:precomputed (predict is not supported with affinity='precomputed', as scikit-learn)")


_batch_decl("n/a:precomputed affinity (no predict)", "x-cluster-ap-precomputed")


@lane("x-cluster-bgmm-inits")
def _(ml, X, yc, yr, Xh=None):
    """BayesianGaussianMixture init_params='k-means++' and 'random_from_data'
    (one-hot starts at the picks), and warm_start (a second fit resuming from
    the first's parameters)."""
    m = ml.BayesianGaussianMixture(n_components=4, max_iter=20, init_params="k-means++", random_state=3).fit(X[:1500, 1:5])
    m2 = ml.BayesianGaussianMixture(n_components=4, max_iter=20, init_params="random_from_data",
                                    random_state=3).fit(X[:1500, 1:5])
    m3 = ml.BayesianGaussianMixture(n_components=4, max_iter=5, warm_start=True, random_state=3)
    m3.fit(X[:1500, 1:5])
    m3.fit(X[:1500, 1:5])
    return _fit(dict(means=_h(m.means_), weights=_h(m.weights_), lb=_h(np.float64(m.lower_bound_)),
                     rd_means=_h(m2.means_), rd_lb=_h(np.float64(m2.lower_bound_)),
                     warm_means=_h(m3.means_), warm_lb=_h(np.float64(m3.lower_bound_))),
                m, lambda e: (e.predict_proba(Xh[:256, 1:5]),))


_batch_decl(_rows_calls("predict_proba", sl=np.s_[:256, 1:5]), "x-cluster-bgmm-inits")


@lane("x-cluster-bgmm-covtypes")
def _(ml, X, yc, yr, Xh=None):
    """BayesianGaussianMixture covariance_type 'tied', 'diag' and 'spherical'
    (the tied pooled covariance, the diagonal and scalar Wishart updates)."""
    # lane verify-light-1, 2026-11-28 (`_spread`): the spherical fit (it answers the infer and batch columns) is the
    # anchor on every cell; tied and diag are dealt to `base` and one of the other eight fixtures each (lane verify-strength-1)
    parts = {}
    last = None
    for ct in _spread(("spherical", "tied", "diag")):
        m = ml.BayesianGaussianMixture(n_components=4, covariance_type=ct, max_iter=20, random_state=3).fit(X[:1500, 1:5])
        parts[ct + "_means"] = _h(m.means_)
        parts[ct + "_cov"] = _h(m.covariances_)
        parts[ct + "_lb"] = _h(np.float64(m.lower_bound_))
        last = last if last is not None else m
    return _fit(parts, last, lambda e: (e.score_samples(Xh[:256, 1:5]),))


_batch_decl(_rows_calls("score_samples", sl=np.s_[:256, 1:5]), "x-cluster-bgmm-covtypes")


@lane("x-cluster-minibatch-partial")
def _(ml, X, yc, yr, Xh=None):
    """MiniBatchKMeans.partial_fit: four calls over 500-row chunks (the first
    starts the centers by k-means++ with sample weights), the stream and the
    reassignment counter carried between calls."""
    w = _cluster_weights(X, 2000)
    m = ml.MiniBatchKMeans(n_clusters=6, batch_size=128, random_state=7)
    for c in range(4):
        m.partial_fit(X[c * 500:(c + 1) * 500, :8], sample_weight=w[c * 500:(c + 1) * 500])
    return _fit(dict(centers=_h(m.cluster_centers_), counts=_h(m.counts_), labels=_h(m.labels_),
                     inertia=_h(np.float64(m.inertia_))),
                m, lambda e: (e.predict(Xh[:256, :8]),))


_batch_decl(_rows_calls("predict", sl=np.s_[:256, :8]), "x-cluster-minibatch-partial")


@lane("x-cluster-gmm-options")
def _(ml, X, yc, yr, Xh=None):
    """GaussianMixture option parity, routed to the cluster lane's mixture
    driver in plain mode: covariance_type tied/diag/spherical, init
    'k-means++' with n_init 2, means_init and weights_init, precisions_init,
    and warm_start.
    The default GaussianMixture fit is the mixture lane's and is not here."""
    # lane verify-light-1, 2026-11-28 (`_Dealer`): the spherical fit (it answers the infer and batch columns) is the
    # anchor on every cell; tied, diag, k-means++, the three inits and warm_start are dealt to `base` and one of the other eight fixtures each (lane verify-strength-1),
    # each twice per side (18 s on the worst 0.9.0 Apple cell). Every option and iteration count is unchanged.
    Z = X[:1500, 1:5]
    parts = {}
    last = None
    deal = _Dealer()
    for ct in deal.units(("spherical", "tied", "diag")):
        m = ml.GaussianMixture(n_components=3, covariance_type=ct, max_iter=25, random_state=3).fit(Z)
        parts[ct + "_means"] = _h(m.means_)
        parts[ct + "_cov"] = _h(m.covariances_)
        parts[ct + "_lb"] = _h(np.float64(m.lower_bound_))
        last = last if last is not None else m
    if deal.take():
        m = ml.GaussianMixture(n_components=3, init_params="k-means++", n_init=2, max_iter=25, random_state=3).fit(Z)
        parts["kpp_means"] = _h(m.means_)
    if deal.take():
        mi = np.ascontiguousarray(Z[:3], dtype=np.float32)
        m = ml.GaussianMixture(n_components=3, means_init=mi, weights_init=[0.2, 0.3, 0.5], max_iter=25,
                               random_state=3).fit(Z)
        parts["init_means"] = _h(m.means_)
        parts["init_weights"] = _h(m.weights_)
    if deal.take():
        P = np.stack([np.eye(4, dtype=np.float32) * s for s in (1.0, 2.0, 0.5)])
        m = ml.GaussianMixture(n_components=3, precisions_init=P, max_iter=25, random_state=3).fit(Z)
        parts["pinit_means"] = _h(m.means_)
        parts["pinit_prec"] = _h(m.precisions_cholesky_)
    if deal.take():
        m = ml.GaussianMixture(n_components=3, covariance_type="diag", warm_start=True, max_iter=5, random_state=3)
        m.fit(Z)
        m.fit(Z)
        parts["warm_means"] = _h(m.means_)
    return _fit(parts, last, lambda e: (e.score_samples(Xh[:256, 1:5]), e.predict(Xh[:256, 1:5])))


_batch_decl(_rows_calls("score_samples", "predict", sl=np.s_[:256, 1:5]), "x-cluster-gmm-options")


def _cluster_cosine_rows(A):
    """Columns 0-3 clipped and shifted off the origin: a zero row has no
    cosine distance and is refused by name (DEVIATION 5113)."""
    return np.ascontiguousarray(np.clip(A[:, :4], -50, 50) + np.float32(3.0), dtype=np.float32)


@lane("x-cluster-dbscan-metrics")
def _(ml, X, yc, yr, Xh=None):
    """DBSCAN option parity (dbscan/NOT_IMPLEMENTED.tsv): metric='cosine'
    (DEVIATION 5113: unit rows scaled on the host, the L2 kernel against
    2 * eps) with predict, and metric='precomputed' (DEVIATION 5114) on an
    exact integer L1 distance matrix, so pairs sit exactly at eps and the
    `<=` is reached. Rows are shifted off the origin for cosine (a zero row
    is refused by name)."""
    Z = _cluster_cosine_rows(X[:3000])
    m = ml.DBSCAN(eps=0.002, min_samples=5, metric="cosine", algorithm="brute",
                  prediction_data=True).fit(Z)
    parts = dict(cos_labels=_h(m.labels_), cos_core=_h(m.core_sample_indices_))
    Q = np.floor(np.clip(X[:1500, :3], -50, 50) * 2).astype(np.float64)
    D = (np.abs(Q[:, None, 0] - Q[None, :, 0]) + np.abs(Q[:, None, 1] - Q[None, :, 1])
         + np.abs(Q[:, None, 2] - Q[None, :, 2])).astype(np.float32)
    p = ml.DBSCAN(eps=2.0, min_samples=6, metric="precomputed").fit(np.ascontiguousarray(D))
    parts["pre_labels"] = _h(p.labels_)
    return _fit(parts, m, lambda e: (e.predict(_cluster_cosine_rows(Xh)[:256]),))


_batch_decl(_rows_calls("predict", prep=_cluster_cosine_rows, sl=np.s_[:64]), "x-cluster-dbscan-metrics")


@lane("x-cluster-hdbscan-epsilon")
@floor(rows=(513, "513 rows is more than two CORE_TPB = MR_TPB = 256 thread blocks (hdbscan/impl/detail/"
                  "reachability.mojo:122) for the core distances and mutual reachability, still one host "
                  "Prim chunk (hdbscan/host/hdbscan_host_oracle.mojo:136, 2048) as at 2000; cut from 2000 "
                  "on 2026-11-05, lane/slow-verification-lanes"))
def _(ml, X, yc, yr, Xh=None):
    """HDBSCAN option parity (hdbscan/NOT_IMPLEMENTED.tsv):
    cluster_selection_epsilon, cuML's epsilon search run on the host by the
    one function both routes call (DEVIATION 5115). The thresholds are
    multiples of the plain fit's median core distance, so the search merges
    clusters on every fixture's scale; eom, and leaf with
    allow_single_cluster (the walk's root arm and, at the largest, the
    labelling's epsilon branch, extract.cuh:148-153); probabilities_
    (DEVIATION 5116) on every eom fit."""
    # 1000 rows (was 2000, 2026-11-05 lane/slow-verification-lanes): the dense mutual
    # reachability and MST are quadratic in rows; four 256-thread blocks and one host Prim
    # chunk, as at 2000, and min_cluster_size 5 / 8 still leaves many clusters to merge
    rows = 1000
    Z = X[:rows, :4]
    base = ml.HDBSCAN(min_cluster_size=5).fit(Z)
    med = float(np.median(np.asarray(base.core_distances_, dtype=np.float32)))
    parts = dict(base_labels=_h(base.labels_), base_probs=_h(base.probabilities_))
    last = None
    for k in (1.0, 3.0, 30.0):
        e = float(np.float32(k * med))
        m = ml.HDBSCAN(min_cluster_size=5, cluster_selection_epsilon=e, prediction_data=True).fit(Z)
        parts[f"eom{k:g}_labels"] = _h(m.labels_)
        parts[f"eom{k:g}_probs"] = _h(m.probabilities_)
        parts[f"eom{k:g}_n"] = _h(np.asarray([m.n_clusters_, m.n_outliers_], dtype=np.int64))
        last = m
        lf = ml.HDBSCAN(min_cluster_size=8, min_samples=3, cluster_selection_method="leaf",
                        allow_single_cluster=True, cluster_selection_epsilon=e).fit(Z)
        parts[f"leaf{k:g}_labels"] = _h(lf.labels_)
    return _fit(parts, last, lambda e: tuple(ml.hdbscan.approximate_predict(e, Xh[:256, :4])))


_batch_decl(_batch_hdbscan, "x-cluster-hdbscan-epsilon")


def _cluster_first_rows(X, k, random_state=None):
    """A callable init (scikit-learn's signature): the first k rows."""
    return np.ascontiguousarray(np.asarray(X)[:k], dtype=np.float32)


@lane("x-cluster-kmeans-init")
def _(ml, X, yc, yr, Xh=None):
    """Explicit-center initialization parity for KMeans and MiniBatchKMeans.

    Prepare first-row centers in the verifier: MiniBatchKMeans intentionally
    refuses Python initialization callbacks during product execution. Historical
    call_* part names remain stable; they now describe those explicit centers.
    """
    Z = X[:3000, :8]
    c0 = np.ascontiguousarray(Z[100:106], dtype=np.float32)
    ka = ml.KMeans(n_clusters=6, init=c0, max_iter=50).fit(Z)
    first_centers = _cluster_first_rows(Z, 6)
    kc = ml.KMeans(n_clusters=6, init=first_centers.copy(), max_iter=50).fit(Z)
    mb = ml.MiniBatchKMeans(n_clusters=6, init=first_centers.copy(), batch_size=256, max_iter=5,
                            random_state=3).fit(Z)
    parts = dict(arr_centers=_h(ka.cluster_centers_), arr_labels=_h(ka.labels_),
                 call_centers=_h(kc.cluster_centers_), call_labels=_h(kc.labels_),
                 mb_centers=_h(mb.cluster_centers_), mb_labels=_h(mb.labels_))
    return _fit(parts, kc, lambda e: (e.predict(Xh[:256, :8]),))


_batch_decl(_rows_calls("predict", sl=np.s_[:256, :8]), "x-cluster-kmeans-init")


def _cluster_index_graph(n, cut):
    """A data-free connectivity matrix: i -- i + 1 and i -- i + 7, no edge
    across `cut` (two components, so scikit-learn's component join is
    reached). Integers only."""
    C = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in (i + 1, i + 7):
            if j < n and (i < cut) == (j < cut):
                C[i, j] = 1.0
    return C


@lane("x-cluster-agglo-linkages")
def _(ml, X, yc, yr, Xh=None):
    """AgglomerativeClustering option parity (x_cluster/agglo.mojo,
    DEVIATIONS 5117/5118): linkage ward, complete, average and single with
    compute_distances; metrics l1, cosine and precomputed (an exact integer
    L1 matrix); distance_threshold at the ward fit's median merge value."""
    Z = X[:400, :4]
    parts = {}
    w = ml.AgglomerativeClustering(n_clusters=6, linkage="ward", compute_distances=True).fit(Z)
    parts.update(ward_children=_h(w.children_), ward_dist=_h(w.distances_), ward_labels=_h(w.labels_))
    for name, kw in (("complete_l1", dict(linkage="complete", metric="l1")),
                     ("average_eu", dict(linkage="average")),
                     ("single_l1", dict(linkage="single", metric="manhattan"))):
        m = ml.AgglomerativeClustering(n_clusters=5, compute_distances=True, **kw).fit(Z)
        parts[name + "_children"] = _h(m.children_)
        parts[name + "_dist"] = _h(m.distances_)
        parts[name + "_labels"] = _h(m.labels_)
    c = ml.AgglomerativeClustering(n_clusters=5, linkage="average", metric="cosine",
                                   compute_distances=True).fit(_cluster_cosine_rows(Z))
    parts.update(cos_children=_h(c.children_), cos_dist=_h(c.distances_), cos_labels=_h(c.labels_))
    Q = np.floor(np.clip(Z[:300, :3], -50, 50) * 2).astype(np.float64)
    D = (np.abs(Q[:, None, 0] - Q[None, :, 0]) + np.abs(Q[:, None, 1] - Q[None, :, 1])
         + np.abs(Q[:, None, 2] - Q[None, :, 2])).astype(np.float32)
    p = ml.AgglomerativeClustering(n_clusters=4, linkage="complete", metric="precomputed").fit(np.ascontiguousarray(D))
    parts.update(pre_children=_h(p.children_), pre_labels=_h(p.labels_))
    thr = float(np.median(np.asarray(w.distances_, dtype=np.float32)))
    t = ml.AgglomerativeClustering(n_clusters=None, linkage="ward", distance_threshold=thr).fit(Z)
    parts.update(thr_labels=_h(t.labels_), thr_n=_h(np.int64(t.n_clusters_)))
    return _fit(parts, w, "n/a:transductive (AgglomerativeClustering has no predict but single linkage's, DEVIATION 2740)")


_batch_decl("n/a:transductive (AgglomerativeClustering labels the fitted rows only)", "x-cluster-agglo-linkages")


@lane("x-cluster-agglo-connectivity")
def _(ml, X, yc, yr, Xh=None):
    """AgglomerativeClustering with a connectivity matrix (x_cluster/agglo.mojo):
    a two-component index graph (the component join reached), every
    linkage, a partial tree (compute_full_tree=False) and a full one with
    distance_threshold."""
    Z = X[:300, :4]
    C = _cluster_index_graph(300, 150)
    # lane verify-light-1, 2026-11-28 (`_spread`): single linkage (its distances set the threshold fit's cut) and the
    # threshold fit run on every cell; ward, complete and average are dealt to `base` and one of the other eight fixtures each (lane verify-strength-1)
    parts = {}
    last = None
    for linkage in _spread(("single", "ward", "complete", "average")):
        m = ml.AgglomerativeClustering(n_clusters=6, linkage=linkage, connectivity=C,
                                       compute_full_tree=False, compute_distances=True).fit(Z)
        parts[linkage + "_children"] = _h(m.children_)
        parts[linkage + "_dist"] = _h(m.distances_)
        parts[linkage + "_labels"] = _h(m.labels_)
        last = last if last is not None else m
    thr = float(np.median(np.asarray(last.distances_, dtype=np.float32)))
    t = ml.AgglomerativeClustering(n_clusters=None, linkage="average", connectivity=C, distance_threshold=thr).fit(Z)
    parts.update(thr_children=_h(t.children_), thr_labels=_h(t.labels_), thr_n=_h(np.int64(t.n_clusters_)))
    return _fit(parts, t, "n/a:transductive (AgglomerativeClustering has no predict but single linkage's, DEVIATION 2740)")


_batch_decl("n/a:transductive (AgglomerativeClustering labels the fitted rows only)", "x-cluster-agglo-connectivity")


@lane("x-cluster-spectral-affinities")
def _(ml, X, yc, yr, Xh=None):
    """SpectralClustering option parity (bindings/mojolearn/_spectral_impl.py):
    scikit-learn's default affinity='rbf' (the x_decomp identical cells, then
    the precomputed route) at the default gamma and at 0.5, and
    'precomputed_nearest_neighbors' on a distance matrix built from the rbf
    fit's own affinity; affinity_matrix_ hashed for both."""
    # per-column scale to [-1, 1] (elementwise IEEE division) so the wide
    # fixture's large columns do not underflow every affinity to zero
    S = (X[:300] / (np.abs(X[:300]).max(axis=0) + np.float32(1))).astype(np.float32)
    m = ml.SpectralClustering(n_clusters=4, affinity="rbf", random_state=3).fit(S)
    g = ml.SpectralClustering(n_clusters=3, affinity="rbf", gamma=0.5, random_state=3).fit(S[:200])
    dist = (np.float32(1) - np.asarray(m.affinity_matrix_)).astype(np.float32)
    p = ml.SpectralClustering(n_clusters=4, affinity="precomputed_nearest_neighbors", n_neighbors=12,
                              random_state=3).fit(dist)
    d = ml.SpectralClustering(n_clusters=4, assign_labels="discretize", random_state=3).fit(S)
    q = ml.SpectralClustering(n_clusters=4, affinity="rbf", assign_labels="cluster_qr", random_state=3).fit(S)
    return _fit(dict(labels=_h(m.labels_), emb=_h(m.embedding_), aff=_h(m.affinity_matrix_),
                     glabels=_h(g.labels_), gemb=_h(g.embedding_),
                     plabels=_h(p.labels_), pemb=_h(p.embedding_), paff=_h(p.affinity_matrix_),
                     dlabels=_h(d.labels_), demb=_h(d.embedding_), dit=_h(np.int64(d.n_iter_assign_)),
                     qlabels=_h(q.labels_)),
                m, "n/a:transductive (predict carries the nearest_neighbors and precomputed affinities only)")


_batch_decl("n/a:transductive (SpectralClustering with rbf labels the fitted rows only)", "x-cluster-spectral-affinities")


@lane("x-cluster-harmony")
def _(ml, X, yc, yr, Xh=None):
    """Harmony (lane sc-stats-1, 2026-11-28; RECORD OWED): 600 cells x 10 dimensions of a two-batch
    embedding (batch 1 shifted), one covariate with the defaults (n_clusters None: 20 by the n / 30 rule, theta
    2); two covariates (batch and a three-level second covariate) with per-covariate theta, tau > 0, block_size
    0.1 and fixed rounds; the corrected embedding, the soft assignments, the centroids and the objective of each;
    the reference fit in two rounds."""
    # lane fixtures-light-1, 2026-11-29: 600 cells (was 1200) and the reference fit in two rounds (was the default
    # ten): the penalty and reference arms change the first round's R update and ridge design
    n = 600
    Z = np.ascontiguousarray(np.tanh(np.asarray(X[:n, :10], dtype=np.float64)).astype(np.float32))
    b = (np.arange(n) % 2).astype(np.int32)
    Z = np.ascontiguousarray(Z + (b[:, None] * np.float32(0.4)).astype(np.float32))
    s = (np.arange(n) % 3).astype(np.int32)
    m = ml.Harmony(random_state=0).fit(Z, b)
    t = ml.Harmony(n_clusters=12, theta=[2.0, 1.0], lamb=[1.0, 0.5], tau=5.0, block_size=0.1,
                   max_iter_harmony=3, max_iter_kmeans=6, random_state=5).fit(Z, [b, s])
    return _fit(dict(z=_h(m.embedding_), r=_h(m.R_), y=_h(m.cluster_centers_),
                     obj=_h(np.asarray(m.objective_, dtype=np.float64)), it=_h(np.int64(m.n_iter_)),
                     z2=_h(t.embedding_), r2=_h(t.R_), obj2=_h(np.asarray(t.objective_, dtype=np.float64)),
                     # lane flowsom-1: batch 0 as the reference (reference_values), its cells unmoved
                     zref=_h(ml.Harmony(reference_values=0, max_iter_harmony=2, random_state=0).fit(Z, b).embedding_),
                     # lane verify-endpoints-1: fit_transform (its own door word, family_cfa_harmony_fit_transform),
                     # which no part called: 60 cells, one round (n_clusters 2 by the n / 30 rule)
                     zft=_h(ml.Harmony(max_iter_harmony=1, random_state=0).fit_transform(Z[:60], b[:60]))))


_batch_decl("n/a:whole-embedding integration (Harmony's clusters and corrections pool every cell; a row "
            "subset is another fit, and there is no held-out transform)", "x-cluster-harmony",
            revision="expansion-batch-2026-09-28-v1")


def _cluster_fs_rows(X, n):
    """FlowSOM lanes' rows: the first n rows of five columns, squashed (lane flowsom-1)."""
    return np.ascontiguousarray(np.tanh(np.asarray(X[:n, :5], dtype=np.float64)).astype(np.float32))


@lane("x-cluster-som")
def _(ml, X, yc, yr, Xh=None):
    """SelfOrganizingMap (lane flowsom-1, 2026-11-29; RECORD OWED): 600 x 5 rows on a 5 x 4 map. Batch training
    with the bubble neighbourhood (the defaults); online training with the gaussian neighbourhood, two mst runs
    and manhattan distance; the PCA initialization with chebyshev distance and given radius; given codes with
    importance weights and cosine distance. The codes, the rows' codes and distances of each; infer maps held-out
    rows."""
    # lane fixtures-light-1, 2026-11-29: 600 rows (was 1200): online training is rlen * n_samples sequential
    # steps; the batch-self arm moves the first batch update of any size
    Z = _cluster_fs_rows(X, 600)
    a = ml.SelfOrganizingMap(xdim=5, ydim=4, rlen=4, seed=3).fit(Z)
    o = ml.SelfOrganizingMap(xdim=5, ydim=4, rlen=2, mst=2, training="online", neighborhood="gaussian",
                             distf="manhattan", seed=4).fit(Z)
    p = ml.SelfOrganizingMap(xdim=5, ydim=4, rlen=3, init="pca", distf=3, radius=(2.0, 0.5)).fit(Z)
    c0 = np.ascontiguousarray(Z[::30][:20])
    w = np.asarray([1.0, 2.0, 0.5, 1.0, 1.5], dtype=np.float32)
    g = ml.SelfOrganizingMap(xdim=5, ydim=4, rlen=3, codes=c0, importance=w, distf=4, seed=5).fit(Z)
    return _fit(dict(codes=_h(a.codes_), labels=_h(a.cluster_labels_), dist=_h(a.distances_),
                     ocodes=_h(o.codes_), olabels=_h(o.cluster_labels_), odist=_h(o.distances_),
                     pcodes=_h(p.codes_), plabels=_h(p.cluster_labels_),
                     gcodes=_h(g.codes_), glabels=_h(g.cluster_labels_), gdist=_h(g.distances_),
                     # lane audit-verify (2026-11-29): fit_predict, the one public method no part reached (a 3 x 2
                     # map, two passes over 200 rows)
                     fp=_h(ml.SelfOrganizingMap(xdim=3, ydim=2, rlen=2, seed=6).fit_predict(Z[:200]))),
                a, lambda e: (e.predict(_cluster_fs_rows(Xh, 256)),))


_batch_decl(_rows_calls("predict", prep=lambda Xh: _cluster_fs_rows(Xh, 256)), "x-cluster-som")


@lane("x-cluster-flowsom")
def _(ml, X, yc, yr, Xh=None):
    """FlowSOM (lane flowsom-1, 2026-11-29; RECORD OWED): 600 x 5 rows on a 5 x 4 map, 6 consensus repetitions of
    90% of the codes into four metaclusters (average linkage); ward linkage with K = 5 inner clusters, 4
    repetitions and online training. The codes, the metaclustering, the consensus matrix, the tree and the rows'
    metaclusters of each; infer gives held-out rows' metaclusters."""
    # lane fixtures-light-1, 2026-11-29: 600 rows (was 1200) and 6 / 4 consensus repetitions (was 20 / 12): more
    # than one repetition reaches the consensus fold; the batch-self arm moves the first SOM batch update
    Z = _cluster_fs_rows(X, 600)
    m = ml.FlowSOM(n_clusters=4, xdim=5, ydim=4, rlen=4, H=6, seed=3).fit(Z)
    w = ml.FlowSOM(n_clusters=3, K=5, xdim=5, ydim=4, rlen=2, H=4, resample_proportion=0.8, linkage="ward",
                   training="online", seed=7).fit(Z)
    return _fit(dict(codes=_h(m.codes_), meta=_h(m.metaclustering_), cons=_h(m.consensus_matrix_),
                     edges=_h(m.mst_edges_), lengths=_h(m.mst_lengths_), labels=_h(m.metacluster_labels_),
                     wmeta=_h(w.metaclustering_), wcons=_h(w.consensus_matrix_), wlabels=_h(w.labels_),
                     # lane audit-verify (2026-11-29): fit_predict, the one public method no part reached (a 3 x 2
                     # map of 200 rows, two metaclusters, four repetitions)
                     fp=_h(ml.FlowSOM(n_clusters=2, xdim=3, ydim=2, rlen=2, H=4, seed=8).fit_predict(Z[:200]))),
                m, lambda e: (e.predict(_cluster_fs_rows(Xh, 256)),))


_batch_decl(_rows_calls("predict", prep=lambda Xh: _cluster_fs_rows(Xh, 256)), "x-cluster-flowsom")

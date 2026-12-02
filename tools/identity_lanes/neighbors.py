# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE NEIGHBORS LANE'S IDENTITY LANES.
#
# Owned by the `neighbors` expansion lane. tools/identity_break.py executes this
# file in ITS OWN namespace after every helper and registry exists
# (`_load_lane_fragments`), so a lane here is written exactly like a lane there:
#
#     @lane("neighbors-example")
#     def _(ml, X, yc, yr, Xh=None):
#         m = ml.Example().fit(X)
#         return _fit(dict(out=_h(m.transform(X[:256]))), m, lambda e: (e.transform(Xh[:256]),))
#
#     _batch_decl(_rows_calls("transform", sl=slice(0, 256)), "neighbors-example")
#
# Rules the loader enforces: spell every lane name literally; add only your
# own lanes (to LANES and the per-lane registries); rebind no existing name;
# prefix your own helpers with `_neighbors_`. No imports are needed: np, _h,
# _fit, _rows_calls and the rest are this module's.


# Row counts: the kernel lanes form an n x n matrix and the eigen/SMO solves
# are sequential, so they take the first 256 rows; the neighbor lanes 512.

@lane("x-neighbors-lof")
def _(ml, X, yc, yr, Xh=None):
    m = ml.LocalOutlierFactor(n_neighbors=10, contamination=0.1)
    labels = m.fit_predict(X[:512])
    nov = ml.LocalOutlierFactor(n_neighbors=10, novelty=True).fit(X[:512])
    return _fit(dict(nof=_h(m.negative_outlier_factor_), labels=_h(labels), offset=_h(np.float32(m.offset_))),
                nov, lambda e: (e.score_samples(Xh[:256]), e.predict(Xh[:256])))


@lane("x-neighbors-nearest-centroid")
def _(ml, X, yc, yr, Xh=None):
    y3 = (yc[:512] + (X[:512, 5] > 0).astype(np.int32)).astype(np.int32)
    m = ml.NearestCentroid().fit(X[:512], y3)
    s = ml.NearestCentroid(shrink_threshold=0.2, priors="empirical").fit(X[:512], y3)
    md = ml.NearestCentroid(metric="manhattan").fit(X[:512], y3)
    # every class's rows identical (zero within-class std): the fit runs the
    # all-features-constant test (bindings/neighbors_local_native_door.mojo ->
    # xn_p2m_const_cols), which these distinct class rows pass. deviations_
    # divide by a zero spread here, so only the centroids and labels are hashed.
    lab = (np.arange(96) % 3).astype(np.int32)
    mc = ml.NearestCentroid().fit(np.ascontiguousarray(X[:3][lab]), lab)
    # Repeated arbitrary floats can accumulate a nonzero rounding residual in
    # the class mean, bypassing the exact zero-variance guard. These small
    # integer rows have exact means and force that public-fit guard to execute.
    # This supplemental assertion leaves the existing reference hashes intact.
    exact_lab = np.tile(np.arange(3, dtype=np.int32), 2)
    exact_rows = np.array([[0, 0], [1, 2], [2, 4]], dtype=np.float32)
    ml.NearestCentroid().fit(np.ascontiguousarray(exact_rows[exact_lab]), exact_lab)
    return _fit(dict(centroids=_h(m.centroids_), std=_h(m.within_class_std_dev_), predict=_h(m.predict(X[:512])),
                     const_class=_h(mc.centroids_, mc.predict(X[:256])),
                     shrunk=_h(s.centroids_), shrunk_predict=_h(s.predict(X[:512])),
                     proba=_h(s.predict_proba(X[:256])), manhattan=_h(md.centroids_, md.predict(X[:512])),
                     dev=_h(s.deviations_), dev_unshrunk=_h(m.deviations_), log_proba=_h(s.predict_log_proba(X[:256]))),
                s, lambda e: (e.predict(Xh[:256]), e.decision_function(Xh[:256])))


@lane("x-neighbors-ocsvm")
def _(ml, X, yc, yr, Xh=None):
    m = ml.OneClassSVM(nu=0.2).fit(X[:256])
    sw = (0.5 + 0.5 * (np.arange(256) % 4)).astype(np.float64)
    sw[9] = 0.0                                        # a zero weight drops the sample, as libsvm
    w = ml.OneClassSVM(nu=0.2).fit(X[:256], sample_weight=sw)
    return _fit(dict(dual=_h(m.dual_coef_), support=_h(m.support_), intercept=_h(m.intercept_),
                     decision=_h(m.decision_function(X[:256])),
                     w_dual=_h(w.dual_coef_), w_support=_h(w.support_), w_decision=_h(w.decision_function(X[:256]))),
                m, lambda e: (e.decision_function(Xh[:256]), e.predict(Xh[:256])))


@lane("x-neighbors-kpca")
def _(ml, X, yc, yr, Xh=None):
    m = ml.KernelPCA(n_components=4, kernel="rbf")
    Z = m.fit_transform(X[:256])
    return _fit(dict(z=_h(Z), eigenvalues=_h(m.eigenvalues_)), m, lambda e: (e.transform(Xh[:128]),))


@lane("x-neighbors-poly-sketch")
def _(ml, X, yc, yr, Xh=None):
    m = ml.PolynomialCountSketch(degree=3, gamma=0.5, coef0=1.0, n_components=64, random_state=3).fit(X[:512])
    return _fit(dict(z=_h(m.transform(X[:512])), idx=_h(m.indexHash_), bits=_h(m.bitHash_)),
                m, lambda e: (e.transform(Xh[:256]),))


@lane("x-neighbors-additive-chi2")
def _(ml, X, yc, yr, Xh=None):
    A = np.abs(X[:512]).astype(np.float32)
    A[::7, 2] = np.float32(0.0)                         # zeros take the masked branch
    m = ml.AdditiveChi2Sampler(sample_steps=3).fit(A)
    return _fit(dict(z=_h(m.transform(A))), m, lambda e: (e.transform(np.abs(Xh[:256]).astype(np.float32)),))


@lane("x-neighbors-skewed-chi2")
def _(ml, X, yc, yr, Xh=None):
    A = np.abs(X[:512]).astype(np.float32)
    m = ml.SkewedChi2Sampler(skewedness=0.5, n_components=64, random_state=5).fit(A)
    return _fit(dict(z=_h(m.transform(A)), w=_h(m.random_weights_), off=_h(m.random_offset_)),
                m, lambda e: (e.transform(np.abs(Xh[:256]).astype(np.float32)),))


def _neighbors_semi_labels(yc, X):
    y = (yc[:256] + (X[:256, 6] > 0.5).astype(np.int32)).astype(np.int64)
    y[1::2] = -1
    return y


@lane("x-neighbors-label-propagation")
def _(ml, X, yc, yr, Xh=None):
    y = _neighbors_semi_labels(yc, X)
    m = ml.LabelPropagation(kernel="rbf", gamma=0.05, max_iter=200).fit(X[:256], y)
    k = ml.LabelPropagation(kernel="knn", n_neighbors=7).fit(X[:256], y)
    return _fit(dict(ld=_h(m.label_distributions_), tr=_h(m.transduction_), it=_h(np.int64(m.n_iter_)),
                     knn_ld=_h(k.label_distributions_), knn_proba=_h(k.predict_proba(X[:128]))),
                m, lambda e: (e.predict_proba(Xh[:128]), e.predict(Xh[:128])))


@lane("x-neighbors-label-spreading")
def _(ml, X, yc, yr, Xh=None):
    y = _neighbors_semi_labels(yc, X)
    m = ml.LabelSpreading(kernel="rbf", gamma=0.05, alpha=0.3).fit(X[:256], y)
    k = ml.LabelSpreading(kernel="knn", n_neighbors=7).fit(X[:256], y)
    return _fit(dict(ld=_h(m.label_distributions_), tr=_h(m.transduction_), it=_h(np.int64(m.n_iter_)),
                     knn_ld=_h(k.label_distributions_), knn_proba=_h(k.predict_proba(X[:128]))),
                m, lambda e: (e.predict_proba(Xh[:128]), e.predict(Xh[:128])))


def _neighbors_holes(A):
    A = np.array(A, dtype=np.float32, copy=True)
    n, d = A.shape
    for i in range(0, n, 3):
        A[i, (i * 7) % d] = np.nan
    A[5, :] = np.nan                                    # a row with no coordinate: the column-mean branch
    return A


@lane("x-neighbors-knn-imputer")
def _(ml, X, yc, yr, Xh=None):
    A = _neighbors_holes(X[:512])
    m = ml.KNNImputer(n_neighbors=5).fit(A)
    w = ml.KNNImputer(n_neighbors=4, weights="distance", add_indicator=True).fit(A)
    A7 = np.where(np.isnan(A), np.float32(-7.0), A).astype(np.float32)
    mv = ml.KNNImputer(n_neighbors=5, missing_values=-7.0).fit(A7)
    return _fit(dict(u=_h(m.transform(A)), w=_h(w.transform(A)), mv=_h(mv.transform(A7))),
                w, lambda e: (e.transform(_neighbors_holes(Xh[:256])),))


def _neighbors_graph(X, n=128, directed=False, ring=True):
    """A graph built from exact comparisons of fixture values only: an edge
    joins two rows whose column-3 value falls in the same half-unit bin,
    weighted 1 + (i * j) % 3; `ring` adds i -> i+1 so the components join."""
    q = np.floor(X[:n, 3] * np.float32(2)).astype(np.int64)
    i = np.arange(n)
    A = ((q[:, None] == q[None, :]) & (i[:, None] != i[None, :])).astype(np.float32)
    A *= (1 + (i[:, None] * i[None, :]) % 3).astype(np.float32)
    if ring:
        A[i[:-1], i[1:]] = np.float32(1)
        if not directed:
            A[i[1:], i[:-1]] = np.float32(1)
    if directed:
        A = np.triu(A).astype(np.float32)
        A[::17] = np.float32(0)                          # dangling rows
    return np.ascontiguousarray(A, dtype=np.float32)


@lane("x-neighbors-pagerank")
def _(ml, X, yc, yr, Xh=None):
    A = _neighbors_graph(X, directed=True)
    m = ml.PageRank(alpha=0.85, tol=1e-6).fit(A)
    pers = (1 + np.arange(128) % 5).astype(np.float32)
    p = ml.PageRank(alpha=0.7, personalization=pers).fit(A)
    dg = ml.PageRank(alpha=0.85, dangling=(1 + np.arange(128) % 7).astype(np.float32),
                     nstart=(1 + np.arange(128) % 3).astype(np.float32)).fit(A)
    return _fit(dict(pr=_h(m.pagerank_), it=_h(np.int64(m.n_iter_)), pers=_h(p.pagerank_),
                     dangling=_h(dg.pagerank_), dangling_it=_h(np.int64(dg.n_iter_))), m,
                lambda e: (ml.PageRank(alpha=0.85).fit(_neighbors_graph(Xh, directed=True)).pagerank_,))


def _neighbors_chain(X, n=128):
    """Each bin of `_neighbors_graph` as a directed CHAIN, every node pointing
    only at the next node of its bin (i -> j, j > i): a weak component's
    smallest label must travel the whole chain one hop per step, so the
    propagation runs many rounds and reads edges in their reverse direction."""
    q = np.floor(X[:n, 3] * np.float32(2)).astype(np.int64)
    A = np.zeros((n, n), dtype=np.float32)
    last = {}
    for i in range(n):
        b = int(q[i])
        if b in last:
            A[last[b], i] = np.float32(1)
        last[b] = i
    return np.ascontiguousarray(A, dtype=np.float32)


@lane("x-neighbors-connected-components")
def _(ml, X, yc, yr, Xh=None):
    k, lab = ml.connected_components(_neighbors_graph(X, ring=False), directed=False)
    kd, labd = ml.connected_components(_neighbors_graph(X, directed=True, ring=False), directed=True, connection="weak")
    kc, labc = ml.connected_components(_neighbors_chain(X), directed=True, connection="weak")
    return _fit(dict(k=_h(np.int64(k)), lab=_h(lab), kd=_h(np.int64(kd)), labd=_h(labd),
                     kc=_h(np.int64(kc)), labc=_h(labc)))


@lane("x-neighbors-louvain")
def _(ml, X, yc, yr, Xh=None):
    A = _neighbors_graph(X)
    m = ml.Louvain(resolution=1.0).fit(A)
    r = ml.Louvain(resolution=0.5, max_level=1).fit(A)
    return _fit(dict(lab=_h(m.labels_), q=_h(np.float32(m.modularity_)), lv=_h(np.int64(m.n_levels_)),
                     lab_r=_h(r.labels_), q_r=_h(np.float32(r.modularity_))))


@lane("x-neighbors-leiden")
def _(ml, X, yc, yr, Xh=None):
    """Leiden (lane leiden-umap-1, 2026-11-28; RECORD OWED): modularity at
    two resolutions on the weighted graph, until stable and two fixed
    iterations, a second random_state; CPM on the weighted graph and on the
    unweighted (indptr, indices, n) CSR tuple of the same edges."""
    A = _neighbors_graph(X)
    m = ml.Leiden(resolution=1.0).fit(A)
    r = ml.Leiden(resolution=0.5, n_iterations=2, random_state=7).fit(A)
    c = ml.Leiden(resolution=0.5, objective_function="CPM").fit(A)
    nz = A != 0
    indptr = np.concatenate([[0], np.cumsum(nz.sum(axis=1))]).astype(np.int32)
    indices = np.nonzero(nz)[1].astype(np.int32)
    u = ml.Leiden(resolution=0.2, objective_function="CPM", n_iterations=1).fit((indptr, indices, A.shape[0]))
    # lane sc-graph-1: Scanpy's numbering (label_order="size") for Leiden and Louvain
    ls = ml.Leiden(resolution=1.0, label_order="size").fit_predict(A)
    lvs = ml.Louvain(resolution=1.0, label_order="size").fit_predict(A)
    # lane sc-cyto-2: use_weights=False (every edge at weight 1) on the dense graph, directed=True admitted
    uw = ml.Leiden(resolution=1.0, use_weights=False, directed=True).fit(A)
    # lane ref-gaps-1: leidenalg's RBER (CPM at the density-scaled resolution) on the weighted graph
    rb = ml.Leiden(resolution=2.0, objective_function="RBERVertexPartition").fit(A)
    # lane ref-gaps-3: leidenalg's Significance (unweighted, resolution None) and Surprise (weighted)
    sg = ml.Leiden(resolution=None, objective_function="SignificanceVertexPartition", use_weights=False).fit(A)
    sp = ml.Leiden(objective_function="Surprise", random_state=3).fit(A)
    return _fit(dict(lab_sg=_h(sg.labels_), q_sg=_h(np.float32(sg.quality_)),
                     lab_sp=_h(sp.labels_), q_sp=_h(np.float32(sp.quality_)),
                     lab_rb=_h(rb.labels_), q_rb=_h(np.float32(rb.quality_)),
                     lab_s=_h(ls), lab_lvs=_h(lvs), lab_uw=_h(uw.labels_), q_uw=_h(np.float32(uw.quality_)),
                     lab=_h(m.labels_), q=_h(np.float32(m.quality_)), it=_h(np.int64(m.n_iterations_)),
                     lab_r=_h(r.labels_), q_r=_h(np.float32(r.quality_)),
                     lab_c=_h(c.labels_), q_c=_h(np.float32(c.quality_)),
                     lab_u=_h(u.labels_), q_u=_h(np.float32(u.quality_))))


def _neighbors_knn_index(X, n=128, k=12):
    """An (n, k) neighbor-index array from exact integer keys only: node j's
    key from i is (bin_j - bin_i)^2 * n + ((j - i) mod n) over the
    half-unit bins of column 3, so i itself comes first (key 0) and the
    order has no ties; a stable integer argsort, no float distance."""
    q = np.floor(X[:n, 3] * np.float32(2)).astype(np.int64)
    i = np.arange(n, dtype=np.int64)
    keys = (q[None, :] - q[:, None]) ** 2 * n + (i[None, :] - i[:, None]) % n
    return np.ascontiguousarray(np.argsort(keys, axis=1, kind="stable")[:, :k].astype(np.int32))


@lane("x-neighbors-snn")
def _(ml, X, yc, yr, Xh=None):
    """shared_neighbors_graph (lane sc-graph-1, 2026-11-28; RECORD OWED):
    the (n, k) index array at Seurat's prune 1/15 and at 0 (every pair that
    shares a neighbor), the same lists as a CSR tuple with the rows cut to
    unequal lengths, and Leiden on the pruned graph (the Seurat chain)."""
    knn = _neighbors_knn_index(X)
    g = ml.shared_neighbors_graph(knn)
    z = ml.shared_neighbors_graph(knn, prune_snn=0.0)
    lens = 6 + np.arange(knn.shape[0]) % 7
    indptr = np.concatenate([[0], np.cumsum(lens)]).astype(np.int32)
    indices = np.concatenate([knn[r, :lens[r]] for r in range(knn.shape[0])]).astype(np.int32)
    u = ml.shared_neighbors_graph((indptr, indices, knn.shape[0]), prune_snn=0.1)
    lab = ml.Leiden(resolution=0.8).fit_predict(g)
    return _fit(dict(ip=_h(g.indptr), ix=_h(g.indices), w=_h(g.data),
                     ip0=_h(z.indptr), ix0=_h(z.indices), w0=_h(z.data),
                     ipu=_h(u.indptr), ixu=_h(u.indices), wu=_h(u.data), lab=_h(lab)))


@lane("x-neighbors-paga")
def _(ml, X, yc, yr, Xh=None):
    """PAGA v1.2 (lane sc-graph-1, 2026-11-28; RECORD OWED): the weighted
    dense graph with the column-0 bins as groups, the same edges as an
    unweighted CSR tuple, and the directed kNN lists of
    `_neighbors_knn_index` (Scanpy's distances graph) with Leiden's groups."""
    A = _neighbors_graph(X)
    groups = (np.floor(X[:128, 0] * np.float32(2)).astype(np.int64))
    groups = (groups - groups.min()).astype(np.int32)
    d = ml.PAGA().fit(A, groups)
    nz = A != 0
    indptr = np.concatenate([[0], np.cumsum(nz.sum(axis=1))]).astype(np.int32)
    indices = np.nonzero(nz)[1].astype(np.int32)
    c = ml.PAGA().fit((indptr, indices, A.shape[0]), groups)
    knn = _neighbors_knn_index(X)
    kp = np.arange(0, knn.size + 1, knn.shape[1], dtype=np.int32)
    lab = ml.Leiden(resolution=1.0).fit_predict(ml.shared_neighbors_graph(knn))
    k = ml.PAGA().fit((kp, knn.ravel(), knn.shape[0]), lab)
    def csr(m):
        return _h(m.indptr, m.indices, m.data)
    return _fit(dict(con=csr(d.connectivities_), tree=csr(d.connectivities_tree_), ns=_h(d.group_sizes_),
                     con_c=csr(c.connectivities_), tree_c=csr(c.connectivities_tree_),
                     con_k=csr(k.connectivities_), tree_k=csr(k.connectivities_tree_), ns_k=_h(k.group_sizes_)))


def _neighbors_fp_bits(n_bits, n=128, rate=0.08, seed=29):
    """Seeded fingerprint bits (n rows of n_bits), a few rows empty and two
    rows equal, packed eight to a byte by numpy.packbits."""
    bits = np.random.default_rng(seed).random((n, n_bits)) < rate
    bits[5] = False
    bits[6] = False
    bits[9] = bits[3]
    return np.ascontiguousarray(np.packbits(bits, axis=1))


@lane("x-neighbors-fingerprint")
def _(ml, X, yc, yr, Xh=None):
    """Fingerprint similarity (lane chem-graph-1, 2026-11-29; RECORD OWED):
    Tanimoto on packed bits through all three popcount words (40 bytes a row:
    uint64; 36: uint32; 37: single bytes; the same 40-byte rows as uint64
    words), MinMax on seeded counts, the distances, the k-nearest search of a
    few queries against 512 rows (several index chunks and their merge) and of
    X against itself (self left out), and the radius graph both ways. Two
    empty rows (similarity 1) and two equal rows (a distance tie) are planted."""
    b40 = _neighbors_fp_bits(320)
    b36 = _neighbors_fp_bits(288, seed=31)
    b37 = _neighbors_fp_bits(296, seed=37)
    w64 = np.ascontiguousarray(b40.view(np.uint64))
    lib = _neighbors_fp_bits(320, n=512, seed=41)
    cnt = np.random.default_rng(43).poisson(0.4, size=(96, 64)).astype(np.float32)
    cnt[7] = 0
    s40 = ml.tanimoto_similarity(b40)
    s36 = ml.tanimoto_similarity(b36[:64], b36[64:])
    s37 = ml.tanimoto_similarity(b37)
    s64 = ml.tanimoto_similarity(w64)
    mm = ml.minmax_similarity(cnt)
    dt = ml.fingerprint_distances(b40[:32], lib)
    dm = ml.fingerprint_distances(cnt, metric="minmax")
    kd, ki = ml.fingerprint_kneighbors(b40[:3], lib, n_neighbors=7)
    sd, si = ml.fingerprint_kneighbors(b40, n_neighbors=5)
    md, mi = ml.fingerprint_kneighbors(cnt, n_neighbors=4, metric="minmax")
    g = ml.fingerprint_radius_neighbors_graph(b40, radius=0.85)
    q = ml.fingerprint_radius_neighbors_graph(b40[:3], lib, radius=0.8)
    return _fit(dict(s40=_h(s40), s36=_h(s36), s37=_h(s37), s64=_h(s64), mm=_h(mm), dt=_h(dt), dm=_h(dm),
                     knn=_h(kd, ki), self_knn=_h(sd, si), mm_knn=_h(md, mi),
                     rad=_h(g.indptr, g.indices, g.data), rad_q=_h(q.indptr, q.indices, q.data)))


def _neighbors_spatial_points():
    """spatial_neighbors' light fixture: 300 seeded points in [0, 10)^2 (float32), a 7 x 7 unit square grid
    (every cell cocircular: the Delaunay graph's tie rule decides it) and 9 collinear points."""
    rng = np.random.default_rng(20261129)
    pts = (rng.random((300, 2)) * 10.0).astype(np.float32)
    gx, gy = np.meshgrid(np.arange(7, dtype=np.float32), np.arange(7, dtype=np.float32))
    grid = np.ascontiguousarray(np.stack([gx.ravel(), gy.ravel()], axis=1))
    line = np.ascontiguousarray(np.stack([np.arange(9, dtype=np.float32) * np.float32(0.5),
                                          np.arange(9, dtype=np.float32) * np.float32(0.25)], axis=1))
    return pts, grid, line


@lane("x-neighbors-spatial-neighbors")
def _(ml, X, yc, yr, Xh=None):
    """spatial_neighbors (lane spatial-1, 2026-11-29; RECORD OWED): the Delaunay graph of seeded points, of a
    square grid (cocircular) and of collinear points; the kNN graph with the spectral transform; the radius
    graph with the diagonal and a percentile; the Delaunay graph pruned to a radius interval. Lane spatial-3:
    Squidpy's grid coordinates (a hexagonal array with one and three rings, the square one with two), the
    cosine transform, the kNN and radius graphs of 3-D points. Lane spatial-4: the 3-D Delaunay graph (a seeded
    cloud, a cospherical lattice, its grid rings). Both CSR graphs of each are hashed."""
    pts, grid, line = _neighbors_spatial_points()

    def both(pair):
        c, d = pair
        return _h(c.indptr, c.indices, c.data, d.indptr, d.indices, d.data)
    # lane spatial-3 (2026-11-29; RECORD OWED): a hexagonal spot array (Visium's layout, 15 x 14 spots) with
    # Squidpy's grid rings, the cosine transform, and 300 seeded points in [0, 10)^3
    hx, hy = np.meshgrid(np.arange(15, dtype=np.float32), np.arange(14, dtype=np.float32))
    hexa = np.ascontiguousarray(np.stack([(hx + np.float32(0.5) * (hy % 2)).ravel(),
                                          (hy * np.float32(np.sqrt(3.0) / 2.0)).ravel()], axis=1).astype(np.float32))
    cube = (np.random.default_rng(20261130).random((300, 3)) * 10.0).astype(np.float32)
    lat3 = np.ascontiguousarray(np.stack(np.meshgrid(*[np.arange(4, dtype=np.float32)] * 3, indexing="ij"),
                                         axis=-1).reshape(-1, 3))
    return _fit(dict(
        dt=both(ml.spatial_neighbors(pts, delaunay=True)),
        grid=both(ml.spatial_neighbors(grid, delaunay=True)),
        line=both(ml.spatial_neighbors(line, delaunay=True)),
        knn=both(ml.spatial_neighbors(pts, n_neighs=6, transform="spectral")),
        rad=both(ml.spatial_neighbors(pts, radius=1.2, set_diag=True, percentile=90.0)),
        ival=both(ml.spatial_neighbors(pts, delaunay=True, radius=(0.2, 0.9))),
        hex1=both(ml.spatial_neighbors(hexa, coord_type="grid", n_neighs=6)),
        hex3=both(ml.spatial_neighbors(hexa, coord_type="grid", n_neighs=6, n_rings=3, set_diag=True)),
        sq2=both(ml.spatial_neighbors(grid, coord_type="grid", n_neighs=4, n_rings=2, transform="spectral")),
        cos=both(ml.spatial_neighbors(pts, n_neighs=6, transform="cosine")),
        # lane audit-verify (2026-11-29): the cosine over rows of DIFFERENT sizes (Delaunay degrees vary), so a
        # weight s / d_i and s / sqrt(d_i d_j) differ and the cosine arms (coverage-x_neighbors-spatial-cosine-*)
        # move for certain; on the kNN rows above every d is 6 and the two forms are the same word
        cos_dt=both(ml.spatial_neighbors(pts, delaunay=True, transform="cosine")),
        knn3=both(ml.spatial_neighbors(cube, n_neighs=8)),
        rad3=both(ml.spatial_neighbors(cube, radius=1.5, percentile=80.0)),
        # lane spatial-4 (2026-11-29; RECORD OWED): the 3-D Delaunay graph of the seeded cloud (general position:
        # the star's pivots), of a 4 x 4 x 4 lattice (every cube cospherical: the polygon faces) with the
        # diagonal and the spectral transform, and the lattice's grid rings on the 3-D Delaunay base
        dt3=both(ml.spatial_neighbors(cube, delaunay=True)),
        dt3l=both(ml.spatial_neighbors(lat3, delaunay=True, set_diag=True, transform="spectral")),
        dt3r=both(ml.spatial_neighbors(lat3, coord_type="grid", delaunay=True, n_rings=2)),
    ))


def _neighbors_spatial_values(pts):
    """spatial_autocorr's light fixture: three features of the 300 points of `_neighbors_spatial_points`: the x
    coordinate (strongly autocorrelated), seeded noise, and a constant column (its statistic is NaN, so the NaN
    order and the NaN adjusted values are reached)."""
    noise = np.random.default_rng(20261130).random(len(pts)).astype(np.float32)
    return np.ascontiguousarray(np.stack([pts[:, 0], noise, np.full(len(pts), 2.5, np.float32)], axis=1))


@lane("x-neighbors-spatial-autocorr")
def _(ml, X, yc, yr, Xh=None):
    """spatial_autocorr (lane spatial-2, 2026-11-29; RECORD OWED): Moran's I with permutations (the moments, the
    permutation draws and sort, the folded count, Benjamini-Hochberg) on the 6-NN graph of the seeded points,
    Geary's C with Bonferroni and an explicit alternative on the Delaunay graph, Moran's I unnormalised on two
    chosen columns. Every result column is hashed."""
    pts, _grid, _line = _neighbors_spatial_points()
    vals = _neighbors_spatial_values(pts)
    knn = ml.spatial_neighbors(pts, n_neighs=6)[0]
    dt = ml.spatial_neighbors(pts, delaunay=True)[0]

    def cols(res):
        return _h(*[np.asarray(v) for v in res.values()])
    # lane fixtures-light-2, 2026-11-29: 8 permutations each (were 40 and 20): the draws, the per-replicate sort, the
    # folded count and both corrections run for any count (one replicate batch, SA_BATCH_WORDS), and both arms
    # (`_sa_sfin`, n - 1 for n) move the statistic itself
    return _fit(dict(
        moran=cols(ml.spatial_autocorr(vals, knn, n_perms=8, seed=3)),
        geary=cols(ml.spatial_autocorr(vals, dt, mode="geary", n_perms=8, seed=5, corr_method="bonferroni",
                                       alternative="greater")),
        raw=cols(ml.spatial_autocorr(vals, knn, genes=[1, 0], transformation=False, two_tailed=True)),
    ))


def _neighbors_spatial_clusters(pts):
    """Three seeded clusters of the 300 spatial points: by x in thirds, so the clusters are spatially
    segregated (enrichment and co-occurrence then differ from 1 and 0) and every cluster holds tens of cells."""
    return (pts[:, 0] * np.float32(0.3)).astype(np.int32)


@lane("x-neighbors-spatial-ripley")
def _(ml, X, yc, yr, Xh=None):
    """ripley (lane spatial-2, 2026-11-29; RECORD OWED): Squidpy's F (the hull, its rejection sampling, the
    k-NN histogram), G, and L on the convex hull; spatstat's K with the border correction on the hull and the
    isotropic and translation corrections on the bounding box. Small simulation counts: each code path once.
    Lane spatial-3: L and translation-corrected K of one cluster at short radii (the cell-grid pairs). Lane
    spatial-4: G and F from the clusters' and the simulations' grids, the hull of three blocks."""
    pts, _grid, _line = _neighbors_spatial_points()
    cl = _neighbors_spatial_clusters(pts)
    one = np.zeros(len(pts), np.int32)
    half = (pts[:, 0] >= np.float32(5.0)).astype(np.int32)
    many = (np.random.default_rng(20261201).random((2100, 2)) * 10.0).astype(np.float32)

    def res(r):
        return _h(*[np.asarray(v) for k, v in r.items() if k not in ("clusters", "area")])
    return _fit(dict(
        f=res(ml.ripley(pts, cl, mode="F", n_simulations=4, n_observations=64, n_steps=12, seed=7)),
        g=res(ml.ripley(pts, cl, mode="G", n_simulations=3, n_observations=48, n_steps=10, seed=8)),
        l=res(ml.ripley(pts, cl, mode="L", n_simulations=3, n_observations=48, n_steps=10, seed=9)),
        kb=res(ml.ripley(pts, cl, mode="K", edge_correction="border", n_simulations=2, n_observations=40,
                         max_dist=2.0, n_steps=8, seed=10)),
        ki=res(ml.ripley(pts, cl, mode="L", edge_correction="isotropic", window="bbox", n_simulations=2,
                         n_observations=40, max_dist=2.0, n_steps=8, seed=11)),
        kt=res(ml.ripley(pts, cl, mode="K", edge_correction="translation", window="bbox", n_simulations=2,
                         n_observations=40, support=np.linspace(0, 2, 6, dtype=np.float32), seed=12)),
        # lane spatial-3 (RECORD OWED): one cluster and short radii, so the observed and the simulated pairs
        # come from the cell grid (Squidpy's pairs and the translation rows)
        lg=res(ml.ripley(pts, one, mode="L", n_simulations=2, n_observations=200, max_dist=0.6, n_steps=6, seed=13)),
        ktg=res(ml.ripley(pts, one, mode="K", edge_correction="translation", window="bbox", n_simulations=2,
                          n_observations=200, support=np.linspace(0, 0.6, 4, dtype=np.float32), seed=14)),
        # lane spatial-4 (RECORD OWED): G of two halves (about 150 points each) and F of one cluster with 200
        # observations, so the clusters' and the simulations' grids pay (the capped grid k-NN); the hull of 2100
        # seeded points (three blocks of sorted points, then the chain over their chains)
        gg=res(ml.ripley(pts, half, mode="G", n_neigh=1, n_simulations=2, n_observations=200, n_steps=10, seed=15)),
        fg=res(ml.ripley(pts, one, mode="F", n_simulations=2, n_observations=200, n_steps=10, seed=16)),
        hb=res(ml.ripley(many, np.zeros(len(many), np.int32), mode="F", n_simulations=1, n_observations=50,
                         n_steps=6, seed=17)),
    ))


@lane("x-neighbors-spatial-nhood")
def _(ml, X, yc, yr, Xh=None):
    """nhood_enrichment and co_occurrence (lane spatial-2, 2026-11-29; RECORD OWED): the enrichment of the three
    clusters on the 6-NN graph with and without libraries (the permutation draws, the sort within libraries,
    Welford's fold), the co-occurrence with Squidpy's thresholds and with a given interval."""
    pts, _grid, _line = _neighbors_spatial_points()
    cl = _neighbors_spatial_clusters(pts)
    knn = ml.spatial_neighbors(pts, n_neighs=6)[0]
    libs = (np.arange(len(pts)) % 2).astype(np.int32)
    # lane fixtures-light-2, 2026-11-29: 6 permutations each (were 30 and 20): the draws, the sort within libraries
    # and Welford's fold run for any count, and the ddof arms (`_nh_z`) still differ (6 against 5)
    z, c = ml.nhood_enrichment(cl, knn, n_perms=6, seed=3)
    zl, cl2 = ml.nhood_enrichment(cl, knn, libraries=libs, n_perms=6, seed=4)
    occ, iv = ml.co_occurrence(pts, cl, interval=8)
    occ2, iv2 = ml.co_occurrence(pts, cl, interval=np.array([2.0, 0.5, 1.0], np.float32))
    return _fit(dict(nh=_h(z, c), lib=_h(zl, cl2), occ=_h(occ, iv), given=_h(occ2, iv2)))


@lane("x-neighbors-fingerprint-knn")
def _(ml, X, yc, yr, Xh=None):
    """The k-NN estimators on the fingerprint metrics (lane chem-graph-2,
    2026-11-29; RECORD OWED): NearestNeighbors(metric='tanimoto') on packed
    bits (fit 256 rows, kneighbors of 32 queries) and metric='jaccard' on the
    same rows as booleans (the same bits), KNeighborsClassifier with uniform
    and distance weights (predict, predict_proba), KNeighborsRegressor with
    metric='minmax' on seeded counts. The fingerprint search and the neighbors
    table's vote, each reached once. Lane chem-graph-3: RadiusNeighbors on both metrics
    (sorted rows, the fitted rows as queries, MinMax counts), and the batch rows
    of `_neighbors_batch_fp_knn`. SVC(kernel='tanimoto'), binary and one-vs-one, and
    SVR(kernel='minmax'): their duals, supports and predictions."""
    bits = np.random.default_rng(53).random((256, 320)) < 0.08
    bits[5] = False
    bits[6] = False
    bits[9] = bits[3]
    packed = np.ascontiguousarray(np.packbits(bits, axis=1))
    flags = np.ascontiguousarray(bits)
    y = (bits[:, :40].sum(1) % 3).astype(np.int32)
    cnt = np.random.default_rng(59).poisson(0.4, size=(256, 48)).astype(np.float32)
    cnt[7] = 0
    yt = cnt[:, :8].sum(1).astype(np.float32)
    nn = ml.NearestNeighbors(n_neighbors=6, metric="tanimoto").fit(packed)
    nd, ni = nn.kneighbors(packed[:32])
    jd, ji = ml.NearestNeighbors(n_neighbors=6, metric="jaccard").fit(flags).kneighbors(flags[:32])
    clf = ml.KNeighborsClassifier(n_neighbors=7, metric="tanimoto").fit(packed, y)
    clw = ml.KNeighborsClassifier(n_neighbors=7, metric="tanimoto", weights="distance").fit(packed, y)
    reg = ml.KNeighborsRegressor(n_neighbors=5, metric="minmax", weights="distance").fit(cnt, yt)
    # lane chem-graph-3: RadiusNeighbors on both metrics (sorted rows, X=None included), flattened to CSR
    rad = ml.RadiusNeighbors(radius=0.8, metric="tanimoto").fit(packed)
    rd, ri = rad.radius_neighbors(packed[:32], sort_results=True)
    own = rad.radius_neighbors(return_distance=False)
    rmm_d, rmm_i = ml.RadiusNeighbors(radius=0.7, metric="minmax").fit(cnt).radius_neighbors(cnt[:32])
    flat = lambda rows: np.concatenate([np.asarray(r) for r in rows])
    # lane chem-graph-3: SVC(kernel='tanimoto') (binary and one-vs-one) and SVR(kernel='minmax')
    # smoke2-trees-neighbors, 2026-11-30: the threshold was 25, but 40 bits at density 0.08 sum to about 3.2, so
    # every label was 0 and SVC rightly refused one class; 3 splits the rows near the mean (rows 5 and 6 are 0)
    yb = (bits[:, :40].sum(1) > 3).astype(np.int64)
    svc = ml.SVC(kernel="tanimoto", C=2.0).fit(packed[:128], yb[:128])
    svo = ml.SVC(kernel="tanimoto").fit(packed[:128], y[:128].astype(np.int64))
    svr = ml.SVR(kernel="minmax", C=3.0).fit(cnt[:128], yt[:128])
    # Harness-only batch rows (the lane's float X is not a fingerprint): the batch declaration below asks
    # the fitted classifier for these rows whole, alone and split
    clf._identity_batch_rows = packed[192:]
    return _fit(dict(nn=_h(nd, ni), jac=_h(jd, ji), clf=_h(clf.predict(packed[:64])),
                     proba=_h(clf.predict_proba(packed[:64])), clw=_h(clw.predict_proba(packed[:64])),
                     reg=_h(reg.predict(cnt[:64])),
                     rad=_h(np.cumsum([len(r) for r in ri]), flat(ri), flat(rd)),
                     rad_own=_h(np.cumsum([len(r) for r in own]), flat(own)),
                     rad_mm=_h(np.cumsum([len(r) for r in rmm_i]), flat(rmm_i), flat(rmm_d)),
                     svc=_h(svc.dual_coef_, svc.support_, svc.support_vectors_, svc.decision_function(packed[128:192])),
                     svo=_h(svo.dual_coef_, svo.predict(packed[128:192])),
                     svr=_h(svr.dual_coef_, svr.support_vectors_, svr.predict(cnt[128:192]))),
                clf, lambda e: (e.predict_proba(e._identity_batch_rows), e.kneighbors(e._identity_batch_rows)[1]),
                model_na="n/a:no-save (save refuses a fingerprint fit by name; the fingerprints are refitted)")


def _neighbors_phenograph_knn(X, n=128, k=12, size=8):
    """`_neighbors_knn_index`'s (n, k) lists over bins of `size` rows by RANK of column 3 (a stable integer argsort:
    exact compares, the same order on every platform), so every bin holds `size` <= k rows on every fixture.

    Lane columns-diverge-1 (2026-12-01): the half-unit bins of `_neighbors_knn_index` depend on column 3's scale; on
    `wide` that column is scaled by 4e-3 (tools/identity_break.py `fixture`), so its 128 rows fell into two bins of 75
    and 53. A node's list then holds the next k - 1 rows of its bin in cyclic order and no two samples list each
    other, so the pruned graph (prune=True keeps mutual edges only) had no edges and the fit refused on every column
    ("the Jaccard graph has no edges"): a refusal correct by design over a degenerate input. Bins by rank keep each
    bin inside every list of its members, so mutual edges exist on every fixture. Bits change for this lane on every
    column together (LANE_REVISIONS, NON_SIZE_REVISIONS)."""
    order = np.argsort(X[:n, 3], kind="stable")
    rank = np.empty(n, dtype=np.int64)
    rank[order] = np.arange(n, dtype=np.int64)
    q = rank // size
    i = np.arange(n, dtype=np.int64)
    keys = (q[None, :] - q[:, None]) ** 2 * n + (i[None, :] - i[:, None]) % n
    return np.ascontiguousarray(np.argsort(keys, axis=1, kind="stable")[:, :k].astype(np.int32))


@lane("x-neighbors-phenograph")
def _(ml, X, yc, yr, Xh=None):
    """PhenoGraph (lane sc-cyto-2, 2026-11-29; RECORD OWED): Louvain on the
    data matrix's own exact kNN (the averaged Jaccard graph, its CSR hashed),
    Leiden on the pruned graph of `_neighbors_phenograph_knn`'s lists as a CSR
    tuple (the self entry ignored), unweighted Leiden, and a size cut that
    labels small communities -1."""
    m = ml.PhenoGraph(k=10, min_cluster_size=3).fit(X[:256])
    knn = _neighbors_phenograph_knn(X)
    kp = np.arange(0, knn.size + 1, knn.shape[1], dtype=np.int32)
    tup = (kp, knn.ravel(), knn.shape[0])
    p = ml.PhenoGraph(clustering_algo="leiden", prune=True, min_cluster_size=0, seed=3).fit(tup)
    u = ml.PhenoGraph(clustering_algo="leiden", use_weights=False, resolution_parameter=0.5,
                      min_cluster_size=0).fit(tup)
    c = ml.PhenoGraph(k=6, min_cluster_size=40).fit_predict(X[:256])
    g = m.graph_
    return _fit(dict(lab=_h(m.labels_), q=_h(np.float32(m.Q_)), nc=_h(np.int64(m.n_communities_)),
                     ip=_h(g.indptr), ix=_h(g.indices), w=_h(g.data),
                     lab_p=_h(p.labels_), q_p=_h(np.float32(p.Q_)), w_p=_h(p.graph_.data),
                     lab_u=_h(u.labels_), q_u=_h(np.float32(u.Q_)), lab_c=_h(c)))


@lane("x-neighbors-svgp")
def _(ml, X, yc, yr, Xh=None):
    m = ml.SVGP(n_inducing=24, kernel_variance=2.0, lengthscale=3.0, noise_variance=0.5).fit(X[:512], yr[:512])
    mean, var = m.predict_f(X[:256])
    return _fit(dict(mean=_h(mean), var=_h(var), qmu=_h(m.q_mu_), qsqrt=_h(m.q_sqrt_), elbo=_h(np.float32(m.elbo_))),
                m, lambda e: e.predict_y(Xh[:256]))



@lane("x-neighbors-gamma-scale")
def _(ml, X, yc, yr, Xh=None):
    """gamma='scale' on the family's EXISTING estimators (SVC, SVR,
    RBFSampler): 1 / (n_features * X.var()) from the exact variance of the
    float32 cells, rounded once (_scale_gamma.scale_gamma, DEVIATION 870).
    The resolved gamma is hashed with each fit, so a host that read other
    gamma bits moves the train column even where the fit would not."""
    c = ml.SVC(C=1.0, kernel="rbf", gamma="scale", max_iter=200).fit(X[:512], yc[:512])
    r = ml.SVR(C=1.0, kernel="rbf", gamma="scale", epsilon=0.1, max_iter=200).fit(X[:512], yr[:512])
    f = ml.RBFSampler(gamma="scale", n_components=32, random_state=1).fit(X[:512])
    # The resolved gammas are read from each model's saved file (`hyper`, binary64:
    # SVC [C, tol, cache_size, gamma], SVR [C, epsilon, tol, cache_size, gamma],
    # RBFSampler [gamma, sigma_, scale_]), the same floats the private `_gamma` and
    # `_params[0]` held, through the public `save`.
    return _fit(dict(svc_decision=_h(c.decision_function(X[512:768])),
                     svc_gamma=_h(np.float64(_saved_fields(c, "hyper")[0][3])),
                     svr_predict=_h(r.predict(X[512:768])), svr_gamma=_h(np.float64(_saved_fields(r, "hyper")[0][4])),
                     rbf_gamma=_h(np.float64(_saved_fields(f, "hyper")[0][0])), rbf_transform=_h(f.transform(X[:256]))),
                c, lambda e: (e.decision_function(Xh[:256]), e.predict(Xh[:256])))


@lane("x-neighbors-svm-weights")
def _(ml, X, yc, yr, Xh=None):
    """sample_weight on SVC and SVR and class_weight on SVC: InitPenalty's
    weighted arm, each row's bound C * cw[y_i] * w_i formed in binary64 and
    rounded once to float32 on the host (_svm_impl._c_rows), then C_vec on
    the device and the per-index bound in smo_oracle_fit. Weights 0.5 to
    2.0 with a zero, so a bound pins an alpha at 0 and others cap it."""
    w = (0.5 + 0.5 * (np.arange(512) % 4)).astype(np.float64)
    w[7] = 0.0
    c = ml.SVC(C=1.0, kernel="rbf", max_iter=200).fit(X[:512], yc[:512], sample_weight=w)
    b = ml.SVC(C=1.0, kernel="rbf", max_iter=200, class_weight="balanced").fit(X[:512], yc[:512])
    d = ml.SVC(C=0.5, kernel="linear", max_iter=200, class_weight={yc[:512].min().item(): 2.0}).fit(X[:512], yc[:512], sample_weight=w)
    r = ml.SVR(C=1.0, kernel="rbf", epsilon=0.1, max_iter=200).fit(X[:512], yr[:512], sample_weight=w)
    return _fit(dict(w_dual=_h(c.dual_coef_), w_support=_h(c.support_), w_decision=_h(c.decision_function(X[512:768])),
                     bal_dual=_h(b.dual_coef_), bal_decision=_h(b.decision_function(X[512:768])),
                     dict_dual=_h(d.dual_coef_), dict_decision=_h(d.decision_function(X[512:768])),
                     svr_dual=_h(r.dual_coef_), svr_predict=_h(r.predict(X[512:768]))),
                c, lambda e: (e.decision_function(Xh[:256]), e.predict(Xh[:256])))


@lane("x-neighbors-svc-sigmoid")
def _(ml, X, yc, yr, Xh=None):
    """SVC(kernel='sigmoid'): the identical linear Gram, then tanh(gamma * K
    + coef0) cell by cell (kernel_methods' tanh_epilogue_kernel on the
    device, the same spelling in smo_oracle_fit on the host)."""
    m = ml.SVC(C=1.0, kernel="sigmoid", gamma=0.05, coef0=-0.5, max_iter=200).fit(X[:512], yc[:512])
    z = ml.SVC(C=0.5, kernel="sigmoid", gamma=0.02, max_iter=200).fit(X[:512], yc[:512])
    return _fit(dict(dual=_h(m.dual_coef_), support=_h(m.support_), decision=_h(m.decision_function(X[512:768])),
                     z_dual=_h(z.dual_coef_), z_decision=_h(z.decision_function(X[512:768]))),
                m, lambda e: (e.decision_function(Xh[:256]), e.predict(Xh[:256])))


@lane("x-neighbors-svr-kernels")
def _(ml, X, yc, yr, Xh=None):
    """SVR(kernel='poly') and SVR(kernel='sigmoid'): the SVC's linear Gram
    and epilogues (DEVIATION 1663's repeated product, identical_tanh), with
    degree and coef0 through the bindings' optional trailing params."""
    p = ml.SVR(C=1.0, kernel="poly", degree=2, gamma=0.05, coef0=1.0, epsilon=0.1, max_iter=200).fit(X[:512], yr[:512])
    s = ml.SVR(C=1.0, kernel="sigmoid", gamma=0.02, coef0=-0.5, epsilon=0.1, max_iter=200).fit(X[:512], yr[:512])
    return _fit(dict(p_dual=_h(p.dual_coef_), p_support=_h(p.support_), p_predict=_h(p.predict(X[512:768])),
                     s_dual=_h(s.dual_coef_), s_predict=_h(s.predict(X[512:768]))),
                p, lambda e: (e.predict(Xh[:256]),))

@lane("x-neighbors-svc-multiclass")
def _(ml, X, yc, yr, Xh=None):
    """SVC with four classes: one-vs-one over the binary solver (six pair
    machines on their rows, gamma on the whole X), scikit-learn's layout
    and orientation (_svm_impl.SVC._fit_ovo); decision_function 'ovo' and
    'ovr', predict by vote and with break_ties, class_weight and
    sample_weight cut to each pair's rows, a linear coef_ per pair."""
    y4 = (yc[:384] + 2 * (X[:384, 5] > 0).astype(np.int32)).astype(np.int32)
    w = (0.5 + 0.5 * (np.arange(384) % 4)).astype(np.float64)
    m = ml.SVC(C=1.0, kernel="rbf", gamma=0.05, max_iter=200).fit(X[:384], y4)
    r = ml.SVC(C=1.0, kernel="rbf", gamma="scale", max_iter=200, decision_function_shape="ovr",
               break_ties=True, class_weight="balanced").fit(X[:384], y4, sample_weight=w)
    li = ml.SVC(C=0.5, kernel="linear", max_iter=200).fit(X[:384], y4)
    return _fit(dict(dual=_h(m.dual_coef_), support=_h(m.support_), intercept=_h(m.intercept_),
                     n_support=_h(m.n_support_), ovo=_h(m.decision_function(X[384:640])),
                     predict=_h(m.predict(X[384:640])),
                     ovr_dual=_h(r.dual_coef_), ovr=_h(r.decision_function(X[384:640])),
                     ovr_predict=_h(r.predict(X[384:640])),
                     coef=_h(li.coef_), linear_predict=_h(li.predict(X[384:640]))),
                r, lambda e: (e.decision_function(Xh[:256]), e.predict(Xh[:256])))

def _neighbors_int_gram(A, B):
    """An integer-valued kernel matrix A B^T, exact in float32 under any
    summation order (every partial sum is an integer below 2^24), so the
    precomputed input is the same bits on every host's NumPy."""
    ai = np.clip(np.rint(A * 2.0), -6, 6).astype(np.int64)
    bi = np.clip(np.rint(B * 2.0), -6, 6).astype(np.int64)
    return (ai @ bi.T).astype(np.float32)


@lane("x-neighbors-krr-options")
def _(ml, X, yc, yr, Xh=None):
    """KernelRidge sample_weight (sqrt(w) on y, K * outer(sw, sw) on the
    device, dual * sw; DEVIATION 1688) and kernel='precomputed' (the given
    matrix copied onto the device in place of the kernel matrix)."""
    w = (0.5 + 0.5 * (np.arange(256) % 4)).astype(np.float64)
    w[3] = 0.0
    y2 = np.stack([yr[:256], yr[:256] * 0.5 + 1.0], axis=1).astype(np.float32)
    m = ml.KernelRidge(alpha=0.5, kernel="rbf", gamma=0.05).fit(X[:256], y2, sample_weight=w)
    # the scalar weight on a bounded kernel: a linear K on the fixtures with
    # large-magnitude columns is not positive definite at alpha 1 in float32
    # (the fit refuses, DEVIATION 1661), which tests the refusal, not the weight
    s = ml.KernelRidge(alpha=1.0, kernel="rbf", gamma=0.05).fit(X[:256], yr[:256], sample_weight=2.0)
    K = _neighbors_int_gram(X[:256], X[:256])
    p = ml.KernelRidge(alpha=1.0, kernel="precomputed").fit(K, yr[:256])
    pw = ml.KernelRidge(alpha=1.0, kernel="precomputed").fit(K, yr[:256], sample_weight=w)
    Kq = _neighbors_int_gram(X[256:384], X[:256])
    return _fit(dict(dual=_h(m.dual_coef_), predict=_h(m.predict(X[256:384])),
                     scalar_dual=_h(s.dual_coef_),
                     pre_dual=_h(p.dual_coef_), pre_predict=_h(p.predict(Kq)),
                     prew_dual=_h(pw.dual_coef_)),
                m, lambda e: (e.predict(Xh[:128]),))

@lane("x-neighbors-svm-precomputed")
def _(ml, X, yc, yr, Xh=None):
    """SVC and SVR kernel='precomputed': the solver's tiles are exact copies
    of the given matrix's cells (gather_cols / slice_cols in KernelCache,
    _kernel_cell on the host); predict reads the cross-kernel's support
    columns. Binary, four-class one-vs-one (each pair's rows and columns)
    and the regressor, on an integer-valued Gram exact on any host."""
    K = _neighbors_int_gram(X[:256], X[:256])
    Kq = _neighbors_int_gram(X[256:384], X[:256])
    y4 = (yc[:256] + 2 * (X[:256, 5] > 0).astype(np.int32)).astype(np.int32)
    b = ml.SVC(C=0.01, kernel="precomputed", max_iter=200).fit(K, yc[:256])
    m = ml.SVC(C=0.01, kernel="precomputed", max_iter=200, decision_function_shape="ovr").fit(K, y4)
    r = ml.SVR(C=0.01, kernel="precomputed", epsilon=0.1, max_iter=200).fit(K, yr[:256])
    # Harness-only query context; SVC.save writes an explicit array schema and
    # does not serialize this attribute. Train/infer/model hashes are unchanged.
    m._identity_batch_basis = X[:256]
    return _fit(dict(dual=_h(b.dual_coef_), support=_h(b.support_), decision=_h(b.decision_function(Kq)),
                     predict=_h(b.predict(Kq)), multi_dual=_h(m.dual_coef_), multi=_h(m.decision_function(Kq)),
                     svr_dual=_h(r.dual_coef_), svr_predict=_h(r.predict(Kq))),
                m, lambda e: (e.decision_function(_neighbors_int_gram(Xh[:128], X[:256])),
                              e.predict(_neighbors_int_gram(Xh[:128], X[:256]))))

@lane("x-neighbors-km-kernels")
def _(ml, X, yc, yr, Xh=None):
    """KernelRidge and Nystroem with scikit-learn's cosine, chi2 and
    additive_chi2 kernels (kernel_matrix.mojo's chi2_cell_kernel and
    cosine_rows_kernel then the pinned GEMM; km_host_oracle restates them).
    The chi2 kernels take |X| (they refuse negative input)."""
    A = np.abs(X[:256]).astype(np.float32)
    A[::5, 1] = np.float32(0.0)                        # x + y == 0 cells take the skip branch
    Aq = np.abs(X[256:384]).astype(np.float32)
    c = ml.KernelRidge(alpha=1.0, kernel="cosine").fit(X[:256], yr[:256])
    h = ml.KernelRidge(alpha=1.0, kernel="chi2", gamma=0.1).fit(A, yr[:256])
    # additive_chi2 is not positive definite (its cells are <= 0): the ridge
    # must dominate its most negative eigenvalue, so the rows are brought to
    # [0, 1] first (a fixture with large-magnitude columns made K + 1e4 I
    # indefinite and the fit refuse, DEVIATION 1661)
    Aa = (A[:64] / np.float32(max(float(A[:64].max()), 1.0))).astype(np.float32)
    a = ml.KernelRidge(alpha=1.0e4, kernel="additive_chi2").fit(Aa, yr[:64])
    n = ml.Nystroem(kernel="chi2", n_components=32, random_state=2).fit(A)
    nc = ml.Nystroem(kernel="cosine", n_components=32, random_state=2).fit(X[:256])
    return _fit(dict(cos_dual=_h(c.dual_coef_), cos_predict=_h(c.predict(X[256:384])),
                     chi2_dual=_h(h.dual_coef_), chi2_predict=_h(h.predict(Aq)),
                     add_dual=_h(a.dual_coef_), add_predict=_h(a.predict(Aq)),
                     ny_chi2=_h(n.transform(Aq)), ny_cos=_h(nc.transform(X[256:384]))),
                c, lambda e: (e.predict(Xh[:128]),))

@lane("x-neighbors-gp-cov")
def _(ml, X, yc, yr, Xh=None):
    """GaussianProcessRegressor.predict(return_cov=True): the full posterior
    covariance k(X, X) - V^T V (gpr_predict_cov_host / gpr_host_predict_cov,
    sample_y's steps before its factorization), with a WhiteKernel on the
    self-kernel diagonal, on two kernels and a shifted target."""
    k = ml.ConstantKernel(1.0) * ml.RBF(1.0) + ml.WhiteKernel(0.1)
    m = ml.GaussianProcessRegressor(kernel=k).fit(X[:256, :4], yr[:256])
    mean, cov = m.predict(X[256:320, :4], return_cov=True)
    # normalize_y=True needs StandardScaler.fit, which has no host binding
    # (an owed CPU gap); the second model
    # takes a shifted target and a second kernel instead
    y = np.ascontiguousarray(yr[:256] + np.float32(50.0)).astype(np.float32)
    k2 = ml.ConstantKernel(4.0) * ml.RBF(0.5) + ml.WhiteKernel(0.05)
    n = ml.GaussianProcessRegressor(kernel=k2, optimizer=None).fit(X[:256, :4], y)
    nmean, ncov = n.predict(X[256:320, :4], return_cov=True)
    return _fit(dict(mean=_h(mean), cov=_h(cov), n_mean=_h(nmean), n_cov=_h(ncov)),
                m, lambda e: e.predict(Xh[:64, :4], return_cov=True))

@lane("x-neighbors-metrics")
def _(ml, X, yc, yr, Xh=None):
    """Brute-force k-NN under canberra, braycurtis, correlation,
    jensenshannon and inner_product (distance_ops.mojo::extra_metric_cell on
    the device and the host); jensenshannon on |X|, whose logs need x >= 0.
    kneighbors for each, a classifier vote and a distance-weighted
    regressor."""
    A = np.abs(X[:512]).astype(np.float32)
    A[::9, 3] = np.float32(0.0)                          # log(0) := 0 cells
    out = {}
    for metric in ("canberra", "braycurtis", "correlation", "jensenshannon", "inner_product"):
        base = A if metric == "jensenshannon" else X[:512]
        q = np.abs(X[512:640]).astype(np.float32) if metric == "jensenshannon" else X[512:640]
        nn = ml.NearestNeighbors(n_neighbors=5, metric=metric).fit(base)
        d, i = nn.kneighbors(q)
        out[metric + "_d"] = _h(d)
        out[metric + "_i"] = _h(i)
    c = ml.KNeighborsClassifier(n_neighbors=7, metric="canberra").fit(X[:512], yc[:512])
    r = ml.KNeighborsRegressor(n_neighbors=7, metric="correlation", weights="distance").fit(X[:512], yr[:512])
    out["clf"] = _h(c.predict(X[512:640]))
    out["reg"] = _h(r.predict(X[512:640]))
    return _fit(out, c, lambda e: (e.predict(Xh[:128]),))

@lane("x-neighbors-svc-probability")
def _(ml, X, yc, yr, Xh=None):
    """SVC probability=True: libsvm's Platt scaling (a 5-fold CV per class
    pair over a SplitMix64 shuffle keyed by random_state, each fold's
    decisions from the binary solver, sigmoid_train, and for three classes
    the pairwise coupling), all host arithmetic binary64 with the portable
    exp/log (_svm_impl.SVC._fit_probability). Binary, weighted three-class,
    and a second seed."""
    y3 = (yc[:192] + (X[:192, 5] > 0.5).astype(np.int32)).astype(np.int32)
    w = (0.5 + 0.5 * (np.arange(192) % 4)).astype(np.float64)
    b = ml.SVC(C=1.0, kernel="rbf", gamma=0.05, max_iter=200, probability=True).fit(X[:192], yc[:192])
    m = ml.SVC(C=1.0, kernel="rbf", gamma=0.05, max_iter=200, probability=True,
               random_state=7).fit(X[:192], y3, sample_weight=w)
    s = ml.SVC(C=0.5, kernel="linear", max_iter=200, probability=True, random_state=11).fit(X[:192], y3)
    return _fit(dict(a=_h(b.probA_), b=_h(b.probB_), proba=_h(b.predict_proba(X[192:320])),
                     log_proba=_h(b.predict_log_proba(X[192:320])),
                     m_a=_h(m.probA_), m_b=_h(m.probB_), m_proba=_h(m.predict_proba(X[192:320])),
                     s_a=_h(s.probA_), s_proba=_h(s.predict_proba(X[192:320]))),
                m, lambda e: (e.predict_proba(Xh[:128]),))

_batch_decl(_rows_calls("score_samples", "predict", sl=slice(0, 256)), "x-neighbors-lof")
_batch_decl(_rows_calls("predict", "decision_function", "predict_proba", sl=slice(0, 256)), "x-neighbors-nearest-centroid")
_batch_decl(_rows_calls("decision_function", "predict", sl=slice(0, 256)), "x-neighbors-ocsvm")
_batch_decl(_rows_calls("transform", sl=slice(0, 128)), "x-neighbors-kpca")

_batch_decl(_rows_calls("transform", sl=slice(0, 256)), "x-neighbors-poly-sketch")
_batch_decl(_rows_calls("transform", sl=slice(0, 256), prep=lambda Xh: np.abs(Xh).astype(np.float32)),
            "x-neighbors-additive-chi2", "x-neighbors-skewed-chi2")
_batch_decl(_rows_calls("predict_proba", "predict", sl=slice(0, 128)),
            "x-neighbors-label-propagation", "x-neighbors-label-spreading")
_batch_decl(_rows_calls("transform", sl=slice(0, 256), prep=_neighbors_holes), "x-neighbors-knn-imputer")
_batch_decl(_rows_calls("predict", sl=slice(0, 256)), "x-neighbors-svgp", "x-neighbors-svr-kernels")
_batch_decl(_rows_calls("predict", sl=slice(0, 128)), "x-neighbors-krr-options", "x-neighbors-km-kernels")
_batch_decl(_rows_calls("decision_function", "predict", sl=slice(0, 256)), "x-neighbors-gamma-scale", "x-neighbors-svm-weights",
            "x-neighbors-svc-sigmoid", "x-neighbors-svc-multiclass")
_batch_decl(_rows_calls("predict_proba", sl=slice(0, 128)), "x-neighbors-svc-probability")

_batch_decl(_rows_calls("predict", sl=slice(0, 128)), "x-neighbors-metrics", revision="expansion-batch-2026-09-28-v1")
_batch_decl("n/a:whole-graph operator (PageRank normalizes transitions and solves over the complete "
            "graph; removing query nodes changes both neighborhoods and the stationary distribution)",
            "x-neighbors-pagerank", revision="expansion-batch-2026-09-28-v1")
_batch_decl("n/a:whole-graph partition (connected components requires edges between all nodes; "
            "a node subset can disconnect the graph and has no held-out prediction API)",
            "x-neighbors-connected-components", revision="expansion-batch-2026-09-28-v1")
_batch_decl("n/a:whole-graph partition (Louvain optimizes graph-wide modularity; node subsets change "
            "the objective and there is no held-out prediction API)", "x-neighbors-louvain", revision="expansion-batch-2026-09-28-v1")
_batch_decl("n/a:whole-graph partition (Leiden optimizes a graph-wide quality; node subsets change "
            "the objective and there is no held-out prediction API)", "x-neighbors-leiden", revision="expansion-batch-2026-09-28-v1")
_batch_decl("n/a:whole-graph function (each node's shared-neighbor edges depend on every other node's "
            "neighbor list; there are no input rows to split)", "x-neighbors-snn", revision="expansion-batch-2026-09-28-v1")
_batch_decl("n/a:whole-graph summary (the group connectivities count edges across the whole graph; there "
            "is no held-out prediction API)", "x-neighbors-paga", revision="expansion-batch-2026-09-28-v1")
_batch_decl("n/a:whole-matrix function (the fingerprint functions answer every query row against a whole "
            "library in one call; there is no fitted model whose rows could be split)", "x-neighbors-fingerprint",
            revision="expansion-batch-2026-09-28-v1")
_batch_decl("n/a:whole-graph function (each point's spatial edges depend on every other point's coordinates; "
            "there are no input rows to split)", "x-neighbors-spatial-neighbors", revision="expansion-batch-2026-09-28-v1")
_batch_decl("n/a:whole-graph statistic (each feature's statistic sums over every cell and every edge of the graph; "
            "there are no input rows to split)", "x-neighbors-spatial-autocorr", revision="expansion-batch-2026-09-28-v1")
_batch_decl("n/a:whole-pattern statistic (each cluster's function counts distances to every other point of the "
            "pattern and the window comes from all points; there are no input rows to split)",
            "x-neighbors-spatial-ripley", revision="expansion-batch-2026-09-28-v1")
_batch_decl("n/a:whole-graph statistic (every count sums over all edges or all pairs of cells; there are no input "
            "rows to split)", "x-neighbors-spatial-nhood", revision="expansion-batch-2026-09-28-v1")


def _neighbors_batch_fp_knn(ml, e, Xh):
    # lane chem-graph-3: the k-NN estimators answer each query row alone (its own (row, chunk) items of the
    # fingerprint search, then its own vote), so the rows are batch-invariant and are checked as such, on
    # fingerprint rows the lane attached (the lane's float Xh is not a fingerprint); was an n/a declaration
    rows = e._identity_batch_rows
    return [_BatchRows("predict_proba", rows, lambda r: (e.predict_proba(r),)),
            _BatchRows("kneighbors", rows, lambda r: tuple(e.kneighbors(r)))]


_batch_decl(_neighbors_batch_fp_knn, "x-neighbors-fingerprint-knn", revision="expansion-batch-2026-09-28-v1")


def _neighbors_batch_gp_cov(ml, e, Xh):
    anchors = np.ascontiguousarray(Xh[:64, :4])
    def evaluate(rows):
        # Keep the second covariance axis FIXED while slicing the first. A
        # naive row probe compares n-by-n with 1-by-1 and is not this claim.
        joined = np.ascontiguousarray(np.concatenate((rows, anchors), axis=0))
        mean, covariance = e.predict(joined, return_cov=True)
        mean, covariance = np.asarray(mean), np.asarray(covariance)
        n = len(rows)
        return mean[:n], np.diag(covariance)[:n], covariance[:n, n:]
    return [_BatchRows("posterior mean/variance and covariance against fixed anchors", anchors, evaluate)]


_batch_decl(_neighbors_batch_gp_cov, "x-neighbors-gp-cov", revision="expansion-batch-2026-09-28-v1")


def _neighbors_batch_svm_precomputed(ml, e, Xh):
    queries = _neighbors_int_gram(Xh[:128], e._identity_batch_basis)
    return [_BatchRows(method, queries, lambda rows, method=method: (getattr(e, method)(rows),))
            for method in ("decision_function", "predict")]


_batch_decl(_neighbors_batch_svm_precomputed, "x-neighbors-svm-precomputed", revision="expansion-batch-2026-09-28-v1")


def _neighbors_radius_fixture():
    """The radius estimators' light fixture (lane radius-est-1): 240 seeded
    float32 points in [0, 1)^3 with one duplicated point (a zero distance:
    the distance weights' row rule), integer labels of three classes, a
    second label column, and float targets; 24 queries, three of them far
    outside the data (no neighbour: the outlier label)."""
    rng = np.random.default_rng(20261129)
    X = rng.random((240, 3), dtype=np.float32)
    X[17] = X[4]
    y = (X[:, 0] * 3.0).astype(np.int64).clip(0, 2)
    y2 = np.stack([y, (X[:, 1] > 0.5).astype(np.int64)], axis=1)
    t = (X[:, 0] + 2.0 * X[:, 2]).astype(np.float32)
    Q = np.ascontiguousarray(np.concatenate([X[:21] + np.float32(0.01), np.full((3, 3), 9.0, np.float32)]))
    return X, y, y2, t, Q


@lane("x-neighbors-radius-estimators")
def _(ml, X, yc, yr, Xh=None):
    """NearestNeighbors.radius_neighbors / radius_neighbors_graph and
    RadiusNeighborsClassifier / RadiusNeighborsRegressor (lane radius-est-1,
    2026-11-29; RECORD OWED): one radius search each, then the ragged vote
    and average of neighbors/radius_vote.mojo on the neighbors table. Rows
    sorted and unsorted, X=None (each point left out of its own row), both
    graph modes; the classifier uniform and distance-weighted (a duplicated
    point plants a zero distance), with outlier_label='most_frequent' on
    queries with no neighbour, two outputs, X=None; the regressor both ways;
    a Tanimoto classifier on packed bits."""
    Xr, y, y2, t, Q = _neighbors_radius_fixture()
    flat = lambda rows: np.concatenate([np.asarray(r) for r in rows])
    lens = lambda rows: np.cumsum([len(r) for r in rows])
    nn = ml.NearestNeighbors(radius=0.2).fit(Xr)
    sd, si = nn.radius_neighbors(Q, sort_results=True)
    own = nn.radius_neighbors(return_distance=False)
    gd = nn.radius_neighbors_graph(mode="distance", sort_results=True)
    gc = nn.radius_neighbors_graph(Q, radius=0.15)
    clf = ml.RadiusNeighborsClassifier(radius=0.2, outlier_label="most_frequent").fit(Xr, y)
    clw = ml.RadiusNeighborsClassifier(radius=0.2, weights="distance", outlier_label="most_frequent").fit(Xr, y)
    cl2 = ml.RadiusNeighborsClassifier(radius=0.25, metric="manhattan", outlier_label=[0, 1]).fit(Xr, y2)
    reg = ml.RadiusNeighborsRegressor(radius=0.2).fit(Xr, t)
    rgw = ml.RadiusNeighborsRegressor(radius=0.2, weights="distance", metric="chebyshev").fit(Xr, t)
    bits = np.random.default_rng(61).random((160, 256)) < 0.1
    bits[9] = bits[3]
    packed = np.ascontiguousarray(np.packbits(bits, axis=1))
    fpc = ml.RadiusNeighborsClassifier(radius=0.85, metric="tanimoto", outlier_label="most_frequent").fit(
        packed, (bits[:, :32].sum(1) % 2).astype(np.int64))
    # lane verify-endpoints-1: radius_neighbors_graph as the k-neighbors estimators inherit it from NearestNeighbors
    # (their own public endpoints, which no part called): queries with distances, and X=None with connectivity
    kgc = ml.KNeighborsClassifier(n_neighbors=3).fit(Xr, y).radius_neighbors_graph(Q, radius=0.15, mode="distance")
    kgr = ml.KNeighborsRegressor(n_neighbors=3).fit(Xr, t).radius_neighbors_graph(radius=0.2)
    return _fit(dict(knn_graph=_h(kgc.indptr, kgc.indices, kgc.data, kgr.indptr, kgr.indices, kgr.data),
                     rows=_h(lens(si), flat(si), flat(sd)), own=_h(lens(own), flat(own)),
                     graph_d=_h(gd.indptr, gd.indices, gd.data), graph_c=_h(gc.indptr, gc.indices, gc.data),
                     clf=_h(clf.predict(Q), clf.predict_proba(Q)), clf_own=_h(clf.predict(None)),
                     clw=_h(clw.predict(Q), clw.predict_proba(Q), clw.predict_proba(Xr[:24])),
                     cl2=_h(cl2.predict(Q), *cl2.predict_proba(Q)),
                     reg=_h(reg.predict(Q[:21]), reg.predict(None)), rgw=_h(rgw.predict(Q[:21])),
                     fp=_h(fpc.predict(packed[:48]), fpc.predict_proba(packed[:48])),
                     # lane audit-verify (2026-11-29): score, the one public method no part reached
                     score=_h(np.float64(clf.score(Xr[:24], y[:24])), np.float64(reg.score(Xr[:24], t[:24])))),
                clf, lambda e: (e.predict_proba(Q),),
                model_na="n/a:no-save (scikit-learn's radius estimators have no save; pickling keeps the fit)")


_batch_decl("n/a:whole-graph partition (PhenoGraph clusters the kNN graph of every row with Louvain or Leiden, "
            "optimizing a graph-wide quality; there are no input rows to split)", "x-neighbors-phenograph")
_batch_decl("n/a:ragged-radius (several radius estimators on the lane's own radius fixture; the ragged neighbour rows, "
            "votes, averages and graphs are parts and no single estimator is handed to the property)",
            "x-neighbors-radius-estimators")

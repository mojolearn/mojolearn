# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The clustering estimators against their pinned fixtures (lanes oracle-G4 and oracle-G4b, 2026-12-04).

checks/oracle_fixtures/cluster/ holds one file per estimator (written once, offline, by tools/oracle/gen_cluster.py;
each file names its reference and version). This check runs each case through the estimator's native driver on the
host column, the RUN its door hands the admitted words to, with the public defaults the fixture does not name:
  * KMeans: `KMeansNativeDriver(kmeans_host_native_v1)` with the request core/kmeans_member.mojo `_fit` builds (init
    from the given array, one restart, no weights); DBSCAN: `DBSCANNativeDriver(dbscan_native_v1[DBSCANHostKernels])`
    with cluster/dbscan_door_run.mojo's checks and `dbscan_fit_request` (the brute neighbourhood);
  * MeanShift and AffinityPropagation: `CentroidFitDriver(cluster_centroid_fit_host_v1)` (no seeds, cluster_all,
    max_iter 300, min_bin_freq 1; damping and the median or scalar preference, max_iter 200, convergence_iter 15,
    seed 0);
  * MiniBatchKMeans and BisectingKMeans: `KMeansVariantsDriver(kmeans_variants_host_v1)` (the given init, one
    restart, max_no_improvement 10, init_size default, tol 0, reassignment_ratio 0.01, seed 0; bisecting: random
    init, max_iter 300, biggest_inertia, tol 1e-4);
  * OPTICS: `OpticsFitDriver(optics_fit_host_v1)` (minkowski p = 2, xi, min_cluster_size = min_samples,
    max_eps = eps = inf, predecessor correction);
  * GaussianMixture and BayesianGaussianMixture: `BgmmDriver(bgmm_native_host_v1)` with mixture/mixture_door_run.mojo's
    entry words (GaussianMixture: plain mode with means_init, the door's ext route; BGMM: the Dirichlet process,
    no priors given, kmeans init, reg_covar 1e-6);
  * HDBSCAN: `HdbscanFitDriver(hdbscan_fit_host_v1)` (euclidean, eom, alpha 1, epsilon 0, min_samples None =
    min_cluster_size);
  * AgglomerativeClustering: single linkage on the Boruvka solver `AggloSolverDriver(hierarchy_solver_host_v1)`, the
    other linkages on the tree `AggloClusterDriver(hierarchy_cluster_host_v1)` (the door's two routes);
  * SpectralClustering: `SpectralDriver(spectral_native_v1[SpectralHostKernels])` on the RBF route (n_init 10,
    n_neighbors 10, eigen_tol 1e-5, seed 0, kmeans assignment);
  * Louvain: x_neighbors/graph_host.mojo `op_louvain` on the dense float32 adjacency (max_level None, threshold 1e-7).
Labels whose numbering is arbitrary are compared after the fixture's canonical renumbering (each cluster by its first
row in index order, noise -1); centers the fixture sorts are sorted here the same way (rows lexicographically). The
files are independent units across the host cores (`check_cases`).

    pixi run mojo run -I . checks/native_tests/oracle_cluster.mojo
"""
from std.math import inf
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered,
)
from cluster.kmeans_native_api import KMeansNativeDriver, KMeansFoldStore, KMeansFitRequest
from cluster.kmeans_native_host import kmeans_host_native_v1
from dbscan.dbscan_native_api import DBSCANNativeDriver, DBSCANFitWorkspace, dbscan_native_v1
from dbscan.dbscan_native_host import DBSCANHostKernels
from cluster.dbscan_door_run import (
    dbscan_fit_request, dbscan_check_x, dbscan_check_eps, dbscan_check_min_samples, DBSCAN_EPS_NN_BRUTE_FORCE,
)
from cluster.kmeans_variants_api import (
    KMeansVariantsDriver, VariantsSpan, VariantsResultSlot, MiniBatchFitRequest, BisectFitRequest,
)
from x_cluster.variants_host import kmeans_variants_host_v1
from x_cluster.cluster_centroid_fit_api import CentroidFitDriver, CentroidFitResultSlot, MeanShiftFitRequest, AffinityFitRequest
from x_cluster.centroid_fit_host import cluster_centroid_fit_host_v1
from x_cluster.optics_fit_api import OpticsFitDriver, OpticsFitRequest, OpticsFitResultSlot
from cluster.cluster_fit_door_run import optics_minkowski_metric
from x_cluster.optics_fit_host import optics_fit_host_v1
from x_cluster.bgmm_native_api import BgmmDriver, BgmmFitRequest, BgmmResultSlot
from mixture.mixture_door_run import bgmm_entry_ints, bgmm_entry_floats
from x_cluster.bgmm_native_host import bgmm_native_host_v1
from hdbscan.hdbscan_fit_api import HdbscanFitDriver, HdbscanFitOptions, HdbscanFitRequest, HdbscanFitPlan
from hdbscan.native_fit_host import hdbscan_fit_host_v1
from hierarchy.agglo_native_api import (
    AggloSolverDriver, AggloClusterDriver, AggloSolverRequest, AggloClusterRequest, AggloSolverScratch,
    AggloClusterScratch,
)
from hierarchy.solver_descriptor_host import hierarchy_solver_host_v1
from hierarchy.cluster_descriptor_host import hierarchy_cluster_host_v1
from spectral.spectral_native_api import (
    SpectralDriver, SpectralInput, SpectralStateView, SpectralFitOptions, SpectralFitRequest, SPECTRAL_GRAPH,
)
from spectral.spectral_affinity_plan import SpectralRBFRequest, spectral_rbf_affinity
from spectral.spectral_preparation_api import (
    SpectralPreparationDriver, SpectralCOOCountRequest, SpectralCOOFillRequest, spectral_preparation_native_v1,
)
from spectral.spectral_preparation_host import SpectralPreparationHost
from x_decomp.descriptor_host import x_decomp_host_v1
from spectral.spectral_native_host import SpectralHostKernels
from spectral.spectral_native_provider import spectral_native_v1
from x_neighbors.graph_host import op_louvain

#: one file per estimator (tools/oracle/gen_cluster.py BUILDERS)
comptime CLUSTER_ORACLE_FILES = 13
#: core/kmeans_member.mojo `_INIT_START`: the starting centers are the given array
comptime _KMEANS_INIT_ARRAY = 2


def _kmeans(c: OracleCase) raises -> List[List[Float64]]:
    var rows = c.word("ROWS", 1)
    var cols = c.word("COLS", 1)
    var k = c.word("K", 1)
    if k > rows:
        raise Error("mojolearn: n_clusters=" + String(k) + " exceeds n_samples=" + String(rows))
    var x = c.ins[0].words.copy()
    var centers = c.ins[1].words.copy()  # refined in place, as the member's copy of its starting words
    var labels = List[Int32](length=rows, fill=Int32(-7))
    var result = KMeansNativeDriver(kmeans_host_native_v1).fit(KMeansFitRequest(Int(x.unsafe_ptr()),
        Int(centers.unsafe_ptr()), Int(labels.unsafe_ptr()), 0, 0, rows, cols, k, 0, c.word("MAX_ITER", 300), 0, 1,
        _KMEANS_INIT_ARRAY, c.word("METRIC", 0), True, c.real("TOL", 0.0), 0.0, KMeansFoldStore()))
    _ = x^
    require(result.finite == 0 and result.range_error == 0, c.label() + ": KMeans fit status")
    var out = List[List[Float64]]()
    var cv = List[Float64]()
    for i in range(k * cols):  # driver-loop: over the centers' words
        cv.append(Float64(centers[i]))
    var lv = List[Float64]()
    for i in range(rows):  # driver-loop: over the labels
        lv.append(Float64(Int(labels[i])))
    out.append(cv^)
    out.append(lv^)
    var inertia: List[Float64] = [result.inertia]
    out.append(inertia^)
    return out^


def _canonical(labels: List[Int32]) -> List[Float64]:
    """Each cluster renumbered by its first row in index order; noise (-1) kept (the fixture's numbering)."""
    var seen_from = List[Int]()
    var seen_to = List[Int]()
    var out = List[Float64](length=len(labels), fill=-1.0)
    for i in range(len(labels)):  # driver-loop: over the rows
        var v = Int(labels[i])
        if v < 0:
            continue
        var to = -1
        for j in range(len(seen_from)):  # small-loop(the clusters seen so far)
            if seen_from[j] == v:
                to = seen_to[j]
        if to < 0:
            to = len(seen_from)
            seen_from.append(v)
            seen_to.append(to)
        out[i] = Float64(to)
    return out^


def _dbscan(c: OracleCase) raises -> List[List[Float64]]:
    var rows = c.word("ROWS", 1)
    var cols = c.word("COLS", 1)
    var eps = c.real("EPS", 0.5)
    var min_samples = c.word("MIN_SAMPLES", 5)
    dbscan_check_eps(eps)
    dbscan_check_min_samples(min_samples)
    var x = c.ins[0].words.copy()
    dbscan_check_x(Int(x.unsafe_ptr()), rows, cols, False, c.word("METRIC", 0))
    var labels = List[Int32](length=rows, fill=Int32(-7))
    var workspace = DBSCANFitWorkspace(rows)
    var request = dbscan_fit_request(Int(x.unsafe_ptr()), Int(labels.unsafe_ptr()), 0, workspace.address(), rows,
        cols, min_samples, 0, 0, DBSCAN_EPS_NN_BRUTE_FORCE, c.word("METRIC", 0), eps)
    _ = DBSCANNativeDriver(dbscan_native_v1[DBSCANHostKernels]).fit(request)
    _ = x^
    var core = List[Float64]()
    for i in range(rows):  # driver-loop: over the core mask
        core.append(1.0 if workspace.core[i] != 0 else 0.0)
    var out = List[List[Float64]]()
    out.append(_canonical(labels))
    out.append(core^)
    return out^


def _span(values: List[Float32]) -> VariantsSpan:
    return VariantsSpan(Int(values.unsafe_ptr()) if len(values) else 0, len(values))


def _narrow(wide: List[Float64]) -> List[Float32]:
    """A float64 fixture input (initial centers) as the float32 words the door admits."""
    var out = List[Float32](length=len(wide), fill=0)
    for i in range(len(wide)):  # driver-loop: over the input's words (admission)
        out[i] = Float32(wide[i])
    return out^


def _f32_out(values: List[Float32], count: Int) -> List[Float64]:
    var out = List[Float64](length=count, fill=0.0)
    for i in range(count):  # driver-loop: over one output's words (a widening copy)
        out[i] = Float64(values[i])
    return out^


def _sorted_rows(values: List[Float32], rows: Int, cols: Int) -> List[Float64]:
    """The rows sorted lexicographically (first column first), the fixture's `np.lexsort(c.T[::-1])` order."""
    var order = List[Int](length=rows, fill=0)
    for r in range(rows):  # small-loop(the centers)
        order[r] = r
    for i in range(rows):  # small-loop(the centers: a selection sort)
        var best = i
        for j in range(i + 1, rows):  # small-loop(the centers)
            var less = False
            for k in range(cols):  # small-loop(the features)
                var a = values[order[j] * cols + k]
                var b = values[order[best] * cols + k]
                if a != b:
                    less = a < b
                    break
            if less:
                best = j
        var t = order[i]
        order[i] = order[best]
        order[best] = t
    var out = List[Float64](length=rows * cols, fill=0.0)
    for r in range(rows):  # small-loop(the centers)
        for k in range(cols):  # small-loop(the features)
            out[r * cols + k] = Float64(values[order[r] * cols + k])
    return out^


def _labels(labels: List[Int32], n: Int, canonical: Bool) -> List[Float64]:
    if canonical:
        return _canonical(labels)
    var out = List[Float64](length=n, fill=0.0)
    for i in range(n):  # driver-loop: over the labels
        out[i] = Float64(Int(labels[i]))
    return out^


def _meanshift(c: OracleCase) raises -> List[List[Float64]]:
    var rows = c.word("ROWS", 1)
    var cols = c.word("COLS", 1)
    var x = c.ins[0].words.copy()
    var result = CentroidFitResultSlot()
    CentroidFitDriver(cluster_centroid_fit_host_v1).meanshift(MeanShiftFitRequest(_span(x), VariantsSpan(0, 0),
        rows, cols, 0, True, 300, False, 1, c.real("BANDWIDTH", 0.0)), result)
    _ = len(x)
    var k = result.storage[0].clusters
    var out = List[List[Float64]]()
    out.append(_sorted_rows(result.storage[0].centers, k, cols))
    out.append(_labels(result.storage[0].labels, rows, True))
    return out^


def _affinity(c: OracleCase) raises -> List[List[Float64]]:
    var rows = c.word("ROWS", 1)
    var cols = c.word("COLS", 1)
    var x = c.ins[0].words.copy()
    var preference = List[Float32]()
    var result = CentroidFitResultSlot()
    # preference mode: 0 the median similarity, 1 the scalar (cluster/cluster_fit_door_run.mojo affinity_fit_request)
    CentroidFitDriver(cluster_centroid_fit_host_v1).affinity(AffinityFitRequest(_span(x), _span(preference), rows,
        cols, False, 1 if c.word("HAS_PREF", 0) != 0 else 0, 200, 15, 0, c.real("DAMPING", 0.5),
        c.real("PREFERENCE", 0.0)), result)
    _ = len(x) + len(preference)
    var m = len(result.storage[0].center_indices)
    var idx = List[Float32](length=m, fill=0)
    for i in range(m):  # small-loop(the exemplars)
        idx[i] = Float32(Int(result.storage[0].center_indices[i]))
    var out = List[List[Float64]]()
    out.append(_sorted_rows(idx, m, 1))
    out.append(_labels(result.storage[0].labels, rows, True))
    return out^


def _minibatch(c: OracleCase) raises -> List[List[Float64]]:
    var rows = c.word("ROWS", 1)
    var cols = c.word("COLS", 1)
    var k = c.word("K", 1)
    var x = c.ins[0].words.copy()
    var init = _narrow(c.ins[1].wide)
    var output = VariantsResultSlot()
    KMeansVariantsDriver(kmeans_variants_host_v1).minibatch_fit(MiniBatchFitRequest(_span(x), _span(init), rows,
        cols, k, c.word("MAX_ITER", 100), c.word("BATCH", 1024), 10, 0, 1, True, 0, False, False, False, 0.0, 0.01),
        output)
    _ = len(x) + len(init)
    var out = List[List[Float64]]()
    out.append(_labels(output.storage[0].labels, rows, True))
    out.append(_f32_out(output.storage[0].centers, k * cols))
    return out^


def _bisecting(c: OracleCase) raises -> List[List[Float64]]:
    var rows = c.word("ROWS", 1)
    var cols = c.word("COLS", 1)
    var k = c.word("K", 1)
    var x = c.ins[0].words.copy()
    var output = VariantsResultSlot()
    KMeansVariantsDriver(kmeans_variants_host_v1).bisect_fit(BisectFitRequest(_span(x), VariantsSpan(0, 0), rows,
        cols, k, 1, True, 300, 0, False, 1e-4), output)
    _ = len(x)
    var out = List[List[Float64]]()
    out.append(_labels(output.storage[0].labels, rows, True))
    out.append(_sorted_rows(output.storage[0].centers, k, cols))
    return out^


def _optics(c: OracleCase) raises -> List[List[Float64]]:
    var rows = c.word("ROWS", 1)
    var cols = c.word("COLS", 1)
    var ms = c.word("MIN_SAMPLES", 5)
    var x = c.ins[0].words.copy()
    var unbounded = inf[DType.float64]()
    var result = OpticsFitResultSlot()
    # method 0: xi (cluster/cluster_fit_door_run.mojo); min_cluster_size None = min_samples; eps None = max_eps
    OpticsFitDriver(optics_fit_host_v1).fit(OpticsFitRequest(_span(x), rows, cols, ms, ms, 0, True,
        optics_minkowski_metric(2.0), unbounded, c.real("XI", 0.05), unbounded), result)
    _ = len(x)
    var ordering = List[Float64](length=rows, fill=0.0)
    for i in range(rows):  # driver-loop: over the ordering
        ordering[i] = Float64(Int(result.storage[0].ordering[i]))
    var out = List[List[Float64]]()
    out.append(ordering^)
    out.append(_f32_out(result.storage[0].reachability, rows))
    out.append(_f32_out(result.storage[0].core_distances, rows))
    out.append(_labels(result.storage[0].labels, rows, True))
    return out^


def _mixture(c: OracleCase, bayesian: Bool) raises -> List[List[Float64]]:
    var rows = c.word("ROWS", 1)
    var cols = c.word("COLS", 1)
    var k = c.word("K", 1)
    var ct = c.word("COV", 0)
    var x = c.ins[0].words.copy()
    var aux = List[Float32]()
    var ints: List[Int]
    var floats: List[Float64]
    if bayesian:
        # BayesianGaussianMixture(n_components, random_state=0, max_iter=1000, tol=1e-8): the Dirichlet process,
        # no prior given (-1), kmeans init (code 0), full covariances
        ints = bgmm_entry_ints(rows, cols, k, True, 1000, 1, 0, 0, False, 0, 0, False, False, 0, 0, 0)
        floats = bgmm_entry_floats(-1.0, -1.0, -1.0, 1e-6, 1e-8, 0.0)
    else:
        # GaussianMixture(covariance_type, means_init, tol, max_iter): plain mode, the means flag
        aux = _narrow(c.ins[1].wide)
        ints = bgmm_entry_ints(rows, cols, k, False, c.word("MAX_ITER", 100), 1, 0, 0, False, 0, ct, False, True,
                               0, 1, 0)
        floats = bgmm_entry_floats(-1.0, -1.0, -1.0, 1e-6, c.real("TOL", 1e-3), 0.0)
    var result = BgmmResultSlot()
    BgmmDriver(bgmm_native_host_v1).fit(BgmmFitRequest(_span(x), _span(aux), ints^, floats^), result)
    _ = len(x) + len(aux)
    ref f = result.storage[0].f
    var out = List[List[Float64]]()
    if bayesian:
        out.append(_labels(result.storage[0].i[0], rows, True))
        out.append(_sorted_rows(f[1], k, cols))
        return out^
    out.append(_f32_out(f[0], k))
    out.append(_f32_out(f[1], k * cols))
    out.append(_f32_out(f[13], len(f[13])))  # the by-type covariances (full k d d, tied d d, diag k d, spherical k)
    out.append(_labels(result.storage[0].i[0], rows, False))
    var lower: List[Float64] = [result.storage[0].s[0]]
    out.append(lower^)
    return out^


def _hdbscan(c: OracleCase) raises -> List[List[Float64]]:
    var rows = c.word("ROWS", 1)
    var cols = c.word("COLS", 1)
    var mcs = c.word("MIN_CLUSTER_SIZE", 5)
    var ms = c.word("MIN_SAMPLES", -1)
    if ms < 0:
        ms = mcs  # min_samples None (bindings/hdbscan_fit_boundary_unpack.mojo)
    var x = c.ins[0].words.copy()
    var labels = List[Int32](length=rows, fill=Int32(-9))
    var core = List[Float32](length=rows, fill=0)
    var probabilities = List[Float32](length=rows, fill=0)
    # euclidean (metric 1), eom (method 0), alpha 1, epsilon 0, no maximum size, no single cluster
    var options = HdbscanFitOptions(rows, cols, ms, mcs, 0, False, 0, 1, False, 1.0, 0.0)
    var request = HdbscanFitRequest(_span(x), VariantsSpan(Int(labels.unsafe_ptr()), rows),
        VariantsSpan(Int(core.unsafe_ptr()), rows), VariantsSpan(Int(probabilities.unsafe_ptr()), rows), options^)
    var plan = HdbscanFitPlan(False)
    # The host image's snapshot of X, as the member does before the fit (hdbscan/hdbscan_member.mojo `_fit_plan`:
    # `capture_host_source` on a host image); without it the host fit refuses "host source snapshot is not
    # prepared" (oracle-1, 2026-12-05).
    plan.capture_host_source(request)
    _ = HdbscanFitDriver(hdbscan_fit_host_v1).fit(request, plan)
    _ = len(x) + len(core)
    var out = List[List[Float64]]()
    out.append(_labels(labels, rows, True))
    out.append(_f32_out(probabilities, rows))
    return out^


def _agglomerative(c: OracleCase) raises -> List[List[Float64]]:
    var rows = c.word("ROWS", 1)
    var cols = c.word("COLS", 1)
    var k = c.word("K", 2)
    var linkage = c.word("LINKAGE", 0)  # core/agglo_native_state.mojo agglo_linkage_code: ward, complete, average, single
    var x = c.ins[0].words.copy()
    var children = List[Int32](length=2 * (rows - 1), fill=Int32(0))
    var labels = List[Int32](length=rows, fill=Int32(-9))
    if linkage == 3:
        # single linkage with the euclidean metric: the door's Boruvka solver route (agglo_predicts)
        var info = AggloSolverScratch()
        _ = AggloSolverDriver(hierarchy_solver_host_v1).fit(AggloSolverRequest(Int(x.unsafe_ptr()),
            Int(children.unsafe_ptr()), Int(labels.unsafe_ptr()), info.address(), rows, cols, k, 1, False))
        _ = info^
    else:
        var distances = List[Float32](length=rows - 1, fill=0)
        var scalars = AggloClusterScratch()
        # the dense full tree cut at k clusters (euclidean metric -1, no connectivity)
        AggloClusterDriver(hierarchy_cluster_host_v1).fit(AggloClusterRequest(Int(x.unsafe_ptr()), 0,
            Int(children.unsafe_ptr()), Int(labels.unsafe_ptr()), Int(distances.unsafe_ptr()), scalars.address(),
            rows * cols, 0, rows, cols, linkage, -1, -1, rows - 1, 0, k, False, 2.0, 0.0))
        _ = len(distances)
        _ = scalars^
    _ = len(x) + len(children)
    var out = List[List[Float64]]()
    out.append(_labels(labels, rows, True))
    return out^


def _spectral(c: OracleCase) raises -> List[List[Float64]]:
    var rows = c.word("ROWS", 1)
    var cols = c.word("COLS", 1)
    var k = c.word("K", 8)
    var x = c.ins[0].words.copy()
    var labels = List[Int32](length=rows, fill=Int32(-9))
    var embedding = List[Float32](length=rows * k, fill=0)
    # The host image's affinity='rbf' route, as the member takes it (spectral/spectral_member.mojo `_fit`, not
    # fused: the host fit entry has no SPECTRAL_CAP_AFFINITY and refuses SPECTRAL_RBF, "generated-affinity fit is
    # unavailable in the host image" (oracle-1, 2026-12-05)): the host column builds exp(-gamma |x_i - x_j|^2) by the
    # one pairwise kernel body's rbf cell (`_rbf_affinity`, spectral_rbf_affinity; audit w530-t4a), the preparation entry turns it into COO triples (`_coo`: exact zeros dropped), and the host
    # fit entry runs SPECTRAL_GRAPH over them.
    var affinity = List[Float32](length=rows * rows, fill=0)
    spectral_rbf_affinity(x_decomp_host_v1, SpectralRBFRequest(Int(x.unsafe_ptr()), Int(affinity.unsafe_ptr()), rows,
        cols, c.real("GAMMA", 1.0), False))
    var prep = SpectralPreparationDriver(spectral_preparation_native_v1[SpectralPreparationHost])
    var nnz = prep.count(SpectralCOOCountRequest(Int(affinity.unsafe_ptr()), rows * rows, False))
    var graph_rows = List[Int32](length=max(nnz, 1), fill=0)
    var graph_columns = List[Int32](length=max(nnz, 1), fill=0)
    var graph_values = List[Float32](length=max(nnz, 1), fill=0)
    var wrote = prep.fill(SpectralCOOFillRequest(Int(affinity.unsafe_ptr()), Int(graph_rows.unsafe_ptr()),
        Int(graph_columns.unsafe_ptr()), Int(graph_values.unsafe_ptr()), rows, rows, nnz, False))
    require(wrote == nnz, c.label() + ": the COO fill wrote " + String(wrote) + " of " + String(nnz) + " entries")
    # n_components = n_clusters, n_init 10, n_neighbors 10, eigen_tol 1e-5, seed 0, no prediction state
    var request = SpectralFitRequest(SpectralInput(0, Int(graph_rows.unsafe_ptr()), Int(graph_columns.unsafe_ptr()),
        Int(graph_values.unsafe_ptr()), SPECTRAL_GRAPH, rows, 0, nnz), Int(labels.unsafe_ptr()),
        Int(embedding.unsafe_ptr()), SpectralStateView(0, 0, 0, 0), SpectralFitOptions(k, k, 10, 10, 1e-5, 0, False))
    var columns = SpectralDriver(spectral_native_v1[SpectralHostKernels]).fit(request)
    _ = len(x) + len(embedding) + len(affinity)
    _ = len(graph_rows) + len(graph_columns) + len(graph_values)  # read through the addresses above
    require(columns == k, c.label() + ": " + String(columns) + " embedding columns")
    var out = List[List[Float64]]()
    out.append(_labels(labels, rows, True))
    return out^


def _louvain(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", 1)
    var a = c.ins[0].words.copy()
    var labels = List[Int32](length=n, fill=Int32(-9))
    var info = List[Float32](length=2, fill=0)  # [modularity, levels]
    op_louvain(Int(a.unsafe_ptr()), Int(labels.unsafe_ptr()), Int(info.unsafe_ptr()), n, 0,
               Float32(c.real("RESOLUTION", 1.0)), Float32(1e-7))
    _ = len(a)
    var out = List[List[Float64]]()
    out.append(_labels(labels, n, True))
    var modularity: List[Float64] = [Float64(info[0])]
    out.append(modularity^)
    return out^


def _run(c: OracleCase) raises -> List[List[Float64]]:
    if c.op == "KMEANS_FIT":
        return _kmeans(c)
    if c.op == "DBSCAN_FIT":
        return _dbscan(c)
    if c.op == "MEANSHIFT_FIT":
        return _meanshift(c)
    if c.op == "AFFINITY_FIT":
        return _affinity(c)
    if c.op == "MINIBATCH_FIT":
        return _minibatch(c)
    if c.op == "BISECTING_FIT":
        return _bisecting(c)
    if c.op == "OPTICS_FIT":
        return _optics(c)
    if c.op == "GMM_FIT":
        return _mixture(c, False)
    if c.op == "BGMM_FIT":
        return _mixture(c, True)
    if c.op == "HDBSCAN_FIT":
        return _hdbscan(c)
    if c.op == "AGGLOMERATIVE_FIT":
        return _agglomerative(c)
    if c.op == "SPECTRAL_FIT":
        return _spectral(c)
    if c.op == "LOUVAIN_FIT":
        return _louvain(c)
    raise Error("unknown clustering operation " + c.op)


def _run_case(c: OracleCase) raises:
    var results = List[List[Float64]]()
    try:
        results = _run(c)
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    if len(c.outs) != len(results):
        raise Error(c.label() + ": " + String(len(c.outs)) + " output slots, the call gives " + String(len(results)))
    for o in range(len(c.outs)):  # small-loop(the case's output slots)
        oracle_check_out(c, o, results[o])


def _cluster_file(unit: Int) raises:
    var paths = oracle_index("cluster")
    var fx = oracle_read(paths[unit], "cluster")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one estimator's cases (each one fit)
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_cluster_oracle() raises:
    var n = len(oracle_index("cluster"))
    require(n == CLUSTER_ORACLE_FILES, "src/checks/oracle_fixtures/cluster/INDEX lists " + String(n) + " files, expected "
            + String(CLUSTER_ORACLE_FILES))
    check_cases("cluster oracle", n, _cluster_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

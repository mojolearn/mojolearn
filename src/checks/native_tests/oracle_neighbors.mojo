# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The neighbors family against its pinned references (lane oracle-G7b, 2026-12-04): k-NN, radius, nearest
centroid, label propagation and spreading (scikit-learn 1.9.1), PageRank (networkx) and connected components
(SciPy), each file written once, offline, by tools/oracle/gen_neighbors.py (its docstring holds the words).

Each case calls the RUN the public method's door hands the admitted words to, on the host column (the CPU image):
  KNN_SEARCH       core/core_host_impl.mojo `knn_search_host` (NB_OP_SEARCH's body; kneighbors: rooted distances)
  KNN_CLASSIFY     `knn_classify_host` (NB_OP_CLASSIFY's body), metric 'minkowski' p = 2 (the estimator default)
  KNN_REGRESS      `knn_regress_host` (NB_OP_REGRESS's body)
  RADIUS           neighbors/radius_run.mojo `radius_count_run`, `radius_fill_run` (the neighbors ops host entry)
                   and `radius_sort_run` (the x_neighbors host image) for sort_results=True
  RADIUS_CLASSIFY  the same search, then neighbors/radius_vote.mojo `radius_vote_host` (outlier label given)
  RADIUS_REGRESS   the same search, then `radius_vote_host` as the regressor
  NC               neighbors/nearest_centroid_run.mojo `nc_fit_count_run`, `nc_fit_priors_run`, `nc_fit_run`,
                   `nc_labels_run`, `nc_decision_run`, `nc_proba_run` (fused entries, as every built image);
                   empirical priors are count / n, the label family's ratio step the door runs on the plan's counts
  LP               neighbors/label_propagation_run.mojo `lp_fit_run`, `lp_query_run` with the words the door's
                   `_lp_fit` admits (kernel 'rbf' is kind 2, the RBF word of `family_svc_xn_kernels`)
  PAGERANK         neighbors/graph_fit_run.mojo `pagerank_fit_run` (dense and CSR requests)
  CC               neighbors/graph_fit_run.mojo `components_run` (dense and CSR requests)
The CSR requests are built here from the fixture's dense adjacency (row-major nonzeros, sorted columns), as the
door admits a scipy.sparse matrix. Every fixture file is a unit across the host cores.

    pixi run mojo run -I . checks/native_tests/oracle_neighbors.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered, widen,
)
from core.hostptr import f32_ptr, i32_ptr, u32_ptr
from neighbors.knn_host_impl import knn_search_host, knn_classify_host, knn_regress_host
from neighbors.knn_host_predict import KNN_HOST_WEIGHTS_UNIFORM, KNN_HOST_WEIGHTS_DISTANCE
from neighbors.neighbors_native_driver import XnDriver
from neighbors.nearest_centroid_plan import NcFitPlan, NcLabelCodes
from neighbors.neighbors_knn_run import knn_metric_code, knn_rbc_metric_code
from neighbors.ops_entry_host import neighbors_ops_host_v1
from neighbors.radius_run import RadiusRequest, radius_count_run, radius_fill_run, radius_sort_run
from neighbors.radius_vote import RnVoteRequest, radius_vote_host
from neighbors.nearest_centroid_run import (
    NcFitRequest, NcQueryRequest, NC_PRIORS_EMPIRICAL, NC_PRIORS_UNIFORM, nc_fit_count_run, nc_fit_priors_run,
    nc_fit_run, nc_labels_run, nc_decision_run, nc_proba_run, nc_proba_wide,
)
from neighbors.label_propagation_run import LpFitRequest, LpQueryRequest, lp_fit_run, lp_query_run
from neighbors.neighbors_semi_run import xn_lp_static_weight
from neighbors.neighbors_graph_run import xn_f32_word
from neighbors.graph_fit_run import PageRankRequest, ComponentsRequest, pagerank_fit_run, components_run
from x_neighbors.native_descriptor_host import xn_native_v1

#: One file per endpoint (gen_neighbors.py BUILDERS).
comptime NEIGHBORS_ORACLE_FILES = 11
#: The RBF kernel word of bindings/mojolearn/_expansion_neighbors.py `_KERNELS["rbf"]` (the door's
#: `family_svc_xn_kernels["rbf"]`).
comptime _RBF = 2


def _metric_name(code: Int) raises -> String:
    if code == 0:
        return String("euclidean")
    if code == 1:
        return String("manhattan")
    if code == 2:
        return String("chebyshev")
    if code == 3:
        return String("minkowski")
    if code == 4:
        return String("cosine")
    raise Error("unknown metric word " + String(code))


def _i32(c: OracleCase, slot: Int) -> List[Int32]:
    """Input slot `slot`'s integer words (codes: exact as float32)."""
    var res = List[Int32](length=len(c.ins[slot].words), fill=0)
    for i in range(len(res)):  # small-loop(a case's codes)
        res[i] = Int32(Int(c.ins[slot].words[i]))
    return res^


def _ints(values: List[Int32], count: Int) -> List[Float64]:
    var res = List[Float64]()
    for i in range(count):  # small-loop(a comparison copy)
        res.append(Float64(values[i]))
    return res^


def _or_empty(values: List[Float64]) -> List[Float64]:
    """An empty CSR side is one -1 word in the fixture."""
    if len(values) > 0:
        return values.copy()
    var res: List[Float64] = [-1.0]
    return res^


# ---------------------------------------------------------------- k-NN


def _knn_search(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", 0)
    var q = c.word("Q", 0)
    var d = c.word("D", 0)
    var k = c.word("K", 0)
    var x = c.ins[0].words.copy()
    var qq = c.ins[1].words.copy()
    var dist = List[Float32](length=q * k, fill=-1.0)
    var ids = List[UInt32](length=q * k, fill=UInt32(0xFFFFFFFF))
    knn_search_host(Int(x.unsafe_ptr()), Int(qq.unsafe_ptr()), f32_ptr(Int(dist.unsafe_ptr())),
                    u32_ptr(Int(ids.unsafe_ptr())), n, q, d, k, True, knn_metric_code(_metric_name(c.word("METRIC", 0))),
                    Float32(c.real("P", 2.0)))
    _ = x^
    _ = qq^
    var got_ids = List[Float64]()
    for i in range(q * k):  # small-loop(a comparison copy)
        got_ids.append(Float64(ids[i]))
    var res = List[List[Float64]]()
    res.append(widen(dist))
    res.append(got_ids^)
    return res^


def _knn_classify(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", 0)
    var q = c.word("Q", 0)
    var d = c.word("D", 0)
    var k = c.word("K", 0)
    var classes = c.word("C", 0)
    var outputs = c.word("OUTPUTS", 1)
    var proba = c.word("PROBA", 0) != 0
    var weights = KNN_HOST_WEIGHTS_DISTANCE if c.word("WEIGHTS", 0) != 0 else KNN_HOST_WEIGHTS_UNIFORM
    var x = c.ins[0].words.copy()
    var qq = c.ins[1].words.copy()
    var y = _i32(c, 2)
    var labels = List[Int32](length=q * outputs, fill=-7)
    var probs = List[Float32](length=q * classes, fill=-1.0)
    var uniq = List[Int32](length=classes * outputs, fill=-7)
    var n_classes = List[Int](length=outputs, fill=classes)
    knn_classify_host(Int(x.unsafe_ptr()), Int(qq.unsafe_ptr()), Int(y.unsafe_ptr()), i32_ptr(Int(labels.unsafe_ptr())),
                      f32_ptr(Int(probs.unsafe_ptr())), i32_ptr(Int(uniq.unsafe_ptr())), n, q, d, k, outputs, proba,
                      n_classes, knn_metric_code("minkowski"), Float32(2.0), weights)
    _ = x^
    _ = qq^
    _ = y^
    for j in range(classes * outputs):  # small-loop(the class sets: codes 0..C-1 per output)
        require(uniq[j] == Int32(j % classes), c.label() + ": class set word " + String(j) + " is " + String(uniq[j]))
    var res = List[List[Float64]]()
    if proba:
        res.append(widen(probs))
    else:
        res.append(_ints(labels, q * outputs))
    return res^


def _knn_regress(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", 0)
    var q = c.word("Q", 0)
    var outputs = c.word("OUTPUTS", 1)
    var weights = KNN_HOST_WEIGHTS_DISTANCE if c.word("WEIGHTS", 0) != 0 else KNN_HOST_WEIGHTS_UNIFORM
    var x = c.ins[0].words.copy()
    var qq = c.ins[1].words.copy()
    var y = c.ins[2].words.copy()
    var pred = List[Float32](length=q * outputs, fill=-1.0)
    knn_regress_host(Int(x.unsafe_ptr()), Int(qq.unsafe_ptr()), Int(y.unsafe_ptr()), f32_ptr(Int(pred.unsafe_ptr())),
                     n, q, c.word("D", 0), c.word("K", 0), outputs, knn_metric_code("minkowski"), Float32(2.0),
                     weights)
    _ = x^
    _ = qq^
    _ = y^
    var res = List[List[Float64]]()
    res.append(widen(pred))
    return res^


# ---------------------------------------------------------------- radius


struct _Csr(Movable):
    """One radius search's CSR: int32 row starts, int32 ids, float32 true distances."""

    var starts: List[Int32]
    var ids: List[Int32]
    var dist: List[Float32]
    var edges: Int

    def __init__(out self, q: Int):
        self.starts = List[Int32](length=q + 1, fill=0)
        self.ids = List[Int32]()
        self.dist = List[Float32]()
        self.edges = 0


def _radius_search(c: OracleCase, metric: Int, sort: Bool) raises -> _Csr:
    var n = c.word("N", 0)
    var q = c.word("Q", 0)
    var x = c.ins[0].words.copy()
    var qq = c.ins[1].words.copy()
    var csr = _Csr(q)
    var request = RadiusRequest(Int(x.unsafe_ptr()), Int(qq.unsafe_ptr()), Int(csr.starts.unsafe_ptr()), n, q,
                                c.word("D", 0), metric, c.real("RADIUS", 0.0), 2.0, False)
    var count = radius_count_run(neighbors_ops_host_v1, request)
    csr.edges = count.edges
    var ids = List[Int32](length=max(csr.edges, 1), fill=-1)
    var dist = List[Float32](length=max(csr.edges, 1), fill=-1.0)
    radius_fill_run(neighbors_ops_host_v1, request, csr.edges, Int(ids.unsafe_ptr()), Int(dist.unsafe_ptr()))
    if sort and csr.edges > 0:
        var sorted_ids = List[Int32](length=csr.edges, fill=-1)
        var sorted_dist = List[Float32](length=csr.edges, fill=-1.0)
        radius_sort_run(XnDriver(xn_native_v1), request, csr.edges, Int(ids.unsafe_ptr()), Int(dist.unsafe_ptr()),
                        Int(sorted_ids.unsafe_ptr()), Int(sorted_dist.unsafe_ptr()))
        # The unsorted words are read by address through the sort: named again after it (AGENTS.md part 6, a
        # local is freed at its last named use). Before (oracle-1, 2026-12-05) the reassignment below was their
        # next mention, so they were freed before the sort ran and its scratch (perm = 0, 1, 2, ..., then the row
        # ids) reused their blocks: the sorted ids came out 0, 1, 2, ... or all zero. The member names them after
        # the sort (core/neighbors_member.mojo: `_ = len(ids) + len(dist) + len(sorted_ids)`).
        _ = len(ids) + len(dist)
        ids = sorted_ids^
        dist = sorted_dist^
    _ = x^
    _ = qq^
    for e in range(csr.edges):  # small-loop(a case's edges: the result copy)
        csr.ids.append(ids[e])
        csr.dist.append(dist[e])
    return csr^


def _radius(c: OracleCase) raises -> List[List[Float64]]:
    var q = c.word("Q", 0)
    # The radius doors resolve the metric by the ball cover's own table (bindings/neighbors_metric_refusals_door.mojo
    # `host_archive_rbc_metric_object` -> `knn_rbc_metric_resolve`: 'euclidean' is L2SqrtUnexpanded), not the
    # brute k-NN table, whose L2SqrtExpanded the index refuses (oracle-1, 2026-12-05: every euclidean radius case
    # raised "the EXPANDED Euclidean tag is refused on this index").
    var csr = _radius_search(c, knn_rbc_metric_code(_metric_name(c.word("METRIC", 0))), c.word("SORT", 0) != 0)
    var res = List[List[Float64]]()
    res.append(_ints(csr.starts, q + 1))
    res.append(_or_empty(_ints(csr.ids, csr.edges)))
    res.append(_or_empty(widen(csr.dist)))
    return res^


def _wide_ids(csr: _Csr) -> List[Int64]:
    """The int64 ids the vote reads (the door widens them, `radius_widen_run`)."""
    var res = List[Int64](length=max(csr.edges, 1), fill=0)
    for e in range(csr.edges):  # small-loop(a case's edges)
        res[e] = Int64(csr.ids[e])
    return res^


def _radius_classify(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", 0)
    var q = c.word("Q", 0)
    var classes = c.word("C", 0)
    var proba = c.word("PROBA", 0) != 0
    var outlier = c.word("OUTLIER", -1)
    var csr = _radius_search(c, knn_rbc_metric_code("euclidean"), False)
    var ids = _wide_ids(csr)
    var dist = csr.dist.copy()
    dist.append(0.0)  # one live word for an empty result
    var codes = _i32(c, 2)
    var labels = List[Int32](length=q, fill=-7)
    var probs = List[Float32](length=q * classes, fill=-1.0)
    var counts = List[Int32](length=q, fill=-7)
    var uniq = List[Int32](length=classes, fill=0)
    for j in range(classes):  # small-loop(the class values: codes 0..C-1)
        uniq[j] = Int32(j)
    var outliers: List[Int32] = [Int32(outlier)]
    var n_classes: List[Int] = [classes]
    var cols: List[Int] = [outlier]
    var req = RnVoteRequest(Int(csr.starts.unsafe_ptr()), Int(ids.unsafe_ptr()), Int(dist.unsafe_ptr()),
                            Int(codes.unsafe_ptr()), Int(labels.unsafe_ptr()), Int(probs.unsafe_ptr()),
                            Int(counts.unsafe_ptr()), Int(uniq.unsafe_ptr()), Int(outliers.unsafe_ptr()), n, q,
                            csr.edges, 1, proba, c.word("WEIGHTS", 0) != 0, False, True, n_classes^, cols^)
    radius_vote_host(req, True)
    _ = csr^
    _ = ids^
    _ = dist^
    _ = codes^
    _ = counts^
    _ = uniq^
    _ = outliers^
    var res = List[List[Float64]]()
    if proba:
        res.append(widen(probs))
    else:
        res.append(_ints(labels, q))
    return res^


def _radius_regress(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", 0)
    var q = c.word("Q", 0)
    var csr = _radius_search(c, knn_rbc_metric_code("euclidean"), False)
    var ids = _wide_ids(csr)
    var dist = csr.dist.copy()
    dist.append(0.0)  # one live word for an empty result
    var targets = c.ins[2].words.copy()
    var pred = List[Float32](length=q, fill=-1.0)
    var counts = List[Int32](length=q, fill=-7)
    var req = RnVoteRequest(Int(csr.starts.unsafe_ptr()), Int(ids.unsafe_ptr()), Int(dist.unsafe_ptr()),
                            Int(targets.unsafe_ptr()), Int(pred.unsafe_ptr()), 0, Int(counts.unsafe_ptr()), 0, 0, n,
                            q, csr.edges, 1, False, c.word("WEIGHTS", 0) != 0, False, False, List[Int](), List[Int]())
    radius_vote_host(req, False)
    _ = csr^
    _ = ids^
    _ = dist^
    _ = targets^
    _ = counts^
    var res = List[List[Float64]]()
    res.append(widen(pred))
    return res^


# ---------------------------------------------------------------- nearest centroid


def _nc(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", 0)
    var d = c.word("D", 0)
    var classes = c.word("C", 0)
    var q = c.word("Q", 0)
    var euclidean = c.word("METRIC", 0) == 0
    var kind = NC_PRIORS_UNIFORM if c.word("PRIORS", 0) == 1 else NC_PRIORS_EMPIRICAL
    var driver = XnDriver(xn_native_v1)
    var x = c.ins[0].words.copy()
    var labels = _i32(c, 1)
    var qq = c.ins[2].words.copy()
    var prior = List[Float64](length=classes, fill=0.0)
    var stats = List[Float32](length=d, fill=0.0)
    var centroids = List[Float32](length=classes * d, fill=0.0)
    var deviations = List[Float32](length=classes * d, fill=0.0)
    var request = NcFitRequest(Int(x.unsafe_ptr()), Int(labels.unsafe_ptr()), n, d, classes, euclidean, kind,
                               c.real("SHRINK", 0.0))
    request.prior = Int(prior.unsafe_ptr())
    request.stats = Int(stats.unsafe_ptr())
    request.centroids = Int(centroids.unsafe_ptr())
    request.deviations = Int(deviations.unsafe_ptr())
    var plan = NcFitPlan(n, d, classes)
    nc_fit_count_run(driver, request, plan)
    if kind == NC_PRIORS_EMPIRICAL:
        for k in range(classes):  # small-loop(the class priors: the label family's ratio step, count / n)
            prior[k] = Float64(plan.wide_counts[k]) / Float64(n)
    else:
        nc_fit_priors_run(request)
    var outcome = nc_fit_run(driver, request, plan)
    require(outcome.status == 0 and not outcome.constant, c.label() + ": the fit refused finite, varying rows")
    _ = plan^
    var query = NcQueryRequest(Int(qq.unsafe_ptr()), Int(centroids.unsafe_ptr()), Int(stats.unsafe_ptr()),
                               Int(prior.unsafe_ptr()), q, d, classes, euclidean, True, False)
    var codes = NcLabelCodes(q)
    require(nc_labels_run(driver, query, codes) == 0, c.label() + ": predict refused finite rows")
    var res = List[List[Float64]]()
    res.append(widen(centroids))
    res.append(widen(stats))
    res.append(prior.copy())
    res.append(widen(deviations))
    res.append(_ints(codes.values, q))
    if euclidean:
        var width = 1 if classes == 2 else classes
        var scores = List[Float32](length=q * width, fill=0.0)
        require(nc_decision_run(driver, query, Int(scores.unsafe_ptr())) == 0, c.label() + ": decision refused")
        res.append(widen(scores))
        if nc_proba_wide(query, False):
            var wide = List[Float64](length=q * classes, fill=0.0)
            require(nc_proba_run(driver, query, Int(wide.unsafe_ptr()), False) == 0, c.label() + ": proba refused")
            res.append(wide^)
        else:
            var probs = List[Float32](length=q * classes, fill=0.0)
            require(nc_proba_run(driver, query, Int(probs.unsafe_ptr()), False) == 0, c.label() + ": proba refused")
            res.append(widen(probs))
    _ = x^
    _ = labels^
    _ = qq^
    _ = codes^
    _ = centroids^  # read through `query` by the decision and proba runs above
    _ = stats^
    _ = prior^
    return res^


# ---------------------------------------------------------------- label propagation / spreading


def _lp(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", 0)
    var d = c.word("D", 0)
    var classes = c.word("C", 0)
    var q = c.word("Q", 0)
    var spreading = c.word("SPREADING", 0) != 0
    var knn = c.word("KNN", 0) != 0
    var k = c.word("K", 0) if knn else 0
    var kind = 0 if knn else _RBF
    var gamma = 0.0 if knn else c.real("GAMMA", 20.0)
    var alpha = c.real("ALPHA", 0.0)
    var weight = xn_lp_static_weight(alpha) if spreading else 1.0
    var alpha_word = xn_f32_word(alpha) if spreading else 0.0
    var driver = XnDriver(xn_native_v1)
    var x = c.ins[0].words.copy()
    var codes = _i32(c, 1)
    var qq = c.ins[2].words.copy()
    var final = List[Float32](length=n * classes, fill=-1.0)
    var trans = List[Int32](length=n, fill=-7)
    var request = LpFitRequest(Int(x.unsafe_ptr()), Int(codes.unsafe_ptr()), Int(final.unsafe_ptr()),
                               Int(trans.unsafe_ptr()), n, d, classes, c.word("MARKER", classes), spreading, knn, k,
                               kind, gamma, False, weight, alpha_word, c.real("TOL", 1e-3), c.word("MAX_ITER", 1000),
                               False)
    var outcome = lp_fit_run(driver, request)
    require(outcome.status == 0, c.label() + ": the fit refused finite rows")
    var proba = List[Float32](length=q * classes, fill=-1.0)
    var predicted = List[Int32](length=q, fill=-7)
    var query = LpQueryRequest(Int(qq.unsafe_ptr()), Int(x.unsafe_ptr()), Int(final.unsafe_ptr()), 0,
                               Int(predicted.unsafe_ptr()), q, n, d, classes, knn, k, kind, gamma, not knn, True,
                               False)
    require(lp_query_run(driver, query) == 0, c.label() + ": predict refused finite rows")
    query.want_labels = False
    query.labels = 0
    query.dst = Int(proba.unsafe_ptr())
    require(lp_query_run(driver, query) == 0, c.label() + ": predict_proba refused finite rows")
    _ = x^
    _ = codes^
    _ = qq^
    var res = List[List[Float64]]()
    res.append(widen(final))
    res.append(_ints(trans, n))
    var iters: List[Float64] = [Float64(outcome.iterations)]
    res.append(iters^)
    res.append(widen(proba))
    res.append(_ints(predicted, q))
    return res^


# ---------------------------------------------------------------- graphs


struct _Graph(Movable):
    """The fixture's dense adjacency and its CSR (row-major nonzeros, sorted columns)."""

    var dense: List[Float32]
    var indptr: List[Int32]
    var indices: List[Int32]
    var vals: List[Float32]

    def __init__(out self, c: OracleCase, n: Int):
        self.dense = c.ins[0].words.copy()
        self.indptr = List[Int32](length=n + 1, fill=0)
        self.indices = List[Int32]()
        self.vals = List[Float32]()
        for i in range(n):  # small-loop(a fixture graph's rows: the CSR conversion the door's admission makes)
            for j in range(n):  # small-loop(one row's columns)
                var v = self.dense[i * n + j]
                if v != 0.0:
                    self.indices.append(Int32(j))
                    self.vals.append(v)
            self.indptr[i + 1] = Int32(len(self.indices))
        self.indices.append(0)  # one live word for an edgeless graph
        self.vals.append(0.0)

    def nnz(self) -> Int:
        return len(self.indices) - 1


def _pagerank(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", 0)
    var csr = c.word("CSR", 0) != 0
    var g = _Graph(c, n)
    var vectors = List[List[Float32]]()
    for s in range(1, len(c.ins)):  # small-loop(the present personalization, dangling and nstart vectors)
        vectors.append(c.ins[s].words.copy())
    var at = 0
    var p = 0
    var dw = 0
    var s0 = 0
    if c.word("HAS_P", 0) != 0:
        p = Int(vectors[at].unsafe_ptr())
        at += 1
    if c.word("HAS_D", 0) != 0:
        dw = Int(vectors[at].unsafe_ptr())
        at += 1
    if c.word("HAS_S", 0) != 0:
        s0 = Int(vectors[at].unsafe_ptr())
        at += 1
    var x = List[Float32](length=max(n, 1), fill=-1.0)
    var request = PageRankRequest(csr, Int(g.indptr.unsafe_ptr()) if csr else 0,
                                  Int(g.indices.unsafe_ptr()) if csr else 0, Int(g.vals.unsafe_ptr()) if csr else 0,
                                  g.nnz() if csr else 0, 0 if csr else Int(g.dense.unsafe_ptr()), Int(x.unsafe_ptr()),
                                  n, p, dw, s0, c.word("MAX_ITER", 100), c.real("TOL", 1e-6),
                                  c.word("BINARY", 0) != 0, c.real("ALPHA", 0.85))
    var got = pagerank_fit_run(XnDriver(xn_native_v1), request)
    require(got[1], c.label() + ": PageRank did not converge in " + String(got[0]) + " iterations")
    _ = g^
    _ = vectors^
    var scores = List[Float64]()
    for i in range(n):  # small-loop(a comparison copy)
        scores.append(Float64(x[i]))
    var res = List[List[Float64]]()
    res.append(scores^)
    return res^


def _components(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", 0)
    var csr = c.word("CSR", 0) != 0
    var g = _Graph(c, n)
    var labels = List[Int32](length=max(n, 1), fill=-7)
    var request = ComponentsRequest(csr, Int(g.indptr.unsafe_ptr()) if csr else 0,
                                    Int(g.indices.unsafe_ptr()) if csr else 0, g.nnz() if csr else 0,
                                    0 if csr else Int(g.dense.unsafe_ptr()), Int(labels.unsafe_ptr()), n, 0)
    var count = components_run(XnDriver(xn_native_v1), request)
    _ = g^
    var res = List[List[Float64]]()
    var one: List[Float64] = [Float64(count)]
    res.append(one^)
    res.append(_ints(labels, n))
    return res^


# ---------------------------------------------------------------- the runner


def _run(c: OracleCase) raises -> List[List[Float64]]:
    if c.op == "KNN_SEARCH":
        return _knn_search(c)
    if c.op == "KNN_CLASSIFY":
        return _knn_classify(c)
    if c.op == "KNN_REGRESS":
        return _knn_regress(c)
    if c.op == "RADIUS":
        return _radius(c)
    if c.op == "RADIUS_CLASSIFY":
        return _radius_classify(c)
    if c.op == "RADIUS_REGRESS":
        return _radius_regress(c)
    if c.op == "NC":
        return _nc(c)
    if c.op == "LP":
        return _lp(c)
    if c.op == "PAGERANK":
        return _pagerank(c)
    if c.op == "CC":
        return _components(c)
    raise Error("unknown neighbors operation " + c.op)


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


def _neighbors_file(unit: Int) raises:
    """Every case of the unit-th fixture; one error naming each failing case."""
    var paths = oracle_index("neighbors")
    var fx = oracle_read(paths[unit], "neighbors")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_neighbors_oracle() raises:
    var n = len(oracle_index("neighbors"))
    require(n == NEIGHBORS_ORACLE_FILES, "src/checks/oracle_fixtures/neighbors/INDEX lists " + String(n)
            + " files, expected " + String(NEIGHBORS_ORACLE_FILES))
    check_cases("neighbors oracle", n, _neighbors_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

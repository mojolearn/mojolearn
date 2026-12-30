# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""LabelPropagation / LabelSpreading RUN: typed requests in, typed results
out.

The boundary (bindings/neighbors_semi_native_door.mojo) admits the public
arguments into these requests, releases the GIL once for each function here
and publishes the results. Nothing in this module imports Python. Every
address in a request is admitted storage the boundary keeps alive through
the call; every intermediate (the label matrices, the graph, the kernel
matrix, the neighbor indices) is native scratch of this module, never a
public array. The operations, their words and their order are the public
method's (the requests are neighbors/neighbors_semi_run.mojo's).
"""
from neighbors.neighbors_native_driver import XnDriver
from neighbors.handed_slot import handed_attribute_home
from neighbors.xn_request_run import (
    XnSteps, xn_f32_at as _f32_at, xn_i32_at as _i32_at, xn_request_run, xn_scratch_f32, xn_scratch_i32,
)
from neighbors.neighbors_semi_run import (
    xn_semi_sqdist_request, xn_semi_knn_select_request, xn_semi_knn_sq_request, xn_lp_knn_graph_request,
    xn_lp_knn_product_request, xn_semi_matmul_request, xn_semi_rbf_request, xn_semi_row_normalize_request,
    xn_semi_row_argmax_request, xn_lp_col_degree_request, xn_lp_laplacian_deg_request,
    xn_lp_labels_request, xn_lp_clamp_request, xn_lp_mode, xn_lp_iterate_knn_request, xn_lp_iterate_request,
    xn_lp_iterations, xn_lp_loop_ns, xn_lp_dense_proba_request,
)

#: the loop op's int32 info words: n_iter_, converged, the loop nanoseconds'
#: low and high halves (x_neighbors/fit_loop_words.mojo XN_LOOP_INFO_WORDS)
comptime _LP_INFO_WORDS = 4


def lp_knn_indices_run(driver: XnDriver, q: Int, r: Int, n: Int, m: Int, d: Int, k: Int, unfused: Bool,
                       status: Int, idx: Int, mut steps: XnSteps) raises:
    """`_XNeighbors._knn_sq(Q, R, k, False)`'s indices into `idx` (n x k
    int32): the fused `knn_sq_tiled`, or `sqdist` then `knn_select` under MOJOLEARN_XN_UNFUSED_KNN. `status`:
    the address of Q's finite status word, answered by the first operation."""
    var dist = steps.f32(n * k)
    if unfused:
        var dmat = steps.f32(n * m)
        _ = xn_request_run(driver, xn_semi_sqdist_request(q, r, dmat, n, m, d, status))
        _ = xn_request_run(driver, xn_semi_knn_select_request(dmat, dist, idx, n, m, k))
    else:
        _ = xn_request_run(driver, xn_semi_knn_sq_request(q, r, dist, idx, n, m, d, k, status))


@fieldwise_init
struct LpFitRequest(Copyable, Movable):
    # `x`: the admitted float32 rows; `codes`: the int32 label codes over
    # every label seen, `marker` the code of the unlabeled marker (the class
    # count when no row is unlabeled). `final` (rows x classes float32) and
    # `labels` (rows int32) receive `label_distributions_` and the
    # transduction's class codes. `knn`: the compact kNN graph (`neighbors`
    # already limited to the row count), else the RBF kernel (`kind`,
    # `gamma`); `raw`: the image keeps the raw affinity (the
    # classical-normalization switch). `weight`: the clamp weight of the
    # label step; `alpha`: the float32 word of the loop (0.0 for
    # propagation). `unfused`: the import-time arm MOJOLEARN_XN_UNFUSED_KNN.
    # TOMBSTONE: MOJOLEARN_XN_OLD_ITEMS (unmeasured old-path arm; the tiled / resident / fused forms are the only forms) deleted 2026-12-02 by lane/owed-deletions; code recoverable at 3758b6481a.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_XN_OLD_ITEMS.patch
    var x: Int
    var codes: Int
    var final: Int
    var labels: Int
    var rows: Int
    var features: Int
    var classes: Int
    var marker: Int
    var spreading: Bool
    var knn: Bool
    var neighbors: Int
    var kind: Int
    var gamma: Float64
    var raw: Bool
    var weight: Float64
    var alpha: Float64
    var tol: Float64
    var max_iter: Int
    var unfused: Bool


struct LpFitOutcome(Copyable, Movable):
    # `status`: X's deferred finite word from the graph's first operation
    # (0 = every word finite; otherwise nothing after it ran). `iterations`:
    # the fitted `n_iter_`. `loop_ns`: the loop region's nanoseconds (the
    # fitted `fit_loop_`, core/fit_loop_clock.mojo).
    var status: Int
    var iterations: Int
    var loop_ns: Int

    def __init__(out self):
        self.status = 0
        self.iterations = 0
        self.loop_ns = 0


def lp_fit_run(driver: XnDriver, request: LpFitRequest) raises -> LpFitOutcome:
    """The fit with host scratch between its operations."""
    var steps = XnSteps()
    return lp_fit_run(driver, request, steps)


def lp_fit_run(driver: XnDriver, request: LpFitRequest, mut steps: XnSteps) raises -> LpFitOutcome:
    """The label matrices, the graph, the resident loop, the final row
    normalization and the transduction codes. `steps`: where the operations leave what the next one reads."""
    var outcome = LpFitOutcome()
    var n = request.rows
    var nc = request.classes
    if steps.there and (n == 0 or nc == 0):
        steps = XnSteps()  # (no label matrix is written: the zeroed host words stand, as before)
    var ld = steps.f32(n * nc)
    var ys = steps.f32(n * nc)
    var unlabeled = steps.i32(n)
    if n != 0 and nc != 0:
        _ = xn_request_run(driver, xn_lp_labels_request(request.codes, ld, ys, unlabeled, n, nc, request.marker,
                                                        request.weight))
    # X's finite test rides behind the upload of the graph's first operation.
    var status = xn_scratch_i32(1)
    var k = request.neighbors
    var cols = 0
    var vals = 0
    var dense = 0
    if request.knn:
        var idx = steps.i32(n * k)
        lp_knn_indices_run(driver, request.x, request.x, n, n, request.features, k, request.unfused,
                           _i32_at(status), idx, steps)
        outcome.status = Int(status[0])
        if outcome.status == 0:
            cols = steps.i32(n * k)
            vals = steps.f32(n * k)
            _ = xn_request_run(driver, xn_lp_knn_graph_request(idx, cols, vals, n, n, k, 1 if request.spreading else 0))
    else:
        var affinity = steps.f32(n * n)
        dense = affinity
        _ = xn_request_run(driver, xn_semi_rbf_request(request.x, request.x, affinity, n, n,
                                                       request.features, request.kind, _i32_at(status),
                                                       request.gamma))
        outcome.status = Int(status[0])
        if outcome.status == 0 and not request.raw:
            dense = steps.f32(n * n)
            if not request.spreading:
                _ = xn_request_run(driver, xn_semi_row_normalize_request(affinity, dense, n, n))
            else:
                var deg = steps.f32(n)
                _ = xn_request_run(driver, xn_lp_col_degree_request(affinity, deg, n))
                _ = xn_request_run(driver, xn_lp_laplacian_deg_request(affinity, deg, dense, n))
    if outcome.status == 0:
        # propagation's static rows: `lp_clamp` with ld as both inputs;
        # spreading's are the label step's.
        var ystatic = ys
        if not request.spreading:
            ystatic = steps.f32(n * nc)
            _ = xn_request_run(driver, xn_lp_clamp_request(ld, unlabeled, ystatic, n, nc))
        # the loop as one resident operation
        var info = xn_scratch_i32(_LP_INFO_WORDS)
        if request.knn:
            _ = xn_request_run(driver, xn_lp_iterate_knn_request(cols, vals, ld, ystatic,
                                                                 unlabeled, _i32_at(info), n, k, nc,
                                                                 request.max_iter, request.spreading, request.tol,
                                                                 request.alpha))
        else:
            _ = xn_request_run(driver, xn_lp_iterate_request(dense, ld, ystatic, unlabeled,
                                                             _i32_at(info), n, nc, request.max_iter,
                                                             xn_lp_mode(request.spreading, request.raw), request.tol,
                                                             request.alpha))
        outcome.iterations = xn_lp_iterations(_i32_at(info))
        outcome.loop_ns = xn_lp_loop_ns(_i32_at(info))
        # `_finish_fit`: the final row normalization, then each row's first maximum
        var last = steps.f32(n * nc) if steps.there else request.final
        _ = xn_request_run(driver, xn_semi_row_normalize_request(ld, last, n, nc))
        if n > 0:
            _ = xn_request_run(driver, xn_semi_row_argmax_request(last, request.labels, n, nc))
        if steps.there:
            handed_attribute_home(steps.route, last, n * nc, request.final)  # label_distributions_
        _ = info^
    _ = steps.done()  # every step is read by the operations above
    _ = status^
    return outcome^


@fieldwise_init
struct LpQueryRequest(Copyable, Movable):
    # `q`: the admitted float32 queries; `fit_x`, `distributions`: the
    # fitted `X_` (fit_rows x features) and `label_distributions_` (fit_rows
    # x classes). `want_labels`: write each row's class code to `labels`
    # (rows int32), else the probabilities to `dst` (rows x classes
    # float32); the other address is 0. `fused`: the bound image carries
    # `lp_dense_proba` (kernel='rbf' only).
    var q: Int
    var fit_x: Int
    var distributions: Int
    var dst: Int
    var labels: Int
    var rows: Int
    var fit_rows: Int
    var features: Int
    var classes: Int
    var knn: Bool
    var neighbors: Int
    var kind: Int
    var gamma: Float64
    var fused: Bool
    var want_labels: Bool
    var unfused: Bool


def lp_query_fused(request: LpQueryRequest) -> Bool:
    """Whether the one-session operation serves: the RBF kernel, the image
    carries it, and no side is empty."""
    return (request.fused and not request.knn and request.rows != 0 and request.fit_rows != 0
            and request.classes != 0)


def lp_query_run(driver: XnDriver, request: LpQueryRequest) raises -> Int:
    """The query with host scratch between its operations."""
    var steps = XnSteps()
    return lp_query_run(driver, request, steps)


def lp_query_run(driver: XnDriver, request: LpQueryRequest, mut steps: XnSteps) raises -> Int:
    """predict_proba or predict's class codes of new rows. Returns the
    queries' deferred finite word; on a non-zero word nothing after the
    first operation ran. `steps`: where the operations of the chain leave what the next one reads."""
    var nq = request.rows
    var n = request.fit_rows
    var c = request.classes
    var status = xn_scratch_i32(1)
    if lp_query_fused(request):
        # The unused output is a one-word placeholder (the descriptor
        # refuses a null address).
        var spare_f = xn_scratch_f32(1)
        var spare_i = xn_scratch_i32(1)
        var proba = _f32_at(spare_f) if request.want_labels else request.dst
        var codes = request.labels if request.want_labels else _i32_at(spare_i)
        _ = xn_request_run(driver, xn_lp_dense_proba_request(request.q, request.fit_x, request.distributions, proba,
                                                             codes, nq, n, request.features, c, request.kind,
                                                             request.want_labels, _i32_at(status), request.gamma))
        var word = Int(status[0])
        _ = spare_f^
        _ = spare_i^
        _ = status^
        return word
    # the operation chain: the weights, their product with the fitted
    # distributions, the row normalization
    var product = steps.f32(nq * c)
    if request.knn:
        var k = request.neighbors
        var idx = steps.i32(nq * k)
        lp_knn_indices_run(driver, request.q, request.fit_x, nq, n, request.features, k, request.unfused,
                           _i32_at(status), idx, steps)
        if status[0] == 0:
            var cols = steps.i32(nq * k)
            var vals = steps.f32(nq * k)
            _ = xn_request_run(driver, xn_lp_knn_graph_request(idx, cols, vals, nq, n, k, 2))
            _ = xn_request_run(driver, xn_lp_knn_product_request(cols, vals, request.distributions, product, nq, n, k,
                                                                 c))
    else:
        var weights = steps.f32(nq * n)
        _ = xn_request_run(driver, xn_semi_rbf_request(request.q, request.fit_x, weights, nq, n,
                                                       request.features, request.kind, _i32_at(status),
                                                       request.gamma))
        if status[0] == 0:
            _ = xn_request_run(driver, xn_semi_matmul_request(weights, request.distributions, product, nq, n, c))
    var word = Int(status[0])
    if word == 0:
        var proba = steps.f32(nq * c) if request.want_labels else request.dst
        _ = xn_request_run(driver, xn_semi_row_normalize_request(product, proba, nq, c))
        if request.want_labels and nq > 0:
            _ = xn_request_run(driver, xn_semi_row_argmax_request(proba, request.labels, nq, c))
    _ = steps.done()  # every step is read by the operations above
    _ = status^
    return word

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Fingerprint similarity RUN (lane chem-graph-1, 2026-11-29): typed
requests in, typed results out, for `tanimoto_similarity`,
`minmax_similarity`, `fingerprint_distances`, `fingerprint_kneighbors` and
`fingerprint_radius_neighbors_graph`.

The boundary (bindings/neighbors_graph_native_door.mojo `_fp_*`) admits the
public arguments into these requests, releases the GIL once around each
function here and publishes the results. Nothing in this module imports
Python. Every address in a request is admitted storage the boundary keeps
alive through the call. The operations are x_neighbors/fp_items.mojo's
(`fp_check`, `fp_pairs`, `fp_knn`, `fp_radius_count`, `fp_radius_emit`).
"""
from neighbors.neighbors_native_driver import XnDriver
from neighbors.xn_request_run import xn_request_run, xn_scratch_i32
from neighbors.neighbors_graph_run import XnOpRequest, xn_i32_word
from x_neighbors.fp_cells import FP_TANIMOTO, FP_MINMAX, fp_chunks

#: The public metric names, in the order of the metric words.
comptime FP_METRIC_NAMES: StaticString = "'tanimoto', 'minmax'"


def fp_metric_word(name: String, caller: String) raises -> Int:
    """The metric word of a lower-cased public metric name, refused by name."""
    if name == "tanimoto" or name == "jaccard":
        return FP_TANIMOTO
    if name == "minmax":
        return FP_MINMAX
    raise Error("ValueError: " + caller + ": metric must be one of " + String(FP_METRIC_NAMES) + ", got '"
                + name + "'")


#: The k-NN estimators' metric codes of the fingerprint metrics (lane
#: chem-graph-2, 2026-11-29): `NearestNeighbors` / `KNeighborsClassifier` /
#: `KNeighborsRegressor(metric='tanimoto' | 'jaccard' | 'minmax')`. Outside
#: every cuVS `DistanceType` value, so no neighbors-table entry ever reads
#: them: the k-NN door resolves them only where `knn_metric_code` returned
#: -1 (the refusal path of every older metric) and routes the fitted model to
#: the fingerprint operations, never to the neighbors table's search.
comptime KNN_DIST_FP_TANIMOTO = 200
comptime KNN_DIST_FP_MINMAX = 201


def fp_knn_metric_code(key: String) -> Int:
    """The k-NN metric code of a lower-cased fingerprint metric name, -1
    for any other name ('jaccard' is scikit-learn's name for the same index
    on boolean rows)."""
    if key == "tanimoto" or key == "jaccard":
        return KNN_DIST_FP_TANIMOTO
    if key == "minmax":
        return KNN_DIST_FP_MINMAX
    return -1


def fp_knn_metric_word(code: Int) -> Int:
    """The fingerprint metric word (`FP_TANIMOTO` / `FP_MINMAX`) of a k-NN
    fingerprint metric code."""
    return FP_MINMAX if code == KNN_DIST_FP_MINMAX else FP_TANIMOTO


def fp_fitted_width_check(caller: String, width: Int, fitted: Int, metric: Int) raises:
    """A query's packed byte (Tanimoto) or feature (MinMax) count is the
    fitted one."""
    if width != fitted:
        var unit = String(" features") if metric == FP_MINMAX else String(" packed bytes")
        raise Error("ValueError: " + caller + ": X has " + String(width) + unit + " per row, but the model was "
                    "fitted on " + String(fitted) + unit + " per row")


def fp_shape_check(caller: String, n: Int, width: Int, what: String) raises:
    """A fingerprint matrix has at least one row and one column."""
    if n < 1 or width < 1:
        raise Error("ValueError: " + caller + ": " + what + " must be a non-empty 2-D array, got shape ("
                    + String(n) + ", " + String(width) + ")")


def fp_width_check(caller: String, x_width: Int, y_width: Int) raises:
    """X and Y rows have the same packed byte (or feature) count."""
    if x_width != y_width:
        raise Error("ValueError: " + caller + ": X has " + String(x_width) + " columns and Y has "
                    + String(y_width) + "; both must hold the same fingerprint length")


def fp_neighbors_check(caller: String, k: Int, available: Int) raises:
    """sklearn's `kneighbors` refusal: 1 <= n_neighbors <= the index rows
    (one fewer when every query row is excluded from its own list)."""
    if k < 1:
        raise Error("ValueError: " + caller + ": Expected n_neighbors > 0. Got " + String(k))
    if k > available:
        raise Error("ValueError: " + caller + ": Expected n_neighbors <= n_samples_fit, but n_neighbors = "
                    + String(k) + ", n_samples_fit = " + String(available))


def fp_radius_check(caller: String, radius: Float64) raises:
    """A radius is a non-negative distance."""
    if not (radius >= 0.0):
        raise Error("ValueError: " + caller + ": radius must be a non-negative number, got "
                    + String(radius))


struct FpRows(Copyable, Movable):
    """The admitted query rows `x` (n of them) and index rows `y` (m; the
    same address when the caller passed no Y), `width` packed bytes
    (Tanimoto) or float32 features (MinMax) per row."""
    var x: Int
    var y: Int
    var n: Int
    var m: Int
    var width: Int
    var metric: Int

    def __init__(out self, x: Int, y: Int, n: Int, m: Int, width: Int, metric: Int):
        self.x = x
        self.y = y
        self.n = n
        self.m = m
        self.width = width
        self.metric = metric


def _fp_counts_check(driver: XnDriver, address: Int, count: Int, caller: String, what: String) raises:
    """MinMax admission of one count matrix on the image: refused when a
    value is negative or not finite."""
    var info = xn_scratch_i32(1)
    _ = xn_request_run(driver, XnOpRequest("fp_check", [address, Int(info.unsafe_ptr())], [count],
                                           List[Float64]()))
    var bad = xn_i32_word(Int(info.unsafe_ptr()), 0)
    _ = info^
    if bad != 0:
        raise Error("ValueError: " + caller + ": " + what + " must hold finite non-negative counts for the "
                    "MinMax index")


def fp_admit_run(driver: XnDriver, rows: FpRows, caller: String) raises:
    """The metric's own admission: the MinMax counts are checked once per
    matrix (the packed bits of Tanimoto need none)."""
    if rows.metric != FP_MINMAX:
        return
    _fp_counts_check(driver, rows.x, rows.n * rows.width, caller, "X")
    if rows.y != rows.x:
        _fp_counts_check(driver, rows.y, rows.m * rows.width, caller, "Y")


def fp_query_admit_run(driver: XnDriver, rows: FpRows, caller: String) raises:
    """A fitted estimator's query (lane chem-graph-3): the index rows are
    the fitted ones, whose MinMax counts the fit checked once, so only the
    query rows are checked, and only when they are not the fitted rows."""
    if rows.metric == FP_MINMAX and rows.x != rows.y:
        _fp_counts_check(driver, rows.x, rows.n * rows.width, caller, "X")


def fp_pairs_run(driver: XnDriver, rows: FpRows, res: Int, dist: Bool, caller: String) raises:
    """The n x m similarity (dist False) or distance matrix into `res`."""
    fp_admit_run(driver, rows, caller)
    _ = xn_request_run(driver, XnOpRequest("fp_pairs", [rows.x, rows.y, res],
                                           [rows.n, rows.m, rows.width, rows.metric, 1 if dist else 0],
                                           List[Float64]()))


def fp_pairs_fitted_run(driver: XnDriver, rows: FpRows, res: Int, dist: Bool, caller: String) raises:
    """`fp_pairs_run` for a fitted estimator's query (lane chem-graph-3, the
    SVM cross-kernel): the index rows are the fitted ones, checked once at
    fit, so only the query rows are admitted (`fp_query_admit_run`)."""
    fp_query_admit_run(driver, rows, caller)
    _ = xn_request_run(driver, XnOpRequest("fp_pairs", [rows.x, rows.y, res],
                                           [rows.n, rows.m, rows.width, rows.metric, 1 if dist else 0],
                                           List[Float64]()))


def fp_knn_run(driver: XnDriver, rows: FpRows, dist: Int, idx: Int, k: Int, exclude_self: Bool,
               caller: String) raises:
    """The k nearest index rows of every query row (distance ascending, the
    lower index on a tie) into `dist` / `idx` (n x k). The boundary has checked k
    (`fp_neighbors_check`) before it sized the outputs."""
    fp_admit_run(driver, rows, caller)
    _ = xn_request_run(driver, XnOpRequest("fp_knn", [rows.x, rows.y, dist, idx],
                                           [rows.n, rows.m, rows.width, rows.metric, k, 1 if exclude_self else 0],
                                           List[Float64]()))


def fp_knn_fitted_run(driver: XnDriver, rows: FpRows, dist: Int, idx: Int, k: Int, caller: String) raises:
    """`fp_knn_run` for a k-NN estimator's query (lane chem-graph-2): the
    index rows are the fitted ones, whose MinMax counts the fit checked once
    (`fp_admit_run`), so only the query rows are checked here; no row is
    left out of its own list."""
    if rows.metric == FP_MINMAX:
        _fp_counts_check(driver, rows.x, rows.n * rows.width, caller, "X")
    _ = xn_request_run(driver, XnOpRequest("fp_knn", [rows.x, rows.y, dist, idx],
                                           [rows.n, rows.m, rows.width, rows.metric, k, 0],
                                           List[Float64]()))


struct FpRadiusOutcome(Movable):
    """The radius result's columns and distances (native scratch, `nnz` of
    them) for PACK to publish; the row offsets went to the caller's indptr."""
    var indices: List[Int32]
    var data: List[Float32]
    var nnz: Int

    def __init__(out self):
        self.indices = List[Int32]()
        self.data = List[Float32]()
        self.nnz = 0


struct FpRadiusPlan(Movable):
    """The counting pass of a radius query (lane chem-graph-3 split it out of
    `fp_radius_run`, unchanged): the per-cell offsets the emit pass reads,
    the total `nnz`, and the pass's radius and self-exclusion words."""
    var off: List[Int32]
    var nnz: Int
    var r32: Float64
    var excl: Int

    def __init__(out self, var off: List[Int32], nnz: Int, r32: Float64, excl: Int):
        self.off = off^
        self.nnz = nnz
        self.r32 = r32
        self.excl = excl


def fp_radius_request_check(caller: String, rows: FpRows, radius: Float64) raises:
    """A radius query's refusals: a non-negative radius, and a pair count the
    int32 offsets of the CSR result can hold."""
    fp_radius_check(caller, radius)
    if rows.n * rows.m > 2147483647:
        raise Error("ValueError: " + caller + ": " + String(rows.n) + " x " + String(rows.m) + " pairs exceed the "
                    "int32 offsets of the CSR result; split the queries")


def fp_radius_cells(rows: FpRows) -> Int:
    """The per-cell offset words of a radius query's counting pass (the plan's `off`): a caller that keeps
    the plan between the two passes itself (core/neighbors_member.mojo's radius queries, audit lane L4e)
    sizes that buffer with this, as `fp_radius_count_run` sizes its own (`xn_scratch_i32`: max(cells, 1))."""
    return rows.n * fp_chunks(rows.n, rows.m)


def fp_radius_count_into(driver: XnDriver, rows: FpRows, indptr: Int, off: Int, radius: Float64,
                         exclude_self: Bool) raises -> Int:
    """`fp_radius_count_run`'s request over the caller's per-cell offsets `off` (`fp_radius_cells` words):
    the row offsets to `indptr`, the total returned. ONE BODY: `fp_radius_count_run` calls this."""
    var info = xn_scratch_i32(1)
    var excl = 1 if exclude_self else 0
    var r32 = Float64(Float32(radius))
    _ = xn_request_run(driver, XnOpRequest("fp_radius_count",
                                           [rows.x, rows.y, off, indptr, Int(info.unsafe_ptr())],
                                           [rows.n, rows.m, rows.width, rows.metric, excl], [r32]))
    var nnz = xn_i32_word(Int(info.unsafe_ptr()), 0)
    _ = info^
    return nnz


def fp_radius_emit_from(driver: XnDriver, rows: FpRows, off: Int, nnz: Int, radius: Float64, exclude_self: Bool,
                        indices: Int, data: Int) raises:
    """`fp_radius_emit_run`'s request over the caller's per-cell offsets `off` (written by
    `fp_radius_count_into` with the same rows, radius and exclusion). ONE BODY: `fp_radius_emit_run` calls this."""
    var excl = 1 if exclude_self else 0
    var r32 = Float64(Float32(radius))
    _ = xn_request_run(driver, XnOpRequest("fp_radius_emit",
                                           [rows.x, rows.y, off, indices, data],
                                           [rows.n, rows.m, rows.width, rows.metric, excl, nnz],
                                           [r32]))


def fp_radius_count_run(driver: XnDriver, rows: FpRows, indptr: Int, radius: Float64,
                        exclude_self: Bool) raises -> FpRadiusPlan:
    """Pass one of a radius query: `fp_radius_count` writes the row offsets
    to `indptr` (n + 1 int32) and the total. The caller has run
    `fp_radius_request_check` and admitted the rows (`fp_admit_run`)."""
    var off = xn_scratch_i32(fp_radius_cells(rows))
    var nnz = fp_radius_count_into(driver, rows, indptr, Int(off.unsafe_ptr()), radius, exclude_self)
    return FpRadiusPlan(off^, nnz, Float64(Float32(radius)), 1 if exclude_self else 0)


def fp_radius_emit_run(driver: XnDriver, rows: FpRows, plan: FpRadiusPlan, indices: Int, data: Int) raises:
    """Pass two: the `plan.nnz` columns (int32, ascending within a row) and
    distances (float32) into the caller's storage at `indices` / `data`. (`plan.r32` is already a float32
    value, so `fp_radius_emit_from` rounds it to itself.)"""
    fp_radius_emit_from(driver, rows, Int(plan.off.unsafe_ptr()), plan.nnz, plan.r32, plan.excl != 0, indices, data)


def fp_radius_run(driver: XnDriver, rows: FpRows, indptr: Int, radius: Float64, exclude_self: Bool,
                  caller: String) raises -> FpRadiusOutcome:
    """Every index row within `radius` (distance <= radius) of every query
    row as a CSR: `fp_radius_count` writes the offsets and the total, the
    result is sized from the total, `fp_radius_emit` fills it."""
    fp_radius_request_check(caller, rows, radius)
    fp_admit_run(driver, rows, caller)
    var out = FpRadiusOutcome()
    var plan = fp_radius_count_run(driver, rows, indptr, radius, exclude_self)
    var nnz = plan.nnz
    out.indices = List[Int32](length=max(nnz, 1), fill=Int32(0))
    out.data = List[Float32](length=max(nnz, 1), fill=Float32(0))
    fp_radius_emit_run(driver, rows, plan, Int(out.indices.unsafe_ptr()), Int(out.data.unsafe_ptr()))
    out.nnz = nnz
    _ = plan^
    return out^

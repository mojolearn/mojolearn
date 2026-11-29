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
from core.neighbors_native_driver import XnDriver
from neighbors.xn_request_run import xn_request_run, xn_scratch_i32
from neighbors.neighbors_graph_run import XnOpRequest, xn_i32_word
from x_neighbors.fp_items import FP_TANIMOTO, FP_MINMAX, fp_chunks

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


def fp_pairs_run(driver: XnDriver, rows: FpRows, res: Int, dist: Bool, caller: String) raises:
    """The n x m similarity (dist False) or distance matrix into `res`."""
    fp_admit_run(driver, rows, caller)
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


def fp_radius_run(driver: XnDriver, rows: FpRows, indptr: Int, radius: Float64, exclude_self: Bool,
                  caller: String) raises -> FpRadiusOutcome:
    """Every index row within `radius` (distance <= radius) of every query
    row as a CSR: `fp_radius_count` writes the offsets and the total, the
    result is sized from the total, `fp_radius_emit` fills it."""
    fp_radius_check(caller, radius)
    if rows.n * rows.m > 2147483647:
        raise Error("ValueError: " + caller + ": " + String(rows.n) + " x " + String(rows.m) + " pairs exceed the "
                    "int32 offsets of the CSR result; split the queries")
    fp_admit_run(driver, rows, caller)
    var out = FpRadiusOutcome()
    var cells = rows.n * fp_chunks(rows.n, rows.m)
    var off = xn_scratch_i32(cells)
    var info = xn_scratch_i32(1)
    var excl = 1 if exclude_self else 0
    var r32 = Float64(Float32(radius))
    _ = xn_request_run(driver, XnOpRequest("fp_radius_count",
                                           [rows.x, rows.y, Int(off.unsafe_ptr()), indptr, Int(info.unsafe_ptr())],
                                           [rows.n, rows.m, rows.width, rows.metric, excl], [r32]))
    var nnz = xn_i32_word(Int(info.unsafe_ptr()), 0)
    out.indices = List[Int32](length=max(nnz, 1), fill=Int32(0))
    out.data = List[Float32](length=max(nnz, 1), fill=Float32(0))
    _ = xn_request_run(driver, XnOpRequest("fp_radius_emit",
                                           [rows.x, rows.y, Int(off.unsafe_ptr()), Int(out.indices.unsafe_ptr()),
                                            Int(out.data.unsafe_ptr())],
                                           [rows.n, rows.m, rows.width, rows.metric, excl, nnz], [r32]))
    out.nnz = nnz
    _ = off^
    _ = info^
    return out^

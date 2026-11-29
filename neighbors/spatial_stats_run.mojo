# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The spatial statistics' RUN (lane spatial-2, 2026-11-29): typed requests in, native results out.

The boundary (bindings/neighbors_spatial_native_door.mojo) admits the public arguments into these requests,
releases the GIL once for the run and publishes the result. Nothing here imports Python. Every input address is
admitted storage the boundary keeps alive through the call; the outputs are native scratch of this module. Each
statistic is one x_neighbors operation (x_neighbors/spatial_stats.mojo).
"""
from core.neighbors_native_driver import XnDriver
from neighbors.xn_request_run import xn_request_run, xn_scratch_f32, xn_scratch_i32
from neighbors.neighbors_graph_run import XnOpRequest, xn_i32_word
from x_neighbors.spatial_autocorr import SA_R_COLS, SA_INFO_WORDS


# ------------------------------------------------------------------ spatial_autocorr
@fieldwise_init
struct AutocorrRunRequest(Copyable, Movable):
    """`spatial_autocorr`: the graph's admitted CSR (indptr n + 1, indices nnz int32, data nnz float32 or 0 for
    unit weights), the admitted values (n x mf float32 C-order rows), the m feature columns (int32), and the
    words of x_neighbors/spatial_autocorr.mojo `AutocorrRequest`."""
    var indptr: Int
    var indices: Int
    var data: Int
    var x: Int
    var cols: Int
    var n: Int
    var nnz: Int
    var mf: Int
    var m: Int
    var mode: Int
    var transform: Bool
    var n_perms: Int
    var seed: Int
    var two_tailed: Bool
    var alternative: Int
    var corr: Int


struct AutocorrOutcome(Movable):
    """The SA_R_COLS x m result values (column-major, rows in the published order) and the order (the feature
    position of each published row)."""
    var values: List[Float32]
    var order: List[Int32]

    def __init__(out self):
        self.values = List[Float32]()
        self.order = List[Int32]()


def spatial_autocorr_run(driver: XnDriver, request: AutocorrRunRequest) raises -> AutocorrOutcome:
    """The `spatial_autocorr` operation; a row of the graph that the image refused comes back as a ValueError
    naming it."""
    var out = AutocorrOutcome()
    out.values = xn_scratch_f32(SA_R_COLS * request.m)
    out.order = xn_scratch_i32(request.m)
    var info = xn_scratch_i32(SA_INFO_WORDS)
    # without weights or feature columns their address words are any valid address (never read)
    var data = request.data if request.data != 0 else request.indptr
    var cols = request.cols if request.cols != 0 else request.indptr
    _ = xn_request_run(driver, XnOpRequest("spatial_autocorr",
        [request.indptr, request.indices, data, request.x, cols, Int(out.values.unsafe_ptr()),
         Int(out.order.unsafe_ptr()), Int(info.unsafe_ptr())],
        [request.n, request.nnz, request.mf, request.m, request.mode, 1 if request.transform else 0,
         request.n_perms, request.seed, 1 if request.two_tailed else 0, request.alternative, request.corr,
         1 if request.data != 0 else 0, 1 if request.cols != 0 else 0],
        List[Float64]()))
    var at = Int(info.unsafe_ptr())
    var bad_col = xn_i32_word(at, 2)
    if bad_col < request.m:
        raise Error("ValueError: spatial_autocorr: genes[" + String(bad_col) + "] is not a column of X (X has "
                    + String(request.mf) + " columns)")
    var bad_span = xn_i32_word(at, 1)
    if bad_span < request.n:
        raise Error("ValueError: spatial_autocorr: the connectivities' indptr is not a valid CSR row span at row "
                    + String(bad_span))
    var bad_row = xn_i32_word(at, 0)
    if bad_row < request.n:
        raise Error("ValueError: spatial_autocorr: row " + String(bad_row) + " of the connectivities has column "
                    "indices out of range, unsorted or repeated; pass a canonical CSR graph (scipy: "
                    "`g.sum_duplicates()`, which also sorts the indices)")
    _ = info^
    return out^

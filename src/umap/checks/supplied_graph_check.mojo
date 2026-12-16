# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UMAP from a supplied graph (lane sc-umap-graph-1, 2026-11-28) on hand-sized
fixtures, under IDENTICAL. Written by the lane; NOT RUN by the lane.

  host (CPU column, `run_host_checks`):
    * ROW: `umap_knn_csr_row` on one row stored out of column order with its
      diagonal: columns [3, 0, 2, 1], distances [5, 0, 2, 2], n 4, k 3. By
      hand the self-first row is [0, 1, 2] with distances [0, 2, 2] (the tie
      at 2 goes to the lower column; the diagonal is skipped; 3 is the
      farthest and is not kept).
    * REFUSALS: a column stored twice, a column past n, a negative distance,
      a NaN distance, too few entries, offsets out of order: each its code.
    * KNN IS THE FIT: on 48 clustered rows, n_neighbors 6, 4 epochs, the
      distances CSR of `host_umap_neighbors_graph` (rows in distance order)
      through `host_umap_fit_from_knn_csr` gives `host_umap_fit_transform`'s
      embedding and fitted graph word for word, unsupervised and with a
      categorical target.
    * CONN IS THE LAYOUT: the connectivities of the same call through
      `host_umap_fit_from_connectivities` give the unsupervised fit's
      embedding word for word.
  device (`run_checks`, a GPU column): `umap_fit_from_knn_csr` and
    `umap_fit_from_connectivities` equal the host words (embedding and
    graph) on 400 clustered rows, and a refused row raises the host's text.

    tools/with_identical_mode.sh pixi run mojo run -I . checks/native_tests/umap_supplied_graph_host_check.mojo
    tools/with_identical_mode.sh pixi run mojo run -I . checks/native_tests/umap_supplied_graph_check.mojo"""

from max.gpu.host import DeviceContext
from std.memory import bitcast
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from umap.params import UMAPParams
from umap.graph_out import UmapFitOut, umap_graph_capacity
from umap.host.umap_oracle import host_umap_neighbors_graph, host_umap_fit_transform
from umap.host.supplied_graph_host import host_umap_fit_from_knn_csr, host_umap_fit_from_connectivities
from umap.supplied_graph import umap_fit_from_knn_csr, umap_fit_from_connectivities
from umap.supplied_graph_cells import (
    SG_I64P, SG_I32P, SG_U32P, SG_F32P, SG_ROW_OK, SG_ROW_OFFSETS, SG_ROW_COLUMNS, SG_ROW_DISTANCE, SG_ROW_TOO_FEW,
    umap_knn_csr_row,
)
from umap.checks.neighbors_graph_check import NgCsr, ng_fixture_clusters, _same_csr
from x_ann.checks.ann_check_fixtures import report


def _same_words(a: List[Float32], b: List[Float32]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if bitcast[DType.uint32](a[i]) != bitcast[DType.uint32](b[i]):
            return False
    return True


def _row_code(var ptr: List[Int64], var cols: List[Int32], var vals: List[Float32], n: Int, k: Int,
              mut knn_i: List[UInt32], mut knn_d: List[Float32]) -> Int:
    """Row 0 of a one-row CSR through the row body."""
    var code = umap_knn_csr_row(SG_I64P(unsafe_from_address=Int(ptr.unsafe_ptr())),
                                SG_I32P(unsafe_from_address=Int(cols.unsafe_ptr())),
                                SG_F32P(unsafe_from_address=Int(vals.unsafe_ptr())),
                                SG_U32P(unsafe_from_address=Int(knn_i.unsafe_ptr())),
                                SG_F32P(unsafe_from_address=Int(knn_d.unsafe_ptr())), 0, n, k, len(cols))
    _ = ptr^
    _ = cols^
    _ = vals^
    return code


def _two(a: Int, b: Int) -> List[Int64]:
    var out: List[Int64] = [0, 0]
    out[0] = Int64(a)
    out[1] = Int64(b)
    return out^


def _cols(a: Int, b: Int) -> List[Int32]:
    var out: List[Int32] = [0, 0]
    out[0] = Int32(a)
    out[1] = Int32(b)
    return out^


def _vals(a: Float32, b: Float32) -> List[Float32]:
    var out: List[Float32] = [0.0, 0.0]
    out[0] = a
    out[1] = b
    return out^


def _row_checks(mut failed: Int) raises:
    var knn_i = List[UInt32](length=3, fill=UInt32(9))
    var knn_d = List[Float32](length=3, fill=Float32(-1.0))
    var hand_cols: List[Int32] = [3, 0, 2, 1]
    var hand_vals: List[Float32] = [5.0, 0.0, 2.0, 2.0]
    var code = _row_code(_two(0, 4), hand_cols^, hand_vals^, 4, 3, knn_i, knn_d)
    var ok = code == SG_ROW_OK and Int(knn_i[0]) == 0 and Int(knn_i[1]) == 1 and Int(knn_i[2]) == 2
    ok = ok and knn_d[0] == Float32(0.0) and knn_d[1] == Float32(2.0) and knn_d[2] == Float32(2.0)
    report("supplied.row.by_hand", ok, failed)
    var rep_cols: List[Int32] = [1, 2, 1]
    var rep_vals: List[Float32] = [1.0, 2.0, 3.0]
    report("supplied.row.repeated_column",
           _row_code(_two(0, 3), rep_cols^, rep_vals^, 4, 3, knn_i, knn_d) == SG_ROW_COLUMNS, failed)
    report("supplied.row.column_past_n",
           _row_code(_two(0, 2), _cols(1, 4), _vals(1.0, 2.0), 4, 3, knn_i, knn_d) == SG_ROW_COLUMNS, failed)
    report("supplied.row.negative_distance",
           _row_code(_two(0, 2), _cols(1, 2), _vals(1.0, -2.0), 4, 3, knn_i, knn_d) == SG_ROW_DISTANCE, failed)
    var nan = bitcast[DType.float32](UInt32(0x7FC00000))
    report("supplied.row.nan_distance",
           _row_code(_two(0, 2), _cols(1, 2), _vals(1.0, nan), 4, 3, knn_i, knn_d) == SG_ROW_DISTANCE, failed)
    report("supplied.row.too_few",
           _row_code(_two(0, 2), _cols(0, 1), _vals(0.0, 1.0), 4, 3, knn_i, knn_d) == SG_ROW_TOO_FEW, failed)
    report("supplied.row.offsets",
           _row_code(_two(2, 1), _cols(1, 2), _vals(1.0, 2.0), 4, 3, knn_i, knn_d) == SG_ROW_OFFSETS, failed)


def _labels(n: Int) -> List[Float32]:
    var t = List[Float32](length=n, fill=Float32(0.0))
    for i in range(n):
        t[i] = Float32(-1.0) if i % 7 == 3 else Float32((i * 3) // n)
    return t^


def _host_fit_checks(mut failed: Int) raises:
    var n = 48
    var d = 3
    var k = 6
    var x = ng_fixture_clusters(n, d)
    var dist = NgCsr(n, n * (k - 1))
    var conn = NgCsr(n, umap_graph_capacity(n, k, 0, k))
    _ = host_umap_neighbors_graph(x, n, d, UMAPParams(n_neighbors=k, n_components=2),
                                  Int(dist.indptr.unsafe_ptr()), Int(dist.indices.unsafe_ptr()),
                                  Int(dist.data.unsafe_ptr()), conn.dst())
    var labels = _labels(n)
    for supervised in range(2):
        var params = UMAPParams(n_neighbors=k, n_components=2, n_epochs=4, random_seed=UInt64(3))
        var target = labels.copy() if supervised == 1 else List[Float32]()
        var kind = 1 if supervised == 1 else 0
        var cap = umap_graph_capacity(n, k, kind, k)
        var want_graph = NgCsr(n, cap)
        var ab = List[Float32](length=2, fill=Float32(0.0))
        var wo = want_graph.dst()
        var want = host_umap_fit_transform(x, n, d, params, List[Float32](), target, kind, 1, 0, Float32(0.5),
                                           wo.indptr, wo.indices, wo.data, Int(ab.unsafe_ptr()))
        var got_graph = NgCsr(n, cap)
        var go = got_graph.dst()
        var got = host_umap_fit_from_knn_csr(Int(dist.indptr.unsafe_ptr()), Int(dist.indices.unsafe_ptr()),
                                             Int(dist.data.unsafe_ptr()), n, dist.nnz(), params, List[Float32](),
                                             target, kind, 1, 0, Float32(0.5),
                                             UmapFitOut(go.indptr, go.indices, go.data, Int(ab.unsafe_ptr())))
        var tag = String("categorical") if supervised == 1 else String("unsupervised")
        report("supplied.knn." + tag + ".is_the_fit", _same_words(got, want) and _same_csr(got_graph, want_graph),
               failed)
        if supervised == 0:
            var layout = host_umap_fit_from_connectivities(Int(conn.indptr.unsafe_ptr()),
                                                           Int(conn.indices.unsafe_ptr()), Int(conn.data.unsafe_ptr()),
                                                           n, conn.nnz(), params, List[Float32](), UmapFitOut.none())
            report("supplied.conn.is_the_layout", _same_words(layout, want), failed)
        _ = ab^
    _ = dist^
    _ = conn^
    _ = x^


def run_host_checks() raises:
    comptime assert GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL, "run under tools/with_identical_mode.sh"
    var failed = 0
    _row_checks(failed)
    _host_fit_checks(failed)
    if failed > 0:
        raise Error("supplied_graph_check (host): FAILED " + String(failed))
    print("supplied_graph_check (host): ALL OK")


def run_checks() raises:
    """The device column against the host column, word for word."""
    comptime assert GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL, "run under tools/with_identical_mode.sh"
    var failed = 0
    var ctx = DeviceContext()
    var n = 400
    var d = 5
    var k = 6
    var x = ng_fixture_clusters(n, d)
    var dist = NgCsr(n, n * (k - 1))
    var conn = NgCsr(n, umap_graph_capacity(n, k, 0, k))
    _ = host_umap_neighbors_graph(x, n, d, UMAPParams(n_neighbors=k, n_components=2),
                                  Int(dist.indptr.unsafe_ptr()), Int(dist.indices.unsafe_ptr()),
                                  Int(dist.data.unsafe_ptr()), conn.dst())
    var params = UMAPParams(n_neighbors=k, n_components=2, n_epochs=4, random_seed=UInt64(3))
    var cap = umap_graph_capacity(n, k, 0, k)
    var hg = NgCsr(n, cap)
    var gg = NgCsr(n, cap)
    var none = List[Float32]()
    var h = host_umap_fit_from_knn_csr(Int(dist.indptr.unsafe_ptr()), Int(dist.indices.unsafe_ptr()),
                                       Int(dist.data.unsafe_ptr()), n, dist.nnz(), params, none, none, 0, 1, 0,
                                       Float32(0.5), hg.dst())
    var g = umap_fit_from_knn_csr(ctx, Int(dist.indptr.unsafe_ptr()), Int(dist.indices.unsafe_ptr()),
                                  Int(dist.data.unsafe_ptr()), n, dist.nnz(), params, none, none, 0, 1, 0,
                                  Float32(0.5), gg.dst())
    ctx.synchronize()
    report("supplied.knn.device_is_host", _same_words(g, h) and _same_csr(gg, hg), failed)
    var hl = host_umap_fit_from_connectivities(Int(conn.indptr.unsafe_ptr()), Int(conn.indices.unsafe_ptr()),
                                               Int(conn.data.unsafe_ptr()), n, conn.nnz(), params, none,
                                               UmapFitOut.none())
    var gl = umap_fit_from_connectivities(ctx, Int(conn.indptr.unsafe_ptr()), Int(conn.indices.unsafe_ptr()),
                                          Int(conn.data.unsafe_ptr()), n, conn.nnz(), params, none, UmapFitOut.none())
    ctx.synchronize()
    report("supplied.conn.device_is_host", _same_words(gl, hl), failed)
    # a refused row: the device names the same row and kind as the host
    dist.data[7] = Float32(-1.0)
    var host_text = String("")
    var device_text = String("")
    try:
        _ = host_umap_fit_from_knn_csr(Int(dist.indptr.unsafe_ptr()), Int(dist.indices.unsafe_ptr()),
                                       Int(dist.data.unsafe_ptr()), n, dist.nnz(), params, none, none, 0, 1, 0,
                                       Float32(0.5), UmapFitOut.none())
    except e:
        host_text = String(e)
    try:
        _ = umap_fit_from_knn_csr(ctx, Int(dist.indptr.unsafe_ptr()), Int(dist.indices.unsafe_ptr()),
                                  Int(dist.data.unsafe_ptr()), n, dist.nnz(), params, none, none, 0, 1, 0,
                                  Float32(0.5), UmapFitOut.none())
    except e:
        device_text = String(e)
    report("supplied.knn.refusal_is_host", host_text.byte_length() > 0 and host_text == device_text, failed)
    _ = dist^
    _ = conn^
    _ = x^
    if failed > 0:
        raise Error("supplied_graph_check (device): FAILED " + String(failed))
    print("supplied_graph_check (device): ALL OK")

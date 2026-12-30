"""Compact k-NN connectivity graph, with the dense graph's exact cell order.

Rows contain k slots, sorted by column. Duplicates and missing neighbors
become -1 padding. No n-by-m storage or scan, including graph normalization.
"""
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn.

from std.atomic import Atomic
from core.host_finite_scan import host_all_finite_f32
from checks.numerics import ftz, identical_div, identical_mul_add
from x_neighbors.items import FP, IP
from spectral.lap_cells import lap_sqrt_one, lap_scale_div


# THE GRAPH'S TWO STEPS (lane w1149: it was built by a serial walk over the rows on the host, on both columns). Each is one
# item a row, run by the column's own operation: x_neighbors/iter_host.mojo and x_neighbors/iter_device.mojo
# `op_lp_knn_graph`. variant: 0 row-normalized propagation, 1 spreading, 2 prediction.
def lp_knn_graph_admit(n: Int, m: Int, variant: Int) raises:
    if variant < 0 or variant > 2 or (variant != 2 and n != m):
        raise Error("lp_knn_graph: invalid variant or non-square fit graph")


def lp_knn_graph_refuse(outside: Int32) raises:
    if outside != Int32(0):
        raise Error("lp_knn_graph: neighbor outside reference rows")


def lp_knn_row_item(i: Int, idx: IP, cols: IP, vals: FP, deg: IP, outside: IP, m: Int, k: Int, variant: Int):
    """Row i's neighbours in the order of their numbers, each once, -1 and 0 behind them, with the values of variants 0 and 2.
    Of variant 1 the in-degrees (`deg`, m counts, zero before): one integer add per edge, the same total in any order.
    `outside`: 1 when a number is not one of the m rows (every writer stores the same 1)."""
    var count = 0
    for e in range(k):
        cols.unsafe_store(i * k + e, Int32(-1))
        vals.unsafe_store(i * k + e, Float32(0))
    for e in range(k):
        var j = Int(idx.unsafe_load(i * k + e))
        if j < 0:
            continue
        if j >= m:
            outside.unsafe_store(0, Int32(1))
            continue
        var at = 0
        while at < count and Int(cols.unsafe_load(i * k + at)) < j:
            at += 1
        if at < count and Int(cols.unsafe_load(i * k + at)) == j:
            continue
        var end = count
        while end > at:
            cols.unsafe_store(i * k + end, cols.unsafe_load(i * k + end - 1))
            end -= 1
        cols.unsafe_store(i * k + at, Int32(j))
        count += 1
        if variant == 1 and i != j:
            # the in-degree col_degree_item takes of the dense 0 / 1 graph through the Laplacian's one body (lap_degree
            # less the diagonal)
            _ = Atomic[Int32].fetch_add(deg.unsafe_offset(j), Int32(1))
    if variant == 1:
        return
    # TOMBSTONE: MOJOLEARN_C43_RESIDENT_NORMALIZATION (unmeasured opt-in arm: raw affinity graph with resident row normalization; non-owner sites) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at 35bdee28db.
    # Restore: git apply experiments/removed/MOJOLEARN_C43_RESIDENT_NORMALIZATION.expdel2-15-cluster.patch; record in docs/TOMBSTONES.md.
    var value = Float32(1)
    if variant == 0 and count > 0:
        value = ftz(identical_div(value, Float32(count)))
    for e in range(count):
        vals.unsafe_store(i * k + e, value)


def lp_knn_scale_item(i: Int, cols: IP, vals: FP, deg: IP, k: Int):
    """Variant 1's values, once every row of `lp_knn_row_item` has counted."""
    for e in range(k):
        var j = Int(cols.unsafe_load(i * k + e))
        if j < 0:
            break
        var value = Float32(0)
        if i != j:
            # the Laplacian's one body (spectral/lap_cells.mojo): sqrt with zero to one, SciPy's division
            # scale (the column's scale first), the cells ls_laplacian_deg_item uses on the dense graph
            var wi = lap_sqrt_one[DType.float32](Float32(deg.unsafe_load(i)))
            var wj = lap_sqrt_one[DType.float32](Float32(deg.unsafe_load(j)))
            value = lap_scale_div(Float32(1), wi, wj)
        vals.unsafe_store(i * k + e, value)


def lp_knn_finite(x: FP, count: Int) -> Bool:
    # parallel: the one host finite scan (was a serial bits loop over m x c)
    return host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(x)), count)


def lp_knn_product_item(t: Int, cols: IP, vals: FP, x: FP, res: FP,
                        n: Int, m: Int, k: Int, c: Int, finite: Bool):
    var i = t // c
    var j = t % c
    var acc = Float32(0)
    # TOMBSTONE: MOJOLEARN_C43_RESIDENT_NORMALIZATION (unmeasured opt-in arm: raw affinity graph with resident row normalization; non-owner sites) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at 35bdee28db.
    # Restore: git apply experiments/removed/MOJOLEARN_C43_RESIDENT_NORMALIZATION.expdel2-15-cluster.patch; record in docs/TOMBSTONES.md.
    if finite:
        for e in range(k):
            var p = Int(cols.unsafe_load(i * k + e))
            if p < 0:
                break
            var a = ftz(vals.unsafe_load(i * k + e))
            if a != Float32(0):
                acc = ftz(identical_mul_add(a, ftz(x.unsafe_load(p * c + j)), acc))
    else:
        # Preserve dense IEEE 0*NaN/Inf behavior without allocating dense G.
        var e = 0
        for p in range(m):
            var a = Float32(0)
            if e < k and Int(cols.unsafe_load(i * k + e)) == p:
                a = ftz(vals.unsafe_load(i * k + e))
                e += 1
            acc = ftz(identical_mul_add(a, ftz(x.unsafe_load(p * c + j)), acc))
    res.unsafe_store(t, acc)

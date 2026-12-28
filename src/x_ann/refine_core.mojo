# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""refine: exact re-ranking of candidate neighbors (lane/algos-ann, pass 1).

Reference: cuVS `cpp/src/neighbors/refine/refine_device.cuh` /
`refine.cuh` (squared L2 of each candidate, then select_k). Here one query
per cell: the ascending fused square sum per candidate (an id < 0 is a
padding slot and is skipped, as their kOutOfBoundsRecord is), and a sorted
insertion under (distance, id), so equal distances resolve by id whatever
order the candidates arrive in (DEVIATION 5850)."""

from checks.numerics import ftz, identical_mul_add, identical_sqrt
from neighbors.impl.distance.detail.distance_cells import inner_product_core, l2_unexp_core  # the one distance body (audit w530-t3a)
from x_ann.ivf_pq_core import F32P, I32P, pq_inf, pq_insert

#: the metric word of ANN_OP_REFINE: 0 the squared distance, 1 its root, 2 the inner product
comptime REFINE_INNER_PRODUCT = 2


@always_inline
def refine_cell[INNER: Bool = False](
    qi: Int, x: F32P, n: Int, d: Int, queries: F32P, cand: I32P, k0: Int, k: Int,
    out_d: F32P, out_i: I32P, root: Int = 0,
):
    """INNER (cuVS' InnerProduct): the k largest inner products, the largest
    first, equal ones by id: the negated products take the squared distances'
    selection, and a slot no candidate fills holds -inf.

    `root` (lane apple-fast-py2mojo-cluster: `refine(metric='euclidean')`
    took the root in Python with numpy): each kept distance becomes its
    correctly rounded square root (`identical_sqrt`) after the selection, so
    the ids and their order are the squared metric's."""
    var base = qi * k
    for s in range(k):
        out_d.unsafe_store(base + s, pq_inf())
        out_i.unsafe_store(base + s, Int32(-1))
    for t in range(k0):
        var v = Int(cand.unsafe_load(qi * k0 + t))
        if v < 0 or v >= n:
            continue
        # a repeated candidate is scored once: skip it if an earlier slot names it
        var dup = False
        for u in range(t):
            if Int(cand.unsafe_load(qi * k0 + u)) == v:
                dup = True
                break
        if dup:
            continue
        var acc = Float32(0.0)
        for c in range(d):
            comptime if INNER:
                acc = inner_product_core(
                    acc, ftz(queries.unsafe_load(qi * d + c)), ftz(x.unsafe_load(v * d + c)))
            else:
                acc = l2_unexp_core(  # the one distance body (audit w530-t3a)
                    acc, ftz(queries.unsafe_load(qi * d + c)), ftz(x.unsafe_load(v * d + c)))
        pq_insert(k, base, -acc if INNER else acc, Int32(v), out_d, out_i)
    comptime if INNER:
        for s in range(k):
            out_d.unsafe_store(base + s, Float32(0.0) - out_d.unsafe_load(base + s))
    if not INNER and root != 0:
        for s in range(k):
            out_d.unsafe_store(base + s, identical_sqrt(out_d.unsafe_load(base + s)))

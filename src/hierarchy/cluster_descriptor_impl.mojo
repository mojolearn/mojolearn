# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Transport only: reuse agglo_entry and its existing host/device operations.
from std.memory import unsafe_memcpy
from core.hostptr import read_f32, read_i32, f32_ptr, i32_ptr, f64_ptr
from x_cluster.entries import agglo_entry
from x_cluster.ops import ClusterOps
from hierarchy.cluster_descriptor_schema import hierarchy_cluster_validate_buffers


def hierarchy_cluster_nearest[O: ClusterOps](mut ops: O, xs: Int, a: List[Int], p: List[Int]) raises -> Int:
    """HIERARCHY_CLUSTER_NEAREST over the n x d rows in float slot `xs`: the int slot of the n labels (lane w735). Each
    row's nearest center is `bodies.nearest_row`'s (the lowest center on a tie, as argmin), its label gathered from the
    centers' labels on the column."""
    var n = p[0]
    var k = p[1]
    var d = p[2]
    var centers = ops.put(read_f32(a[1], k * d))
    var names = ops.put_i(read_i32(a[2], k))
    var at = ops.zeros_i(n)
    var dist = ops.alloc(n)
    ops.nearest(xs, n, centers, k, d, at, dist)
    var labels = ops.zeros_i(n)
    ops.fs_gather_i(names, at, n, labels)
    return labels


def hierarchy_cluster_distances[O: ClusterOps](mut ops: O, xs: Int, a: List[Int], p: List[Int]) raises -> Int:
    """HIERARCHY_CLUSTER_DISTANCES over the n x d rows in float slot `xs`: the float slot of the n x k euclidean
    distances (`x_cluster/common.mojo distances_to`'s operations)."""
    var n = p[0]
    var k = p[1]
    var d = p[2]
    var centers = ops.put(read_f32(a[1], k * d))
    var dist = ops.alloc(n * k)
    ops.sqdist(xs, n, centers, k, d, dist)
    ops.sqrt(dist, n * k)
    return dist


def hierarchy_cluster_fit[O: ClusterOps](mut ops: O, a: List[Int], p: List[Int],
                                         floats: Int, x_slot: Int = -1, edges_slot: Int = -1) raises:
    """`agglo_entry` over the request words. `x_slot` >= 0 (lane vdf-scope-cluster8): X is already that float slot
    of `ops` (a fold taken on the device; the device descriptor put it there), and `a[0]` is not read; `edges_slot` the
    same of the connectivity's words and `a[1]` (lane w1090). `a[3]` below 0 (lane w1144): the labels are left in the slot
    that word names."""
    hierarchy_cluster_validate_buffers(a, p)
    if a[1] < 0 and edges_slot < 0:
        raise Error("hierarchy cluster provider: this image reads host connectivity words (no fold word)")
    if a[0] < 0 and x_slot < 0:
        raise Error("hierarchy cluster provider: this image reads host X words (no fold X word)")
    if floats == 0:
        raise Error("hierarchy cluster provider: null scalar span")
    var fp = f64_ptr(floats)
    var scalars: List[Float64] = [fp[unsafe_offset=0], fp[unsafe_offset=1]]
    var x = read_f32(a[0], p[0]) if (p[0] > 0 and x_slot < 0) else List[Float32]()
    var edges = read_f32(a[1], p[1]) if (p[1] > 0 and edges_slot < 0) else List[Float32]()
    var ip = List[Int]()
    for i in range(2, 11):  # small-loop(nine typed agglo_entry settings)
        ip.append(p[i])
    var out = agglo_entry(ops, x, edges, ip, scalars, x_slot, edges_slot, min(a[3], 0))
    # Validate every slot before publishing any result bytes. Empty partial
    # trees (n_merges=0, cut=0) still return n labels and two scalar words.
    if len(out.i) != 2 or len(out.f) != 1 or len(out.s) != 2:
        raise Error("hierarchy cluster provider: invalid numerical output slots")
    if len(out.i[0]) != 2 * p[7] or len(out.i[1]) != (p[2] if a[3] >= 0 else 0) or len(out.f[0]) != p[7]:
        raise Error("hierarchy cluster provider: invalid numerical output dimensions")
    if p[7] > 0:
        unsafe_memcpy(dest=i32_ptr(a[2]), src=out.i[0].unsafe_ptr(), count=2 * p[7])
        unsafe_memcpy(dest=f32_ptr(a[4]), src=out.f[0].unsafe_ptr(), count=p[7])
    if a[3] >= 0:
        unsafe_memcpy(dest=i32_ptr(a[3]), src=out.i[1].unsafe_ptr(), count=p[2])
    unsafe_memcpy(dest=f64_ptr(a[5]), src=out.s.unsafe_ptr(), count=2)
    _ = out^
    _ = x^
    _ = edges^

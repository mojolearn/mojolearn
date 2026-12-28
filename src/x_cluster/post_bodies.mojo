# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CLUSTER LANE'S n-SIZED POST-PROCESSING BODIES (lane cgr2-cluster,
2026-10-03): one source for the device kernels (`x_cluster/device_ops.mojo`)
and the host column's loops (`x_cluster/host/host_ops.mojo`). (The float-float fold described below lives in
cluster/plus_plus_cells.mojo since lane w520-s3a, beside the k-means++ seeding that reads it on both columns.)

THE FLOAT-FLOAT FOLD. A sum over n values that used to be one ascending
Float64 chain on the host (the MeanShift bandwidth mean, the mixture lower
bound's entropy and mean log-likelihood, the k-means++ potentials and their
cumulative table) is a FIXED-ORDER BLOCKED-THEN-TREE fold in float-float
(`x_linear/ff.mojo`, about 48 bits, every operation the IDENTICAL float32
arithmetic): chunks of FOLD_CHUNK values; in a chunk, lane q of FOLD_LANES
sums the values q, q + FOLD_LANES, ... ascending, then the lanes fold as a
binary tree (lane q takes lane q + off, off = FOLD_LANES / 2 .. 1); the chunk
totals fold the same way again until one value is left. The device runs a
chunk as one block; the host column walks the same lanes and the same tree,
so the words are the same on every vendor and on the host."""
from std.math import floor
from std.memory import bitcast

from checks.numerics import ftz, identical_div, identical_mul
from x_cluster.bodies import FPtr, IPtr, splitmix_at
from x_decomp.ff import FF, ff_add, ff_div, ff_f32, two_sum
# lane w520-s3a: the float-float fold (FOLD_CHUNK .. kpp_search_cell) moved to the cluster leaf
# cluster/plus_plus_cells.mojo, the k-means++ seeding's one body; its importers read it there


@always_inline
def order_key(v: Float32, k: Int) -> UInt64:
    """Ascending in v (-0.0 folded onto +0.0, which `<` treats as equal),
    then ascending in k: the lowest value, the lowest index on a tie."""
    var bits = bitcast[DType.uint32](v)
    if bits == UInt32(0x80000000):
        bits = UInt32(0)
    var o = (bits ^ UInt32(0x80000000)) if (bits & UInt32(0x80000000)) == UInt32(0) else ~bits
    return (UInt64(o) << 32) | UInt64(UInt32(k))


comptime KEY_NONE = UInt64(0xFFFFFFFFFFFFFFFF)


# ---------------------------------------------------------------- OPTICS
@always_inline
def optics_relax_cell(
    dist: FPtr, n: Int, point: Int, cp: Float32, max_eps: Float32, processed: IPtr, reach: FPtr,
    pred: IPtr, o: Int,
):
    """sklearn `_set_reach_dist` for row o against the point just ordered:
    an unprocessed row within `max_eps` takes `max(dist, core)` when that is
    strictly lower."""
    if o == point or processed[unsafe_offset=o] != 0:
        return
    var dd = dist[unsafe_offset=point * n + o]
    if not (dd <= max_eps):
        return
    var rd = dd if dd > cp else cp
    if rd < reach[unsafe_offset=o]:
        reach[unsafe_offset=o] = rd
        pred[unsafe_offset=o] = Int32(point)


# ---------------------------------------------------------------- single linkage's walk
@always_inline
def single_walk_cell(row: FPtr, best: FPtr, seen: IPtr, cur: Int, first: Bool, o: Int) -> UInt64:
    """Row `o` in one step of Prim's walk (x_cluster/single_order.mojo; lane w702a), `cur` the row just visited and
    `row` its distances: an unvisited row's distance `best[o]` to the rows visited takes row[o] when that is strictly
    lower (scikit-learn's `mst_linkage_core`), and its key (`order_key`: the distance, then the row) is answered, whose
    minimum over the rows is the next one; KEY_NONE for a row visited. `first`: the walk's first step, which sets
    `best` and `seen`. Each row's words are its own, so the rows run in any order."""
    if o == cur:
        seen[unsafe_offset=o] = Int32(1)
        return KEY_NONE
    if first:
        seen[unsafe_offset=o] = Int32(0)
        best[unsafe_offset=o] = row[unsafe_offset=o]
    elif seen[unsafe_offset=o] != Int32(0):
        return KEY_NONE
    elif row[unsafe_offset=o] < best[unsafe_offset=o]:
        best[unsafe_offset=o] = row[unsafe_offset=o]
    return order_key(best[unsafe_offset=o], o)


# ---------------------------------------------------------------- MeanShift
@always_inline
def rows_equal(a: FPtr, i: Int, j: Int, d: Int) -> Bool:
    """Every coordinate equal under `!=` (a -0.0 equals a +0.0)."""
    for f in range(d):
        if a[unsafe_offset=i * d + f] != a[unsafe_offset=j * d + f]:
            return False
    return True


@always_inline
def first_equal_cell(a: FPtr, mask: IPtr, use_mask: Bool, d: Int, s: Int) -> Int32:
    """The lowest s' <= s (masked in) whose row equals row s; -1 when s is
    masked out. The dict's first-insertion key of row s."""
    if use_mask and mask[unsafe_offset=s] == 0:
        return Int32(-1)
    for q in range(s):
        if use_mask and mask[unsafe_offset=q] == 0:
            continue
        if rows_equal(a, q, s, d):
            return Int32(q)
    return Int32(s)


@always_inline
def center_greater(c: FPtr, rep_val: IPtr, u: Int, v: Int, d: Int) -> Bool:
    """(intensity, coordinates) of distinct center u > that of v,
    lexicographic (`rep_val` holds each representative's last intensity)."""
    var iu = rep_val[unsafe_offset=u]
    var iv = rep_val[unsafe_offset=v]
    if iu != iv:
        return iu > iv
    for f in range(d):
        var x = c[unsafe_offset=u * d + f]
        var y = c[unsafe_offset=v * d + f]
        if x != y:
            return x > y
    return False


# ---------------------------------------------------------------- mixtures
@always_inline
def unit_ff(z: UInt64) -> FF:
    """`SplitMix64.unit()` of the draw z as float-float without a Float64:
    the 53-bit integer z >> 11 split into its top 24 bits (exact) and the
    29 below (rounded to nearest), each scaled by an exact power of two."""
    var m = z >> 11
    var h = Float32(UInt32(m >> 29)) * Float32(5.9604644775390625e-08)  # 2^-24
    var l = Float32(UInt32(m & UInt64(0x1FFFFFFF))) * Float32(1.1102230246251565e-16)  # 2^-53
    return two_sum(h, l)


@always_inline
def rand_resp_row(state: UInt64, kc: Int, dst: FPtr, i: Int):
    """Row i of the 'random' start: kc unit draws (draw i * kc + k + 1 of
    the stream whose state is `state`), each divided by the row's sum, the
    sum and quotient in float-float."""
    var s = FF(Float32(0), Float32(0))
    for k in range(kc):
        s = ff_add(s, unit_ff(splitmix_at(state, UInt64(i * kc + k + 1))))
    for k in range(kc):
        var u = unit_ff(splitmix_at(state, UInt64(i * kc + k + 1)))
        dst[unsafe_offset=i * kc + k] = ff_f32(ff_div(u, s))


@always_inline
def round_half_even(v: Float32) -> Float32:
    """np.round: to the nearest integer, a half to the even one."""
    var r = floor(v)
    var diff = v - r
    if diff > Float32(0.5):
        return r + Float32(1)
    if diff < Float32(0.5):
        return r
    var half = r * Float32(0.5)
    return r if floor(half) == half else r + Float32(1)


@always_inline
def bin_key(v: Float32, bin_size: Float32) -> Float32:
    """sklearn `get_bin_seeds`' bin of one coordinate: round(x / bin_size)."""
    return round_half_even(ftz(identical_div(ftz(v), bin_size)))


@always_inline
def bin_value(key: Float32, bin_size: Float32) -> Float32:
    return ftz(identical_mul(key, bin_size))

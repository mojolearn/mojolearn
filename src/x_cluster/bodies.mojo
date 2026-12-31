# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CLUSTER LANE'S SHARED ARITHMETIC (algorithm expansion, lane/algos-cluster).

Every per-element body of the lane lives here ONCE. A device kernel
(`x_cluster/device_ops.mojo`) calls a body with its thread index; the host
binding (`x_cluster/host/host_ops.mojo`) calls the SAME body in a plain loop
over the same indices. So the two columns run one source, and IDENTICAL rests
on the numerics leaves alone: every operand through `ftz`, every product
`identical_mul` (no contraction into a neighboring add on any target), every
quotient `identical_div`, every root `identical_sqrt`, every fold in ascending
index order and every argmin/argmax with the lowest index on a tie.

Nothing here imports `std.gpu` or `max.gpu`: this file is host-safe.

The fault arms of the lane's own folds (the Gaussian quadratic form, the Affinity
Propagation column, MeanShift's rows, each walked descending) are patches under
x_cluster/checks/sabotage/: 5104, 5106, 5108 and, on the device alone, e2e_device_fold_reversed;
the distances are distance_cells.mojo's, whose arms are neighbors/sabotage/ (lane w530-t3).
"""
from std.memory import bitcast

from std.bit import count_leading_zeros


from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL, ftz, identical_cos, identical_div, identical_exp, identical_log, identical_mul, identical_pow, identical_sqrt
from mixture.nk_order import gmm_nk_fold_levels
from neighbors.impl.distance.detail.distance_cells import (  # lane w530-t3: the one distance body
    l2_unexp_core, sqeuclidean_rows, cityblock_rows, chebyshev_rows, minkowski_rows, cosine_rows, pair_distance,
    PD_SQEUCLIDEAN, PD_CORRELATION, PD_CANBERRA, PD_BRAYCURTIS, PD_HAMMING, PD_NAN_EUCLIDEAN, PD_YULE, PD_METRIC_COUNT,
)
# lane w520-s3a: sqdist_cell lives in the cluster leaf cluster/plus_plus_cells.mojo (KMeans's host column reads it too).
# Lane w530-t4 (the w530-t3 audit's leftover): the wrapper `sq_dist_rows(a, i, b, j, d)`, a second name for the one
# distance body, is deleted; this module's cells call `sqeuclidean_rows(a, i * d, b, j * d, d)` itself (no alias).

comptime FPtr = MutPointer[Float32, MutAnyOrigin]
comptime IPtr = MutPointer[Int32, MutAnyOrigin]


# DEVIATION 5102 (argmin tie: the lowest index). Row 111; nearest_check.
@always_inline
def nearest_row(
    a: FPtr, b: FPtr, nb: Int, d: Int, labels: IPtr, dist: FPtr, i: Int
):
    """Nearest row of `b` to row `i` of `a`: the lowest squared distance under
    a strict `<`, so a tie keeps the LOWEST index."""
    var best = sqeuclidean_rows(a, i * d, b, 0, d)
    var bi = 0
    for j in range(1, nb):
        var v = sqeuclidean_rows(a, i * d, b, j * d, d)
        if v < best:
            best = v
            bi = j
    labels[unsafe_offset=i] = Int32(bi)
    dist[unsafe_offset=i] = best


@always_inline
def flush_cell(x: FPtr, i: Int):
    """x[i] = ftz(x[i]): a subnormal to its signed zero, every other word
    unchanged (OPTICS' precomputed matrix, so no float compare on it sees a
    subnormal: the Apple GPU's compare reads one as zero)."""
    x[unsafe_offset=i] = ftz(x[unsafe_offset=i])


@always_inline
def sqrt_cell(x: FPtr, i: Int):
    """x[i] = identical_sqrt(max(x[i], 0))."""
    var v = x[unsafe_offset=i]
    x[unsafe_offset=i] = identical_sqrt(v if v > Float32(0) else Float32(0))


# OPTICS' max_eps by the one boundary rule (lane w1032): a row is within it when its SQUARED distance is at most the
# squared max_eps, as in every radius search. The root of a float32 square no greater than `max_eps^2` never exceeds
# max_eps, and a square beyond it can share max_eps as its root; so the squares beyond become infinite distances as
# the matrix is rooted, and `distance <= max_eps` says the same thing afterwards on every route.
@always_inline
def sqrt_within_cell(x: FPtr, bound2: Float32, i: Int):
    """x[i], a squared distance, rooted; infinite where it is beyond `bound2`."""
    if x[unsafe_offset=i] > bound2:
        x[unsafe_offset=i] = Float32.MAX * Float32(2)
    else:
        sqrt_cell(x, i)


@always_inline
def core_tie_cell(dist: FPtr, n: Int, k: Int, max_eps: Float32, core: FPtr, i: Int):
    """Row i's core distance found by a tree, a root: when it IS max_eps the square may lie beyond, so the row is a
    core row only when `k` of its distances (`sqrt_within_cell`'s) are within max_eps."""
    if core[unsafe_offset=i] != max_eps:
        return
    var within = 0
    for j in range(n):
        if dist[unsafe_offset=i * n + j] <= max_eps:
            within += 1
    if within < k:
        core[unsafe_offset=i] = Float32.MAX * Float32(2)


# DEVIATION 5103 (row 112, kth_check): the row order statistic is an exact
# selection over the magnitude bits (HostOps.kth's `_select_u32`, the device's
# `_kth_kernel` radix select). TOMBSTONE: the bisection `kth_smallest_row`
# (reached only for k outside 1..n_cols, which no caller passes) deleted
# 2026-11-23 by lane/verify-gaps; recoverable at aecad68fb8.


# K6 (IDENTICAL, lane ml-cluster-nbrs 2026-10-04): MeanShift's per-shift sum
# over the rows within the bandwidth is a BLOCKED fold: rows in chunks of
# MSI_T, each chunk folded ascending from zero, the chunk partials folded
# ascending from zero. That fixed shape lets the device run a (seed, row
# chunk) grid (x_cluster/meanshift_idn.mojo) instead of one block per seed;
# this body (the host column and the one-thread fallback) restates it add for
# add. The count is an integer. Bits move from the one-chain fold on every
# vendor and the host together (old bits do not matter); a blocked float sum
# is at least as accurate as the n-long chain. Scratch is 2 * ns * d words
# (meanshift_fit sizes it with MSI_SCRATCH_PER_SEED). FAST keeps the
# one-chain fold and the one-block-per-seed team kernel.
# TOMBSTONE: MOJOLEARN_IDN_MEANSHIFT_GRID_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-14-cluster; code recoverable at 2d6b343a06.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_MEANSHIFT_GRID_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-14-cluster (non-owner; owner expdel2-37-series); code recoverable at 5648a4a2e2.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-14-cluster.patch; record in docs/TOMBSTONES.md.
comptime IDN_MEANSHIFT_GRID = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
comptime MSI_T = 256
"""Rows per chunk of the K6 blocked fold (fixed: the bits depend on it)."""
comptime MSI_SCRATCH_PER_SEED = 2 if IDN_MEANSHIFT_GRID else 1
"""Scratch words per seed and feature that `meanshift_seed` uses."""


@always_inline
def meanshift_seed_blocked(
    x: FPtr, n: Int, d: Int, bw2: Float32, stop: Float32, max_iter: Int,
    centers: FPtr, scratch: FPtr, intensity: IPtr, iters: IPtr, s: Int,
):
    """K6: `meanshift_seed` with the blocked fold (see IDN_MEANSHIFT_GRID).
    scratch[2sd .. 2sd+d) holds the sums, scratch[2sd+d .. 2sd+2d) one chunk's
    partials, its rows added ascending."""
    var completed = 0
    var within = 0
    var sb = s * 2 * d
    var pb = sb + d
    while True:
        within = 0
        for f in range(d):
            scratch[unsafe_offset=sb + f] = Float32(0)
        var c0 = 0
        while c0 < n:
            var cn = min(MSI_T, n - c0)
            for f in range(d):
                scratch[unsafe_offset=pb + f] = Float32(0)
            for rr in range(cn):
                var p = c0 + rr
                if sqeuclidean_rows(centers, s * d, x, p * d, d) <= bw2:
                    within += 1
                    for f in range(d):
                        scratch[unsafe_offset=pb + f] = ftz(scratch[unsafe_offset=pb + f] + ftz(x[unsafe_offset=p * d + f]))
            for f in range(d):
                scratch[unsafe_offset=sb + f] = ftz(scratch[unsafe_offset=sb + f] + scratch[unsafe_offset=pb + f])
            c0 += cn
        if within == 0:
            break
        var shift2 = Float32(0)
        var cnt = Float32(within)
        for f in range(d):
            var m = ftz(identical_div(scratch[unsafe_offset=sb + f], cnt))
            shift2 = l2_unexp_core(shift2, m, ftz(centers[unsafe_offset=s * d + f]))  # distance_cells.mojo's step (lane w530-t3)
            centers[unsafe_offset=s * d + f] = m
        if identical_sqrt(shift2) <= stop or completed == max_iter:
            break
        completed += 1
    intensity[unsafe_offset=s] = Int32(within)
    iters[unsafe_offset=s] = Int32(completed)


# DEVIATION 5104 (the flat-kernel fold over the rows ascending, one quotient
# per feature, the rooted shift test). Row 113; meanshift_check.
@always_inline
def meanshift_seed(
    x: FPtr, n: Int, d: Int, bw2: Float32, stop: Float32, max_iter: Int,
    centers: FPtr, scratch: FPtr, intensity: IPtr, iters: IPtr, s: Int,
):
    """sklearn `_mean_shift_single_seed` (cluster/_mean_shift.py:97) for seed
    `s`, whose start is already in `centers[s]`: the flat kernel (every point
    with `d2 <= bw2`, the squared bandwidth: meanshift.mojo), the mean by one ascending fold over the points and
    ONE quotient per feature, the shift `sqrt(sum (new - old)^2)`, stop at
    `shift <= stop` or `completed == max_iter`. `scratch[s]` holds the sums.
    Under IDN_MEANSHIFT_GRID (K6) the blocked fold runs instead."""
    comptime if IDN_MEANSHIFT_GRID:
        meanshift_seed_blocked(x, n, d, bw2, stop, max_iter, centers, scratch, intensity, iters, s)
        return
    var completed = 0
    var within = 0
    while True:
        within = 0
        for f in range(d):
            scratch[unsafe_offset=s * d + f] = Float32(0)
        for pp in range(n):
            var p = pp
            if sqeuclidean_rows(centers, s * d, x, p * d, d) <= bw2:
                within += 1
                for f in range(d):
                    scratch[unsafe_offset=s * d + f] = ftz(scratch[unsafe_offset=s * d + f] + ftz(x[unsafe_offset=p * d + f]))
        if within == 0:
            break
        var shift2 = Float32(0)
        var cnt = Float32(within)
        for f in range(d):
            var m = ftz(identical_div(scratch[unsafe_offset=s * d + f], cnt))
            shift2 = l2_unexp_core(shift2, m, ftz(centers[unsafe_offset=s * d + f]))  # distance_cells.mojo's step (lane w530-t3)
            centers[unsafe_offset=s * d + f] = m
        if identical_sqrt(shift2) <= stop or completed == max_iter:
            break
        completed += 1
    intensity[unsafe_offset=s] = Int32(within)
    iters[unsafe_offset=s] = Int32(completed)


# DEVIATION 5122 (the AffinityPropagation tie noise by its COUNTER: draw j of
# the lane's splitmix64 stream is mix(seed + j * gamma), and the float32 of
# its unit double is rounded from the integer, so a cell needs no stream
# position and no Float64). Row 202; ap_noise_check.
from core.splitmix64 import splitmix64_finalizer, splitmix64_next

comptime SPLITMIX_GAMMA = UInt64(0x9E3779B97F4A7C15)


@always_inline
def splitmix_at(seed: UInt64, j: UInt64) -> UInt64:
    """Draw `j` (1-based) of `SplitMix64(seed)`: its state after j steps is
    seed + j * gamma (wrapping), and `next` mixes that state."""
    return splitmix64_finalizer(seed + j * SPLITMIX_GAMMA)


@always_inline
def unit_f32[TRUNC: Bool = False](v: UInt64) -> Float32:
    """`Float32(SplitMix64.unit())` for the draw `v`, without a Float64
    (Apple GPUs have none): the unit double is the 53-bit integer
    `v >> 11` times 2^-53, EXACT, so its float32 is that integer rounded to
    24 significant bits, to nearest, a tie to even, then scaled by an exact
    power of two (the result is a normal float32 or 0)."""
    var m = v >> 11
    if m == UInt64(0):
        return Float32(0)
    var p = 64 - Int(count_leading_zeros(m))
    var e = -53
    if p > 24:
        var sh = UInt64(p - 24)
        var q = m >> sh
        comptime if not TRUNC:
            var rem = m & ((UInt64(1) << sh) - UInt64(1))
            var half = UInt64(1) << (sh - UInt64(1))
            if rem > half or (rem == half and (q & UInt64(1)) == UInt64(1)):
                q += UInt64(1)
        m = q
        e += Int(sh)
    return Float32(UInt32(m)) * bitcast[DType.float32](UInt32(127 + e) << 23)


@always_inline
def ap_noise_cell[TRUNC: Bool = False](s_m: FPtr, seed: UInt64, t: Int):
    """sklearn's tie noise on cell `t` of S (`S += (eps * S + tiny * 100) *
    z`), z the Box-Muller normal of draws 2t + 1 (u1) and 2t + 2 (u2): the
    cosine branch, u1 in (0, 1], the portable log, cos and sqrt."""
    var u1 = Float32(1) - unit_f32[TRUNC](splitmix_at(seed, UInt64(2 * t + 1)))
    if u1 <= Float32(0):
        u1 = Float32(1.1754944e-38)
    var u2 = unit_f32[TRUNC](splitmix_at(seed, UInt64(2 * t + 2)))
    var rad = identical_sqrt(ftz(identical_mul(Float32(-2), identical_log(u1))))
    var ang = identical_mul(Float32(6.2831855), u2)
    var z = ftz(identical_mul(rad, identical_cos(ang)))
    var scale = ftz(ftz(identical_mul(Float32(1.1920929e-07), s_m[unsafe_offset=t])) + Float32(1.1754944e-36))
    s_m[unsafe_offset=t] = ftz(s_m[unsafe_offset=t] + ftz(identical_mul(scale, z)))


# DEVIATION 5105 (damping as two pinned products and one add). Row 114;
# ap_check.
@always_inline
def ap_responsibility_row(s_m: FPtr, a_m: FPtr, r_m: FPtr, n: Int, damping: Float32, i: Int):
    """sklearn `_affinity_propagation` (cluster/_affinity_propagation.py:
    94-110), row `i`: `AS = A + S`, its max (lowest index on a tie) and the
    second max, `R_new = S - max` (`S - second` at the argmax), then
    `R = R * damping + R_new * (1 - damping)`."""
    var one_minus = ftz(Float32(1) - damping)
    var first = ftz(a_m[unsafe_offset=i * n] + s_m[unsafe_offset=i * n])
    var arg = 0
    for k in range(1, n):
        var v = ftz(a_m[unsafe_offset=i * n + k] + s_m[unsafe_offset=i * n + k])
        if v > first:
            first = v
            arg = k
    var second = Float32(-3.4028234663852886e38)
    var have_second = False
    for k in range(n):
        if k == arg:
            continue
        var v = ftz(a_m[unsafe_offset=i * n + k] + s_m[unsafe_offset=i * n + k])
        if not have_second or v > second:
            second = v
            have_second = True
    for k in range(n):
        ap_r_update(s_m, r_m, n, damping, one_minus, i, k, first, second, arg)


@always_inline
def ap_r_update(
    s_m: FPtr, r_m: FPtr, n: Int, damping: Float32, one_minus: Float32, i: Int, k: Int,
    first: Float32, second: Float32, arg: Int,
):
    """Row `i`, cell `k` of the responsibility update, given the row's max
    `first` (at `arg`) and second max: `R_new = S - max` (`S - second` at
    the argmax), `R = R * damping + R_new * (1 - damping)`. One spelling for
    `ap_responsibility_row` and the device's block-per-row kernel."""
    var sub = second if k == arg else first
    var new = ftz(s_m[unsafe_offset=i * n + k] - sub)
    var old = r_m[unsafe_offset=i * n + k]
    r_m[unsafe_offset=i * n + k] = ftz(ftz(identical_mul(old, damping)) + ftz(identical_mul(new, one_minus)))


# DEVIATION 5106 (the availability column fold ascending, the clamp at 0
# off the diagonal). Row 115; ap_check.
@always_inline
def ap_availability_col(r_m: FPtr, a_m: FPtr, n: Int, damping: Float32, k: Int):
    """sklearn `_affinity_propagation` (:112-122), column `k`: `Rp =
    max(R, 0)` off the diagonal and `R[k, k]` on it, `colsum` by one
    ascending fold, `A_new[i, k] = min(colsum - Rp[i, k], 0)` off the
    diagonal and `colsum - Rp[k, k]` on it, then the same damping."""
    var one_minus = ftz(Float32(1) - damping)
    var colsum = Float32(0)
    for ii in range(n):
        var i = ii
        var v = r_m[unsafe_offset=i * n + k]
        var rp = v if (i == k or v > Float32(0)) else Float32(0)
        colsum = ftz(colsum + rp)
    for i in range(n):
        var v = r_m[unsafe_offset=i * n + k]
        var rp = v if (i == k or v > Float32(0)) else Float32(0)
        var new = ftz(colsum - rp)
        if i != k and new > Float32(0):
            new = Float32(0)
        var old = a_m[unsafe_offset=i * n + k]
        a_m[unsafe_offset=i * n + k] = ftz(ftz(identical_mul(old, damping)) + ftz(identical_mul(new, one_minus)))


@always_inline
def ap_exemplar_cell(a_m: FPtr, r_m: FPtr, n: Int, e: IPtr, i: Int):
    """e[i] = (A[i, i] + R[i, i] > 0), sklearn's `E`."""
    e[unsafe_offset=i] = Int32(1) if ftz(a_m[unsafe_offset=i * n + i] + r_m[unsafe_offset=i * n + i]) > Float32(0) else Int32(0)


comptime METRIC_EUCLIDEAN = 0
comptime METRIC_MANHATTAN = 1
comptime METRIC_CHEBYSHEV = 2
comptime METRIC_MINKOWSKI = 3
comptime METRIC_COSINE = 4
#: a metric of the public distance functions, by its code there: METRIC_PAIR + PD_* (distance_cells.mojo `pair_distance`,
#: the body of spatial.distance.pdist). Of a cell of these `p` is no power: 0 gives an undefined distance (two rows of
#: zeros under 'braycurtis') scikit-learn's value, any other number SciPy's NaN
comptime METRIC_PAIR = 32
comptime METRIC_PAIR_END = METRIC_PAIR + PD_METRIC_COUNT
comptime METRIC_MATCHING = 96  # 'matching': x_cluster/entries.mojo `agglo_entry`


@always_inline
def metric_pair_served(metric: Int) -> Bool:
    """The METRIC_PAIR codes a tree of rows takes: those that need nothing but the two rows and have no code below 5."""
    var pd = metric - METRIC_PAIR
    return (pd == PD_SQEUCLIDEAN or pd == PD_CORRELATION or pd == PD_CANBERRA or pd == PD_BRAYCURTIS
            or (pd >= PD_HAMMING and pd <= PD_NAN_EUCLIDEAN))


def metric_pair_walked(metric: Int) -> Bool:
    """Of `metric_pair_served`'s, the ones scikit-learn's DistanceMetric has, whose single linkage without a connectivity
    graph is its own spanning tree walk; the others go to SciPy's linkage there."""
    var pd = metric - METRIC_PAIR
    return (metric_pair_served(metric) and pd != PD_SQEUCLIDEAN and pd != PD_CORRELATION and pd != PD_YULE
            and pd != PD_NAN_EUCLIDEAN)


@always_inline
def nearest_mask_row(ds: FPtr, n: Int, k: Int, dst: FPtr, i: Int):
    """Row i of the graph of the k nearest rows (lane w1289c; `agglo.nearest_graph_tree`): dst[i, j] = 1 for row i itself
    and the k - 1 rows j nearest to it by the n x n distances `ds` (the lower row on a tie), 0 for the others. One pass over
    the row's distances a neighbor, which keeps no list: k is at most 30 (the rows a dense tree takes)."""
    var at = i * n
    for j in range(n):
        dst[unsafe_offset=at + j] = Float32(1) if j == i else Float32(0)
    var last = Float32(0)
    var last_j = -1
    for step in range(k - 1):
        var best = Float32(0)
        var best_j = -1
        for j in range(n):
            if j == i:
                continue
            var v = ds[unsafe_offset=at + j]
            if step > 0 and not (v > last or (v == last and j > last_j)):
                continue
            if best_j < 0 or v < best:
                best = v
                best_j = j
        if best_j < 0:
            return
        dst[unsafe_offset=at + best_j] = Float32(1)
        last = best
        last_j = best_j


# DEVIATION 5111 (the non-euclidean metrics, OPTICS's metric option; pdist_check). Lane w530-t3 (2026-12-20): every
# metric is distance_cells.mojo's row body (the copy that lived here, the second of three, is deleted): features
# ascending, the portable pow and sqrt, cosine's zero-norm row at distance 1 (`undef_nan` False, scikit-learn's
# cosine_distances) and the [0, 2] clip of SciPy and scikit-learn (this cell clamped only at +0). METRIC is a
# compile-time code (one kernel per metric, AGENTS.md part 6), chosen once per launch by the caller.
@always_inline
def pdist_cell[METRIC: Int](a: FPtr, na: Int, b: FPtr, nb: Int, d: Int, p: Float32, dst: FPtr, cell: Int):
    var i = cell // nb
    var j = cell - i * nb
    var ao = i * d
    var bo = j * d
    comptime if METRIC == METRIC_EUCLIDEAN:
        dst[unsafe_offset=cell] = ftz(identical_sqrt(sqeuclidean_rows(a, ao, b, bo, d)))
    elif METRIC == METRIC_MANHATTAN:
        dst[unsafe_offset=cell] = cityblock_rows[False](a, ao, b, bo, d, a)
    elif METRIC == METRIC_CHEBYSHEV:
        dst[unsafe_offset=cell] = chebyshev_rows[False](a, ao, b, bo, d, a)
    elif METRIC == METRIC_MINKOWSKI:
        dst[unsafe_offset=cell] = minkowski_rows[False](a, ao, b, bo, d, p, a)
    elif METRIC >= METRIC_PAIR:
        dst[unsafe_offset=cell] = pair_distance[METRIC - METRIC_PAIR, False](
            a, ao, b, bo, d, a, a, p, Float32(1.0), Float32(0.0), False, p != Float32(0.0))
    else:
        dst[unsafe_offset=cell] = cosine_rows[False, False](a, ao, b, bo, d, a, False)


# ------------------------------------------------ Gaussian mixture bodies
# DEVIATION 5108 (the Mahalanobis fold: difference first, `a` then `j`
# ascending, pinned products). Row 117; gauss_check.
@always_inline
def gauss_q_cell(x: FPtr, d: Int, means: FPtr, pchol: FPtr, kc: Int, dst: FPtr, cell: Int):
    """dst[i, k] = || (x_i - mu_k) P_k ||^2, P_k the UPPER-triangular
    precision Cholesky (d x d, row-major): y_j = sum_{a <= j} (x_a - mu_a)
    P[a, j] in ascending a, then the ascending sum of y_j^2. sklearn's
    `_estimate_log_gaussian_prob` ('full') forms `X @ P - mu @ P`; the
    difference first is ours."""
    var i = cell // kc
    var k = cell - i * kc
    var acc = Float32(0)
    for j in range(d):
        var y = Float32(0)
        for aa in range(j + 1):
            var a = aa
            var diff = ftz(ftz(x[unsafe_offset=i * d + a]) - ftz(means[unsafe_offset=k * d + a]))
            y = ftz(y + ftz(identical_mul(diff, pchol[unsafe_offset=k * d * d + a * d + j])))
        acc = ftz(acc + ftz(identical_mul(y, y)))
    dst[unsafe_offset=cell] = acc


# DEVIATION 5109 (the E-step log-sum-exp: the first max, the ascending sum
# of the portable exp, the portable log). Row 118; gauss_check.
@always_inline
def resp_row(q: FPtr, c: FPtr, kc: Int, lpn: FPtr, i: Int):
    """Row i of the E-step: v_k = c_k - q_ik / 2 (the weighted log
    probability), the row max (the first on a tie), `lse = max +
    log(sum exp(v - max))` over ascending k, then q_ik <- v_k - lse (the log
    responsibility) and lpn[i] = lse."""
    var mx = Float32(0)
    for k in range(kc):
        var v = ftz(c[unsafe_offset=k] - ftz(identical_mul(Float32(0.5), q[unsafe_offset=i * kc + k])))
        q[unsafe_offset=i * kc + k] = v
        if k == 0 or v > mx:
            mx = v
    var s = Float32(0)
    for k in range(kc):
        s = ftz(s + ftz(identical_exp(ftz(q[unsafe_offset=i * kc + k] - mx))))
    var lse = ftz(mx + ftz(identical_log(s)))
    for k in range(kc):
        q[unsafe_offset=i * kc + k] = ftz(q[unsafe_offset=i * kc + k] - lse)
    lpn[unsafe_offset=i] = lse


@always_inline
def exp_cell(src: FPtr, dst: FPtr, t: Int):
    dst[unsafe_offset=t] = ftz(identical_exp(src[unsafe_offset=t]))


def argmax_row(src: FPtr, kc: Int, dst: IPtr, t: Int):
    """`dst[t]` = the first column of row `t` (`kc` wide) holding its
    largest value: a strict `>` walk from column 0, so a tie goes to the
    lowest index (the fit's label rule and the Python `predict`'s)."""
    var bk = 0
    var bv = src[unsafe_offset=t * kc]
    for k in range(1, kc):
        var v = src[unsafe_offset=t * kc + k]
        if v > bv:
            bv = v
            bk = k
    dst[unsafe_offset=t] = Int32(bk)


# DEVIATION 5110 (the M-step moments nk, means, covariances: every fold over
# the rows ascending, one quotient). Row 119; moments_check. The per-row
# steps and the finals below are the ONE spelling: the cells here (the host
# column) and the device's tiled kernel (`device_ops._moments_kernel`,
# DEVIATION 5121) both call them, in the same row order.
@always_inline
def chain_add(acc: Float32, t: Float32) -> Float32:
    """One link of every moments chain: the addend onto the running sum."""
    return ftz(acc + t)


@always_inline
def nk_step(acc: Float32, r: Float32) -> Float32:
    return chain_add(acc, r)


@always_inline
def nk_final(acc: Float32) -> Float32:
    """+ 10 * FLT_EPSILON (sklearn, float32 input)."""
    return ftz(acc + Float32(1.1920929e-06))


@always_inline
def xk_term(r: Float32, xa: Float32) -> Float32:
    """One row's addend of a mean chain (independent of the chain, so a
    kernel may form several ahead of the adds without moving a bit)."""
    return ftz(identical_mul(r, ftz(xa)))


@always_inline
def xk_step(acc: Float32, r: Float32, xa: Float32) -> Float32:
    return chain_add(acc, xk_term(r, xa))


@always_inline
def mean_final(acc: Float32, nkv: Float32) -> Float32:
    return ftz(identical_div(acc, nkv))


@always_inline
def cov_term(r: Float32, xa: Float32, xb: Float32, ma: Float32, mb: Float32) -> Float32:
    """One row's addend of a covariance chain (independent of the chain)."""
    var da = ftz(ftz(xa) - ma)
    var db = ftz(ftz(xb) - mb)
    return ftz(identical_mul(r, ftz(identical_mul(da, db))))


@always_inline
def cov_step(acc: Float32, r: Float32, xa: Float32, xb: Float32, ma: Float32, mb: Float32) -> Float32:
    return chain_add(acc, cov_term(r, xa, xb, ma, mb))


@always_inline
def cov_final(acc: Float32, nkv: Float32, reg: Float32, diag: Bool) -> Float32:
    var v = ftz(identical_div(acc, nkv))
    if diag:
        v = ftz(v + reg)
    return v


@always_inline
def nk_cell(resp: FPtr, n: Int, kc: Int, dst: FPtr, k: Int):
    """nk = sum_i resp[i, k] + 10 * FLT_EPSILON (sklearn, float32 input)."""
    var acc = Float32(0)
    for i in range(n):
        acc = nk_step(acc, resp[unsafe_offset=i * kc + k])
    dst[unsafe_offset=k] = nk_final(acc)


# fam2-cluster (2026-10-04), IDENTICAL, default ON: the component mass of
# the x_cluster mixtures (BayesianGaussianMixture, and GaussianMixture where
# it runs through `bgmm_fit`) folds in `mixture/nk_order.mojo`'s chunked
# levels (runs of GMM_NK_CHUNK rows ascending from zero, the partials the
# same way, `+ 10 eps` last) instead of one rows-ascending chain: on the
# device one thread a chunk a component (`mixture/checks/mstep.mojo`'s
# `nk_level1_kernel`, `nk_level_kernel`, `nk_finish_kernel`) where
# `_nk_kernel` kept kc threads walking all n rows. BITS MOVE, on every
# column together: the device (`DeviceOps._moments_gemm`), the host column
# (`HostOps.moments`) and the check oracle (`checks/oracles.oracle_moments`)
# read this one constant. FAST keeps the chain.
# TOMBSTONE: MOJOLEARN_IDN_BGMM_NK_LEVELS_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-14-cluster; code recoverable at ffaddee80d.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_BGMM_NK_LEVELS_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-14-cluster (non-owner; owner expdel2-37-series); code recoverable at 5648a4a2e2.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-14-cluster.patch; record in docs/TOMBSTONES.md.
comptime IDN_BGMM_NK_LEVELS = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL


def nk_levels_cell(resp: FPtr, n: Int, kc: Int, dst: FPtr, k: Int):
    """`nk_cell` in the chunked levels, on the host (the device's words)."""
    var col = List[Float32](capacity=n)
    for i in range(n):
        col.append(resp[unsafe_offset=i * kc + k])
    dst[unsafe_offset=k] = nk_final(gmm_nk_fold_levels(col))


@always_inline
def xk_cell(resp: FPtr, x: FPtr, n: Int, d: Int, kc: Int, nk: FPtr, dst: FPtr, cell: Int):
    """means[k, a] = sum_i resp[i, k] x[i, a] / nk[k]."""
    var k = cell // d
    var a = cell - k * d
    var acc = Float32(0)
    for i in range(n):
        acc = xk_step(acc, resp[unsafe_offset=i * kc + k], x[unsafe_offset=i * d + a])
    dst[unsafe_offset=cell] = mean_final(acc, nk[unsafe_offset=k])


@always_inline
def cov_cell(
    resp: FPtr, x: FPtr, n: Int, d: Int, kc: Int, means: FPtr, nk: FPtr, reg: Float32, dst: FPtr, cell: Int
):
    """cov[k, a, b] = sum_i resp[i, k] (x_ia - m_ka)(x_ib - m_kb) / nk[k],
    + reg on the diagonal (sklearn `_estimate_gaussian_covariances_full`)."""
    var k = cell // (d * d)
    var r = cell - k * d * d
    var a = r // d
    var b = r - a * d
    var acc = Float32(0)
    for i in range(n):
        acc = cov_step(acc, resp[unsafe_offset=i * kc + k], x[unsafe_offset=i * d + a], x[unsafe_offset=i * d + b], means[unsafe_offset=k * d + a], means[unsafe_offset=k * d + b])
    dst[unsafe_offset=cell] = cov_final(acc, nk[unsafe_offset=k], reg, a == b)


# ------------------------------------------------------------------ host RNG
@fieldwise_init
struct SplitMix64(Copyable, Movable):
    """splitmix64 (Steele, Lea, Flood 2014): the lane's one host stream. Host
    code, run the same way in both bindings."""

    var state: UInt64

    def next(mut self) -> UInt64:
        return splitmix64_next(self.state)

    def below(mut self, n: Int) -> Int:
        """An index in [0, n): `u % n` (n is far below 2^32 here)."""
        return Int(self.next() % UInt64(n))

    def unit(mut self) -> Float64:
        """A double in [0, 1): the top 53 bits times 2^-53."""
        return Float64(self.next() >> 11) * Float64(1.1102230246251565e-16)


# DEVIATION 5107 (the LEFT child on an exact tie). Row 116; descend_check.
@always_inline
def tree_descend(
    x: FPtr, d: Int, centers: FPtr, nodes: IPtr, labels: IPtr, i: Int
):
    """BisectingKMeans `_predict_recursive` (sklearn cluster/_bisect_k_means.py
    :490-540) for row `i`: from the root (node 0) take the nearer of the two
    child centers, the LEFT one on a tie (`_labels_inertia`'s argmin), until a
    leaf. `nodes` is (left, right, label) per node, left == -1 at a leaf."""
    var node = 0
    while nodes[unsafe_offset=node * 3] >= 0:
        var l = Int(nodes[unsafe_offset=node * 3])
        var r = Int(nodes[unsafe_offset=node * 3 + 1])
        var dl = sqeuclidean_rows(x, i * d, centers, l * d, d)
        var dr = sqeuclidean_rows(x, i * d, centers, r * d, d)
        node = r if dr < dl else l
    labels[unsafe_offset=i] = nodes[unsafe_offset=node * 3 + 2]


comptime LINK_WARD = 0
comptime LINK_COMPLETE = 1
comptime LINK_AVERAGE = 2
comptime LINK_SINGLE = 3
# lane w530-t9 (2026-12-20): SciPy's three other Lance-Williams linkages (scipy.cluster.hierarchy.linkage methods
# 'weighted', 'centroid', 'median'), reached by cluster.hierarchy.linkage only (AgglomerativeClustering takes the four
# above, as scikit-learn does)
comptime LINK_WEIGHTED = 4
comptime LINK_CENTROID = 5
comptime LINK_MEDIAN = 6
#: the number of linkage codes (0 .. LINK_COUNT - 1)
comptime LINK_COUNT = 7


@always_inline
def link_squared(linkage: Int) -> Bool:
    """The linkages whose update runs on SQUARED euclidean dissimilarities and whose merge value is the root of the
    squared one (ward, centroid, median: scipy squares the distances inside each update, `_hierarchy_distance_update.
    pxi`; the root of a squared value is the same order, so the merges are the same). One compare per fit or per
    launch, never per element."""
    return linkage == LINK_WARD or linkage == LINK_CENTROID or linkage == LINK_MEDIAN


#: the refusal of a precomputed matrix or condensed vector holding a negative, infinite or NaN distance (both
#: columns: agglo.agglo_tree's host loop, DeviceOps.agglo_mirror's flag)
comptime AGGLO_DISTANCE_TEXT = "ValueError: the distance matrix must contain only finite, non-negative values"
#: the refusal of a given distance whose square overflows float32 (the squared linkages only)
comptime AGGLO_SQUARE_TEXT = "ValueError: a distance is too large to square in float32 (ward, centroid and median merge on squared distances)"


@always_inline
def agglo_distance_ok(v: Float32) -> Bool:
    """A given distance the loop admits: finite and non-negative (a NaN is not)."""
    return v >= Float32(0) and v != Float32.MAX * Float32(2)


@always_inline
def agglo_distance_square(v: Float32) -> Float32:
    """A given distance squared for the squared linkages: one pinned product, flushed (both columns)."""
    return ftz(identical_mul(ftz(v), ftz(v)))


# DEVIATION 5117 (the Lance-Williams update of agglomerative linkage, in
# FLOAT32 on every column since lane hr2-mds-agglo, 2026-10-02: the merge loop
# runs on the device and Apple's GPU has no Float64; it was Float64 from the
# Float32 matrix before): ward as three pinned products summed LEFT TO RIGHT,
# minus last, then ONE quotient by the three sizes summed left to right;
# average as two pinned products, one add, one quotient; complete/single
# exact max/min; a result below zero clamped to +0; every operand and result
# flushed. The sizes are cluster counts, exact in Float32 below 2^24 rows.
# Row 120; agglo_check.
@always_inline
def lance_williams[LINK: Int](
    dak: Float32, dbk: Float32, dab: Float32, na: Float32, nb: Float32, nk: Float32, has_a: Bool, has_b: Bool,
) -> Float32:
    """The dissimilarity of the merged cluster (a u b) to cluster k. LINK is a compile-time parameter (lane w530-t9,
    AGENTS.md part 6: a kernel does not choose among float formulas by a run-time code): each caller picks its
    variant once per step or per launch, and each element runs only its own formula.

    ward (on SQUARED euclidean dissimilarities, scipy `_hierarchy_distance_
    update.pxi::_ward` squared out): ((na + nk) dak + (nb + nk) dbk - nk dab)
    / (na + nb + nk), always from both (the squared matrix is complete).
    complete / average / single: max, the size-weighted mean
    (na dak + nb dbk) / (na + nb), min. Under a connectivity graph only the
    pairs that are EDGES exist (scikit-learn `_hierarchical_fast.max_merge` /
    `average_merge`): an edge from one side alone keeps its value.

    lane w530-t9 (SciPy's `_hierarchy_distance_update.pxi`, the squared forms of `_centroid` and `_median`):
    weighted (WPGMA) (dak + dbk) / 2, the sum rounded once and halved exactly; centroid (UPGMC, on SQUARED
    dissimilarities) ((na dak + nb dbk) - na nb dab / (na + nb)) / (na + nb), the squared distance of the two
    centroids in SciPy's own order of operations (`_centroid`'s radicand): the two pinned products summed, minus
    (na nb pinned, times dab pinned) over s = na + nb, then one quotient by s; median (WPGMC, on SQUARED
    dissimilarities) (dak + dbk) / 2 - dab / 4 (`_median`'s radicand), each scaling exact. centroid and median, like
    ward, always from both (the squared matrix is complete; no caller gives them a connectivity graph) and clamped at
    +0 (the subtraction can round below zero). Every column runs these statements through this one body (the host
    loop's `_lw_row`, the device's `_agg_lw_kernel`), so the heights are the same words on every column."""
    comptime if LINK == LINK_WARD:
        var t1 = identical_mul(ftz(na + nk), ftz(dak))
        var t2 = identical_mul(ftz(nb + nk), ftz(dbk))
        var t3 = identical_mul(nk, ftz(dab))
        var num = ftz(ftz(ftz(t1) + ftz(t2)) - ftz(t3))
        var w = ftz(identical_div(num, ftz(ftz(na + nb) + nk)))
        return w if w > Float32(0) else Float32(0)
    elif LINK == LINK_CENTROID:
        var s = ftz(na + nb)
        var lin = ftz(ftz(identical_mul(na, ftz(dak))) + ftz(identical_mul(nb, ftz(dbk))))
        var cross = ftz(identical_div(ftz(identical_mul(ftz(identical_mul(na, nb)), ftz(dab))), s))
        var w = ftz(identical_div(ftz(lin - cross), s))
        return w if w > Float32(0) else Float32(0)
    elif LINK == LINK_MEDIAN:
        var h = ftz(identical_mul(ftz(ftz(dak) + ftz(dbk)), Float32(0.5)))
        var w = ftz(h - ftz(identical_mul(ftz(dab), Float32(0.25))))
        return w if w > Float32(0) else Float32(0)
    else:
        if not has_b:
            return dak
        if not has_a:
            return dbk
        comptime if LINK == LINK_COMPLETE:
            return dak if dak >= dbk else dbk
        elif LINK == LINK_SINGLE:
            return dak if dak <= dbk else dbk
        elif LINK == LINK_WEIGHTED:
            return ftz(identical_mul(ftz(ftz(dak) + ftz(dbk)), Float32(0.5)))
        else:
            var s = ftz(ftz(identical_mul(na, ftz(dak))) + ftz(identical_mul(nb, ftz(dbk))))
            return ftz(identical_div(s, ftz(na + nb)))


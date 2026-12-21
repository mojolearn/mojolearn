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

`REV` is the host sabotage arm (`-D MOJOLEARN_HOST_SABOTAGE=1`, read by
`x_cluster/host/host_ops.mojo`): it walks the feature fold of a distance
descending, which moves the low bits of every distance.
"""
from std.memory import bitcast

from std.bit import count_leading_zeros


from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL, ftz, identical_cos, identical_div, identical_exp, identical_log, identical_mul, identical_pow, identical_sqrt
from mixture.nk_order import gmm_nk_fold_levels

comptime FPtr = MutPointer[Float32, MutAnyOrigin]
comptime IPtr = MutPointer[Int32, MutAnyOrigin]


# DEVIATION 5100 (fold order: features ascending) and 5101 (contraction:
# the product pinned, never fused into the chain). IDENTITY_PATHS row 110;
# check x_cluster/checks/dist_check.mojo.
@always_inline
def sq_dist_rows[REV: Bool = False](a: FPtr, i: Int, b: FPtr, j: Int, d: Int) -> Float32:
    """Squared euclidean distance of row `i` of `a` to row `j` of `b`, by
    DIFFERENCE (never the expanded norm form), one ascending chain over the
    features: `acc = ftz(acc + ftz(t * t))`, `t = ftz(ftz(a) - ftz(b))`."""
    var acc = Float32(0)
    for q in range(d):
        var f = d - 1 - q if REV else q
        var t = ftz(ftz(a[i * d + f]) - ftz(b[j * d + f]))
        acc = ftz(acc + ftz(identical_mul(t, t)))
    return acc


@always_inline
def sqdist_cell[REV: Bool = False](a: FPtr, na: Int, b: FPtr, nb: Int, d: Int, dst: FPtr, cell: Int):
    """out[i * nb + j] = sq_dist_rows(a, i, b, j)."""
    var i = cell // nb
    var j = cell - i * nb
    dst[cell] = sq_dist_rows[REV](a, i, b, j, d)


# DEVIATION 5102 (argmin tie: the lowest index). Row 111; nearest_check.
@always_inline
def nearest_row[REV: Bool = False](
    a: FPtr, b: FPtr, nb: Int, d: Int, labels: IPtr, dist: FPtr, i: Int
):
    """Nearest row of `b` to row `i` of `a`: the lowest squared distance under
    a strict `<`, so a tie keeps the LOWEST index."""
    var best = sq_dist_rows[REV](a, i, b, 0, d)
    var bi = 0
    for j in range(1, nb):
        var v = sq_dist_rows[REV](a, i, b, j, d)
        if v < best:
            best = v
            bi = j
    labels[i] = Int32(bi)
    dist[i] = best


@always_inline
def flush_cell(x: FPtr, i: Int):
    """x[i] = ftz(x[i]): a subnormal to its signed zero, every other word
    unchanged (OPTICS' precomputed matrix, so no float compare on it sees a
    subnormal: the Apple GPU's compare reads one as zero)."""
    x[i] = ftz(x[i])


@always_inline
def sqrt_cell(x: FPtr, i: Int):
    """x[i] = identical_sqrt(max(x[i], 0))."""
    var v = x[i]
    x[i] = identical_sqrt(v if v > Float32(0) else Float32(0))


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
def meanshift_seed_blocked[REV: Bool = False](
    x: FPtr, n: Int, d: Int, bw: Float32, stop: Float32, max_iter: Int,
    centers: FPtr, scratch: FPtr, intensity: IPtr, iters: IPtr, s: Int,
):
    """K6: `meanshift_seed` with the blocked fold (see IDN_MEANSHIFT_GRID).
    scratch[2sd .. 2sd+d) holds the sums, scratch[2sd+d .. 2sd+2d) one chunk's
    partials. REV (host sabotage) walks each chunk's rows descending."""
    var completed = 0
    var within = 0
    var sb = s * 2 * d
    var pb = sb + d
    while True:
        within = 0
        for f in range(d):
            scratch[sb + f] = Float32(0)
        var c0 = 0
        while c0 < n:
            var cn = min(MSI_T, n - c0)
            for f in range(d):
                scratch[pb + f] = Float32(0)
            for rr in range(cn):
                var p = c0 + (cn - 1 - rr if REV else rr)
                var dd = identical_sqrt(sq_dist_rows(centers, s, x, p, d))
                if dd <= bw:
                    within += 1
                    for f in range(d):
                        scratch[pb + f] = ftz(scratch[pb + f] + ftz(x[p * d + f]))
            for f in range(d):
                scratch[sb + f] = ftz(scratch[sb + f] + scratch[pb + f])
            c0 += cn
        if within == 0:
            break
        var shift2 = Float32(0)
        var cnt = Float32(within)
        for f in range(d):
            var m = ftz(identical_div(scratch[sb + f], cnt))
            var t = ftz(m - centers[s * d + f])
            shift2 = ftz(shift2 + ftz(identical_mul(t, t)))
            centers[s * d + f] = m
        if identical_sqrt(shift2) <= stop or completed == max_iter:
            break
        completed += 1
    intensity[s] = Int32(within)
    iters[s] = Int32(completed)


# DEVIATION 5104 (the flat-kernel fold over the rows ascending, one quotient
# per feature, the rooted shift test). Row 113; meanshift_check.
@always_inline
def meanshift_seed[REV: Bool = False](
    x: FPtr, n: Int, d: Int, bw: Float32, stop: Float32, max_iter: Int,
    centers: FPtr, scratch: FPtr, intensity: IPtr, iters: IPtr, s: Int,
):
    """sklearn `_mean_shift_single_seed` (cluster/_mean_shift.py:97) for seed
    `s`, whose start is already in `centers[s]`: the flat kernel (every point
    with `sqrt(d2) <= bw`), the mean by one ascending fold over the points and
    ONE quotient per feature, the shift `sqrt(sum (new - old)^2)`, stop at
    `shift <= stop` or `completed == max_iter`. `scratch[s]` holds the sums.
    Under IDN_MEANSHIFT_GRID (K6) the blocked fold runs instead."""
    comptime if IDN_MEANSHIFT_GRID:
        meanshift_seed_blocked[REV](x, n, d, bw, stop, max_iter, centers, scratch, intensity, iters, s)
        return
    var completed = 0
    var within = 0
    while True:
        within = 0
        for f in range(d):
            scratch[s * d + f] = Float32(0)
        for pp in range(n):
            var p = n - 1 - pp if REV else pp
            var dd = identical_sqrt(sq_dist_rows[REV](centers, s, x, p, d))
            if dd <= bw:
                within += 1
                for f in range(d):
                    scratch[s * d + f] = ftz(scratch[s * d + f] + ftz(x[p * d + f]))
        if within == 0:
            break
        var shift2 = Float32(0)
        var cnt = Float32(within)
        for f in range(d):
            var m = ftz(identical_div(scratch[s * d + f], cnt))
            var t = ftz(m - centers[s * d + f])
            shift2 = ftz(shift2 + ftz(identical_mul(t, t)))
            centers[s * d + f] = m
        if identical_sqrt(shift2) <= stop or completed == max_iter:
            break
        completed += 1
    intensity[s] = Int32(within)
    iters[s] = Int32(completed)


# DEVIATION 5122 (the AffinityPropagation tie noise by its COUNTER: draw j of
# the lane's splitmix64 stream is mix(seed + j * gamma), and the float32 of
# its unit double is rounded from the integer, so a cell needs no stream
# position and no Float64). Row 202; ap_noise_check.
comptime SPLITMIX_GAMMA = UInt64(0x9E3779B97F4A7C15)


@always_inline
def splitmix_at(seed: UInt64, j: UInt64) -> UInt64:
    """Draw `j` (1-based) of `SplitMix64(seed)`: its state after j steps is
    seed + j * gamma (wrapping), and `next` mixes that state."""
    var z = seed + j * SPLITMIX_GAMMA
    z = (z ^ (z >> 30)) * UInt64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27)) * UInt64(0x94D049BB133111EB)
    return z ^ (z >> 31)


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
    var scale = ftz(ftz(identical_mul(Float32(1.1920929e-07), s_m[t])) + Float32(1.1754944e-36))
    s_m[t] = ftz(s_m[t] + ftz(identical_mul(scale, z)))


# DEVIATION 5105 (damping as two pinned products and one add). Row 114;
# ap_check.
@always_inline
def ap_responsibility_row(s_m: FPtr, a_m: FPtr, r_m: FPtr, n: Int, damping: Float32, i: Int):
    """sklearn `_affinity_propagation` (cluster/_affinity_propagation.py:
    94-110), row `i`: `AS = A + S`, its max (lowest index on a tie) and the
    second max, `R_new = S - max` (`S - second` at the argmax), then
    `R = R * damping + R_new * (1 - damping)`."""
    var one_minus = ftz(Float32(1) - damping)
    var first = ftz(a_m[i * n] + s_m[i * n])
    var arg = 0
    for k in range(1, n):
        var v = ftz(a_m[i * n + k] + s_m[i * n + k])
        if v > first:
            first = v
            arg = k
    var second = Float32(-3.4028234663852886e38)
    var have_second = False
    for k in range(n):
        if k == arg:
            continue
        var v = ftz(a_m[i * n + k] + s_m[i * n + k])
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
    var new = ftz(s_m[i * n + k] - sub)
    var old = r_m[i * n + k]
    r_m[i * n + k] = ftz(ftz(identical_mul(old, damping)) + ftz(identical_mul(new, one_minus)))


# DEVIATION 5106 (the availability column fold ascending, the clamp at 0
# off the diagonal). Row 115; ap_check.
@always_inline
def ap_availability_col[REV: Bool = False](r_m: FPtr, a_m: FPtr, n: Int, damping: Float32, k: Int):
    """sklearn `_affinity_propagation` (:112-122), column `k`: `Rp =
    max(R, 0)` off the diagonal and `R[k, k]` on it, `colsum` by one
    ascending fold, `A_new[i, k] = min(colsum - Rp[i, k], 0)` off the
    diagonal and `colsum - Rp[k, k]` on it, then the same damping."""
    var one_minus = ftz(Float32(1) - damping)
    var colsum = Float32(0)
    for ii in range(n):
        var i = n - 1 - ii if REV else ii
        var v = r_m[i * n + k]
        var rp = v if (i == k or v > Float32(0)) else Float32(0)
        colsum = ftz(colsum + rp)
    for i in range(n):
        var v = r_m[i * n + k]
        var rp = v if (i == k or v > Float32(0)) else Float32(0)
        var new = ftz(colsum - rp)
        if i != k and new > Float32(0):
            new = Float32(0)
        var old = a_m[i * n + k]
        a_m[i * n + k] = ftz(ftz(identical_mul(old, damping)) + ftz(identical_mul(new, one_minus)))


@always_inline
def ap_exemplar_cell(a_m: FPtr, r_m: FPtr, n: Int, e: IPtr, i: Int):
    """e[i] = (A[i, i] + R[i, i] > 0), sklearn's `E`."""
    e[i] = Int32(1) if ftz(a_m[i * n + i] + r_m[i * n + i]) > Float32(0) else Int32(0)


comptime METRIC_EUCLIDEAN = 0
comptime METRIC_MANHATTAN = 1
comptime METRIC_CHEBYSHEV = 2
comptime METRIC_MINKOWSKI = 3
comptime METRIC_COSINE = 4


# DEVIATION 5111 (the non-euclidean metrics: every fold over the features
# ascending, the portable pow and sqrt, cosine's zero-norm row at distance 1,
# every distance clamped at +0). OPTICS's metric option; pdist_check.
@always_inline
def pdist_cell[REV: Bool = False](a: FPtr, na: Int, b: FPtr, nb: Int, d: Int, metric: Int, p: Float32, dst: FPtr, cell: Int):
    var i = cell // nb
    var j = cell - i * nb
    var v = Float32(0)
    if metric == METRIC_EUCLIDEAN:
        v = identical_sqrt(sq_dist_rows[REV](a, i, b, j, d))
    elif metric == METRIC_MANHATTAN:
        for ff in range(d):
            var f = d - 1 - ff if REV else ff
            v = ftz(v + abs(ftz(ftz(a[i * d + f]) - ftz(b[j * d + f]))))
    elif metric == METRIC_CHEBYSHEV:
        for f in range(d):
            var t = abs(ftz(ftz(a[i * d + f]) - ftz(b[j * d + f])))
            if t > v:
                v = t
    elif metric == METRIC_MINKOWSKI:
        for f in range(d):
            v = ftz(v + ftz(identical_pow(abs(ftz(ftz(a[i * d + f]) - ftz(b[j * d + f]))), p)))
        v = ftz(identical_pow(v, ftz(identical_div(Float32(1), p))))
    else:
        var dot = Float32(0)
        var na2 = Float32(0)
        var nb2 = Float32(0)
        for f in range(d):
            var x = ftz(a[i * d + f])
            var y = ftz(b[j * d + f])
            dot = ftz(dot + ftz(identical_mul(x, y)))
            na2 = ftz(na2 + ftz(identical_mul(x, x)))
            nb2 = ftz(nb2 + ftz(identical_mul(y, y)))
        if na2 == Float32(0) or nb2 == Float32(0):
            v = Float32(1)
        else:
            var den = ftz(identical_mul(identical_sqrt(na2), identical_sqrt(nb2)))
            v = ftz(Float32(1) - ftz(identical_div(dot, den)))
    dst[cell] = v if v > Float32(0) else Float32(0)


# ------------------------------------------------ Gaussian mixture bodies
# DEVIATION 5108 (the Mahalanobis fold: difference first, `a` then `j`
# ascending, pinned products). Row 117; gauss_check.
@always_inline
def gauss_q_cell[REV: Bool = False](x: FPtr, d: Int, means: FPtr, pchol: FPtr, kc: Int, dst: FPtr, cell: Int):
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
            var a = j - aa if REV else aa
            var diff = ftz(ftz(x[i * d + a]) - ftz(means[k * d + a]))
            y = ftz(y + ftz(identical_mul(diff, pchol[k * d * d + a * d + j])))
        acc = ftz(acc + ftz(identical_mul(y, y)))
    dst[cell] = acc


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
        var v = ftz(c[k] - ftz(identical_mul(Float32(0.5), q[i * kc + k])))
        q[i * kc + k] = v
        if k == 0 or v > mx:
            mx = v
    var s = Float32(0)
    for k in range(kc):
        s = ftz(s + ftz(identical_exp(ftz(q[i * kc + k] - mx))))
    var lse = ftz(mx + ftz(identical_log(s)))
    for k in range(kc):
        q[i * kc + k] = ftz(q[i * kc + k] - lse)
    lpn[i] = lse


@always_inline
def exp_cell(src: FPtr, dst: FPtr, t: Int):
    dst[t] = ftz(identical_exp(src[t]))


def argmax_row(src: FPtr, kc: Int, dst: IPtr, t: Int):
    """`dst[t]` = the first column of row `t` (`kc` wide) holding its
    largest value: a strict `>` walk from column 0, so a tie goes to the
    lowest index (the fit's label rule and the Python `predict`'s)."""
    var bk = 0
    var bv = src[t * kc]
    for k in range(1, kc):
        var v = src[t * kc + k]
        if v > bv:
            bv = v
            bk = k
    dst[t] = Int32(bk)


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
        acc = nk_step(acc, resp[i * kc + k])
    dst[k] = nk_final(acc)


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
        col.append(resp[i * kc + k])
    dst[k] = nk_final(gmm_nk_fold_levels(col))


@always_inline
def xk_cell(resp: FPtr, x: FPtr, n: Int, d: Int, kc: Int, nk: FPtr, dst: FPtr, cell: Int):
    """means[k, a] = sum_i resp[i, k] x[i, a] / nk[k]."""
    var k = cell // d
    var a = cell - k * d
    var acc = Float32(0)
    for i in range(n):
        acc = xk_step(acc, resp[i * kc + k], x[i * d + a])
    dst[cell] = mean_final(acc, nk[k])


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
        acc = cov_step(acc, resp[i * kc + k], x[i * d + a], x[i * d + b], means[k * d + a], means[k * d + b])
    dst[cell] = cov_final(acc, nk[k], reg, a == b)


# ------------------------------------------------------------------ host RNG
@fieldwise_init
struct SplitMix64(Copyable, Movable):
    """splitmix64 (Steele, Lea, Flood 2014): the lane's one host stream. Host
    code, run the same way in both bindings."""

    var state: UInt64

    def next(mut self) -> UInt64:
        self.state = self.state + UInt64(0x9E3779B97F4A7C15)
        var z = self.state
        z = (z ^ (z >> 30)) * UInt64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> 27)) * UInt64(0x94D049BB133111EB)
        return z ^ (z >> 31)

    def below(mut self, n: Int) -> Int:
        """An index in [0, n): `u % n` (n is far below 2^32 here)."""
        return Int(self.next() % UInt64(n))

    def unit(mut self) -> Float64:
        """A double in [0, 1): the top 53 bits times 2^-53."""
        return Float64(self.next() >> 11) * Float64(1.1102230246251565e-16)


# DEVIATION 5107 (the LEFT child on an exact tie). Row 116; descend_check.
@always_inline
def tree_descend[REV: Bool = False](
    x: FPtr, d: Int, centers: FPtr, nodes: IPtr, labels: IPtr, i: Int
):
    """BisectingKMeans `_predict_recursive` (sklearn cluster/_bisect_k_means.py
    :490-540) for row `i`: from the root (node 0) take the nearer of the two
    child centers, the LEFT one on a tie (`_labels_inertia`'s argmin), until a
    leaf. `nodes` is (left, right, label) per node, left == -1 at a leaf."""
    var node = 0
    while nodes[node * 3] >= 0:
        var l = Int(nodes[node * 3])
        var r = Int(nodes[node * 3 + 1])
        var dl = sq_dist_rows[REV](x, i, centers, l, d)
        var dr = sq_dist_rows[REV](x, i, centers, r, d)
        node = r if dr < dl else l
    labels[i] = nodes[node * 3 + 2]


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
    dissimilarities) (na dak + nb dbk) / (na + nb) - na nb dab / (na + nb)^2, the squared distance of the two
    centroids: the two pinned products summed, one quotient, then na nb dab pinned left to right over the squared
    size pinned, one quotient, subtracted last; median (WPGMC, on SQUARED dissimilarities) (dak + dbk) / 2 - dab / 4,
    each scaling exact. centroid and median, like ward, always from both (the squared matrix is complete; no caller
    gives them a connectivity graph) and clamped at +0 (the subtraction can round below zero)."""
    comptime if LINK == LINK_WARD:
        var t1 = identical_mul(ftz(na + nk), ftz(dak))
        var t2 = identical_mul(ftz(nb + nk), ftz(dbk))
        var t3 = identical_mul(nk, ftz(dab))
        var num = ftz(ftz(ftz(t1) + ftz(t2)) - ftz(t3))
        var w = ftz(identical_div(num, ftz(ftz(na + nb) + nk)))
        return w if w > Float32(0) else Float32(0)
    elif LINK == LINK_CENTROID:
        var s = ftz(na + nb)
        var c1 = ftz(identical_div(ftz(ftz(identical_mul(na, ftz(dak))) + ftz(identical_mul(nb, ftz(dbk)))), s))
        var c2 = ftz(identical_div(ftz(identical_mul(ftz(identical_mul(na, nb)), ftz(dab))), ftz(identical_mul(s, s))))
        var w = ftz(c1 - c2)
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


@always_inline
def lance_williams_rt(
    linkage: Int, dak: Float32, dbk: Float32, dab: Float32, na: Float32, nb: Float32, nk: Float32, has_a: Bool,
    has_b: Bool,
) -> Float32:
    """`lance_williams` with the linkage read at run time, for FlowSOM's consensus merges (x_cluster/flowsom_bodies.mojo
    `fs_cc_merge_update`), which choose among the four scikit-learn linkages per call: the same four formulas it
    chose among before (lane w530-t9: the SciPy-only codes are not reachable here; any other code is average, as
    before). The agglomerative loop itself picks a compile-time variant once per step or launch."""
    if linkage == LINK_WARD:
        return lance_williams[LINK_WARD](dak, dbk, dab, na, nb, nk, has_a, has_b)
    if linkage == LINK_COMPLETE:
        return lance_williams[LINK_COMPLETE](dak, dbk, dab, na, nb, nk, has_a, has_b)
    if linkage == LINK_SINGLE:
        return lance_williams[LINK_SINGLE](dak, dbk, dab, na, nb, nk, has_a, has_b)
    return lance_williams[LINK_AVERAGE](dak, dbk, dab, na, nb, nk, has_a, has_b)

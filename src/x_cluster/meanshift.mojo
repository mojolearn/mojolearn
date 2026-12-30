# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""MeanShift (lane/algos-cluster). Reference: scikit-learn
`sklearn/cluster/_mean_shift.py` (`estimate_bandwidth` :35-95,
`_mean_shift_single_seed` :97-120, `MeanShift.fit` :450-540).

The bandwidth, when not given, is the mean over the rows of the distance to
the `int(n * quantile)`-th nearest row (itself included): the n x n squared
distances and the row order statistic are the device's
(`ops.kth`, an exact selection on the float bits), the roots
and their sum the device's float-float fold (`post_bodies`), the mean one
host division. Every seed's shift loop
is ONE device thread (`bodies.meanshift_seed`), the flat kernel over all rows
in ascending order. The bin seeds and the post-processing are device
primitives (lane cgr2-cluster): the centers with a nonzero intensity kept
per distinct center (the last seed's intensity, a dict), sorted by
(intensity, coordinates) descending, a center within the bandwidth of a kept
one dropped, then the nearest center per row (the lowest index on a tie), -1
beyond the bandwidth when not `cluster_all`."""
from checks.numerics import ftz, identical_mul
from neighbors.impl.ball_cover.common import RBC_METRIC_DEFAULT, rbc_cmp_bound
from x_cluster.ops import ClusterOps
from x_cluster.bodies import MSI_SCRATCH_PER_SEED
from cluster.plus_plus_cells import FM_SQRT
from x_cluster.optics import dist_slot


def x_slot_or_put[O: ClusterOps](mut ops: O, x: List[Float32], x_slot: Int) raises -> Int:
    """X as a float slot of `ops`: `x_slot` itself when X is already there (THE FOLD X WORD's slot,
    x_cluster/device_execution.mojo `_fold_execute`; read-only uses), else `x` put once."""
    if x_slot >= 0:
        return x_slot
    return ops.put(x)


def x_slot_copy[O: ClusterOps](mut ops: O, x: List[Float32], x_slot: Int, count: Int) raises -> Int:
    """A fresh float slot holding X (`count` words) for a caller that writes it: a device copy of `x_slot`
    when X is already there, else `x` put. The same words either way."""
    if x_slot < 0:
        return ops.put(x)
    var s = ops.alloc(count)
    ops.copy_from(x_slot, 0, count, s)
    return s


def estimate_bandwidth_ops[O: ClusterOps](
    mut ops: O, x: List[Float32], n: Int, d: Int, quantile: Float64, x_slot: Int = -1
) raises -> Float32:
    var k = Int(Float64(n) * quantile)
    if k < 1:
        k = 1
    var xs = x_slot_or_put(ops, x, x_slot)
    var dm = dist_slot(ops, n * n)
    ops.sqdist(xs, n, xs, n, d, dm)
    var kt = ops.zeros(n)
    ops.kth(dm, n, n, k, kt)
    # the mean of the roots: the float-float fold on the device
    var acc = ops.sum_ff(kt, -1, -1, n, FM_SQRT)
    return Float32(acc / Float64(n))


def meanshift_fit[O: ClusterOps](
    mut ops: O, x: List[Float32], n: Int, d: Int, bandwidth_in: Float32, seeds_in: List[Float32],
    n_seeds_in: Int, cluster_all: Bool, max_iter: Int, bin_seeding: Bool, min_bin_freq: Int,
    mut centers_out: List[Float32], mut labels: List[Int32], mut bw_out: Float32, mut n_iter: Int,
    x_slot: Int = -1,
) raises:
    """`x_slot`: X already in a float slot of `ops` (THE FOLD X WORD, lane vdf-scope-cluster6), `x` then a
    placeholder; the seeds the shift moves are device copies of it."""
    var bw = bandwidth_in
    if bw <= Float32(0):
        bw = estimate_bandwidth_ops(ops, x, n, d, 0.3, x_slot)
    # lane w696c: an ESTIMATE of 0 is served, as scikit-learn's MeanShift.fit serves it (_mean_shift.py: only the given
    # `bandwidth` is constrained above 0; the estimate of fewer than 7 rows, or of rows with enough duplicates, is 0 and
    # NearestNeighbors(radius=0) finds each row and its duplicates): every distinct row is a center. It was refused in
    # the given bandwidth's words. A NaN estimate still is
    if not (bw >= Float32(0)):
        raise Error("bandwidth needs to be greater than zero or None, got " + String(bw))
    # within radius 0 the mean of the rows is the seed itself: one pass (it counts the copies), and the seeds stay the
    # centers (`kept_seeds`), never the float32 mean of the copies, which may round off them and leave every row outside
    # a radius of 0 (scikit-learn's float64 sums of the copies are exact)
    var shifts = max_iter if bw > Float32(0) else 0
    bw_out = bw
    var ns = n_seeds_in
    var seeds = seeds_in.copy()
    var xs = x_slot_or_put(ops, x, x_slot)
    var cs: Int
    if ns == 0 and bin_seeding and bw != Float32(0):
        # sklearn `get_bin_seeds` on the device: every row's bin, the first
        # row of each distinct bin, the bins with at least min_bin_freq rows
        # in first-seen order (`ops.bin_seeds`); the rows themselves when
        # every row is its own bin
        var bs = ops.alloc(n * d)
        ns = ops.bin_seeds(xs, n, d, bw, min_bin_freq, bs)
        if ns == 0:
            raise Error("No point was within bandwidth=" + String(bw) + " of any seed. Try a different seeding strategy or increase the bandwidth.")
        if ns == n:
            cs = x_slot_copy(ops, x, x_slot, n * d)
        else:
            cs = bs
    elif ns == 0:
        ns = n
        cs = x_slot_copy(ops, x, x_slot, n * d)
    else:
        cs = ops.put(seeds)
    # K6: the blocked fold keeps a chunk partial per seed beside its sums
    var sc = ops.zeros(MSI_SCRATCH_PER_SEED * ns * d)
    var it_s = ops.zeros_i(ns)
    var ic_s = ops.zeros_i(ns)
    var stop = ftz(identical_mul(Float32(1e-3), bw))
    var kept_seeds = -1
    if shifts == 0 and bw == Float32(0):
        kept_seeds = ops.alloc(ns * d)
        ops.copy_from(cs, 0, ns * d, kept_seeds)
    # ONE BOUNDARY RULE (lane w1032): within the bandwidth is `d^2 <= bandwidth^2`, the bound of every radius search
    # (rbc_cmp_bound; scikit-learn's reduced distance), in the shifts, the suppression and the orphans' test. The root
    # was compared: float32 rounds the root of 1 + 2^-23 to 1, so a row beyond the bandwidth counted as within it
    var bw2 = rbc_cmp_bound(RBC_METRIC_DEFAULT, bw)
    ops.meanshift(xs, n, d, bw2, stop, shifts, cs, ns, sc, ic_s, it_s)
    if kept_seeds >= 0:
        cs = kept_seeds
    # THE POST-PROCESSING ON THE DEVICE (lane cgr2-cluster): the distinct
    # centers (the dict: first insertion, last intensity), their sort by
    # (intensity, coordinates) descending, the radius suppression by rounds
    # (the lowest undecided center is kept and drops the undecided ones
    # within the bandwidth: the reference's greedy loop), the labels.
    var us = ops.alloc(ns * d)
    var m = ops.ms_unique(cs, ic_s, it_s, ns, d, us, n_iter)
    if m == 0:
        raise Error("No point was within bandwidth=" + String(bw) + " of any seed. Try a different seeding strategy or increase the bandwidth.")
    var dd_s = ops.alloc(m * m)
    ops.sqdist(us, m, us, m, d, dd_s)
    var cs2 = ops.alloc(m * d)
    var kc = ops.ms_suppress(us, dd_s, m, d, bw2, cs2)
    var ls = ops.zeros_i(n)
    var ds = ops.zeros(n)
    ops.nearest(xs, n, cs2, kc, d, ls, ds)
    if not cluster_all:
        ops.ms_noise(ls, ds, n, bw2)
    centers_out = ops.get(cs2, kc * d)
    ops.leave_i(ls, n)
    labels = ops.get_i(ls, n)

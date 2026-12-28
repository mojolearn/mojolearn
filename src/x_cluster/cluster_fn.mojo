# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CLUSTERING FITS' STEPS AS FUNCTIONS (lanes w520-s3a and w913b): scikit-learn's kmeans_plusplus, estimate_bandwidth,
get_bin_seeds, cluster_optics_dbscan and cluster_optics_xi. Each is the ONE body the fits already run, on slots of the
column's ops: the k-means family's seeding (cluster/plus_plus_cells.mojo `kmeans_plusplus_slots`), MeanShift's estimate and
bin seeding (`estimate_bandwidth_ops`, `ops.bin_seeds`), OPTICS' two extractions (`ops.optics_dbscan`, `optics_xi_slots`).
An array of the call is a slot over the words where the caller has them, an answer a slot
(x_cluster/lent_slots.mojo). The k picked rows and the drawn rows are taken where X lies: by the device from an X lent
there, from the caller's own words otherwise, so a host call uploads and downloads no row it does not need (audit w913c).
State: none."""
from cluster.impl.detail.host_rng import HostRng
from cluster.plus_plus_cells import kmeans_plusplus_slots
from core.hostptr import f32_ptr
from x_cluster.bodies import SplitMix64
from x_cluster.meanshift import estimate_bandwidth_ops
from x_cluster.ops import ClusterOps


def kmeans_plusplus_run[O: ClusterOps](
    mut ops: O, xs: Int, n: Int, d: Int, k: Int, seed: Int, trials: Int, w: List[Float32], w_slot: Int = -1
) raises -> Int:
    """scikit-learn's `_kmeans_plusplus` of the n x d rows in slot `xs`: the int slot of the k row numbers. `w` the n
    sample weights (empty: unit), or `w_slot` (lane w997; -1: none) the float slot of `ops` that holds them where
    the column reads them; `trials` 0: 2 + int(log(k))."""
    if k < 1 or k > n:
        raise Error("ValueError: n_samples=" + String(n) + " should be >= n_clusters=" + String(k) + ".")
    var rng = HostRng(UInt64(seed))
    return kmeans_plusplus_slots(ops, xs, n, d, k, rng, w, trials, w_slot)


def host_rows(address: Int, d: Int, rows: List[Int32]) raises -> List[Float32]:
    """The rows numbered `rows`, of width d, of the caller's float32 matrix at host `address`."""
    var x = f32_ptr(address)
    var taken = List[Float32](capacity=len(rows) * d)
    for q in range(len(rows)):  # small-loop(the picked or drawn rows alone, once per call)
        var first = Int(rows[q]) * d
        for f in range(d):
            taken.append(x[unsafe_offset=first + f])
    return taken^


def estimate_bandwidth_run[O: ClusterOps](
    mut ops: O, address: Int, there: Bool, n: Int, d: Int, quantile: Float64, samples: Int, seed: Int
) raises -> Float64:
    """MeanShift's own estimate over the n x d rows at `address` (`there`: on the device), or over `samples` of them drawn
    without replacement when fewer than all are asked for (0: all; scikit-learn's `random_state.permutation(n)[:n_samples]`;
    the draws here are this library's splitmix64: a swap a row, serial by nature, beside the estimate's own samples x
    samples distances)."""
    var unread = List[Float32]()  # (the rows are a slot)
    if samples == 0 or samples >= n:  # every row: their order changes no distance
        var xs = ops.lend(address, n * d, there)
        return Float64(estimate_bandwidth_ops(ops, unread, n, d, quantile, xs))
    var rng = SplitMix64(UInt64(seed))
    var rows = List[Int32](capacity=n)
    for i in range(n):  # small-loop(the row numbers the draw swaps)
        rows.append(Int32(i))
    var drawn = List[Int32](capacity=samples)
    for t in range(samples):  # driver-loop: over the drawn rows
        rows.swap_elements(t, t + rng.below(n - t))
        drawn.append(rows[t])
    if not there:  # only the drawn rows go up
        return Float64(estimate_bandwidth_ops(ops, host_rows(address, d, drawn), samples, d, quantile))
    var xs = ops.lend(address, n * d, True)
    var part = ops.alloc(samples * d)
    var ids = ops.put_i(drawn)
    ops.gather_rows(xs, d, ids, samples, part)
    return Float64(estimate_bandwidth_ops(ops, unread, samples, d, quantile, part))


def bin_seeds_run[O: ClusterOps](
    mut ops: O, xs: Int, n: Int, d: Int, bin_size: Float32, min_bin_freq: Int, mut seeds: Int
) raises -> Int:
    """MeanShift's bin seeding (`ops.bin_seeds`, as meanshift_fit runs it): the count of the seeds and their slot; the rows
    themselves when every row is its own bin, as scikit-learn's get_bin_seeds."""
    seeds = ops.alloc(max(n * d, 1))
    var count = ops.bin_seeds(xs, n, d, bin_size, min_bin_freq, seeds)
    if count == n:
        seeds = xs
    return count

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SCIPY'S `scipy.cluster.vq` ON THE CLUSTER FAMILY'S PRIMITIVES (lane w780, 2026-12-23): `whiten`, `vq`, `kmeans` and
`kmeans2`, generic over the column (`ClusterOps`: the CPU column's HostOps, a GPU column's DeviceOps, chosen at compile
time by x_cluster/vq_fn_entry.mojo). The observations and the codes are slots, and so is every answer (lane w913b): the
entry lends the one and hands the other over (x_cluster/lent_slots.mojo).

WHY BESIDE KMeans (AGENTS.md "No duplicates": two names that return different answers). SciPy's `kmeans` stops on the
change of the MEAN DISTANCE (not squared) and throws away a code that loses its observations; `kmeans2` runs a given
number of steps and keeps such a code where it was, and its labels are those of the last step's start. KMeans stops on
the centers' movement and moves an empty cluster. The steps are the family's own: the nearest code (`nearest`), the sums
and counts per code (`fs_code_sums`, FlowSOM's), the k-means++ rows (`kmeans_plusplus_slots`), the mean and the
covariance (`fs_moments`); the means per code and the columns' deviations are x_cluster/vq_bodies.mojo.

RANDOM STARTS. SciPy draws with NumPy's generator; here the draws are the family's splitmix64 stream of the seed, and no
seed is the seed 0, so an unseeded call gives the same answer on every run and device.

HOST WORK, once per start (model structure, k or d words, never the observations): the k row numbers of 'points'; for
'random' the factor of the d x d covariance and k x d normal draws. Per step of `kmeans` the host reads one mean distance
and the k counts, which decide what happens next; the best start's codes stay on the column. No state."""
from cluster.impl.detail.host_rng import HostRng
from cluster.plus_plus_cells import FM_SQRT, kmeans_plusplus_slots
from checks.numerics import ftz, identical_mul
from core.philox_neural import neural_normal_words
from x_cluster.ops import ClusterOps
from x_cluster.flowsom_bodies import fs_sums_words, fs_moment_words
from x_cluster.harmony_bodies import hm_chol_block, HM_CHUNK_MIN, HM_THREADS

comptime VQ_INIT_RANDOM = 0
comptime VQ_INIT_POINTS = 1
comptime VQ_INIT_PP = 2
comptime VQ_INIT_MATRIX = 3


struct VqCodes(Movable):
    """vq's answer: the slots of each observation's nearest code (int) and its distance."""
    var code: Int
    var dist: Int

    def __init__(out self, code: Int, dist: Int):
        self.code = code
        self.dist = dist


struct VqBook(Movable):
    """kmeans' answer (the slot of the k x d codes, the mean distance) and kmeans2's (the codes, the int slot of the
    labels, how many steps met an empty cluster)."""
    var book: Int
    var k: Int
    var distortion: Float64
    var label: Int
    var missing: Int

    def __init__(out self):
        self.book = -1
        self.k = 0
        self.distortion = 0.0
        self.label = -1
        self.missing = 0


def whiten_run[O: ClusterOps](mut ops: O, xs: Int, n: Int, d: Int, mut flat: Bool) raises -> Int:
    """SciPy's `whiten(obs)` of the rows in slot `xs`: the slot of each column over its standard deviation (over n); a
    column that does not vary stays as it is, and `flat` says there is one."""
    var mean = ops.zeros(d)
    var z = ops.alloc(n * d)
    ops.center_cols(xs, n, d, mean, z)
    var spread = ops.zeros(2 * d)
    ops.vq_spread(z, n, d, spread)
    ops.fs_scale(xs, n, d, spread, True, z)
    var words = ops.get(spread, 2 * d)
    flat = False
    for f in range(d):  # small-loop(one compare per column, once per call)
        if words[d + f] != Float32(0):
            flat = True
    return z


def vq_run[O: ClusterOps](mut ops: O, xs: Int, n: Int, d: Int, bs: Int, k: Int) raises -> VqCodes:
    """SciPy's `vq(obs, code_book)`: the nearest code of each observation (the lowest number on a tie) and its euclidean
    distance."""
    var code = ops.zeros_i(n)
    var dist = ops.alloc(n)
    ops.nearest(xs, n, bs, k, d, code, dist)
    ops.sqrt(dist, n)
    return VqCodes(code, dist)


def _distinct_rows(n: Int, k: Int, mut rng: HostRng) -> List[Int32]:
    """k different row numbers below n: the first k places of a shuffle, drawn one at a time."""
    var rows = List[Int32](capacity=n)
    for i in range(n):  # small-loop(the row numbers, once per start)
        rows.append(Int32(i))
    var got = List[Int32](capacity=k)
    for c in range(k):  # small-loop(serial by nature: each draw is from the rows the draws before it left)
        var j = c + rng.next_index(n - c)
        var picked = rows[j]
        rows[j] = rows[c]
        got.append(picked)
    return got^


def _start_points[O: ClusterOps](mut ops: O, xs: Int, n: Int, d: Int, k: Int, mut rng: HostRng, book: Int) raises:
    """'points': k different observations."""
    var ids = ops.put_i(_distinct_rows(n, k, rng))
    ops.gather_rows(xs, d, ids, k, book)


def _start_random[O: ClusterOps](mut ops: O, xs: Int, n: Int, d: Int, k: Int, mut rng: HostRng, book: Int) raises:
    """'random': k draws of the normal distribution with the observations' mean and covariance (over n - 1; one
    observation has none: every draw is the observation). The covariance's diagonal is raised by a millionth, so the
    factor exists when the observations span fewer than d directions."""
    var mean = ops.zeros(d)
    var cov = ops.zeros(d * d)
    var parts = ops.alloc(fs_moment_words(n, d))
    ops.fs_moments(xs, n, d, mean, cov, parts)
    var mu = ops.get(mean, d)
    var low = ops.get(cov, d * d)
    if n < 2:
        for w in range(d * d):  # small-loop(the d x d words)
            low[w] = Float32(0)
    for f in range(d):  # small-loop(the diagonal)
        low[f * d + f] = ftz(low[f * d + f] + ftz(identical_mul(low[f * d + f], Float32(1e-6))))
    hm_chol_block(low.unsafe_ptr(), d, 0)
    var codes = List[Float32](capacity=k * d)
    var g = List[Float32](length=d, fill=Float32(0))
    for _ in range(k):  # small-loop(the k codes, once per start)
        for f in range(d):
            var bits = rng.next_u64()
            g[f] = neural_normal_words(UInt32(bits & UInt64(0xFFFFFFFF)), UInt32(bits >> UInt64(32)))
        for f in range(d):
            var s = mu[f]
            for e in range(f + 1):
                s = ftz(s + ftz(identical_mul(low[f * d + e], g[e])))
            codes.append(s)
    ops.set(book, codes)


def _descend[O: ClusterOps](
    mut ops: O, xs: Int, n: Int, d: Int, k_in: Int, thresh: Float64, book: Int, spare: Int, code: Int, dist: Int,
    sums: Int, parts: Int, mut k: Int,
) raises -> Float64:
    """SciPy's `_kmeans`: from the k_in codes of slot `book` until the mean distance changes by no more than `thresh`;
    the codes left are `k` rows of `book`. Returns the mean distance to them. `spare`, `sums`, `parts`: scratch."""
    k = k_in
    var last = 0.0
    var step = 0
    while True:  # driver-loop: over the steps (each reads the codes the last one left)
        ops.nearest(xs, n, book, k, d, code, dist)
        var mean = ops.sum_ff(dist, -1, -1, n, FM_SQRT) / Float64(n)
        ops.fs_code_sums(xs, n, d, code, k, sums, parts)
        ops.vq_means(sums, k, d, book)
        var counts = ops.get(sums, k * (d + 1))
        var kept = List[Int32](capacity=k)
        for c in range(k):  # small-loop(one compare per code)
            if counts[c * (d + 1) + d] > Float32(0):
                kept.append(Int32(c))
        if len(kept) < k:
            k = len(kept)
            var ids = ops.put_i(kept)
            ops.gather_rows(book, d, ids, k, spare)
            ops.copy_from(spare, 0, k * d, book)
        var change = mean - last if mean > last else last - mean
        last = mean
        step += 1
        # (a change of 0 ends it whatever `thresh` is: a negative one would never end)
        if step > 1 and (change == 0.0 or not (change > thresh)):
            break
    ops.nearest(xs, n, book, k, d, code, dist)
    return ops.sum_ff(dist, -1, -1, n, FM_SQRT) / Float64(n)


def vq_kmeans_run[O: ClusterOps](
    mut ops: O, xs: Int, n: Int, d: Int, guess: List[Float32], k: Int, starts: Int, thresh: Float64, seed: UInt64
) raises -> VqBook:
    """SciPy's `kmeans(obs, k_or_guess, iter, thresh, rng=)`: `guess` (k x d) not empty: one descent from it; else the best
    of `starts` descents, each from k different observations."""
    var book = ops.zeros(k * d)
    var spare = ops.zeros(k * d)
    var code = ops.zeros_i(n)
    var dist = ops.alloc(n)
    var outs = k * (d + 1)
    var sums = ops.zeros(outs)
    # the parts of any count of codes up to k (`hm_parts`: at most a chunk per HM_CHUNK_MIN rows, and at most
    # HM_THREADS words and one more round of the outputs)
    var parts = ops.alloc(min(HM_THREADS + outs, max(1, (n + HM_CHUNK_MIN - 1) // HM_CHUNK_MIN) * outs))
    var best = VqBook()
    var left = k
    best.book = book
    if len(guess) > 0:
        ops.set(book, guess)
        best.distortion = _descend(ops, xs, n, d, k, thresh, book, spare, code, dist, sums, parts, left)
        best.k = left
        return best^
    if starts > 1:
        best.book = ops.alloc(k * d)  # the best start's codes, kept while the next ones run
    var rng = HostRng(seed)
    for start in range(starts):  # driver-loop: over the starts (one stream of draws; the best of them is kept)
        _start_points(ops, xs, n, d, k, rng, book)
        var got = _descend(ops, xs, n, d, k, thresh, book, spare, code, dist, sums, parts, left)
        if start == 0 or got < best.distortion:
            best.distortion = got
            best.k = left
            if starts > 1:
                ops.copy_from(book, 0, left * d, best.book)
    return best^


def vq_kmeans2_run[O: ClusterOps](
    mut ops: O, xs: Int, n: Int, d: Int, guess: List[Float32], k: Int, steps: Int, minit: Int, seed: UInt64,
    refuse_missing: Bool, missing_text: String,
) raises -> VqBook:
    """SciPy's `kmeans2(data, k, iter, minit=, missing=, rng=)`: `steps` rounds of labels and means from `guess` (k x d;
    VQ_INIT_MATRIX) or a drawn start; a code without an observation keeps its place, or the call is refused."""
    var book = ops.zeros(k * d)
    var rng = HostRng(seed)
    if minit == VQ_INIT_MATRIX:
        ops.set(book, guess)
    elif minit == VQ_INIT_POINTS:
        _start_points(ops, xs, n, d, k, rng, book)
    elif minit == VQ_INIT_PP:
        var picks = kmeans_plusplus_slots(ops, xs, n, d, k, rng)
        ops.gather_rows(xs, d, picks, k, book)
    else:
        _start_random(ops, xs, n, d, k, rng, book)
    var code = ops.zeros_i(n)
    var dist = ops.alloc(n)
    var sums = ops.zeros(k * (d + 1))
    var parts = ops.alloc(fs_sums_words(n, k, d))
    var res = VqBook()
    res.k = k
    for _ in range(steps):  # driver-loop: over the steps
        ops.nearest(xs, n, book, k, d, code, dist)
        ops.fs_code_sums(xs, n, d, code, k, sums, parts)
        ops.vq_means(sums, k, d, book)
        var counts = ops.get(sums, k * (d + 1))
        for c in range(k):  # small-loop(one compare per code)
            if not (counts[c * (d + 1) + d] > Float32(0)):
                if refuse_missing:
                    raise Error(missing_text)
                res.missing += 1
                break
    res.book = book
    res.label = code
    return res^

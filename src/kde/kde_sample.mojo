# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""KernelDensity.sample: THE ONE BODY of a draw (`kde_sample_draw`), called by the host column's tasks
(`kde_sample_host`, kde/kde_native_host.mojo) and by the device kernel (kde/resident_fit.mojo `kde_sample_kernel`,
the GPU image's resident fit), so every column writes the same words.

scikit-learn's sample (sklearn/neighbors/_kde.py): draw a training row (uniformly, or by its sample weight), then the
kernel's offset about it: gaussian `rng.normal(data[i], bandwidth)`; tophat a point uniform in the ball of radius
bandwidth about data[i]. The draws come from core/philox_neural.mojo's counter-based stream (each word a pure function
of (seed, stream, index): written in any order, on any core or thread, the same words on every column):

    stream 0  the uniform that picks draw j's row          index j
    stream 1  the normals of draw j                         index j * features + feature
    stream 2  tophat: the uniform of draw j's radius        index j

Float32 operations through the identical seams, flushed, in a fixed order; no float64 (the Apple GPU has none): the
unweighted pick is the integer floor((k * 2^-24) * rows) = (k * rows) >> 24 of the uniform's 24-bit word k, exact; the
weighted pick searches the float32 cumulative weights (`kde_sample_cumulative`) for u * total.
"""

from core.philox_neural import neural_normal_at, neural_unit_at
from core.host_parallel import host_parallelize
from checks.numerics import ftz, identical_mul, identical_div, identical_sqrt, identical_pow

comptime KDE_STREAM_PICK = UInt32(0)
comptime KDE_STREAM_NORMAL = UInt32(1)
comptime KDE_STREAM_RADIUS = UInt32(2)
#: draws per host task and threads per device block
comptime KDE_SAMPLE_ROWS = 256


@always_inline
def kde_sample_pick(u: Float32, rows: Int, weighted: Bool, cum: MutPointer[Float32, MutAnyOrigin],
                    total: Float32) -> Int:
    """The training row of a draw from its uniform u in [0, 1) (core/philox_unit.mojo `neural_unit`: k * 2^-24, k a
    24-bit integer, exact in float32). Unweighted, scikit-learn's `(u * n).astype(int64)`: (k * rows) >> 24, the same
    integer exactly. Weighted, its `searchsorted(cumsum(sample_weight), u * sum)`: the first row whose cumulative
    weight is at least u * total (side 'left'), a binary search over `cum` (rows float32 words, `total` its last)."""
    if not weighted:
        var k = Int(u * Float32(16777216.0))  # (2^24: a power of two, so the product is exact)
        return min((k * rows) >> 24, rows - 1)
    var want = ftz(identical_mul(u, total))
    var lo = 0
    var hi = rows
    while lo < hi:  # small-loop(one binary search: log2 of the training rows)
        var mid = (lo + hi) // 2
        if cum.unsafe_load(mid) < want:
            lo = mid + 1
        else:
            hi = mid
    return min(lo, rows - 1)


@always_inline
def kde_sample_draw(j: Int, d: Int, rows: Int, weighted: Bool, total: Float32, gaussian: Bool, bw: Float32,
                    seed_lo: UInt32, seed_hi: UInt32, train: MutPointer[Float32, MutAnyOrigin],
                    cum: MutPointer[Float32, MutAnyOrigin], dst: MutPointer[Float32, MutAnyOrigin]):
    """Draw j into row j of `dst` (d float32 words), from the training rows `train` (rows x d). gaussian: each word
    fma(bandwidth, z, data[i, k]) (`neural_normal_at`). tophat: the direction of d standard normals z and the radius
    bandwidth * v^(1/d) of one more uniform v: the same law as scikit-learn's construction (its radius bandwidth *
    gammainc(d/2, |z|^2/2)^(1/d): that gammainc is uniform on (0, 1) and independent of the direction), drawn with
    one uniform where float32's 1 - Q of the incomplete gamma would lose the small radii."""
    var i = kde_sample_pick(neural_unit_at(seed_lo, seed_hi, KDE_STREAM_PICK, j), rows, weighted, cum, total)
    var src = train.unsafe_offset(i * d)
    var out = dst.unsafe_offset(j * d)
    if gaussian:
        for k in range(d):  # small-loop(one draw's features)
            out.unsafe_store(k, neural_normal_at(seed_lo, seed_hi, KDE_STREAM_NORMAL, j * d + k, src.unsafe_load(k), bw))
        return
    var s2 = Float32(0)
    for k in range(d):  # small-loop(one draw's features: the normals and their squared norm)
        var z = neural_normal_at(seed_lo, seed_hi, KDE_STREAM_NORMAL, j * d + k, Float32(0), Float32(1))
        out.unsafe_store(k, z)
        s2 = ftz(s2 + ftz(identical_mul(z, z)))
    var v = neural_unit_at(seed_lo, seed_hi, KDE_STREAM_RADIUS, j)
    var scale = Float32(0)
    if s2 > Float32(0) and v > Float32(0):
        var radius = ftz(identical_mul(bw, ftz(identical_pow(v, ftz(identical_div(Float32(1), Float32(d)))))))
        scale = ftz(identical_div(radius, ftz(identical_sqrt(s2))))
    for k in range(d):  # small-loop(one draw's features: the point)
        out.unsafe_store(k, ftz(src.unsafe_load(k) + ftz(identical_mul(out.unsafe_load(k), scale))))


def kde_sample_cumulative(weights: Int, rows: Int) -> List[Float32]:
    """The training weights' cumulative sums as the pick reads them: summed in float64 in row order (numpy's cumsum),
    each kept as a flushed float32 word; the last is the total. A prefix sum, serial by nature: once per call on the
    host column, once per resident fit on the GPU image (resident_fit.mojo `kde_sample_resident`, beside the fit's
    own host sum of the same weights, `host_sum_weights`)."""
    var cum = List[Float32](length=rows, fill=Float32(0))
    var w = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=weights)
    var total = Float64(0)
    for r in range(rows):  # serial by nature: the prefix sum of the training weights
        total += Float64(w[unsafe_offset=r])
        cum[r] = ftz(Float32(total))
    return cum^


def kde_sample_host(train: Int, weights: Int, dst: Int, rows: Int, d: Int, n: Int, gaussian: Bool, bw: Float32,
                    seed_lo: UInt32, seed_hi: UInt32):
    """The host column's draws: n rows into `dst` (n x d float32) from the host training rows `train` (rows x d) and
    weights (`weights` 0: none), in tasks of KDE_SAMPLE_ROWS draws across the host's cores, each draw the one body."""
    var weighted = weights != 0
    var cum = kde_sample_cumulative(weights, rows) if weighted else List[Float32](length=1, fill=Float32(0))
    var total = cum[rows - 1] if weighted else Float32(0)
    var cum_at = Int(cum.unsafe_ptr())
    var tasks = (n + KDE_SAMPLE_ROWS - 1) // KDE_SAMPLE_ROWS

    def _draws(t: Int) {imm n, imm d, imm rows, imm weighted, imm total, imm gaussian, imm bw, imm seed_lo,
                        imm seed_hi, imm train, imm cum_at, imm dst}:
        var tp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=train)
        var cp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=cum_at)
        var dp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=dst)
        var first = t * KDE_SAMPLE_ROWS
        var last = min(first + KDE_SAMPLE_ROWS, n)
        for j in range(first, last):  # small-loop(the draws of one task)
            kde_sample_draw(j, d, rows, weighted, total, gaussian, bw, seed_lo, seed_hi, tp, cp, dp)

    host_parallelize(_draws, tasks, n * d)
    _ = len(cum)  # read through its address by the tasks above

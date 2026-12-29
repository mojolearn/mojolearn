# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RAFT `cpp/include/raft/stats/detail/trustworthiness_score.cuh` (ebf9268;
cuVS `cpp/src/stats/detail/trustworthiness_score.cuh` is the same text and
is what cuML 26.08 links through `trustworthiness.cu`).

THEIRS (:122-207), `distance_type = L2SqrtUnexpanded` (the one cuML
instantiates, trustworthiness.cu:25-33):

    emb_ind = brute_force_knn(X_embedded, k = n_neighbors + 1)              (:81-108 run_knn)
    for each batch of rows of X:
        X_dist = pairwise_distance(X[batch], X, L2SqrtUnexpanded)
        X_ind  = sort_cols_per_row(X_dist)                                  a per-row key-value radix sort
        lookup_table[sample, X_ind[sample, rank]] = rank                    (:29-39 build_lookup_table)
        compute_rank (:52-69): for each (sample, one of its k+1 embedded neighbors):
            r = lookup_table[sample, emb_nn]; tmp = r - (n_neighbors + 1) + 1
            if tmp > 0: atomicAdd(rank, double(tmp))
    t = 1 - (2 / ((n * n_neighbors) * (2n - 3 n_neighbors - 1))) * t        (:204)

sklearn `trustworthiness(X, X_embedded, n_neighbors=5)`: the same sum
(`ranks = inverted_index[..., ind_X_embedded] - n_neighbors; t = sum(ranks
[ranks > 0])`, self excluded from both neighborhoods -- RAFT's k+1 includes
self at rank 0, which contributes `0 - k <= 0`, nothing) and the same
closed form.

THE SUM IS INTEGER (their `double` accumulator holds integers below 2^53
exactly), so it is order-free and identity-safe; the one float op is the
host's closed form, correctly rounded everywhere. What is NOT integer is
the two neighbor structures it reads: the embedded k-NN and the rank of
every embedded neighbor in the original space, both decided by Float32
distances and their ties.

=========================================================================
DEVIATION 655 (metrics lane, 2026-08-23): THE RANKS ARE COUNTED, NOT
SORTED, AND THE EMBEDDED k-NN IS THIS REPOSITORY'S `knn_search`.
=========================================================================
(1) THEIRS sorts every row of X's full n x n distance matrix
(`sort_cols_per_row`, a stable radix sort over a `batchSize x n` tile,
then a lookup table) and reads k+1 entries of it. OURS computes, per row
i and per embedded neighbor e, `rank(e) = #{j : d(i,j) < d(i,e)} + #{j :
d(i,j) == d(i,e) and j < e}` -- the position a STABLE ascending sort of
`d(i, .)` keyed by the Float32 bits gives column e (equal keys keep
column order, `cub::DeviceSegmentedRadixSort` is stable), so it is the
SAME INTEGER as their lookup, with O(n k) work per row instead of a sort
and a materialized lookup table. The distance `d(i, .)` is
`metrics/checks/pinned_distance.mojo`'s one-thread unexpanded L2
(exactly `L2SqrtUnexpanded`, through `identical_mul_add`/`ftz`/
`identical_sqrt`), so the comparison compares the same bits on every
vendor. (2) THEIRS calls `brute_force_knn` on X_embedded with
`L2SqrtUnexpanded`; OURS calls `neighbors/estimator.mojo::knn_search`,
the repository's one k-NN entry (cuVS's fused EXPANDED L2 arm under
FAST, the pinned expanded tile under IDENTICAL, IDENTITY_PATHS row 24),
with `k = n_neighbors + 1`. Expanded and unexpanded distances can order
two NEAR-TIED embedded neighbors differently in the last bit; the rank
sum then moves by an integer. Measured on the hashed fixture the neighbor
sets agree with a Float64 host k-NN on every row (trustworthiness_check.
mojo reports the count); a second k-NN kernel for the unexpanded metric
would be neighbors/'s to add and is named in the README's hand-off. The
rank sum lands as one Int32 partial per row (<= TRUST_MAX_K n), summed in
Int64 (DEVIATION 652's reason: no 64-bit atomic on Apple). A threadgroup
slab holds TRUST_MAX_K neighbor distances; more neighbors take one launch
and one fold for each window of that many.
"""

# DEVIATION 2486: bulk host staging; stream/lifetime boundaries unchanged.
from core.classical_fast_nvamd import CF_IDN_TRUST_DEV, CF_IDN_TRUST_NO_STAGE
from core.hostptr import copy_f32
from std.math import fma
from std.atomic import Atomic
from max.gpu import thread_idx
from std.math import ceildiv
from std.memory import stack_allocation
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier

from core.identity_trace import IdentityTrace
from core.device_fold import device_sum_i32
from metrics.checks.pinned_distance import l2sqrt_unexpanded
from core.trust_cells import trust_first_place, trust_given_distance
from metrics.checks.pinned_sum import (
    PINNED_SUM_TPB,
    linear_block_id,
    physical_block_count,
)
# the embedded k-NN, one whole search per metric call, through the nbr stack's entry (sub-lane split-stack-nbr,
# 2026-12-08: its statements moved unchanged to neighbors/trust_knn_run.mojo `trust_embedded_knn`)
from neighbors.seam_knn import seam_trust_embedded_knn
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL

#: lane fam2-prep-metrics (2026-10-04), IDENTICAL, ON by default: the embedded
#: k-NN's sorted index buffer stays on the device and feeds the rank kernel
#: (`_knn_search_traced_retaining`, DEVIATION 2487's retained buffer), so the
#: host walk that copied the n x (k+1) indices into a list and their upload
#: are gone; the list is built only for a caller that asks (`want_idx`) or a
#: card. The same indices, the same integer rank sum: no bit moves.
# TOMBSTONE: MOJOLEARN_IDN_TRUST_DEV_OFF, MOJOLEARN_IDN_ALL_OFF (old paths, no A/B recorded; umbrella EXP:2438) deleted 2026-11-15 by lane/expdel2-37-series; code recoverable at d8a165cb14.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_TRUST_DEV_OFF.patch and experiments/removed/MOJOLEARN_IDN_ALL_OFF.patch; record in docs/TOMBSTONES.md.
# lane fast-2-classical (2026-12-02): `or CF_IDN_TRUST_DEV` gives the NVIDIA and AMD fast set this route too (it is faster
# than what fast ran; fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime IDN_TRUST_DEV = (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL) or CF_IDN_TRUST_DEV


#: lane fix-c1-cluster (2026-10-04), IDENTICAL, ON by default: the k-NN reads
#: X_embedded straight from the caller's list (an untracked-origin view of the
#: same bytes; the caller holds the list across the call), so the n x d host
#: staging copy into a pinned host buffer (and that buffer) are gone.
#: The search uploads the same bytes, so the same indices and rank sum: no bit
#: moves.
# TOMBSTONE: MOJOLEARN_IDN_TRUST_NO_STAGE_OFF, MOJOLEARN_IDN_ALL_OFF (old paths, no A/B recorded; umbrella EXP:2438) deleted 2026-11-15 by lane/expdel2-37-series; code recoverable at d8a165cb14.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_TRUST_NO_STAGE_OFF.patch and experiments/removed/MOJOLEARN_IDN_ALL_OFF.patch; record in docs/TOMBSTONES.md.
# lane fast-2-classical (2026-12-02): `or CF_IDN_TRUST_NO_STAGE` gives the NVIDIA and AMD fast set this route too (it is faster
# than what fast ran; fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime IDN_TRUST_NO_STAGE = (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL) or CF_IDN_TRUST_NO_STAGE


#: The threadgroup slab for the embedded-neighbor distances and ranks: the neighbors of one launch, not a limit on k.
comptime TRUST_MAX_K = 256


@always_inline
def _trust_distance[GIVEN: Bool](x: MutPointer[Float32, MutAnyOrigin], row: Int, other: Int, m: Int) -> Float32:
    """The euclidean distance of two rows of X, or (GIVEN) their entry of a distance matrix."""
    comptime if GIVEN:
        return trust_given_distance(x.unsafe_load(row * m + other), other == row)
    else:
        return l2sqrt_unexpanded(x, row, other, m)


def trust_rank_kernel[
    block_size: Int, GIVEN: Bool = False
](
    x: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    m_in: Int32,
    emb_ind: MutPointer[UInt32, MutAnyOrigin],
    k_plus_1_in: Int32,
    first_in: Int32,
    row_partials: MutPointer[Int32, MutAnyOrigin],
):
    """`build_lookup_table` + `compute_rank` for one row per block, by
    counting (DEVIATION 655). `row_partials[i] = sum over the row's embedded
    neighbors first .. first + TRUST_MAX_K (of its k+1) of max(0, rank -
    n_neighbors)`: one window of the slab a launch."""
    var tid = Int(thread_idx.x)
    var n = Int(n_in)
    var m = Int(m_in)
    var k1 = Int(k_plus_1_in)
    var first = Int(first_in)
    var held = min(k1 - first, TRUST_MAX_K)
    var d_e = stack_allocation[
        TRUST_MAX_K, Scalar[DType.float32], address_space = AddressSpace.SHARED
    ]()
    var e_idx = stack_allocation[
        TRUST_MAX_K, Scalar[DType.int32], address_space = AddressSpace.SHARED
    ]()
    var counts = stack_allocation[
        TRUST_MAX_K, Scalar[DType.int32], address_space = AddressSpace.SHARED
    ]()
    var row = linear_block_id()
    while row < n:
        # the window's embedded neighbors of `row` and their distances in X
        var e = tid
        while e < held:
            var idx = Int(emb_ind.unsafe_load(row * k1 + first + e))
            e_idx[unsafe_offset = e] = Int32(idx)
            d_e[unsafe_offset = e] = _trust_distance[GIVEN](x, row, idx, m)
            counts[unsafe_offset = e] = trust_first_place[GIVEN](d_e[unsafe_offset = e])
            e += block_size
        barrier()
        # every thread walks j = tid, tid + block_size, ... and counts
        var j = tid
        while j < n:
            var dj = _trust_distance[GIVEN](x, row, j, m)
            for q in range(held):
                var de = d_e[unsafe_offset = q]
                var ei = Int(e_idx[unsafe_offset = q])
                # IDENTITY_PATHS row 39: a positional compare on distances
                # that are `>= +0.0`, never `-0.0`, never NaN on a finite X
                # (pinned_distance.mojo's header); `+inf` ties with `+inf`
                # and the index decides, as in their stable sort.
                if dj < de or (dj == de and j < ei):
                    _ = Atomic.fetch_add(counts.unsafe_offset(q), Int32(1))
            j += block_size
        barrier()
        if tid == 0:
            var total = Int32(0)
            for q in range(held):
                # `tmp = r - n_neighbors + 1` with their n_neighbors = k+1
                var tmp = counts[unsafe_offset = q] - Int32(k1) + Int32(1)
                if tmp > Int32(0):
                    total += tmp
            row_partials.unsafe_store(row, total)
        barrier()
        row += physical_block_count()


def trustworthiness_rank_sum(
    ctx: DeviceContext,
    mut trace: IdentityTrace,
    mut x_host: List[Float32],
    mut x_embedded_host: List[Float32],
    n: Int,
    m: Int,
    d: Int,
    n_neighbors: Int,
    block_size_is_64: Bool,
    grid_x_override: Int,
    want_idx: Bool = True,
) raises -> Tuple[Int64, List[UInt32]]:
    """The integer half: `(rank sum, emb_ind)`; exposed so the check can
    gate it EXACTLY and see the neighbor structure it rests on. `trace`
    is handed to `knn_search_traced` so the k-NN's `knn.*` stages land in
    the SAME card as the metric's (one `seq` per file; the DEVIATION 518
    lesson), then `trust.emb_ind` and `trust.rank_sum` are recorded.

    X goes up once here and the body is `trustworthiness_rank_sum_dx`
    (lane vdf-xm-kernels, 2026-11-24: the upload moved ahead of the k-NN,
    a queue-order change only; the same words reach the same kernels)."""
    if n * m < 1 or len(x_host) < n * m:
        raise Error("ValueError: trustworthiness: X holds " + String(len(x_host)) + " floats, needs " + String(n * m))
    var x_dev = ctx.enqueue_create_buffer[DType.float32](n * m)
    ctx.enqueue_copy(dst_buf=x_dev, src_ptr=x_host.unsafe_ptr())
    var r = trustworthiness_rank_sum_dx(ctx, trace, x_dev, x_embedded_host, n, m, d, n_neighbors,
                                        block_size_is_64, grid_x_override, want_idx)
    _ = x_dev^
    _ = len(x_host)  # the queued upload reads the list: named again past the body's synchronization
    return r^


# `_trust_embedded_knn_host` (the host X_embedded's search) and the device-resident branch moved unchanged to
# neighbors/trust_knn_run.mojo `trust_embedded_knn` (sub-lane split-stack-nbr, 2026-12-08): the whole search on the
# neighbor stack's side; IDN_TRUST_DEV reaches it as its `retain` argument.


def trustworthiness_rank_sum_dx(
    ctx: DeviceContext,
    mut trace: IdentityTrace,
    mut x_dev: DeviceBuffer[DType.float32],
    mut x_embedded_host: List[Float32],
    n: Int,
    m: Int,
    d: Int,
    n_neighbors: Int,
    block_size_is_64: Bool,
    grid_x_override: Int,
    want_idx: Bool = True,
    emb_dev_addr: Int = 0,
    given: Bool = False,
) raises -> Tuple[Int64, List[UInt32]]:
    """`trustworthiness_rank_sum` over X already on the device (`x_dev`,
    n x m row-major on `ctx`): the resident form of the `_mojolearn_metrics`
    entry reads X in place (metrics/slot_entry_device.mojo).

    `given` (lane w1050): `x_dev` holds the n x n distances of the rows of X
    (m = n) by another metric, or the caller's precomputed ones.

    `emb_dev_addr` (lane vdf-xm-wire): when not 0, X_embedded is ALSO on the
    device (n x d float32 at that device address on `ctx`, a resident slot)
    and `x_embedded_host` is not read: the embedded k-NN is the same plan and
    the same search (`_knn_search_plan`, `_knn_search_on_device_index`, the
    retaining form), its index read in place and its queries the index rows
    copied on the device (`self_queries`). Same words, same indices, same
    integer rank sum: no bit moves. 0: X_embedded is the host list, read in
    place by the search's upload."""
    if len(x_dev) < n * m:
        raise Error("ValueError: trustworthiness: X holds " + String(len(x_dev)) + " floats, needs " + String(n * m))
    if n_neighbors < 1:
        raise Error("ValueError: trustworthiness: n_neighbors must be >= 1")
    # cuML's own surface (`python/cuml/cuml/metrics/trustworthiness.pyx:
    # 114`): `if n_neighbors < 1 or 2 * n_neighbors >= n_samples: raise
    # ValueError`. Mirrored here so the closed form's denominator `(n k)
    # (2n - 3k - 1)` is always > 0 (with 2k < n and n >= 3 it is >= n k /
    # 2): no `2 / 0`, no `0 * inf`, no NaN reaches the recorded scalar
    # (IDENTITY_PATHS row 39). This subsumes the older `n_neighbors + 1 >
    # n` refusal.
    if 2 * n_neighbors >= n:
        raise Error(
            "ValueError: trustworthiness: n_neighbors ("
            + String(n_neighbors)
            + ") must be >= 1 and < n_samples / 2; n_samples is "
            + String(n)
        )
    var k1 = n_neighbors + 1
    # run_knn (:81-108): brute_force_knn(X_embedded, X_embedded, k+1).
    # knn_search's boundary is MutUntrackedOrigin host pointers, which a
    # host buffer provides (neighbors/checks/estimator_check.mojo does
    # the same).
    var stage_len = n * d
    comptime if IDN_TRUST_NO_STAGE:
        stage_len = 1
    if emb_dev_addr != 0:
        stage_len = 1
    var h_emb = ctx.enqueue_create_host_buffer[DType.float32](stage_len)
    var h_dist = ctx.enqueue_create_host_buffer[DType.float32](n * k1)
    var h_idx = ctx.enqueue_create_host_buffer[DType.uint32](n * k1)
    ctx.synchronize()
    var emb_ptr: MutPointer[Float32, MutUntrackedOrigin]
    comptime if IDN_TRUST_NO_STAGE:
        # MOJOLEARN_IDN_TRUST_NO_STAGE: the caller's list, read in place
        emb_ptr = x_embedded_host.unsafe_ptr().unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
    else:
        if emb_dev_addr == 0:  # a device X_embedded has no host words to stage
            copy_f32(x_embedded_host.unsafe_ptr(), h_emb.unsafe_ptr(), n * d)
        emb_ptr = h_emb.unsafe_ptr()
    var retained = List[DeviceBuffer[DType.uint32]]()
    # a device-resident X_embedded (emb_dev_addr not 0: no host word, no upload; module note above), else the host
    # X_embedded's search (the retaining form under IDN_TRUST_DEV): one whole search, neighbors/trust_knn_run.mojo
    seam_trust_embedded_knn(ctx, trace, retained, IDN_TRUST_DEV, emb_dev_addr, emb_ptr, n, d, k1,
                            h_dist.unsafe_ptr(), h_idx.unsafe_ptr())
    var out_idx = List[UInt32]()
    var build_idx = True
    comptime if IDN_TRUST_DEV:
        build_idx = want_idx or trace.enabled
    if build_idx:
        for i in range(n * k1):
            out_idx.append(h_idx.unsafe_ptr().unsafe_load(i))
    var emb: DeviceBuffer[DType.uint32]
    if len(retained) > 0:
        # the search's own sorted device indices (n x k1 uint32): the retaining form ran
        # (IDN_TRUST_DEV, or a device-resident X_embedded)
        emb = retained.pop()
    else:
        emb = ctx.enqueue_create_buffer[DType.uint32](n * k1)
        ctx.enqueue_copy(dst_buf=emb, src_ptr=out_idx.unsafe_ptr())
    var partials = ctx.enqueue_create_buffer[DType.int32](n)
    ctx.synchronize()
    var gx = n if grid_x_override <= 0 else grid_x_override
    var gy = ceildiv(n, gx)
    # the arguments of whichever launch below runs (their buffers are named again after the fold's wait)
    var x_at = x_dev.unsafe_ptr()
    var emb_at = emb.unsafe_ptr()
    var partials_at = partials.unsafe_ptr()
    # lane cgr4-download-loop: the rank sum folds on the device (an exact
    # integer sum, so the same value the host loop gave)
    var total = Int64(0)
    for first in range(0, k1, TRUST_MAX_K):  # driver-loop: over the slab's windows of the k+1 neighbors (one up to 255)
        if given:
            ctx.enqueue_function[trust_rank_kernel[PINNED_SUM_TPB, True]](
                x_at, Int32(n), Int32(m), emb_at, Int32(k1), Int32(first), partials_at,
                grid_dim=(gx, gy, 1), block_dim=(PINNED_SUM_TPB, 1, 1),
            )
        elif block_size_is_64:
            ctx.enqueue_function[trust_rank_kernel[64]](
                x_at, Int32(n), Int32(m), emb_at, Int32(k1), Int32(first), partials_at,
                grid_dim=(gx, gy, 1), block_dim=(64, 1, 1),
            )
        else:
            ctx.enqueue_function[trust_rank_kernel[PINNED_SUM_TPB]](
                x_at, Int32(n), Int32(m), emb_at, Int32(k1), Int32(first), partials_at,
                grid_dim=(gx, gy, 1), block_dim=(PINNED_SUM_TPB, 1, 1),
            )
        total += device_sum_i32(ctx, partials, n)
    if trace.enabled:
        var tmp_idx = out_idx.copy()
        trace.record_host("trust.emb_ind", tmp_idx.unsafe_ptr(), n * k1)
        _ = tmp_idx^
        var one = List[Int64]()
        one.append(total)
        trace.record_host("trust.rank_sum", one.unsafe_ptr(), 1)
        _ = one^
    _ = partials^
    _ = emb^
    _ = h_emb^
    _ = h_dist^
    _ = h_idx^
    return (total, out_idx^)


def trustworthiness_score(
    ctx: DeviceContext,
    mut x_host: List[Float32],
    mut x_embedded_host: List[Float32],
    n: Int,
    m: Int,
    d: Int,
    n_neighbors: Int,
    batch_size: Int = 512,
) raises -> Float64:
    """`trustworthiness_score<math_t, L2SqrtUnexpanded>(h, X, X_embedded, n,
    m, d, n_neighbors, batchSize)` (:122-207), with a trace read from the
    environment (`ols_fit` / `ols_fit_traced`'s split, DEVIATION 517)."""
    var trace = IdentityTrace()
    return trustworthiness_score_traced(
        ctx, trace, x_host, x_embedded_host, n, m, d, n_neighbors, batch_size
    )


def trustworthiness_score_traced(
    ctx: DeviceContext,
    mut trace: IdentityTrace,
    mut x_host: List[Float32],
    mut x_embedded_host: List[Float32],
    n: Int,
    m: Int,
    d: Int,
    n_neighbors: Int,
    batch_size: Int = 512,
) raises -> Float64:
    """The traced form: `knn.*` (neighbors'), `trust.emb_ind`, `trust.
    rank_sum` land in `trace`. `batchSize` is their memory tiling of the
    X distance rows and is validated (>= 1) and otherwise scheduling here
    (no tile is materialized)."""
    if batch_size < 1:
        raise Error("ValueError: trustworthiness: batchSize must be >= 1")
    var r = trustworthiness_rank_sum(
        ctx, trace, x_host, x_embedded_host, n, m, d, n_neighbors, False, 0, False
    )
    var t = Float64(r[0])
    # (:204), in double
    var nn = Float64(n)
    var kk = Float64(n_neighbors)
    # `1 - q*t` in ONE rounding, as the default build fused it (lane/pinned-mul-contract-free)
    # and `2n - 3k` is the fma the default build fused (exact for these integers)
    return fma(-(2.0 / ((nn * kk) * (fma(-3.0, kk, 2.0 * nn) - 1.0))), t, 1.0)

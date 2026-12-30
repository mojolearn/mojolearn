# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""FAST, Apple: brute-force L2 k-NN whose dot products run on the Apple
GPU's simdgroup matrix unit (8x8x8 multiply-accumulate), with the top-k
selection fused behind it, so no distance matrix is ever written.

WHY. `fast_topk_knn` (one thread per two queries, each index row read from
shared memory and dotted in scalar FMAs) sits about 20x under the M4's FP32
rate: every pair costs a shared-memory row read per thread. Here one
simdgroup holds `8 * MQ_A` queries as matrix fragments (two floats per lane
per 8x8 block) and multiplies them against `8 * MQ_B` index rows per step
straight out of shared memory, so the 16 or 32 multiply-adds of a pair are a
share of one matrix instruction and the lane only compares the result.

HOW. Distances are the expanded `||x||^2 - 2 q.x` (+ `||q||^2` at the end,
clamped at 0), as the other FAST arms compute them; FAST promises quality,
not bits. Each lane holds two columns of each 8x8 result, so four lanes
share a query (lanes differing in bits 0 and 3); each keeps its own sorted
top-k for that query and the four lists are folded by shuffles at the end. The
filter threshold is the minimum of the four lanes' k-th distances (exchanged
once per shared tile): any candidate above it already has k better
candidates in some lane, so it cannot be in the answer. Ties order by index.
`grid.y` splits the index into slices so few queries still fill the GPU.

The matrix unit is reached through the AIR intrinsics Metal's own
`simdgroup_load` / `simdgroup_multiply_accumulate` compile to (declared as
external functions; the backend resolves them). A `simdgroup_float8x8` is a
`<64 x float>` whose elements 0 and 1 are the lane's two thread elements, at
row `(q & 4) + ((lane / 2) % 4)`, columns `(q & 2) * 2 + (lane % 2) * 2 + {0,1}`
with `q = lane / 4`.

Only for FAST builds on the Apple column; see `fast_mma_knn_applies`.

WHAT MADE IT FAST (M4, 10,000 queries x 1,000,000 x 16, k = 5; measured
2026-09-25). The matrix unit alone did NOT help (2.2 s against the scalar
arm's 1.9 s): the cost was the selection code, a K-slot insertion unrolled
once per candidate position (32 copies per step) that overflowed the
instruction cache. Written ONCE per query block, behind a bit mask of the
step's passing candidates, it fell to 0.50 s; prefetching the next shared
tile into registers while the current one is multiplied took it to 0.22 s.
"""

from std.sys.compile import is_defined
from max.gpu import block_idx, thread_idx
from max.gpu.primitives.warp import shuffle_xor
from std.math import sqrt
from std.bit import count_trailing_zeros
from std.memory import stack_allocation
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.apple_air import simdgroup_load_t as _sg_load_t, simdgroup_mma as _sg_mma
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier

from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST
from std.time import perf_counter_ns

#: Stage timers: `-D MOJOLEARN_STAGE_TIMES` builds print stage walls; default
#: builds compile them out. Before (lane envgate-classical-deviceplan,
#: plan ENV_GATES_2026-11-15 (git history)): a getenv per fit / call.
comptime STAGE_TIMES_ON = is_defined["MOJOLEARN_STAGE_TIMES"]()

# TOMBSTONE: MOJOLEARN_AFCL_G01 (never-run Apple FAST card) deleted 2026-11-15 by lane/expdel2-12-cluster; code recoverable at 76c3debd2e.
# Restore: git apply experiments/removed/MOJOLEARN_AFCL_G01.patch; record in docs/TOMBSTONES.md.
# DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_AFCL_G01: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch
comptime MQ_SG = 8
"""Simdgroups per block."""
comptime MQ_TPB = MQ_SG * 32
comptime MQ_T = 128
"""Index rows per shared tile."""
comptime MQ_MAX_D = 32
comptime MQ_MAX_K = 32
comptime MQ_K64_MAX = 64
"""The widest `k` the K64 arm admits. Basis (lane apple-fast-no-narrow-2,
2026-10-04, reviewed as a possible board fit to k = 64): the limit is the
kernel's register list, not the board. Each thread keeps its sorted list as
`SIMD[float32, K * A]` distances plus `SIMD[uint32, K * A]` indices; at K = 64
that is 128 32-bit registers, the whole per-thread register budget of an
Apple GPU thread before spilling, so a K = 128 instantiation would spill
the list. Kept unchanged."""
comptime MQ_BIG = Float32(3.0e38)
"""Empty list slot and starting threshold (finite: FAST may fold
infinities away)."""
comptime MQ_PAD = Float32(3.3e38)
"""Norm of a padding row: above `MQ_BIG`, so never admitted."""

# TOMBSTONE: MOJOLEARN_KNN_FAST_MMA_OFF (old path beside the Apple FAST default, no A/B row) deleted 2026-11-15 by lane/expdel2-12-cluster; code recoverable at 2beee3664f.
# Restore: git apply experiments/removed/MOJOLEARN_KNN_FAST_MMA_OFF.patch; record in docs/TOMBSTONES.md.
comptime FAST_MMA_KNN_ENABLED = GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU
# TOMBSTONE: MOJOLEARN_KNN_FAST_CLS1_SLICES2 (DROPPED-slower) deleted 2026-10-03 by 9decae29f; code recoverable at 9decae29f^.
# Restore: git apply experiments/removed/MOJOLEARN_KNN_FAST_CLS1_PRESEED.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_KNN_FAST_CLS1_PRESEED (DROPPED-noise) deleted 2026-10-03 by 9decae29f; code recoverable at 9decae29f^.
# Restore: git apply experiments/removed/MOJOLEARN_KNN_FAST_CLS1_PRESEED.patch; record in docs/TOMBSTONES.md.

comptime _M64 = SIMD[DType.float32, 64]


comptime MQ_BIGD_MAX = 4096
"""Widest feature axis the chunked arm takes (`fast_mma_bigd_kernel`)."""
comptime MQ_DC = 32
"""Feature chunk of the chunked arm's shared tile."""


#: The chunked arm (more than MQ_MAX_D features), Apple fast builds only
#: (FAST_MMA_KNN_ENABLED): on by default; `-D MOJOLEARN_KNN_FAST_MMA_BIGD_OFF`
#: turns it off (the A/B arm: the scalar and tiled arms then). Before (lane
#: envgate-classical-deviceplan): the run-time MOJOLEARN_KNN_FAST_MMA_BIGD=0,
#: a getenv per query. Apple fast is paused: the arm is kept, not timed.
comptime KNN_FAST_MMA_BIGD_ON = not is_defined["MOJOLEARN_KNN_FAST_MMA_BIGD_OFF"]()


@always_inline
def _bigd_on() -> Bool:
    """`KNN_FAST_MMA_BIGD_ON`, a build constant."""
    return KNN_FAST_MMA_BIGD_ON


def _k64_on() -> Bool:
    """MOJOLEARN_KNN_FAST_MMA_K64=1 (lane/apple-fast-core, 2026-10-02, FAST +
    Apple only): admit `32 < k <= 64` to this arm with `K = 64`
    instantiations. Cause: `MQ_MAX_K` is 32, so the board's k-NN lane
    (k = 64, `tools/classical_two_datasets.py` KNN_K) never reaches the
    matrix-unit kernels and falls to the generic tiled arm
    (`knn_brute_force.mojo::brute_force_knn_impl`, the dispatch after the
    FAST arms). The lists are the same sorted (distance, index) insertions,
    twice as long per thread; the bitonic fold gets a sixth level (a no-op
    for `K <= 32`).

    DEFAULT ON (FAST + Apple) since the M3 A/B core-knn-k64-istella: knn
    1,581 -> 352 ms, recall .9766 same. The old -D MOJOLEARN_KNN_FAST_MMA_K64
    name is accepted and changes nothing."""
    # TOMBSTONE: MOJOLEARN_KNN_FAST_MMA_K64_OFF (old path, superseded by the FAST+Apple default) deleted 2026-11-15 by lane/expdel-06-base-cluster-kernel; code recoverable at 66ff49e5d5.
    # Restore: git apply experiments/removed/MOJOLEARN_KNN_FAST_MMA_K64_OFF.patch; record in docs/TOMBSTONES.md.
    comptime if not (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU):
        return False
    else:
        return True


def fast_mma_knn_applies(n_features: Int, k: Int) -> Bool:
    """Whether this build and shape take the matrix-unit arm."""
    comptime if not FAST_MMA_KNN_ENABLED:
        return False
    if k < 1 or n_features < 1:
        return False
    if k > MQ_MAX_K:
        if k > MQ_K64_MAX or not _k64_on():
            return False
    if n_features <= MQ_MAX_D:
        return True
    return n_features <= MQ_BIGD_MAX and _bigd_on()


# `_sg_load_t` (block B[c][j] = p[j * stride + c], a transposed load of 8 rows) and `_sg_mma` are core/apple_air.mojo's
# `simdgroup_load_t` and `simdgroup_mma` (the import above); fast_mma_boruvka.mojo and fast_mma_eps.mojo read them here.


@always_inline
def _worse(da: Float32, ia: UInt32, db: Float32, ib: UInt32) -> Bool:
    """(da, ia) sorts after (db, ib): larger distance, ties by larger index."""
    return da > db or (da == db and ia > ib)


# DISTANCES PAST FLOAT32'S RANGE. In `fast` they are no candidates (rows_filled_fast.mojo fills the places they leave). In an
# `identical` build these kernels only propose rows to the certified search (certified_mma_knn.mojo), which must see them: a
# row at -inf has the pinned distance 0, so a list without it could pass the certificate and lose the nearest row. A query
# whose own norm is past the range gets 0 or an empty place here, which no certificate passes: the tiled arm answers it.


@always_inline
def _admitted(cd: Float32, worst: Float32) -> Bool:
    """Whether the candidate distance `cd` enters a list whose threshold is `worst`."""
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_FAST:
        from neighbors.impl.detail.rows_filled_fast import candidate_admitted
        return candidate_admitted(cd, worst, MQ_BIG)
    return cd <= worst


@always_inline
def _place_written(part_d: MutPointer[Float32, MutAnyOrigin], part_i: MutPointer[UInt32, MutAnyOrigin], at: Int,
                   v: Float32, row: UInt32):
    """One place of a slice's list: the whole squared distance `v`, not below 0, and its row."""
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_FAST:
        from neighbors.impl.detail.rows_filled_fast import place_written
        place_written(part_d, part_i, at, v, row, MQ_BIG)
    else:
        part_d[unsafe_offset=at] = max(v, Float32(0))
        part_i[unsafe_offset=at] = row


def fast_mma_partial_kernel[D: Int, K: Int, A: Int, B: Int](
    queries: MutPointer[Float32, MutAnyOrigin],
    index: MutPointer[Float32, MutAnyOrigin],
    part_d: MutPointer[Float32, MutAnyOrigin],
    part_i: MutPointer[UInt32, MutAnyOrigin],
    n_queries_in: Int32,
    n_index_in: Int32,
    d_in: Int32,
    k_in: Int32,
    slice_rows_in: Int32,
):
    """One simdgroup: queries `[q0, q0 + 8A)`, index slice `block_idx.y`.
    Partials land as list `slice` of each query, `k` sorted entries."""
    comptime KS = D // 8
    comptime RB = 8 * B
    var nq = Int(n_queries_in)
    var ni = Int(n_index_in)
    var d = Int(d_in)
    var k = Int(k_in)
    var s = Int(block_idx.y)
    var tid = Int(thread_idx.x)
    var sg = tid // 32
    var lane = tid % 32
    var qd = lane // 4
    var frow = (qd & 4) + ((lane // 2) % 4)
    var fcol = (qd & 2) * 2 + (lane % 2) * 2
    var sub = (lane & 1) | (((lane >> 3) & 1) << 1)
    var q0 = (Int(block_idx.x) * MQ_SG + sg) * 8 * A

    # Query fragments: element (frow, fcol + e) of block (a, kk) is
    # query q0 + 8a + frow, feature 8kk + fcol + e (zero padded).
    var qf = Array[_M64, A * KS](fill=_M64(0))
    comptime for a in range(A):
        var q = q0 + 8 * a + frow
        comptime for kk in range(KS):
            var v = _M64(0)
            comptime for e in range(2):
                var c = 8 * kk + fcol + e
                if q < nq and c < d:
                    v[e] = Float32(-2) * queries[unsafe_offset = q * d + c]
            qf[a * KS + kk] = v

    var bd = SIMD[DType.float32, K * A](MQ_BIG)
    var bi = SIMD[DType.uint32, K * A](0xFFFFFFFF)
    var worst = SIMD[DType.float32, A](MQ_BIG)
    var thr = SIMD[DType.float32, A](MQ_BIG)

    var lo = s * Int(slice_rows_in)
    var hi = min(ni, lo + Int(slice_rows_in))
    var tile = stack_allocation[
        MQ_T * D, Scalar[DType.float32], address_space = AddressSpace.SHARED
    ]()
    var tnorm = stack_allocation[
        MQ_T, Scalar[DType.float32], address_space = AddressSpace.SHARED
    ]()
    comptime PER = (MQ_T * D) // MQ_TPB
    var pf = SIMD[DType.float32, PER](0)
    # Prefetch: the next tile's elements are read from device memory into
    # registers before the current tile is computed, hiding their latency.
    comptime for u in range(PER):
        var e = tid + u * MQ_TPB
        var r = e // D
        var c = e - r * D
        if lo + r < hi and c < d:
            pf[u] = index[unsafe_offset = (lo + r) * d + c]
    var base = lo
    while base < hi:
        var rows = min(MQ_T, hi - base)
        comptime for u in range(PER):
            tile[unsafe_offset=tid + u * MQ_TPB] = pf[u]
        barrier()
        if tid < MQ_T:
            var rr = (tile.unsafe_offset(tid * D)).unsafe_load[width=D]()
            var nn = (rr * rr).reduce_add()
            if tid >= rows:
                nn = MQ_PAD
            tnorm[unsafe_offset=tid] = nn
        barrier()
        var nb = base + rows
        comptime for u in range(PER):
            var e = tid + u * MQ_TPB
            var r = e // D
            var c = e - r * D
            var v = Float32(0)
            if nb + r < hi and c < d:
                v = index[unsafe_offset = (nb + r) * d + c]
            pf[u] = v
        for cb in range(MQ_T // RB):
            var xf = Array[_M64, B * KS](fill=_M64(0))
            comptime for b in range(B):
                comptime for kk in range(KS):
                    xf[b * KS + kk] = _sg_load_t(
                        tile.unsafe_offset((cb * RB + 8 * b) * D).unsafe_offset(8 * kk), D
                    )
            # cv[a * 2B + 2b + e]: candidate (query a, column 8b + fcol + e).
            var cv = SIMD[DType.float32, A * 2 * B](0)
            comptime for b in range(B):
                var n2 = (tnorm.unsafe_offset(cb * RB).unsafe_offset(8 * b).unsafe_offset(fcol)).unsafe_load[width=2]()
                comptime for a in range(A):
                    var acc = _M64(0)
                    comptime for kk in range(KS):
                        acc = _sg_mma(qf[a * KS + kk], xf[b * KS + kk], acc)
                    cv[a * 2 * B + 2 * b] = n2[0] + acc[0]
                    cv[a * 2 * B + 2 * b + 1] = n2[1] + acc[1]
            comptime for a in range(A):
                var m = UInt32(0)
                comptime for j in range(2 * B):
                    if cv[a * 2 * B + j] <= thr[a]:
                        m |= UInt32(1 << j)
                # The rare path, written once per query block: one
                # candidate at a time, lowest column first.
                while m != 0:
                    var j = Int(count_trailing_zeros(m))
                    m &= m - 1
                    var cd = Float32(0)
                    comptime for jj in range(2 * B):
                        if j == jj:
                            cd = cv[a * 2 * B + jj]
                    if _admitted(cd, thr[a]):
                        var ci = UInt32(base + cb * RB + 8 * (j >> 1) + fcol + (j & 1))
                        comptime for t in range(K):
                            if t < k and _worse(bd[a * K + t], bi[a * K + t], cd, ci):
                                var td = bd[a * K + t]
                                var ti = bi[a * K + t]
                                bd[a * K + t] = cd
                                bi[a * K + t] = ci
                                cd = td
                                ci = ti
                        comptime for t in range(K):
                            if t == k - 1:
                                worst[a] = bd[a * K + t]
                        thr[a] = min(thr[a], worst[a])
        # Share the threshold among the four lanes holding each query.
        # Two valid bounds on the query's final k-th distance: the smallest
        # lane k-th (that lane alone holds k better candidates), and the
        # largest lane j-th for j = ceil(k / 4) (the four lanes together
        # hold 4j >= k candidates at or below it).
        var jq = (k + 3) // 4
        comptime for a in range(A):
            var w = thr[a]
            w = min(w, shuffle_xor(w, UInt32(1)))
            w = min(w, shuffle_xor(w, UInt32(8)))
            var u = MQ_BIG
            comptime for t in range(K):
                if t == jq - 1:
                    u = bd[a * K + t]
            u = max(u, shuffle_xor(u, UInt32(1)))
            u = max(u, shuffle_xor(u, UInt32(8)))
            thr[a] = min(w, u)
        barrier()
        base += rows

    # Fold the four lanes' lists of each query into one (lanes xor 1, then
    # xor 8): the elementwise best of a list and the partner's reversed
    # list holds the K best of both as a bitonic sequence, which a bitonic
    # half-cleaner cascade sorts. Every lane ends with the merged list.
    comptime for a in range(A):
        comptime for step in range(2):
            comptime mask = UInt32(1) if step == 0 else UInt32(8)
            var od = SIMD[DType.float32, K](0)
            var oi = SIMD[DType.uint32, K](0)
            comptime for t in range(K):
                od[t] = shuffle_xor(bd[a * K + t], mask)
                oi[t] = shuffle_xor(bi[a * K + t], mask)
            comptime for t in range(K):
                var pd = od[K - 1 - t]
                var pi = oi[K - 1 - t]
                if _worse(bd[a * K + t], bi[a * K + t], pd, pi):
                    bd[a * K + t] = pd
                    bi[a * K + t] = pi
            comptime h = K // 2
            comptime for lv in range(6):
                comptime st = h >> lv
                comptime if st >= 1:
                    comptime for t in range(K):
                        comptime if (t & st) == 0:
                            if _worse(
                                bd[a * K + t], bi[a * K + t],
                                bd[a * K + t + st], bi[a * K + t + st],
                            ):
                                var td = bd[a * K + t]
                                var ti = bi[a * K + t]
                                bd[a * K + t] = bd[a * K + t + st]
                                bi[a * K + t] = bi[a * K + t + st]
                                bd[a * K + t + st] = td
                                bi[a * K + t + st] = ti
    comptime for a in range(A):
        var q = q0 + 8 * a + frow
        if q < nq and sub == 0:
            var qn = Float32(0)
            for c in range(d):
                var v = queries[unsafe_offset = q * d + c]
                qn += v * v
            var o = (s * nq + q) * k
            comptime for t in range(K):
                if t < k:
                    _place_written(part_d, part_i, o + t, bd[a * K + t] + qn, bi[a * K + t])


def fast_mma_norms_kernel(
    index: MutPointer[Float32, MutAnyOrigin],
    inorm: MutPointer[Float32, MutAnyOrigin],
    n_index_in: Int32,
    d_in: Int32,
):
    """||x||^2 of each index row (the chunked arm's tile norms)."""
    var i = Int(block_idx.x) * 256 + Int(thread_idx.x)
    if i < Int(n_index_in):
        var d = Int(d_in)
        var acc = Float32(0)
        for c in range(d):
            var v = index[unsafe_offset = i * d + c]
            acc += v * v
        inorm[unsafe_offset = i] = acc


def fast_mma_bigd_kernel[K: Int, A: Int](
    queries: MutPointer[Float32, MutAnyOrigin],
    index: MutPointer[Float32, MutAnyOrigin],
    inorm: MutPointer[Float32, MutAnyOrigin],
    part_d: MutPointer[Float32, MutAnyOrigin],
    part_i: MutPointer[UInt32, MutAnyOrigin],
    n_queries_in: Int32,
    n_index_in: Int32,
    d_in: Int32,
    k_in: Int32,
    slice_rows_in: Int32,
):
    """`fast_mma_partial_kernel` past MQ_MAX_D features (lane/apple-fast-
    classical, 2026-10-02): the shared tile holds MQ_T index rows by MQ_DC
    features; each simdgroup accumulates its 8A queries against the tile's
    MQ_T / 8 index blocks over the feature chunks (the query fragments of a
    chunk read from device memory, the products in registers), then admits
    the candidates exactly as the narrow kernel does. Norms from
    `fast_mma_norms_kernel`."""
    comptime NB = MQ_T // 8
    comptime KC = MQ_DC // 8
    comptime GB = 4
    """Index blocks per admission group (the narrow kernel's MQ_B)."""
    var nq = Int(n_queries_in)
    var ni = Int(n_index_in)
    var d = Int(d_in)
    var k = Int(k_in)
    var s = Int(block_idx.y)
    var tid = Int(thread_idx.x)
    var sg = tid // 32
    var lane = tid % 32
    var qd = lane // 4
    var frow = (qd & 4) + ((lane // 2) % 4)
    var fcol = (qd & 2) * 2 + (lane % 2) * 2
    var sub = (lane & 1) | (((lane >> 3) & 1) << 1)
    var q0 = (Int(block_idx.x) * MQ_SG + sg) * 8 * A

    var bd = SIMD[DType.float32, K * A](MQ_BIG)
    var bi = SIMD[DType.uint32, K * A](0xFFFFFFFF)
    var worst = SIMD[DType.float32, A](MQ_BIG)
    var thr = SIMD[DType.float32, A](MQ_BIG)

    var lo = s * Int(slice_rows_in)
    var hi = min(ni, lo + Int(slice_rows_in))
    var tile = stack_allocation[
        MQ_T * MQ_DC, Scalar[DType.float32], address_space = AddressSpace.SHARED
    ]()
    var tnorm = stack_allocation[
        MQ_T, Scalar[DType.float32], address_space = AddressSpace.SHARED
    ]()
    comptime PER = (MQ_T * MQ_DC) // MQ_TPB
    var base = lo
    while base < hi:
        var rows = min(MQ_T, hi - base)
        var acc = Array[_M64, A * NB](fill=_M64(0))
        var c0 = 0
        while c0 < d:
            barrier()
            comptime for u in range(PER):
                var e = tid + u * MQ_TPB
                var r = e // MQ_DC
                var c = e - r * MQ_DC
                var v = Float32(0)
                if r < rows and c0 + c < d:
                    v = index[unsafe_offset = (base + r) * d + c0 + c]
                tile[unsafe_offset=e] = v
            if c0 == 0 and tid < MQ_T:
                tnorm[unsafe_offset=tid] = inorm[unsafe_offset = base + tid] if tid < rows else MQ_PAD
            barrier()
            var qf = Array[_M64, A * KC](fill=_M64(0))
            comptime for a in range(A):
                var q = q0 + 8 * a + frow
                comptime for kk in range(KC):
                    var v = _M64(0)
                    comptime for e in range(2):
                        var c = c0 + 8 * kk + fcol + e
                        if q < nq and c < d:
                            v[e] = Float32(-2) * queries[unsafe_offset = q * d + c]
                    qf[a * KC + kk] = v
            comptime for b in range(NB):
                comptime for kk in range(KC):
                    var xf = _sg_load_t(tile.unsafe_offset((8 * b) * MQ_DC).unsafe_offset(8 * kk), MQ_DC)
                    comptime for a in range(A):
                        acc[a * NB + b] = _sg_mma(qf[a * KC + kk], xf, acc[a * NB + b])
            c0 += MQ_DC
        comptime for g in range(NB // GB):
            # cv[a * 2GB + 2bb + e]: candidate (query a, column 8(g GB + bb) + fcol + e).
            var cv = SIMD[DType.float32, A * 2 * GB](0)
            comptime for bb in range(GB):
                comptime b = g * GB + bb
                var n2 = (tnorm.unsafe_offset(8 * b).unsafe_offset(fcol)).unsafe_load[width=2]()
                comptime for a in range(A):
                    cv[a * 2 * GB + 2 * bb] = n2[0] + acc[a * NB + b][0]
                    cv[a * 2 * GB + 2 * bb + 1] = n2[1] + acc[a * NB + b][1]
            comptime for a in range(A):
                var m = UInt32(0)
                comptime for j in range(2 * GB):
                    if cv[a * 2 * GB + j] <= thr[a]:
                        m |= UInt32(1 << j)
                while m != 0:
                    var j = Int(count_trailing_zeros(m))
                    m &= m - 1
                    var cd = Float32(0)
                    comptime for jj in range(2 * GB):
                        if j == jj:
                            cd = cv[a * 2 * GB + jj]
                    if _admitted(cd, thr[a]):
                        var ci = UInt32(base + 8 * (g * GB + (j >> 1)) + fcol + (j & 1))
                        comptime for t in range(K):
                            if t < k and _worse(bd[a * K + t], bi[a * K + t], cd, ci):
                                var td = bd[a * K + t]
                                var ti = bi[a * K + t]
                                bd[a * K + t] = cd
                                bi[a * K + t] = ci
                                cd = td
                                ci = ti
                        comptime for t in range(K):
                            if t == k - 1:
                                worst[a] = bd[a * K + t]
                        thr[a] = min(thr[a], worst[a])
        var jq = (k + 3) // 4
        comptime for a in range(A):
            var w = thr[a]
            w = min(w, shuffle_xor(w, UInt32(1)))
            w = min(w, shuffle_xor(w, UInt32(8)))
            var u = MQ_BIG
            comptime for t in range(K):
                if t == jq - 1:
                    u = bd[a * K + t]
            u = max(u, shuffle_xor(u, UInt32(1)))
            u = max(u, shuffle_xor(u, UInt32(8)))
            thr[a] = min(w, u)
        base += rows

    comptime for a in range(A):
        comptime for step in range(2):
            comptime mask = UInt32(1) if step == 0 else UInt32(8)
            var od = SIMD[DType.float32, K](0)
            var oi = SIMD[DType.uint32, K](0)
            comptime for t in range(K):
                od[t] = shuffle_xor(bd[a * K + t], mask)
                oi[t] = shuffle_xor(bi[a * K + t], mask)
            comptime for t in range(K):
                var pd = od[K - 1 - t]
                var pi = oi[K - 1 - t]
                if _worse(bd[a * K + t], bi[a * K + t], pd, pi):
                    bd[a * K + t] = pd
                    bi[a * K + t] = pi
            comptime h = K // 2
            comptime for lv in range(6):
                comptime st = h >> lv
                comptime if st >= 1:
                    comptime for t in range(K):
                        comptime if (t & st) == 0:
                            if _worse(
                                bd[a * K + t], bi[a * K + t],
                                bd[a * K + t + st], bi[a * K + t + st],
                            ):
                                var td = bd[a * K + t]
                                var ti = bi[a * K + t]
                                bd[a * K + t] = bd[a * K + t + st]
                                bi[a * K + t] = bi[a * K + t + st]
                                bd[a * K + t + st] = td
                                bi[a * K + t + st] = ti
    comptime for a in range(A):
        var q = q0 + 8 * a + frow
        if q < nq and sub == 0:
            var qn = Float32(0)
            for c in range(d):
                var v = queries[unsafe_offset = q * d + c]
                qn += v * v
            var o = (s * nq + q) * k
            comptime for t in range(K):
                if t < k:
                    _place_written(part_d, part_i, o + t, bd[a * K + t] + qn, bi[a * K + t])


def fast_mma_merge_kernel[K: Int](
    part_d: MutPointer[Float32, MutAnyOrigin],
    part_i: MutPointer[UInt32, MutAnyOrigin],
    out_d: MutPointer[Float32, MutAnyOrigin],
    out_i: MutPointer[UInt32, MutAnyOrigin],
    n_queries_in: Int32,
    k_in: Int32,
    n_lists_in: Int32,
    take_sqrt_in: Int32,
):
    var nq = Int(n_queries_in)
    var k = Int(k_in)
    var q = Int(block_idx.x) * 256 + Int(thread_idx.x)
    if q >= nq:
        return
    var bd = SIMD[DType.float32, K](MQ_BIG)
    var bi = SIMD[DType.uint32, K](0xFFFFFFFF)
    for s in range(Int(n_lists_in)):
        var o = (s * nq + q) * k
        for jj in range(k):
            var cd = part_d[unsafe_offset = o + jj]
            var ci = part_i[unsafe_offset = o + jj]
            comptime for j in range(K):
                if j < k and _worse(bd[j], bi[j], cd, ci):
                    var td = bd[j]
                    var ti = bi[j]
                    bd[j] = cd
                    bi[j] = ci
                    cd = td
                    ci = ti
    var last = UInt32(0)  # the k-th place's row, once written (`fast` alone)
    comptime for j in range(K):
        if j < k:
            var v = bd[j]
            if Int(take_sqrt_in) != 0:
                v = sqrt(v)
            out_d[unsafe_offset = q * k + j] = v
            out_i[unsafe_offset = q * k + j] = bi[j]
            comptime if GLOBAL_NUMERIC_MODE == NUMERIC_FAST:
                last = bi[j]
    # (an identical build's certified search reads an empty place as "answer this query by tiles": it keeps it)
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_FAST:
        from neighbors.impl.detail.rows_filled_fast import rows_filled
        if last == UInt32(0xFFFFFFFF):
            rows_filled(out_d, out_i, q * k, k)


def _launch_partial[D: Int, K: Int, A: Int, B: Int](
    ctx: DeviceContext,
    mut queries: DeviceBuffer[DType.float32],
    mut index: DeviceBuffer[DType.float32],
    mut part_d: DeviceBuffer[DType.float32],
    mut part_i: DeviceBuffer[DType.uint32],
    n_queries: Int,
    n_index: Int,
    n_features: Int,
    k: Int,
    slice_rows: Int,
    qblocks: Int,
    slices: Int,
) raises:
    ctx.enqueue_function[fast_mma_partial_kernel[D, K, A, B]](
        queries.unsafe_ptr(), index.unsafe_ptr(), part_d.unsafe_ptr(),
        part_i.unsafe_ptr(), Int32(n_queries), Int32(n_index),
        Int32(n_features), Int32(k), Int32(slice_rows),
        grid_dim=(qblocks, slices, 1), block_dim=(MQ_TPB, 1, 1),
    )


def _launch_merge[K: Int](
    ctx: DeviceContext,
    mut part_d: DeviceBuffer[DType.float32],
    mut part_i: DeviceBuffer[DType.uint32],
    mut out_dist: DeviceBuffer[DType.float32],
    mut out_idx: DeviceBuffer[DType.uint32],
    n_queries: Int,
    k: Int,
    n_lists: Int,
    take_sqrt: Bool,
) raises:
    ctx.enqueue_function[fast_mma_merge_kernel[K]](
        part_d.unsafe_ptr(), part_i.unsafe_ptr(), out_dist.unsafe_ptr(),
        out_idx.unsafe_ptr(), Int32(n_queries), Int32(k), Int32(n_lists),
        Int32(1) if take_sqrt else Int32(0),
        grid_dim=((n_queries + 255) // 256, 1, 1), block_dim=(256, 1, 1),
    )


comptime MQ_A = 2
"""Query 8-blocks per simdgroup for k <= 8 (and `MQ_A16` for k <= 16; k up
to 32 takes 1 to keep the lists in registers)."""
comptime MQ_B = 4
"""Index 8-blocks per step."""
comptime MQ_A16 = 2


def fast_mma_knn(
    ctx: DeviceContext,
    mut queries: DeviceBuffer[DType.float32],
    mut index: DeviceBuffer[DType.float32],
    mut out_dist: DeviceBuffer[DType.float32],
    mut out_idx: DeviceBuffer[DType.uint32],
    n_queries: Int,
    n_index: Int,
    n_features: Int,
    k: Int,
    take_sqrt: Bool,
) raises:
    """Row-major queries and index; `out_*` are `n_queries x k`, each row
    ascending by (distance, index). Waits for its own partials."""
    var a_sel = MQ_A if (k <= 8) else (MQ_A16 if k <= 16 else 1)
    if n_features > MQ_MAX_D:
        a_sel = 1
    var QPB = MQ_SG * 8 * a_sel
    var qblocks = (n_queries + QPB - 1) // QPB
    var slices = 480 // qblocks
    if slices < 1:
        slices = 1
    if slices > 64:
        slices = 64
    var slice_rows = (n_index + slices - 1) // slices
    slice_rows = ((slice_rows + MQ_T - 1) // MQ_T) * MQ_T
    slices = (n_index + slice_rows - 1) // slice_rows
    var st_on = STAGE_TIMES_ON
    var t0 = 0
    if st_on:
        ctx.synchronize()
        t0 = Int(perf_counter_ns())
    var part_d = ctx.enqueue_create_buffer[DType.float32](slices * n_queries * k)
    var part_i = ctx.enqueue_create_buffer[DType.uint32](slices * n_queries * k)
    var inorm = ctx.enqueue_create_buffer[DType.float32](max(n_index, 1))
    if n_features > MQ_MAX_D:
        ctx.enqueue_function[fast_mma_norms_kernel](
            index.unsafe_ptr(), inorm.unsafe_ptr(), Int32(n_index), Int32(n_features),
            grid_dim=((n_index + 255) // 256, 1, 1), block_dim=(256, 1, 1),
        )
        if k <= 8:
            ctx.enqueue_function[fast_mma_bigd_kernel[8, 1]](
                queries.unsafe_ptr(), index.unsafe_ptr(), inorm.unsafe_ptr(), part_d.unsafe_ptr(),
                part_i.unsafe_ptr(), Int32(n_queries), Int32(n_index), Int32(n_features), Int32(k),
                Int32(slice_rows), grid_dim=(qblocks, slices, 1), block_dim=(MQ_TPB, 1, 1),
            )
        elif k <= 16:
            ctx.enqueue_function[fast_mma_bigd_kernel[16, 1]](
                queries.unsafe_ptr(), index.unsafe_ptr(), inorm.unsafe_ptr(), part_d.unsafe_ptr(),
                part_i.unsafe_ptr(), Int32(n_queries), Int32(n_index), Int32(n_features), Int32(k),
                Int32(slice_rows), grid_dim=(qblocks, slices, 1), block_dim=(MQ_TPB, 1, 1),
            )
        elif k <= 32:
            ctx.enqueue_function[fast_mma_bigd_kernel[32, 1]](
                queries.unsafe_ptr(), index.unsafe_ptr(), inorm.unsafe_ptr(), part_d.unsafe_ptr(),
                part_i.unsafe_ptr(), Int32(n_queries), Int32(n_index), Int32(n_features), Int32(k),
                Int32(slice_rows), grid_dim=(qblocks, slices, 1), block_dim=(MQ_TPB, 1, 1),
            )
        else:
            ctx.enqueue_function[fast_mma_bigd_kernel[64, 1]](
                queries.unsafe_ptr(), index.unsafe_ptr(), inorm.unsafe_ptr(), part_d.unsafe_ptr(),
                part_i.unsafe_ptr(), Int32(n_queries), Int32(n_index), Int32(n_features), Int32(k),
                Int32(slice_rows), grid_dim=(qblocks, slices, 1), block_dim=(MQ_TPB, 1, 1),
            )
    elif n_features <= 8:
        if k <= 8:
            _launch_partial[8, 8, MQ_A, MQ_B](ctx, queries, index, part_d, part_i, n_queries, n_index, n_features, k, slice_rows, qblocks, slices)
        elif k <= 16:
            _launch_partial[8, 16, MQ_A16, MQ_B](ctx, queries, index, part_d, part_i, n_queries, n_index, n_features, k, slice_rows, qblocks, slices)
        elif k <= 32:
            _launch_partial[8, 32, 1, MQ_B](ctx, queries, index, part_d, part_i, n_queries, n_index, n_features, k, slice_rows, qblocks, slices)
        else:
            _launch_partial[8, 64, 1, MQ_B](ctx, queries, index, part_d, part_i, n_queries, n_index, n_features, k, slice_rows, qblocks, slices)
    elif n_features <= 16:
        if k <= 8:
            _launch_partial[16, 8, MQ_A, MQ_B](ctx, queries, index, part_d, part_i, n_queries, n_index, n_features, k, slice_rows, qblocks, slices)
        elif k <= 16:
            _launch_partial[16, 16, MQ_A16, MQ_B](ctx, queries, index, part_d, part_i, n_queries, n_index, n_features, k, slice_rows, qblocks, slices)
        elif k <= 32:
            _launch_partial[16, 32, 1, MQ_B](ctx, queries, index, part_d, part_i, n_queries, n_index, n_features, k, slice_rows, qblocks, slices)
        else:
            _launch_partial[16, 64, 1, MQ_B](ctx, queries, index, part_d, part_i, n_queries, n_index, n_features, k, slice_rows, qblocks, slices)
    else:
        if k <= 8:
            _launch_partial[32, 8, MQ_A, MQ_B](ctx, queries, index, part_d, part_i, n_queries, n_index, n_features, k, slice_rows, qblocks, slices)
        elif k <= 16:
            _launch_partial[32, 16, MQ_A16, MQ_B](ctx, queries, index, part_d, part_i, n_queries, n_index, n_features, k, slice_rows, qblocks, slices)
        elif k <= 32:
            _launch_partial[32, 32, 1, MQ_B](ctx, queries, index, part_d, part_i, n_queries, n_index, n_features, k, slice_rows, qblocks, slices)
        else:
            _launch_partial[32, 64, 1, MQ_B](ctx, queries, index, part_d, part_i, n_queries, n_index, n_features, k, slice_rows, qblocks, slices)
    if k <= 8:
        _launch_merge[8](ctx, part_d, part_i, out_dist, out_idx, n_queries, k, slices, take_sqrt)
    elif k <= 16:
        _launch_merge[16](ctx, part_d, part_i, out_dist, out_idx, n_queries, k, slices, take_sqrt)
    elif k <= 32:
        _launch_merge[32](ctx, part_d, part_i, out_dist, out_idx, n_queries, k, slices, take_sqrt)
    else:
        _launch_merge[64](ctx, part_d, part_i, out_dist, out_idx, n_queries, k, slices, take_sqrt)
    ctx.synchronize()
    if st_on:
        print("FAST_MMA_KNN ms=" + String((Int(perf_counter_ns()) - t0) // 1000000)
              + " slices=" + String(slices) + " qblocks=" + String(qblocks))
    _ = part_d^
    _ = part_i^
    _ = inorm^

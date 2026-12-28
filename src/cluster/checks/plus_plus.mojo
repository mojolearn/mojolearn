# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The k-means|| scan and gather kernels. (Lane w520-s3a: the fused candidate-cost kernel this note describes went
with cuVS's k-means++ port; the note is kept for its DEVIATION record.)

NO REFERENCE FILE, but it is a direct translation of two consecutive RAFT calls in
`detail/kmeans.cuh:189-217`:

    matrix_vector_op<ALONG_ROWS>(pwd, minClusterDistance, minDistBuf, min_op)
    reduce<ALONG_ROWS>(minDistBuf, costPerCandidate, 0)

which is "for each candidate, what would the clustering cost become if this
candidate joined the centroid set". Their two passes write and then re-read
an `n_trials x n_samples` matrix; fusing them removes that buffer entirely,
and cannot change the answer because the reduction consumes each element
exactly once immediately after it is formed.

**That fusion is a DEVIATION and it is recorded as one**,
even though it is arithmetically identical, because it changes the summation
ORDER over samples and therefore the last bits of `costPerCandidate`. When
two candidates tie to the last bit, a different order picks a different
centroid and the whole fit diverges. Ties at that precision are not expected
and are not impossible.
"""
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632


from checks.kernel_matrix import (
    K_LIB_PLUS_PLUS,
    TARGET_COLUMN,
    lib_block_size_for,
)


from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.memory import AddressSpace
from core.pinned_reduce import pinned_block_sum, pinned_block_prefix_sum
from checks.numerics import ftz, identical_mul_add
from max.gpu.sync import barrier
from std.memory import stack_allocation
from cluster.plus_plus_cells import pp_chunk_lane_sum, pp_scan_lane_live, pp_scan_value


# READ FROM THE MATRIX, not restated here. `checks/kernel_matrix.mojo`
# owns every tunable in this tree; changing TARGET_COLUMN there rebuilds
# this kernel for another vendor with no edit in this file.
comptime PLUS_PLUS_TPB = lib_block_size_for[K_LIB_PLUS_PLUS, TARGET_COLUMN]()


# lane w520-s3a: candidate_cost_kernel, adopt_candidate_min_kernel and binary_search_kernel (cuVS's k-means++ candidate
# costs, the adopted minimum and the per-trial search) went with that k-means++ port; KMeans seeds with the one body
# (cluster/plus_plus_cells.mojo `kmeans_plusplus_indices`). The scan kernels below stay: k-means|| draws with them.


# ---------------------------------------------------------------------------
# Device-side weighted sampling: what `raft::random::discrete` does for them.
#
# `detail/kmeans.cuh:189` (`raft::random::discrete`) draws the k-means++
# candidates ON DEVICE. The first
# version of this implementation copied all `n_samples` distances to the host and drew
# there, once per accepted centroid, which is O(rows) host traffic and breaks
# `archive/reference/HOST_AND_DEVICE.md`'s first rule outright.
#
# The replacement is a two-level search and moves NOTHING that scales with
# rows across the bus:
#
#   1. chunk sums          contiguous blocks, so a prefix over them is real
#   2. pick the chunk      one thread per trial over at most 256 chunk totals
#   3. pick inside it      one block per trial, scanning only its own chunk
#
# The host still draws the uniforms and still takes the greedy argmin over
# `n_trials` costs, and BOTH of those are correct to keep: they are
# O(candidates), which is what the rule permits, and cuVS also brings
# `bestCandidateIdx` to the host every accepted centroid
# (`detail/kmeans.cuh:242-244`). Host DECIDING was never the problem. Host WAITING
# on a row-sized transfer was.
# ---------------------------------------------------------------------------


def chunk_sums_kernel(
    out_partial: MutPointer[Float32, MutAnyOrigin],
    a: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    chunk_in: Int32,
):
    """Sum of one CONTIGUOUS chunk per block. Stage 1 of the device scan."""
    var n = Int(n_in)
    var chunk = Int(chunk_in)
    var tid = Int(thread_idx.x)
    var begin = Int(block_idx.x) * chunk
    var end = min(begin + chunk, n)

    # The lane's chain (cluster/plus_plus_cells.mojo); the host replay calls it too.
    var acc = pp_chunk_lane_sum[PLUS_PLUS_TPB](a, begin, end, tid)

    var s0 = pinned_block_sum[PLUS_PLUS_TPB](acc)
    if tid == 0:
        out_partial.unsafe_store(Int(block_idx.x), s0)


def scan_chunk_offsets_kernel(
    offsets: MutPointer[Float32, MutAnyOrigin],
    totals: MutPointer[Float32, MutAnyOrigin],
    n_chunks_in: Int32,
):
    """Exclusive scan of the chunk totals. Stage 2. One block, any length.

    The per-thread slice is derived from `n_chunks` rather than fixed, which
    is the same lesson `dbscan/.../adjgraph/algo.mojo` paid for: a fixed
    chunk size silently caps the kernel at `threads * chunk` inputs.
    """
    var n_chunks = Int(n_chunks_in)
    var tid = Int(thread_idx.x)
    var per = (n_chunks + PLUS_PLUS_TPB - 1) // PLUS_PLUS_TPB
    var begin = min(tid * per, n_chunks)
    var end = min(begin + per, n_chunks)

    var sum = Float32(0.0)
    var i = begin
    while i < end:
        sum += totals.unsafe_load(i)
        i += 1

    var offset = pinned_block_prefix_sum[PLUS_PLUS_TPB, exclusive=True](sum)

    var running = offset
    i = begin
    while i < end:
        offsets.unsafe_store(i, running)
        running += totals.unsafe_load(i)
        i += 1


def write_inclusive_scan_kernel(
    csum: MutPointer[Float32, MutAnyOrigin],
    a: MutPointer[Float32, MutAnyOrigin],
    offsets: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    chunk_in: Int32,
):
    """Stage 3: `csum[i]` = running total of `a` up to and including `i`.

    One block per chunk. `block.prefix_sum` INCLUSIVE within the chunk, plus
    that chunk's exclusive offset from stage 2. Together the three stages are
    `cub::DeviceScan::InclusiveSum`, which has no shipped GPU counterpart:
    `nn.cumsum` is CPU-only. This is the genuine gap `archive/reference/VENDOR_LIBRARIES.md`
    records, built out of the block primitive that DOES ship.
    """
    var n = Int(n_in)
    var chunk = Int(chunk_in)
    var tid = Int(thread_idx.x)
    var begin = Int(block_idx.x) * chunk
    var base = offsets.unsafe_load(Int(block_idx.x))

    var carry = stack_allocation[
        1, Scalar[DType.float32], address_space = AddressSpace.SHARED
    ]()
    if tid == 0:
        carry[unsafe_offset=0] = Float32(0.0)
    barrier()

    var c0 = 0
    while c0 < chunk:
        # The lane's step (cluster/plus_plus_cells.mojo); the host replay calls it too.
        var i = begin + c0 + tid
        var live = pp_scan_lane_live(n, begin, c0, tid, chunk)
        var v = Float32(0.0)
        if live:
            v = a.unsafe_load(i)
        var inc = pinned_block_prefix_sum[PLUS_PLUS_TPB](v)
        if live:
            csum.unsafe_store(i, pp_scan_value(base, carry[unsafe_offset=0], inc))
        barrier()
        if tid == PLUS_PLUS_TPB - 1:
            carry[unsafe_offset=0] = carry[unsafe_offset=0] + inc
        barrier()
        c0 += PLUS_PLUS_TPB


def gather_rows_kernel(
    dst: MutPointer[Float32, MutAnyOrigin],
    src: MutPointer[Float32, MutAnyOrigin],
    indices: MutPointer[UInt32, MutAnyOrigin],
    n_features_in: Int32,
):
    """`raft::matrix::gather` for the candidate rows.

    Grid x is the trial, so the whole candidate block is gathered in ONE
    launch. The version this replaces issued one `copy_f32_kernel` per trial
    from a host-side index, which needed the index on the host to exist at
    all.
    """
    var n_features = Int(n_features_in)
    var trial = Int(block_idx.x)
    var row = Int(indices.unsafe_load(trial))

    var f = Int(thread_idx.x)
    while f < n_features:
        dst.unsafe_store(
            trial * n_features + f, src.unsafe_load(row * n_features + f)
        )
        f += PLUS_PLUS_TPB

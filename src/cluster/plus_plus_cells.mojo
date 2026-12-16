# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The k-means++ device scan's per-lane steps, one body for the kernels and the host replay (lane one-body-2,
2026-12-02).

The scan is block-cooperative on the device (`cluster/checks/plus_plus.mojo`: chunk sums, chunk offsets, the
inclusive write; the block reductions are `pinned_block_sum` / `pinned_block_prefix_sum` over shared memory). The
host column (`cluster/host/kmeans_oracle.mojo::host_inclusive_scan`) replays it lane by lane. What each lane computes
is spelled once, here; only the schedule (threads of one block vs a loop over lanes) and the block reduction differ.
`tpb` is the block width, `PLUS_PLUS_TPB` on both sides (one matrix entry, `K_LIB_PLUS_PLUS`).

Nothing here imports a GPU module.
"""


@always_inline
def pp_chunk_lane_sum[tpb: Int](
    a: MutPointer[Float32, MutAnyOrigin], begin: Int, end: Int, tid: Int
) -> Float32:
    """Stage 1, lane `tid` of a chunk `[begin, end)`: `acc += a[i]` for `i = begin + tid, + tpb, ... < end`, from
    0.0, unflushed (the block sum follows)."""
    var acc = Float32(0.0)
    var i = begin + tid
    while i < end:
        acc += a.unsafe_load(i)
        i += tpb
    return acc


@always_inline
def pp_scan_lane_live(n: Int, begin: Int, c0: Int, tid: Int, chunk: Int) -> Bool:
    """Stage 3: whether lane `tid` of step `c0` of the chunk starting at `begin` holds an element."""
    return begin + c0 + tid < n and c0 + tid < chunk


@always_inline
def pp_scan_value(base: Float32, carry: Float32, inc: Float32) -> Float32:
    """Stage 3, one element: the chunk's exclusive offset, the carry of the chunk's earlier steps, then the lane's
    inclusive block prefix, added in that order."""
    return base + carry + inc

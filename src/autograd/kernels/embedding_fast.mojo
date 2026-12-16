# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE `fast` EMBEDDING BACKWARD ON NVIDIA AND AMD: one atomic scatter-add (lane fast-3-neural, 2026-12-02;
Andrew 2026-12-02: no A/B, what is known faster is THE fast path).

Reached only from `_emb_backward_launch` (autograd/kernels/embedding.mojo) through ONE comptime dispatch on
`NF_EMB_ATOMIC_BWD` (core/neural_fast_nvamd.mojo: the NVIDIA and AMD columns of every `fast` build; never an
identical build, never Apple, never the
host column). Every identical build compiles `_emb_backward_launch` exactly as before.

WHAT THE IDENTICAL BACKWARD DOES (and `fast` ran until now). dW[v, :] is the fold of dY over the positions whose id
is v, in ascending position order from a stated seed: so it first builds the runs (per-row counts, a one-block
run-begin scan and a permutation; or the radix sort of (id, position)), then one thread per (v, j) cell walks its
run serially. Three to eleven launches before the fold, one block for the scan, and a fold whose length is the
row's count (the most frequent token's row is the slowest thread).

WHAT `fast` RUNS HERE. The seed (unless the caller carries dW), ONE launch over the T x d cells of dY, each a relaxed
FP32 atomic add into dW[ids[t], j] (free order), then the padding row's +0.0 as before. No runs, no sort, no
counts: the run scratch the caller passed is not read or written. The same sum in FP32, in another order; the ids
are refused by the caller exactly as before (an out-of-range id never reaches the atomic).

Quality to watch beside time: lm / samba train loss and mean_nll (no gate). Bits change in `fast` only.

Self-contained on purpose: imports only leaves (std, max.gpu, core.step_phase), never embedding.mojo.
"""
from std.atomic import Atomic, Ordering
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.step_phase import step_count_launch


@always_inline
def _emb_fast_grid(cells: Int, threads: Int) -> Int:
    var g = (cells + threads - 1) // threads
    if g < 1:
        return 1
    return g


def emb_fast_zero_kernel(dw: MutPointer[Float32, MutAnyOrigin], cells_in: Int32):
    """`dW[i] = +0.0` for the first `cells` words (the seed, and the padding row)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(cells_in):
        return
    dw.unsafe_store(i, Float32(0.0))


def emb_fast_pad_row_kernel(dw: MutPointer[Float32, MutAnyOrigin], width_in: Int32, padding_idx_in: Int32):
    """`dW[padding_idx, :] = +0.0`."""
    var j = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if j >= Int(width_in):
        return
    dw.unsafe_store(Int(padding_idx_in) * Int(width_in) + j, Float32(0.0))


def emb_fast_scatter_add_kernel(
    dw: MutPointer[Float32, MutAnyOrigin],
    dy: MutPointer[Float32, MutAnyOrigin],
    ids: MutPointer[Int32, MutAnyOrigin],
    n_positions_in: Int32,
    width_in: Int32,
    padding_idx_in: Int32,
):
    """`dW[ids[t], j] += dY[t, j]` for every cell of dY: one relaxed FP32 atomic add per cell (free order). A
    position whose id is the padding index contributes nothing (its row is stored +0.0 afterwards anyway)."""
    var width = Int(width_in)
    var cell = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if cell >= Int(n_positions_in) * width:
        return
    var t = cell // width
    var j = cell - t * width
    var v = ids.unsafe_load(t)
    if v == padding_idx_in:
        return
    _ = Atomic.fetch_add[ordering = Ordering.RELAXED](dw.unsafe_offset(Int(v) * width + j), dy.unsafe_load(cell))


def embedding_backward_atomic_fast(
    ctx: DeviceContext,
    mut dw: DeviceBuffer[DType.float32],
    mut dy: DeviceBuffer[DType.float32],
    mut ids: DeviceBuffer[DType.int32],
    n_positions: Int,
    vocab: Int,
    width: Int,
    padding_idx: Int,
    has_padding: Bool,
    accumulate: Bool,
    block_threads: Int,
) raises:
    """Seed (unless `accumulate`), the scatter-add, the padding row: at most three launches, enqueued, no wait.
    The ids were refused by the caller; `vocab`, `width` >= 1."""
    var cells = vocab * width
    if not accumulate:
        step_count_launch()
        ctx.enqueue_function[emb_fast_zero_kernel](
            dw.unsafe_ptr(), Int32(cells),
            grid_dim=(_emb_fast_grid(cells, block_threads), 1, 1), block_dim=(block_threads, 1, 1),
        )
    if n_positions >= 1:
        var work = n_positions * width
        step_count_launch()
        ctx.enqueue_function[emb_fast_scatter_add_kernel](
            dw.unsafe_ptr(), dy.unsafe_ptr(), ids.unsafe_ptr(),
            Int32(n_positions), Int32(width), Int32(padding_idx),
            grid_dim=(_emb_fast_grid(work, block_threads), 1, 1), block_dim=(block_threads, 1, 1),
        )
    if has_padding:
        step_count_launch()
        ctx.enqueue_function[emb_fast_pad_row_kernel](
            dw.unsafe_ptr(), Int32(width), Int32(padding_idx),
            grid_dim=(_emb_fast_grid(width, block_threads), 1, 1), block_dim=(block_threads, 1, 1),
        )

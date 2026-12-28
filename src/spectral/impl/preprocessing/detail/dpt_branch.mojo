# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device column of the diffusion pseudotime's branchings (lane w1060): one kernel per unit of
spectral/dpt_branch_words.mojo, one thread per cell, sorted position or fixed chunk, the units the host tasks run. The
rows, ranks and labels stay on the device; a step brings home one cell, one position or four counts, which the driver's
next step depends on. The launches that compare every cell with every other are cut to DPT_LAUNCH_PAIRS pairs each."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.hostptr import f32_ptr
from core.transfer import transfer_upload_ptr
from spectral.checks.device_io import download_i32
from spectral.diffmap_words import DptPtr, dpt_distance_cell, dpt_weights
from spectral.dpt_branch_words import (
    DptBranchOps, DptMap, BranchI32, BranchI64, BranchU64, dpt_branch_chunk, dpt_branchings, dpt_extreme_unit,
    dpt_extreme_fold, dpt_rank_unit, dpt_gather_unit, dpt_pairs_unit, dpt_pairs_chunk, dpt_tau_state,
    dpt_criterion_chunk, dpt_criterion_fold, dpt_mark_unit, dpt_count_chunk, dpt_count_fold, dpt_relabel_unit,
    dpt_order_unit,
)

#: threads per block of the per-cell launches, and of the per-chunk ones
comptime DPT_BRANCH_TPB = 128
#: the pairs of cells one launch compares: far below a second on the smallest supported GPU, whatever the cells
comptime DPT_LAUNCH_PAIRS = 1 << 30


@always_inline
def _unit() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _blocks(units: Int) -> Int:
    return (units + DPT_BRANCH_TPB - 1) // DPT_BRANCH_TPB


@always_inline
def _slice(n: Int) -> Int:
    """The cells of one launch that compares each with n others."""
    return max(DPT_LAUNCH_PAIRS // n // DPT_BRANCH_TPB, 1) * DPT_BRANCH_TPB


def dpt_label_kernel(label: BranchI32, n: Int32):
    """Every cell in segment 0."""
    var x = _unit()
    if x < Int(n):
        label.unsafe_store(x, Int32(0))


def dpt_row_kernel(psi: DptPtr, lam: DptPtr, wts: DptPtr, dist: DptPtr, n: Int32, stride: Int32, used: Int32,
                   slot: Int32, cell: Int32):
    var x = _unit()
    if x < Int(n):
        dist.unsafe_store(Int(slot) * Int(n) + x,
                          dpt_distance_cell(psi, lam, wts, Int(stride), Int(used), Int(cell), x))


def dpt_extreme_kernel(ids: BranchI32, dist: DptPtr, best: DptPtr, at: BranchI32, n: Int32, parts: Int32, chunk: Int32,
                       id: Int32, form: Int32, least: Int32):
    var c = _unit()
    if c < Int(parts):
        dpt_extreme_unit(c, Int(chunk), Int(n), ids, Int(id), Int(form), least != 0, dist, best, at)


def dpt_extreme_fold_kernel(best: DptPtr, at: BranchI32, result: BranchI32, parts: Int32, least: Int32):
    if _unit() == 0:
        dpt_extreme_fold(Int(parts), least != 0, best, at, result)


def dpt_rank_kernel(label: BranchI32, dist: DptPtr, rank: BranchI32, n: Int32, seg: Int32, tip: Int32, first: Int32,
                    count: Int32):
    var u = _unit()
    if u < Int(count):
        var off = Int(tip) * Int(n)
        dpt_rank_unit(Int(first) + u, Int(n), label, Int(seg), dist.unsafe_offset(off), rank.unsafe_offset(off))


def dpt_gather_kernel(rank: BranchI32, dist: DptPtr, a: DptPtr, b: DptPtr, n: Int32, tip: Int32):
    var x = _unit()
    if x < Int(n):
        dpt_gather_unit(x, rank.unsafe_offset(Int(tip) * Int(n)),
                        dist.unsafe_offset((Int(tip) + 1) % 3 * Int(n)),
                        dist.unsafe_offset((Int(tip) + 2) % 3 * Int(n)), a, b)


def dpt_pairs_kernel(a: DptPtr, b: DptPtr, pairs: BranchI64, m: Int32, first: Int32, count: Int32):
    var u = _unit()
    if u < Int(count):
        dpt_pairs_unit(Int(first) + u, Int(m), a, b, pairs)


def dpt_pairs_chunk_kernel(pairs: BranchI64, sums: BranchI64, m: Int32, parts: Int32, chunk: Int32):
    var c = _unit()
    if c < Int(parts):
        dpt_pairs_chunk(c, Int(chunk), Int(m), pairs, sums)


def dpt_tau_state_kernel(pairs: BranchI64, sums: BranchI64, state: BranchU64, m: Int32, parts: Int32):
    if _unit() == 0:
        dpt_tau_state(Int(parts), Int(m), pairs, sums, state)


def dpt_criterion_kernel(pairs: BranchI64, sums: BranchI64, state: BranchU64, top: BranchU64, at: BranchI32, m: Int32,
                         parts: Int32, chunk: Int32):
    var c = _unit()
    if c < Int(parts):
        dpt_criterion_chunk(c, Int(chunk), Int(m), pairs, sums, state, top, at)


def dpt_criterion_fold_kernel(state: BranchU64, top: BranchU64, at: BranchI32, result: BranchI32, parts: Int32):
    if _unit() == 0:
        dpt_criterion_fold(Int(parts), state, top, at, result)


def dpt_mark_kernel(label: BranchI32, rank: BranchI32, code: BranchI32, n: Int32, seg: Int32, b0: Int32, b1: Int32,
                    b2: Int32):
    var x = _unit()
    if x < Int(n):
        dpt_mark_unit(x, Int(n), label, Int(seg), Int(b0), Int(b1), Int(b2), rank, code)


def dpt_count_kernel(code: BranchI32, counts: BranchI32, n: Int32, parts: Int32, chunk: Int32):
    var c = _unit()
    if c < Int(parts):
        dpt_count_chunk(c, Int(chunk), Int(n), code, counts)


def dpt_count_fold_kernel(counts: BranchI32, result: BranchI32, parts: Int32):
    if _unit() == 0:
        dpt_count_fold(Int(parts), counts, result)


def dpt_relabel_kernel(code: BranchI32, label: BranchI32, n: Int32, s0: Int32, s1: Int32, s2: Int32, s3: Int32):
    var x = _unit()
    if x < Int(n):
        dpt_relabel_unit(x, code, Int(s0), Int(s1), Int(s2), Int(s3), label)


def dpt_order_kernel(label: BranchI32, pt: DptPtr, answer: BranchI32, n: Int32, first: Int32, count: Int32):
    var u = _unit()
    if u < Int(count):
        dpt_order_unit(Int(first) + u, Int(n), label, pt, answer, answer.unsafe_offset(Int(n)),
                       answer.unsafe_offset(2 * Int(n)))


struct DptBranchDevice(DptBranchOps):
    var ctx: DeviceContext
    var map: DptMap
    var n: Int
    var psi: DeviceBuffer[DType.float32]
    var lam: DeviceBuffer[DType.float32]
    var wts: DeviceBuffer[DType.float32]
    var dist: DeviceBuffer[DType.float32]
    var label: DeviceBuffer[DType.int32]
    var code: DeviceBuffer[DType.int32]
    var rank: DeviceBuffer[DType.int32]
    var a: DeviceBuffer[DType.float32]
    var b: DeviceBuffer[DType.float32]
    var pairs: DeviceBuffer[DType.int64]
    var sums: DeviceBuffer[DType.int64]
    var state: DeviceBuffer[DType.uint64]
    var best: DeviceBuffer[DType.float32]
    var top: DeviceBuffer[DType.uint64]
    var at: DeviceBuffer[DType.int32]
    var counts: DeviceBuffer[DType.int32]
    var result: DeviceBuffer[DType.int32]

    def __init__(out self, ctx: DeviceContext, map: DptMap, n: Int) raises:
        """`map`: the host words, uploaded once here."""
        var parts = (n + dpt_branch_chunk(n) - 1) // dpt_branch_chunk(n)
        var cells = n * map.stride
        self.ctx = ctx.copy()
        self.map = map
        self.n = n
        self.psi = transfer_upload_ptr[DType.float32](ctx, f32_ptr(map.psi), cells, cells)
        self.lam = transfer_upload_ptr[DType.float32](ctx, f32_ptr(map.lam), map.used, map.used)
        self.wts = transfer_upload_ptr[DType.float32](ctx, f32_ptr(map.wts), map.used, map.used)
        self.dist = ctx.enqueue_create_buffer[DType.float32](4 * n)
        self.label = ctx.enqueue_create_buffer[DType.int32](n)
        self.code = ctx.enqueue_create_buffer[DType.int32](n)
        self.rank = ctx.enqueue_create_buffer[DType.int32](3 * n)
        self.a = ctx.enqueue_create_buffer[DType.float32](n)
        self.b = ctx.enqueue_create_buffer[DType.float32](n)
        self.pairs = ctx.enqueue_create_buffer[DType.int64](4 * n)
        self.sums = ctx.enqueue_create_buffer[DType.int64](4 * parts)
        self.state = ctx.enqueue_create_buffer[DType.uint64](2)
        self.best = ctx.enqueue_create_buffer[DType.float32](parts)
        self.top = ctx.enqueue_create_buffer[DType.uint64](parts)
        self.at = ctx.enqueue_create_buffer[DType.int32](parts)
        self.counts = ctx.enqueue_create_buffer[DType.int32](4 * parts)
        self.result = ctx.enqueue_create_buffer[DType.int32](4)
        ctx.enqueue_function[dpt_label_kernel](
            self.label.unsafe_ptr(), Int32(n),
            grid_dim=(_blocks(n), 1, 1), block_dim=(DPT_BRANCH_TPB, 1, 1),
        )

    def row(mut self, slot: Int, cell: Int) raises:
        self.ctx.enqueue_function[dpt_row_kernel](
            self.psi.unsafe_ptr(), self.lam.unsafe_ptr(), self.wts.unsafe_ptr(), self.dist.unsafe_ptr(), Int32(self.n),
            Int32(self.map.stride), Int32(self.map.used), Int32(slot), Int32(cell),
            grid_dim=(_blocks(self.n), 1, 1), block_dim=(DPT_BRANCH_TPB, 1, 1),
        )

    def extreme(mut self, by_code: Bool, id: Int, form: Int, least: Bool) raises -> Int:
        var chunk = dpt_branch_chunk(self.n)
        var parts = (self.n + chunk - 1) // chunk
        var ids = self.code.copy() if by_code else self.label.copy()
        self.ctx.enqueue_function[dpt_extreme_kernel](
            ids.unsafe_ptr(), self.dist.unsafe_ptr(), self.best.unsafe_ptr(), self.at.unsafe_ptr(), Int32(self.n),
            Int32(parts), Int32(chunk), Int32(id), Int32(form), Int32(1 if least else 0),
            grid_dim=(_blocks(parts), 1, 1), block_dim=(DPT_BRANCH_TPB, 1, 1),
        )
        self.ctx.enqueue_function[dpt_extreme_fold_kernel](
            self.best.unsafe_ptr(), self.at.unsafe_ptr(), self.result.unsafe_ptr(), Int32(parts),
            Int32(1 if least else 0),
            grid_dim=(1, 1, 1), block_dim=(1, 1, 1),
        )
        var found = download_i32(self.ctx, self.result, 1)
        _ = ids^
        return Int(found[0])

    def split_position(mut self, seg: Int, cells: Int, tip: Int) raises -> Int:
        var n = self.n
        var step = _slice(n)
        for first in range(0, n, step):  # driver-loop: over the slices of a launch's pairs
            var count = min(step, n - first)
            self.ctx.enqueue_function[dpt_rank_kernel](
                self.label.unsafe_ptr(), self.dist.unsafe_ptr(), self.rank.unsafe_ptr(), Int32(n), Int32(seg),
                Int32(tip), Int32(first), Int32(count),
                grid_dim=(_blocks(count), 1, 1), block_dim=(DPT_BRANCH_TPB, 1, 1),
            )
        self.ctx.enqueue_function[dpt_gather_kernel](
            self.rank.unsafe_ptr(), self.dist.unsafe_ptr(), self.a.unsafe_ptr(), self.b.unsafe_ptr(), Int32(n),
            Int32(tip),
            grid_dim=(_blocks(n), 1, 1), block_dim=(DPT_BRANCH_TPB, 1, 1),
        )
        step = _slice(cells)
        for first in range(0, cells, step):  # driver-loop: over the slices of a launch's pairs
            var count = min(step, cells - first)
            self.ctx.enqueue_function[dpt_pairs_kernel](
                self.a.unsafe_ptr(), self.b.unsafe_ptr(), self.pairs.unsafe_ptr(), Int32(cells), Int32(first),
                Int32(count),
                grid_dim=(_blocks(count), 1, 1), block_dim=(DPT_BRANCH_TPB, 1, 1),
            )
        var chunk = dpt_branch_chunk(cells)
        var parts = (cells + chunk - 1) // chunk
        self.ctx.enqueue_function[dpt_pairs_chunk_kernel](
            self.pairs.unsafe_ptr(), self.sums.unsafe_ptr(), Int32(cells), Int32(parts), Int32(chunk),
            grid_dim=(_blocks(parts), 1, 1), block_dim=(DPT_BRANCH_TPB, 1, 1),
        )
        self.ctx.enqueue_function[dpt_tau_state_kernel](
            self.pairs.unsafe_ptr(), self.sums.unsafe_ptr(), self.state.unsafe_ptr(), Int32(cells), Int32(parts),
            grid_dim=(1, 1, 1), block_dim=(1, 1, 1),
        )
        self.ctx.enqueue_function[dpt_criterion_kernel](
            self.pairs.unsafe_ptr(), self.sums.unsafe_ptr(), self.state.unsafe_ptr(), self.top.unsafe_ptr(),
            self.at.unsafe_ptr(), Int32(cells), Int32(parts), Int32(chunk),
            grid_dim=(_blocks(parts), 1, 1), block_dim=(DPT_BRANCH_TPB, 1, 1),
        )
        self.ctx.enqueue_function[dpt_criterion_fold_kernel](
            self.state.unsafe_ptr(), self.top.unsafe_ptr(), self.at.unsafe_ptr(), self.result.unsafe_ptr(),
            Int32(parts),
            grid_dim=(1, 1, 1), block_dim=(1, 1, 1),
        )
        var found = download_i32(self.ctx, self.result, 1)
        return Int(found[0])

    def mark(mut self, seg: Int, b0: Int, b1: Int, b2: Int) raises -> List[Int]:
        self.ctx.enqueue_function[dpt_mark_kernel](
            self.label.unsafe_ptr(), self.rank.unsafe_ptr(), self.code.unsafe_ptr(), Int32(self.n), Int32(seg),
            Int32(b0), Int32(b1), Int32(b2),
            grid_dim=(_blocks(self.n), 1, 1), block_dim=(DPT_BRANCH_TPB, 1, 1),
        )
        var chunk = dpt_branch_chunk(self.n)
        var parts = (self.n + chunk - 1) // chunk
        self.ctx.enqueue_function[dpt_count_kernel](
            self.code.unsafe_ptr(), self.counts.unsafe_ptr(), Int32(self.n), Int32(parts), Int32(chunk),
            grid_dim=(_blocks(parts), 1, 1), block_dim=(DPT_BRANCH_TPB, 1, 1),
        )
        self.ctx.enqueue_function[dpt_count_fold_kernel](
            self.counts.unsafe_ptr(), self.result.unsafe_ptr(), Int32(parts),
            grid_dim=(1, 1, 1), block_dim=(1, 1, 1),
        )
        var words = download_i32(self.ctx, self.result, 4)
        var held = List[Int]()
        for p in range(4):  # small-loop(the four codes)
            held.append(Int(words[p]))
        return held^

    def relabel(mut self, s0: Int, s1: Int, s2: Int, s3: Int) raises:
        self.ctx.enqueue_function[dpt_relabel_kernel](
            self.code.unsafe_ptr(), self.label.unsafe_ptr(), Int32(self.n), Int32(s0), Int32(s1), Int32(s2), Int32(s3),
            grid_dim=(_blocks(self.n), 1, 1), block_dim=(DPT_BRANCH_TPB, 1, 1),
        )


def transform_dpt_branches(ctx: DeviceContext, eigenvalues: Int, eigenvectors: Int, n: Int, stride: Int, used: Int,
                           root: Int, branchings: Int, min_cells: Int, shift: Bool,
                           pseudotime: List[Float32]) raises -> List[Int32]:
    """The groups, the order and the order's cells (n words each, in that order) of a map's branchings, from the map's
    host words (`transform_dpt`'s) and its pseudotimes. Two uploads of host words and one download of the answer,
    besides the one word or four each step of the driver reads."""
    var weights = dpt_weights(DptPtr(unsafe_from_address=eigenvalues), used)
    var map = DptMap(eigenvectors, eigenvalues, Int(weights.unsafe_ptr()), stride, used)
    var ops = DptBranchDevice(ctx, map, n)
    _ = dpt_branchings(ops, map, n, root, branchings, min_cells, shift)
    var pt = transfer_upload_ptr[DType.float32](ctx, f32_ptr(Int(pseudotime.unsafe_ptr())), n, n)
    var answer = ctx.enqueue_create_buffer[DType.int32](3 * n)
    var step = _slice(n)
    for first in range(0, n, step):  # driver-loop: over the slices of a launch's pairs
        var count = min(step, n - first)
        ctx.enqueue_function[dpt_order_kernel](
            ops.label.unsafe_ptr(), pt.unsafe_ptr(), answer.unsafe_ptr(), Int32(n), Int32(first), Int32(count),
            grid_dim=(_blocks(count), 1, 1), block_dim=(DPT_BRANCH_TPB, 1, 1),
        )
    var words = download_i32(ctx, answer, 3 * n)
    _ = pt^  # read by the launches above, drained by the download
    _ = answer^
    _ = ops^
    _ = len(weights)  # `map`, held by ops, is an address of it
    return words^

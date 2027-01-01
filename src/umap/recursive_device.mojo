# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UMAP's init='recursive' on the device: one level's coarsening and one expansion (what they are, and the statements:
umap/recursive_cells.mojo; the levels' loop: umap/sparse_estimator.mojo `_recursive_start`; the host column:
umap/host/recursive_host.mojo). A thread a row or an edge; the edges between two parts come together by two stable sorts.
Only a fit that asks the start comes here. COST of a level: at most REC_ROUNDS launches of the propagation, a word read
after each, eight more launches, three scans and two sorts over its edges. No state."""
from std.atomic import Atomic
from std.memory import bitcast, unsafe_memcpy
from max.gpu.host import DeviceBuffer, DeviceContext

from core.device_zero import enqueue_fill
from core.fast_radix_sort import fast_radix_sort_pairs_u32, frs_counts_len
from core.launch_words import launch_tid
from umap.recursive_cells import (
    REC_NONE, REC_ROUNDS, REC_UNION, rec_joined, rec_ratio, rec_seed, rec_transition, rec_units, rec_weight,
)
from umap.sparse_graph import UgDeviceCsr, _ug_blocks, _ug_get_f32, _ug_get_i32, _ug_get_offsets, _ug_get_u32, _ug_scan
from umap.sparse_graph_cells import SparseFuzzySimplicialGraph, UG_F32P, UG_I32P, UG_TPB, UG_U32P
from umap.spectral_components_math import (
    SC_SPAN_NONE, sc_boxed, sc_high, sc_high_word, sc_low, sc_low_word, sc_noised, sc_seed_hi, sc_seed_lo,
)

comptime _U64P = MutPointer[UInt64, MutAnyOrigin]


def rec_top_kernel(val: UG_F32P, top: UG_I32P, nnz: Int32):
    """The word of the greatest weight (none is below 0, so the words' order is the numbers')."""
    var e = launch_tid()
    if e < Int(nnz):
        _ = Atomic.max(top, bitcast[DType.int32](val.unsafe_load(e)))


def rec_seed_kernel(label: UG_U32P, n: Int32, level: Int32, ratio: Int32, seed_lo: UInt32, seed_hi: UInt32):
    var row = launch_tid()
    if row < Int(n):
        label.unsafe_store(row, UInt32(row) if rec_seed(row, Int(level), Int(ratio), seed_lo, seed_hi) else REC_NONE)


def rec_round_kernel(off: UG_I32P, col: UG_U32P, val: UG_F32P, label: UG_U32P, after: UG_U32P, moved: UG_I32P, n: Int32):
    """One round: every row's part after it, read from the snapshot `label`; `moved` 1 when a row got one."""
    var row = launch_tid()
    if row >= Int(n):
        return
    var part = rec_joined(off, col, val, label, row)
    after.unsafe_store(row, part)
    if part != label.unsafe_load(row):
        _ = Atomic.max(moved, Int32(1))


def rec_root_kernel(label: UG_U32P, root: UG_I32P, n: Int32):
    """A row that no seed reached begins its own part; `root` 1 for the row a part began with."""
    var row = launch_tid()
    if row >= Int(n):
        return
    var part = label.unsafe_load(row)
    if part == REC_NONE:
        part = UInt32(row)
        label.unsafe_store(row, part)
    root.unsafe_store(row, Int32(1) if part == UInt32(row) else Int32(0))


def rec_part_kernel(label: UG_U32P, number: UG_I32P, part: UG_I32P, n: Int32):
    var row = launch_tid()
    if row < Int(n):
        part.unsafe_store(row, number.unsafe_load(Int(label.unsafe_load(row))))


def rec_edge_kernel(off: UG_I32P, col: UG_U32P, val: UG_F32P, part: UG_I32P, top: UG_I32P, ends: UG_U32P, keys: UG_U32P,
                    order: UG_U32P, n: Int32, parts: Int32):
    """Row `row`'s edges: the parts of their two ends, `parts` for both of an edge that is inside one or weighs nothing."""
    var row = launch_tid()
    if row >= Int(n):
        return
    var greatest = bitcast[DType.float32](top.unsafe_load(0))
    var here = part.unsafe_load(row)
    for e in range(Int(off.unsafe_load(row)), Int(off.unsafe_load(row + 1))):
        var there = part.unsafe_load(Int(col.unsafe_load(e)))
        var gone = here == there or rec_units(val.unsafe_load(e), greatest) == UInt64(0)
        ends.unsafe_store(e, UInt32(parts) if gone else UInt32(here))
        keys.unsafe_store(e, UInt32(parts) if gone else UInt32(there))
        order.unsafe_store(e, UInt32(e))


def rec_gather_kernel(ends: UG_U32P, order: UG_U32P, keys: UG_U32P, nnz: Int32):
    var p = launch_tid()
    if p < Int(nnz):
        keys.unsafe_store(p, ends.unsafe_load(Int(order.unsafe_load(p))))


def rec_head_kernel(first: UG_U32P, order: UG_U32P, col: UG_U32P, part: UG_I32P, head: UG_I32P, nnz: Int32, parts: Int32):
    """1 where the sorted edges come to another pair of parts."""
    var p = launch_tid()
    if p >= Int(nnz):
        return
    var a = first.unsafe_load(p)
    var begins = Int32(0)
    if a < UInt32(parts):
        begins = Int32(1)
        if p > 0 and first.unsafe_load(p - 1) == a:
            var b = part.unsafe_load(Int(col.unsafe_load(Int(order.unsafe_load(p)))))
            if part.unsafe_load(Int(col.unsafe_load(Int(order.unsafe_load(p - 1))))) == b:
                begins = Int32(0)
    head.unsafe_store(p, begins)


def rec_sum_kernel(first: UG_U32P, order: UG_U32P, col: UG_U32P, val: UG_F32P, part: UG_I32P, top: UG_I32P, head: UG_I32P,
                   cell: UG_I32P, crow: UG_U32P, ccol: UG_U32P, units: _U64P, count: UG_I32P, nnz: Int32):
    """The thread at a pair's first edge: the pair's coarse edge, the sum of its edges' units, and one more in its row."""
    var p = launch_tid()
    if p >= Int(nnz) or head.unsafe_load(p) == Int32(0):
        return
    var greatest = bitcast[DType.float32](top.unsafe_load(0))
    var a = first.unsafe_load(p)
    var b = part.unsafe_load(Int(col.unsafe_load(Int(order.unsafe_load(p)))))
    var total = UInt64(0)
    var q = p
    while q < Int(nnz) and first.unsafe_load(q) == a and (q == p or head.unsafe_load(q) == Int32(0)):
        total += rec_units(val.unsafe_load(Int(order.unsafe_load(q))), greatest)
        q += 1
    var at = Int(cell.unsafe_load(p))
    crow.unsafe_store(at, a)
    ccol.unsafe_store(at, UInt32(b))
    units.unsafe_store(at, total)
    _ = Atomic.fetch_add(count.unsafe_offset(Int(a)), Int32(1))


def rec_strength_kernel(off: UG_I32P, units: _U64P, strength: UG_F32P, parts: Int32):
    var a = launch_tid()
    if a >= Int(parts):
        return
    var total = UInt64(0)
    for e in range(Int(off.unsafe_load(a)), Int(off.unsafe_load(a + 1))):
        total += units.unsafe_load(e)
    strength.unsafe_store(a, rec_weight(total))


def rec_weight_kernel(crow: UG_U32P, ccol: UG_U32P, units: _U64P, strength: UG_F32P, sums: UG_F32P, layout: UG_F32P,
                      cells: Int32, union: Int32):
    """A coarse edge's sum, and the weight the coarse layout reads."""
    var e = launch_tid()
    if e >= Int(cells):
        return
    var between = rec_weight(units.unsafe_load(e))
    sums.unsafe_store(e, between)
    if union != Int32(0):
        layout.unsafe_store(e, between)
    else:
        layout.unsafe_store(e, rec_transition(between, strength.unsafe_load(Int(crow.unsafe_load(e))),
                                              strength.unsafe_load(Int(ccol.unsafe_load(e)))))


struct RecLevel(Copyable, Movable):
    """A level that was made: `parts` rows, 0 for one that was not; `part`: the part of each row below; its graph's
    offsets, columns, sums and layout weights, on the device."""
    var parts: Int
    var part: DeviceBuffer[DType.int32]
    var off: DeviceBuffer[DType.int32]
    var col: DeviceBuffer[DType.uint32]
    var sums: DeviceBuffer[DType.float32]
    var layout: DeviceBuffer[DType.float32]
    var nnz: Int

    def __init__(out self, ctx: DeviceContext) raises:
        self.parts = 0
        self.part = ctx.enqueue_create_buffer[DType.int32](1)
        self.off = ctx.enqueue_create_buffer[DType.int32](1)
        self.col = ctx.enqueue_create_buffer[DType.uint32](1)
        self.sums = ctx.enqueue_create_buffer[DType.float32](1)
        self.layout = ctx.enqueue_create_buffer[DType.float32](1)
        self.nnz = 0

    def graph(self, ctx: DeviceContext, n_neighbors: Int) raises -> SparseFuzzySimplicialGraph:
        """The coarse graph under its layout weights, in the struct the spectral start and the optimizer take."""
        var off = self.off.copy()
        return SparseFuzzySimplicialGraph(
            self.parts, min(n_neighbors, self.parts), List[Float32](), List[Float32](), List[Int](), List[UInt32](),
            List[Float32](), _ug_get_offsets(ctx, off, self.parts + 1), _ug_get_u32(ctx, self.col, self.nnz),
            _ug_get_f32(ctx, self.layout, self.nnz),
        )


def rec_coarsen_device(ctx: DeviceContext, mut csr: UgDeviceCsr, n: Int, level: Int, word: Int, seed: UInt64,
                       least: Int) raises -> RecLevel:
    """The level above the n rows of `csr`; not made (`parts` 0) when it has under `least` rows, no edge or n rows. Waits."""
    var made = RecLevel(ctx)
    var nnz = csr.nnz
    if nnz < 1:  # (as `host_rec_coarsen`)
        return made^
    var rg = _ug_blocks(n)
    var eg = _ug_blocks(nnz)
    var top = ctx.enqueue_create_buffer[DType.int32](1)
    enqueue_fill(ctx, top, Int32(0))
    ctx.enqueue_function[rec_top_kernel](
        csr.val.unsafe_ptr(), top.unsafe_ptr(), Int32(nnz), grid_dim=eg, block_dim=UG_TPB,
    )
    var label = ctx.enqueue_create_buffer[DType.uint32](n)
    var after = ctx.enqueue_create_buffer[DType.uint32](n)
    var moved = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_function[rec_seed_kernel](
        label.unsafe_ptr(), Int32(n), Int32(level), Int32(rec_ratio(word)), sc_seed_lo(seed), sc_seed_hi(seed),
        grid_dim=rg, block_dim=UG_TPB,
    )
    for _ in range(REC_ROUNDS):  # driver-loop: over the rounds of the propagation
        enqueue_fill(ctx, moved, Int32(0))
        ctx.enqueue_function[rec_round_kernel](
            csr.off.unsafe_ptr(), csr.col.unsafe_ptr(), csr.val.unsafe_ptr(), label.unsafe_ptr(), after.unsafe_ptr(),
            moved.unsafe_ptr(), Int32(n), grid_dim=rg, block_dim=UG_TPB,
        )
        swap(label, after)
        if _ug_get_i32(ctx, moved, 0, 1)[0] == Int32(0):
            break
    var root = ctx.enqueue_create_buffer[DType.int32](n)
    ctx.enqueue_function[rec_root_kernel](
        label.unsafe_ptr(), root.unsafe_ptr(), Int32(n), grid_dim=rg, block_dim=UG_TPB,
    )
    var number = _ug_scan(ctx, root, n)
    var part = ctx.enqueue_create_buffer[DType.int32](n)
    ctx.enqueue_function[rec_part_kernel](
        label.unsafe_ptr(), number.unsafe_ptr(), part.unsafe_ptr(), Int32(n), grid_dim=rg, block_dim=UG_TPB,
    )
    var parts = Int(_ug_get_i32(ctx, number, n, 1)[0])
    if parts < least or parts >= n:
        _ = top^  # (that read waited for every launch above)
        _ = label^
        _ = after^
        _ = root^
        _ = part^
        return made^
    # the edges by (part of the row, part of the column): a stable sort by the second, then one by the first
    var ends = ctx.enqueue_create_buffer[DType.uint32](nnz)
    var keys = ctx.enqueue_create_buffer[DType.uint32](nnz)
    var order = ctx.enqueue_create_buffer[DType.uint32](nnz)
    var other_keys = ctx.enqueue_create_buffer[DType.uint32](nnz)
    var other_order = ctx.enqueue_create_buffer[DType.uint32](nnz)
    var digits = ctx.enqueue_create_buffer[DType.int32](max(frs_counts_len(nnz), 1))
    ctx.enqueue_function[rec_edge_kernel](
        csr.off.unsafe_ptr(), csr.col.unsafe_ptr(), csr.val.unsafe_ptr(), part.unsafe_ptr(), top.unsafe_ptr(),
        ends.unsafe_ptr(), keys.unsafe_ptr(), order.unsafe_ptr(), Int32(n), Int32(parts), grid_dim=rg, block_dim=UG_TPB,
    )
    fast_radix_sort_pairs_u32(ctx, nnz, keys, order, other_keys, other_order, digits)
    ctx.enqueue_function[rec_gather_kernel](
        ends.unsafe_ptr(), order.unsafe_ptr(), keys.unsafe_ptr(), Int32(nnz), grid_dim=eg, block_dim=UG_TPB,
    )
    fast_radix_sort_pairs_u32(ctx, nnz, keys, order, other_keys, other_order, digits)
    var head = ctx.enqueue_create_buffer[DType.int32](nnz)
    ctx.enqueue_function[rec_head_kernel](
        keys.unsafe_ptr(), order.unsafe_ptr(), csr.col.unsafe_ptr(), part.unsafe_ptr(), head.unsafe_ptr(), Int32(nnz),
        Int32(parts), grid_dim=eg, block_dim=UG_TPB,
    )
    var cell = _ug_scan(ctx, head, nnz)
    var cells = Int(_ug_get_i32(ctx, cell, nnz, 1)[0])
    var room = max(cells, 1)
    var crow = ctx.enqueue_create_buffer[DType.uint32](room)
    var ccol = ctx.enqueue_create_buffer[DType.uint32](room)
    var units = ctx.enqueue_create_buffer[DType.uint64](room)
    var count = ctx.enqueue_create_buffer[DType.int32](parts)
    enqueue_fill(ctx, count, Int32(0))
    ctx.enqueue_function[rec_sum_kernel](
        keys.unsafe_ptr(), order.unsafe_ptr(), csr.col.unsafe_ptr(), csr.val.unsafe_ptr(), part.unsafe_ptr(),
        top.unsafe_ptr(), head.unsafe_ptr(), cell.unsafe_ptr(), crow.unsafe_ptr(), ccol.unsafe_ptr(), units.unsafe_ptr(),
        count.unsafe_ptr(), Int32(nnz), grid_dim=eg, block_dim=UG_TPB,
    )
    var off = _ug_scan(ctx, count, parts)
    var strength = ctx.enqueue_create_buffer[DType.float32](parts)
    ctx.enqueue_function[rec_strength_kernel](
        off.unsafe_ptr(), units.unsafe_ptr(), strength.unsafe_ptr(), Int32(parts), grid_dim=_ug_blocks(parts),
        block_dim=UG_TPB,
    )
    var sums = ctx.enqueue_create_buffer[DType.float32](room)
    var layout = ctx.enqueue_create_buffer[DType.float32](room)
    ctx.enqueue_function[rec_weight_kernel](
        crow.unsafe_ptr(), ccol.unsafe_ptr(), units.unsafe_ptr(), strength.unsafe_ptr(), sums.unsafe_ptr(),
        layout.unsafe_ptr(), Int32(cells), Int32(1) if (word & REC_UNION) != 0 else Int32(0),
        grid_dim=_ug_blocks(room), block_dim=UG_TPB,
    )
    ctx.synchronize()  # the buffers named below are read by the launches above
    _ = top^
    _ = label^
    _ = after^
    _ = moved^
    _ = root^
    _ = number^
    _ = ends^
    _ = keys^
    _ = order^
    _ = other_keys^
    _ = other_order^
    _ = digits^
    _ = head^
    _ = cell^
    _ = crow^
    _ = units^
    _ = count^
    _ = strength^
    if cells == 0:
        return made^
    made.parts = parts
    made.part = part^
    made.off = off^
    made.col = ccol^
    made.sums = sums^
    made.layout = layout^
    made.nnz = cells
    return made^


def rec_place_kernel(coarse: UG_F32P, part: UG_I32P, place: UG_F32P, words: UG_I32P, n: Int32, width: Int32,
                     seed_lo: UInt32):
    """Cell i of the finer start: its part's coordinate and the noise, and the column's two ends."""
    var i = launch_tid()
    var nc = Int(width)
    if i >= Int(n) * nc:
        return
    var row = i // nc
    var c = i - row * nc
    var v = sc_noised(coarse.unsafe_load(Int(part.unsafe_load(row)) * nc + c), Float32(1.0), i, seed_lo)
    place.unsafe_store(i, v)
    _ = Atomic.max(words.unsafe_offset(2 * c), sc_low_word(v))
    _ = Atomic.max(words.unsafe_offset(2 * c + 1), sc_high_word(v))


def rec_box_kernel(place: UG_F32P, words: UG_I32P, n: Int32, width: Int32):
    var i = launch_tid()
    var nc = Int(width)
    if i < Int(n) * nc:
        var c = i % nc
        place.unsafe_store(i, sc_boxed(place.unsafe_load(i), sc_low(words.unsafe_load(2 * c)),
                                       sc_high(words.unsafe_load(2 * c + 1))))


def rec_expand_device(ctx: DeviceContext, coarse: List[Float32], mut part: DeviceBuffer[DType.int32], n: Int, width: Int,
                      seed: UInt64) raises -> List[Float32]:
    """The start of the n rows below from their parts' places `coarse`, row by row, each component in [0, 10]. Waits."""
    var cells = n * width
    var up = ctx.enqueue_create_host_buffer[DType.float32](len(coarse))
    ctx.synchronize()
    unsafe_memcpy(dest=up.unsafe_ptr(), src=coarse.unsafe_ptr(), count=len(coarse))
    var there = ctx.enqueue_create_buffer[DType.float32](len(coarse))
    ctx.enqueue_copy(dst_buf=there, src_ptr=up.unsafe_ptr())
    var place = ctx.enqueue_create_buffer[DType.float32](cells)
    var words = ctx.enqueue_create_buffer[DType.int32](2 * width)
    enqueue_fill(ctx, words, SC_SPAN_NONE)
    ctx.enqueue_function[rec_place_kernel](
        there.unsafe_ptr(), part.unsafe_ptr(), place.unsafe_ptr(), words.unsafe_ptr(), Int32(n), Int32(width),
        sc_seed_lo(seed), grid_dim=_ug_blocks(cells), block_dim=UG_TPB,
    )
    ctx.enqueue_function[rec_box_kernel](
        place.unsafe_ptr(), words.unsafe_ptr(), Int32(n), Int32(width), grid_dim=_ug_blocks(cells), block_dim=UG_TPB,
    )
    var start = _ug_get_f32(ctx, place, cells)
    _ = up^
    _ = there^
    _ = place^
    _ = words^
    return start^

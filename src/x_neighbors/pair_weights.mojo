# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WEIGHTED PAIRS OF scipy.spatial's cKDTree.count_neighbors ADDED UP BY RADIUS (lane w842, 2026-12-24), on the
library's column: the pairs are those x_neighbors/graph_fn_entry.mojo's tree query found, each the row of a point and its
distance. Two steps, one body for the host's cores and the device's threads, float64 through core/d64_words.mojo:
`pair_bin_cell` adds the products of one block of PAIR_WEIGHT_BLOCK points, each at the first of the ascending radii that
holds its pair, in the order of the points and of their pairs; `pair_fold_cell` adds the blocks' words of one radius,
PAIR_WEIGHT_FOLD at a time, in their order. So the order of every sum is one order, whatever the cores.
CARE: once per call. No state (the context is x_neighbors/csgraph_run.mojo's slot)."""
from core.d64_words import D64_ZERO, dadd, dmul
from core.host_column import host_items
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.transfer import transfer_download_list, transfer_upload_list, transfer_upload_ptr
from x_neighbors.csgraph_run import CSG_TPB, _blocks, _dev_ctx, _gid

#: The points whose pairs one item adds: a count of the answer's, never of the cores. An item's sums cost a word a radius.
comptime PAIR_WEIGHT_BLOCK = 64
#: The words one item of a fold adds
comptime PAIR_WEIGHT_FOLD = 64
comptime _I32P = MutPointer[Int32, MutAnyOrigin]
comptime _I64P = MutPointer[Int64, MutAnyOrigin]
comptime _F32P = MutPointer[Float32, MutAnyOrigin]
comptime _U64P = MutPointer[UInt64, MutAnyOrigin]


@always_inline
def pair_bin_cell[os: Origin, oi: Origin, on: Origin, om: Origin, ot: Origin, ob: Origin, ow: MutOrigin, //](
    b: Int, n: Int, m: Int, starts: Pointer[Int32, os], rows: Pointer[Int64, oi], near: Pointer[Float32, on],
    mine: Pointer[UInt64, om], theirs: Pointer[UInt64, ot], bounds: Pointer[Float32, ob], bins: MutPointer[UInt64, ow],
):
    """Block b of the n points: its m words of `bins`, radius s's at s * blocks + b. Pair t of point i is row rows[t] at the
    distance near[t], t in starts[i] .. starts[i + 1]; `bounds`: the m radii, ascending."""
    var blocks = (n + PAIR_WEIGHT_BLOCK - 1) // PAIR_WEIGHT_BLOCK
    for s in range(m):
        bins[unsafe_offset=s * blocks + b] = D64_ZERO
    for i in range(b * PAIR_WEIGHT_BLOCK, min((b + 1) * PAIR_WEIGHT_BLOCK, n)):  # the block's points
        for t in range(Int(starts[unsafe_offset=i]), Int(starts[unsafe_offset=i + 1])):  # the point's pairs
            var low = 0
            var high = m
            while low < high:  # the first radius that holds the pair
                var middle = (low + high) // 2
                if near[unsafe_offset=t] <= bounds[unsafe_offset=middle]:
                    high = middle
                else:
                    low = middle + 1
            if low < m:
                var at = low * blocks + b
                bins[unsafe_offset=at] = dadd(bins[unsafe_offset=at], dmul(mine[unsafe_offset=i], theirs[unsafe_offset=Int(rows[unsafe_offset=t])]))


@always_inline
def pair_fold_cell[ow: MutOrigin, //](e: Int, count: Int, src: Int, dst: Int, bins: MutPointer[UInt64, ow]):
    """Word e of the folded runs: each run of `count` words, one a radius, from `src`, becomes one of
    ceil(count / PAIR_WEIGHT_FOLD) from `dst`."""
    var made = (count + PAIR_WEIGHT_FOLD - 1) // PAIR_WEIGHT_FOLD
    var s = e // made
    var part = e - s * made
    var total = D64_ZERO
    for k in range(part * PAIR_WEIGHT_FOLD, min((part + 1) * PAIR_WEIGHT_FOLD, count)):  # the run's words, in order
        total = dadd(total, bins[unsafe_offset=src + s * count + k])
    bins[unsafe_offset=dst + e] = total


def pair_bin_kernel(
    n: Int64, m: Int64, starts: _I32P, rows: _I64P, near: _F32P, mine: _U64P, theirs: _U64P, bounds: _F32P, bins: _U64P,
):
    var b = _gid()
    if b * PAIR_WEIGHT_BLOCK < Int(n):
        pair_bin_cell(b, Int(n), Int(m), starts, rows, near, mine, theirs, bounds, bins)


def pair_fold_kernel(words: Int64, count: Int64, src: Int64, dst: Int64, bins: _U64P):
    var e = _gid()
    if e < Int(words):
        pair_fold_cell(e, Int(count), Int(src), Int(dst), bins)


def pair_weight_sums(
    starts: MutPointer[Int32, MutUntrackedOrigin], rows: MutPointer[Int64, MutUntrackedOrigin],
    near: MutPointer[Float32, MutUntrackedOrigin], mine: List[UInt64], theirs: List[UInt64], bounds: List[Float32],
) raises -> List[UInt64]:
    """For each of the ascending radii the sum of mine[i] * theirs[j] over the pairs it is the first to hold, as float64
    words. The pairs' arrays are the caller's, alive for the whole call."""
    var n = len(mine)
    var m = len(bounds)
    var blocks = (n + PAIR_WEIGHT_BLOCK - 1) // PAIR_WEIGHT_BLOCK
    # the folds' places: a run of `count` words a radius, folded behind itself until it is one word
    var words = m * blocks
    var count = blocks
    while count > 1:  # driver-loop: over the folds
        count = (count + PAIR_WEIGHT_FOLD - 1) // PAIR_WEIGHT_FOLD
        words += m * count
    var pairs = Int(starts[unsafe_offset=n])
    var src = 0
    var dst = m * blocks
    count = blocks
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var bins = List[UInt64](length=words, fill=UInt64(0))
        var pb = bins.unsafe_ptr()
        var pm = mine.unsafe_ptr()
        var pt = theirs.unsafe_ptr()
        var pr = bounds.unsafe_ptr()

        def bin(b: Int) {imm n, imm m, imm starts, imm rows, imm near, imm pm, imm pt, imm pr, imm pb}:
            pair_bin_cell(b, n, m, starts, rows, near, pm, pt, pr, pb)

        host_items(bin, blocks, 8 * pairs + n)
        while count > 1:  # driver-loop: over the folds
            var made = (count + PAIR_WEIGHT_FOLD - 1) // PAIR_WEIGHT_FOLD

            def fold(e: Int) {imm count, imm src, imm dst, imm pb}:
                pair_fold_cell(e, count, src, dst, pb)

            host_items(fold, m * made, m * count)
            src = dst
            dst += m * made
            count = made
        var sums = List[UInt64](capacity=m)
        sums.extend(Span(bins)[src : src + m])
        _ = len(mine)  # (read through their addresses above)
        _ = len(theirs)
        _ = len(bounds)
        return sums^
    else:
        var ctx = _dev_ctx()
        var d_starts = transfer_upload_ptr[DType.int32](ctx, starts, n + 1, n + 1)
        var d_rows = transfer_upload_ptr[DType.int64](ctx, rows, pairs, max(pairs, 1))
        var d_near = transfer_upload_ptr[DType.float32](ctx, near, pairs, max(pairs, 1))
        var d_mine = transfer_upload_list[DType.uint64](ctx, mine, n, n)
        var d_theirs = transfer_upload_list[DType.uint64](ctx, theirs, len(theirs), len(theirs))
        var d_bounds = transfer_upload_list[DType.float32](ctx, bounds, m, m)
        var bins = ctx.enqueue_create_buffer[DType.uint64](words)
        ctx.enqueue_function[pair_bin_kernel](
            Int64(n), Int64(m), d_starts.unsafe_ptr(), d_rows.unsafe_ptr(), d_near.unsafe_ptr(), d_mine.unsafe_ptr(),
            d_theirs.unsafe_ptr(), d_bounds.unsafe_ptr(), bins.unsafe_ptr(), grid_dim=_blocks(blocks), block_dim=CSG_TPB)
        while count > 1:  # driver-loop: over the folds
            var made = (count + PAIR_WEIGHT_FOLD - 1) // PAIR_WEIGHT_FOLD
            ctx.enqueue_function[pair_fold_kernel](Int64(m * made), Int64(count), Int64(src), Int64(dst), bins.unsafe_ptr(),
                                                   grid_dim=_blocks(m * made), block_dim=CSG_TPB)
            src = dst
            dst += m * made
            count = made
        var last = bins.create_sub_buffer[DType.uint64](src, m)
        var sums = transfer_download_list[DType.uint64](ctx, last, m)  # (waits)
        _ = last^
        _ = d_starts^  # read by the launches above
        _ = d_rows^
        _ = d_near^
        _ = d_mine^
        _ = d_theirs^
        _ = d_bounds^
        _ = bins^
        return sums^

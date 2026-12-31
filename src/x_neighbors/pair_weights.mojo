# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WEIGHTED PAIRS OF scipy.spatial's cKDTree.count_neighbors ADDED UP BY RADIUS (lane w842, 2026-12-24), on the
library's column: the pairs are those x_neighbors/graph_fn_entry.mojo's tree query found within the greatest radius, each the
row of a point and THE WORD THE TREE COMPARED: the squared distance at p = 2, else the distance. `pair_bounds` puts the radii in
the same space, so which radius holds a pair is decided as every radius search decides it (cluster/space_tree_cells.mojo
`tree_bound`), by d^2 <= r^2 and never by a root, which may round to a radius the pair lies beyond. Three steps, one body for the host's cores and the device's threads, float64 through core/d64_words.mojo:
`pair_bin_cell` adds the products of one run of PAIR_WEIGHT_RUN pairs, each at the first of the ascending radii that holds
its pair, in the pairs' order; `pair_fold_cell` adds the runs' words of one radius, PAIR_WEIGHT_FOLD at a time, in their
order; the caller's radii are the sums of the bins up to each, added from the least radius on (`pair_total_cell`; a CPU
library makes the same chain once for all of them, `pair_totals_home`). So the order of every sum is one order, whatever the
cores.

A run is of PAIRS and not of points (lane w1024): a thread's work is bounded by its run whatever a point's pairs are, and on
the Apple column a launch by gemm/launch_slices.mojo's rule (a pair is one float64 step in software), so none is long. THE ORDER OF A SUM is stated by two lengths alone, the same on every
column: the run (PAIR_WEIGHT_RUN pairs) and the fold (PAIR_WEIGHT_FOLD words); how many runs a launch takes enters none.

THE COLUMNS. A CPU library: `pair_weight_sums` over the tree's lists on the host's cores. A GPU library: `pair_weight_lent` over
the pairs a tree query left on the device, whoever's the weights are (lent there, or the caller's, uploaded once), its answer
written there; nothing of it comes to host memory.
CARE: once per call. No state (the session's context)."""
from std.builtin.sort import sort
from max.gpu.host import DeviceBuffer, DeviceContext
from core.d64_words import D64_ONE, D64_ZERO, dadd, dmul
from core.device_lent import device_answer_end, device_view, lent_words
from core.device_zero import enqueue_fill
from core.host_column import host_items
from core.member_dtypes import MEMBER_F64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.transfer import transfer_upload_list
from gemm.launch_slices import SLICE_STEPS_SOFT_F64, launch_slice_cells
from x_neighbors.csgraph_run import CSG_TPB, _blocks, _gid

#: The pairs one item adds: a count of the answer's, never of the cores or the vendor. From its cost: an item clears and folds
#: a word a radius whatever its pairs are, so a run is long beside the few radii of a call (a word a radius against 4,096
#: products), and short beside a launch's time (4,096 products of a few hundred integer operations each, about a million
#: operations of one thread).
comptime PAIR_WEIGHT_RUN = 4096
#: The words one item of a fold adds
comptime PAIR_WEIGHT_FOLD = 64
#: The additions one launch of the radii's chains makes at most, one radius' chain apart
comptime PAIR_TOTAL_LAUNCH = 16777216
comptime _I32P = MutPointer[Int32, MutAnyOrigin]
comptime _F32P = MutPointer[Float32, MutAnyOrigin]
comptime _U64P = MutPointer[UInt64, MutAnyOrigin]


@always_inline
def pair_point[os: Origin, //](starts: Pointer[Int32, os], n: Int, t: Int) -> Int:
    """The point of pair t: the first i of the n with starts[i + 1] above t (t is below starts[n])."""
    var low = 0
    var high = n - 1
    while low < high:  # small-loop(log2 n)
        var middle = (low + high) // 2
        if Int(starts[unsafe_offset=middle + 1]) > t:
            high = middle
        else:
            low = middle + 1
    return low


@always_inline
def pair_bin_cell[IDS: DType, os: Origin, oi: Origin, on: Origin, om: Origin, ot: Origin, ob: Origin, ow: MutOrigin, //](
    b: Int, n: Int, m: Int, pairs: Int, starts: Pointer[Int32, os], rows: Pointer[Scalar[IDS], oi],
    near: Pointer[Float32, on], mine: Pointer[UInt64, om], theirs: Pointer[UInt64, ot], bounds: Pointer[Float32, ob],
    bins: MutPointer[UInt64, ow],
):
    """Run b of the `pairs` pairs: its m words of `bins`, radius s's at s * runs + b. Pair t of point i is row rows[t] at the
    compared distance near[t], t in starts[i] .. starts[i + 1]; `bounds`: the m radii of `pair_bounds`, ascending."""
    var runs = pair_runs(pairs)
    for s in range(m):
        bins[unsafe_offset=s * runs + b] = D64_ZERO
    var t = b * PAIR_WEIGHT_RUN
    var last = min(t + PAIR_WEIGHT_RUN, pairs)
    var i = pair_point(starts, n, t) if t < last else 0
    while t < last:  # the run's points that hold a pair: at most its pairs
        if Int(starts[unsafe_offset=i + 1]) <= t:  # the next point; a search only past points without a pair
            i += 1
            if Int(starts[unsafe_offset=i + 1]) <= t:
                i = pair_point(starts, n, t)
        var stop = min(Int(starts[unsafe_offset=i + 1]), last)
        while t < stop:  # the point's pairs in the run
            var low = 0
            var high = m
            while low < high:  # the first radius that holds the pair
                var middle = (low + high) // 2
                if near[unsafe_offset=t] <= bounds[unsafe_offset=middle]:
                    high = middle
                else:
                    low = middle + 1
            if low < m:
                var at = low * runs + b
                bins[unsafe_offset=at] = dadd(bins[unsafe_offset=at], dmul(mine[unsafe_offset=i], theirs[unsafe_offset=Int(rows[unsafe_offset=t])]))
            t += 1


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


@always_inline
def pair_total_cell[ow: MutOrigin, ok: Origin, od: MutOrigin, //](
    j: Int, src: Int, cumulative: Bool, bins: MutPointer[UInt64, ow], rank: Pointer[Int32, ok], dst: MutPointer[UInt64, od],
):
    """The caller's radius j: the bins from the least radius up to its place rank[j] among the ascending ones, added in that
    order; or (not `cumulative`: the caller's radii ascend) its own bin."""
    if not cumulative:
        dst[unsafe_offset=j] = bins[unsafe_offset=src + j]
        return
    var total = bins[unsafe_offset=src]
    for s in range(1, Int(rank[unsafe_offset=j]) + 1):  # native data loop (the radii up to this one)
        total = dadd(total, bins[unsafe_offset=src + s])
    dst[unsafe_offset=j] = total


def pair_bin_kernel[IDS: DType](
    first: Int64, count: Int64, n: Int64, m: Int64, pairs: Int64, starts: _I32P,
    rows: MutPointer[Scalar[IDS], MutAnyOrigin], near: _F32P, mine: _U64P, theirs: _U64P, bounds: _F32P, bins: _U64P,
):
    var b = _gid()
    if b < Int(count):
        pair_bin_cell(Int(first) + b, Int(n), Int(m), Int(pairs), starts, rows, near, mine, theirs, bounds, bins)


def pair_fold_kernel(words: Int64, count: Int64, src: Int64, dst: Int64, bins: _U64P):
    var e = _gid()
    if e < Int(words):
        pair_fold_cell(e, Int(count), Int(src), Int(dst), bins)


def pair_total_kernel(first: Int64, count: Int64, src: Int64, cumulative: Int32, bins: _U64P, rank: _I32P, dst: _U64P):
    var j = _gid()
    if j < Int(count):
        pair_total_cell(Int(first) + j, Int(src), cumulative != 0, bins, rank, dst)


@always_inline
def pair_runs(pairs: Int) -> Int:
    """The runs of `pairs` pairs; one, of none, where there is no pair."""
    return max((pairs + PAIR_WEIGHT_RUN - 1) // PAIR_WEIGHT_RUN, 1)


def _pair_room(m: Int, runs: Int) -> Int:
    """The words of the bins and of their folds: a run of `count` words a radius, folded behind itself until it is one."""
    var words = m * runs
    var count = runs
    while count > 1:  # driver-loop: over the folds
        count = (count + PAIR_WEIGHT_FOLD - 1) // PAIR_WEIGHT_FOLD
        words += m * count
    return words


def pair_bounds(radii: List[Float32], squared: Bool) -> List[Float32]:
    """The caller's radii, in their order, as the words the tree's distances are compared with: `squared` (p = 2) the float32
    product r * r, the statement of neighbors/impl/ball_cover/common.mojo `rbc_cmp_bound`; one that holds no pair (below 0) as
    -1, whose square would hold some."""
    var bounds = List[Float32](capacity=max(len(radii), 1))
    for j in range(len(radii)):  # small-loop(the caller's radii)
        var r = radii[j]
        if not (r >= Float32(0.0)):
            bounds.append(Float32(-1.0))
        else:
            bounds.append(r * r if squared else r)
    return bounds^


def pair_ranks(radii: List[Float32], bounds: List[Float32]) -> List[Int32]:
    """The place of each of the `radii` of `pair_bounds` among them sorted, `bounds`: the last that is equal to it."""
    var ranks = List[Int32](capacity=max(len(radii), 1))
    for j in range(len(radii)):  # small-loop(the caller's radii, in the order given)
        var low = 0
        var high = len(bounds)
        while low < high:  # the last of the ascending radii that is this one
            var middle = (low + high) // 2
            if bounds[middle] <= radii[j]:
                low = middle + 1
            else:
                high = middle
        ranks.append(Int32(low - 1))
    return ranks^


def pair_totals_home(var bins: List[UInt64], ranks: List[Int32], cumulative: Bool) -> List[UInt64]:
    """`pair_total_cell` of every radius from the m bins in host memory: the one chain, each radius a word of it."""
    if not cumulative:
        return bins^  # (the caller's radii do not decrease: bin s is radius s)
    for s in range(1, len(bins)):  # small-loop(the caller's radii)
        bins[s] = dadd(bins[s - 1], bins[s])
    var totals = List[UInt64](capacity=max(len(ranks), 1))
    for j in range(len(ranks)):  # small-loop(the caller's radii, in the order given)
        totals.append(bins[Int(ranks[j])])
    return totals^


def _pair_launches[IDS: DType](
    ctx: DeviceContext, n: Int, m: Int, pairs: Int, mut starts: DeviceBuffer[DType.int32], mut rows: DeviceBuffer[IDS],
    mut near: DeviceBuffer[DType.float32], mut mine: DeviceBuffer[DType.uint64], mut theirs: DeviceBuffer[DType.uint64],
    mut bounds: DeviceBuffer[DType.float32], mut bins: DeviceBuffer[DType.uint64],
) raises -> Int:
    """The bins and their folds, enqueued: where the m folded words lie in `bins` (`_pair_room` words). The caller names every
    buffer after its next wait."""
    var runs = pair_runs(pairs)
    var step = launch_slice_cells(runs, PAIR_WEIGHT_RUN, SLICE_STEPS_SOFT_F64, CSG_TPB)
    var first = 0
    while first < runs:  # driver-loop: over launches of at most `step` runs (one but on Apple)
        var count = min(step, runs - first)
        if first > 0:
            ctx.synchronize()
        ctx.enqueue_function[pair_bin_kernel[IDS]](
            Int64(first), Int64(count), Int64(n), Int64(m), Int64(pairs), starts.unsafe_ptr(), rows.unsafe_ptr(),
            near.unsafe_ptr(), mine.unsafe_ptr(), theirs.unsafe_ptr(), bounds.unsafe_ptr(), bins.unsafe_ptr(),
            grid_dim=_blocks(count), block_dim=CSG_TPB)
        first += count
    var src = 0
    var dst = m * runs
    var count = runs
    while count > 1:  # driver-loop: over the folds
        var made = (count + PAIR_WEIGHT_FOLD - 1) // PAIR_WEIGHT_FOLD
        ctx.enqueue_function[pair_fold_kernel](Int64(m * made), Int64(count), Int64(src), Int64(dst), bins.unsafe_ptr(),
                                               grid_dim=_blocks(m * made), block_dim=CSG_TPB)
        src = dst
        dst += m * made
        count = made
    return src


def pair_weight_sums(
    starts: MutPointer[Int32, MutUntrackedOrigin], rows: MutPointer[Int64, MutUntrackedOrigin],
    near: MutPointer[Float32, MutUntrackedOrigin], mine: List[UInt64], theirs: List[UInt64], bounds: List[Float32],
) raises -> List[UInt64]:
    """For each of the ascending radii (`pair_bounds`, sorted) the sum of mine[i] * theirs[j] over the pairs it is the first to
    hold, as float64 words, on the host's cores: a CPU library's. The pairs' arrays are the caller's, alive for the whole
    call."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a GPU library adds up the pairs on the device")
    else:
        var n = len(mine)
        var m = len(bounds)
        var pairs = Int(starts[unsafe_offset=n])
        var runs = pair_runs(pairs)
        var words = _pair_room(m, runs)
        var bins = List[UInt64](length=words, fill=UInt64(0))
        var pb = bins.unsafe_ptr()
        var pm = mine.unsafe_ptr()
        var pt = theirs.unsafe_ptr()
        var pr = bounds.unsafe_ptr()

        def bin(b: Int) {imm n, imm m, imm pairs, imm starts, imm rows, imm near, imm pm, imm pt, imm pr, imm pb}:
            pair_bin_cell(b, n, m, pairs, starts, rows, near, pm, pt, pr, pb)

        host_items(bin, runs, 8 * pairs + m * runs)
        var src = 0
        var dst = m * runs
        var count = runs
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


def _pair_weights_there(ctx: DeviceContext, address: Int, count: Int, lent: Bool) raises -> DeviceBuffer[DType.uint64]:
    """One tree's `count` float64 weights on `ctx`'s device: the lent words themselves, the one upload of host words, or 1
    each where none were given (address 0)."""
    if address != 0:
        return lent_words[DType.uint64](ctx, address, count, lent)
    var ones = ctx.enqueue_create_buffer[DType.uint64](count)
    enqueue_fill(ctx, ones, D64_ONE)
    return ones^


def pair_weight_lent(
    ctx: DeviceContext, n: Int, others: Int, pairs: Int, mut starts: DeviceBuffer[DType.int32],
    mut rows: DeviceBuffer[DType.int32], mut near: DeviceBuffer[DType.float32], mine: Int, mine_lent: Bool, theirs: Int,
    theirs_lent: Bool, radii: List[Float32], cumulative: Bool, dst: Int,
) raises:
    """count_neighbors with weights over the `pairs` pairs a tree query left on the device (`pair_weight_sums`' words, the row
    numbers int32), the float64 answer, one a radius of `radii` (`pair_bounds`', at least one), published at device `dst`. `mine`, `theirs`:
    the n and the `others` float64 weights, each lent on the device, host words, or 0 for 1 each. `ctx` is the session's
    context, on which every buffer lies. Waits, so the caller's buffers and host words are done with on return."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var m = len(radii)
        var bounds = radii.copy()
        sort(bounds)
        var ranks = pair_ranks(radii, bounds)
        var d_bounds = transfer_upload_list[DType.float32](ctx, bounds, m, m)
        var d_ranks = transfer_upload_list[DType.int32](ctx, ranks, m, m)
        pair_weight_there(ctx, n, others, pairs, starts, rows, near, mine, mine_lent, theirs, theirs_lent, d_bounds, d_ranks,
                          m, cumulative, dst)  # (waits)
        _ = d_bounds^
        _ = d_ranks^


def pair_weight_there(
    ctx: DeviceContext, n: Int, others: Int, pairs: Int, mut starts: DeviceBuffer[DType.int32],
    mut rows: DeviceBuffer[DType.int32], mut near: DeviceBuffer[DType.float32], mine: Int, mine_lent: Bool, theirs: Int,
    theirs_lent: Bool, mut d_bounds: DeviceBuffer[DType.float32], mut d_ranks: DeviceBuffer[DType.int32], m: Int,
    cumulative: Bool, dst: Int,
) raises:
    """`pair_weight_lent` of m >= 1 radii whose order (`pair_bounds`, sorted, and `pair_ranks`) lies on `ctx`'s device."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var d_mine = _pair_weights_there(ctx, mine, n, mine_lent)
        var d_theirs = _pair_weights_there(ctx, theirs, others, theirs_lent)
        var bins = ctx.enqueue_create_buffer[DType.uint64](_pair_room(m, pair_runs(pairs)))
        var src = _pair_launches[DType.int32](ctx, n, m, pairs, starts, rows, near, d_mine, d_theirs, d_bounds, bins)
        var answer = device_view[DType.uint64](ctx, dst, m)
        var step = max(PAIR_TOTAL_LAUNCH // m, 1)
        var first = 0
        while first < m:  # driver-loop: over launches of at most PAIR_TOTAL_LAUNCH additions
            var count = min(step, m - first)
            ctx.enqueue_function[pair_total_kernel](
                Int64(first), Int64(count), Int64(src), Int32(1) if cumulative else Int32(0), bins.unsafe_ptr(),
                d_ranks.unsafe_ptr(), answer.unsafe_ptr(), grid_dim=_blocks(count), block_dim=CSG_TPB)
            first += count
        device_answer_end(ctx, dst, m, MEMBER_F64)  # (waits)
        _ = answer^  # read and written by the launches above
        _ = d_mine^
        _ = d_theirs^
        _ = bins^

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""scipy.spatial's TREE FUNCTIONS OVER ARRAYS LENT ON THE DEVICE: THE ANSWERS' OWN STEPS (lane w1024, 2026-12-28;
docs/plans/SCIENTIFIC_COMPOSITION.md part (d) T2). The search is the cluster unit's one tree (cluster/tree_ask.mojo); what is
here is what SciPy's answers add to it, each a launch over words the tree left on the device:

  kd_boxed_lent     a periodic box's rows: the coordinates, wrapped into the box for a query's, then the box's lengths; and
                    the two refusals of a tree's points that lie outside it, SciPy's words, from one status word a side.
  kd_nearest_lent   query's d and i: float64 and int64, the ranks asked for, infinity and n where a neighbour is missing or
                    not nearer than distance_upper_bound.
  kd_pairs_lent     query_pairs' (i, j), i below j, in lexicographic order.
  kd_bins_lent      count_neighbors with cumulative=False: each radius' pairs less those of the radius before it.
  kd_radii_lent     count_neighbors' radii lent on the device: their order, made there.

(The weighted counts are x_neighbors/pair_weights.mojo's; the lists' and the matrix's words are the tree's, widened or
landed by x_neighbors/lent_out.mojo.)

The cells `kd_box_place`, `kd_box_fault` and `kd_first_above` are the one body of both columns: a CPU library's calls
(x_neighbors/graph_fn_entry.mojo `_kd_boxed`, `_kd_pairs`) run them over the host's cores.

Every launch gives a thread one element and at most a bisection, so none is long. All of them run on the session's
context, which made every buffer they read (Metal). A buffer or a view is named after the wait that ends the last launch
reading it; the tree's slots are the TreeAsk's, named by the caller after these functions return, which wait. No state; no
word but the marks of the refusals (a box's two, the bins' one) comes to host memory."""
from std.memory import bitcast
from cluster.tree_ask import TreeAsk
from core.d64_words import D64_INF, ddiv, dfloor, dfrom_f32, dlt, dmul, dsub, dto_f32, dw
from core.device_lent import device_answer_end, device_view, handed_words, lent_words
from core.member_dtypes import MEMBER_F64, MEMBER_I64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from core.transfer import transfer_download_list, transfer_upload_list
from x_neighbors.csgraph_run import CSG_TPB, _blocks, _dev_scan, _gid
from x_neighbors.lent_out import GraphLent
from x_neighbors.pair_weights import pair_point

comptime _I32P = MutPointer[Int32, MutAnyOrigin]
comptime _I64P = MutPointer[Int64, MutAnyOrigin]
comptime _F32P = MutPointer[Float32, MutAnyOrigin]
comptime _U64P = MutPointer[UInt64, MutAnyOrigin]

#: what `kd_box_fault` answers of a tree's coordinate
comptime KD_BOX_ABOVE = 1
comptime KD_BOX_BELOW = 2


# ---------------------------------------------------------------- the cells of both columns


@always_inline
def kd_box_place(v: Float32, side: Float32) -> Float32:
    """A query's coordinate wrapped into a box of length `side`, above 0: v - floor(v / side) side in float64, rounded once."""
    var x = dfrom_f32(v)
    var length = dfrom_f32(side)
    return dto_f32(dsub(x, dmul(dfloor(ddiv(x, length)), length)))


@always_inline
def kd_box_fault(v: Float32, side: Float32) -> Int:
    """Whether a tree's coordinate, finite, lies outside [0, side), side above 0: KD_BOX_ABOVE at `side` or beyond,
    KD_BOX_BELOW below 0, else 0. Decided on the words' bits, so that a device that takes a subnormal for 0 in a comparison
    refuses the same points."""
    var word = bitcast[DType.uint32](v)
    if word > UInt32(0x80000000):
        return KD_BOX_BELOW
    if word != UInt32(0x80000000) and word >= bitcast[DType.uint32](side):
        return KD_BOX_ABOVE
    return 0


@always_inline
def kd_first_above[IDS: DType, os: Origin, oi: Origin, //](
    starts: Pointer[Int32, os], rows: Pointer[Scalar[IDS], oi], i: Int
) -> Int:
    """The place of the first of point i's ascending row numbers rows[starts[i] .. starts[i + 1]) that is above i."""
    var low = Int(starts[unsafe_offset=i])
    var high = Int(starts[unsafe_offset=i + 1])
    while low < high:  # small-loop(log2 of the point's rows)
        var middle = (low + high) // 2
        if Int(rows[unsafe_offset=middle]) <= i:
            low = middle + 1
        else:
            high = middle
    return low


# ---------------------------------------------------------------- the kernels


def kd_box_kernel(src: _F32P, box: _F32P, faults: _I32P, dst: _F32P, words: Int64, d: Int32, tree: Int32):
    """One coordinate a thread, and its box length beside the point. The faults start at 0 and only 1 is ever stored."""
    var u = _gid()
    if u >= Int(words):
        return
    var width = Int(d)
    var i = u // width
    var c = u - i * width
    var v = src.unsafe_load(u)
    var side = box.unsafe_load(c)
    if side > Float32(0.0):
        if tree != 0:
            var fault = kd_box_fault(v, side)
            if fault == KD_BOX_ABOVE:
                faults.unsafe_store(0, Int32(1))
            elif fault == KD_BOX_BELOW:
                faults.unsafe_store(1, Int32(1))
        else:
            v = kd_box_place(v, side)
    dst.unsafe_store(2 * i * width + c, v)
    dst.unsafe_store(2 * i * width + width + c, side)


def kd_nearest_kernel(near: _F32P, rows: _I32P, ranks: _I32P, dist: _U64P, ids: _I64P, cells: Int64, k: Int64, kk: Int64,
                      n: Int64, upper: UInt64, listed: Int32):
    """One neighbour of the answer a thread: column j of a query is its neighbour of rank j + 1, or of the list's rank j."""
    var u = _gid()
    if u >= Int(cells):
        return
    var i = u // Int(k)
    var at = u - i * Int(k)
    if listed != 0:
        at = Int(ranks.unsafe_load(at)) - 1
    var d = D64_INF
    var row = n
    if at < Int(kk):
        var v = dfrom_f32(near.unsafe_load(i * Int(kk) + at))
        if dlt(v, upper):
            d = v
            row = Int64(rows.unsafe_load(i * Int(kk) + at))
    dist.unsafe_store(u, d)
    ids.unsafe_store(u, row)


def kd_above_kernel(starts: _I32P, rows: _I32P, first: _I32P, counts: _I32P, n: Int64):
    """One point a thread: where its row numbers above itself begin, and how many they are."""
    var i = _gid()
    if i < Int(n):
        var at = kd_first_above(starts, rows, i)
        first.unsafe_store(i, Int32(at))
        counts.unsafe_store(i, starts.unsafe_load(i + 1) - Int32(at))


def kd_pair_kernel(starts: _I32P, rows: _I32P, first: _I32P, places: _I32P, pairs: _I64P, hits: Int64, n: Int64,
                   found: Int64):
    """One (point, row) of the tree's answer a thread: the pair it is, when the row is above the point."""
    var t = _gid()
    if t < Int(hits):
        var i = pair_point(starts, Int(n), t)
        var before = t - Int(first.unsafe_load(i))
        var place = Int(places.unsafe_load(i)) + before
        if before >= 0 and place < Int(found):
            var to = 2 * place
            pairs.unsafe_store(to, Int64(i))
            pairs.unsafe_store(to + 1, Int64(rows.unsafe_load(t)))


def kd_bin_kernel(totals: _I64P, dst: _I64P, m: Int64):
    """One radius a thread: its pairs less those within the radius before it."""
    var j = _gid()
    if j < Int(m):
        dst.unsafe_store(j, totals.unsafe_load(j) - (totals.unsafe_load(j - 1) if j > 0 else Int64(0)))


def kd_radii_kernel(r: _F32P, bounds: _F32P, ranks: _I32P, widest: _F32P, fall: _I32P, m: Int64, squared: Int32):
    """One of the caller's m radii a thread: x_neighbors/pair_weights.mojo `pair_bounds`' word of it, at its place among the
    ascending ones (equal ones in the order given), and `pair_ranks`' rank of it; the radius of the last place at `widest`;
    1 in `fall` where it is not at least the one before it. A thread reads every radius: the caller's are few."""
    var j = _gid()
    if j >= Int(m):
        return
    var mine = _bound(r.unsafe_load(j), squared != 0)
    var place = 0
    var held = 0
    for k in range(Int(m)):  # small-loop(the caller's radii)
        var other = _bound(r.unsafe_load(k), squared != 0)
        if other < mine or (other == mine and k < j):
            place += 1
        if other <= mine:
            held += 1
    bounds.unsafe_store(place, mine)
    ranks.unsafe_store(j, Int32(held - 1))
    if place == Int(m) - 1:
        widest.unsafe_store(0, r.unsafe_load(j) if mine >= Float32(0.0) else Float32(-1.0))
    if j > 0 and not (r.unsafe_load(j) >= r.unsafe_load(j - 1)):
        fall.unsafe_store(0, Int32(1))


@always_inline
def _bound(r: Float32, squared: Bool) -> Float32:
    if not (r >= Float32(0.0)):
        return Float32(-1.0)
    return r * r if squared else r


# ---------------------------------------------------------------- the steps


struct KdRadii(Copyable, Movable):
    """The m radii of a pair count in their order, as hand-off words of the device: `bounds` ascending (float32, in the space
    the distances are compared in), `ranks` (int32) the place of each of the caller's, `widest` the greatest, as given (-1:
    none holds a pair)."""
    var bounds: Int
    var ranks: Int
    var widest: Int

    def __init__(out self):
        self.bounds = 0
        self.ranks = 0
        self.widest = 0


def kd_radii_lent(mut stay: GraphLent, address: Int, m: Int, squared: Bool, binned: Bool) raises -> KdRadii:
    """The order of the m >= 1 float32 radii lent at device `address`, in words `stay` keeps; `binned`: they are the ends of
    bins and refused where they decrease, by one word read back. Waits."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var ctx = sequence_ctx()
        var got = KdRadii()
        got.bounds = stay.place_ids(m)
        got.ranks = stay.place_ids(m)
        got.widest = stay.place_ids(1)
        var given = device_view[DType.float32](ctx, address, m)
        var bounds = handed_words[DType.float32](ctx, got.bounds, m)
        var ranks = handed_words[DType.int32](ctx, got.ranks, m)
        var widest = handed_words[DType.float32](ctx, got.widest, 1)
        var fall = ctx.enqueue_create_buffer[DType.int32](1)
        ctx.enqueue_memset(fall, Int32(0))
        ctx.enqueue_function[kd_radii_kernel](
            given.unsafe_ptr(), bounds.unsafe_ptr(), ranks.unsafe_ptr(), widest.unsafe_ptr(), fall.unsafe_ptr(), Int64(m),
            Int32(1) if squared else Int32(0), grid_dim=_blocks(m), block_dim=CSG_TPB)
        ctx.synchronize()  # the tree reads the words on a context of its own
        if binned and m > 1:
            var found = transfer_download_list[DType.int32](ctx, fall, 1)
            if found[0] != 0:
                kd_bins_refuse()
        _ = given^  # read and written by the launch above
        _ = bounds^
        _ = ranks^
        _ = widest^
        _ = fall^
        return got^


def kd_bins_refuse() raises:
    raise Error("ValueError: mojolearn.spatial.cKDTree.count_neighbors: with cumulative=False the radii are the ends of the "
        + "bins and must not decrease")


def kd_box_refuse(above: Bool, below: Bool) raises:
    """A tree's points outside the periodic box, in SciPy's words and order."""
    if above:
        raise Error("ValueError: Some input data are greater than the size of the periodic box.")
    if below:
        raise Error("ValueError: Negative input data are outside of the periodic box.")


def kd_boxed_lent(mut stay: GraphLent, address: Int, n: Int, d: Int, box: List[Float64], tree: Bool,
                  lent: Bool) raises -> Int:
    """The n >= 1 points at `address` (device memory, `lent`; else the caller's host words, uploaded once), each followed by
    the box's lengths: the hand-off word of 2 n d float32 words that `stay` keeps. A `tree`'s points must lie in the box;
    others are wrapped into it. Waits."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var ctx = sequence_ctx()
        var word = stay.place_ids(2 * n * d)
        var sides = List[Float32](capacity=d)
        for c in range(d):  # small-loop(the coordinates)
            sides.append(Float32(box[c]))
        var d_sides = transfer_upload_list[DType.float32](ctx, sides, d, d)
        var given = lent_words[DType.float32](ctx, address, n * d, lent)
        var faults = ctx.enqueue_create_buffer[DType.int32](2)
        ctx.enqueue_memset(faults, Int32(0))
        var made = handed_words[DType.float32](ctx, word, 2 * n * d)
        ctx.enqueue_function[kd_box_kernel](
            given.unsafe_ptr(), d_sides.unsafe_ptr(), faults.unsafe_ptr(), made.unsafe_ptr(), Int64(n * d), Int32(d),
            Int32(1) if tree else Int32(0), grid_dim=_blocks(n * d), block_dim=CSG_TPB)
        ctx.synchronize()  # the tree reads the rows on a context of its own
        if tree:
            var found = transfer_download_list[DType.int32](ctx, faults, 2)
            kd_box_refuse(found[0] != 0, found[1] != 0)
        _ = given^  # read and written by the launch above
        _ = d_sides^
        _ = faults^
        _ = made^
        return word


def kd_nearest_lent(mut stay: GraphLent, near: Int, rows: Int, nq: Int, k: Int, kk: Int, n: Int, ranks: List[Int],
                    upper: Float64) raises:
    """query's d and i as the next two answers, nq x k each, from the tree's nq x kk float32 distances and int32 row numbers
    in the slots `near` and `rows`. `ranks`: the k ranks asked for, empty for 1 .. k; `upper` 0 or more. Waits."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var ctx = sequence_ctx()
        var cells = nq * k
        var wanted = List[Int32](capacity=max(len(ranks), 1))
        for j in range(len(ranks)):  # small-loop(the ranks asked for)
            wanted.append(Int32(min(ranks[j], kk + 1)))  # (a rank beyond the tree's rows is missing, whatever it is)
        if len(ranks) == 0:
            wanted.append(Int32(0))  # (never read)
        var d_ranks = transfer_upload_list[DType.int32](ctx, wanted, len(wanted), len(wanted))
        var d_near = handed_words[DType.float32](ctx, near, nq * kk)
        var d_rows = handed_words[DType.int32](ctx, rows, nq * kk)
        var dist = stay.answer(MEMBER_F64, cells)
        var ids = stay.answer(MEMBER_I64, cells)
        var to_dist = device_view[DType.uint64](ctx, dist, cells)
        var to_ids = device_view[DType.int64](ctx, ids, cells)
        ctx.enqueue_function[kd_nearest_kernel](
            d_near.unsafe_ptr(), d_rows.unsafe_ptr(), d_ranks.unsafe_ptr(), to_dist.unsafe_ptr(), to_ids.unsafe_ptr(),
            Int64(cells), Int64(k), Int64(kk), Int64(n), dw(upper), Int32(1) if len(ranks) > 0 else Int32(0),
            grid_dim=_blocks(cells), block_dim=CSG_TPB)
        device_answer_end(ctx, dist, cells, MEMBER_F64)  # (waits)
        _ = d_ranks^  # read and written by the launch above
        _ = d_near^
        _ = d_rows^
        _ = to_dist^
        _ = to_ids^


def kd_pairs_lent(mut stay: GraphLent, ask: TreeAsk) raises -> Int:
    """query_pairs' answer as the next answer, from the rows within the radius of each of the tree's own points (`ask`,
    answered): a bisection a point, a scan of the counts, a launch over the tree's (point, row)s. The number of pairs. Waits.

    NO WORD IS READ HERE: the tree's own count, read once to size its answer, sizes this one. A distance here is the same
    word from either point (each coordinate's difference enters by its size alone, in the same order), and a point is at 0
    from itself, so the `ask.pairs` (point, row)s are the n points beside themselves and each pair twice; or there are none,
    the radius being below 0."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var n = ask.nq
        var found = max(ask.pairs - n, 0) // 2
        var dst = stay.answer(MEMBER_I64, 2 * found)
        if found == 0:
            return 0
        var ctx = sequence_ctx()
        var starts = handed_words[DType.int32](ctx, ask.starts, n + 1)
        var rows = handed_words[DType.int32](ctx, ask.ids, ask.pairs)
        var first = ctx.enqueue_create_buffer[DType.int32](n)
        var counts = ctx.enqueue_create_buffer[DType.int32](n)
        ctx.enqueue_function[kd_above_kernel](
            starts.unsafe_ptr(), rows.unsafe_ptr(), first.unsafe_ptr(), counts.unsafe_ptr(), Int64(n), grid_dim=_blocks(n),
            block_dim=CSG_TPB)
        var places = _dev_scan(ctx, counts, n)
        var pairs = device_view[DType.int64](ctx, dst, 2 * found)
        ctx.enqueue_function[kd_pair_kernel](
            starts.unsafe_ptr(), rows.unsafe_ptr(), first.unsafe_ptr(), places.unsafe_ptr(), pairs.unsafe_ptr(),
            Int64(ask.pairs), Int64(n), Int64(found), grid_dim=_blocks(ask.pairs), block_dim=CSG_TPB)
        ctx.synchronize()
        _ = pairs^  # read and written by the launches above
        _ = starts^
        _ = rows^
        _ = first^
        _ = counts^
        _ = places^
        return found


def kd_bins_lent(mut stay: GraphLent, totals: Int, m: Int) raises:
    """count_neighbors' bins as the next answer, from the m int64 totals in the slot `totals`. Waits."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var ctx = sequence_ctx()
        var given = handed_words[DType.int64](ctx, totals, m)
        var bins = device_view[DType.int64](ctx, stay.answer(MEMBER_I64, m), m)
        ctx.enqueue_function[kd_bin_kernel](
            given.unsafe_ptr(), bins.unsafe_ptr(), Int64(m), grid_dim=_blocks(m), block_dim=CSG_TPB)
        ctx.synchronize()
        _ = given^  # read and written by the launch above
        _ = bins^

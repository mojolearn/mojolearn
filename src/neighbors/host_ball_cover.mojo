# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""algorithm='rbc' ON THE CPU COLUMN: a random ball cover, built and searched (lane w1343). Before, that column compared
every row for this word too, and execution_ said so.

THE COVER (`HostBallCover`): about the square root of n rows are the landmarks (neighbors/impl/ball_cover/landmarks.mojo, the
GPU's draw); every row belongs to its nearest one, the first of two as near; a landmark's rows lie side by side by their
distance to it, then by their number; its radius is the last one's distance.

A SEARCH passes over a landmark whose ball lies out of reach, and over the rows of a ball that are too near its landmark, by
the two triangle inequalities of neighbors/impl/ball_cover/common.mojo with their slack (`rbc_landmark_in_reach`,
`rbc_group_limit`), and computes the distances of the others, eight at once, by the statements of the scan
(neighbors/knn_host_predict.mojo `_host_block_tile_kind`, `_rbc_epilogue`), so the answers are the scan's, bit for bit, and
the GPU column's: the prunes let every pair through that the exact comparison could keep. The k nearest go through the
landmarks from the nearest on, and what is out of reach is measured by the k-th distance so far, itself a rounded one: twice
the slack.

CARE: only a call that names 'rbc' comes here; the rows, the landmarks' balls and the queries are split over the host's
cores. No state: a cover lives for one pass; a radius query's two passes share the rows' landmarks, whose distances are most of a
cover's work, through n words that their caller lends both (neighbors/neighbors_entry_table.mojo `cover`). UNSAFE MEMORY OPERATIONS: the tasks' writes through the lists' addresses, each
task its own slots, the lists named after the join."""
from std.builtin.sort import sort
from std.memory import bitcast

from checks.numerics import ftz
from core.host_column import host_items
from core.host_parallel import host_parallelize
from core.host_predict_threads import HostF32Ptr, host_list_ptr, host_predict_chunk, host_predict_task_count_work
from neighbors.impl.ball_cover.common import (
    RBC_FLT_MAX, RBC_INF, rbc_cmp_bound, rbc_group_limit, rbc_landmark_in_reach, rbc_prune_floor, rbc_prune_rel, rbc_true_dist,
)
from neighbors.impl.ball_cover.landmarks import rbc_floyd_sample, rbc_n_landmarks
from neighbors.knn_host_predict import KNN_HOST_W, KnnVF, _host_block_tile_kind, _host_step_kind, _rbc_epilogue, host_pack_index

#: the draw's seed, the GPU cover's
comptime _SEED = UInt64(12345)
comptime _I32 = MutPointer[Int32, MutUntrackedOrigin]
comptime _U64 = MutPointer[UInt64, MutUntrackedOrigin]


@always_inline
def _keyed(distance: Float32, number: Int) -> UInt64:
    """A distance (0 or more) and a number as one word whose order is theirs."""
    return (UInt64(bitcast[DType.uint32](distance)) << 32) | UInt64(number)


@always_inline
def _distance_of(key: UInt64) -> Float32:
    return bitcast[DType.float32](UInt32(key >> 32))


@always_inline
def _number_of(key: UInt64) -> Int:
    return Int(key & UInt64(0xFFFFFFFF))


def _ascending(mut keys: List[UInt64]):
    var count = len(keys)

    def rising(a: UInt64, b: UInt64) {imm count} -> Bool:
        _ = count
        return a < b

    sort(Span(keys), rising)


struct HostBallCover(Movable):
    """The cover of n rows of d numbers (module note)."""
    var n: Int
    var d: Int
    var metric: Int
    var arg: Float32
    var landmarks: Int
    var centres: List[Float32]  # the landmarks, packed as the scan's rows (`host_pack_index`)
    var rows: List[Float32]     # every row, ball after ball, packed likewise
    var starts: List[Int]       # where each ball's rows begin
    var held: List[UInt64]      # each row's distance to its landmark and its number (`_keyed`)

    def __init__(out self, index: List[Float32], n: Int, d: Int, metric: Int, arg: Float32, room: Int = 0, made: Bool = False):
        """`room`: the address of n words of the caller's that take every row's landmark (`_keyed`), or 0; `made`: a cover of the
        same rows has left them there, so they are read and no distance is computed (a radius query's second pass)."""
        var count = rbc_n_landmarks(n)
        var picked = rbc_floyd_sample(n, count, _SEED)
        var centre_rows = List[Float32](capacity=count * d)
        for l in range(count):  # small-loop(the landmarks: about the square root of the rows)
            for f in range(d):
                centre_rows.append(index[Int(picked[l]) * d + f])
        var centres = host_pack_index(host_list_ptr(centre_rows), count, d)
        _ = len(centre_rows)
        # every row's nearest landmark: its distance and its number
        var nearest = List[UInt64](length=0 if room != 0 else n, fill=UInt64(0))
        var np = _U64(unsafe_from_address=room) if room != 0 else rebind[_U64](nearest.unsafe_ptr())
        var xp = host_list_ptr(index)
        var cp = host_list_ptr(centres)
        var tasks = max(1, min(host_predict_task_count_work(n, 3 * n * count * max(d, 1)), n))
        var chunk = host_predict_chunk(n, tasks)

        def _near(c: Int) {imm np, imm xp, imm cp, imm chunk, imm n, imm count, imm d, imm metric, imm arg}:
            var tile = List[Float32](length=KNN_HOST_W, fill=Float32(0.0))
            var row = List[Float32](length=max(d, 1), fill=Float32(0.0))
            for i in range(c * chunk, min((c + 1) * chunk, n)):  # native data loop (one task's rows)
                _flushed(xp, i, d, row)
                var best = _keyed(RBC_INF, 0)
                for block in range((count + KNN_HOST_W - 1) // KNN_HOST_W):  # native data loop (the landmarks)
                    var near = _block(host_list_ptr(row), cp, block, d, metric, arg, host_list_ptr(tile))
                    for lane in range(min(KNN_HOST_W, count - block * KNN_HOST_W)):
                        var key = _keyed(rbc_true_dist(metric, near[lane]), block * KNN_HOST_W + lane)
                        best = key if key < best else best
                np[unsafe_offset=i] = best
            _ = len(row)
            _ = len(tile)

        if not made:
            if tasks == 1:
                _near(0)
            else:
                host_parallelize(_near, tasks)
        var starts = List[Int](length=count + 1, fill=0)
        for i in range(n):  # native data loop (one count a row)
            starts[_number_of(np[unsafe_offset=i]) + 1] += 1
        for l in range(count):  # small-loop(the landmarks)
            starts[l + 1] += starts[l]
        var held = List[UInt64](length=n, fill=UInt64(0))
        var cursor = starts.copy()
        for i in range(n):  # native data loop (one word a row, in the rows' order)
            var l = _number_of(np[unsafe_offset=i])
            held[cursor[l]] = _keyed(_distance_of(np[unsafe_offset=i]), i)
            cursor[l] += 1
        var hp = rebind[_U64](held.unsafe_ptr())

        def _rank(l: Int) {imm hp, imm starts}:
            var ball = List[UInt64](capacity=starts[l + 1] - starts[l])
            for p in range(starts[l], starts[l + 1]):  # native data loop (one ball)
                ball.append(hp[unsafe_offset=p])
            _ascending(ball)
            for p in range(len(ball)):  # native data loop (one ball)
                hp[unsafe_offset=starts[l] + p] = ball[p]

        host_items(_rank, count, 32 * n)
        var ordered = List[Float32](length=n * d, fill=Float32(0.0))
        var op = host_list_ptr(ordered)

        def _lay(p: Int) {imm hp, imm op, imm xp, imm d}:
            var row = _number_of(hp[unsafe_offset=p])
            for f in range(d):  # native data loop (one row)
                op.unsafe_store(p * d + f, xp.unsafe_load(row * d + f))

        host_items(_lay, n, n * d)
        self.n = n
        self.d = d
        self.metric = metric
        self.arg = arg
        self.landmarks = count
        self.rows = host_pack_index(op, n, d)
        self.centres = centres^
        self.starts = starts^
        self.held = held^
        _ = len(ordered)  # (read and written through their addresses above)
        _ = len(nearest)

    def radius(self, l: Int) -> Float32:
        """The distance of a ball's last row; 0 of a ball without rows (of two equal landmarks the first has them all)."""
        return _distance_of(self.held[self.starts[l + 1] - 1]) if self.starts[l + 1] > self.starts[l] else Float32(0.0)


@always_inline
def _block(query: HostF32Ptr, packed: HostF32Ptr, block: Int, d: Int, metric: Int, arg: Float32, tile: HostF32Ptr) -> KnnVF:
    """The comparison-space distances of a query to the eight rows of a block."""
    _host_block_tile_kind(query, 0, 1, packed.unsafe_offset(block * d * KNN_HOST_W), d, _host_step_kind(metric, False), arg, tile)
    return _rbc_epilogue(tile.unsafe_load[width=KNN_HOST_W](0), metric, arg)


def _to_landmarks(cover: HostBallCover, query: HostF32Ptr, tile: HostF32Ptr, mut near: List[Float32]):
    """The comparison-space distances of a query to the landmarks."""
    var centres = host_list_ptr(cover.centres)
    for block in range((cover.landmarks + KNN_HOST_W - 1) // KNN_HOST_W):  # native data loop (the landmarks)
        var each = _block(query, centres, block, cover.d, cover.metric, cover.arg, tile)
        for lane in range(min(KNN_HOST_W, cover.landmarks - block * KNN_HOST_W)):
            near[block * KNN_HOST_W + lane] = each[lane]


@always_inline
def _first_in_reach(cover: HostBallCover, l: Int, current: Float32, limit: Float32) -> Int:
    """The first of ball l's rows that is not too near its landmark: `current`, the query's distance to that landmark, less a
    row's own is at most `limit`. The rows' distances ascend: a bisection."""
    var lo = cover.starts[l]
    var hi = cover.starts[l + 1]
    while lo < hi:  # small-loop(the halvings of one ball)
        var middle = (lo + hi) // 2
        if current - _distance_of(cover.held[middle]) > limit:
            lo = middle + 1
        else:
            hi = middle
    return lo


def _flushed(queries: HostF32Ptr, q: Int, d: Int, mut query: List[Float32]):
    """The query's numbers as the scan reads them."""
    for f in range(d):  # native data loop (one row)
        query[f] = ftz(queries.unsafe_load(q * d + f))


def _radius_row(cover: HostBallCover, query: HostF32Ptr, eps: Float32, bound: Float32, rel: Float32, floor: Float32,
                tile: HostF32Ptr, mut near: List[Float32], mut found: List[UInt64]):
    """The rows within `eps` of a query, as (number, comparison-space distance) words, unordered. `bound`, `rel`, `floor`:
    `rbc_cmp_bound`, `rbc_prune_rel` and `rbc_prune_floor` of the call, the same for every query."""
    found.clear()
    var rows = host_list_ptr(cover.rows)
    _to_landmarks(cover, query, tile, near)
    for l in range(cover.landmarks):  # native data loop (the balls)
        if not rbc_landmark_in_reach(cover.metric, near[l], eps, cover.radius(l), rel, floor):
            continue
        var current = rbc_true_dist(cover.metric, near[l])
        var first = _first_in_reach(cover, l, current, rbc_group_limit(eps, current, rel, floor))
        var end = cover.starts[l + 1]
        if first >= end:
            continue
        for block in range(first // KNN_HOST_W, (end + KNN_HOST_W - 1) // KNN_HOST_W):  # native data loop (one ball's rows)
            var each = _block(query, rows, block, cover.d, cover.metric, cover.arg, tile)
            for p in range(max(first, block * KNN_HOST_W), min(end, (block + 1) * KNN_HOST_W)):
                var distance = each[p - block * KNN_HOST_W]
                if distance <= bound:
                    found.append((UInt64(_number_of(cover.held[p])) << 32) | UInt64(bitcast[DType.uint32](distance)))


def cover_radius_run(cover: HostBallCover, queries: List[Float32], n_queries: Int, eps: Float32, counts: _I32, starts: _I32,
                     ids: _I32, distances: HostF32Ptr, fills: Bool):
    """The rows within `eps` of every query: their counts; with `fills` also their numbers, ascending, and their distances,
    into the slots starts[q] .. starts[q + 1] - 1 of a query (no more than those are written, whatever the count)."""
    var tasks = max(1, min(host_predict_task_count_work(n_queries, n_queries * cover.n * max(cover.d, 1)), n_queries))
    var chunk = host_predict_chunk(n_queries, tasks)
    var qp = host_list_ptr(queries)
    var bound = rbc_cmp_bound(cover.metric, eps)
    var rel = rbc_prune_rel(cover.metric, cover.d)
    var floor = rbc_prune_floor(cover.metric, cover.arg, cover.d)

    def _rows(c: Int) {imm cover, imm qp, imm counts, imm starts, imm ids, imm distances, imm chunk, imm n_queries, imm eps, imm bound, imm rel, imm floor, imm fills}:
        var tile = List[Float32](length=KNN_HOST_W, fill=Float32(0.0))
        var near = List[Float32](length=cover.landmarks, fill=Float32(0.0))
        var query = List[Float32](length=max(cover.d, 1), fill=Float32(0.0))
        var found = List[UInt64]()
        for q in range(c * chunk, min((c + 1) * chunk, n_queries)):  # native data loop (one task's queries)
            _flushed(qp, q, cover.d, query)
            _radius_row(cover, host_list_ptr(query), eps, bound, rel, floor, host_list_ptr(tile), near, found)
            counts[unsafe_offset=q] = Int32(len(found))
            if fills:
                _ascending(found)
                var at = Int(starts[unsafe_offset=q])
                for k in range(min(len(found), Int(starts[unsafe_offset=q + 1]) - at)):  # native data loop (one query's rows)
                    ids[unsafe_offset=at + k] = Int32(Int(found[k] >> 32))
                    var distance = bitcast[DType.float32](UInt32(found[k] & UInt64(0xFFFFFFFF)))
                    distances.unsafe_store(at + k, rbc_true_dist(cover.metric, distance))
        _ = len(query)
        _ = len(tile)

    if tasks == 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)
    _ = len(queries)


def cover_knn_run(cover: HostBallCover, queries: List[Float32], n_queries: Int, k: Int, ids: _I32, distances: HostF32Ptr) -> Int:
    """The k nearest rows of every query, ascending by (distance, number), at q k of `ids` and `distances`; answers how many
    distances to rows were computed (k at most n)."""
    var tasks = max(1, min(host_predict_task_count_work(n_queries, n_queries * cover.n * max(cover.d, 1)), n_queries))
    var chunk = host_predict_chunk(n_queries, tasks)
    var qp = host_list_ptr(queries)
    var computed = List[UInt64](length=tasks, fill=UInt64(0))
    var tp = rebind[_U64](computed.unsafe_ptr())
    var rel = min(Float32(2.0) * rbc_prune_rel(cover.metric, cover.d), RBC_FLT_MAX)  # (finite, as `rbc_prune_rel`'s)
    var floor = Float32(2.0) * rbc_prune_floor(cover.metric, cover.arg, cover.d)

    def _rows(c: Int) {imm cover, imm qp, imm tp, imm ids, imm distances, imm chunk, imm n_queries, imm k, imm rel, imm floor}:
        var tile = List[Float32](length=KNN_HOST_W, fill=Float32(0.0))
        var near = List[Float32](length=cover.landmarks, fill=Float32(0.0))
        var query = List[Float32](length=max(cover.d, 1), fill=Float32(0.0))
        var order = List[UInt64]()
        var best = List[UInt64](length=k, fill=UInt64(0))
        var rows = host_list_ptr(cover.rows)
        var made = 0
        for q in range(c * chunk, min((c + 1) * chunk, n_queries)):  # native data loop (one task's queries)
            _flushed(qp, q, cover.d, query)
            _to_landmarks(cover, host_list_ptr(query), host_list_ptr(tile), near)
            order.clear()
            for l in range(cover.landmarks):  # native data loop (the landmarks)
                order.append(_keyed(near[l], l))
            _ascending(order)
            var filled = 0
            for t in range(len(order)):  # native data loop (the balls, the nearest landmark's first)
                var l = _number_of(order[t])
                var first = cover.starts[l]
                var end = cover.starts[l + 1]
                if filled == k:
                    var reach = rbc_true_dist(cover.metric, _distance_of(best[k - 1]))
                    if not rbc_landmark_in_reach(cover.metric, near[l], reach, cover.radius(l), rel, floor):
                        continue
                    var current = rbc_true_dist(cover.metric, near[l])
                    first = _first_in_reach(cover, l, current, rbc_group_limit(reach, current, rel, floor))
                if first >= end:
                    continue
                for block in range(first // KNN_HOST_W, (end + KNN_HOST_W - 1) // KNN_HOST_W):  # native data loop (one ball's rows)
                    var each = _block(host_list_ptr(query), rows, block, cover.d, cover.metric, cover.arg, host_list_ptr(tile))
                    for p in range(max(first, block * KNN_HOST_W), min(end, (block + 1) * KNN_HOST_W)):
                        var key = _keyed(each[p - block * KNN_HOST_W], _number_of(cover.held[p]))
                        made += 1
                        if filled == k and key >= best[k - 1]:
                            continue
                        var pos = filled if filled < k else k - 1
                        while pos > 0 and key < best[pos - 1]:  # small-loop(the insertion into k)
                            best[pos] = best[pos - 1]
                            pos -= 1
                        best[pos] = key
                        filled += 1 if filled < k else 0
            for t in range(k):  # native data loop (one query's answer)
                ids[unsafe_offset=q * k + t] = Int32(_number_of(best[t]))
                distances.unsafe_store(q * k + t, rbc_true_dist(cover.metric, _distance_of(best[t])))
        tp[unsafe_offset=c] = UInt64(made)
        _ = len(query)
        _ = len(tile)

    if tasks == 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)
    _ = len(queries)
    var total = 0
    for c in range(tasks):  # small-loop(the host tasks)
        total += Int(computed[c])
    return total

# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A k-NN SEARCH WITH ITS FITTED ROWS SPLIT OVER SEVERAL DEVICES, through the neighbors entry's own operations
(neighbors/neighbors_entry_table.mojo NB_OP_ROOM_*, NB_OP_SEARCH_ROOM, NB_OP_ROW_STARTS_JOIN; bodies
neighbors/shard_room_device.mojo and neighbors/parts_merge_device.mojo): every value worked by hand.

THE ROWS, one feature: the ids 0, 1, 2 at 6, 8, 10 and 3, 4, 5 at 0, 2, 4. THE QUERY 5 lies at 1 from the ids 0 and 5, 3
from 1 and 4, 5 from 2 and 3: three ties, and with blocks of two rows ({0, 1}, {2, 3}, {4, 5}) the first two lie between
two blocks. The answer is 0 5 1 4 2 3. THE QUERY 2: 0 from the id 4, 2 from 3 and 5, 4 from 0, 6 from 1, 8 from 2: the
answer is 4 3 5 0 1 2.

  case 0: euclidean, k = 1, 4 and 6, blocks of 2, 4 (the last holds two rows) and 6 rows, the queries in one block and one
          by one: rows and distances, and no word of a block's answer through host memory (`nb_search_room_call`'s
          answer), but the 2 (2 k + 1) words of each block that lies on another AMD GPU than the room, no more and no fewer
          (`_staged_by_hand`).
  case 1: the inner product, the largest first: from 1 the rows 2, 1, 0 at 10, 8, 6.
  case 2: the votes read the merged rows in the room: the mean of the two nearest of 0, 10, 20, 30, 40, 50 is 25 from 5
          (the ids 0 and 5) and 35 from 2 (the ids 4 and 3); of the classes 0 0 1 1 1 0, from 5 the class 0 at 1, from 2
          the class 1 at 1.
  case 3: a query that is not finite sets the status word; a room of no queries, a block outside the room and a vote
          before the merge are refused.
  case 4: the row starts [0, 2, 3] and [0, 1, 1, 4] join to [0, 2, 3, 4, 4, 7].
  case 5: the packed bytes 1, 3 and 15 in blocks of one row, each searched on its own device: 3 has two bits, 1 shares one
          of two, 15 two of four, so from 3 the rows are 1, 0, 2 at 0, 1/2, 1/2.

The blocks lie on the devices of MOJOLEARN_KNN_PARTS_DEVICES (a comma list; default 0), dealt in turn: "0,1" runs the copies
between two GPUs. The cases share the devices' contexts, so they run in order.
Fault arms: neighbors/checks/sabotage/w1139_*.patch make this check fail too.
"""
from std.os import getenv
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases_serial, require
from core.accelerator_target import TARGET_HAS_AMD_GPU
from core.device_plan import device_plan_enter, device_plan_exit
from core.native_descriptor_abi import NativeDescriptorCall
from neighbors.knn_metric_codes import KNN_DIST_INNER_PRODUCT, KNN_DIST_L2_SQRT_EXPANDED
from neighbors.neighbors_entry_table import (
    NbRoomPlace, nb_fp_search_room_call, nb_index_prepare_call, nb_index_release_call, nb_room_classify_call, nb_room_close_call,
    nb_room_merge_call, nb_room_open_call, nb_room_regress_call, nb_row_starts_join_call, nb_search_room_call,
)
from neighbors.fp_words import KNN_DIST_FP_TANIMOTO
from neighbors.ops_entry_device import neighbors_ops_device_v1
from x_neighbors.fp_cells import FP_TANIMOTO

comptime _ROWS = 6
comptime _INF = Float32.MAX  # +inf (Float32.MAX_FINITE is the largest finite one)


def _entry() -> NativeDescriptorCall:
    return neighbors_ops_device_v1


def _devices() raises -> List[Int]:
    var out = List[Int]()
    for part in String(getenv("MOJOLEARN_KNN_PARTS_DEVICES", "0")).split(","):  # driver-loop: over the listed device ids
        out.append(Int(atol(String(part))))
    return out^


def _on(device: Int) raises:
    var one = List[Int](length=1, fill=device)
    device_plan_enter(one)


def _blocks(width: Int) -> Int:
    return (_ROWS + width - 1) // width


def _staged_by_hand(blocks: Int, m: Int, k: Int) raises -> Int:
    """The words of the blocks' answers that pass through host memory: 0, with one exception, a copy between two AMD GPUs
    (core/multi_gpu.mojo `transfer_bytes` stages it through pinned memory): the m x k distances, the m x k rows and the m
    counts of each block that lies on another GPU than the room, the first listed one."""
    var words = 0
    comptime if TARGET_HAS_AMD_GPU:
        var devices = _devices()
        for r in range(blocks):  # driver-loop: over the blocks
            if devices[r % len(devices)] != devices[0]:
                words += m * (2 * k + 1)
    return words


struct Searched(Movable):
    """A room that holds every block's answer (the driver's calls, one after the other)."""
    var room: Int
    var staged: Int
    var status: Int

    def __init__(out self, rows: List[Float32], queries: List[Float32], width: Int, k: Int, step: Int, metric: Int) raises:
        var devices = _devices()
        var m = len(queries)
        self.staged = 0
        self.status = 0
        self.room = 0
        _on(devices[0])
        try:
            self.room = nb_room_open_call(_entry(), _blocks(width), m, k)
        finally:
            device_plan_exit()
        var words = List[Int32](length=3, fill=Int32(0))
        for r in range(_blocks(width)):  # driver-loop: over the blocks
            var lo = r * width
            var count = min(width, _ROWS - lo)
            _on(devices[r % len(devices)])
            try:
                var index = Int(rows.unsafe_ptr()) + 4 * lo
                var handle = nb_index_prepare_call(_entry(), index, 0, count, 1)
                var first = 0
                while first < m:  # driver-loop: over the query blocks
                    var n = min(step, m - first)
                    var staged = nb_search_room_call(
                        _entry(), handle, index, Int(queries.unsafe_ptr()) + 4 * first, Int(words.unsafe_ptr()), count, n,
                        1, min(k, count), 0, metric, 2.0, NbRoomPlace(self.room, r, first, lo))
                    if words[0] != 0:
                        self.status = 1
                    else:
                        self.staged += staged
                    first += n
                nb_index_release_call(_entry(), handle)
            finally:
                device_plan_exit()
        _ = len(words)
        _ = len(rows)
        _ = len(queries)

    def merge(self, metric: Int, distances: Int, ids: Int) raises:
        _on(_devices()[0])
        try:
            nb_room_merge_call(_entry(), self.room, metric, distances, ids)
        finally:
            device_plan_exit()

    def close(self) raises:
        _on(_devices()[0])
        try:
            nb_room_close_call(_entry(), self.room)
        finally:
            device_plan_exit()


def _is(rows: List[Float32], queries: List[Float32], width: Int, k: Int, step: Int, metric: Int, ids: List[Int],
        dist: List[Float32], what: String) raises:
    """The merged answer is `ids` at `dist`: every query's whole order, its first k compared."""
    var each = len(ids) // len(queries)
    var got_d = List[Float32](length=len(queries) * k, fill=Float32(-1.0))
    var got_i = List[Int32](length=len(queries) * k, fill=Int32(-9))
    var found = Searched(rows, queries, width, k, step, metric)
    found.merge(metric, Int(got_d.unsafe_ptr()), Int(got_i.unsafe_ptr()))
    found.close()
    for q in range(len(queries)):
        for j in range(k):
            var at = q * k + j
            require(Int(got_i[at]) == ids[q * each + j] and got_d[at] == dist[q * each + j],
                    what + ": query " + String(q) + ", place " + String(j) + " holds the row " + String(got_i[at]) + " at "
                    + String(got_d[at]) + ", by hand " + String(ids[q * each + j]) + " at " + String(dist[q * each + j]))
    var staged = _staged_by_hand(_blocks(width), len(queries), k)
    require(found.staged == staged, what + ": " + String(found.staged) + " words of the blocks' answers passed through host"
            + " memory, by hand " + String(staged))


def _refused(said: String, words: String, what: String) raises:
    require(words in said, what + " was not refused in its words: '" + said + "'")


def body(unit: Int) raises:
    var rows: List[Float32] = [6.0, 8.0, 10.0, 0.0, 2.0, 4.0]
    var queries: List[Float32] = [5.0, 2.0]
    if unit == 0:
        var ids: List[Int] = [0, 5, 1, 4, 2, 3, 4, 3, 5, 0, 1, 2]
        var dist: List[Float32] = [1.0, 1.0, 3.0, 3.0, 5.0, 5.0, 0.0, 2.0, 2.0, 4.0, 6.0, 8.0]
        var widths: List[Int] = [2, 4, 6]
        var counts: List[Int] = [1, 4, 6]
        for w in range(len(widths)):
            for c in range(len(counts)):
                for step in range(1, 3):
                    _is(rows, queries, widths[w], counts[c], step, KNN_DIST_L2_SQRT_EXPANDED, ids, dist,
                        "k = " + String(counts[c]) + " over blocks of " + String(widths[w]) + " rows, "
                        + String(step) + " queries a block")
    elif unit == 1:
        var one: List[Float32] = [1.0]
        var ids: List[Int] = [2, 1, 0]
        var dist: List[Float32] = [10.0, 8.0, 6.0]
        _is(rows, one, 2, 3, 1, KNN_DIST_INNER_PRODUCT, ids, dist, "the inner product")
    elif unit == 2:
        var y: List[Float32] = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0]
        var mean: List[Float32] = [-1.0, -1.0]
        var codes: List[Int32] = [0, 0, 1, 1, 1, 0]
        var labels: List[Int32] = [-1, -1]
        var proba = List[Float32](length=4, fill=Float32(-1.0))
        var uniq: List[Int32] = [-1, -1]
        var classes: List[Int] = [2]
        var found = Searched(rows, queries, 2, 2, 2, KNN_DIST_L2_SQRT_EXPANDED)
        found.merge(KNN_DIST_L2_SQRT_EXPANDED, 0, 0)
        _on(_devices()[0])
        try:
            nb_room_regress_call(_entry(), found.room, Int(y.unsafe_ptr()), Int(mean.unsafe_ptr()), _ROWS, 1, 0)
            nb_room_classify_call(_entry(), found.room, Int(codes.unsafe_ptr()), Int(labels.unsafe_ptr()),
                                  Int(proba.unsafe_ptr()), Int(uniq.unsafe_ptr()), _ROWS, False, classes, 0)
            nb_room_classify_call(_entry(), found.room, Int(codes.unsafe_ptr()), Int(labels.unsafe_ptr()),
                                  Int(proba.unsafe_ptr()), Int(uniq.unsafe_ptr()), _ROWS, True, classes, 0)
        finally:
            device_plan_exit()
        found.close()
        require(mean[0] == 25.0 and mean[1] == 35.0, "the means are " + String(mean[0]) + " and " + String(mean[1])
                + ", by hand 25 and 35")
        require(labels[0] == 0 and labels[1] == 1, "the classes are not 0 and 1")
        require(proba[0] == 1.0 and proba[1] == 0.0 and proba[2] == 0.0 and proba[3] == 1.0, "the probabilities")
        _ = len(y)
        _ = len(codes)
        _ = len(uniq)
    elif unit == 3:
        var far: List[Float32] = [5.0, _INF]
        var found = Searched(rows, far, 2, 2, 2, KNN_DIST_L2_SQRT_EXPANDED)
        require(found.status == 1, "an infinite query left the status word 0")
        var said = String("")
        var mean: List[Float32] = [0.0, 0.0]
        _on(_devices()[0])
        try:
            nb_room_regress_call(_entry(), found.room, Int(rows.unsafe_ptr()), Int(mean.unsafe_ptr()), _ROWS, 1, 0)
        except problem:
            said = String(problem)
        finally:
            device_plan_exit()
        _refused(said, "where they were merged", "a vote before the merge")
        said = String("")
        _on(_devices()[0])
        try:
            var handle = nb_index_prepare_call(_entry(), Int(rows.unsafe_ptr()), 0, 2, 1)
            try:
                _ = nb_search_room_call(_entry(), handle, Int(rows.unsafe_ptr()), Int(queries.unsafe_ptr()), 0, 2, 2, 1, 2,
                                        0, KNN_DIST_L2_SQRT_EXPANDED, 2.0, NbRoomPlace(found.room, 3, 0, 0))
            except problem:
                said = String(problem)
            nb_index_release_call(_entry(), handle)
        finally:
            device_plan_exit()
        _refused(said, "outside the room", "a fourth block of three")
        found.close()
        said = String("")
        try:
            _ = nb_room_open_call(_entry(), 3, 0, 2)
        except problem:
            said = String(problem)
        _refused(said, "must be positive", "a room of no queries")
        _ = len(mean)
    elif unit == 5:
        var prints: List[UInt8] = [1, 3, 15]
        var query: List[UInt8] = [3]
        var devices = _devices()
        var got_d = List[Float32](length=3, fill=Float32(-1.0))
        var got_i = List[Int32](length=3, fill=Int32(-9))
        var room = 0
        var staged = 0
        _on(devices[0])
        try:
            room = nb_room_open_call(_entry(), 3, 1, 3)
        finally:
            device_plan_exit()
        for r in range(3):  # driver-loop: over the blocks, one row each
            _on(devices[r % len(devices)])
            try:
                staged += nb_fp_search_room_call(_entry(), Int(query.unsafe_ptr()), Int(prints.unsafe_ptr()) + r, 1, 1, 1,
                                                 FP_TANIMOTO, 1, NbRoomPlace(room, r, 0, r))
            finally:
                device_plan_exit()
        _on(devices[0])
        try:
            nb_room_merge_call(_entry(), room, KNN_DIST_FP_TANIMOTO, Int(got_d.unsafe_ptr()), Int(got_i.unsafe_ptr()))
            nb_room_close_call(_entry(), room)
        finally:
            device_plan_exit()
        require(got_i[0] == 1 and got_i[1] == 0 and got_i[2] == 2, "the fingerprints' rows are not 1, 0, 2")
        require(got_d[0] == 0.0 and got_d[1] == 0.5 and got_d[2] == 0.5, "the fingerprints' distances are not 0, 1/2, 1/2")
        # (one candidate a block, in a room three wide: `parts_put` fills the places past it)
        require(staged == _staged_by_hand(3, 1, 3), "the fingerprint blocks staged " + String(staged) + " words")
        _ = len(prints)
        _ = len(query)
    else:
        var raw: List[Int32] = [0, 2, 3, 0, 1, 1, 4]
        var lengths: List[Int64] = [3, 4]
        var joined = List[Int32](length=6, fill=Int32(-1))
        nb_row_starts_join_call(_entry(), Int(raw.unsafe_ptr()), 7, Int(lengths.unsafe_ptr()), 2,
                                Int(joined.unsafe_ptr()), 6)
        var want: List[Int] = [0, 2, 3, 4, 4, 7]
        for i in range(len(want)):
            require(Int(joined[i]) == want[i], "the joined row start " + String(i) + " is " + String(joined[i])
                    + ", by hand " + String(want[i]))
        _ = len(raw)
        _ = len(lengths)
    _ = len(rows)
    _ = len(queries)


def test_knn_parts() raises:
    check_cases_serial("knn_parts_device", 6, body)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AN IVF-FLAT INDEX OVER SEVERAL DEVICES, through the IVF entry's own operations (ivf/ivf_entry_table.mojo IVF_OP_PARTS_*
and IVF_OP_PART_*; bodies ivf/parts_device.mojo): the parts, the room and the merge, every value worked by hand.

THE INDEX, one feature, two lists: list 0 (centroid 2) holds the ids 3, 4, 5 at 0, 2, 4; list 1 (centroid 8) the ids 0, 1,
2 at 6, 8, 10. Stored order 3 4 5 0 1 2, so two parts hold the ids {3, 4, 5} and {0, 1, 2} and three parts {3, 4}, {5, 0}
and {1, 2} (the second cuts across both lists).
THE QUERY 5 lies at squared distance 1 from the ids 5 and 0, 9 from 4 and 1, 25 from 3 and 2: three ties, each between two
parts, and in each the smaller id lies in the LATER part. The answer is 0 5 1 4 2 3. THE QUERY 2: 0 from the id 4, 4 from 3
and 5, 16 from 0, 36 from 1, 64 from 2: the answer is 4 3 5 0 1 2.

  case 0: k = 4, k = 8 (two places past the six rows: +inf, -1) and k = 33 (the route past 32 neighbors), over one, two
          and three parts, from host arrays and from an index that lies on the device: ids, distances and counts, and no
          word of a part's answer through host memory (`ivf_part_search_call`'s answer), but the 2 (2 k + 1) words of each
          part that lies on another AMD GPU than the room, no more and no fewer (`_staged_by_hand`).
  case 1: the euclidean metric: the root of the same distances, taken after the merge.
  case 2: one probe: the query 5 is as far from both centroids (9), so it probes list 0; its candidates are the ids 5, 4, 3,
          all in one part of two: the other part answers none, and the count is 3.
  case 3: what an index in host memory is refused for: a repeated id and one past the rows, offsets that decrease, begin
          below 0 or end past the rows, a list whose ids do not ascend, a centroid and a stored value that are not
          finite; and a query that is not finite.

The parts lie on the devices of MOJOLEARN_IVF_PARTS_DEVICES (a comma list; default 0), dealt in turn: "0,1" runs the copies
between two GPUs. The cases share the devices' contexts, so they run in order.
Fault arms: ivf/checks/sabotage/w1139_*.patch (a part dropped, the tie order turned, the root left out, a cut one row
late) make this check fail too.
"""
from std.os import getenv
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases_serial, require
from core.accelerator_target import TARGET_HAS_AMD_GPU
from core.device_plan import device_plan_enter, device_plan_exit
from core.native_descriptor_abi import NativeDescriptorCall
from ivf.ivf_entry_table import (
    IvfIndexSpans, IvfIndexWords, ivf_index_prepare_call, ivf_index_release_call, ivf_part_prepare_call,
    ivf_part_search_call, ivf_part_start, ivf_parts_admit_call, ivf_parts_merge_call, ivf_parts_room_call,
    ivf_parts_room_free_call,
)
from ivf.ops_entry_device import ivf_ops_device_v1

comptime _ROWS = 6
comptime _INF = Float32.MAX  # +inf (Float32.MAX_FINITE is the largest finite one)


def _entry() -> NativeDescriptorCall:
    return ivf_ops_device_v1


def _devices() raises -> List[Int]:
    var out = List[Int]()
    for part in String(getenv("MOJOLEARN_IVF_PARTS_DEVICES", "0")).split(","):  # driver-loop: over the listed device ids
        out.append(Int(atol(String(part))))
    return out^


struct SmallIndex(Movable):
    """The index of the module note, in host memory."""
    var centers: List[Float32]
    var norms: List[Float32]
    var offsets: List[Int32]
    var indices: List[Int32]
    var data: List[Float32]
    var metric: Int

    def __init__(out self, metric: Int):
        self.centers = [2.0, 8.0]
        self.norms = [4.0, 64.0]
        self.offsets = [0, 3, 6]
        self.indices = [3, 4, 5, 0, 1, 2]
        self.data = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
        self.metric = metric

    def spans(self) -> IvfIndexSpans:
        return IvfIndexSpans(Int(self.centers.unsafe_ptr()), Int(self.norms.unsafe_ptr()), Int(self.offsets.unsafe_ptr()),
                             Int(self.indices.unsafe_ptr()), Int(self.data.unsafe_ptr()))

    def words(self) -> IvfIndexWords:
        return IvfIndexWords(_ROWS, 1, 2, self.metric)


struct Answer(Movable):
    var dist: List[Float32]
    var ids: List[Int32]
    var counts: List[Int32]
    var staged: Int

    def __init__(out self, cells: Int, queries: Int):
        self.dist = List[Float32](length=cells, fill=Float32(-1.0))
        self.ids = List[Int32](length=cells, fill=Int32(-9))
        self.counts = List[Int32](length=queries, fill=Int32(-9))
        self.staged = 0


def _on(device: Int) raises:
    var one = List[Int](length=1, fill=device)
    device_plan_enter(one)


def _staged_by_hand(parts: Int, m: Int, k: Int) raises -> Int:
    """The words of the parts' answers that pass through host memory: 0, with one exception, a copy between two AMD GPUs
    (core/multi_gpu.mojo `transfer_bytes` stages it through pinned memory): the m x k distances, the m x k ids and the m
    counts of each part that lies on another GPU than the room, the first listed one."""
    var words = 0
    comptime if TARGET_HAS_AMD_GPU:
        var devices = _devices()
        for p in range(parts):  # driver-loop: over the parts
            if devices[p % len(devices)] != devices[0]:
                words += m * (2 * k + 1)
    return words


def _parts_search(index: SmallIndex, resident: Bool, parts: Int, queries: List[Float32], k: Int,
                  n_probes: Int) raises -> Answer:
    """The driver's calls (parallel/parallel_devices_kept.mojo `_ivf_shard`, `_ivf_search`), one after the other."""
    var devices = _devices()
    var m = len(queries)
    var found = Answer(m * k, m)
    var source = 0
    if resident:
        source = ivf_index_prepare_call(_entry(), index.spans(), index.words())
    else:
        _on(devices[0])
        try:
            ivf_parts_admit_call(_entry(), index.spans(), index.words())
        finally:
            device_plan_exit()
    var handles = List[Int]()
    var spans = index.spans()
    if resident:
        spans = IvfIndexSpans(0, 0, 0, 0, 0)  # the rows come from the resident index: no address is read
    for p in range(parts):  # driver-loop: over the parts
        _on(devices[p % len(devices)])
        try:
            handles.append(ivf_part_prepare_call(_entry(), source, spans, index.words(), parts, p))
        finally:
            device_plan_exit()
    if resident:
        ivf_index_release_call(_entry(), source)  # the parts hold their own rows
    _on(devices[0])
    var room = 0
    try:
        room = ivf_parts_room_call(_entry(), parts, m, k)
    finally:
        device_plan_exit()
    for p in range(parts):  # driver-loop: over the parts
        var rows = ivf_part_start(p + 1, _ROWS, parts) - ivf_part_start(p, _ROWS, parts)
        _on(devices[p % len(devices)])
        try:
            found.staged += ivf_part_search_call(_entry(), handles[p], room, p, Int(queries.unsafe_ptr()),
                                                 IvfIndexWords(rows, 1, 2, index.metric), n_probes)
            ivf_index_release_call(_entry(), handles[p])
        finally:
            device_plan_exit()
    _on(devices[0])
    try:
        ivf_parts_merge_call(_entry(), room, index.metric, Int(found.dist.unsafe_ptr()), Int(found.ids.unsafe_ptr()),
                             Int(found.counts.unsafe_ptr()))
        ivf_parts_room_free_call(_entry(), room)
    finally:
        device_plan_exit()
    _ = len(queries)
    return found^


def _is(found: Answer, query: Int, k: Int, ids: List[Int32], dist: List[Float32], what: String) raises:
    """Query `query`'s row holds `ids` at `dist`, its first k, then (-1, +inf)."""
    for j in range(k):
        var at = query * k + j
        if j < len(ids):
            require(found.ids[at] == ids[j] and found.dist[at] == dist[j],
                    what + ": place " + String(j) + " holds the id " + String(found.ids[at]) + " at "
                    + String(found.dist[at]) + ", by hand " + String(ids[j]) + " at " + String(dist[j]))
        else:
            require(found.ids[at] == -1 and found.dist[at] == _INF,
                    what + ": place " + String(j) + " past the candidates is not (-1, +inf)")


def _refused(index: SmallIndex, queries: List[Float32], words: String, what: String) raises:
    var said = String("")
    try:
        _ = _parts_search(index, False, 2, queries, 2, 2)
    except problem:
        said = String(problem)
    require(words in said, what + " was not refused in its words: '" + said + "'")


def body(unit: Int) raises:
    var queries: List[Float32] = [5.0, 2.0]
    var ids_a: List[Int32] = [0, 5, 1, 4, 2, 3]
    var ids_b: List[Int32] = [4, 3, 5, 0, 1, 2]
    if unit == 0:
        var index = SmallIndex(0)
        var dist_a: List[Float32] = [1.0, 1.0, 9.0, 9.0, 25.0, 25.0]
        var dist_b: List[Float32] = [0.0, 4.0, 4.0, 16.0, 36.0, 64.0]
        var widths: List[Int] = [4, 8, 33]
        for w in range(len(widths)):
            var k = widths[w]
            for parts in range(1, 4):
                for side in range(2):
                    var what = String("k = ") + String(k) + " over " + String(parts) + " parts" + (
                        " of a resident index" if side == 1 else " of host arrays")
                    var found = _parts_search(index, side == 1, parts, queries, k, 2)
                    _is(found, 0, k, ids_a, dist_a, what + ", the query 5")
                    _is(found, 1, k, ids_b, dist_b, what + ", the query 2")
                    require(found.counts[0] == 6 and found.counts[1] == 6, what + ": the candidate counts")
                    var staged = _staged_by_hand(parts, 2, k)
                    require(found.staged == staged, what + ": " + String(found.staged) + " words of the parts' answers "
                            + "passed through host memory, by hand " + String(staged))
    elif unit == 1:
        var index = SmallIndex(1)
        var dist_a: List[Float32] = [1.0, 1.0, 3.0, 3.0, 5.0, 5.0]
        var dist_b: List[Float32] = [0.0, 2.0, 2.0, 4.0, 6.0, 8.0]
        var found = _parts_search(index, True, 2, queries, 8, 2)
        _is(found, 0, 8, ids_a, dist_a, "euclidean, the query 5")
        _is(found, 1, 8, ids_b, dist_b, "euclidean, the query 2")
    elif unit == 2:
        var index = SmallIndex(0)
        var one: List[Float32] = [5.0]
        var ids: List[Int32] = [5, 4, 3]
        var dist: List[Float32] = [1.0, 9.0, 25.0]
        for k in range(2, 5):
            var found = _parts_search(index, True, 2, one, k, 1)
            _is(found, 0, k, ids, dist, "one probe, k = " + String(k))
            require(found.counts[0] == 3, "one probe: the candidate count")
    else:
        var repeated = SmallIndex(0)
        repeated.indices = [3, 4, 5, 0, 1, 1]
        _refused(repeated, queries, "permutation", "a repeated id")
        var falling = SmallIndex(0)
        falling.offsets = [0, 7, 6]
        _refused(falling, queries, "never decrease", "decreasing offsets")
        var below = SmallIndex(0)
        below.offsets = [-1, 3, 6]
        _refused(below, queries, "must run from 0", "a first offset below 0")
        var past = SmallIndex(0)
        past.offsets = [0, 3, 7]
        _refused(past, queries, "must run from 0 to n_rows = 6", "a last offset past the rows")
        var outside = SmallIndex(0)
        outside.indices = [3, 4, 9, 0, 1, 2]
        _refused(outside, queries, "permutation", "an id past the rows")
        var turned = SmallIndex(0)
        turned.indices = [4, 3, 5, 0, 1, 2]
        _refused(turned, queries, "ascending", "a list out of order")
        var endless = SmallIndex(0)
        endless.data[4] = _INF
        _refused(endless, queries, "index list data value at flat position 4", "a stored infinity")
        var lost = SmallIndex(0)
        lost.centers[1] = _INF
        _refused(lost, queries, "index centers value at flat position 1", "an infinite centroid")
        var far: List[Float32] = [5.0, _INF]
        _refused(SmallIndex(0), far, "is not finite", "an infinite query")


def test_ivf_parts() raises:
    check_cases_serial("ivf_parts_device", 4, body)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

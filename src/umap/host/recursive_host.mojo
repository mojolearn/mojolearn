# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UMAP's init='recursive' on the host: one level's coarsening and one expansion, the statements of
umap/recursive_cells.mojo (the device column: umap/recursive_device.mojo). Rows and parts are split over the cores; the
edges of a part are sorted by the part at their other end, and a sum of integers is the same in any order. No state."""
from std.builtin.sort import sort

from umap.host.output_metric_host import _words_f, _words_k, _words_u
from umap.recursive_cells import (
    REC_NONE, REC_ROUNDS, REC_UNION, rec_joined, rec_ratio, rec_seed, rec_transition, rec_units, rec_weight,
)
from umap.sparse_graph_cells import SparseFuzzySimplicialGraph, UG_I32P
from umap.spectral_components_math import (
    SC_SPAN_NONE, sc_boxed, sc_high, sc_high_word, sc_low, sc_low_word, sc_noised, sc_seed_hi, sc_seed_lo,
)
from x_ann.host.ann_host_cells import ann_span, ann_task_count, ann_tasks

#: scalar operations of one drawn cell, for the tasks' grain (umap/host/spectral_post_pass_host.mojo's)
comptime _DRAW_WORK = 100


@always_inline
def _words_i(mut x: List[Int32]) -> UG_I32P:
    """A list's storage as the cells' int32 pointer. The caller names the list after the pass that reads it."""
    return rebind[UG_I32P](x.unsafe_ptr())


struct HostRecLevel(Copyable, Movable):
    """A level that was made: its graph under the layout weights (no rows: not made), the sums, the part of each row
    below."""
    var graph: SparseFuzzySimplicialGraph
    var sums: List[Float32]
    var part: List[Int32]

    def __init__(out self):
        self.graph = SparseFuzzySimplicialGraph(
            0, 0, List[Float32](), List[Float32](), List[Int](), List[UInt32](), List[Float32](), List[Int](),
            List[UInt32](), List[Float32](),
        )
        self.sums = List[Float32]()
        self.part = List[Int32]()


def host_rec_parts(offsets: List[Int], indices: List[UInt32], values: List[Float32], n: Int, level: Int, ratio: Int,
                   seed: UInt64, mut part: List[Int32]) -> Int:
    """The part of every row, numbered in the order of the rows the parts began with; how many there are."""
    var narrow = List[Int32](capacity=n + 1)
    for row in range(n + 1):  # native data loop (one integer copy)
        narrow.append(Int32(offsets[row]))
    var off = _words_i(narrow)
    var col = _words_u(indices)
    var val = _words_f(values)
    var label = List[UInt32](length=n, fill=REC_NONE)
    var after = List[UInt32](length=n, fill=REC_NONE)
    var seed_lo = sc_seed_lo(seed)
    var seed_hi = sc_seed_hi(seed)
    for row in range(n):  # native data loop (one integer hash a row)
        if rec_seed(row, level, ratio, seed_lo, seed_hi):
            label[row] = UInt32(row)
    var tasks = ann_task_count(n, 4 * (1 + len(indices) // max(n, 1)))
    var moved = List[Int32](length=tasks, fill=Int32(0))
    var mp = _words_i(moved)
    for _ in range(REC_ROUNDS):
        var before = _words_u(label)
        var now = _words_u(after)

        def joined(t: Int) {imm}:
            var span = ann_span(t, tasks, n)
            var any = Int32(0)
            for row in range(span[0], span[1]):  # this task's rows
                var got = rec_joined(off, col, val, before, row)
                now.unsafe_store(row, got)
                if got != before.unsafe_load(row):
                    any = Int32(1)
            mp.unsafe_store(t, any)

        ann_tasks(joined, tasks)
        swap(label, after)
        var any = Int32(0)
        for t in range(tasks):  # small-loop(a word a task)
            any = max(any, moved[t])
        if any == Int32(0):
            break
    _ = len(narrow)  # read through their addresses above
    _ = len(after)
    part = List[Int32](length=n, fill=Int32(0))
    var parts = 0
    for row in range(n):  # native data loop (the numbering's running count)
        if label[row] == REC_NONE:
            label[row] = UInt32(row)
        if label[row] == UInt32(row):
            part[row] = Int32(parts)
            parts += 1
    for row in range(n):  # native data loop (one read a row: a part's first row holds its number already)
        part[row] = part[Int(label[row])]
    return parts


def host_rec_contract(offsets: List[Int], indices: List[UInt32], values: List[Float32], n: Int, var part: List[Int32],
                      parts: Int, union: Bool, n_neighbors: Int) -> HostRecLevel:
    """The graph over the parts; no rows when no edge is left between two of them."""
    var greatest = Float32(0.0)
    for e in range(len(values)):  # native data loop (one compare an edge)
        greatest = max(greatest, values[e])
    # the rows of each part in order, and where its edges' slots begin
    var first = List[Int32](length=parts + 1, fill=Int32(0))
    var slots = List[Int](length=parts + 1, fill=0)
    for row in range(n):  # native data loop (two integer counts a row)
        first[Int(part[row]) + 1] += Int32(1)
        slots[Int(part[row]) + 1] += offsets[row + 1] - offsets[row]
    for p in range(parts):  # native data loop (their running sums)
        first[p + 1] += first[p]
        slots[p + 1] += slots[p]
    var rows = List[Int32](length=n, fill=Int32(0))
    var next = first.copy()
    for row in range(n):  # native data loop (one store a row)
        var p = Int(part[row])
        rows[Int(next[p])] = Int32(row)
        next[p] += Int32(1)
    var room = max(len(indices), 1)
    var to = List[UInt32](length=room, fill=UInt32(0))
    var units = List[UInt64](length=room, fill=UInt64(0))
    var count = List[Int32](length=parts, fill=Int32(0))
    var strength = List[Float32](length=parts, fill=Float32(0.0))
    var tp = _words_u(to)
    var up = _words_k(units)
    var cp = _words_i(count)
    var sp = _words_f(strength)
    var tasks = ann_task_count(parts, 40 * (1 + len(indices) // max(parts, 1)))

    def contracted(t: Int) {imm}:
        var span = ann_span(t, tasks, parts)
        var keys = List[UInt64]()
        for a in range(span[0], span[1]):  # this task's parts
            keys.clear()
            for r in range(Int(first[a]), Int(first[a + 1])):
                var row = Int(rows[r])
                for e in range(offsets[row], offsets[row + 1]):
                    var there = Int(part[Int(indices[e])])
                    if there != a and rec_units(values[e], greatest) != UInt64(0):
                        keys.append((UInt64(there) << UInt64(32)) | UInt64(e))
            sort(keys)
            var at = slots[a]
            var made = 0
            var whole = UInt64(0)
            for k in range(len(keys)):
                var there = UInt32(keys[k] >> UInt64(32))
                var unit = rec_units(values[Int(keys[k] & UInt64(0xFFFFFFFF))], greatest)
                if made == 0 or tp.unsafe_load(at + made - 1) != there:
                    tp.unsafe_store(at + made, there)
                    up.unsafe_store(at + made, UInt64(0))
                    made += 1
                up.unsafe_store(at + made - 1, up.unsafe_load(at + made - 1) + unit)
                whole += unit
            cp.unsafe_store(a, Int32(made))
            sp.unsafe_store(a, rec_weight(whole))

    ann_tasks(contracted, tasks)
    var level = HostRecLevel()
    var off = List[Int](capacity=parts + 1)
    off.append(0)
    for a in range(parts):  # native data loop (the offsets' running sum)
        off.append(off[a] + Int(count[a]))
    var cells = off[parts]
    if cells == 0:
        return level^
    var col = List[UInt32](length=cells, fill=UInt32(0))
    var sums = List[Float32](length=cells, fill=Float32(0.0))
    var layout = List[Float32](length=cells, fill=Float32(0.0))
    var colp = _words_u(col)
    var sump = _words_f(sums)
    var layp = _words_f(layout)

    def weighed(t: Int) {imm}:
        var span = ann_span(t, tasks, parts)
        for a in range(span[0], span[1]):  # this task's parts
            for k in range(off[a + 1] - off[a]):
                var there = tp.unsafe_load(slots[a] + k)
                var between = rec_weight(up.unsafe_load(slots[a] + k))
                var e = off[a] + k
                colp.unsafe_store(e, there)
                sump.unsafe_store(e, between)
                layp.unsafe_store(e, between if union else rec_transition(between, sp.unsafe_load(a),
                                                                         sp.unsafe_load(Int(there))))

    ann_tasks(weighed, tasks)
    _ = len(to)  # read and written through their addresses above
    _ = len(units)
    _ = len(count)
    _ = len(strength)
    level.graph = SparseFuzzySimplicialGraph(
        parts, min(n_neighbors, parts), List[Float32](), List[Float32](), List[Int](), List[UInt32](), List[Float32](),
        off^, col^, layout^,
    )
    level.sums = sums^
    level.part = part^
    return level^


def host_rec_coarsen(offsets: List[Int], indices: List[UInt32], values: List[Float32], n: Int, level: Int, word: Int,
                     seed: UInt64, least: Int, n_neighbors: Int) -> HostRecLevel:
    """The level above the n rows (`rec_coarsen_device`): no rows when it has under `least`, no edge, or n."""
    var part = List[Int32]()
    if len(indices) < 1:
        return HostRecLevel()
    var parts = host_rec_parts(offsets, indices, values, n, level, rec_ratio(word), seed, part)
    if parts < least or parts >= n:
        return HostRecLevel()
    return host_rec_contract(offsets, indices, values, n, part^, parts, (word & REC_UNION) != 0, n_neighbors)


def host_rec_expand(coarse: List[Float32], part: List[Int32], n: Int, width: Int, seed: UInt64) -> List[Float32]:
    """The start of the n rows below from their parts' places, row by row, each component in [0, 10]."""
    var place = List[Float32](length=n * width, fill=Float32(0.0))
    var seed_lo = sc_seed_lo(seed)
    var tasks = ann_task_count(n, width * _DRAW_WORK)
    var words = List[Int32](length=2 * width * tasks, fill=SC_SPAN_NONE)
    var pp = _words_f(place)
    var wp = _words_i(words)

    def placed(t: Int) {imm}:
        var span = ann_span(t, tasks, n)
        for c in range(width):
            var low = SC_SPAN_NONE
            var high = SC_SPAN_NONE
            for row in range(span[0], span[1]):  # this task's rows
                var i = row * width + c
                var v = sc_noised(coarse[Int(part[row]) * width + c], Float32(1.0), i, seed_lo)
                pp.unsafe_store(i, v)
                low = max(low, sc_low_word(v))
                high = max(high, sc_high_word(v))
            wp.unsafe_store(2 * (t * width + c), low)
            wp.unsafe_store(2 * (t * width + c) + 1, high)

    ann_tasks(placed, tasks)
    for t in range(1, tasks):  # small-loop(two words a task and column)
        for c in range(2 * width):
            words[c] = max(words[c], words[2 * t * width + c])

    def boxed(t: Int) {imm}:
        var span = ann_span(t, tasks, n)
        for c in range(width):
            var low = sc_low(wp.unsafe_load(2 * c))
            var high = sc_high(wp.unsafe_load(2 * c + 1))
            for row in range(span[0], span[1]):  # this task's rows
                pp.unsafe_store(row * width + c, sc_boxed(pp.unsafe_load(row * width + c), low, high))

    ann_tasks(boxed, tasks)
    _ = len(words)  # read and written through their addresses above
    return place^

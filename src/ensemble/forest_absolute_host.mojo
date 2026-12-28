# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ABSOLUTE-ERROR TREES ON THE CPU COLUMN (criterion='absolute_error'): the units of every stage of the search
(ensemble/forest_absolute_body.mojo: the same functions a device thread runs) split across the host's cores, between
the per-level decisions of forest_absolute_plan.mojo. The stages and their order are the device column's
(forest_absolute_device.mojo); the words are integers, so the two columns hold the same trees.

PARALLEL: a stage's units (a leaf block, a super block, a column slot, a bin, a node) are independent and go to
`host_parallelize` with the task count from the units' work; the initial arrangement sorts a (tree, output) a task
and the partition moves a (split node, output) a task. A stage is never a serial pass over a node's rows except the
partition of one node (its rows go to two cursors in order: a stable partition is a chain by nature; the nodes and
outputs run side by side).

One unsafe line: `abs_list_words`, the one place a host list becomes the words the cells read."""
from std.memory import bitcast
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.step_words import StepWords
from ensemble.forest_absolute_body import (
    AI, AL, AF, AB, AbsView, ABS_ITEM, ABS_BEST, ABS_CELL, ABS_PNODE, ABS_MODE_CAND, ABS_MODE_SELF, ABS_MODE_WINNER,
    P_START, P_COUNT, P_LEFT, P_COL, P_BIN, P_THR, abs_code, abs_detail, abs_key, abs_magnitude, abs_merge_item,
    abs_quant_row, abs_unit_bin, abs_unit_col, abs_unit_draw, abs_unit_fill, abs_unit_minmax, abs_unit_node,
    abs_unit_super,
)
from ensemble.forest_absolute_plan import AbsForest, AbsGrower, AbsParams, abs_scales


@always_inline
def abs_list_words[D: DType](mut held: List[Scalar[D]]) -> StepWords[D]:
    """A host list as the words a cell reads. The caller holds the list past the split that reads through it."""
    return StepWords[D](MutPointer[Scalar[D], MutUntrackedOrigin](unsafe_from_address=Int(held.unsafe_ptr())))


def _largest(values: AF, n: Int, mut negative: List[Int32]) -> Int32:
    """The largest magnitude's bit pattern of n float32 values (ranges across the host's cores, then their largest);
    `negative[0]` becomes 1 when a value below zero is among them."""
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)
    var best = List[Int32](length=2 * max(tasks, 1), fill=Int32(0))
    var bp = abs_list_words[DType.int32](best)

    def scan(task: Int) {imm values, imm bp, imm chunk, imm n}:
        var top = Int32(0)
        var below = Int32(0)
        for i in range(task * chunk, min((task + 1) * chunk, n)):  # native data loop (one task's values)
            var value = values.load(i)
            top = max(top, abs_magnitude(value))
            if value < Float32(0):
                below = Int32(1)
        bp.store(2 * task, top)
        bp.store(2 * task + 1, below)

    host_parallelize(scan, tasks, n)
    var top = Int32(0)
    for t in range(tasks):  # small-loop(the tasks)
        top = max(top, best[2 * t])
        if best[2 * t + 1] != Int32(0):
            negative[0] = Int32(1)
    return top


struct AbsHostFit(Movable):
    """One absolute-error fit on the host: the fit's arrays, a group's arrangement and the round's scratch."""

    var grower: AbsGrower
    var slots: Int
    var flipped: Bool
    var order_a: List[Int32]
    var order_b: List[Int32]
    var drawn: List[Int32]
    var yq: List[Int32]
    var wq: List[Int32]
    var codes: List[UInt8]
    var x: List[Float32]
    var nbins: List[Int32]
    var plan: List[Int32]
    var cells: List[Int64]
    var thr: List[Float32]
    var mm: List[Float32]
    var cand: List[Int64]
    var colbest: List[Int64]
    var best: List[Int64]

    def __init__(out self, var params: AbsParams, y: AF, w: AF, var codes: List[UInt8], var x: List[Float32],
                 var nbins: List[Int32], var quantiles: List[Float32], q_stride: Int, var cst: List[Int32]) raises:
        """`y` the fit's rows x n_out float32 targets, `w` its rows float32 weights (read only when they enter the
        criterion); `codes` (columns x rows bins, column-major) for the binned splitter or `x` (column-major) for the
        drawn-threshold one, the other a one-word list. The fixed point is chosen and every row quantized here, once."""
        var n_rows = params.n_rows
        var n_out = params.n_out
        var weighted = params.weighted
        var negative = List[Int32](length=1, fill=Int32(0))
        var y_bits = _largest(y, n_rows * n_out, negative)
        negative[0] = Int32(0)
        var w_bits = _largest(w, n_rows, negative) if weighted else Int32(0)
        if negative[0] != Int32(0):
            raise Error("sample weights must be finite and nonnegative")
        var scales = abs_scales(y_bits, w_bits, weighted, params.sampled, n_out)
        var yq_held = List[Int32](length=max(n_rows * n_out, 1), fill=Int32(0))
        var wq_held = List[Int32](length=max(n_rows, 1) if weighted else 1, fill=Int32(0))
        var yq = abs_list_words[DType.int32](yq_held)
        var wq = abs_list_words[DType.int32](wq_held)
        var tasks = host_predict_task_count_work(n_rows, 8 * n_rows * n_out)
        var chunk = host_predict_chunk(n_rows, tasks)
        var y_top = scales.y_top
        var y_frac = scales.y_frac
        var w_top = scales.w_top
        var w_frac = scales.w_frac

        def quantize(task: Int) {imm y, imm w, imm yq, imm wq, imm chunk, imm n_rows, imm n_out, imm y_top, imm y_frac,
                                 imm w_top, imm w_frac, imm weighted}:
            for row in range(task * chunk, min((task + 1) * chunk, n_rows)):  # native data loop (one task's rows)
                abs_quant_row(row, n_out, y, w, yq, wq, n_rows, y_top, y_frac, w_top, w_frac, weighted)

        host_parallelize(quantize, tasks, 8 * n_rows * n_out)
        self.yq = yq_held^  # moved after the split wrote through their words
        self.wq = wq_held^
        self.grower = AbsGrower(params^, scales, cst^, quantiles^, q_stride, y)
        self.slots = 1
        self.flipped = False
        self.order_a = List[Int32]()
        self.order_b = List[Int32]()
        self.drawn = List[Int32]()
        self.codes = codes^
        self.x = x^
        self.nbins = nbins^
        self.plan = List[Int32]()
        self.cells = List[Int64](length=1, fill=Int64(0))
        self.thr = List[Float32](length=1, fill=Float32(0))
        self.mm = List[Float32](length=1, fill=Float32(0))
        self.cand = List[Int64](length=1, fill=Int64(0))
        self.colbest = List[Int64](length=1, fill=Int64(0))
        self.best = List[Int64](length=1, fill=Int64(0))

    def group_trees(self) -> Int:
        return self.grower.group_trees()

    def begin_group(mut self, first_tree: Int, trees: Int):
        """A group of `trees` trees from the fit's tree `first_tree`: its arrangement's storage and its roots."""
        var n_out = self.grower.params.n_out
        self.slots = trees * self.grower.params.sampled
        self.order_a = List[Int32](length=max(self.slots * n_out, 1), fill=Int32(0))
        self.order_b = List[Int32](length=max(self.slots * n_out, 1), fill=Int32(0))
        self.drawn = List[Int32](length=max(self.slots, 1), fill=Int32(0))
        self.flipped = False
        self.plan = self.grower.plan_words(self.slots)
        self.grower.begin_group(first_tree, trees)

    def take_rows(mut self, tree: Int, rows: List[Int32]) raises:
        """The rows tree `tree` of the group is grown on (its draw; `sampled` of them)."""
        var sampled = self.grower.params.sampled
        if len(rows) != sampled:
            raise Error("RuntimeError: mojolearn core: an absolute-error tree drew " + String(len(rows)) + " rows for "
                + String(sampled))
        for i in range(sampled):  # native data loop (a copy of the tree's draw)
            self.drawn[tree * sampled + i] = rows[i]

    def _view(mut self) -> AbsView:
        """The words of the level's stages (after the grower planned its tables)."""
        var order = abs_list_words[DType.int32](self.order_a)
        if self.flipped:
            order = abs_list_words[DType.int32](self.order_b)
        var p = self.grower.params.copy()
        return AbsView(
            order=order, yq=abs_list_words[DType.int32](self.yq), wq=abs_list_words[DType.int32](self.wq),
            codes=abs_list_words[DType.uint8](self.codes), x=abs_list_words[DType.float32](self.x), yv=self.grower.yv,
            nbins=abs_list_words[DType.int32](self.nbins), nodes=abs_list_words[DType.int32](self.grower.nodes),
            bounds=abs_list_words[DType.float32](self.grower.bounds),
            node_cols=abs_list_words[DType.int32](self.grower.node_cols),
            items=abs_list_words[DType.int32](self.grower.items), cells=abs_list_words[DType.int64](self.cells),
            thr=abs_list_words[DType.float32](self.thr), best=abs_list_words[DType.int64](self.best),
            cst=abs_list_words[DType.int32](self.grower.cst), n_rows=p.n_rows, slots=self.slots, n_out=p.n_out,
            bmax=p.bmax, min_leaf=p.min_leaf, weighted=p.weighted, random=p.random, all_cols=self.grower.all_cols,
            mono=self.grower.mono)

    def _arrange(mut self):
        """Each tree's draw in ascending target order, an output at a time: a stable radix sort of (target key, row)
        a (tree, output), four passes of eight bits, ties in the draw's order (the device's stable sort's order)."""
        var sampled = self.grower.params.sampled
        var n_out = self.grower.params.n_out
        var trees = self.slots // max(sampled, 1)
        var slots = self.slots
        var drawn = abs_list_words[DType.int32](self.drawn)
        var order = abs_list_words[DType.int32](self.order_a)
        var yv = self.grower.yv

        def sort_one(unit: Int) {imm sampled, imm n_out, imm slots, imm drawn, imm order, imm yv}:
            var t = unit // n_out
            var o = unit % n_out
            var keys = List[UInt32](length=sampled, fill=UInt32(0))
            var rows = List[Int32](length=sampled, fill=Int32(0))
            var keys2 = List[UInt32](length=sampled, fill=UInt32(0))
            var rows2 = List[Int32](length=sampled, fill=Int32(0))
            for p in range(sampled):  # native data loop (the tree's rows)
                rows[p] = drawn.load(t * sampled + p)
                keys[p] = abs_key(bitcast[DType.uint32](yv.load(Int(rows[p]) * n_out + o)))
            for digit in range(4):  # small-loop(the key's four bytes)
                var shift = UInt32(8 * digit)
                var counts = List[Int](length=257, fill=0)
                for p in range(sampled):  # native data loop (count a byte)
                    counts[Int((keys[p] >> shift) & UInt32(255)) + 1] += 1
                for b in range(256):  # small-loop(the byte's values)
                    counts[b + 1] += counts[b]
                for p in range(sampled):  # native data loop (place in order: stable)
                    var at = Int((keys[p] >> shift) & UInt32(255))
                    keys2[counts[at]] = keys[p]
                    rows2[counts[at]] = rows[p]
                    counts[at] += 1
                for p in range(sampled):  # native data loop (back for the next byte)
                    keys[p] = keys2[p]
                    rows[p] = rows2[p]
            for p in range(sampled):  # native data loop (the tree's run)
                order.store(o * slots + t * sampled + p, rows[p])

        host_parallelize(sort_one, trees * n_out, 16 * slots * n_out)
        self.flipped = False

    def _fill(mut self, v: AbsView):
        """The round's cells: the leaf blocks, then the super blocks, then the nodes (a stage's units side by side)."""
        var n_items = self.grower.n_items()
        var u1 = self.grower.u1
        var u2 = self.grower.u2
        var u3 = self.grower.u3
        if u1 == 0:
            return
        var t1 = host_predict_task_count_work(u1, 64 * u1)
        var c1 = host_predict_chunk(u1, t1)

        def blocks(task: Int) {imm v, imm n_items, imm c1, imm u1}:
            for u in range(task * c1, min((task + 1) * c1, u1)):  # native data loop (one task's leaf blocks)
                abs_unit_fill(v, n_items, u)

        host_parallelize(blocks, t1, 64 * u1)
        var t2 = host_predict_task_count_work(u2, 64 * u2)
        var c2 = host_predict_chunk(u2, t2)

        def supers(task: Int) {imm v, imm n_items, imm c2, imm u2}:
            for u in range(task * c2, min((task + 1) * c2, u2)):  # native data loop (one task's super blocks)
                abs_unit_super(v, n_items, u)

        host_parallelize(supers, t2, 64 * u2)
        var t3 = host_predict_task_count_work(u3, 64 * u3)
        var c3 = host_predict_chunk(u3, t3)

        def nodes(task: Int) {imm v, imm n_items, imm c3, imm u3}:
            for u in range(task * c3, min((task + 1) * c3, u3)):  # native data loop (one task's column slots)
                abs_unit_node(v, n_items, u)

        host_parallelize(nodes, t3, 64 * u3)

    def _details(mut self, mode: Int):
        """The pending nodes' detail words (of their chosen splits, or of the nodes themselves), a round at a time."""
        var pending = len(self.grower.pending)
        self.grower.det = List[Int64](length=max(pending * self.grower.detail_width(), 1), fill=Int64(0))
        self.grower.start_items()
        while self.grower.plan_items(mode):  # driver-loop: over the launch rounds
            self.cells = List[Int64](length=max(self.grower.round_cells, 1) * ABS_CELL, fill=Int64(0))
            var v = self._view()
            self._fill(v)
            var n_items = self.grower.n_items()
            var det = abs_list_words[DType.int64](self.grower.det)
            var tasks = host_predict_task_count_work(n_items, 256 * n_items)
            var chunk = host_predict_chunk(n_items, tasks)

            def detail(task: Int) {imm v, imm det, imm chunk, imm n_items}:
                for i in range(task * chunk, min((task + 1) * chunk, n_items)):  # native data loop (one task's items)
                    abs_detail(v, i, det)

            host_parallelize(detail, tasks, 256 * n_items)

    def _candidates(mut self):
        """The pending nodes' best splits among their round's columns into `best`, a round of items at a time."""
        var pending = len(self.grower.pending)
        self.best = List[Int64](length=max(pending, 1) * ABS_BEST, fill=Int64(0))
        for f in range(pending):  # driver-loop: over the level's nodes (no split yet)
            self.best[f * ABS_BEST] = Int64(-1)
        var random = self.grower.params.random
        var bmax = self.grower.params.bmax
        self.grower.start_items()
        while self.grower.plan_items(ABS_MODE_CAND):  # driver-loop: over the launch rounds
            var n_items = self.grower.n_items()
            var u1 = self.grower.u1
            var u3 = self.grower.u3
            var u4 = self.grower.u4
            self.cells = List[Int64](length=max(self.grower.round_cells, 1) * ABS_CELL, fill=Int64(0))
            self.thr = List[Float32](length=max(u3, 1), fill=Float32(0))
            self.mm = List[Float32](length=max(2 * u1, 1) if random else 1, fill=Float32(0))
            self.cand = List[Int64](length=max(u4 * bmax, 1), fill=Int64(0))
            self.colbest = List[Int64](length=max(2 * u3, 1), fill=Int64(0))
            var v = self._view()
            var mm = abs_list_words[DType.float32](self.mm)
            var cand = abs_list_words[DType.int64](self.cand)
            var colbest = abs_list_words[DType.int64](self.colbest)
            var t3 = host_predict_task_count_work(u3, 256 * u3)
            var c3 = host_predict_chunk(u3, t3)
            if random:
                if u1 > 0:
                    var t1 = host_predict_task_count_work(u1, 64 * u1)
                    var c1 = host_predict_chunk(u1, t1)

                    def ranges(task: Int) {imm v, imm mm, imm n_items, imm c1, imm u1}:
                        for u in range(task * c1, min((task + 1) * c1, u1)):  # native data loop (leaf blocks)
                            abs_unit_minmax(v, n_items, u, mm)

                    host_parallelize(ranges, t1, 64 * u1)

                def draws(task: Int) {imm v, imm mm, imm n_items, imm c3, imm u3}:
                    for u in range(task * c3, min((task + 1) * c3, u3)):  # native data loop (column slots)
                        abs_unit_draw(v, n_items, u, mm)

                host_parallelize(draws, t3, 256 * u3)
            self._fill(v)
            var bins = u4 * bmax
            if bins > 0:
                var tb = host_predict_task_count_work(bins, 256 * bins)
                var cb = host_predict_chunk(bins, tb)

                def scores(task: Int) {imm v, imm cand, imm n_items, imm cb, imm bins}:
                    for u in range(task * cb, min((task + 1) * cb, bins)):  # native data loop (one task's bins)
                        abs_unit_bin(v, n_items, u, cand)

                host_parallelize(scores, tb, 256 * bins)

            def columns(task: Int) {imm v, imm cand, imm colbest, imm n_items, imm c3, imm u3}:
                for u in range(task * c3, min((task + 1) * c3, u3)):  # native data loop (one task's column slots)
                    abs_unit_col(v, n_items, u, cand, colbest)

            host_parallelize(columns, t3, 256 * u3)
            var ti = host_predict_task_count_work(n_items, 16 * u3)
            var ci = host_predict_chunk(n_items, ti)

            def merge(task: Int) {imm v, imm colbest, imm ci, imm n_items}:
                for i in range(task * ci, min((task + 1) * ci, n_items)):  # native data loop (one task's items)
                    abs_merge_item(v, i, colbest)

            host_parallelize(merge, ti, 16 * u3)

    def _partition(mut self):
        """The level's split nodes' rows to their children's runs in the other copy of the arrangement, both sides in
        their old order; a (node, output) a task."""
        var v = self._view()
        var n_out = self.grower.params.n_out
        var count = self.grower.n_pnodes()
        var slots = self.slots
        var pnodes = abs_list_words[DType.int32](self.grower.pnodes)
        var dst = abs_list_words[DType.int32](self.order_b)
        if self.flipped:
            dst = abs_list_words[DType.int32](self.order_a)

        def move(unit: Int) {imm v, imm pnodes, imm dst, imm n_out, imm slots}:
            var at = (unit // n_out) * ABS_PNODE
            var o = unit % n_out
            var start = Int(pnodes.load(at + P_START))
            var col = Int(pnodes.load(at + P_COL))
            var bin = Int(pnodes.load(at + P_BIN))
            var thr = bitcast[DType.float32](pnodes.load(at + P_THR))
            var left = start
            var right = start + Int(pnodes.load(at + P_LEFT))
            for p in range(Int(pnodes.load(at + P_COUNT))):  # native data loop (the node's rows, in order)
                var row = v.order.load(o * slots + start + p)
                if abs_code(v, Int(row), col, ABS_MODE_CAND, thr) <= bin:
                    dst.store(o * slots + left, row)
                    left += 1
                else:
                    dst.store(o * slots + right, row)
                    right += 1

        host_parallelize(move, count * n_out, 8 * slots * n_out)
        self.flipped = not self.flipped

    def grow_group(mut self):
        """The group's trees grown level by level (the sequence the device column runs): arrange, the roots' own
        words, then a level: search, decide, search again where a node examines further columns, partition."""
        self._arrange()
        self._details(ABS_MODE_SELF)
        self.grower.take_roots()
        while self.grower.open_level():  # driver-loop: over the levels
            var more = True
            while more:  # driver-loop: over the column rounds of the level's nodes
                self._candidates()
                self._details(ABS_MODE_WINNER)
                more = self.grower.take_splits()
            if self.grower.n_pnodes() > 0:
                self._partition()
        self.grower.end_group()

    def finish(mut self) -> AbsForest:
        """The fitted forest, moved out (the fit holds an empty one after)."""
        var done = AbsForest(self.grower.params.n_out)
        swap(done, self.grower.forest)
        return done^

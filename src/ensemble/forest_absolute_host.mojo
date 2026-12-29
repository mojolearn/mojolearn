# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ABSOLUTE-ERROR TREES ON THE CPU COLUMN (criterion='absolute_error'): the units of every stage of the search
(ensemble/forest_absolute_body.mojo: the same functions a device thread runs) split across the host's cores, between
the per-level decisions of forest_absolute_plan.mojo. The stages and their order are the device column's
(forest_absolute_device.mojo); the words are integers, so the two columns hold the same trees.

PARALLEL: a stage's units (a leaf block, a super block, a column slot, a bin, a node) are independent and go to
`host_parallelize` with the task count from the units' work (`_stage`); the initial arrangement sorts a (tree, output)
a task. THE PARTITION IS THE DEVICE'S THREE STEPS, by the body's own statements (audit w1048a: it was one chain a
node, which left the root's level on one core): the left flags (`abs_flag_rows`, a unit of ABS_PART_ROWS positions a
task's item), their exclusive scan (`_scan`: the tasks' totals, their short prefix, then each task's own run), the
scatter (`abs_scatter_rows`). No stage is a serial pass over a node's rows.

THE ARRANGEMENT's radix sort is split too (`_radix_pass`): each tree's run is cut into chunks, a chunk counts its
bytes, a tree turns the counts into every chunk's first places, a chunk places its rows; the order is the one chain's
(the byte values in order, within one the rows in their order), so the ties are the device's stable sort's.

One unsafe line: `abs_list_words`, the one place a host list becomes the words the cells read."""
from std.memory import bitcast
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.step_words import StepWords
from ensemble.forest_absolute_body import (
    AI, AL, AF, AU, AbsView, ABS_BEST, ABS_CELL, ABS_PART_ROWS, ABS_MODE_CAND, ABS_MODE_SELF, ABS_MODE_WINNER,
    ST_FILL, ST_SUPER, ST_NODE, ST_MINMAX, ST_DRAW, ST_BIN, ST_COL,
    ST_MERGE, ST_DETAIL, abs_detail, abs_flag_rows, abs_key, abs_magnitude, abs_merge_item, abs_quant_row,
    abs_scatter_rows, abs_unit_bin, abs_unit_col, abs_unit_draw, abs_unit_fill, abs_unit_minmax, abs_unit_node,
    abs_unit_super,
)
from ensemble.forest_absolute_plan import AbsForest, AbsGrower, AbsParams, abs_scales, abs_weights_enter


@always_inline
def abs_list_words[D: DType](mut held: List[Scalar[D]]) -> StepWords[D]:
    """A host list as the words a cell reads. The caller holds the list past the split that reads through it."""
    return StepWords[D](MutPointer[Scalar[D], MutUntrackedOrigin](unsafe_from_address=Int(held.unsafe_ptr())))


def abs_put_rows(drawn: AI, sampled: Int, tree: Int, rows: List[Int32]) raises:
    """The rows tree `tree` of a group is grown on (its draw; `sampled` of them) into the group's `drawn_words`. The
    trees' parts are apart, so the group's draws are made side by side, a tree a host task."""
    if len(rows) != sampled:
        raise Error("RuntimeError: mojolearn core: an absolute-error tree drew " + String(len(rows)) + " rows for "
            + String(sampled))
    for i in range(sampled):  # native data loop (a copy of the tree's draw)
        drawn.store(tree * sampled + i, rows[i])


def abs_grow[D: DType](mut held: List[Scalar[D]], words: Int):
    """Room for at least `words` words in a round's scratch: kept from the rounds before where it holds them (each word a
    round reads it has written first)."""
    if len(held) < words:
        held = List[Scalar[D]](length=words, fill=Scalar[D](0))


def _largest(values: AF, n: Int, mut negative: List[Int32]) -> Int32:
    """The largest magnitude's bit pattern of n float32 values (ranges across the host's cores, then their largest);
    `negative[0]` becomes 1 when a value below zero is among them and `negative[1]` when one is not exactly 1 (the
    device's `abs_top_kernel` makes the same three words)."""
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)
    var best = List[Int32](length=3 * max(tasks, 1), fill=Int32(0))
    var bp = abs_list_words[DType.int32](best)

    def scan(task: Int) {imm values, imm bp, imm chunk, imm n}:
        var top = Int32(0)
        var below = Int32(0)
        var apart = Int32(0)
        for i in range(task * chunk, min((task + 1) * chunk, n)):  # native data loop (one task's values)
            var value = values.load(i)
            top = max(top, abs_magnitude(value))
            if value < Float32(0):
                below = Int32(1)
            if value != Float32(1):
                apart = Int32(1)
        bp.store(3 * task, top)
        bp.store(3 * task + 1, below)
        bp.store(3 * task + 2, apart)

    host_parallelize(scan, tasks, n)
    var top = Int32(0)
    for t in range(tasks):  # small-loop(the tasks)
        top = max(top, best[3 * t])
        if best[3 * t + 1] != Int32(0):
            negative[0] = Int32(1)
        if best[3 * t + 2] != Int32(0):
            negative[1] = Int32(1)
    return top


def _stage[M: Bool, //](stage: Int, v: AbsView[M], n_items: Int, units: Int, work: Int, mm: AF, cand: AL, colbest: AL, det: AL):
    """One stage of the search over its `units` (the device column's one launch a stage): the units split into tasks
    across the host's cores, each task its run of units through the stage's cell. The stage is chosen once a task,
    outside its loop."""
    if units <= 0:
        return
    var tasks = host_predict_task_count_work(units, work)
    var chunk = host_predict_chunk(units, tasks)

    def run(task: Int) {imm stage, imm v, imm n_items, imm units, imm chunk, imm mm, imm cand, imm colbest, imm det}:
        var first = task * chunk
        var last = min(first + chunk, units)
        if stage == ST_FILL:
            for u in range(first, last):  # native data loop (one task's leaf blocks)
                abs_unit_fill(v, n_items, u)
        elif stage == ST_SUPER:
            for u in range(first, last):  # native data loop (one task's super blocks)
                abs_unit_super(v, n_items, u)
        elif stage == ST_NODE:
            for u in range(first, last):  # native data loop (one task's column slots)
                abs_unit_node(v, n_items, u)
        elif stage == ST_MINMAX:
            for u in range(first, last):  # native data loop (one task's leaf blocks)
                abs_unit_minmax(v, n_items, u, mm)
        elif stage == ST_DRAW:
            for u in range(first, last):  # native data loop (one task's column slots)
                abs_unit_draw(v, n_items, u, mm)
        elif stage == ST_BIN:
            for u in range(first, last):  # native data loop (one task's bins)
                abs_unit_bin(v, n_items, u, cand)
        elif stage == ST_COL:
            for u in range(first, last):  # native data loop (one task's column slots)
                abs_unit_col(v, n_items, u, cand, colbest)
        elif stage == ST_MERGE:
            for u in range(first, last):  # native data loop (one task's items)
                abs_merge_item(v, u, colbest)
        else:
            for u in range(first, last):  # native data loop (one task's items)
                abs_detail(v, u, det)

    host_parallelize(run, tasks, work)


def _part_step[M: Bool, //](scatter: Bool, v: AbsView[M], pnodes: AI, count: Int, units: Int, o: Int, words: AI, dst: AI):
    """One step of the level's partition in output o over its `units` (ABS_PART_ROWS positions of a split node's run
    each), across the host's cores: the left flags into `words` (`abs_flag_rows`), or, `words` then the flags'
    exclusive scan, the scatter into `dst` (`abs_scatter_rows`): the device column's two launches, by the same
    statements. The step is chosen once a task, outside its loop."""
    if units <= 0:
        return
    var work = 4 * ABS_PART_ROWS * units
    var tasks = host_predict_task_count_work(units, work)
    var chunk = host_predict_chunk(units, tasks)

    def run(task: Int) {imm scatter, imm v, imm pnodes, imm count, imm units, imm o, imm words, imm dst, imm chunk}:
        var first = task * chunk
        var last = min(first + chunk, units)
        if scatter:
            for u in range(first, last):  # native data loop (one task's partition units)
                abs_scatter_rows(v, pnodes, count, u, o, words, dst)
        else:
            for u in range(first, last):  # native data loop (one task's partition units)
                abs_flag_rows(v, pnodes, count, u, o, words)

    host_parallelize(run, tasks, work)


def _scan(flags: AI, scan: AI, n: Int):
    """scan[i] = flags[0] + .. + flags[i - 1] for i in [0, n): the exclusive scan the device makes by
    core/fast_radix_sort.mojo `frs_exclusive_scan`, here over the host's cores: each task's total, the tasks' prefix
    (at most the cores: a few words), then each task's own run from its base. Integer adds: one answer in any
    grouping."""
    if n <= 0:
        return
    var tasks = host_predict_task_count_work(n, 2 * n)
    var chunk = host_predict_chunk(n, tasks)
    var bases = List[Int32](length=max(tasks, 1) + 1, fill=Int32(0))
    var bw = abs_list_words[DType.int32](bases)

    def total(task: Int) {imm flags, imm bw, imm chunk, imm n}:
        var sum = Int32(0)
        for i in range(task * chunk, min((task + 1) * chunk, n)):  # native data loop (one task's flags)
            sum += flags.load(i)
        bw.store(task + 1, sum)

    host_parallelize(total, tasks, n)
    for t in range(tasks):  # small-loop(the tasks: at most the host's cores)
        bw.store(t + 1, bw.load(t + 1) + bw.load(t))

    def run(task: Int) {imm flags, imm scan, imm bw, imm chunk, imm n}:
        var sum = bw.load(task)
        for i in range(task * chunk, min((task + 1) * chunk, n)):  # native data loop (one task's flags)
            var flag = flags.load(i)
            scan.store(i, sum)
            sum += flag

    host_parallelize(run, tasks, n)
    _ = len(bases)  # the two splits above read and wrote the bases through their words


def _radix_pass(src_k: AU, src_r: AI, dst_k: AU, dst_r: AI, counts: AI, shift: UInt32, trees: Int, per_tree: Int,
                rows_chunk: Int, sampled: Int):
    """One stable pass of the arrangement's radix sort over one byte of the keys, every tree of the group at once and
    each tree's run cut into `per_tree` chunks of `rows_chunk` positions: a chunk counts its bytes; a tree turns its
    chunks' counts into each chunk's first place a byte value (the byte values in order, within one the chunks in
    order: the order one chain over the tree's rows gives); a chunk places its rows. The (tree, chunk) units run
    across the host's cores in the first and the third step, the trees in the second."""
    var units = trees * per_tree
    var slots = trees * sampled

    def count(unit: Int) {imm src_k, imm counts, imm shift, imm per_tree, imm rows_chunk, imm sampled}:
        var t = unit // per_tree
        var first = t * sampled + (unit % per_tree) * rows_chunk
        var last = min(first + rows_chunk, (t + 1) * sampled)
        for b in range(256):  # small-loop(the byte's values)
            counts.store(unit * 256 + b, Int32(0))
        for p in range(first, last):  # native data loop (one chunk's keys)
            var at = unit * 256 + Int((src_k.load(p) >> shift) & UInt32(255))
            counts.store(at, counts.load(at) + Int32(1))

    host_parallelize(count, units, 2 * slots)

    def starts(t: Int) {imm counts, imm per_tree, imm sampled}:
        var next_place = Int32(t * sampled)
        for b in range(256):  # small-loop(the byte's values)
            for c in range(per_tree):  # small-loop(the tree's chunks, in order)
                var at = (t * per_tree + c) * 256 + b
                var held = counts.load(at)
                counts.store(at, next_place)
                next_place += held

    host_parallelize(starts, trees, 256 * units)

    def place(unit: Int) {imm src_k, imm src_r, imm dst_k, imm dst_r, imm counts, imm shift, imm per_tree,
                          imm rows_chunk, imm sampled}:
        var t = unit // per_tree
        var first = t * sampled + (unit % per_tree) * rows_chunk
        var last = min(first + rows_chunk, (t + 1) * sampled)
        for p in range(first, last):  # native data loop (one chunk's rows, in order: stable)
            var key = src_k.load(p)
            var at = unit * 256 + Int((key >> shift) & UInt32(255))
            var to = Int(counts.load(at))
            dst_k.store(to, key)
            dst_r.store(to, src_r.load(p))
            counts.store(at, Int32(to + 1))

    host_parallelize(place, units, 4 * slots)


struct AbsHostFit(Movable):
    """One absolute-error fit on the host: the fit's arrays, a group's arrangement and the round's scratch."""

    var grower: AbsGrower
    var yv: AF                     # the fit's targets, rows x n_out (the caller's words, alive through the fit)
    var slots: Int
    var flipped: Bool
    var order_a: List[Int32]
    var order_b: List[Int32]
    var drawn: List[Int32]
    var yq: List[Int32]
    var wq: List[Int32]
    var codes: List[Int32]
    var x: List[Float32]
    var nbins: List[Int32]
    var plan: List[Int32]
    var flags: List[Int32]         # the partition's left flags, a position (0 or 1 always: `_partition`)
    var scan: List[Int32]          # their exclusive scan
    var cells: List[Int64]
    var thr: List[Float32]
    var mm: List[Float32]
    var cand: List[Int64]
    var colbest: List[Int64]
    var best: List[Int64]

    def __init__(out self, var params: AbsParams, y: AF, w: AF, var codes: List[Int32], var x: List[Float32],
                 var nbins: List[Int32], var quantiles: List[Float32], q_stride: Int, var cst: List[Int32]) raises:
        """`y` the fit's rows x n_out float32 targets, `w` its rows float32 weights (read only when they enter the
        criterion); `codes` (columns x rows bins, column-major) for the binned splitter or `x` (column-major) for the
        drawn-threshold one, the other a one-word list. The fixed point is chosen and every row quantized here, once."""
        var n_rows = params.n_rows
        var n_out = params.n_out
        var weighted = params.weighted
        var negative = List[Int32](length=2, fill=Int32(0))
        var y_bits = _largest(y, n_rows * n_out, negative)
        negative[0] = Int32(0)
        negative[1] = Int32(0)
        var w_bits = Int32(0)
        if weighted:
            w_bits = _largest(w, n_rows, negative)
        if negative[0] != Int32(0):
            raise Error("sample weights must be finite and nonnegative")
        # (audit w1048a) weights that are all exactly 1 are no weights: the fit is the unweighted one, word for word
        # (scikit-learn's tree for sample_weight of ones is its tree for none); the one rule of both columns
        weighted = abs_weights_enter(weighted, negative[1])
        params.weighted = weighted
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
        self.grower = AbsGrower(params^, scales, cst^, quantiles^, q_stride)
        self.yv = y
        self.slots = 1
        self.flipped = False
        self.order_a = List[Int32](length=1, fill=Int32(0))
        self.order_b = List[Int32](length=1, fill=Int32(0))
        self.drawn = List[Int32](length=1, fill=Int32(0))
        self.codes = codes^
        self.x = x^
        self.nbins = nbins^
        self.plan = List[Int32]()
        self.flags = List[Int32](length=2, fill=Int32(0))
        self.scan = List[Int32](length=2, fill=Int32(0))
        self.cells = List[Int64](length=1, fill=Int64(0))
        self.thr = List[Float32](length=1, fill=Float32(0))
        self.mm = List[Float32](length=1, fill=Float32(0))
        self.cand = List[Int64](length=1, fill=Int64(0))
        self.colbest = List[Int64](length=1, fill=Int64(0))
        self.best = List[Int64](length=ABS_BEST, fill=Int64(0))

    def group_trees(self) -> Int:
        return self.grower.group_trees()

    def begin_group(mut self, first_tree: Int, trees: Int):
        """A group of `trees` trees from the fit's tree `first_tree`: its arrangement's storage and its roots."""
        var n_out = self.grower.params.n_out
        self.slots = trees * self.grower.params.sampled
        self.order_a = List[Int32](length=max(self.slots * n_out, 1), fill=Int32(0))
        self.order_b = List[Int32](length=max(self.slots * n_out, 1), fill=Int32(0))
        self.drawn = List[Int32](length=max(self.slots, 1), fill=Int32(0))
        self.flags = List[Int32](length=self.slots + 1, fill=Int32(0))
        self.scan = List[Int32](length=self.slots + 1, fill=Int32(0))
        self.flipped = False
        self.plan = self.grower.plan_words(self.slots)
        self.grower.begin_group(first_tree, trees)

    def drawn_words(mut self) -> AI:
        """Where the group's draws go, `sampled` rows a tree, one tree after another (`abs_put_rows`): between
        `begin_group` and `grow_group`."""
        return abs_list_words[DType.int32](self.drawn)

    def _view[M: Bool](mut self) -> AbsView[M]:
        """The words of the level's stages (after the grower planned its tables and the round's lists were sized). M: X
        holds a NaN."""
        var order = abs_list_words[DType.int32](self.order_a)
        if self.flipped:
            order = abs_list_words[DType.int32](self.order_b)
        return AbsView[M](
            order=order, yq=abs_list_words[DType.int32](self.yq), wq=abs_list_words[DType.int32](self.wq),
            codes=abs_list_words[DType.int32](self.codes), x=abs_list_words[DType.float32](self.x), yv=self.yv,
            nbins=abs_list_words[DType.int32](self.nbins), nodes=abs_list_words[DType.int32](self.grower.nodes),
            bounds=abs_list_words[DType.float32](self.grower.bounds),
            node_cols=abs_list_words[DType.int32](self.grower.node_cols),
            items=abs_list_words[DType.int32](self.grower.items), cells=abs_list_words[DType.int64](self.cells),
            thr=abs_list_words[DType.float32](self.thr), best=abs_list_words[DType.int64](self.best),
            cst=abs_list_words[DType.int32](self.grower.cst), n_rows=self.grower.params.n_rows, slots=self.slots,
            n_out=self.grower.params.n_out, bmax=self.grower.params.bmax, min_leaf=self.grower.params.min_leaf,
            weighted=self.grower.params.weighted, random=self.grower.params.random, all_cols=self.grower.all_cols,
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
        var yv = self.yv
        # the chunks a tree's run is cut into, so that the (tree, chunk) units fill the host's cores whether the
        # group is one large tree or many small ones (audit w1048a: one tree sorted on one core); the task count
        # from the rows and their work, as every split's here
        var tasks = host_predict_task_count_work(slots, 16 * slots)
        var per_tree = max(1, (tasks + trees - 1) // max(trees, 1))
        var rows_chunk = max(1, (sampled + per_tree - 1) // per_tree)
        per_tree = max(1, (sampled + rows_chunk - 1) // rows_chunk)
        var units = trees * per_tree
        var keys_held = List[UInt32](length=max(slots, 1), fill=UInt32(0))
        var keys2_held = List[UInt32](length=max(slots, 1), fill=UInt32(0))
        var rows_held = List[Int32](length=max(slots, 1), fill=Int32(0))
        var rows2_held = List[Int32](length=max(slots, 1), fill=Int32(0))
        var counts_held = List[Int32](length=max(units, 1) * 256, fill=Int32(0))
        var keys = abs_list_words[DType.uint32](keys_held)
        var keys2 = abs_list_words[DType.uint32](keys2_held)
        var rows = abs_list_words[DType.int32](rows_held)
        var rows2 = abs_list_words[DType.int32](rows2_held)
        var counts = abs_list_words[DType.int32](counts_held)
        var o_held = List[Int32](length=1, fill=Int32(0))
        var o_word = abs_list_words[DType.int32](o_held)

        def take(unit: Int) {imm sampled, imm n_out, imm per_tree, imm rows_chunk, imm drawn, imm yv, imm keys,
                             imm rows, imm o_word}:
            var o = Int(o_word.load(0))
            var t = unit // per_tree
            var first = t * sampled + (unit % per_tree) * rows_chunk
            for p in range(first, min(first + rows_chunk, (t + 1) * sampled)):  # native data loop (one chunk's rows)
                var row = drawn.load(p)
                rows.store(p, row)
                keys.store(p, abs_key(bitcast[DType.uint32](yv.load(Int(row) * n_out + o))))

        def put(unit: Int) {imm sampled, imm slots, imm per_tree, imm rows_chunk, imm rows, imm order, imm o_word}:
            var o = Int(o_word.load(0))
            var t = unit // per_tree
            var first = t * sampled + (unit % per_tree) * rows_chunk
            for p in range(first, min(first + rows_chunk, (t + 1) * sampled)):  # native data loop (one chunk's rows)
                order.store(o * slots + p, rows.load(p))

        for o in range(n_out):  # driver-loop: over the outputs
            o_word.store(0, Int32(o))
            host_parallelize(take, units, 4 * slots)
            # four passes of eight bits, an even count: the sorted pairs end where they began
            _radix_pass(keys, rows, keys2, rows2, counts, UInt32(0), trees, per_tree, rows_chunk, sampled)
            _radix_pass(keys2, rows2, keys, rows, counts, UInt32(8), trees, per_tree, rows_chunk, sampled)
            _radix_pass(keys, rows, keys2, rows2, counts, UInt32(16), trees, per_tree, rows_chunk, sampled)
            _radix_pass(keys2, rows2, keys, rows, counts, UInt32(24), trees, per_tree, rows_chunk, sampled)
            host_parallelize(put, units, 2 * slots)
        _ = len(keys_held)  # the splits above read and wrote these lists through their words
        _ = len(keys2_held)
        _ = len(rows_held)
        _ = len(rows2_held)
        _ = len(counts_held)
        _ = len(o_held)
        self.flipped = False

    def _fill[M: Bool, //](mut self, v: AbsView[M]):
        """The round's cells: the leaf blocks, then the super blocks, then the nodes."""
        var n_items = self.grower.n_items()
        var none = v.best
        var no_mm = v.thr
        if self.grower.u1 == 0:
            return
        _stage(ST_FILL, v, n_items, self.grower.u1, 64 * self.grower.u1, no_mm, none, none, none)
        _stage(ST_SUPER, v, n_items, self.grower.u2, 64 * self.grower.u2, no_mm, none, none, none)
        _stage(ST_NODE, v, n_items, self.grower.u3, 64 * self.grower.u3, no_mm, none, none, none)

    def _details[M: Bool](mut self, mode: Int):
        """The pending nodes' detail words (of their chosen splits, or of the nodes themselves), a round at a time."""
        var pending = len(self.grower.pending)
        self.grower.det = List[Int64](length=max(pending * self.grower.detail_width(), 1), fill=Int64(0))
        self.grower.start_items()
        while self.grower.plan_items(mode):  # driver-loop: over the launch rounds
            abs_grow[DType.int64](self.cells, self.grower.round_cells * ABS_CELL)
            var v = self._view[M]()
            self._fill(v)
            var n_items = self.grower.n_items()
            var det = abs_list_words[DType.int64](self.grower.det)
            _stage(ST_DETAIL, v, n_items, n_items, 256 * n_items, v.thr, v.best, v.best, det)

    def _candidates[M: Bool](mut self):
        """The pending nodes' best splits among their round's columns into `best`, a round of items at a time."""
        var pending = len(self.grower.pending)
        self.best = List[Int64](length=max(pending, 1) * ABS_BEST, fill=Int64(0))
        for f in range(pending):  # driver-loop: over the level's nodes (no split yet)
            self.best[f * ABS_BEST] = Int64(-1)
        var random = self.grower.params.random
        var wide = self.grower.candidate_words()
        self.grower.start_items()
        while self.grower.plan_items(ABS_MODE_CAND):  # driver-loop: over the launch rounds
            var n_items = self.grower.n_items()
            var u1 = self.grower.u1
            var u3 = self.grower.u3
            var u4 = self.grower.u4
            abs_grow[DType.int64](self.cells, self.grower.round_cells * ABS_CELL)
            if random:
                abs_grow[DType.float32](self.thr, u3)
                abs_grow[DType.float32](self.mm, 2 * u1)
            abs_grow[DType.int64](self.cand, u4 * wide)
            abs_grow[DType.int64](self.colbest, 2 * u3)
            var v = self._view[M]()
            var mm = abs_list_words[DType.float32](self.mm)
            var cand = abs_list_words[DType.int64](self.cand)
            var colbest = abs_list_words[DType.int64](self.colbest)
            if random:
                _stage(ST_MINMAX, v, n_items, u1, 64 * u1, mm, cand, colbest, cand)
                _stage(ST_DRAW, v, n_items, u3, 256 * u3, mm, cand, colbest, cand)
            self._fill(v)
            _stage(ST_BIN, v, n_items, u4 * wide, 256 * u4 * wide, mm, cand, colbest, cand)
            _stage(ST_COL, v, n_items, u3, 256 * u3, mm, cand, colbest, cand)
            _stage(ST_MERGE, v, n_items, n_items, 16 * u3, mm, cand, colbest, cand)

    def _partition[M: Bool](mut self):
        """The level's split nodes' rows to their children's runs in the other copy of the arrangement, both sides in
        their old order: an output at a time the left flags, their exclusive scan and the scatter (the device
        column's three steps, `_part_step` and `_scan`). The flags of positions outside this level's split nodes are
        those of an earlier level (0 or 1): the scatter reads only differences inside a node's run, so they are
        never cleared."""
        var v = self._view[M]()
        var n_out = self.grower.params.n_out
        var count = self.grower.n_pnodes()
        var units = self.grower.part_units
        var pnodes = abs_list_words[DType.int32](self.grower.pnodes)
        var flags = abs_list_words[DType.int32](self.flags)
        var scan = abs_list_words[DType.int32](self.scan)
        var dst = abs_list_words[DType.int32](self.order_b)
        if self.flipped:
            dst = abs_list_words[DType.int32](self.order_a)
        for o in range(n_out):  # driver-loop: over the outputs
            _part_step(False, v, pnodes, count, units, o, flags, dst)
            _scan(flags, scan, self.slots + 1)
            _part_step(True, v, pnodes, count, units, o, scan, dst)
        self.flipped = not self.flipped

    def grow_group(mut self):
        """The group's trees grown level by level, by the form of the search the fit's X asks for (one test a group)."""
        if self.grower.params.missing:
            self._grow_trees[True]()
        else:
            self._grow_trees[False]()

    def _grow_trees[M: Bool](mut self):
        """`grow_group`'s sequence, the one the device column runs: arrange, the roots' own words, then a level:
        search, decide, search again where a node examines further columns, partition. M: X holds a NaN."""
        self._arrange()
        self._details[M](ABS_MODE_SELF)
        self.grower.take_roots()
        while self.grower.open_level():  # driver-loop: over the levels
            var more = True
            while more:  # driver-loop: over the column rounds of the level's nodes
                self._candidates[M]()
                self._details[M](ABS_MODE_WINNER)
                more = self.grower.take_splits[M]()
            if self.grower.n_pnodes() > 0:
                self._partition[M]()
        self.grower.end_group[M]()

    def finish(mut self) -> AbsForest:
        """The fitted forest, moved out (the fit holds an empty one after)."""
        var done = AbsForest(self.grower.params.n_out)
        swap(done, self.grower.forest)
        return done^

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ABSOLUTE-ERROR TREES' GROWTH, THE HOST SIDE OF EVERY COLUMN (criterion='absolute_error'; the search itself is
ensemble/forest_absolute_body.mojo). What is decided once a node from a few words the search answered: whether it is
a leaf, its children, their values and bounds, the columns it examines, the tables the next launches read, and the
finished trees. It runs on the host for the CPU column and for a GPU alike (driver loops over model structure: nodes,
column slots, trees; never over rows), from the same integers, so it gives every column the same trees.

THE RULES are scikit-learn 1.9.1's (sklearn/tree/_tree.pyx, _criterion.pyx, read for behaviour):
  * a node is a leaf at max_depth, below min_samples_split rows, below twice min_samples_leaf rows, below twice the
    least leaf weight (min_weight_fraction_leaf x the tree's weight), or when its impurity is at most the float64
    machine epsilon; and when its best split's improvement plus that epsilon is below min_impurity_decrease
    (improvement = (the node's summed deviations - its children's) / (outputs x the tree's weight));
  * max_leaf_nodes grows best-first: the split of the largest improvement first (ours on a tie: the earlier node).
    Every node's best split does not depend on the order of growth, so the tree is grown level by level to depth
    max_leaf_nodes - 1 at most and the best-first choice is then made over it (`abs_keep_best_first`);
  * max_leaves (the forest layout's own parameter, which scikit-learn does not have) is the other criteria's
    budget: a tree's leaves are counted as its splits are accepted, level by level and a level's nodes in order
    (a node that finds its split in a later round of columns after the others), and no split is made at the
    budget. With max_leaf_nodes too the smaller of the two is the best-first limit (the callers fold them);
  * monotonic_cst: a split's children must lie inside the node's bounds and in the constraint's order (the search
    checks it), the children's bounds meet at the middle of their unclipped medians, every stored value is clipped;
  * max_features columns are examined a round, in the node's own hashed order; a node with no split among them
    examines the next ones, until a split is found or the columns are exhausted (theirs: "the search for a split does
    not stop until at least one valid partition of the node samples is found").

No state outside the grower; no unsafe memory operation; no target is read here (a node's value is a word the search
answered)."""
from std.memory import bitcast
from checks.numerics import identical_mul64
from ensemble.forest_absolute_body import (
    ABS_NODE, ABS_ITEM, ABS_DIRECT, ABS_FAN, ABS_DETAIL_HEAD, ABS_DETAIL_SIDE, ABS_PNODE, ABS_PART_ROWS,
    ABS_MODE_CAND, ABS_MODE_SELF, ABS_MODE_WINNER, ABS_PLAN, ABS_FLAG_WEIGHTED, ABS_FLAG_RANDOM, ABS_FLAG_ALL_COLS,
    ABS_FLAG_MONO, ABS_MISS_LEFT, ABS_MISS_NONE, PL_ROWS, PL_SLOTS, PL_OUT, PL_BMAX, PL_MIN_LEAF, PL_FLAGS, PL_SAMPLED,
    abs_mix, abs_supers,
)
from ensemble.missing_side import (
    MISSING_SIDE_LEFT, MISSING_SIDE_NONE, MISSING_SIDE_RIGHT, missing_goes_left_bit, missing_word,
)
from ensemble.monotonic_cst import mono_child_bounds, mono_clip, mono_highest, mono_lowest, mono_middle

#: drawn rows grown together (a group of trees): the arrangement is two Int32 copies a slot and output, so 2^24 slots
#: are 128 MB an output. From memory, not from a dataset.
comptime ABS_GROUP_SLOTS = 1 << 24
#: cells a launch round at most (24 bytes each: 96 MB); a column of a node larger than this goes alone
comptime ABS_CELL_BUDGET = 1 << 22
#: column slots a launch round at most (their best-bin words: 16 bytes each)
comptime ABS_COL_BUDGET = 1 << 22
#: scikit-learn's EPSILON of the tree builder (numpy's float64 machine epsilon)
comptime ABS_EPSILON = 2.220446049250313e-16


@fieldwise_init
struct AbsParams(Copyable, Movable):
    """One fit, as both layouts' requests reduce to it."""

    var n_rows: Int
    var n_cols: Int
    var n_out: Int
    var trees: Int
    var tree_start: Int
    var sampled: Int               # the rows a tree is grown on
    var max_depth: Int             # -1: no limit
    var min_split: Int
    var min_leaf: Int
    var min_weight_fraction: Float64
    var max_features: Int          # the columns a node examines a round
    var min_impurity_decrease: Float64
    var max_leaf_nodes: Int        # -1: no limit
    var max_leaves: Int            # -1: no limit; the forest layout's own budget, spent in level order (`take_splits`)
    var seed: UInt64
    var random: Bool               # a drawn threshold a column (False: the quantile bins)
    var bmax: Int                  # the bins a column at most (2 under a drawn threshold)
    var weighted: Bool             # the row weights enter the criterion
    var missing: Bool              # X holds a NaN: every column's last bin is the missing rows' (`grow_group` picks the form)


@fieldwise_init
struct AbsScales(ImplicitlyCopyable, Movable):
    """The fixed point of a fit: targets are y / 2^y_top to y_frac binary places, weights likewise."""

    var y_top: Int
    var y_frac: Int
    var w_top: Int
    var w_frac: Int


def abs_scales(y_bits: Int32, w_bits: Int32, weighted: Bool, sampled: Int, n_out: Int) raises -> AbsScales:
    """The fixed point from the largest target and weight magnitudes' bit patterns. A node's sums run over at most
    `sampled` rows and a split's score over two children and `n_out` outputs: with 2^n >= sampled and 2^m >= n_out,
    every word the search forms is below 4 x 2^(n + m + y_frac + w_frac) <= 2^62. Targets keep at least 24 places
    (the largest target's own float32 spacing) and at most 30; weights what is left, at most 24."""
    if Int(y_bits) >= 0x7F800000:
        raise Error("ValueError: Input y contains NaN or infinity.")
    var n_bits = 0
    while (1 << n_bits) < sampled:  # small-loop(the bit length of the tree's rows)
        n_bits += 1
    var o_bits = 0
    while (1 << o_bits) < n_out:  # small-loop(the bit length of the outputs)
        o_bits += 1
    var free = 60 - n_bits - o_bits
    var y_top = _top(y_bits)
    if not weighted:
        if free < 24:
            raise Error("NotImplementedError: criterion='absolute_error' sums a tree's rows in 63-bit integers: "
                + String(sampled) + " rows a tree and " + String(n_out) + " outputs leave the targets fewer than 24 bits")
        return AbsScales(y_top, min(30, free), 0, 0)
    if Int(w_bits) >= 0x7F800000:
        raise Error("sample weights must be finite and nonnegative")
    if Int(w_bits) == 0:
        raise Error("sample weights must have positive total")
    var w_frac = min(24, free - 24)
    if w_frac < 8:
        raise Error("NotImplementedError: criterion='absolute_error' sums a tree's weighted rows in 63-bit integers: "
            + String(sampled) + " rows a tree and " + String(n_out) + " outputs leave the weights fewer than 8 bits")
    return AbsScales(y_top, min(30, free - w_frac), _top(w_bits), w_frac)


def abs_weights_enter(given: Bool, apart: Int32) -> Bool:
    """Whether the weights enter the criterion: given, and not all exactly 1 (`apart`: one differs from 1). A fit
    whose weights are all 1 is the unweighted fit, the same words (audit w1048a: it took the weighted fixed point,
    whose targets keep fewer places from 128 rows a tree on). Both columns ask this one function, once a fit."""
    return given and apart != Int32(0)


def _top(bits: Int32) -> Int:
    """`abs_exponent` of a magnitude's bit pattern."""
    var e = (Int(bits) >> 23) & 255
    return e - 126 if e > 0 else -125


def abs_pow2(e: Int) -> Float64:
    """2^e as a float64, by its bits (-1022 <= e <= 1023)."""
    return bitcast[DType.float64](UInt64(1023 + e) << UInt64(52))


def abs_isqrt(n: Int) -> Int:
    """The integer square root (bit by bit: no float)."""
    var r = 0
    var bit = 1 << 60
    var x = n
    while bit > x:  # small-loop(at most 31 steps)
        bit = bit >> 2
    while bit != 0:  # small-loop(at most 31 steps)
        if x >= r + bit:
            x -= r + bit
            r = (r >> 1) + bit
        else:
            r = r >> 1
        bit = bit >> 2
    return r


def abs_leaf_rows(m: Int) -> Int:
    """The rows of a leaf block of a node of m rows; 0 for a node searched without cells (m <= ABS_DIRECT: the
    body's note on that number). About sqrt(3 m) rows in about sqrt(m / 3) blocks, FROM COST, FOR EVERY m AND B: a
    column's cells are three words a bin a block (3 B K0 words written and made cumulative) and each of its B
    candidate bins walks one block's T0 = m / K0 rows, so the two are equal at 3 K0 = m / K0. At most ABS_FAN x
    ABS_FAN blocks (two levels of ABS_FAN: a node of more than 3 x 2^24 rows takes longer blocks). The same integer
    arithmetic on every column (`abs_isqrt`: no float)."""
    if m <= ABS_DIRECT:
        return 0
    var blocks = max(1, min(abs_isqrt(m // 3), ABS_FAN * ABS_FAN))
    return (m + blocks - 1) // blocks


def abs_perm(index: Int, n: Int, key: UInt32) -> Int:
    """Position `index` of the node's order of the n columns: a four-round balanced Feistel network over the
    smallest even number of bits that holds n, walked until it lands below n (a bijection of [0, n): the walk follows
    a cycle of the network's bijection and returns to [0, n) because it started there)."""
    var half = 1
    while (1 << (2 * half)) < n:  # small-loop(the bit length of n)
        half += 1
    var mask = (1 << half) - 1
    var x = index
    var landed = False
    while not landed:  # small-loop(the cycle walk: about (2^(2 half) / n) <= 4 turns expected)
        var l = x >> half
        var r = x & mask
        for turn in range(4):  # small-loop(the network's rounds)
            var f = Int(abs_mix(abs_mix(key, UInt32(turn)), UInt32(r))) & mask
            var swapped = l ^ f
            l = r
            r = swapped
        x = (l << half) | r
        landed = x < n
    return x


struct AbsTree(Movable):
    """One tree as it grows: a node's children are appended together when it splits, so they follow it and are
    adjacent (the forest layout's rule)."""

    var colid: List[Int32]
    var quesval: List[Float32]
    var left: List[Int32]
    var rows: List[Int32]
    var weight: List[Int64]
    var sad: List[Int64]        # n_out a node
    var value: List[Float32]    # n_out a node
    var gain: List[Int64]
    var depth: List[Int32]
    var lower: List[Float32]    # monotonic_cst only
    var upper: List[Float32]
    var missing_left: List[UInt8]   # 1: a missing value goes to the node's left child; empty for a fit without a NaN,
                                    # else held up to the last node split so far (`take_splits`)
    var min_weight: Int64
    var leaves: Int             # its leaves so far (the max_leaves budget counts them)

    def __init__(out self):
        self.leaves = 1
        self.colid = List[Int32]()
        self.quesval = List[Float32]()
        self.left = List[Int32]()
        self.rows = List[Int32]()
        self.weight = List[Int64]()
        self.sad = List[Int64]()
        self.value = List[Float32]()
        self.gain = List[Int64]()
        self.depth = List[Int32]()
        self.lower = List[Float32]()
        self.upper = List[Float32]()
        self.missing_left = List[UInt8]()
        self.min_weight = Int64(0)

    def add(mut self, n_out: Int, depth: Int, mono: Bool) -> Int:
        """A new leaf; its number."""
        self.colid.append(Int32(0))
        self.quesval.append(Float32(0))
        self.left.append(Int32(-1))
        self.rows.append(Int32(0))
        self.weight.append(Int64(0))
        self.gain.append(Int64(0))
        self.depth.append(Int32(depth))
        for _ in range(n_out):  # small-loop(the outputs)
            self.sad.append(Int64(0))
            self.value.append(Float32(0))
        if mono:
            self.lower.append(mono_lowest())
            self.upper.append(mono_highest())
        return len(self.left) - 1


@fieldwise_init
struct AbsFront(ImplicitlyCopyable, Movable):
    """A node whose split is being searched: its tree in the group, its number, its run and its column round."""

    var tree: Int
    var node: Int
    var start: Int
    var count: Int
    var round: Int


struct AbsForest(Movable):
    """The fitted forest in the forest layout's arrays (ensemble/forest_absolute_export.mojo writes them out)."""

    var offsets: List[Int32]
    var colid: List[Int32]
    var quesval: List[Float32]
    var left: List[Int32]
    var leaves: List[Float32]      # n_out a node: every node's value
    var counts: List[Int32]
    var gains: List[UInt64]        # a split's weighted impurity decrease, float64 bits
    var moments: List[Float64]     # [rows, weight, then (0, summed deviations) an output] a node
    var missing: List[UInt8]       # a node's missing side, 1 left (a fit whose X held a NaN; else empty)
    var n_out: Int
    var trees: Int
    var meta: List[Int64]

    def __init__(out self, n_out: Int):
        self.offsets = List[Int32]()
        self.offsets.append(Int32(0))
        self.colid = List[Int32]()
        self.quesval = List[Float32]()
        self.left = List[Int32]()
        self.leaves = List[Float32]()
        self.counts = List[Int32]()
        self.gains = List[UInt64]()
        self.moments = List[Float64]()
        self.missing = List[UInt8]()
        self.n_out = n_out
        self.trees = 0
        self.meta = List[Int64]()


struct AbsGrower(Movable):
    """The growth of one group of trees (module note). A column's driver alternates its launches with these steps."""

    var params: AbsParams
    var scales: AbsScales
    var cst: List[Int32]           # a column's constraint, empty without monotonic_cst
    var quantiles: List[Float32]   # columns x q_stride split values (the binned splitter)
    var q_stride: Int
    var all_cols: Bool
    var mono: Bool
    var depth_limit: Int
    var y_unit: Float64
    var w_unit: Float64
    var first_tree: Int
    var trees: List[AbsTree]
    var pending: List[AbsFront]
    var next: List[AbsFront]
    # the tables of the pending nodes
    var nodes: List[Int32]
    var bounds: List[Float32]
    var node_cols: List[Int32]
    # one launch round's items
    var items: List[Int32]
    var cur_node: Int
    var cur_col: Int
    var round_cells: Int
    var u1: Int
    var u2: Int
    var u3: Int
    var u4: Int
    # the nodes that split this level
    var pnodes: List[Int32]
    var part_units: Int
    # what the search answered for the pending nodes
    var det: List[Int64]
    var forest: AbsForest

    def __init__(out self, var params: AbsParams, scales: AbsScales, var cst: List[Int32],
                 var quantiles: List[Float32], q_stride: Int):
        self.all_cols = params.max_features >= params.n_cols
        self.mono = len(cst) > 0
        var limit = params.max_depth if params.max_depth >= 0 else 2147483647
        if params.max_leaf_nodes >= 0 and params.max_leaf_nodes - 1 < limit:
            limit = params.max_leaf_nodes - 1
        self.depth_limit = limit
        self.y_unit = abs_pow2(scales.y_top - scales.y_frac)
        self.w_unit = abs_pow2(scales.w_top - scales.w_frac) if params.weighted else 1.0
        self.forest = AbsForest(params.n_out)
        self.params = params^
        self.scales = scales
        self.cst = cst^
        self.quantiles = quantiles^
        self.q_stride = q_stride
        self.first_tree = 0
        self.trees = List[AbsTree]()
        self.pending = List[AbsFront]()
        self.next = List[AbsFront]()
        self.nodes = List[Int32]()
        self.bounds = List[Float32]()
        self.node_cols = List[Int32]()
        self.items = List[Int32]()
        self.cur_node = 0
        self.cur_col = 0
        self.round_cells = 0
        self.u1 = 0
        self.u2 = 0
        self.u3 = 0
        self.u4 = 0
        self.pnodes = List[Int32]()
        self.part_units = 0
        self.det = List[Int64]()

    def group_trees(self) -> Int:
        """The trees grown together: as many as ABS_GROUP_SLOTS drawn rows hold, at least one."""
        return max(1, min(self.params.trees, ABS_GROUP_SLOTS // max(self.params.sampled, 1)))

    def plan_words(self, slots: Int) -> List[Int32]:
        """The plan words every launch reads (ABS_PLAN of them)."""
        var words = List[Int32](length=ABS_PLAN, fill=Int32(0))
        words[PL_ROWS] = Int32(self.params.n_rows)
        words[PL_SLOTS] = Int32(slots)
        words[PL_OUT] = Int32(self.params.n_out)
        words[PL_BMAX] = Int32(self.params.bmax)
        words[PL_MIN_LEAF] = Int32(self.params.min_leaf)
        words[PL_FLAGS] = Int32((ABS_FLAG_WEIGHTED if self.params.weighted else 0)
                                | (ABS_FLAG_RANDOM if self.params.random else 0)
                                | (ABS_FLAG_ALL_COLS if self.all_cols else 0) | (ABS_FLAG_MONO if self.mono else 0))
        words[PL_SAMPLED] = Int32(self.params.sampled)
        return words^

    def candidate_words(self) -> Int:
        """The candidate scores of a column slot with cells (forest_absolute_body.mojo `abs_wide`)."""
        return 2 * self.params.bmax if self.params.missing else self.params.bmax

    def detail_width(self) -> Int:
        return ABS_DETAIL_HEAD + 2 * ABS_DETAIL_SIDE * self.params.n_out

    def begin_group(mut self, first_tree: Int, trees: Int):
        """`trees` trees from the fit's tree `first_tree` on: each a root holding its whole draw."""
        self.first_tree = first_tree
        self.trees = List[AbsTree]()
        self.pending = List[AbsFront]()
        self.next = List[AbsFront]()
        for t in range(trees):  # driver-loop: over the group's trees
            var tree = AbsTree()
            _ = tree.add(self.params.n_out, 0, self.mono)
            tree.rows[0] = Int32(self.params.sampled)
            self.trees.append(tree^)
            self.pending.append(AbsFront(t, 0, t * self.params.sampled, self.params.sampled, 0))
        self.plan_nodes()

    def _node_key(self, front: AbsFront) -> UInt32:
        """The hash word of a node: the seed, the tree's number in the forest and the node's in the tree."""
        var seed = self.params.seed
        var word = abs_mix(UInt32(Int(seed & UInt64(0xFFFFFFFF))), UInt32(Int(seed >> UInt64(32))))
        word = abs_mix(word, UInt32(self.params.tree_start + self.first_tree + front.tree))
        return abs_mix(word, UInt32(front.node))

    def plan_nodes(mut self):
        """The pending nodes' table, bounds and examined columns (their round's)."""
        var count = len(self.pending)
        var k = self.params.max_features
        var n_cols = self.params.n_cols
        self.nodes = List[Int32](length=max(count, 1) * ABS_NODE, fill=Int32(0))
        self.bounds = List[Float32](length=max(2 * count, 1) if self.mono else 1, fill=Float32(0))
        self.node_cols = List[Int32]()
        for f in range(count):  # driver-loop: over the level's nodes
            var front = self.pending[f]
            var key = self._node_key(front)
            var at = f * ABS_NODE
            var first = front.round * k
            var examined = n_cols if self.all_cols else min(k, n_cols - first)
            self.nodes[at] = Int32(front.start)
            self.nodes[at + 1] = Int32(front.count)
            self.nodes[at + 2] = Int32(len(self.node_cols))
            self.nodes[at + 3] = Int32(examined)
            self.nodes[at + 4] = bitcast[DType.int32](abs_mix(key, UInt32(front.round)))
            var least = self.trees[front.tree].min_weight
            self.nodes[at + 6] = bitcast[DType.int32](UInt32(Int(least & Int64(0xFFFFFFFF))))
            self.nodes[at + 7] = Int32(Int(least >> Int64(32)))
            if not self.all_cols:
                for j in range(examined):  # driver-loop: over the node's column slots
                    self.node_cols.append(Int32(abs_perm(first + j, n_cols, key)))
            if self.mono:
                self.bounds[2 * f] = self.trees[front.tree].lower[front.node]
                self.bounds[2 * f + 1] = self.trees[front.tree].upper[front.node]
        if len(self.node_cols) == 0:
            self.node_cols.append(Int32(0))
        self.cur_node = 0
        self.cur_col = 0

    def start_items(mut self):
        """Before the first `plan_items` of a pass over the pending nodes."""
        self.cur_node = 0
        self.cur_col = 0

    def plan_items(mut self, mode: Int) -> Bool:
        """The next launch round's items from where the last round stopped: as many nodes' column slots as the cell
        and column budgets hold, one item a node a round (a node whose columns do not all fit continues in the next
        round, so two launches of one round never write one node's words). False when the pending nodes are done."""
        self.items = List[Int32]()
        self.round_cells = 0
        self.u1 = 0
        self.u2 = 0
        self.u3 = 0
        self.u4 = 0
        var n_out = self.params.n_out
        while self.cur_node < len(self.pending):  # driver-loop: over the level's nodes
            var f = self.cur_node
            var m = Int(self.nodes[f * ABS_NODE + 1])
            var slots = Int(self.nodes[f * ABS_NODE + 3]) if mode == ABS_MODE_CAND else 1
            var t0 = abs_leaf_rows(m)
            var k0 = (m + t0 - 1) // t0 if t0 > 0 else 0
            var k1 = abs_supers(k0)
            var bins = self.params.bmax
            var a_col = n_out * (k0 + k1) * bins
            var fit = slots - self.cur_col
            if a_col > 0:
                fit = min(fit, (ABS_CELL_BUDGET - self.round_cells) // a_col)
            fit = min(fit, ABS_COL_BUDGET - self.u3)
            if fit <= 0:
                if len(self.items) > 0:
                    break
                fit = 1
            self.items.append(Int32(f))
            self.items.append(Int32(self.cur_col))
            self.items.append(Int32(fit))
            self.items.append(Int32(mode))
            self.items.append(Int32(self.round_cells))
            self.items.append(Int32(t0))
            self.items.append(Int32(k0))
            self.items.append(Int32(self.u1))
            self.items.append(Int32(self.u2))
            self.items.append(Int32(self.u3))
            self.items.append(Int32(self.u4))
            self.items.append(Int32(0))
            self.round_cells += fit * a_col
            self.u1 += fit * k0
            self.u2 += fit * k1
            self.u3 += fit
            if k0 > 0:
                self.u4 += fit
            self.cur_col += fit
            if self.cur_col < slots:
                break
            self.cur_node += 1
            self.cur_col = 0
        return len(self.items) > 0

    def n_items(self) -> Int:
        return len(self.items) // ABS_ITEM

    def _median(self, word: Int64) -> Float32:
        """A side's median from its detail word (`abs_value_word`). The search reads it off the targets where they lie
        (audit w1090da: their two rows came here and the values were read off a host copy of the targets, so a fit
        given them in a device slot brought them home). The same words: the one body `abs_median`."""
        return bitcast[DType.float32](UInt32(Int(word)))

    def _impurity(self, tree: Int, node: Int) -> Float64:
        """A node's impurity: its summed deviations over (its weight x the outputs), in target units."""
        var n_out = self.params.n_out
        var total = Int64(0)
        for o in range(n_out):  # small-loop(the outputs)
            total += self.trees[tree].sad[node * n_out + o]
        var weight = self.trees[tree].weight[node]
        if weight <= Int64(0):
            return 0.0
        return identical_mul64(Float64(total), self.y_unit) / identical_mul64(Float64(weight), Float64(n_out))

    def take_roots(mut self):
        """The roots' own words from the detail of the nodes themselves: weight, deviations, value, the tree's least
        leaf weight. The roots become the first level's candidates."""
        var n_out = self.params.n_out
        var width = self.detail_width()
        for f in range(len(self.pending)):  # driver-loop: over the group's roots
            var t = self.pending[f].tree
            var d = f * width + ABS_DETAIL_HEAD
            self.trees[t].weight[0] = self.det[d]
            for o in range(n_out):  # small-loop(the outputs)
                self.trees[t].sad[o] = self.det[d + ABS_DETAIL_SIDE * o + 1]
                self.trees[t].value[o] = self._median(self.det[d + ABS_DETAIL_SIDE * o + 2])
            var fraction = self.params.min_weight_fraction
            if fraction > 0.0:
                var bound = identical_mul64(fraction, Float64(self.trees[t].weight[0]))
                var need = Int64(Int(bound))
                if Float64(need) < bound:
                    need += Int64(1)
                self.trees[t].min_weight = need
            self.next.append(self.pending[f])
        self.pending = List[AbsFront]()

    def open_level(mut self) -> Bool:
        """The next level's nodes: the children made since the last level (the roots at first) that scikit-learn's
        leaf rules leave open. False when the group is grown."""
        self.pending = List[AbsFront]()
        self.pnodes = List[Int32]()
        self.part_units = 0
        for i in range(len(self.next)):  # driver-loop: over the new nodes
            var front = self.next[i]
            var t = front.tree
            var n = front.node
            if Int(self.trees[t].depth[n]) >= self.depth_limit:
                continue
            if self.params.max_leaves >= 0 and self.trees[t].leaves >= self.params.max_leaves:
                continue
            if front.count < self.params.min_split or front.count < 2 * self.params.min_leaf:
                continue
            if self.trees[t].weight[n] < Int64(2) * self.trees[t].min_weight:
                continue
            if not (self._impurity(t, n) > ABS_EPSILON):
                continue
            self.pending.append(AbsFront(t, n, front.start, front.count, 0))
        self.next = List[AbsFront]()
        if len(self.pending) == 0:
            return False
        self.plan_nodes()
        return True

    def take_splits[MISSING: Bool](mut self) -> Bool:
        """The pending nodes' answers: a node with a split that passes min_impurity_decrease gets its two children
        (and joins the level's partition); one with no split among this round's columns examines the next ones when
        any are left, and those nodes become the pending ones (True: search again); the rest stay leaves. MISSING:
        X holds a NaN, so a split's word also says where the node's missing rows went."""
        var n_out = self.params.n_out
        var width = self.detail_width()
        var k = self.params.max_features
        var again = List[AbsFront]()
        for f in range(len(self.pending)):  # driver-loop: over the level's nodes
            var front = self.pending[f]
            var t = front.tree
            var n = front.node
            var d = f * width
            var n_left = Int(self.det[d])
            if n_left <= 0:
                if not self.all_cols and (front.round + 1) * k < self.params.n_cols:
                    again.append(AbsFront(t, n, front.start, front.count, front.round + 1))
                continue
            var gain = Int64(0)
            for o in range(n_out):  # small-loop(the outputs)
                gain += self.trees[t].sad[n * n_out + o]
                gain -= self.det[d + ABS_DETAIL_HEAD + ABS_DETAIL_SIDE * o + 1]
                gain -= self.det[d + ABS_DETAIL_HEAD + ABS_DETAIL_SIDE * (n_out + o) + 1]
            if gain < Int64(0):
                gain = Int64(0)
            var improvement = (identical_mul64(Float64(gain), self.y_unit)
                               / identical_mul64(Float64(n_out), Float64(self.trees[t].weight[0])))
            if improvement + ABS_EPSILON < self.params.min_impurity_decrease:
                continue
            # the forest layout's max_leaves (the other criteria's rule, ensemble/host/rf_oracle.mojo: a tree's
            # leaves are counted as its splits are accepted, a level's nodes in order, and a split that would pass
            # the budget is not made); one compare a split
            if self.params.max_leaves >= 0 and self.trees[t].leaves >= self.params.max_leaves:
                continue
            self.trees[t].leaves += 1
            var col = Int(self.det[d + 1])
            var bin = Int(self.det[d + 2])
            var thr_bits = UInt32(Int(self.det[d + 3]))
            # the split's word: its bin, and where the node's missing rows went (a node that held none in the column
            # stores the side of its child with more rows, a tie right); `bin` stays the partition's word
            var value_bin = bin
            comptime if MISSING:
                var side = MISSING_SIDE_RIGHT
                if (bin & ABS_MISS_NONE) != 0:
                    side = MISSING_SIDE_NONE
                    bin = bin - ABS_MISS_NONE
                elif bin >= ABS_MISS_LEFT:
                    side = MISSING_SIDE_LEFT
                value_bin = bin - ABS_MISS_LEFT if bin >= ABS_MISS_LEFT else bin
                while len(self.trees[t].missing_left) <= n:  # small-loop(the tree's nodes: one append a node, once)
                    self.trees[t].missing_left.append(UInt8(0))
                self.trees[t].missing_left[n] = missing_goes_left_bit(missing_word(Int32(col), Int32(side)), n_left,
                                                                      front.count)
            var depth = Int(self.trees[t].depth[n]) + 1
            var l = self.trees[t].add(n_out, depth, self.mono)
            _ = self.trees[t].add(n_out, depth, self.mono)
            self.trees[t].left[n] = Int32(l)
            self.trees[t].colid[n] = Int32(col)
            self.trees[t].gain[n] = gain
            if self.params.random:
                self.trees[t].quesval[n] = bitcast[DType.float32](thr_bits)
            else:
                self.trees[t].quesval[n] = self.quantiles[col * self.q_stride + value_bin]
            self.trees[t].rows[l] = Int32(n_left)
            self.trees[t].rows[l + 1] = Int32(front.count - n_left)
            for side in range(2):  # small-loop(the two children)
                var at = d + ABS_DETAIL_HEAD + ABS_DETAIL_SIDE * n_out * side
                self.trees[t].weight[l + side] = self.det[at]
                for o in range(n_out):  # small-loop(the outputs)
                    self.trees[t].sad[(l + side) * n_out + o] = self.det[at + ABS_DETAIL_SIDE * o + 1]
                    self.trees[t].value[(l + side) * n_out + o] = self._median(self.det[at + ABS_DETAIL_SIDE * o + 2])
            if self.mono:
                # the children's bounds from their unclipped values, then the values clipped (scikit-learn's
                # `middle_value` and `clip_node_value`; one output: several are refused before the fit)
                var b = mono_child_bounds(self.cst[col], self.trees[t].lower[n], self.trees[t].upper[n],
                                          mono_middle(self.trees[t].value[l * n_out], self.trees[t].value[(l + 1) * n_out]))
                self.trees[t].lower[l] = b[0]
                self.trees[t].upper[l] = b[1]
                self.trees[t].lower[l + 1] = b[2]
                self.trees[t].upper[l + 1] = b[3]
                self.trees[t].value[l * n_out] = mono_clip(self.trees[t].value[l * n_out], b[0], b[1])
                self.trees[t].value[(l + 1) * n_out] = mono_clip(self.trees[t].value[(l + 1) * n_out], b[2], b[3])
            self.pnodes.append(Int32(front.start))
            self.pnodes.append(Int32(front.count))
            self.pnodes.append(Int32(n_left))
            self.pnodes.append(Int32(col))
            self.pnodes.append(Int32(bin))
            self.pnodes.append(bitcast[DType.int32](thr_bits))
            self.pnodes.append(Int32(self.part_units))
            self.part_units += (front.count + ABS_PART_ROWS - 1) // ABS_PART_ROWS
            self.next.append(AbsFront(t, l, front.start, n_left, 0))
            self.next.append(AbsFront(t, l + 1, front.start + n_left, front.count - n_left, 0))
        self.pending = again^
        if len(self.pending) == 0:
            return False
        self.plan_nodes()
        return True

    def n_pnodes(self) -> Int:
        return len(self.pnodes) // ABS_PNODE

    def end_group[MISSING: Bool](mut self):
        """The group's grown trees into the forest, each cut to max_leaf_nodes leaves best-first when asked (MISSING:
        with each split's missing side)."""
        var n_out = self.params.n_out
        var scale = identical_mul64(self.y_unit, self.w_unit)
        for t in range(len(self.trees)):  # driver-loop: over the group's trees
            var nodes = len(self.trees[t].left)
            var keep = abs_keep_best_first(self.trees[t].left, self.trees[t].gain, self.params.max_leaf_nodes)
            var number = List[Int32](length=nodes, fill=Int32(-1))
            var kept = 0
            for i in range(nodes):  # small-loop(the tree's nodes: the kept ones' new numbers, in their old order)
                if keep[i] != 0:
                    number[i] = Int32(kept)
                    kept += 1
            for i in range(nodes):  # small-loop(the tree's nodes)
                if keep[i] == 0:
                    continue
                var child = Int(self.trees[t].left[i])
                var split = child >= 0 and keep[child] != 0
                self.forest.colid.append(self.trees[t].colid[i] if split else Int32(0))
                self.forest.quesval.append(self.trees[t].quesval[i] if split else Float32(0))
                self.forest.left.append(number[child] if split else Int32(-1))
                self.forest.counts.append(self.trees[t].rows[i])
                comptime if MISSING:
                    self.forest.missing.append(self.trees[t].missing_left[i] if split else UInt8(0))
                var gain = identical_mul64(Float64(self.trees[t].gain[i]), scale) / Float64(n_out) if split else 0.0
                self.forest.gains.append(bitcast[DType.uint64](gain))
                self.forest.moments.append(Float64(Int(self.trees[t].rows[i])))
                self.forest.moments.append(identical_mul64(Float64(self.trees[t].weight[i]), self.w_unit))
                for o in range(n_out):  # small-loop(the outputs)
                    self.forest.leaves.append(self.trees[t].value[i * n_out + o])
                    self.forest.moments.append(0.0)
                    self.forest.moments.append(identical_mul64(Float64(self.trees[t].sad[i * n_out + o]), scale))
            self.forest.offsets.append(Int32(len(self.forest.left)))
            self.forest.trees += 1
        self.trees = List[AbsTree]()


def _heap_before(gain: List[Int64], a: Int32, b: Int32) -> Bool:
    """Whether split node a is expanded before b: the larger gain, then the earlier node."""
    var ga = gain[Int(a)]
    var gb = gain[Int(b)]
    return ga > gb or (ga == gb and a < b)


def abs_keep_best_first(left: List[Int32], gain: List[Int64], max_leaf_nodes: Int) -> List[Int32]:
    """keep[i] = 1 for the nodes of the tree cut to `max_leaf_nodes` leaves best-first (-1: every node): from the
    root, the open split of the largest gain is expanded (ours on a tie: the earlier node) until the leaves reach the
    limit; scikit-learn's BestFirstTreeBuilder, whose improvement is this gain over a constant of the tree. A binary
    heap of the open splits: log(open) steps an expansion."""
    var nodes = len(left)
    if max_leaf_nodes < 0:
        return List[Int32](length=nodes, fill=Int32(1))
    var keep = List[Int32](length=nodes, fill=Int32(0))
    if nodes == 0:
        return keep^
    keep[0] = Int32(1)
    var heap = List[Int32]()
    if left[0] >= 0:
        heap.append(Int32(0))
    var leaves = 1
    while len(heap) > 0 and leaves < max_leaf_nodes:  # driver-loop: over the expansions (at most max_leaf_nodes - 1)
        var top = Int(heap[0])
        var last = heap.pop()
        if len(heap) > 0:
            heap[0] = last
            var at = 0
            while True:  # small-loop(sift down: log2 of the open splits)
                var child = 2 * at + 1
                if child >= len(heap):
                    break
                if child + 1 < len(heap) and _heap_before(gain, heap[child + 1], heap[child]):
                    child += 1
                if not _heap_before(gain, heap[child], heap[at]):
                    break
                var moved = heap[at]
                heap[at] = heap[child]
                heap[child] = moved
                at = child
        var l = Int(left[top])
        keep[l] = Int32(1)
        keep[l + 1] = Int32(1)
        leaves += 1
        for side in range(2):  # small-loop(the two children: an open split joins the heap)
            if left[l + side] < 0:
                continue
            heap.append(Int32(l + side))
            var up = len(heap) - 1
            while up > 0:  # small-loop(sift up)
                var parent = (up - 1) // 2
                if not _heap_before(gain, heap[up], heap[parent]):
                    break
                var raised = heap[up]
                heap[up] = heap[parent]
                heap[parent] = raised
                up = parent
    return keep^

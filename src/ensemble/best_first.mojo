# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""BEST-FIRST GROWTH, ONE BODY for every tree builder that grows to scikit-learn's `max_leaf_nodes`:
the ExtraTrees builder (extratrees/impl/decisiontree/batched_levelalgo/builder.mojo `NodeQueue`, its host
restatements in host_builder.mojo and its device frontier kernels) and the RandomForest / DecisionTree builder
(ensemble/decisiontree/batched_levelalgo/builder.mojo `NodeQueue`, ensemble/host/rf_oracle.mojo `_rf_host_tree`).

What lives here and nowhere else:
  * `frontier_key`: scikit-learn's `improvement` of a split, `(count / total) * gain` in pinned float32
    (ExtraTrees builder DEVIATION BLOCK 467). `gain` is the builder's per-split impurity decrease
    (`best_metric_val`), `count` the node's size and `total` the tree's root size. THE SIZE: on an
    unweighted fit the row count; on a WEIGHTED fit (sample or class weights) the node's weight in the integer
    weight units the builder already accumulates (scikit-learn's `weighted_n_node_samples / weighted_n_samples`,
    `_criterion.pyx` `impurity_improvement`), the same integers on every column:
      - RandomForest / DecisionTree, device: the sum over the histogram planes of the last cumulative bin's
        `WeightUnits` (`find_best_splits_kernel`, carried as `Split.node_units`); host column
        (`_rf_host_tree`): the same sum, the planes' factor (1, or the outputs of a multi-output fit) times the
        node's rows' `Int32(w * wscale)`. A constant factor of every node cancels in `count / total`.
      - ExtraTrees, device: `et_bf_node_units_kernel`'s sum of the node's rows' `d_weights` units; host column
        (`train_tree_exact_bestfirst`): the same sum over `row_w_addr`.
    The root's size is the tree's `total`, recorded when the root is admitted (it is always the first node of
    its tree's frontier).
  * `bestfirst_order`: THE TIE RULE (DEVIATION BLOCK 468), a strict total order on (key, tree, node):
    the greater key first; on an equal key the smaller tree id; on an equal tree the smaller node id
    (node ids are allocated in expansion order, so among equal keys the frontier is first come, first served).
    scikit-learn has no rule (its heap layout decides); this is ours, the same on every column and vendor.
  * `BestFirstHeap`: the frontier, a binary max-heap under that order. Because the order is total, any
    correct heap pops one and only one sequence: the heap's layout is unobservable.
  * the `BESTFIRST_SAB_*` planted faults the checks set (FIFO order, inverted tie, unscaled key, no budget).

A builder's record (`BestFirstRecord`) carries whatever the builder needs to expand the node later (its work
item and its split); the heap only reads the four numbers of the trait. Cost: nothing for a fit without
`max_leaf_nodes` (no heap is touched); with it, one push per searched node and one pop per expansion, on the
host, O(log frontier) each. Serial by nature: each pop depends on the previous expansion's children; trees
grow in parallel around it as before (each tree owns its heap).
"""
from checks.numerics import ftz, identical_div, identical_mul


comptime BESTFIRST_SAB_NONE: Int32 = 0
"""No planted fault. The shipping value."""

comptime BESTFIRST_SAB_FIFO: Int32 = 1
"""Order the frontier by arrival instead of by improvement (every key read as 0): best-first becomes a
leaf-capped breadth-first walk, so the TREE must move on any fixture where the best node is not the oldest."""

comptime BESTFIRST_SAB_TIE_MAX_IDX: Int32 = 2
"""Invert the third arm of the tie rule: on an equal key the GREATER node id wins. The pop order must move on a
frontier carrying two equal keys, and must not move on one that carries none."""

comptime BESTFIRST_SAB_UNSCALED_KEY: Int32 = 3
"""Order on the raw gain, dropping the `count / total` factor. The order must move whenever two frontier nodes
of different sizes are ranked against each other."""

comptime BESTFIRST_SAB_NO_BUDGET: Int32 = 4
"""Ignore the leaf budget at pop time (the builders read it). The LEAF COUNT must move."""


@always_inline
def frontier_key(gain: Float32, count: Int64, total: Int64) -> Float32:
    """scikit-learn's `improvement` for a split: `(count / total) * gain`, every operation a pinned primitive so
    the number and every comparison on it are the same bits on every CPU and GPU. `count` and `total` are the
    node's and the root's SIZE (module note: rows, or weight units on a weighted fit). A degenerate node
    (`count <= 0`, or an empty tree) keys at `+0.0`; it cannot reach a frontier, a split over no rows is never
    valid. `Float32(count)` rounds above 2**24, the same way everywhere."""
    if count <= 0 or total <= 0:
        return Float32(0.0)
    var q = identical_div(ftz(Float32(Int(count))), ftz(Float32(Int(total))))
    return ftz(identical_mul(ftz(q), ftz(gain)))


@always_inline
def bestfirst_order(
    key_a: Float32, key_b: Float32, tree_a: Int32, tree_b: Int32, node_a: Int, node_b: Int, sabotage: Int32
) -> Bool:
    """Whether record a is popped before record b: THE TIE RULE (module note). `(tree, node)` is unique across a
    frontier, so this never returns False both ways for distinct records."""
    if key_a > key_b:
        return True
    if key_a < key_b:
        return False
    if tree_a != tree_b:
        return tree_a < tree_b
    if sabotage == BESTFIRST_SAB_TIE_MAX_IDX:
        return node_a > node_b
    return node_a < node_b


trait BestFirstRecord(Deinitable, ImplicitlyCopyable, Movable):
    """One searched, splittable node waiting on a frontier: what the heap reads of a builder's record."""

    def bf_key(self) -> Float32:
        """The record's `frontier_key`."""
        ...

    def bf_gain(self) -> Float32:
        """The split's raw gain (`best_metric_val`): read only by `BESTFIRST_SAB_UNSCALED_KEY`."""
        ...

    def bf_tree(self) -> Int32:
        """The owning tree's id."""
        ...

    def bf_node(self) -> Int:
        """The node's index in its tree."""
        ...


@always_inline
def bestfirst_before[R: BestFirstRecord](a: R, b: R, sabotage: Int32) -> Bool:
    """`bestfirst_order` on two records, with the planted faults that change the key (FIFO, unscaled)."""
    var ka = a.bf_key()
    var kb = b.bf_key()
    if sabotage == BESTFIRST_SAB_FIFO:
        ka = Float32(0.0)
        kb = Float32(0.0)
    elif sabotage == BESTFIRST_SAB_UNSCALED_KEY:
        ka = a.bf_gain()
        kb = b.bf_gain()
    return bestfirst_order(ka, kb, a.bf_tree(), b.bf_tree(), a.bf_node(), b.bf_node(), sabotage)


struct BestFirstHeap[R: BestFirstRecord](Copyable, Movable, Sized):
    """The frontier: a binary max-heap under `bestfirst_before` (`std::push_heap` / `std::pop_heap`, which
    scikit-learn's `BestFirstTreeBuilder` keeps, `_tree.pyx:359-372`, `:451-453`). EMPTY AND UNTOUCHED unless the
    builder grows best-first."""

    var records: List[Self.R]

    def __init__(out self):
        self.records = List[Self.R]()

    def __len__(self) -> Int:
        return len(self.records)

    def _swap(mut self, a: Int, b: Int):
        """One swap through two local copies (a record is a handful of scalars)."""
        var ra = self.records[a]
        var rb = self.records[b]
        self.records[a] = rb
        self.records[b] = ra

    def push(mut self, rec: Self.R, sabotage: Int32):
        """Append and sift toward the root."""
        self.records.append(rec)
        var i = len(self.records) - 1
        while i > 0:  # small-loop(heap depth: log2 of the frontier, once per admitted node)
            var parent = (i - 1) // 2
            if not bestfirst_before(self.records[i], self.records[parent], sabotage):
                return
            self._swap(i, parent)
            i = parent

    def pop(mut self, sabotage: Int32) raises -> Self.R:
        """Remove and return the first record under the order. Popping an empty frontier is a programming error."""
        var n = len(self.records)
        if n == 0:
            raise Error("best-first: pop on an empty frontier")
        var best = self.records[0]
        var moved = self.records[n - 1]
        self.records[0] = moved
        _ = self.records.pop()
        n -= 1
        var i = 0
        while True:  # small-loop(heap depth: log2 of the frontier, once per expansion)
            var l = 2 * i + 1
            var r = l + 1
            var first = i
            if l < n and bestfirst_before(self.records[l], self.records[first], sabotage):
                first = l
            if r < n and bestfirst_before(self.records[r], self.records[first], sabotage):
                first = r
            if first == i:
                break
            self._swap(i, first)
            i = first
        return best


def max_leaf_nodes_refusal(value: Int) -> String:
    """scikit-learn's words for a `max_leaf_nodes` below 2 (its `_parameter_constraints`: an int in [2, inf) or
    None; -1 is None in the packed words)."""
    return (
        "ValueError: The 'max_leaf_nodes' parameter must be an int in the range [2, inf) or None. Got "
        + String(value) + " instead."
    )

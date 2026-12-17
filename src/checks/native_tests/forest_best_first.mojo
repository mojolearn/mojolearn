# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Best-first growth (scikit-learn's `max_leaf_nodes`) of the RandomForest / DecisionTree builder on the host column,
and the one frontier body it shares with ExtraTrees (ensemble/best_first.mojo). The device builder grows the same
trees (`NodeQueue`'s best-first half, ensemble/decisiontree/batched_levelalgo/builder.mojo); the verify tests
`identity.trees-rf-best-first`, `.weighted_reg` and `identity.trees-dt-best-first` hold the CPU and GPU columns to
one digest.

Cases, independent units across the host cores (`check_cases`):

- THE FRONTIER, by hand: four records with keys from `frontier_key` (0.5 x 4/8 = 0.25, 0.4 x 6/8, 0.25 x 8/8 =
  0.25, 0.8 x 1/8) pushed out of order pop as nodes 2, 1, 3, 4 (greater key first; on the equal key 0.25 the
  smaller node). Each planted fault moves the order: FIFO (keys ignored) pops 1, 2, 3, 4; the inverted tie pops
  2, 3, 1, 4; the unscaled key (raw gain) pops 4, 1, 2, 3.
- A TREE BY HAND: x = 0 .. 15 (one feature), y = 0 0 0 0 0 0 1 1 | 1 1 1 1 0 0 0 0, Gini, every row, no bootstrap.
  The root's best split is x <= 5 (children 6 and 10 rows: weighted impurity 0.3 against 0.341 at x <= 4 and
  0.375 at x <= 11); the left child is pure, the right (6 ones, 4 zeros) splits at x <= 11 into two pure leaves.
  max_leaf_nodes=2 stops after the root: two leaves of 6 and 10 rows, probabilities (1, 0) and (0.4, 0.6).
  max_leaf_nodes=3 and 7 (more than the tree needs) give the unlimited tree, array for array.
- 2, 3 AND 7 LEAVES: a 64 x 4 hashed fixture with noisy labels, three trees with bootstrap (classifier, entropy),
  without (regressor), and the weighted objective (classifier with row weights, no bootstrap): every tree has
  exactly max_leaf_nodes leaves; with cuML's max_leaves=3 beside max_leaf_nodes=7 the tighter (3) binds.
- THE WEIGHTED SIZE, by hand (`_weighted_order`): on the device builder's queue, two children whose rows and
  weights disagree open in the order of their weight (scikit-learn's weighted_n_node_samples), not their rows; the
  planted fault (the queue keyed by rows) opens them the other way.
- The refusal: max_leaf_nodes=1 is refused in scikit-learn's words.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from ensemble.best_first import (
    BESTFIRST_SAB_FIFO,
    BESTFIRST_SAB_NONE,
    BESTFIRST_SAB_TIE_MAX_IDX,
    BESTFIRST_SAB_UNSCALED_KEY,
    BestFirstHeap,
    BestFirstRecord,
    frontier_key,
)
from ensemble.decisiontree.batched_levelalgo.builder import NodeQueue, SplitSummary
from ensemble.decisiontree.batched_levelalgo.kernels.builder_kernels import InstanceRange, NodeWorkItem
from ensemble.decisiontree.decisiontree import GINI, DecisionTreeParams
from ensemble.host.rf_oracle import RF_ENTROPY, RF_GINI, RF_MSE, RfHostForest, RfHostParams, rf_host_fit

comptime BEST_FIRST_CASES = 9
comptime N = 64
comptime D = 4


@fieldwise_init
struct _Rec(BestFirstRecord):
    var key: Float32
    var gain: Float32
    var tree: Int32
    var node: Int

    def bf_key(self) -> Float32:
        return self.key

    def bf_gain(self) -> Float32:
        return self.gain

    def bf_tree(self) -> Int32:
        return self.tree

    def bf_node(self) -> Int:
        return self.node


def _pop_order(sabotage: Int32) raises -> List[Int]:
    var heap = BestFirstHeap[_Rec]()
    # pushed out of order: nodes 3, 1, 4, 2
    heap.push(_Rec(frontier_key(Float32(0.25), 8, 8), Float32(0.25), 0, 3), sabotage)
    heap.push(_Rec(frontier_key(Float32(0.5), 4, 8), Float32(0.5), 0, 1), sabotage)
    heap.push(_Rec(frontier_key(Float32(0.8), 1, 8), Float32(0.8), 0, 4), sabotage)
    heap.push(_Rec(frontier_key(Float32(0.4), 6, 8), Float32(0.4), 0, 2), sabotage)
    var order = List[Int]()
    while len(heap) > 0:  # small-loop(four records)
        order.append(heap.pop(sabotage).node)
    return order^


def _same_order(got: List[Int], want: List[Int]) -> Bool:
    if len(got) != len(want):
        return False
    for i in range(len(got)):  # small-loop(four nodes)
        if got[i] != want[i]:
            return False
    return True


def _frontier_case() raises:
    require(frontier_key(Float32(0.5), 4, 8) == Float32(0.25), "frontier_key(0.5, 4, 8) is not 0.25")
    require(frontier_key(Float32(0.25), 8, 8) == Float32(0.25), "frontier_key(0.25, 8, 8) is not 0.25")
    require(frontier_key(Float32(0.5), 0, 8) == Float32(0.0), "an empty node keys at 0")
    require(_same_order(_pop_order(BESTFIRST_SAB_NONE), [2, 1, 3, 4]), "the frontier pops out of order")
    require(_same_order(_pop_order(BESTFIRST_SAB_FIFO), [1, 2, 3, 4]), "planted fault FIFO: order wrong")
    require(_same_order(_pop_order(BESTFIRST_SAB_TIE_MAX_IDX), [2, 3, 1, 4]), "planted fault tie: order wrong")
    require(_same_order(_pop_order(BESTFIRST_SAB_UNSCALED_KEY), [4, 1, 2, 3]), "planted fault raw gain: order wrong")
    # the check fails under each planted fault: the shipping order differs from every one of them
    var shipped = _pop_order(BESTFIRST_SAB_NONE)
    require(not _same_order(shipped, _pop_order(BESTFIRST_SAB_FIFO)), "FIFO is not caught")
    require(not _same_order(shipped, _pop_order(BESTFIRST_SAB_TIE_MAX_IDX)), "the inverted tie is not caught")
    require(not _same_order(shipped, _pop_order(BESTFIRST_SAB_UNSCALED_KEY)), "the raw gain is not caught")


def _params(trees: Int, criterion: Int, bootstrap: Bool, max_leaf_nodes: Int, max_leaves: Int = -1,
            bins: Int = 16) -> RfHostParams:
    return RfHostParams(
        n_trees=trees, max_depth=2147483647, max_leaves=max_leaves, max_features=Float32(1.0), max_n_bins=bins,
        min_samples_leaf=1, min_samples_split=2, min_impurity_decrease=Float32(0.0), bootstrap=bootstrap,
        max_samples=Float32(1.0), seed=UInt64(7), n_streams=1, max_batch_size=4096, criterion=criterion,
        max_leaf_nodes=max_leaf_nodes,
    )


def _hand_fit(max_leaf_nodes: Int) raises -> RfHostForest:
    var x = List[Float32](length=16, fill=Float32(0))
    for i in range(16):  # small-loop(fixture)
        x[i] = Float32(i)
    var y: List[Int32] = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0]
    return rf_host_fit(x^, y, List[Float32](), 16, 1, 2, True, _params(1, RF_GINI, False, max_leaf_nodes),
                       Float32(0), notices_to_stderr=False)


def _leaves(f: RfHostForest, tree: Int) -> Int:
    var count = 0
    for node in range(Int(f.offsets[tree]), Int(f.offsets[tree + 1])):  # small-loop(one tree's nodes)
        if f.left_child[node] == Int32(-1):
            count += 1
    return count


def _same_forest(a: RfHostForest, b: RfHostForest) -> Bool:
    if len(a.colid) != len(b.colid) or len(a.leaves) != len(b.leaves):
        return False
    for i in range(len(a.colid)):  # small-loop(a hand tree's nodes)
        if a.colid[i] != b.colid[i] or a.left_child[i] != b.left_child[i] or a.counts[i] != b.counts[i]:
            return False
        if a.quesval[i].to_bits() != b.quesval[i].to_bits():
            return False
    for i in range(len(a.leaves)):  # small-loop(a hand tree's leaf values)
        if a.leaves[i].to_bits() != b.leaves[i].to_bits():
            return False
    return True


def _hand_case() raises:
    var two = _hand_fit(2)
    require(len(two.colid) == 3 and _leaves(two, 0) == 2, "max_leaf_nodes=2: want 3 nodes, 2 leaves, got "
            + String(len(two.colid)) + " nodes")
    require(two.colid[0] == Int32(0) and two.counts[1] == Int32(6) and two.counts[2] == Int32(10),
            "max_leaf_nodes=2: the root split is not x <= 5 (children 6 and 10 rows)")
    require(two.leaves[2] == Float32(1.0) and two.leaves[3] == Float32(0.0), "the left leaf is not (1, 0)")
    require(two.leaves[4] == Float32(4) / Float32(10) and two.leaves[5] == Float32(6) / Float32(10),
            "the right leaf is not (0.4, 0.6)")
    var unlimited = _hand_fit(-1)
    require(len(unlimited.colid) == 5 and _leaves(unlimited, 0) == 3, "the unlimited hand tree is not 5 nodes")
    require(_same_forest(_hand_fit(3), unlimited), "max_leaf_nodes=3 differs from the unlimited tree")
    require(_same_forest(_hand_fit(7), unlimited), "max_leaf_nodes=7 differs from the unlimited tree")


def _x() -> List[Float32]:
    """COLUMN-major N x D (what `rf_host_fit` reads), a fixed hash of (row, column) in [0, 1)."""
    var x = List[Float32](length=N * D, fill=Float32(0))
    for i in range(N):  # small-loop(fixture staging)
        for j in range(D):  # small-loop(the features of one row)
            x[j * N + i] = Float32((i * 37 + j * 11 + i * j) % 61) / Float32(61)
    return x^


def _budget_case(kind: Int, max_leaf_nodes: Int, max_leaves: Int, want: Int) raises:
    """kind 0: classifier, entropy, bootstrap; 1: regressor, no bootstrap; 2: weighted classifier, no bootstrap."""
    var x = _x()
    var codes = List[Int32](length=N, fill=Int32(0))
    var y = List[Float32](length=N, fill=Float32(0))
    var w = List[Float32]()
    for i in range(N):  # small-loop(fixture labels)
        codes[i] = Int32(((i * 13 + 5) % 7) % 2)
        y[i] = Float32((i * 29 + 3) % 17) / Float32(4)
    var forest: RfHostForest
    if kind == 1:
        forest = rf_host_fit(x^, List[Int32](), y, N, D, 1, False, _params(3, RF_MSE, False, max_leaf_nodes,
                             max_leaves, 32), Float32(1024), notices_to_stderr=False)
    else:
        if kind == 2:
            for i in range(N):  # small-loop(fixture weights)
                w.append(Float32(1 + (i % 3)) / Float32(2))
        forest = rf_host_fit(x^, codes, List[Float32](), N, D, 2, True,
                             _params(3, RF_ENTROPY if kind == 0 else RF_GINI, kind == 0, max_leaf_nodes, max_leaves,
                                     32), Float32(0), weights=w, notices_to_stderr=False)
    require(forest.n_trees == 3, "three trees")
    for t in range(3):  # small-loop(three trees)
        var got = _leaves(forest, t)
        require(got == want, "kind " + String(kind) + " max_leaf_nodes " + String(max_leaf_nodes) + " tree "
                + String(t) + ": " + String(got) + " leaves, want " + String(want))


def _admit(mut q: NodeQueue[DType.float32], idx: Int, rows: Int, units: Int, gain: Float32):
    _ = q.bestfirst_admit(
        NodeWorkItem(idx, Int32(1), InstanceRange(0, rows)),
        SplitSummary[DType.float32](True, Int32(0), Float32(0.5), gain, Int64(rows // 2), Int64(rows // 2), False,
                                    Int64(units)),
    )


def _weighted_order(weighted: Bool) raises -> List[Int]:
    """The device builder's queue: the root (128 rows, 512 weight units, gain 0.5) and two children with gain 0.5,
    node 1 = 96 rows holding 128 units, node 2 = 32 rows holding 384 units. By hand, unweighted keys: root 0.5,
    node 1 96/128 x 0.5 = 0.375, node 2 32/128 x 0.5 = 0.125 -> pops 0, 1, 2. Weighted (scikit-learn's
    weighted_n_node_samples / weighted_n_samples): node 1 128/512 x 0.5 = 0.125, node 2 384/512 x 0.5 = 0.375 ->
    pops 0, 2, 1. Every number is a power-of-two fraction, so the keys are exact."""
    var params = DecisionTreeParams(
        max_depth=Int32(8), max_leaves=Int32(-1), max_features=Float32(1.0), max_n_bins=Int32(16),
        min_samples_leaf=Int32(1), min_samples_split=Int32(2), split_criterion=GINI,
        min_impurity_decrease=Float32(0.0), max_batch_size=Int32(16), max_leaf_nodes=Int32(8),
    )
    var q = NodeQueue[DType.float32](params, 16, 128, Int32(1))
    q.weighted_key = weighted
    _admit(q, 0, 128, 512, Float32(0.5))
    _admit(q, 1, 96, 128, Float32(0.5))
    _admit(q, 2, 32, 384, Float32(0.5))
    var order = List[Int]()
    while q.bestfirst_can_pop():  # small-loop(three records)
        order.append(q.bestfirst_pop().item.idx)
    return order^


def _weighted_case() raises:
    require(_same_order(_weighted_order(True), [0, 2, 1]),
            "a weighted fit does not open the heavier node first (weighted_n_node_samples / weighted_n_samples)")
    # the planted fault: the weighted queue keyed by rows (the old key) opens the other child first, and is caught
    require(_same_order(_weighted_order(False), [0, 1, 2]), "the row-sized key: order wrong")
    require(not _same_order(_weighted_order(True), _weighted_order(False)), "the row-sized key is not caught")


def _refusal_case() raises:
    var refused = False
    try:
        _ = _hand_fit(1)
    except problem:
        refused = String(problem).find("'max_leaf_nodes' parameter must be an int in the range [2, inf)") >= 0
    require(refused, "max_leaf_nodes=1 was not refused in scikit-learn's words")


def best_first_case(unit: Int) raises:
    if unit == 0:
        _frontier_case()
    elif unit == 1:
        _hand_case()
    elif unit == 2:
        _budget_case(0, 2, -1, 2)
    elif unit == 3:
        _budget_case(1, 3, -1, 3)
    elif unit == 4:
        _budget_case(2, 7, -1, 7)
    elif unit == 5:
        _budget_case(0, 7, -1, 7)
    elif unit == 6:
        _budget_case(1, 7, 3, 3)
    elif unit == 7:
        _weighted_case()
    else:
        _refusal_case()


def test_forest_best_first() raises:
    check_cases("forest_best_first", BEST_FIRST_CASES, best_first_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

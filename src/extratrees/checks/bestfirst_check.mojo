# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""DEVIATION 466 to 469's gate: sklearn's `max_leaf_nodes`, and the four
things about it that could be quietly wrong.

THE FOUR CLAIMS, and how each is held to something that can go red.

1. **THE MODE IS OFF BY DEFAULT.** A caller who does not pass
   `max_leaf_nodes` gets depth-wise growth. Two arms hold it, and neither
   reads a digest pinned from a run of this library. (a) THE LEVEL ORDER,
   a property of the growth rule: a depth-wise frontier is a queue, nodes
   are expanded in the order of their ids and each expansion appends its
   two children, so the split nodes' `left_child_id`s are 1, 3, 5, ... in
   the order of the node ids. `level_ordered` below reads that off the
   default forest of the host and of the device, and the device's forest
   is the host's bit for bit. A best-first frontier expands the greater key
   first: root, then node 2, then node 1 gives 1, 5, 3, which the function
   refuses (worked by hand in the check). (b) The default queue's frontier
   must be EMPTY and `bestfirst_enabled()` False, with the SAME constructor
   returning True when the field is set -- the reach-negative for every
   line the mode added, and its complement.

2. **`max_leaf_nodes=k` YIELDS EXACTLY k LEAVES.** Counted off the fitted
   `sparsetree` -- `left_child_id == -1` -- on a fixture large enough that
   the frontier cannot run dry, on the host arm and the device arm, for
   classification and regression. The fault arm is w1084ea_leaf_budget_early
   (ensemble/sabotage/): a budget one leaf short changes the leaf count.

3. **BEST-FIRST IS NOT DEPTH-WISE.** The comparison is against cuML's
   `max_leaves` at the SAME BUDGET, which is the only comparison that
   isolates the thing under test: both arms stop at k leaves, so any
   difference in the tree is a difference in WHICH k nodes were expanded and
   in what order. The fault arm is w1084ea_frontier_fifo -- it turns the
   priority queue back into cuML's deque, and claim 4's later node with the
   greater key then stops popping first.

4. **THE TIE RULE IS THE TIE RULE.** DEVIATION 468's order is exercised at
   the frontier itself, because an exact float tie between two nodes cannot
   be planted through a random split search: the draws are keyed per node,
   so two nodes of a real fit never have the same (count, gain) by
   construction. The frontier is a data structure with a total order on it,
   and this file admits records into one directly -- two with EQUAL keys and
   different node ids, and a size/gain pair built so the SCALED key and the
   RAW gain disagree. The fault arm w1084ea_frontier_tie reverses the first,
   w1084ea_frontier_raw_gain the second.

WHY ARM 4 IS A UNIT ARM AND SAYS SO. A gate that could only be reached
through a whole fit would be a gate on a path no fixture can steer. The
frontier's order is a pure function of the records in it, so admitting the
records directly tests exactly the seam and nothing else -- and the fit-level
arms above are what prove that seam is on the fit's path at all.

NO DURATION IS TAKEN ANYWHERE IN THIS FILE.
"""

from std.testing import assert_equal, assert_true
from std.sys.info import has_accelerator
from max.gpu.host import DeviceContext

from extratrees.checks.fixtures import (
    Dataset as FixtureDataset,
    hashed_classification,
    hashed_regression,
)
from extratrees.estimator import (
    ExtraTreesConfig,
    MAX_FEATURES_ALL,
    fit_extra_trees_classifier_device,
    fit_extra_trees_regressor_device,
)
from extratrees.host_estimator import (
    fit_extra_trees_classifier_reference,
    fit_extra_trees_regressor_reference,
)
from extratrees.impl.decisiontree.decisiontree import (
    CRITERION_MSE,
    DecisionTreeParams,
)
from extratrees.impl.decisiontree.flatnode import TreeMetaDataNode
from extratrees.impl.decisiontree.batched_levelalgo.builder import (
    NodeQueue,
    frontier_key,
)
from extratrees.impl.decisiontree.batched_levelalgo.host_builder import (
    train_classification_bestfirst,
    train_regression_bestfirst,
)
from extratrees.impl.decisiontree.batched_levelalgo.dataset import Dataset
from extratrees.impl.decisiontree.batched_levelalgo.kernels.builder_kernels import (
    InstanceRange,
    NodeWorkItem,
)
from extratrees.impl.decisiontree.batched_levelalgo.split import Split
from extratrees.impl.randomforest.randomforest import Forest


comptime FP_SEED: UInt64 = 0xB3E5F1
comptime FP_ROWS: Int = 512
comptime FP_COLS: Int = 6
comptime FP_CLASSES: Int = 3
comptime FP_TREES: Int32 = 2
"""Two trees decide what six did: every claim is held tree by tree."""
comptime FP_DEPTH: Int32 = 7

comptime K: Int32 = 11
"""The leaf budget every arm below uses. Chosen so the frontier CANNOT run
dry on a 512-row fixture at depth 7 -- a budget the tree could not spend
would make "exactly k" pass for the wrong reason -- and so the depth-wise
control has to stop mid-level, which is where the two growth orders part."""


def column_major(fixture: FixtureDataset) -> List[Float32]:
    var out = List[Float32](
        length=fixture.n_rows * fixture.n_cols, fill=Float32(0.0)
    )
    for r in range(fixture.n_rows):
        for c in range(fixture.n_cols):
            out[c * fixture.n_rows + r] = fixture.value(r, c)
    return out^


def float_labels(fixture: FixtureDataset) -> List[Float32]:
    var out = List[Float32]()
    for r in range(fixture.n_rows):
        out.append(Float32(Int(fixture.label[r])))
    return out^


def mix64(h_in: UInt64, v: UInt64) -> UInt64:
    """One splitmix64 step over an accumulator. A DIGEST, not a hash with a
    security claim: all it has to do is change when any input bit changes."""
    var h = h_in ^ v
    h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9
    h = (h ^ (h >> 27)) * 0x94D049BB133111EB
    return h ^ (h >> 31)


def forest_fingerprint(forest: Forest) -> UInt64:
    """Every node field and every leaf bit of every tree, in tree order.

    Fields are folded as their EXACT BITS (`to_bits`), never as printed
    floats, so a one-ULP move in a threshold or a leaf value moves the
    digest. Claim 1(a) compares the device's forest with the host's by it.
    """
    var h = UInt64(0x243F6A8885A308D3)
    h = mix64(h, UInt64(len(forest.trees)))
    for t in range(len(forest.trees)):
        ref tree = forest.trees[t]
        h = mix64(h, UInt64(Int(tree.treeid)))
        h = mix64(h, UInt64(Int(tree.depth_counter)))
        h = mix64(h, UInt64(Int(tree.leaf_counter)))
        h = mix64(h, UInt64(Int(tree.num_outputs)))
        h = mix64(h, UInt64(tree.num_nodes()))
        for i in range(tree.num_nodes()):
            ref n = tree.sparsetree[i]
            # The three integer fields are masked to 32 bits rather than
            # widened: `colid` and `left_child_id` are -1 on a leaf, and a
            # sign-extended -1 would fold in 32 bits of 1s that say nothing.
            # (Mojo int widening sign-extends -- the traps register.)
            h = mix64(h, UInt64(Int(n.colid) & 0xFFFFFFFF))
            h = mix64(h, UInt64(n.quesval.to_bits[DType.uint32]()))
            h = mix64(h, UInt64(n.best_metric_val.to_bits[DType.uint32]()))
            h = mix64(h, UInt64(Int(n.left_child_id) & 0xFFFFFFFF))
            h = mix64(h, UInt64(Int(n.instance_count) & 0xFFFFFFFF))
        h = mix64(h, UInt64(len(tree.vector_leaf)))
        for i in range(len(tree.vector_leaf)):
            h = mix64(h, UInt64(tree.vector_leaf[i].to_bits[DType.uint32]()))
    return h


def level_ordered(left: List[Int]) -> Bool:
    """Whether the split nodes' left children are 1, 3, 5, ... in the order
    of the node ids (`left[i]` is node i's, -1 on a leaf): the numbering of
    a frontier that is a queue."""
    var expected = 1
    for i in range(len(left)):
        if left[i] == -1:
            continue
        if left[i] != expected:
            return False
        expected += 2
    return True


def left_children(tree: TreeMetaDataNode[DType.float32]) -> List[Int]:
    var out = List[Int](capacity=tree.num_nodes())
    for i in range(tree.num_nodes()):
        out.append(Int(tree.sparsetree[i].left_child_id))
    return out^


def count_leaves(tree: TreeMetaDataNode[DType.float32]) -> Int:
    """Leaves counted off the STRUCTURE (`left_child_id == -1`), never off
    `leaf_counter`. The counter is what the builder maintains, so checking
    the budget against it would be checking the budget against itself."""
    var n = 0
    for i in range(tree.num_nodes()):
        if tree.sparsetree[i].left_child_id == -1:
            n += 1
    return n


def min_leaves(forest: Forest) -> Int:
    var m = -1
    for t in range(len(forest.trees)):
        var c = count_leaves(forest.trees[t])
        if m < 0 or c < m:
            m = c
    return m


def max_leaves_of(forest: Forest) -> Int:
    var m = 0
    for t in range(len(forest.trees)):
        var c = count_leaves(forest.trees[t])
        if c > m:
            m = c
    return m


def forest_node_diffs(got: Forest, want: Forest) raises -> Int:
    """Nodes that differ, across the forest. A tree-count or node-count
    mismatch counts every node of both trees as differing."""
    if len(got.trees) != len(want.trees):
        return len(got.trees) + len(want.trees)
    var d = 0
    for t in range(len(got.trees)):
        if got.trees[t].num_nodes() != want.trees[t].num_nodes():
            d += got.trees[t].num_nodes() + want.trees[t].num_nodes()
            continue
        for i in range(got.trees[t].num_nodes()):
            if not (
                got.trees[t].sparsetree[i] == want.trees[t].sparsetree[i]
            ):
                d += 1
    return d


def bf_config(k: Int32) -> ExtraTreesConfig:
    """The classification config every fit arm below shares, with sklearn's
    best-first budget set. `max_features=all` so the two growth modes are
    compared on the SAME candidate columns per node and the difference
    between them cannot be a sampling difference."""
    var c = ExtraTreesConfig()
    c.n_estimators = FP_TREES
    c.max_depth = FP_DEPTH
    c.max_features_spec = MAX_FEATURES_ALL
    c.random_state = FP_SEED
    c.max_leaf_nodes = k
    return c^


def cuml_cap_config(k: Int32) -> ExtraTreesConfig:
    """The same config with cuML's cap instead of sklearn's budget: the SAME
    leaf ceiling reached by the depth-wise frontier. Claim 3's control."""
    var c = bf_config(k)
    c.max_leaf_nodes = -1
    c.max_leaves = k
    return c^




@fieldwise_init
struct Fitted(Movable):
    """A single host tree plus the buffers `Dataset` points into.

    `Dataset` holds raw pointers, and Mojo frees a `List` at its LAST USE, so
    the three lists have to outlive the fit and be returned with the tree.
    `tree_check.mojo` carries the same struct for the same reason.
    """

    var tree: TreeMetaDataNode[DType.float32]
    var x_col: List[Float32]
    var labels: List[Float32]
    var row_ids: List[Int32]


def fit_one(
    fixture: FixtureDataset,
    params: DecisionTreeParams,
    seed: UInt64,
    is_classification: Bool,
) raises -> Fitted:
    """ONE tree through the host best-first arm, on ITS OWN row list.

    A fresh `row_ids` per call is not tidiness: `train_*` partitions that
    list IN PLACE, so a second fit sharing it would start from the first
    fit's permutation and every arm below that compares two fits would be
    comparing two different problems.
    """
    var x_col = column_major(fixture)
    var labels = List[Float32]()
    for r in range(fixture.n_rows):
        if is_classification:
            labels.append(Float32(Int(fixture.label[r])))
        else:
            labels.append(fixture.y[r])
    var row_ids = List[Int32]()
    for r in range(fixture.n_rows):
        row_ids.append(Int32(r))
    var num_outputs = Int32(fixture.n_classes) if is_classification else Int32(1)
    var dataset = Dataset(
        rebind[MutPointer[Float32, MutUntrackedOrigin]](x_col.unsafe_ptr()),
        rebind[MutPointer[Float32, MutUntrackedOrigin]](labels.unsafe_ptr()),
        Int32(fixture.n_rows),
        Int32(fixture.n_cols),
        Int32(fixture.n_rows),
        Int32(fixture.n_cols),
        rebind[MutPointer[Int32, MutUntrackedOrigin]](row_ids.unsafe_ptr()),
        num_outputs,
    )
    var tree: TreeMetaDataNode[DType.float32]
    if is_classification:
        tree = train_classification_bestfirst(
            dataset, params, Int32(0), seed, Int32(fixture.n_classes),
            rescue=True,
        )
    else:
        tree = train_regression_bestfirst(
            dataset, params, Int32(0), seed,
            rescue=True,
        )
    return Fitted(tree^, x_col^, labels^, row_ids^)


def make_split(gain: Float32, n_left: Int32, colid: Int32) -> Split:
    """A candidate `split_not_valid` accepts at the defaults: a gain at or
    above `min_impurity_decrease = 0`, and both children non-empty."""
    return Split(Float32(0.5), colid, gain, n_left)


def admit_record(
    mut q: NodeQueue[DType.float32],
    idx: Int32,
    count: Int32,
    gain: Float32,
) raises -> Bool:
    """One synthetic frontier record. Only `bestfirst_expand` reads
    `node_instances`, and nothing here expands, so an item may name a node
    id the tree has not allocated."""
    var item = NodeWorkItem(idx, Int32(1), InstanceRange(Int32(0), count))
    return q.bestfirst_admit(
        item, make_split(gain, count // Int32(2), Int32(0)), Int32(0)
    )


def pop_order(mut q: NodeQueue[DType.float32]) raises -> List[Int32]:
    """Drain the frontier; node ids in pop order."""
    var out = List[Int32]()
    while len(q.frontier) > 0:
        out.append(q.bestfirst_pop().item.idx)
    return out^


def frontier_queue() raises -> NodeQueue[DType.float32]:
    """A queue whose frontier can be driven directly.

    `total_rows` is 1024, which is the denominator every key below is
    computed against, and `max_leaf_nodes` is large enough that
    `bestfirst_budget_left` never gates a pop -- so these arms measure the
    ORDER and only the order.
    """
    var p = DecisionTreeParams()
    p.max_depth = 8
    p.max_leaf_nodes = 1000
    return NodeQueue[DType.float32](p, Int32(1024), Int32(2), Int32(0))


def order_string(ids: List[Int32]) -> String:
    var s = String("[")
    for i in range(len(ids)):
        if i > 0:
            s += ","
        s += String(Int(ids[i]))
    return s + "]"


def run_checks() raises:
    comptime assert has_accelerator(), "the device arms need a GPU"
    var ctx = DeviceContext()
    var cells = 0

    print("[bestfirst] DEVIATION 466-469 on", ctx.name())

    var clf = hashed_classification(FP_SEED, FP_ROWS, FP_COLS, FP_CLASSES)
    var xc = column_major(clf)
    var lab = float_labels(clf)
    var reg = hashed_regression(FP_SEED, FP_ROWS, FP_COLS)
    var xr = column_major(reg)

    # =====================================================================
    # 1. THE MODE IS OFF BY DEFAULT
    # =====================================================================
    var default_fit = fit_extra_trees_classifier_reference(
        xc, lab, Int32(FP_ROWS), Int32(FP_COLS), Int32(FP_CLASSES),
        bf_config(-1),
    )
    var default_dev = fit_extra_trees_classifier_device(
        ctx, xc, lab, Int32(FP_ROWS), Int32(FP_COLS), Int32(FP_CLASSES),
        bf_config(-1),
    )
    # The property by hand, five and seven nodes. A queue: 0 -> 1, 2; then
    # 1 -> 3, 4; then 2 -> 5, 6. A best-first frontier whose node 2 has the
    # greater key: 0 -> 1, 2; then 2 -> 3, 4; then 1 -> 5, 6. A leaf between
    # two split nodes takes no number.
    var by_queue: List[Int] = [1, 3, 5, -1, -1, -1, -1]
    var by_key: List[Int] = [1, 5, 3, -1, -1, -1, -1]
    var leaf_between: List[Int] = [1, -1, 3, -1, -1]
    assert_true(level_ordered(by_queue), "a queue's numbering is level order")
    assert_true(level_ordered(leaf_between), "a leaf takes no number")
    assert_true(
        not level_ordered(by_key),
        "node 2 expanded before node 1 is not level order",
    )
    for t in range(len(default_fit.forest.trees)):
        assert_true(
            level_ordered(left_children(default_fit.forest.trees[t])),
            "the default host fit did not grow depth-wise",
        )
    for t in range(len(default_dev.forest.trees)):
        assert_true(
            level_ordered(left_children(default_dev.forest.trees[t])),
            "the default device fit did not grow depth-wise",
        )
    # and no leaf budget holds it: past the K the fits below stop at
    assert_true(
        min_leaves(default_fit.forest) > Int(K),
        "the default fit must grow past the budget of the fits below",
    )
    assert_true(
        forest_fingerprint(default_fit.forest)
        == forest_fingerprint(default_dev.forest),
        "the default device forest must be the default host forest, every"
        " node field and every leaf bit",
    )
    cells += 4

    # The reach-NEGATIVE for the same claim. The frontier IS the mode, so a
    # default fit must never put anything on it, and the SAME constructor
    # with the field set must.
    var pdef = DecisionTreeParams()
    pdef.max_depth = FP_DEPTH
    var qdef = NodeQueue[DType.float32](
        pdef, Int32(FP_ROWS), Int32(FP_CLASSES), Int32(0)
    )
    assert_true(
        not qdef.bestfirst_enabled(),
        "the default params must not select best-first growth",
    )
    assert_equal(
        len(qdef.frontier), 0, "the default queue's frontier starts empty"
    )
    assert_true(
        qdef.has_work(),
        "the default queue still puts the root on the FIFO frontier -- if"
        " this went red the two frontiers would have swapped roles",
    )
    var pbf = pdef.copy()
    pbf.max_leaf_nodes = 8
    var qbf = NodeQueue[DType.float32](
        pbf, Int32(FP_ROWS), Int32(FP_CLASSES), Int32(0)
    )
    assert_true(
        qbf.bestfirst_enabled(),
        "COMPLEMENT ARM: with max_leaf_nodes set, the SAME constructor must"
        " select the mode. If this and the assert above cannot disagree,"
        " the dispatch is not reading the field at all",
    )
    cells += 2

    # =====================================================================
    # 2. `max_leaf_nodes=k` YIELDS EXACTLY k LEAVES
    # =====================================================================
    var host_bf = fit_extra_trees_classifier_reference(
        xc, lab, Int32(FP_ROWS), Int32(FP_COLS), Int32(FP_CLASSES),
        bf_config(K),
    )
    assert_equal(
        min_leaves(host_bf.forest), Int(K),
        "host classification: every tree must have EXACTLY max_leaf_nodes"
        " leaves on a fixture this size",
    )
    assert_equal(
        max_leaves_of(host_bf.forest), Int(K),
        "host classification: and no tree may exceed it",
    )
    var dev_bf = fit_extra_trees_classifier_device(
        ctx, xc, lab, Int32(FP_ROWS), Int32(FP_COLS), Int32(FP_CLASSES),
        bf_config(K),
    )
    assert_equal(
        min_leaves(dev_bf.forest), Int(K),
        "device classification: exactly k",
    )
    assert_equal(
        max_leaves_of(dev_bf.forest), Int(K),
        "device classification: no tree exceeds k",
    )
    var rbase = bf_config(K)
    var rcfg = rbase.for_regression()
    var host_bfr = fit_extra_trees_regressor_reference(
        xr, reg.y, Int32(FP_ROWS), Int32(FP_COLS), rcfg
    )
    assert_equal(
        min_leaves(host_bfr.forest), Int(K), "host regression: exactly k"
    )
    var dev_bfr = fit_extra_trees_regressor_device(
        ctx, xr, reg.y, Int32(FP_ROWS), Int32(FP_COLS), rcfg
    )
    assert_equal(
        min_leaves(dev_bfr.forest), Int(K), "device regression: exactly k"
    )
    cells += 6

    # THE DEVICE ARM IS THE HOST ARM. `device_forest_check` makes this claim
    # for depth-wise growth; it has to be made again for the mode, because
    # the merged frontier now carries a priority queue per tree and a driver
    # that popped a different node would show here and nowhere else.
    assert_equal(
        forest_node_diffs(dev_bf.forest, host_bf.forest), 0,
        "the device best-first forest must be the host best-first forest,"
        " node for node",
    )
    cells += 1

    var pbudget = DecisionTreeParams()
    pbudget.max_depth = FP_DEPTH
    pbudget.max_leaf_nodes = K
    pbudget.max_features = 1.0
    var f_budget = fit_one(clf, pbudget, FP_SEED, True)
    assert_equal(
        count_leaves(f_budget.tree), Int(K),
        "the single-tree host arm honours the budget too",
    )
    # The budget is what stops the expansion: twice the budget, more leaves.
    var pmore = pbudget.copy()
    pmore.max_leaf_nodes = 2 * K
    var f_more = fit_one(clf, pmore, FP_SEED, True)
    assert_true(
        count_leaves(f_more.tree) > Int(K),
        "twice the budget did not grow the tree past the budget. Then the"
        " budget is not what stops the expansion and 'exactly k' above is"
        " measuring something else",
    )
    cells += 2

    # =====================================================================
    # 3. BEST-FIRST IS NOT DEPTH-WISE, AT THE SAME BUDGET
    # =====================================================================
    # The control is cuML's `max_leaves` at the SAME ceiling, which is the
    # only control that isolates the thing under test: both arms stop at k
    # leaves, so a difference in the tree is a difference in WHICH k nodes
    # were expanded and in what order, and cannot be a difference in size.
    var cap_fit = fit_extra_trees_classifier_reference(
        xc, lab, Int32(FP_ROWS), Int32(FP_COLS), Int32(FP_CLASSES),
        cuml_cap_config(K),
    )
    assert_equal(
        max_leaves_of(cap_fit.forest), Int(K),
        "the control arm must reach the SAME leaf ceiling, or the two"
        " forests would differ for a reason that is not the ORDER",
    )
    var mode_diff = forest_node_diffs(host_bf.forest, cap_fit.forest)
    assert_true(
        mode_diff > 0,
        "best-first and depth-wise produced the SAME forest at the same"
        " leaf budget. Then the priority queue decides nothing and the"
        " mode is accepted rather than load bearing",
    )
    print("    best-first vs cuML cap:", mode_diff, "nodes differ")
    cells += 2

    # =====================================================================
    # 4. THE TIE RULE AND THE KEY, AT THE FRONTIER
    # =====================================================================
    # (a) TWO EQUAL KEYS. Same count, same gain, different node ids: the
    #     smallest id pops first.
    var qt = frontier_queue()
    assert_true(
        admit_record(qt, Int32(9), Int32(64), Float32(0.25)), "admit 9"
    )
    assert_true(
        admit_record(qt, Int32(4), Int32(64), Float32(0.25)), "admit 4"
    )
    assert_true(
        admit_record(qt, Int32(7), Int32(64), Float32(0.25)), "admit 7"
    )
    var ord_tie = pop_order(qt)
    assert_equal(len(ord_tie), 3, "three records in, three out")
    assert_equal(
        Int(ord_tie[0]), 4, "equal keys: the SMALLEST node id pops first"
    )
    assert_equal(Int(ord_tie[1]), 7, "then 7")
    assert_equal(Int(ord_tie[2]), 9, "then 9")
    print("    tie order", order_string(ord_tie))
    # A LATER node with the greater key goes first: 0.25 x 128 / 1024 =
    # 0.03125 against 0.25 x 64 / 1024 = 0.015625. An order of arrival (the
    # keys ignored) pops 4.
    var ql = frontier_queue()
    _ = admit_record(ql, Int32(4), Int32(64), Float32(0.25))
    _ = admit_record(ql, Int32(9), Int32(128), Float32(0.25))
    var ord_later = pop_order(ql)
    assert_equal(
        Int(ord_later[0]), 9, "the greater key pops first, whatever its node id"
    )
    cells += 3

    # (b) THE SCALING IS LOAD BEARING. A big node with a small gain against
    #     a small node with a big gain, built so the two orders disagree:
    #       big:   800 of 1024 rows, gain 0.10  ->  improvement 0.078125
    #       small:  16 of 1024 rows, gain 0.90  ->  improvement 0.0140625
    #     On the RAW gain the small node wins; on sklearn's improvement the
    #     big one does. That is exactly what `impurity_improvement`'s
    #     `w_node / w_total` factor is for.
    var k_big = frontier_key(Float32(0.10), Int64(800), Int64(1024))
    var k_small = frontier_key(Float32(0.90), Int64(16), Int64(1024))
    assert_true(
        k_big > k_small,
        "the scaled-key fixture is not built as described: the BIG node"
        " must win on the improvement",
    )
    assert_true(
        Float32(0.90) > Float32(0.10),
        "and the SMALL node must win on the raw gain",
    )
    var qk = frontier_queue()
    _ = admit_record(qk, Int32(2), Int32(800), Float32(0.10))
    _ = admit_record(qk, Int32(3), Int32(16), Float32(0.90))
    var ord_key = pop_order(qk)
    assert_equal(
        Int(ord_key[0]), 2,
        "the frontier must pop by sklearn's IMPROVEMENT, which is the gain"
        " scaled by the node's share of the tree's rows",
    )
    cells += 3

    # (c) AN INVALID SPLIT IS NOT ADMITTED. Their `is_leaf` frontier records
    #     have no counterpart here (DEVIATION BLOCK 466), so the rule that
    #     keeps such nodes off the heap has to hold, and its complement has
    #     to fire on the SAME node with a valid split.
    var qv = frontier_queue()
    var bad_item = NodeWorkItem(
        Int32(5), Int32(1), InstanceRange(Int32(0), Int32(32))
    )
    assert_true(
        not qv.bestfirst_admit(
            bad_item, make_split(Float32(0.5), Int32(0), Int32(0)), Int32(0)
        ),
        "a split with an EMPTY left child must be refused admission",
    )
    assert_equal(len(qv.frontier), 0, "and must leave the frontier empty")
    assert_true(
        qv.bestfirst_admit(
            bad_item, make_split(Float32(0.5), Int32(16), Int32(0)), Int32(0)
        ),
        "COMPLEMENT ARM: the SAME node with a VALID split must be admitted,"
        " or the arm above passes because nothing is ever admitted",
    )
    cells += 2

    # =====================================================================
    # 5. REGRESSION GROWS BEST-FIRST TOO. Reach is per branch, and
    #    `train_regression_bestfirst` is a separate function body.
    # =====================================================================
    var preg = DecisionTreeParams()
    preg.max_depth = FP_DEPTH
    preg.max_leaf_nodes = K
    preg.max_features = 1.0
    preg.split_criterion = Int32(CRITERION_MSE)
    var f_reg = fit_one(reg, preg, FP_SEED, False)
    assert_equal(
        count_leaves(f_reg.tree), Int(K),
        "the regression best-first arm honours the budget",
    )
    cells += 1

    print("bestfirst: ", cells, "cells")
    print("bestfirst_check: PASS")

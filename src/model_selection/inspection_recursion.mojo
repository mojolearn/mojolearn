# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""partial_dependence(method='recursion') (audit w707a, 2026-12-23; docs/plans/OPEN_WORK_0.9.2.md section F):
scikit-learn 1.9.1's weighted traversal of the fitted trees (sklearn/tree/_tree.pyx `compute_partial_dependence`,
ensemble/_forest.py and _gb.py `_compute_partial_dependence_recursion`) for DecisionTreeRegressor,
RandomForestRegressor and the four gradient-boosting classes. At a node that splits on one of the features the grid
point takes its own side; at any other node both sides are taken, each with the share of the node's training weight
that went there; the answer is the weighted sum of the leaves reached.

THE NODE WEIGHTS ARE WHAT THE FIT KEPT ANYWAY, no fit computes anything for this: a forest's or tree's node counts
(FM_BLOCK_NODE_COUNTS, only their ratios within a tree are used), a boosting model's leaf weights (the model text's
`weight` records, summed up each tree here).

ONE BODY, float64, ON EVERY COLUMN: divisions, pinned products and sums in one fixed order, the trees in the model's
order. Two passes: per tree, once, over the host's cores, each node's weighted mean leaf value and whether a split on one
of the features lies below it (`recursion_prepare`: over model structure, a node after its children); then (lane w830) per
grid point and tree a walk that stops at a node without one, so a point visits the features' splits, not every node
(core/tree_walk_average.mojo: a kernel on a GPU library, the same body over the cores on the CPU one).
"""
from std.memory import bitcast, unsafe_memcpy
from checks.numerics import identical_mul64
from core.archive_member_common import archive_block
from core.device_route import DeviceRoute
from core.host_parallel import host_parallelize
from core.io.io_inspection import member_device_tree_walk
from core.tree_walk_average import tree_walk_host
from core.abi.abi_core import MEMBER_BLOCK_FAMILY, MemberMatrix, MemberPlan
from core.member_dtypes import MEMBER_F32, MEMBER_I32
from core.member_families import MEMBER_FAMILY_GBDT
from ensemble.forest_member_flags import FM_BLOCK_NODE_COUNTS
from gbdt.fit_request import gbdt_string_at
from gbdt.trees_gbdt_metadata import gbdt_decision_trees

comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]

#: gbdt/gbdt_member.mojo GB_BLOCK_MODEL_TEXT
comptime _GB_MODEL_TEXT = MEMBER_BLOCK_FAMILY + 8

comptime RECURSION_TYPES = (
    "ValueError: Only the following estimators support the 'recursion' method: GradientBoostingClassifier, "
    "GradientBoostingRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor, "
    "HistGradientBoostingRegressor, DecisionTreeRegressor, RandomForestRegressor. Try using method='brute'."
)


def recursion_serves(name: String) -> Bool:
    """The classes scikit-learn's 'recursion' takes (ExtraTreeRegressor is its DecisionTreeRegressor subclass)."""
    return (name == "DecisionTreeRegressor" or name == "ExtraTreeRegressor" or name == "RandomForestRegressor"
            or name == "GradientBoostingClassifier" or name == "GradientBoostingRegressor"
            or name == "HistGradientBoostingClassifier" or name == "HistGradientBoostingRegressor")


struct RecursionTrees(Movable):
    """The fitted trees in the TREE family's layout (node 0 a tree's root, `x[colid] <= quesval` to `left`, else
    `left + 1`; -1 a leaf; a child after its parent) with every node's training weight; `mean` each node's weighted
    mean leaf value (nodes x width) and `below` 1 where a split on one of the features lies at or under it."""
    var offsets: List[Int32]
    var colid: List[Int32]
    var quesval: List[Float32]
    var left: List[Int32]
    var weight: List[Float64]
    var mean: List[Float64]
    var below: List[UInt8]
    #: the left child's share of each inner node's weight (`_share`), and the levels of the deepest tree
    var share: List[Float64]
    var levels: Int
    var width: Int
    #: the columns the answer has: `width` (a boosting classifier of three classes or more holds one a class)
    var outputs: Int
    #: a forest's answer is its trees' average
    var divisor: Float64

    def __init__(out self):
        self.offsets = List[Int32]()
        self.colid = List[Int32]()
        self.quesval = List[Float32]()
        self.left = List[Int32]()
        self.weight = List[Float64]()
        self.mean = List[Float64]()
        self.below = List[UInt8]()
        self.share = List[Float64]()
        self.levels = 1
        self.width = 1
        self.outputs = 1
        self.divisor = 1.0


def _view(plan: MemberPlan, state: Int, block: Int, est: String, dtype: Int, what: String) raises -> MemberMatrix:
    """One dense block of the fitted state, its dtype checked (no copy)."""
    var view = archive_block(plan, state, block, est)
    if not view.given() or view.dtype != dtype or view.offset != 0 or (view.rows > 1 and view.stride != view.cols):
        raise Error("RuntimeError: mojolearn core: " + est + "'s " + what + " are not the block partial_dependence reads")
    return view


def _ints(view: MemberMatrix) -> List[Int32]:
    var out = List[Int32](length=view.rows * view.cols, fill=Int32(0))
    unsafe_memcpy(dest=out.unsafe_ptr(), src=_I32P(unsafe_from_address=view.data), count=len(out))
    return out^


def recursion_trees(plan: MemberPlan, state: Int, name: String) raises -> RecursionTrees:
    """The fitted trees of `name` with their node weights and leaf values, once per call. A model saved before its
    file held them is refused with an AttributeError."""
    var s = RecursionTrees()
    if plan.family == MEMBER_FAMILY_GBDT:
        var text = archive_block(plan, state, _GB_MODEL_TEXT, name)
        var nbytes = text.rows * text.cols
        while nbytes > 0 and _U8P(unsafe_from_address=text.data)[unsafe_offset=nbytes - 1] == 0:  # small-loop(the text's NUL end)
            nbytes -= 1
        # the leaf values as the model adds them: scikit-learn's hold the value before the learning rate and its sum is
        # multiplied by it; the constant the boosting starts from is left out, as there
        var trees = gbdt_decision_trees(gbdt_string_at(text.data, nbytes), Float32(1.0), True)
        if len(trees.leaf_weight) == 0:
            raise Error("AttributeError: this " + name + " holds no training node weights (a model file saved before "
                        + "they were kept): fit it again, or use method='brute'")
        s.width = trees.dim
        # (lane w1067) a boosting classifier of three classes or more holds one score column a class, each class's own
        # trees in it: the answer's columns are the model's (it held a column fewer, and a column of zeros was added
        # for the last class)
        s.outputs = trees.dim
        swap(s.offsets, trees.offsets)
        swap(s.colid, trees.colid)
        swap(s.quesval, trees.quesval)
        swap(s.left, trees.left)
        var nodes = len(s.colid)
        s.weight = List[Float64](length=nodes, fill=0.0)
        s.mean = List[Float64](length=nodes * s.width, fill=0.0)
        for t in range(len(s.offsets) - 1):  # driver-loop: over the model's trees (their leaves' weights placed)
            for i in range(Int(trees.leaf_offsets[t]), Int(trees.leaf_offsets[t + 1])):  # small-loop(the tree's leaves)
                s.weight[Int(s.offsets[t]) + Int(trees.leaf_node[i])] = trees.leaf_weight[i]
        for i in range(nodes * s.width):  # driver-loop: over the leaf values (model data)
            s.mean[i] = Float64(trees.value[i])
        return s^
    s.offsets = _ints(_view(plan, state, MEMBER_BLOCK_FAMILY, name, MEMBER_I32, "tree offsets"))
    s.colid = _ints(_view(plan, state, MEMBER_BLOCK_FAMILY + 1, name, MEMBER_I32, "split columns"))
    var thresholds = _view(plan, state, MEMBER_BLOCK_FAMILY + 2, name, MEMBER_F32, "split values")
    s.left = _ints(_view(plan, state, MEMBER_BLOCK_FAMILY + 3, name, MEMBER_I32, "child links"))
    var nodes = len(s.colid)
    if thresholds.rows * thresholds.cols != nodes or len(s.left) != nodes or len(s.offsets) < 2 or nodes < 1:
        raise Error("RuntimeError: mojolearn core: " + name + "'s tree arrays differ in length")
    s.quesval = List[Float32](length=nodes, fill=Float32(0))
    unsafe_memcpy(dest=s.quesval.unsafe_ptr(), src=_F32P(unsafe_from_address=thresholds.data), count=nodes)
    var leaves = _view(plan, state, MEMBER_BLOCK_FAMILY + 4, name, MEMBER_F32, "leaf values")
    var k = leaves.rows * leaves.cols // nodes
    if k < 1 or leaves.rows * leaves.cols != nodes * k:
        raise Error("RuntimeError: mojolearn core: " + name + "'s leaf values differ from its nodes")
    # scikit-learn's traversal of a tree of several outputs reads its first one
    s.mean = List[Float64](length=nodes, fill=0.0)
    var values = _F32P(unsafe_from_address=leaves.data)
    for i in range(nodes):  # driver-loop: over tree nodes (the forest's)
        s.mean[i] = Float64(values[unsafe_offset=i * k])
    var counts = _view(plan, state, FM_BLOCK_NODE_COUNTS, name, MEMBER_I32, "node counts")
    if counts.rows * counts.cols != nodes:
        raise Error("RuntimeError: mojolearn core: " + name + "'s node counts differ from its nodes")
    s.weight = List[Float64](length=nodes, fill=0.0)
    var held = _I32P(unsafe_from_address=counts.data)
    for i in range(nodes):  # driver-loop: over tree nodes (the forest's)
        s.weight[i] = Float64(Int(held[unsafe_offset=i]))
    s.divisor = Float64(len(s.offsets) - 1)
    return s^


@always_inline
def _share(left: Float64, right: Float64) -> Float64:
    """The left child's share of its parent's training weight. Neither child of a node of a boosting classifier's
    shared tree may hold a row (every node of a level has the same split): the two then count alike."""
    var total = left + right
    return left / total if total > 0.0 else 0.5


def recursion_prepare(mut s: RecursionTrees, features: List[Int], boosting: Bool) raises:
    """Each node's weighted mean leaf value and the marks of the features' splits, children before parents; one host
    task a tree. `boosting`: the inner nodes' weights are their leaves' (the text holds the leaves')."""
    var trees = len(s.offsets) - 1
    var off = _I32P(unsafe_from_address=Int(s.offsets.unsafe_ptr()))
    var col = _I32P(unsafe_from_address=Int(s.colid.unsafe_ptr()))
    var lef = _I32P(unsafe_from_address=Int(s.left.unsafe_ptr()))
    var w = _F64P(unsafe_from_address=Int(s.weight.unsafe_ptr()))
    var mean = _F64P(unsafe_from_address=Int(s.mean.unsafe_ptr()))
    s.below = List[UInt8](length=len(s.colid), fill=UInt8(0))
    var below = _U8P(unsafe_from_address=Int(s.below.unsafe_ptr()))
    var wanted = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(features.unsafe_ptr()))
    var nf = len(features)
    var width = s.width
    var bad = List[Int32](length=max(trees, 1), fill=Int32(0))
    var bad_p = _I32P(unsafe_from_address=Int(bad.unsafe_ptr()))
    s.share = List[Float64](length=len(s.colid), fill=0.5)
    var shares = _F64P(unsafe_from_address=Int(s.share.unsafe_ptr()))
    var levels = List[Int32](length=max(trees, 1), fill=Int32(1))
    var levels_p = _I32P(unsafe_from_address=Int(levels.unsafe_ptr()))

    def fold(t: Int) {imm off, imm col, imm lef, imm w, imm mean, imm below, imm wanted, imm nf, imm width, imm bad_p,
                       imm boosting, imm shares, imm levels_p}:
        var base = Int(off[unsafe_offset=t])
        var size = Int(off[unsafe_offset=t + 1]) - base
        var under = List[Int32](length=max(size, 1), fill=Int32(1))  # the levels at and under each node
        for back in range(size):  # driver-loop: over tree nodes (one tree's, the last first)
            var i = size - 1 - back
            var l = Int(lef[unsafe_offset=base + i])
            if l < 0:
                continue
            if l <= i or l + 1 >= size:
                bad_p[unsafe_offset=t] = 1
                return
            var at = base + i
            var a = base + l
            var share = _share(w[unsafe_offset=a], w[unsafe_offset=a + 1])
            shares[unsafe_offset=at] = share
            under[i] = max(under[l], under[l + 1]) + 1
            if boosting:
                w[unsafe_offset=at] = w[unsafe_offset=a] + w[unsafe_offset=a + 1]
            for k in range(width):  # small-loop(the leaf's columns)
                mean[unsafe_offset=at * width + k] = (identical_mul64(share, mean[unsafe_offset=a * width + k])
                                        + identical_mul64(1.0 - share, mean[unsafe_offset=(a + 1) * width + k]))
            var mark = below[unsafe_offset=a] | below[unsafe_offset=a + 1]
            for j in range(nf):  # small-loop(the features)
                if wanted[unsafe_offset=j] == Int(col[unsafe_offset=at]):
                    mark = UInt8(1)
            below[unsafe_offset=at] = mark
        levels_p[unsafe_offset=t] = under[0]

    if trees > 0:
        host_parallelize(fold, trees)
    _ = len(features)  # the tasks read it through its address
    s.levels = 1
    for t in range(trees):  # small-loop(two words a tree)
        s.levels = max(s.levels, Int(levels[t]))
        if bad[t] != 0:
            raise Error("RuntimeError: mojolearn core: tree " + String(t) + " of the model links a child before its "
                        + "parent")


def recursion_average(s: RecursionTrees, features: List[Int], grid: List[Float64], points: Int, on_device: Bool,
                      route: DeviceRoute) raises -> List[Float64]:
    """The partial dependence at every grid point (`grid` points x features, compared as float32, scikit-learn's cast):
    outputs x points float64. core/tree_walk_average.mojo walks the trees, one unit a (point, tree): one thread each on
    `route`'s device (`on_device`), else over the host's cores."""
    var nf = len(features)
    var trees = len(s.offsets) - 1
    var out = List[Float64](length=max(s.outputs * points, 1), fill=0.0)
    if points < 1 or trees < 1:
        return out^
    var wanted = List[Int32](capacity=nf)
    for j in range(nf):  # small-loop(the features)
        wanted.append(Int32(features[j]))
    var coords = List[Float32](capacity=points * nf)
    for i in range(points * nf):  # native data loop (the grid's coordinates in the trees' type)
        coords.append(Float32(grid[i]))
    var found = List[Float64](length=points * s.width, fill=0.0)
    var at: List[Int] = [
        Int(s.offsets.unsafe_ptr()), Int(s.colid.unsafe_ptr()), Int(s.quesval.unsafe_ptr()), Int(s.left.unsafe_ptr()),
        Int(s.share.unsafe_ptr()), Int(s.mean.unsafe_ptr()), Int(s.below.unsafe_ptr()), Int(wanted.unsafe_ptr()),
        Int(coords.unsafe_ptr()), Int(found.unsafe_ptr()),
    ]
    var cap = s.levels + 1
    var divisor = bitcast[DType.uint64](s.divisor)
    if on_device:
        member_device_tree_walk(route, at, trees, len(s.colid), s.width, nf, points, cap, divisor)
    else:
        tree_walk_host(at, trees, len(s.colid), s.width, nf, points, cap, divisor, at[9])
    for g in range(points):  # native data loop (the RESULT's axis order: the outputs, then the grid)
        for k in range(s.width):  # small-loop(the leaf's columns)
            out[k * points + g] = found[g * s.width + k]
    _ = len(wanted)  # the walk read these through their addresses
    _ = len(coords)
    _ = len(s.offsets)
    _ = len(s.colid)
    _ = len(s.quesval)
    _ = len(s.left)
    _ = len(s.share)
    _ = len(s.mean)
    _ = len(s.below)
    return out^

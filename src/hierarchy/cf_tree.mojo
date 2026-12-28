# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""BIRCH'S CLUSTERING FEATURE TREE (lane w735, 2026-12-23; scikit-learn 1.9.1 sklearn/cluster/_birch.py `_CFNode`,
`_CFSubcluster`, `_split_node`): the host structure Birch.fit and partial_fit grow row by row
(hierarchy/hierarchy_member.mojo `_birch_fit`).

THE INSERTION IS SEQUENTIAL BY DEFINITION, AND RUNS ON THE HOST ON EVERY COLUMN (decided again by lane w748,
2026-12-23, after Andrew's "ensure that we aren't silently substituting CPU computation when GPU execution is
requested"; the earlier brief's "host structure by nature" was withdrawn, so the reason is stated in full). BIRCH's
result is defined by the order of the rows: each row is put into the tree the rows before it left. Which subcluster
it meets, whether that one takes it (its radius WITH the row against the threshold) and whether a node splits all
depend on them. No faithful parallel insertion exists: two rows put in at once would each be judged against a tree
without the other, and whenever both reach one subcluster (the common case: that is what a cluster is) the second's
radius test, the centroid the third row is compared with and every later split differ from the sequential tree's; a
batch whose rows all fall in different leaves cannot be known before the walks that decide it, and the walks of one
row read at most (depth x branching_factor) centroids of d float64 values, changed by the row before: nothing in it
is independent of order, and nothing in it is float32 work a GPU kernel of this library could give the same bits for
(the sums are Float64, which a GPU of the contract does not have). What is NOT order-dependent already runs on the
column: the global clustering of the subclusters (AgglomerativeClustering's body, or another clusterer's fit), the
labels, predict and the distances of transform (the x_cluster entry, on the device of a GPU library).
NEVER SILENT: a GPU library's fit adds the notice MEMBER_NOTICE_HOST_RAN with the part HOST_RAN_PART_CF_TREE
(hierarchy/hierarchy_member.mojo `_birch_fit`), in plain words, once per fit: the insertion ran on the CPU for this
GPU request, and why (the one sentence of every family for that fact: core/host_ran.mojo `host_ran_text`).

THE STRUCTURE. A node holds up to branching_factor subclusters (one more for the moment before it splits). A subcluster
is its row count, the sum of its rows' squared norms, their linear sum and its centroid (the linear sum over the count);
in an inner node it also names the child node whose subclusters it covers. The leaves are linked in order: the
subclusters of the model are the leaves' subclusters, leaf by leaf.

ONE ROW (`insert`):
  - from the root down, the subcluster whose centroid is nearest (squared euclidean, the lowest on a tie);
  - in the leaf, that subcluster takes the row if its radius with the row stays within the threshold, the squared radius
    being (sum of squared norms) / count - |centroid|^2; otherwise the row starts a subcluster of its own;
  - a leaf left with more than branching_factor subclusters splits: the two subclusters farthest apart (the first such
    pair in row-major order) are the seeds, every other goes with the nearer seed (the second on a tie), and the parent's
    subcluster is replaced by the two halves' sums, which may split the parent in turn, up to a new root;
  - every ancestor above the last split adds the row to the subcluster it went through.

THE ARITHMETIC is Float64 with one fixed order: a squared distance and a centroid's squared norm fold their terms into eight
lanes by fused multiply-adds (one rounding a term, the same on every CPU), then the lanes in order, then the tail; a row's
own squared norm folds its terms in order. scikit-learn
finds the nearest centroid by |c|^2 - 2 x.c and works in X's own dtype (float32 rows sum in float32); the distance taken
by difference here is the same quantity without that cancellation.

A split reuses the split node's number for its first half and makes one node for the second, so leaf 0 is always the first
leaf. The lists below are the state's whole tree (a model saved and loaded, or restored in another process, goes on
from it): the centroids are rebuilt from the sums (`rebuild`).

POINTERS (audit w735a). The words are lists read by index everywhere but in the loops that run over the features for every
row and every subcluster it is compared with: `_square_gap`, `_square_mean` and `_add_row` load and store through a
pointer, because an index there is a bounds check per feature (and a list has no eight-lane load), and `insert` reads the
caller's row. The split's, the parent's and the restored state's sums run by index.
"""
from std.math import fma
from checks.numerics import identical_mul64

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _P64 = MutPointer[Float64, MutAnyOrigin]
#: the lanes of a fold (module note)
comptime _LANES = 8
#: a node's words before its subclusters' children: how many it holds, 1 for a leaf, the next leaf (-1 none)
comptime CF_NODE_HEAD = 3
#: a subcluster's words before its linear sum: its row count, the sum of its rows' squared norms
comptime CF_ENTRY_HEAD = 2
#: the subclusters a node has room for at first (a larger branching_factor's nodes are widened when one fills up)
comptime _FIRST_ROOM = 64


@always_inline
def _square_gap(a: _P64, b: _P64, d: Int) -> Float64:
    """The squared euclidean distance of the d values at `a` and at `b` (the module note's fold)."""
    var acc = SIMD[DType.float64, _LANES](0)
    var j = 0
    while j + _LANES <= d:
        var gap = a.unsafe_load[width=_LANES](j) - b.unsafe_load[width=_LANES](j)
        acc = fma(gap, gap, acc)
        j += _LANES
    var total = acc[0]
    comptime for lane in range(1, _LANES):
        total += acc[lane]
    while j < d:
        var gap = a.unsafe_load(j) - b.unsafe_load(j)
        total = fma(gap, gap, total)
        j += 1
    return total


@always_inline
def _square_mean(sums: _P64, row: _P64, count: Float64, d: Int) -> Float64:
    """The squared norm of (sums + row) / count (the module note's fold)."""
    var acc = SIMD[DType.float64, _LANES](0)
    var j = 0
    while j + _LANES <= d:
        var mean = (sums.unsafe_load[width=_LANES](j) + row.unsafe_load[width=_LANES](j)) / count
        acc = fma(mean, mean, acc)
        j += _LANES
    var total = acc[0]
    comptime for lane in range(1, _LANES):
        total += acc[lane]
    while j < d:
        var mean = (sums.unsafe_load(j) + row.unsafe_load(j)) / count
        total = fma(mean, mean, total)
        j += 1
    return total


struct CfTree(Copyable, Movable, Defaultable):
    var features: Int
    #: branching_factor: a node with more subclusters splits
    var limit: Int
    #: the subclusters every node has room for (at most limit + 1)
    var room: Int
    var root: Int
    #: the nodes in use, and the nodes the lists have room for
    var made: Int
    var held: Int
    var radius2: Float64
    #: per node CF_NODE_HEAD words, then `room` child numbers (-1 in a leaf)
    var nodes: List[Int32]
    #: per node `room` subclusters of CF_ENTRY_HEAD + features words
    var sums: List[Float64]
    #: per node `room` centroids of `features` words
    var means: List[Float64]
    # scratch of one insertion, kept from row to row
    var row: List[Float64]
    var path_nodes: List[Int]
    var path_entries: List[Int]

    def __init__(out self):
        self.features = 0
        self.limit = 0
        self.room = 0
        self.root = 0
        self.made = 0
        self.held = 0
        self.radius2 = 0.0
        self.nodes = List[Int32]()
        self.sums = List[Float64]()
        self.means = List[Float64]()
        self.row = List[Float64]()
        self.path_nodes = List[Int]()
        self.path_entries = List[Int]()

    def start(mut self, features: Int, branching_factor: Int, threshold: Float64):
        """An empty tree: one leaf with no subcluster."""
        self.features = features
        self.limit = branching_factor
        self.room = min(branching_factor + 1, _FIRST_ROOM)
        self.root = 0
        self.made = 0
        self.held = 0
        self.radius2 = identical_mul64(threshold, threshold)
        self.nodes = List[Int32]()
        self.sums = List[Float64]()
        self.means = List[Float64]()
        self.row = List[Float64](length=features, fill=0.0)
        _ = self._node(Int32(1))

    # ---- layout
    @always_inline
    def _node_at(self, node: Int) -> Int:
        return node * (CF_NODE_HEAD + self.room)

    @always_inline
    def _count(self, node: Int) -> Int:
        return Int(self.nodes[self._node_at(node)])

    @always_inline
    def _sum_at(self, node: Int, entry: Int) -> Int:
        return (node * self.room + entry) * (CF_ENTRY_HEAD + self.features)

    @always_inline
    def _mean_at(self, node: Int, entry: Int) -> Int:
        return (node * self.room + entry) * self.features

    @always_inline
    def _means(mut self) -> _P64:
        return self.means.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    @always_inline
    def _sums(mut self) -> _P64:
        return self.sums.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    @always_inline
    def _row(mut self) -> _P64:
        return self.row.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def _node(mut self, leaf: Int32) -> Int:
        """A new node with no subcluster. The lists grow to twice the nodes, so a tree's nodes cost their own words."""
        if self.made == self.held:
            self.held = max(2 * self.held, 1)
            var slots = self.held * self.room
            self.nodes.resize(self.held * (CF_NODE_HEAD + self.room), Int32(-1))
            self.sums.resize(slots * (CF_ENTRY_HEAD + self.features), 0.0)
            self.means.resize(slots * self.features, 0.0)
        var node = self.made
        self.made += 1
        var at = self._node_at(node)
        self.nodes[at] = Int32(0)
        self.nodes[at + 1] = leaf
        self.nodes[at + 2] = Int32(-1)
        return node

    def _widen(mut self):
        """Room for twice the subclusters in every node (never more than branching_factor + 1), the same nodes."""
        var wider = CfTree()
        wider.features = self.features
        wider.room = min(2 * self.room, self.limit + 1)
        var per = CF_ENTRY_HEAD + self.features
        wider.nodes = List[Int32](length=self.held * (CF_NODE_HEAD + wider.room), fill=Int32(-1))
        wider.sums = List[Float64](length=self.held * wider.room * per, fill=0.0)
        wider.means = List[Float64](length=self.held * wider.room * self.features, fill=0.0)
        for node in range(self.made):
            var old = self._node_at(node)
            var new = wider._node_at(node)
            var count = Int(self.nodes[old])
            for w in range(CF_NODE_HEAD + count):
                wider.nodes[new + w] = self.nodes[old + w]
            var from_sum = self._sum_at(node, 0)
            var to_sum = wider._sum_at(node, 0)
            for w in range(count * per):
                wider.sums[to_sum + w] = self.sums[from_sum + w]
            var from_mean = self._mean_at(node, 0)
            var to_mean = wider._mean_at(node, 0)
            for w in range(count * self.features):
                wider.means[to_mean + w] = self.means[from_mean + w]
        self.room = wider.room
        swap(self.nodes, wider.nodes)
        swap(self.sums, wider.sums)
        swap(self.means, wider.means)

    # ---- one subcluster
    def _set_mean(mut self, node: Int, entry: Int):
        """The subcluster's centroid from its linear sum (a split's parent, a restored state)."""
        var from_at = self._sum_at(node, entry)
        var to_at = self._mean_at(node, entry)
        var count = self.sums[from_at]
        for j in range(self.features):
            self.means[to_at + j] = self.sums[from_at + CF_ENTRY_HEAD + j] / count

    def _add_row(mut self, node: Int, entry: Int, norm: Float64):
        """The row in `row` (its squared norm `norm`) into a subcluster, whose centroid follows in the same pass."""
        var at = self._sum_at(node, entry)
        var count = self.sums[at] + 1.0
        self.sums[at] = count
        self.sums[at + 1] += norm
        var sums = self._sums().unsafe_offset(at).unsafe_offset(CF_ENTRY_HEAD)
        var means = self._means().unsafe_offset(self._mean_at(node, entry))
        var row = self._row()
        var d = self.features
        # each word by itself, so eight lanes give the words one gives (audit w761: one lane before, at every level of
        # the tree for every row)
        var j = 0
        while j + _LANES <= d:
            var total = sums.unsafe_load[width=_LANES](j) + row.unsafe_load[width=_LANES](j)
            sums.unsafe_store[width=_LANES](j, total)
            means.unsafe_store[width=_LANES](j, total / count)
            j += _LANES
        while j < d:
            var total = sums.unsafe_load(j) + row.unsafe_load(j)
            sums.unsafe_store(j, total)
            means.unsafe_store(j, total / count)
            j += 1

    def _open(mut self, node: Int, child: Int32) -> Int:
        """One more subcluster of `node`, empty, over `child` (-1 in a leaf); its number."""
        if self._count(node) == self.room:
            self._widen()
        var at = self._node_at(node)
        var entry = Int(self.nodes[at])
        self.nodes[at] = Int32(entry + 1)
        self.nodes[at + CF_NODE_HEAD + entry] = child
        var from_at = self._sum_at(node, entry)
        for w in range(CF_ENTRY_HEAD + self.features):
            self.sums[from_at + w] = 0.0
        return entry

    def _cover(mut self, node: Int, entry: Int, child: Int):
        """The subcluster `entry` of `node` as the sum of its child node's subclusters, in their order."""
        var at = self._sum_at(node, entry)
        var per = CF_ENTRY_HEAD + self.features
        for w in range(per):
            self.sums[at + w] = 0.0
        for e in range(self._count(child)):
            var from_at = self._sum_at(child, e)
            for w in range(per):
                self.sums[at + w] += self.sums[from_at + w]
        self._set_mean(node, entry)

    def _nearest(mut self, node: Int) -> Int:
        """The subcluster of `node` whose centroid is nearest to `row` (the lowest on a tie)."""
        var d = self.features
        var means = self._means().unsafe_offset(self._mean_at(node, 0))
        var row = self._row()
        var best = 0
        var least = _square_gap(means, row, d)
        for e in range(1, self._count(node)):
            var gap = _square_gap(means.unsafe_offset(e * d), row, d)
            if gap < least:
                least = gap
                best = e
        return best

    # ---- the split
    def _split(mut self, node: Int) -> Int:
        """`_split_node`: `node` keeps the subclusters nearer to the first seed (that seed always), the answer is the new
        node of the others, the next leaf after `node` when they are leaves."""
        var d = self.features
        var count = self._count(node)
        var means = self._means().unsafe_offset(self._mean_at(node, 0))
        var first = 0
        var second = 0
        var widest = 0.0
        for i in range(count):
            for j in range(i + 1, count):
                var gap = _square_gap(means.unsafe_offset(i * d), means.unsafe_offset(j * d), d)
                if gap > widest:
                    widest = gap
                    first = i
                    second = j
        var keep = List[Bool](length=count, fill=False)
        for e in range(count):
            keep[e] = e == first or (_square_gap(means.unsafe_offset(first * d), means.unsafe_offset(e * d), d)
                                     < _square_gap(means.unsafe_offset(second * d), means.unsafe_offset(e * d), d))
        var at = self._node_at(node)
        var leaf = self.nodes[at + 1]
        var other = self._node(leaf)
        # `_node` may have moved the lists: every address below is taken after it
        var other_at = self._node_at(other)
        if leaf == Int32(1):
            self.nodes[other_at + 2] = self.nodes[at + 2]
            self.nodes[at + 2] = Int32(other)
        var per = CF_ENTRY_HEAD + d
        var stayed = 0
        var moved = 0
        for e in range(count):
            var to = node if keep[e] else other
            var place = stayed if keep[e] else moved
            if to != node or place != e:
                self.nodes[self._node_at(to) + CF_NODE_HEAD + place] = self.nodes[at + CF_NODE_HEAD + e]
                var from_sum = self._sum_at(node, e)
                var to_sum = self._sum_at(to, place)
                for w in range(per):
                    self.sums[to_sum + w] = self.sums[from_sum + w]
                var from_mean = self._mean_at(node, e)
                var to_mean = self._mean_at(to, place)
                for w in range(d):
                    self.means[to_mean + w] = self.means[from_mean + w]
            if keep[e]:
                stayed += 1
            else:
                moved += 1
        self.nodes[at] = Int32(stayed)
        self.nodes[other_at] = Int32(moved)
        return other

    # ---- one row
    def insert(mut self, x: Int, i: Int):
        """Row `i` of the float32 rows at host address `x` into the tree (module note, ONE ROW)."""
        var d = self.features
        var source = _F32P(unsafe_from_address=x).unsafe_offset(i * d)
        # the row's squared norm beside its copy, term by term (a float32's square is exact in float64: one rounding a term)
        var norm = Float64(0.0)
        for j in range(d):
            var value = Float64(source.unsafe_load(j))
            self.row[j] = value
            norm = fma(value, value, norm)
        self.path_nodes.clear()
        self.path_entries.clear()
        var node = self.root
        if self._count(node) == 0:
            var only = self._open(node, Int32(-1))
            self._add_row(node, only, norm)
            return
        var entry = self._nearest(node)
        while True:  # driver-loop: over the tree's levels
            var child = Int(self.nodes[self._node_at(node) + CF_NODE_HEAD + entry])
            if child < 0:
                break
            self.path_nodes.append(node)
            self.path_entries.append(entry)
            node = child
            entry = self._nearest(node)
        # the leaf
        var at = self._sum_at(node, entry)
        var count = self.sums[at] + 1.0
        var sums = self._sums().unsafe_offset(at).unsafe_offset(CF_ENTRY_HEAD)
        var radius2 = (self.sums[at + 1] + norm) / count - _square_mean(sums, self._row(), count, d)
        if radius2 <= self.radius2:
            self._add_row(node, entry, norm)
        else:
            var alone = self._open(node, Int32(-1))
            self._add_row(node, alone, norm)
        # and back up
        while self._count(node) > self.limit:  # driver-loop: over the splits, at most the tree's levels
            var other = self._split(node)
            if len(self.path_nodes) == 0:
                var top = self._node(Int32(0))
                var left = self._open(top, Int32(node))
                self._cover(top, left, node)
                var right = self._open(top, Int32(other))
                self._cover(top, right, other)
                self.root = top
                return
            var parent = self.path_nodes.pop()
            var through = self.path_entries.pop()
            self._cover(parent, through, node)
            var beside = self._open(parent, Int32(other))
            self._cover(parent, beside, other)
            node = parent
        while len(self.path_nodes) > 0:  # driver-loop: over the levels above the last split
            var above = self.path_nodes.pop()
            var through = self.path_entries.pop()
            self._add_row(above, through, norm)

    # ---- the answer and the state
    def subclusters(self) -> Int:
        """How many subclusters the leaves hold."""
        var total = 0
        var leaf = 0
        while leaf >= 0 and leaf < self.made:  # driver-loop: over the leaves
            total += self._count(leaf)
            leaf = Int(self.nodes[self._node_at(leaf) + 2])
        return total

    def centers(self) -> List[Float32]:
        """The leaves' centroids in order, each word rounded once to float32: subcluster_centers_ (k x d)."""
        var d = self.features
        var answer = List[Float32](length=self.subclusters() * d, fill=0.0)
        var to = 0
        var leaf = 0
        while leaf >= 0 and leaf < self.made:  # driver-loop: over the leaves
            var from_at = self._mean_at(leaf, 0)
            for w in range(self._count(leaf) * d):
                answer[to + w] = Float32(self.means[from_at + w])
            to += self._count(leaf) * d
            leaf = Int(self.nodes[self._node_at(leaf) + 2])
        return answer^

    def rebuild(mut self) raises:
        """The tree of the lists an import gave (`nodes`, `sums` and the scalars), checked: the centroids from the sums."""
        var per = CF_ENTRY_HEAD + self.features
        if (self.features < 1 or self.limit < 2 or self.room < 1 or self.room > self.limit + 1 or self.made < 1
                or self.root < 0 or self.root >= self.made or len(self.nodes) != self.made * (CF_NODE_HEAD + self.room)
                or len(self.sums) != self.made * self.room * per):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Birch tree blocks do not agree")
        self.held = self.made
        self.means = List[Float64](length=self.made * self.room * self.features, fill=0.0)
        self.row = List[Float64](length=self.features, fill=0.0)
        # every node has at most one parent (the root none) and at most one leaf before it (leaf 0 none), so neither the
        # walk down nor the walk along the leaves can come round again
        var parented = List[Bool](length=self.made, fill=False)
        var followed = List[Bool](length=self.made, fill=False)
        parented[self.root] = True
        followed[0] = True
        for node in range(self.made):
            var at = self._node_at(node)
            var count = Int(self.nodes[at])
            var next_leaf = Int(self.nodes[at + 2])
            if count < 0 or count > min(self.room, self.limit) or next_leaf < -1 or next_leaf >= self.made or (
                    next_leaf >= 0 and followed[next_leaf]):
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Birch tree blocks do not agree")
            if next_leaf >= 0:
                followed[next_leaf] = True
            for e in range(count):
                var child = Int(self.nodes[at + CF_NODE_HEAD + e])
                if child >= self.made or child < -1 or (child < 0) != (self.nodes[at + 1] == Int32(1)) or (
                        child >= 0 and parented[child]):
                    raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Birch tree blocks do not agree")
                if child >= 0:
                    parented[child] = True
                if not (self.sums[self._sum_at(node, e)] > 0.0):
                    raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Birch subcluster holds no rows")
                self._set_mean(node, e)

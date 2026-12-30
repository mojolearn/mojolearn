# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Which leaves a split touches under LightGBM's 'intermediate' and 'advanced'
monotone methods: the tree's structure, kept on the host and asked once per
split (lane w1074, 2026-12-28; the 'advanced' rule from LightGBM's source by
audit w1074a).

GPU-free: no `max.gpu`, no `DeviceContext`, no kernel. ONE body for the device
driver (`greedy_search_helper_depthwise.mojo`, which stages the answers for
its kernels) and the CPU driver (`gbdt/host/gbdt_oracle_depthwise.mojo`, which
reads them). The values the answers are applied to stay where the column
holds them (`leafwise_score_body.mojo`, "LIGHTGBM'S INTERMEDIATE AND ADVANCED
METHODS").

The rules are LightGBM's, read for behaviour from its MIT-licensed source at
v4.6.0 (`src/treelearner/monotone_constraints.hpp`; PROVENANCE.md), and
written here over our own structures (leaf paths, a node table, lists of
entries): nothing is ported.

`TMonotonePlan`: every leaf's path, and for one split the leaves next to its
two new leaves across an earlier constrained split. The walk is
`IntermediateLeafConstraints`' (`GoUpToFindLeavesToUpdate` :624,
`OppositeChildShouldBeUpdated` :591, `GoDownToFindLeavesToUpdate` :699,
`ShouldKeepGoingLeftRight` :807):

  From the split node up to the root, one ancestor split at a time. At an
  ancestor on a numeric feature, its other child is left alone when the walk
  has already kept a split on that feature from the same side (the leaves
  there are not next to the split node: an inner split lies between). Where it
  is not left alone and the ancestor's feature is constrained, every leaf
  under the other child is looked at; the ancestor is then kept among the
  walk's splits.
  Going down to a leaf under the other child, at each node on a numeric
  feature: the right child is not entered when a kept split on that feature
  has a threshold at or under the node's and the split node was on its left
  (the right child lies wholly beyond the split node), the left child is not
  entered in the mirrored case; and where the node's feature is the new
  split's own, the left child is next to the new left leaf only (the node's
  threshold at or under the new one), the right child to the new right leaf
  only (at or above it).
  A leaf reached is bounded from above when it lies on the high side of the
  ancestor (an increasing feature with the split node on the left, a
  decreasing one with it on the right), from below otherwise.

A one-hot column's split is LightGBM's categorical one here: never a reason
to leave a child alone, and never a constrained ancestor (`IsNumericalSplit`
gates each step, :601, :773, :822; a categorical split carries no monotone
type: `feature_histogram.hpp` sets it on the numerical paths only, :196,
:214). These two methods take no sign on a one-hot column; the drivers refuse
one by name.

`TAdvancedPlan` ('advanced', `AdvancedLeafConstraints` :858). A leaf's bound
is a list of ENTRIES, each a node of the tree (a leaf as it stood when the
entry was made: its value is fixed from the split that made it, and its box
of bins is kept), the side it bounds (from above or from below), the feature
that orders the two (`ordering`), and a `tag`. A candidate split of the leaf
at threshold T of feature f reads, for each of its two sides, the entries
whose node holds a bin of f on that side (an entry whose ordering feature is f
bounds both sides: its node lies beyond the whole leaf), leaving out an entry
tagged with a feature other than f. What LightGBM keeps as one list of
(threshold, bound) runs per leaf and feature is the same function of the
threshold (its `UpdateConstraints` :871 and `CumulativeFeatureConstraint`
:146: the left side takes the runs that start at or under T, the right side
the run that holds T + 1 and every later one).

  WHERE A LEAF'S ENTRIES COME FROM
  - A split's two sides start with the split leaf's entries, copied
    (`entries_[new_leaf].reset(entries_[leaf]->clone())`, :548), and on a
    constrained feature each takes the other as an entry
    (`UpdateConstraintsWithOutputs`).
  - A leaf that a later split reaches by the walk above (`TMonotonePlan`) has
    the side that split bounds, its lower or its upper entries, found again
    from the tree as it then stands (`UpdateMinAndReturnBoolIfChanged` /
    `...Max...` set the side "to be recomputed" and always answer True, :442;
    `RecomputeConstraintsIfNeeded` :384 then walks). The other side is left as
    it was: LightGBM recomputes one side a visit.
  - THE WALK (`GoUpToFindConstrainingLeaves` :1082,
    `GoDownToFindConstrainingLeaves` :1002), for the lower entries of a leaf
    (the upper ones mirrored): from the leaf up to the root, one ancestor at a
    time, with the same "kept splits" and the same rule for leaving an
    ancestor's other child alone as the walk above. At an ancestor on a
    constrained feature where the leaf lies on the HIGH side, go down the
    other child: a node on a numeric feature is entered on the sides that
    share bins with the leaf (the kept splits, as above); at a node on a
    constrained feature g only the child with the more binding values is
    entered (for lower entries: the high side of g) when both share bins with
    the leaf, because the other child's leaves are ordered under it
    (`LeftRightContainsRelevantInformation` :979), EXCEPT for a candidate on
    g itself where g is not the ancestor's feature: there the two children
    bound different thresholds and both are read. An entry reached through
    such an "other" child carries the tag g: only a candidate on g reads it.
    Every leaf reached is an entry, with the ancestor's feature as its
    ordering feature.

  A leaf's box is two bytes a feature: the first bin in its range and the
  last (255: open). A one-hot split narrows no box.

  AT THE END OF A TREE the leaf walker needs one pair a leaf that holds every
  two leaves the constraint orders, whatever was last recomputed:
  `final_pairs` gives every leaf the leaves whose boxes are apart from its own
  in exactly one feature, a constrained one (they lie on the two sides of a
  split on it and share bins of every other feature). That relation is
  complete and symmetric, which the walker's mid-points need
  (`leafwise_score_body.refresh_walker_bounds`); it is ours, and it reads no
  search value LightGBM would not have.

Host integers over the leaves and features of one tree, once per split:
model structure, never rows.
"""
from gbdt.methods.greedy_subsets_searcher.leafwise_score_body import (
    REFRESH_UPDATE_MAX,
    REFRESH_USE_LEFT,
    REFRESH_USE_RIGHT,
)

#: an entry's second word: bit 0, the entry bounds from above (else from
#: below); the rest, the feature that orders the leaf and the entry's node
comptime ADVANCED_ENTRY_UPPER = 1
#: the words of one entry in a plan's list and on the device: the node, the
#: word above, and one more than the entry's tag (0: every candidate reads it)
comptime ADVANCED_ENTRY_WORDS = 3
#: a range with no upper edge (the byte the device holds: a feature of the
#: one-byte index has at most 255 borders, so a threshold is at most 254)
comptime ADVANCED_NO_HIGH_EDGE = 255


struct TMonotonePlan(Movable):
    """The paths of one tree's leaves (leaf-id indexed, the root first) and
    the answer of the last `split`: `target_leaf[k]` takes the new leaves'
    values as a bound under `target_flags[k]` (`REFRESH_*`)."""

    var path_feature: List[List[Int]]
    var path_bin: List[List[Int]]
    var path_right: List[List[Int]]
    var target_leaf: List[Int]
    var target_flags: List[Int]
    #: per feature: +1, -1 or 0, its constraint (0 past the list's end), and
    #: whether the column is one-hot (False past the list's end); the fit's
    var sign: List[Int32]
    var one_hot: List[Bool]
    # the walk's scratch, kept so a split allocates nothing once warm
    var kept_feature: List[Int]
    var kept_bin: List[Int]
    var kept_right: List[Int]
    var kept_before: List[Int]
    var go_down: List[Int]

    def __init__(out self, sign: List[Int32], one_hot: List[Bool]):
        self.path_feature = List[List[Int]]()
        self.path_bin = List[List[Int]]()
        self.path_right = List[List[Int]]()
        self.target_leaf = List[Int]()
        self.target_flags = List[Int]()
        self.sign = sign.copy()
        self.one_hot = one_hot.copy()
        self.kept_feature = List[Int]()
        self.kept_bin = List[Int]()
        self.kept_right = List[Int]()
        self.kept_before = List[Int]()
        self.go_down = List[Int]()
        self.begin_tree()

    def begin_tree(mut self):
        """One leaf, the root, with no path."""
        self.path_feature.clear()
        self.path_bin.clear()
        self.path_right.clear()
        self.path_feature.append(List[Int]())
        self.path_bin.append(List[Int]())
        self.path_right.append(List[Int]())
        self.target_leaf.clear()
        self.target_flags.clear()

    def _numeric(self, feature: Int) -> Bool:
        return not (feature < len(self.one_hot) and self.one_hot[feature])

    def split(mut self, leaf: Int, feature: Int, bin: Int):
        """Split `leaf` on (`feature`, `bin`): fill the targets, then give the
        left side the leaf's id and append the right side, as both drivers
        number them."""
        self.target_leaf.clear()
        self.target_flags.clear()
        var depth = len(self.path_feature[leaf])
        # ---- up: which ancestors send the walk down their other child, and
        # the splits kept before each (deepest ancestor first)
        self.kept_feature.clear()
        self.kept_bin.clear()
        self.kept_right.clear()
        self.kept_before.clear()
        self.go_down.clear()
        for _ in range(depth):  # driver-loop: over the split leaf's ancestors (scratch)
            self.kept_before.append(0)
            self.go_down.append(-1)
        var any_down = False
        for step in range(depth):  # driver-loop: over the split leaf's ancestors, the deepest first
            var a = depth - 1 - step
            var a_feature = self.path_feature[leaf][a]
            var a_right = self.path_right[leaf][a]
            var numeric = self._numeric(a_feature)
            var other_child = True
            if numeric:
                for k in range(len(self.kept_feature)):  # driver-loop: over the kept splits
                    if self.kept_feature[k] == a_feature and self.kept_right[k] == a_right:
                        other_child = False
                        break
            self.kept_before[a] = len(self.kept_feature)
            if other_child:
                var a_sign = Int32(0)
                if a_feature < len(self.sign):
                    a_sign = self.sign[a_feature]
                if a_sign != Int32(0) and numeric:
                    # `update_max = (monotone_type < 0) ? left_child_is_current
                    # : !left_child_is_current`
                    var left_is_current = a_right == 0
                    var update_max = left_is_current if a_sign < Int32(0) else not left_is_current
                    self.go_down[a] = REFRESH_UPDATE_MAX if update_max else 0
                    any_down = True
                self.kept_feature.append(a_feature)
                self.kept_bin.append(self.path_bin[leaf][a])
                self.kept_right.append(a_right)
        # ---- down: every other leaf, from the ancestor it parts from the
        # split leaf at
        if any_down:
            var split_numeric = self._numeric(feature)
            for other in range(len(self.path_feature)):  # driver-loop: over the tree's leaves
                if other == leaf:
                    continue
                var other_depth = len(self.path_feature[other])
                var a = 0
                while a < depth and a < other_depth and self.path_right[other][a] == self.path_right[leaf][a]:  # driver-loop: over the shared ancestors
                    a += 1
                if a >= depth or a >= other_depth or self.go_down[a] < 0:
                    continue
                var kept = self.kept_before[a]
                var use_left = True
                var use_right = True
                var reached = True
                for b in range(a + 1, other_depth):  # driver-loop: over the other leaf's path under that ancestor
                    var n_feature = self.path_feature[other][b]
                    var n_bin = self.path_bin[other][b]
                    var n_right = self.path_right[other][b] != 0
                    if not self._numeric(n_feature):
                        continue
                    var keep_left = True
                    var keep_right = True
                    for k in range(kept):  # driver-loop: over the kept splits
                        if self.kept_feature[k] == n_feature:
                            if n_bin >= self.kept_bin[k] and self.kept_right[k] == 0:
                                keep_right = False
                            if n_bin <= self.kept_bin[k] and self.kept_right[k] != 0:
                                keep_left = False
                    if (n_right and not keep_right) or (not n_right and not keep_left):
                        reached = False
                        break
                    if split_numeric and n_feature == feature:
                        if n_right:
                            if n_bin >= bin:
                                use_left = False
                        elif n_bin <= bin:
                            use_right = False
                if not reached:
                    continue
                var flags = self.go_down[a]
                if use_left:
                    flags = flags | REFRESH_USE_LEFT
                if use_right:
                    flags = flags | REFRESH_USE_RIGHT
                self.target_leaf.append(other)
                self.target_flags.append(flags)
        # ---- the two new leaves' paths
        var right_feature = self.path_feature[leaf].copy()
        var right_bin = self.path_bin[leaf].copy()
        var right_side = self.path_right[leaf].copy()
        self.path_feature[leaf].append(feature)
        self.path_bin[leaf].append(bin)
        self.path_right[leaf].append(0)
        right_feature.append(feature)
        right_bin.append(bin)
        right_side.append(1)
        self.path_feature.append(right_feature^)
        self.path_bin.append(right_bin^)
        self.path_right.append(right_side^)


struct TAdvancedPlan(Movable):
    """One tree's nodes, their boxes and every leaf's entries (module note).

    Nodes are numbered as they are made: the root is 0, and the split that
    makes leaf id `r` (a round splits one leaf, so the k-th split makes leaf
    k + 1) makes the nodes `2 r - 1` (its left side, which keeps the split
    leaf's id) and `2 r` (its right side): the numbers the device's install
    kernel writes the two values under. `low_edge[node * n_features + f]` is
    the first bin of the node's range in feature f and `high_edge` the last
    (`ADVANCED_NO_HIGH_EDGE`: open), each under 256: the two bytes the device
    holds a box in (integers here, so the host search reads them as it reads
    its other tables).
    `entries[leaf]` is triples (`ADVANCED_ENTRY_WORDS`): the node, the word
    `ordering x 2 + ADVANCED_ENTRY_UPPER or 0`, and the tag plus one."""

    var n_features: Int
    #: per feature: its constraint (0 past the list's end) and whether the
    #: column is one-hot (False past the list's end); the fit's
    var sign: List[Int32]
    var one_hot: List[Bool]
    var node_parent: List[Int]
    var node_side: List[Int]
    #: the split of a node that has one (-1: a leaf)
    var node_feature: List[Int]
    var node_bin: List[Int]
    var node_left: List[Int]
    var node_right: List[Int]
    var low_edge: List[Int]
    var high_edge: List[Int]
    var leaf_node: List[Int]
    var entries: List[List[Int]]
    # the walk's scratch, kept so a split allocates little once warm
    var rec_feature: List[Int]
    var rec_bin: List[Int]
    var rec_right: List[Int]
    var stack_node: List[Int]
    var stack_tag: List[Int]
    var found: List[Int]

    def __init__(out self, n_features: Int, sign: List[Int32], one_hot: List[Bool]):
        self.n_features = n_features
        self.sign = sign.copy()
        self.one_hot = one_hot.copy()
        self.node_parent = List[Int]()
        self.node_side = List[Int]()
        self.node_feature = List[Int]()
        self.node_bin = List[Int]()
        self.node_left = List[Int]()
        self.node_right = List[Int]()
        self.low_edge = List[Int]()
        self.high_edge = List[Int]()
        self.leaf_node = List[Int]()
        self.entries = List[List[Int]]()
        self.rec_feature = List[Int]()
        self.rec_bin = List[Int]()
        self.rec_right = List[Int]()
        self.stack_node = List[Int]()
        self.stack_tag = List[Int]()
        self.found = List[Int]()
        self.begin_tree()

    def begin_tree(mut self):
        """One leaf, the root (node 0), over every bin, with no entry."""
        self.node_parent.clear()
        self.node_side.clear()
        self.node_feature.clear()
        self.node_bin.clear()
        self.node_left.clear()
        self.node_right.clear()
        self.low_edge.clear()
        self.high_edge.clear()
        self.leaf_node.clear()
        self.entries.clear()
        self._append_node(-1, 0)
        for _ in range(self.n_features):  # driver-loop: over features (the root's box)
            self.low_edge.append(0)
            self.high_edge.append(ADVANCED_NO_HIGH_EDGE)
        self.leaf_node.append(0)
        self.entries.append(List[Int]())

    def _append_node(mut self, parent: Int, side: Int):
        self.node_parent.append(parent)
        self.node_side.append(side)
        self.node_feature.append(-1)
        self.node_bin.append(0)
        self.node_left.append(-1)
        self.node_right.append(-1)

    def _numeric(self, feature: Int) -> Bool:
        return not (feature < len(self.one_hot) and self.one_hot[feature])

    def _sign_of(self, feature: Int) -> Int32:
        if feature < len(self.sign):
            return self.sign[feature]
        return Int32(0)

    def split(mut self, leaf: Int, feature: Int, bin: Int) raises:
        """Split `leaf` on (`feature`, `bin`): the left side keeps the id and
        the bins at or under `bin`, the right side is appended with the bins
        above it. Both sides start with the leaf's entries, and on a
        constrained numeric feature each takes the other as an entry. A
        one-hot split narrows no box (its two sides are a category and the
        rest, which no range of bins describes)."""
        var nf = self.n_features
        var right = len(self.leaf_node)
        var parent = self.leaf_node[leaf]
        var left_node = len(self.node_parent)
        var right_node = left_node + 1
        if left_node != 2 * right - 1:
            raise Error(
                "monotone_constraints_method='advanced' numbers a tree's nodes"
                " by its splits, one leaf a round; node "
                + String(left_node) + " for leaf " + String(right)
            )
        if bin < 0 or bin >= ADVANCED_NO_HIGH_EDGE:
            raise Error(
                "monotone_constraints_method='advanced' holds a feature's"
                " range in one byte: a threshold must be under 255, got "
                + String(bin)
            )
        var numeric = self._numeric(feature)
        self.node_feature[parent] = feature
        self.node_bin[parent] = bin
        self.node_left[parent] = left_node
        self.node_right[parent] = right_node
        self._append_node(parent, 0)
        self._append_node(parent, 1)
        for _ in range(2):  # driver-loop: over the two sides (each starts with the leaf's box)
            for f in range(nf):  # driver-loop: over features (one side's box)
                var low = self.low_edge[parent * nf + f]
                var high = self.high_edge[parent * nf + f]
                self.low_edge.append(low)
                self.high_edge.append(high)
        if numeric:
            self.high_edge[left_node * nf + feature] = bin
            self.low_edge[right_node * nf + feature] = bin + 1
        self.leaf_node[leaf] = left_node
        self.leaf_node.append(right_node)
        var right_entries = self.entries[leaf].copy()
        var feature_sign = self._sign_of(feature)
        if numeric and feature_sign != Int32(0):
            # increasing: the left (low) side is bounded from above by the
            # right, the right from below by the left; decreasing: the reverse
            var left_word = feature * 2 + (ADVANCED_ENTRY_UPPER if feature_sign > Int32(0) else 0)
            var right_word = feature * 2 + (0 if feature_sign > Int32(0) else ADVANCED_ENTRY_UPPER)
            self.entries[leaf].append(right_node)
            self.entries[leaf].append(left_word)
            self.entries[leaf].append(0)
            right_entries.append(left_node)
            right_entries.append(right_word)
            right_entries.append(0)
        self.entries.append(right_entries^)

    def _down(mut self, start: Int, ordering: Int, upper: Bool):
        """The leaves under node `start` that bound the walking leaf (module
        note, THE WALK), into `found`; `rec_*` are the walk's kept splits."""
        self.stack_node.clear()
        self.stack_tag.clear()
        self.stack_node.append(start)
        self.stack_tag.append(-1)
        var word = ordering * 2 + (ADVANCED_ENTRY_UPPER if upper else 0)
        while len(self.stack_node) > 0:  # driver-loop: over the nodes under one ancestor's other child
            var node = self.stack_node.pop()
            var tag = self.stack_tag.pop()
            var g = self.node_feature[node]
            if g < 0:
                self.found.append(node)
                self.found.append(word)
                self.found.append(tag + 1)
                continue
            var keep_left = True
            var keep_right = True
            var g_sign = Int32(0)
            if self._numeric(g):
                var g_bin = self.node_bin[node]
                for k in range(len(self.rec_feature)):  # driver-loop: over the kept splits
                    if self.rec_feature[k] == g:
                        if g_bin >= self.rec_bin[k] and self.rec_right[k] == 0:
                            keep_right = False
                        if g_bin <= self.rec_bin[k] and self.rec_right[k] != 0:
                            keep_left = False
                g_sign = self._sign_of(g)
            var left_tag = tag
            var right_tag = tag
            if g_sign != Int32(0) and keep_left and keep_right:
                # only the more binding child, but for a candidate on g itself
                # (g not the ancestor's feature), which reads both
                var binding_left = (g_sign < Int32(0)) != upper
                var other_read = g != ordering and (tag < 0 or tag == g)
                if binding_left:
                    keep_right = other_read
                    right_tag = g
                else:
                    keep_left = other_read
                    left_tag = g
            if keep_left:
                self.stack_node.append(self.node_left[node])
                self.stack_tag.append(left_tag)
            if keep_right:
                self.stack_node.append(self.node_right[node])
                self.stack_tag.append(right_tag)

    def refresh(mut self, leaf: Int, upper: Bool):
        """Find `leaf`'s upper entries (`upper`) or its lower ones again from
        the tree as it stands (module note, THE WALK), in the place of the
        ones it holds; the other side's entries stay."""
        self.found.clear()
        self.rec_feature.clear()
        self.rec_bin.clear()
        self.rec_right.clear()
        var child = self.leaf_node[leaf]
        while self.node_parent[child] >= 0:  # driver-loop: over the leaf's ancestors, the deepest first
            var ancestor = self.node_parent[child]
            var a_feature = self.node_feature[ancestor]
            var a_side = self.node_side[child]
            if self._numeric(a_feature):
                var other_child = True
                for k in range(len(self.rec_feature)):  # driver-loop: over the kept splits
                    if self.rec_feature[k] == a_feature and self.rec_right[k] == a_side:
                        other_child = False
                        break
                if other_child:
                    var a_sign = self._sign_of(a_feature)
                    if a_sign != Int32(0):
                        # `update_min_constraints_in_curr_child_leaf =
                        # (monotone_type < 0) ? left_child_is_curr_idx :
                        # !left_child_is_curr_idx`
                        var left_is_current = a_side == 0
                        var lower_here = left_is_current if a_sign < Int32(0) else not left_is_current
                        if lower_here != upper:
                            var opposite = self.node_right[ancestor] if left_is_current else self.node_left[ancestor]
                            self._down(opposite, a_feature, upper)
                    self.rec_feature.append(a_feature)
                    self.rec_bin.append(self.node_bin[ancestor])
                    self.rec_right.append(a_side)
            child = ancestor
        # the leaf's own list, closed up in place over the side found again and
        # then the found entries behind it (lane w1165: a list was made a
        # reached leaf a split)
        var at = 0
        var kept = 0
        while at < len(self.entries[leaf]):  # driver-loop: over the leaf's entries (the other side's stay)
            var word = self.entries[leaf][at + 1]
            if ((word & ADVANCED_ENTRY_UPPER) != 0) != upper:
                self.entries[leaf][kept] = self.entries[leaf][at]
                self.entries[leaf][kept + 1] = word
                self.entries[leaf][kept + 2] = self.entries[leaf][at + 2]
                kept += ADVANCED_ENTRY_WORDS
            at += ADVANCED_ENTRY_WORDS
        self.entries[leaf].shrink(kept)
        for i in range(len(self.found)):  # driver-loop: over the entries the walk found
            self.entries[leaf].append(self.found[i])

    def _apart_in(self, a: Int, b: Int, feature: Int) -> Int:
        """Nodes `a` and `b` in `feature`: -1 when `a` lies wholly under `b`,
        1 when wholly above it, 0 when they share a bin."""
        var nf = self.n_features
        if self.high_edge[a * nf + feature] < self.low_edge[b * nf + feature]:
            return -1
        if self.high_edge[b * nf + feature] < self.low_edge[a * nf + feature]:
            return 1
        return 0

    def final_pairs(mut self):
        """Every leaf's entries for the leaf walker (module note, AT THE END
        OF A TREE), in the place of the search's: each two leaves whose boxes
        are apart in exactly one feature, a constrained one, bound each
        other. Once per tree; leaves x leaves x (features until the second
        feature they are apart in)."""
        var n_leaves = len(self.leaf_node)
        var nf = self.n_features
        for leaf in range(n_leaves):  # driver-loop: over the tree's leaves (their lists emptied)
            self.entries[leaf].clear()
        for a in range(n_leaves):  # driver-loop: over the tree's leaves
            var a_node = self.leaf_node[a]
            for b in range(a + 1, n_leaves):  # driver-loop: over the later leaves (each pair once)
                var b_node = self.leaf_node[b]
                var apart_feature = -1
                var apart_side = 0
                var apart_count = 0
                for f in range(nf):  # driver-loop: over features (until the pair is apart in two)
                    var side = self._apart_in(a_node, b_node, f)
                    if side != 0:
                        apart_count += 1
                        if apart_count > 1:
                            break
                        apart_feature = f
                        apart_side = side
                if apart_count != 1:
                    continue
                var feature_sign = self._sign_of(apart_feature)
                if feature_sign == Int32(0):
                    continue
                # `a` is the low side when it lies under `b`; under an
                # increasing feature the low side is bounded from above
                var a_low = apart_side < 0
                var a_upper = a_low == (feature_sign > Int32(0))
                self.entries[a].append(b_node)
                self.entries[a].append(apart_feature * 2 + (ADVANCED_ENTRY_UPPER if a_upper else 0))
                self.entries[a].append(0)
                self.entries[b].append(a_node)
                self.entries[b].append(apart_feature * 2 + (0 if a_upper else ADVANCED_ENTRY_UPPER))
                self.entries[b].append(0)

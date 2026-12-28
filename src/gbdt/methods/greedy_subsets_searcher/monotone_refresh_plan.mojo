# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Which leaves a split touches under LightGBM's 'intermediate' and 'advanced'
monotone methods: the tree's structure, kept on the host and asked once per
split (lane w1074, 2026-12-28).

GPU-free: no `max.gpu`, no `DeviceContext`, no kernel. ONE body for the device
driver (`greedy_search_helper_depthwise.mojo`, which stages the answers for
its kernels) and the CPU driver (`gbdt/host/gbdt_oracle_depthwise.mojo`, which
reads them). The values the answers are applied to stay where the column
holds them (`leafwise_score_body.mojo`, "LIGHTGBM'S INTERMEDIATE AND ADVANCED
METHODS").

`TMonotonePlan`: every leaf's path, and for one split the leaves next to its
two new leaves across an earlier constrained split. The walk is LightGBM's
`IntermediateLeafConstraints` (`GoUpToFindLeavesToUpdate`,
`OppositeChildShouldBeUpdated`, `GoDownToFindLeavesToUpdate`,
`ShouldKeepGoingLeftRight`), as recorded from its source for behaviour
(docs/plans/MONOTONE_METHODS_0.9.2.md):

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
to leave a child alone, and never a constrained ancestor (these two methods
take no sign on a one-hot column; the drivers refuse one by name).

`TAdvancedPlan` ('advanced'): every leaf's range of bins in every feature,
and for every leaf the leaves that bound it now. Two leaves bound each other
when their ranges are apart in exactly one feature and that feature is
constrained (they lie on the two sides of a split on it and overlap in every
other feature); the one on the low side of an increasing feature is the lower
bound. A split narrows one feature's range in its two new leaves, so their
lists are the split leaf's list without the leaves the narrowing parts them
from, and each other. LightGBM finds these leaves by walking the tree from
each leaf; what it does there beyond the above was not read
(MONOTONE_METHODS_0.9.2.md, the open questions), so this list is written from
the definition: the leaves a monotone function must order.

Host integers over the leaves and features of one tree, once per split:
model structure, never rows.
"""
from gbdt.methods.greedy_subsets_searcher.leafwise_score_body import (
    REFRESH_UPDATE_MAX,
    REFRESH_USE_LEFT,
    REFRESH_USE_RIGHT,
)

#: `TAdvancedPlan`'s entry word: bit 0, the related leaf bounds from above;
#: the rest, the feature that orders the two leaves
comptime ADVANCED_ENTRY_UPPER = 1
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
    """Every leaf's range in every feature and its related leaves (module
    note). `low_edge[leaf * n_features + f]` is one more than the largest bin
    under the leaf's range (0: none), `high_edge` the largest bin in it
    (`ADVANCED_NO_HIGH_EDGE`: none): the two bytes the device holds a leaf's
    range in. `related[leaf]` is pairs (the related leaf, its entry word)."""

    var n_features: Int
    var low_edge: List[UInt8]
    var high_edge: List[UInt8]
    var related: List[List[Int]]

    def __init__(out self, n_features: Int):
        self.n_features = n_features
        self.low_edge = List[UInt8]()
        self.high_edge = List[UInt8]()
        self.related = List[List[Int]]()
        self.begin_tree()

    def begin_tree(mut self):
        """One leaf, the root, over every bin, bounded by no leaf."""
        self.low_edge.clear()
        self.high_edge.clear()
        self.related.clear()
        for _ in range(self.n_features):  # driver-loop: over features (the root's range)
            self.low_edge.append(UInt8(0))
            self.high_edge.append(UInt8(ADVANCED_NO_HIGH_EDGE))
        self.related.append(List[Int]())

    def _apart(self, a: Int, b: Int, feature: Int) -> Bool:
        """Whether leaves `a` and `b` share no bin of `feature`: `a` holds
        `(low - 1, high]`."""
        var nf = self.n_features
        var a_low = Int(self.low_edge[a * nf + feature])
        var a_high = Int(self.high_edge[a * nf + feature])
        var b_low = Int(self.low_edge[b * nf + feature])
        var b_high = Int(self.high_edge[b * nf + feature])
        return b_high < a_low or a_high < b_low

    def _drop(mut self, leaf: Int, related_leaf: Int):
        """Take `related_leaf` out of `leaf`'s list (its one entry)."""
        var at = 0
        var n = len(self.related[leaf])
        while at < n:  # driver-loop: over one leaf's related leaves
            if self.related[leaf][at] == related_leaf:
                self.related[leaf][at] = self.related[leaf][n - 2]
                self.related[leaf][at + 1] = self.related[leaf][n - 1]
                _ = self.related[leaf].pop()
                _ = self.related[leaf].pop()
                return
            at += 2

    def _word_of(self, leaf: Int, related_leaf: Int) -> Int:
        """`related_leaf`'s entry word in `leaf`'s list, -1 when absent."""
        var at = 0
        while at < len(self.related[leaf]):  # driver-loop: over one leaf's related leaves
            if self.related[leaf][at] == related_leaf:
                return self.related[leaf][at + 1]
            at += 2
        return -1

    def split(
        mut self,
        leaf: Int,
        feature: Int,
        bin: Int,
        feature_sign: Int32,
        one_hot: Bool,
    ) raises:
        """Split `leaf` on (`feature`, `bin`): the left side keeps the id and
        the bins at or under `bin`, the right side is appended with the bins
        above it. A one-hot split narrows no range (its two sides are a
        category and the rest, which no range of bins describes): both sides
        keep the leaf's range and its related leaves, the wider reading."""
        var nf = self.n_features
        var right = len(self.related)
        if bin < 0 or bin >= ADVANCED_NO_HIGH_EDGE:
            raise Error(
                "monotone_constraints_method='advanced' holds a feature's"
                " range in one byte: a threshold must be under 255, got "
                + String(bin)
            )
        for f in range(nf):  # driver-loop: over features (the right side's range, the leaf's)
            self.low_edge.append(self.low_edge[leaf * nf + f])
            self.high_edge.append(self.high_edge[leaf * nf + f])
        if not one_hot:
            self.high_edge[leaf * nf + feature] = UInt8(bin)
            self.low_edge[right * nf + feature] = UInt8(bin + 1)
        # the leaf's related leaves, each kept by the sides it still overlaps
        var kept_left = List[Int]()
        var kept_right = List[Int]()
        var at = 0
        var old = self.related[leaf].copy()
        while at < len(old):  # driver-loop: over the split leaf's related leaves
            var other = old[at]
            var word = old[at + 1]
            var back = self._word_of(other, leaf)
            var ordering = word >> 1
            var left_stays = True
            var right_stays = True
            if ordering != feature and not one_hot:
                left_stays = not self._apart(leaf, other, feature)
                right_stays = not self._apart(right, other, feature)
            if left_stays:
                kept_left.append(other)
                kept_left.append(word)
            else:
                self._drop(other, leaf)
            if right_stays:
                kept_right.append(other)
                kept_right.append(word)
                self.related[other].append(right)
                self.related[other].append(back)
            at += 2
        # the two sides bound each other across a constrained numeric split:
        # the left side is the low one
        if feature_sign != Int32(0) and not one_hot:
            var left_word = feature * 2 + (ADVANCED_ENTRY_UPPER if feature_sign > Int32(0) else 0)
            var right_word = feature * 2 + (0 if feature_sign > Int32(0) else ADVANCED_ENTRY_UPPER)
            kept_left.append(right)
            kept_left.append(left_word)
            kept_right.append(leaf)
            kept_right.append(right_word)
        self.related[leaf] = kept_left^
        self.related.append(kept_right^)

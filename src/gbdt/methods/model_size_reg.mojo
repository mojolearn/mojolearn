# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""CatBoost's `model_size_reg`: the weights of a fit's category statistics in
its split scores, written once for both columns (lane w1089d, 2026-12-28;
the rule corrected to the probes' answers by lane w1089e, 2026-12-29;
combinations: lane w1089f).

`GradientBoosting(model_size_reg=r)`. GPU-free: no `max.gpu`, no kernel. The
device loop (`gbdt/methods/doc_parallel_boosting.mojo` `fit_with_test`'s
`size_reg` instantiation) and the CPU loop (`gbdt/host/gbdt_oracle.mojo`
`gbdt_host_boost`'s) each hold one `TModelSizeReg`. The score kernels already
multiply a candidate's gain by its column's weight
(`kernel/compute_scores.mojo`, `feature_weights`: 1.0 for every column of
every other fit).

THE RULE (CatBoost's CPU trainer; read for behaviour from its documentation
of the parameter and from the lane's probes of catboost 1.2.10: Q7 of
~/mojolearn-evidence/w1089/probes.txt, Q20 of probes2.txt, Q23 and Q24 of
probes3.txt, whose printed flips the rule reproduces by hand, below):

  A candidate split on a category statistic whose (kind of statistic,
  categorical feature) is used neither by a tree of the model nor by an
  earlier level of the tree being grown has its score multiplied by

      (1 + unique / max_unique) ^ -model_size_reg

  `unique`: the distinct categories of its feature in the training rows.
  `max_unique`: the most distinct categories over the statistics that are
  candidates of THAT LEVEL (a level that draws its features under rsm, or a
  tree that left features out under feature_fraction, counts the ones it
  kept). A statistic that is used scores at its own weight, 1: the model
  already pays for its table. A float or one-hot candidate always scores at
  1. With no categorical feature held as a statistic the parameter changes
  nothing.

THE PROBES' ANSWERS, by hand.
- THE TWO COUNTS (Q23: 48 rows, a feature of 4 categories and one of 8, a
  float column, L2 scores, l2_leaf_reg 1). On the target of the 4-category
  feature the statistic's best split parts 22 rows of sum 99 from 26 of sum
  21: 99^2 / 23 + 21^2 / 27 = 442.46; the float split scores 72^2 / 25 +
  48^2 / 25 = 299.52, 0.6770 of it. CatBoost's depth-1 fit moves to the float
  split at model_size_reg 0.96875 and not at 0.9375: 1.5 ^ -0.9375 = 0.684,
  1.5 ^ -0.96875 = 0.675. The base is 1 + 4 / 8: the feature's own count over
  the most of the level's statistics. (On the other target the same
  4-category feature's statistic parts the two classes exactly, 108^2 / 25 +
  12^2 / 25 = 472.32; 299.52 is 0.6341 of it and the printed flip is at 1.125:
  1.5 ^ -1.09375 = 0.642, 1.5 ^ -1.125 = 0.634.)
- INSIDE ONE TREE (Q23, depth 2, model_size_reg 0.25 and 0.5): the tree's
  second split is the same statistic at another border, total 99^2 / 23 +
  9^2 / 5 + 12^2 / 23 = 448.6, where the float split would total 435.2. At
  the weight of an unused statistic, 1.5 ^ -0.25 = 0.904, it would score
  405.4 and lose: a statistic the tree's first level split on scores at 1 at
  its second.
- THE LEVEL'S MOST (Q24: two 3-category features, a float column). A first
  level's statistics score at (1 + 3 / 3) ^ -r with and without feature
  combinations (the float split scores 283.18 against 335.03, 0.8452, and
  both fits move at 0.25: 2 ^ -0.21875 = 0.859, 2 ^ -0.25 = 0.841). After a
  float split, with max_ctr_complexity 2 the level also holds the
  combinations of a categorical feature with that split, of 6 distinct
  values, and a single feature's statistic scores at (1 + 3 / 6) ^ -r: the
  float split again totals 283.18 against 329.09 with the statistic, 0.8605,
  and CatBoost stops taking the statistic at 0.375 and not at 0.34375
  (1.5 ^ -0.34375 = 0.870, 1.5 ^ -0.375 = 0.859), where without combinations
  it stops at 0.25. A combination is weighted by its own distinct values, and
  the most is over the level's candidates, combinations among them.
- UNDER rsm (Q27 of probes4.txt: a 3-category and a 12-category feature and a
  float column, depth 1, twelve seeds): where all three are drawn the fit
  leaves the 3-category statistic at 2.75, the base 1 + 3 / 12, and where the
  12-category feature is not drawn at 0.875, the base 1 + 3 / 3
  (1.25 ^ -2.75 = 0.541, 2 ^ -0.875 = 0.545: one ratio of the two scores): the
  most is counted over what the level drew.

- UNDER ORDERED BOOSTING (Q28 of probes4.txt, probe_runs4/Q28/stdout.txt
  line 4: 24 rows in their own order, a 4-category feature, a float column,
  L2 scores, l2_leaf_reg 1, depth 1): the fit leaves the statistic at 7.0625
  and not at 7.0. By hand over the folds' prefixes 1, 2, 4, 8 and 16 and the
  rows after each: the float split scores -3.75 + 0.6667 + 1.6 + 1.7778 =
  0.29444, the statistic's best border (above 0.5) 1.875 - 3.3333 + 2.8125 +
  15.238 + 22.442 = 39.034. Their ratio is 132.57 = 2 ^ 7.0506: the base is
  1 + 4 / 4, THE RULE's, on the score the folds give.

THE LEVELS OF A TREE. A tree's weights are laid once, before its search: one
row a level (`stage_level`: the level's candidates and so its `max_unique`
are known before the tree, as its draws are), each weight that of a
statistic no earlier level of the tree used. A level then reads its row and
puts 1 where an earlier level's winner used the statistic: on the device the
winners are on the device only, so a kernel does it
(`greedy_subsets_searcher/kernel/size_reg_weights.mojo`, one launch a
level); the CPU column keeps the tree's marks here (`mark_level`,
`level_weight`). The model's marks are taken once a tree, from the splits
the tree keeps (`mark_columns`: a level the tree's gates dropped marks
nothing).

WITH FEATURE COMBINATIONS (lane w1089f; `max_ctr_complexity` above 1) a
level's combinations are made from the splits before it, so a tree's rows
cannot be laid before its search. The level loops of such a fit
(`gbdt/methods/tree_ctr_search.mojo` `run_tree_ctr_tree` and the CPU column's
`_tree_ctr_levels_host`) already hold each level's winner before the next
level is searched: they lay the ONE row of the level about to be searched
(`stage_combined_level`), the marks in it. A combination's `unique` is the
count of distinct value tuples of its members in the training rows (a numeric
split counts as its two sides); its statistic is used once a tree of the
model or an earlier level of this tree split on the same members under the
same kind (`gbdt/ctrs/tree_ctr_chosen.mojo` `tree_ctr_statistic_used`).

THE LEAFWISE TREES (lane w1089h; Depthwise and Lossguide; Q32, Q35 and Q41 of
probes5.txt, probes6.txt and probes7.txt). A leaf's candidates score at the
same weights, but
- the weight multiplies the split's OWN score, before the leaf's score is taken
  off it (`leafwise_score_body.leafwise_finish_gain`, `weigh_raw`): Q41's left
  leaf of mean -3 leaves the statistic at 1.875, the first step of 1 / 64 past
  33 x 2^-r = 9.01 (r = 1.8729), and not where 24 x 2^-r = 0.01;
- the most is the fit's, over every statistic, and below the root both policies
  print the same flips: 0.109375, 0.1875 and 0.34375 beside a second feature of
  2, 4 and 8 categories, which go as 1 / log2(1 + 2 / most);
- a statistic is used once ANY leaf split on it, in whichever branch. A leaf is
  scored once, when it is made, at the marks of that moment.
  LOSSGUIDE marks a split when it is taken: at 0.1875 the right leaf (its gain
  20.25 against 33 x 2^-0.1875 - 9 = 19.98) is split before the left one, and
  its two sides, scored before the statistic was used, leave it there and at
  0.375; below 0.1875 the left one goes first and both sides take it for free.
  (A leaf's gain is over its rows, not a row's: with five leaves the left
  leaf's 40 x (33 x 2^-r - 9) falls under the other two's 20 x 0.25 past
  r = 1.8546, and the printed flip is at 1.859375.)
  DEPTHWISE scores the two sides of a leaf together, the leaves of a level from
  the left, and marks what they chose before the next two are scored: in Q41
  between 1.875 and 1.953125 the left branch's second leaf is the first to take
  the statistic, its sibling scored beside it does not, and the right branch's
  two leaves do; and two siblings never see each other's choice (Q35, both ways
  round). Q44 of probes8.txt grows 300 random trees at each of three, four
  and five levels (up to eight pairs a level): this order gives CatBoost's
  whole tree on all 900, where the leaves by their ids miss 33 and 97 at four
  and five levels and from the right 169 and 206;
- under DEPTHWISE the root of the model's FIRST tree reads the most as 1: the
  base there is 1 + unique (Q41: a flip at 1.96875 whatever the second feature,
  2.16 over 0.25 a row, log2 3.111 / log2(3) = 1.9628; Q28's 4 categories:
  1.5625 beside SymmetricTree's 3.5625 = 1.5625 x log2(5) / log2(2) within a
  step of 1 / 16); the second tree's root does not (Q35's two trees: the root
  leaves the statistic at 1.953125 under both policies, 1.941 / log2(2)).
- BESIDE IT (Q46 of probes8.txt, Q48 of probes9.txt). A Bernoulli sample:
  min_data_in_leaf counts a leaf's DRAWN rows, the root's too. Q48 (c) parts
  40 rows into two sides of 20 under subsample 0.5 and min_data_in_leaf 15: of
  80 sides over 40 seeds one splits (a side holds 15 drawn rows with chance
  0.021: 1.6 expected; counted whole, all 80 would), and 2 of 40 roots do not
  (40 rows hold fewer than 15 drawn with chance 0.040: 1.6 expected).
  A Poisson sample is refused, as CatBoost's CPU trainer refuses it.
  rsm is refused. Q48 (a): LOSSGUIDE's most is over what the leaf drew, two
  siblings drawing together; DEPTHWISE's fits another rule, a statistic
  counting only once an earlier draw held it (seeds 12 and 16: a most of 1
  below a root that drew none; seed 5: 2 where the leaf also drew the feature
  of 8), and there a leaf sees its sibling's choice. Two levels cannot say
  whether a deeper level draws once or a pair at a time, and the search here
  draws for each leaf alone.
  The ranking losses read the parameter by the same rule (Q48 (b): QueryRMSE,
  PairLogit and YetiRank flip at 1.71875, 0.6875 and 1.28125 under Depthwise,
  2.6875, 1.09375 and 2.03125 under Lossguide, log2(3) apart); their trees are
  SymmetricTree's only here, so such a fit is refused with the grow policy.
Each round splits one leaf and scores its two sides (`TSizedLeaves`). SERIAL BY
NATURE: whether a leaf's statistic is free depends on what the leaves before it
chose. Its rows and its candidates run in parallel as every round's.

The power is taken in `core/soft_f64` (integer arithmetic), so a weight is
the same bits on every machine; a (unique, max_unique) pair is raised once a
fit (`_pair_weight`).

A fit that does not give `model_size_reg` builds none of this and scores as
it always did.
"""
from std.memory import bitcast

from core.soft_f64 import (
    SF64_ONE,
    sf64_add,
    sf64_div,
    sf64_from_int,
    sf64_pow,
    sf64_to_f32,
)


def model_size_weight(unique: Int, max_unique: Int, reg: Float64) -> Float32:
    """`(1 + unique / max_unique) ^ -reg` as a Float32 (THE RULE), 1 for a
    level of no statistic."""
    if max_unique < 1 or unique < 1:
        return Float32(1.0)
    var base = sf64_add(SF64_ONE, sf64_div(sf64_from_int(unique), sf64_from_int(max_unique)))
    var power = bitcast[DType.uint64](-reg)
    return sf64_to_f32(sf64_pow(base, power))


struct TModelSizeReg(Copyable, Movable):
    """One fit's `model_size_reg` state (module note): which of its columns
    are category statistics, of which key (kind, feature), which keys the
    model's trees have used, and the weights of the tree being grown, a row a
    level."""

    var reg: Float64
    var n_columns: Int
    #: per learner column: its key, -1 for a column that is no statistic
    #: (Int32: the device's table is a copy of it)
    var column_key: List[Int32]
    var key_kind: List[Int]
    var key_feature: List[Int]
    var key_unique: List[Int]
    #: the rank of a key's `unique` among the fit's distinct counts
    var key_rank: List[Int]
    #: the fit's distinct counts, rising
    var counts: List[Int]
    #: `(1 + counts[u] / counts[m]) ^ -reg` at `[u * len(counts) + m]`, raised
    #: at its first use; -1: not raised yet
    var pair_weights: List[Float32]
    #: the keys a tree of the model has split on
    var key_used: List[Bool]
    #: the keys an earlier level of the tree being grown has split on (the
    #: CPU column's marks; the device reads its winners)
    var tree_used: List[Bool]
    #: the tree being grown: `levels` rows of `n_columns` weights, a
    #: statistic's as if no earlier level of the tree had used it
    var levels: Int
    var level_weights: List[Float32]

    def __init__(
        out self,
        reg: Float64,
        n_columns: Int,
        ctr_column: List[Int],
        ctr_feature: List[Int],
        ctr_kind: List[Int],
        ctr_unique: List[Int],
    ) raises:
        """`ctr_column[k]` is a statistic's column, `ctr_feature[k]` its
        categorical feature, `ctr_kind[k]` its kind (the CTR type's code) and
        `ctr_unique[k]` that feature's distinct categories in the training
        rows. Once per fit that gives `model_size_reg`; loops over the
        fit's statistics, never rows."""
        var n = len(ctr_column)
        if len(ctr_feature) != n or len(ctr_kind) != n or len(ctr_unique) != n:
            raise Error(
                "model_size_reg: the category statistics' lists do not pair"
                " up (an internal bookkeeping fault; please report it)"
            )
        self.reg = reg
        self.n_columns = n_columns
        self.column_key = List[Int32](length=n_columns, fill=Int32(-1))
        self.key_kind = List[Int]()
        self.key_feature = List[Int]()
        self.key_unique = List[Int]()
        self.key_rank = List[Int]()
        self.counts = List[Int]()
        self.pair_weights = List[Float32]()
        self.key_used = List[Bool]()
        self.tree_used = List[Bool]()
        self.levels = 0
        self.level_weights = List[Float32]()
        for k in range(n):  # driver-loop: over the fit's category statistics (once per fit)
            var c = ctr_column[k]
            if c < 0 or c >= n_columns:
                raise Error(
                    "model_size_reg: a category statistic names a column"
                    " outside the fit's (an internal bookkeeping fault;"
                    " please report it)"
                )
            var key = -1
            for j in range(len(self.key_kind)):  # small-loop(the keys found so far, once per fit)
                if self.key_kind[j] == ctr_kind[k] and self.key_feature[j] == ctr_feature[k]:
                    key = j
            if key < 0:
                key = len(self.key_kind)
                self.key_kind.append(ctr_kind[k])
                self.key_feature.append(ctr_feature[k])
                self.key_unique.append(ctr_unique[k])
                self.key_used.append(False)
                self.tree_used.append(False)
                # the count's place among the distinct counts so far, rising
                # (an insertion a new count; once per fit)
                var at = 0
                while at < len(self.counts) and self.counts[at] < ctr_unique[k]:  # small-loop(the distinct counts, once per fit)
                    at += 1
                if at == len(self.counts) or self.counts[at] != ctr_unique[k]:
                    self.counts.append(0)
                    var slot = len(self.counts) - 1
                    while slot > at:  # small-loop(the distinct counts, once per fit)
                        self.counts[slot] = self.counts[slot - 1]
                        slot -= 1
                    self.counts[at] = ctr_unique[k]
            self.column_key[c] = Int32(key)
        for q in range(len(self.key_unique)):  # driver-loop: over the keys (once per fit)
            var rank = 0
            while self.counts[rank] != self.key_unique[q]:  # small-loop(the distinct counts, once per fit)
                rank += 1
            self.key_rank.append(rank)
        self.pair_weights = List[Float32](
            length=len(self.counts) * len(self.counts), fill=Float32(-1.0)
        )

    def _pair_weight(mut self, rank: Int, most: Int) -> Float32:
        """The weight of an unused statistic whose count has the rank `rank`
        at a level whose most has the rank `most` (THE RULE), raised once a
        fit."""
        var at = rank * len(self.counts) + most
        var w = self.pair_weights[at]
        if w < Float32(0.0):
            w = model_size_weight(self.counts[rank], self.counts[most], self.reg)
            self.pair_weights[at] = w
        return w

    def most_of(self, folds: List[Int]) -> Int:
        """The rank of the most distinct count among the statistics that have
        borders (`folds[c]` above 0); -1: none has. A loop over the fit's
        columns."""
        var most = -1
        for c in range(self.n_columns):  # driver-loop: over the fit's columns (the most distinct count)
            var key = Int(self.column_key[c])
            if key < 0 or c >= len(folds) or folds[c] <= 0:
                continue
            if self.key_rank[key] > most:
                most = self.key_rank[key]
        return most

    def raise_leafwise(mut self, folds: List[Int]):
        """The weights a leafwise fit's rounds read, every count against the
        fit's most (THE LEAFWISE TREES), raised once a fit: its trees hold
        copies of this state."""
        var most = self.most_of(folds)
        if most < 0:
            return
        for rank in range(len(self.counts)):  # driver-loop: over the fit's distinct counts
            _ = self._pair_weight(rank, most if most >= rank else rank)

    def begin_tree(mut self, levels: Int):
        """The next tree of the fit, of at most `levels` levels: its marks
        cleared and its rows sized (they are kept for the fit, so a tree
        allocates nothing once they are warm). Once per tree, before
        `stage_level`."""
        self.levels = levels
        if len(self.level_weights) < levels * self.n_columns:
            self.level_weights.resize(levels * self.n_columns, Float32(1.0))
        for j in range(len(self.tree_used)):  # driver-loop: over the keys
            self.tree_used[j] = False

    def stage_level(mut self, level: Int, folds: List[Int], drawn: List[UInt8]):
        """Row `level` of the tree being grown (THE LEVELS OF A TREE).
        `folds[c]` above 0 says column `c` has borders in the layout the
        tree is searched on; `drawn[c]` not 0 says the level drew it (an
        empty list: the level draws nothing and takes every column). A loop
        over the fit's columns, twice; once per level of a tree."""
        var draws = len(drawn) > 0
        var most = -1
        for c in range(self.n_columns):  # driver-loop: over the fit's columns (the level's most)
            var key = Int(self.column_key[c])
            if key < 0 or c >= len(folds) or folds[c] <= 0:
                continue
            if draws and (c >= len(drawn) or drawn[c] == UInt8(0)):
                continue
            if self.key_rank[key] > most:
                most = self.key_rank[key]
        var base = level * self.n_columns
        for c in range(self.n_columns):  # driver-loop: over the fit's columns (the level's weights)
            var key = Int(self.column_key[c])
            var w = Float32(1.0)
            if key >= 0 and most >= 0 and not self.key_used[key]:
                # (a statistic the level does not hold is no candidate: its
                # weight is not read; the most it is given is the level's)
                var rank = self.key_rank[key]
                w = self._pair_weight(rank, most if most >= rank else rank)
            self.level_weights[base + c] = w

    def level_weight(self, level: Int, column: Int) -> Float32:
        """The CPU column's read of a level's weight: the row's, or 1 for a
        statistic an earlier level of the tree used (the device's
        `size_level_weights_kernel`)."""
        var key = Int(self.column_key[column])
        if key >= 0 and self.tree_used[key]:
            return Float32(1.0)
        return self.level_weights[level * self.n_columns + column]

    def stage_combined_level(
        mut self,
        folds: List[Int],
        drawn: List[UInt8],
        first_slot: Int,
        slot_unique: List[Int],
        slot_used: List[Bool],
    ):
        """(lane w1089f) The level about to be searched of a fit with FEATURE
        COMBINATIONS, into row 0 (WITH FEATURE COMBINATIONS): `folds` and
        `drawn` as `stage_level`'s; column `first_slot + s` is combination
        slot `s`, of `slot_unique[s]` distinct values (0: the slot holds no
        column at this level), and `slot_used[s]` says a tree of the model or
        this one has split on that statistic. Both columns' level loops call
        it once a level, the tree's marks so far (`mark_level`) in it. Two
        loops over the fit's columns; a pair of counts is raised once for a
        run of columns that share it."""
        var draws = len(drawn) > 0
        var most = 0
        for c in range(self.n_columns):  # driver-loop: over the fit's columns (the level's most)
            if c >= len(folds) or folds[c] <= 0:
                continue
            if draws and (c >= len(drawn) or drawn[c] == UInt8(0)):
                continue
            var unique = self._unique_of(c, first_slot, slot_unique)
            if unique > most:
                most = unique
        var seen_unique = 0
        var seen_most = 0
        var seen_weight = Float32(1.0)
        for c in range(self.n_columns):  # driver-loop: over the fit's columns (the level's weights)
            var unique = self._unique_of(c, first_slot, slot_unique)
            var key = Int(self.column_key[c])
            var used = key >= 0 and (self.key_used[key] or self.tree_used[key])
            var s = c - first_slot
            if key < 0 and s >= 0 and s < len(slot_used):
                used = slot_used[s]
            var w = Float32(1.0)
            if unique > 0 and most > 0 and not used:
                # (a statistic the level did not draw may count more than the
                # level's most: it is no candidate, and its weight not read)
                var against = most if most >= unique else unique
                if unique != seen_unique or against != seen_most:
                    seen_unique = unique
                    seen_most = against
                    seen_weight = model_size_weight(unique, against, self.reg)
                w = seen_weight
            self.level_weights[c] = w

    def _unique_of(self, column: Int, first_slot: Int, slot_unique: List[Int]) -> Int:
        """The distinct values of column `column`'s statistic: its feature's
        categories, a combination slot's groups, 0 for a column that is no
        statistic."""
        var key = Int(self.column_key[column])
        if key >= 0:
            return self.key_unique[key]
        var s = column - first_slot
        if s >= 0 and s < len(slot_unique):
            return slot_unique[s]
        return 0

    def mark_level(mut self, column: Int):
        """The CPU column's mark of a level's winner on `column` (a column
        below 0: no winner): its statistic scores at 1 at the tree's later
        levels. Once per level."""
        if column < 0 or column >= self.n_columns:
            return
        var key = Int(self.column_key[column])
        if key >= 0:
            self.tree_used[key] = True

    def mark_columns(mut self, split_columns: List[Int]) -> Bool:
        """A grown tree's splits (`split_columns`: the column of each level
        the tree keeps): their keys are used from the next tree on. Returns
        whether a key was marked. Once per tree; a loop over the tree's
        levels."""
        var changed = False
        for i in range(len(split_columns)):  # driver-loop: over one tree's levels
            var c = split_columns[i]
            if c < 0 or c >= self.n_columns:
                continue
            var key = Int(self.column_key[c])
            if key >= 0 and not self.key_used[key]:
                self.key_used[key] = True
                changed = True
        return changed


def no_model_size_reg(n_columns: Int) raises -> TModelSizeReg:
    """(lane w1089g) The state whose every weight is 1, for a loop whose one
    instantiation weighs its levels (monotone constraints in the fold
    searcher) and a fit that does not give the parameter: the power 0 and no
    category statistic."""
    var none = List[Int]()
    return TModelSizeReg(0.0, n_columns, none, none, none, none)


struct TSizedLeaves(Movable):
    """(lane w1089h) `model_size_reg` in ONE TREE of Depthwise or Lossguide
    (THE LEAFWISE TREES): the tree's marks, the weights of the leaves about to
    be scored, and Depthwise's order of splits. Both columns' drivers
    (`greedy_subsets_searcher/greedy_search_helper_depthwise.mojo`,
    `gbdt/host/gbdt_oracle_depthwise.mojo`) hold one a tree, in the
    instantiation such a fit runs. Host integers over the fit's columns and the
    tree's leaves, never rows."""

    #: the fit's state, its `tree_used` this tree's marks, its
    #: `level_weights` the weights `stage_weights` laid
    var state: TModelSizeReg
    #: the rank of the most distinct count among the tree's statistics; -1:
    #: the tree holds none
    var most: Int
    #: the root is scored against a most of 1 (THE LEAFWISE TREES)
    var bare_root: Bool
    #: Depthwise: the leaves in the order their splits are taken; `head` the
    #: next one
    var queue: List[Int]
    var head: Int

    def __init__(
        out self, state: TModelSizeReg, folds: List[Int], depthwise: Bool, first_tree: Bool
    ):
        """The next tree of the fit: `folds[c]` above 0 says column `c` has
        borders; `first_tree`: the model holds no tree yet. `state` is copied,
        the pairs `raise_leafwise` raised in it, so a tree raises none but the
        first Depthwise root's."""
        self.state = state.copy()
        self.state.begin_tree(1)
        self.most = self.state.most_of(folds)
        self.bare_root = depthwise and first_tree
        self.queue = List[Int]()
        self.queue.append(0)
        self.head = 0

    def stage_weights(mut self, root: Bool):
        """The weights of the leaves about to be scored, one a column, into
        `state.level_weights`: 1 for a statistic a tree of the model or an
        earlier split of this one used. Once a round; a loop over the fit's
        columns."""
        for c in range(self.state.n_columns):  # driver-loop: over the fit's columns (the round's weights)
            var key = Int(self.state.column_key[c])
            var w = Float32(1.0)
            if key >= 0 and self.most >= 0 and not self.state.key_used[key] and not self.state.tree_used[key]:
                var rank = self.state.key_rank[key]
                if root and self.bare_root:
                    w = model_size_weight(self.state.counts[rank], 1, self.state.reg)
                else:
                    w = self.state._pair_weight(rank, self.most if self.most >= rank else rank)
            self.state.level_weights[c] = w

    def mark(mut self, column: Int):
        """A split on `column` is taken: its statistic scores at 1 from the
        next round on."""
        self.state.mark_level(column)

    def add_sides(mut self, left: Int, right: Int):
        """Depthwise: the two sides of the split just taken, behind the leaves
        of their level."""
        self.queue.append(left)
        self.queue.append(right)

    def next_leaf(mut self, improving: List[Bool]) -> Int:
        """Depthwise: the next leaf to split, the first of the queue whose
        best split improves, -1 when none is left. Every leaf is looked at
        once a tree."""
        while self.head < len(self.queue):  # driver-loop: over the tree's leaves (each once)
            var leaf = self.queue[self.head]
            self.head += 1
            if leaf < len(improving) and improving[leaf]:
                return leaf
        return -1

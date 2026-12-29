# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""CatBoost's `model_size_reg`: the weights of a fit's category statistics in
its split scores, written once for both columns (lane w1089d, 2026-12-28).

`GradientBoosting(model_size_reg=r)`. GPU-free: no `max.gpu`, no kernel. The
device loop (`gbdt/methods/doc_parallel_boosting.mojo` `fit_with_test`'s
`size_reg` instantiation) and the CPU loop (`gbdt/host/gbdt_oracle.mojo`
`gbdt_host_boost`'s) each hold one `TModelSizeReg`, hand its weights to the
score of every level of a tree, and mark the tree's splits when it is grown.
The score kernels already multiply a candidate's gain by its column's weight
(`kernel/compute_scores.mojo`, `feature_weights`: 1.0 for every column of
every other fit).

THE RULE (CatBoost's CPU trainer; read for behaviour from its documentation
of the parameter and from the lane's probes of catboost 1.2.10: Q7 of
~/mojolearn-evidence/w1089/probes.txt and Q20 of probes2.txt, whose flips the
rule reproduces by hand: on Q20's rows the float split scores 0.8877 of the
statistic's under Cosine and 0.7605 under L2, and the fit moves from the
statistic to the float split between model_size_reg 0.125 and 0.1875 under
Cosine (2^-0.125 = 0.917, 2^-0.1875 = 0.878) and between 0.375 and 0.4375
under L2 (0.771, 0.738), as printed):

  A candidate split on a category statistic whose (kind of statistic,
  categorical feature) no tree of the model has used yet has its score
  multiplied by

      (1 + unique / max_unique) ^ -model_size_reg

  `unique`: the distinct categories of its feature in the training rows;
  `max_unique`: the most distinct categories over the fit's statistics. Once
  a tree splits on such a statistic, every statistic of that kind on that
  feature (each of its priors) scores at its own weight, 1, in every later
  tree: the model already pays for its table. A float or one-hot candidate
  always scores at 1. With no categorical feature held as a statistic the
  parameter changes nothing.

The marks are taken once a tree, from the splits the tree keeps (a level the
tree's gates dropped marks nothing). The power is taken in `core/soft_f64`
(integer arithmetic), so a weight is the same bits on every machine.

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
    fit of no statistic."""
    if max_unique < 1 or unique < 1:
        return Float32(1.0)
    var base = sf64_add(SF64_ONE, sf64_div(sf64_from_int(unique), sf64_from_int(max_unique)))
    return sf64_to_f32(sf64_pow(base, bitcast[DType.uint64](-reg)))


struct TModelSizeReg(Copyable, Movable):
    """One fit's `model_size_reg` state (module note): which of its columns
    are category statistics, of which key (kind, feature), which keys a tree
    has used, and the weight of every column as the next tree scores it."""

    var reg: Float64
    #: per learner column: its key, -1 for a column that is no statistic
    var column_key: List[Int]
    var key_kind: List[Int]
    var key_feature: List[Int]
    var key_unique: List[Int]
    var key_used: List[Bool]
    var max_unique: Int
    #: per learner column, for the next tree's scores
    var weights: List[Float32]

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
        self.column_key = List[Int](length=n_columns, fill=-1)
        self.key_kind = List[Int]()
        self.key_feature = List[Int]()
        self.key_unique = List[Int]()
        self.key_used = List[Bool]()
        self.max_unique = 0
        self.weights = List[Float32](length=n_columns, fill=Float32(1.0))
        for k in range(n):  # driver-loop: over the fit's category statistics (once per fit)
            var c = ctr_column[k]
            if c < 0 or c >= n_columns:
                raise Error(
                    "model_size_reg: a category statistic names a column"
                    " outside the fit's (an internal bookkeeping fault;"
                    " please report it)"
                )
            var key = -1
            for j in range(len(self.key_kind)):  # small-loop(the keys found so far)
                if self.key_kind[j] == ctr_kind[k] and self.key_feature[j] == ctr_feature[k]:
                    key = j
            if key < 0:
                key = len(self.key_kind)
                self.key_kind.append(ctr_kind[k])
                self.key_feature.append(ctr_feature[k])
                self.key_unique.append(ctr_unique[k])
                self.key_used.append(False)
            self.column_key[c] = key
            if ctr_unique[k] > self.max_unique:
                self.max_unique = ctr_unique[k]
        self.refresh()

    def refresh(mut self):
        """Every column's weight from the keys' marks (THE RULE). A loop
        over the fit's columns."""
        for c in range(len(self.column_key)):  # driver-loop: over the fit's columns
            var key = self.column_key[c]
            var w = Float32(1.0)
            if key >= 0 and not self.key_used[key]:
                w = model_size_weight(self.key_unique[key], self.max_unique, self.reg)
            self.weights[c] = w

    def mark_columns(mut self, split_columns: List[Int]) -> Bool:
        """A grown tree's splits (`split_columns`: the column of each level
        the tree keeps): their keys are used from the next tree on. Returns
        whether a weight changed. Once per tree; a loop over the tree's
        levels."""
        var changed = False
        for i in range(len(split_columns)):  # driver-loop: over one tree's levels
            var c = split_columns[i]
            if c < 0 or c >= len(self.column_key):
                continue
            var key = self.column_key[c]
            if key >= 0 and not self.key_used[key]:
                self.key_used[key] = True
                changed = True
        if changed:
            self.refresh()
        return changed

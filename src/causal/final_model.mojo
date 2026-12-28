# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""DRLearner's FINAL STAGE OF NESTED ESTIMATORS (lane w1061, 2026-12-28): econml's DRLearner(model_final=, featurizer=).

  featurizer   any transformer of the library, fitted on X alone; its answer phi(X) is what the final model reads, at the fit
               and in effect(X). The nuisance models read X itself.
  model_final  any regressor of the library, fitted on (phi(X), the pseudo-outcome rounded once to float32) with the rows'
               weights; effect(X) is its prediction. None: the least squares of causal/dr.mojo THE FINAL MODEL.

Each is held as a CLONE made when the learner is made (core/nested_regressor.mojo, the entry RANSACRegressor's estimator uses:
a leaf, a pipeline or another meta-estimator), whose handle is the learner's (`CausalNested.final`, `.featurizer`), and a FITTED
STATE of it, which is the fit's (`FinalFit`). A member may borrow the rows it was fitted on, so `FinalFit` holds those the
stage makes and the learner's state keeps X itself (causal/causal_member.mojo CAUSAL_B_DR_ROWS); a saved or copied learner
fits both again on what it kept, which gives the same bits.

COST: a learner with neither pays one compare a fit and one a call. The two fits are one after another by nature (the final
model reads the featurizer's answer); each runs on the column its estimator names. No module state."""
from core.nested_regressor import (
    nested_regressor_fit, nested_regressor_free, nested_regressor_predict, nested_transformer_apply, nested_transformer_width,
)
from causal.common import F64P, ptr32, to_f32


struct FinalFit(Copyable, Movable, Defaultable):
    """One fit's states of the two clones (0: none) and the float32 rows they were fitted on. The holder frees it
    (`free`): a copy names the same states."""
    var model: Int
    var featurizer: Int
    var columns: Int  # what the final model reads
    var rows: List[Float32]
    var targets: List[Float32]

    def __init__(out self):
        self.model = 0
        self.featurizer = 0
        self.columns = 0
        self.rows = List[Float32]()
        self.targets = List[Float32]()

    def free(mut self, final_clone: Int, featurizer_clone: Int):
        """The states freed, before the rows they may borrow. Never raises; two compares for a fit without."""
        nested_regressor_free(final_clone, self.model)
        nested_regressor_free(featurizer_clone, self.featurizer)
        self.model = 0
        self.featurizer = 0

    def featurize(mut self, clone: Int, x: Int, n: Int, d: Int) raises -> Int:
        """`clone` fitted on the n x d float32 rows at `x` (alive while the state is), and its answer of them: the address of
        n x `columns` float32 words."""
        self.featurizer = nested_regressor_fit(clone, x, 0, 0, n, d, 1)
        var columns = 0
        self.rows = final_features(clone, self.featurizer, x, n, d, columns)
        self.columns = columns
        return Int(ptr32(self.rows))

    def fit(mut self, clone: Int, x: Int, n: Int, k: Int, outcome: F64P, weights: Int) raises:
        """`clone` fitted on the n x k float32 rows at `x` (alive while the state is) and the n float64 pseudo-outcomes, with
        the rows' float32 `weights` (0: none)."""
        self.targets = List[Float32](length=n, fill=0.0)
        to_f32(outcome, n, ptr32(self.targets))
        self.model = nested_regressor_fit(clone, x, Int(ptr32(self.targets)), weights, n, k, 1)


def final_features(clone: Int, state: Int, x: Int, n: Int, d: Int, mut columns: Int) raises -> List[Float32]:
    """The fitted featurizer's float32 answer of the n x d rows at `x`."""
    columns = nested_transformer_width(clone, state)
    if columns < 1:
        raise Error("ValueError: DRLearner: the featurizer kept no column of X")
    var answer = List[Float32](length=n * columns, fill=0.0)
    nested_transformer_apply(clone, state, x, n, d, columns, Int(ptr32(answer)))
    return answer^


def final_effects(clone: Int, state: Int, x: Int, n: Int, k: Int) raises -> List[Float32]:
    """The fitted final model's float32 predictions of the n x k rows at `x`."""
    var answer = List[Float32](length=n, fill=0.0)
    _ = nested_regressor_predict(clone, state, x, n, k, 1, Int(ptr32(answer)))
    return answer^

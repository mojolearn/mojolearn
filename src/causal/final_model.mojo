# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""DRLearner's FINAL STAGE OF NESTED ESTIMATORS (lane w1061, 2026-12-28): econml's DRLearner(model_final=, featurizer=).

  featurizer   any transformer of the library, fitted on X alone; its answer phi(X) is what the final model reads, at the fit
               and in effect(X). The nuisance models read X itself.
  model_final  any regressor of the library, fitted once a treatment (econml clones it) on (phi(X), the treatment's
               pseudo-outcome rounded once to float32) with the rows' weights; the treatment's effect(X) over the control is its
               prediction. None: the least squares of causal/dr.mojo THE FINAL MODEL.

WITHOUT X the featurizer is passed over (econml's rule) and a model_final is fitted on one column of zeros. econml hands its
model_final an X of None, which its own StatsModelsLinearRegression reads as no column but the intercept's; the library's
regressors take rows, and a constant column says the same to them: a linear model with an intercept answers the pseudo-outcomes'
weighted mean, as that one does.

Each is held as a CLONE made when the learner is made (core/nested_regressor.mojo, the entry RANSACRegressor's estimator uses:
a leaf, a pipeline or another meta-estimator), whose handle is the learner's (`CausalNested.final`, `.featurizer`), and a FITTED
STATE of it, which is the fit's (`FinalFit`). A member may borrow the rows it was fitted on, so `FinalFit` holds those the
stage makes and the learner's state keeps X itself (causal/causal_member.mojo CAUSAL_B_DR_ROWS); a saved or copied learner
fits both again on what it kept, which gives the same bits.

A FIT ON SLOTS (causal/fit_there.mojo) runs both there where the estimators say so (`final_fits_there`):
the featurizer's answer and each treatment's targets are slots, of which the fitted states keep nothing (an estimator that keeps
rows of a slot copies them: core/member_abi.mojo THE LIFETIME RULE), so `FinalFit` holds none.

COST: a learner with neither pays one compare a fit and one a call. The final models' fits follow the featurizer's by nature (they
read its answer) and are independent of each other (`FinalFit.fit`); each runs on the column its estimator names. No module
state."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.device_route import DeviceRoute
from core.member_device_io import member_handoff_new
from core.member_predict_dst import MemberLeft
from core.nested_regressor import (
    NESTED_FACT_PARALLEL, NESTED_FACT_SLOTS, NESTED_FACT_SLOT_TRANSFORMS, NESTED_FACT_SLOT_WEIGHTS, nested_regressor_facts, nested_regressor_fit, nested_regressor_free, nested_regressor_predict,
    nested_transformer_apply, nested_transformer_width,
)
from core.step_words import StepWords  # a word by its place: the raw pointer is touched there alone
from causal.common import F32P, F64P, ptr32, tasks_for, to_f32
from causal.fit_there import slot_part, slot_word


struct FinalFit(Copyable, Movable, Defaultable):
    """One fit's states of the two clones (no models, 0: none) and the float32 rows they were fitted on. The holder frees it
    (`free`): a copy names the same states."""
    var models: List[Int]  # one a treatment
    var featurizer: Int
    var columns: Int  # what the final model reads
    var rows: List[Float32]
    var targets: List[Float32]

    def __init__(out self):
        self.models = List[Int]()
        self.featurizer = 0
        self.columns = 0
        self.rows = List[Float32]()
        self.targets = List[Float32]()

    def free(mut self, final_clone: Int, featurizer_clone: Int):
        """The states freed, before the rows they may borrow. Never raises; two compares for a fit without."""
        for j in range(len(self.models)):  # small-loop(the treatments' models)
            nested_regressor_free(final_clone, self.models[j])
        nested_regressor_free(featurizer_clone, self.featurizer)
        self.models.clear()
        self.featurizer = 0

    def own(self) -> Bool:
        """Whether the fit has a final stage of nested estimators."""
        return len(self.models) > 0 or self.featurizer != 0

    def featurize(mut self, clone: Int, x: Int, n: Int, d: Int) raises -> Int:
        """`clone` fitted on the n x d float32 rows at `x` (alive while the state is), and its answer of them: the address of
        n x `columns` float32 words."""
        self.featurizer = nested_regressor_fit(clone, x, 0, 0, n, d, 1)
        var columns = 0
        self.rows = final_features(clone, self.featurizer, x, n, d, columns)
        self.columns = columns
        return Int(ptr32(self.rows))

    def fit(mut self, clone: Int, x: Int, n: Int, k: Int, outcome: F64P, treatments: Int, weights: Int) raises:
        """`clone` fitted once a treatment on the n x k float32 rows at `x` (alive while the states are) and the treatment's n
        float64 pseudo-outcomes, with the rows' float32 `weights` (0: none). Independent fits: over the host's cores where the
        estimator allows it, else one after another (a member's FIT is one model). A refusal leaves the states made so far to
        `free`."""
        self.targets = List[Float32](length=treatments * n, fill=0.0)
        to_f32(outcome, treatments * n, ptr32(self.targets))
        self.models = List[Int](length=treatments, fill=0)
        var y = Int(ptr32(self.targets))
        if treatments == 1 or not MEMBER_ROUTE_COLUMN_HOST or (nested_regressor_facts(clone) & NESTED_FACT_PARALLEL) == 0:
            for j in range(treatments):  # driver-loop: over the treatments' models
                self.models[j] = nested_regressor_fit(clone, x, y + 4 * n * j, weights, n, k, 1)
            return
        var failures = List[String](length=treatments, fill=String(""))
        var fail = failures.unsafe_ptr()
        var states = self.models.unsafe_ptr()

        def one(j: Int) {imm clone, imm x, imm y, imm weights, imm n, imm k, imm fail, imm states}:
            try:
                states[unsafe_offset=j] = nested_regressor_fit(clone, x, y + 4 * n * j, weights, n, k, 1)
            except problem:
                fail[unsafe_offset=j] = String(problem)

        host_parallelize(one, treatments, treatments * n * (64 + 32 * (k + 1)))
        for j in range(treatments):  # small-loop(one failure word a treatment)
            if failures[j].byte_length() > 0:
                raise Error(failures[j])


    def featurize_there(mut self, route: DeviceRoute, clone: Int, x: Int, n: Int, d: Int) raises -> MemberLeft:
        """`featurize` of the rows in the slot `x` names: the answer's slot, which the caller holds past the fits that read it."""
        self.featurizer = nested_regressor_fit(clone, x, 0, 0, n, d, 1)
        var columns = 0
        var answer = final_features_there(route, clone, self.featurizer, x, n, d, columns)
        self.columns = columns
        return answer^

    def fit_there(mut self, route: DeviceRoute, clone: Int, x: Int, n: Int, k: Int, targets: MemberLeft, treatments: Int,
                  weights: Int) raises:
        """`fit` on slots: the rows, the `targets` (the pseudo-outcomes rounded once to float32, n a treatment) and the weights
        (0: none) are words of slots."""
        self.models = List[Int](length=treatments, fill=0)
        for j in range(treatments):  # driver-loop: over the treatments' models (a fit on the device each)
            var own = slot_part(route, targets, j * n, n)
            self.models[j] = nested_regressor_fit(clone, x, slot_word(own), weights, n, k, 1)
            _ = own.slot.given()  # read by the fit above


def final_fits_there(final_clone: Int, featurizer_clone: Int, weighted: Bool) raises -> Bool:
    """Whether a final stage of these clones (0: none) is fitted on slots with nothing brought home. One or two late-entry
    reads, once a fit of a learner that has one."""
    if final_clone != 0:
        var wants = NESTED_FACT_SLOTS | (NESTED_FACT_SLOT_WEIGHTS if weighted else 0)
        if (nested_regressor_facts(final_clone) & wants) != wants:
            return False
    return featurizer_clone == 0 or (nested_regressor_facts(featurizer_clone) & NESTED_FACT_SLOT_TRANSFORMS) != 0


def final_features_there(route: DeviceRoute, clone: Int, state: Int, x: Int, n: Int, d: Int, mut columns: Int) raises -> MemberLeft:
    """`final_features` of the rows in the slot `x` names, left in a slot."""
    columns = nested_transformer_width(clone, state)
    if columns < 1:
        raise Error("ValueError: DRLearner: the featurizer kept no column of X")
    var answer = MemberLeft(member_handoff_new(route, n, columns))
    nested_transformer_apply(clone, state, x, n, d, columns, slot_word(answer))
    return answer^


def final_features(clone: Int, state: Int, x: Int, n: Int, d: Int, mut columns: Int) raises -> List[Float32]:
    """The fitted featurizer's float32 answer of the n x d rows at `x`."""
    columns = nested_transformer_width(clone, state)
    if columns < 1:
        raise Error("ValueError: DRLearner: the featurizer kept no column of X")
    var answer = List[Float32](length=n * columns, fill=0.0)
    nested_transformer_apply(clone, state, x, n, d, columns, Int(ptr32(answer)))
    return answer^


def final_effects(clone: Int, state: Int, x: Int, n: Int, k: Int, dst: Int) raises:
    """One treatment's fitted final model's float32 predictions of the n x k rows at `x`, n words at `dst`."""
    _ = nested_regressor_predict(clone, state, x, n, k, 1, dst)


def predictions_less(one: F32P, two: F32P, n: Int, dst: F64P):
    """dst[i] = one[i] - two[i], each widened first (causal/device_dr.mojo EF_GIVEN_TWO), rows split across the host cores."""
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)
    var a = StepWords[DType.float32](one)
    var b = StepWords[DType.float32](two)
    var into = StepWords[DType.float64](dst)

    def less(unit: Int) {imm chunk, imm n, imm a, imm b, imm into}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's words
            into.store(i, Float64(a.load(i)) - Float64(b.load(i)))

    host_parallelize(less, units)

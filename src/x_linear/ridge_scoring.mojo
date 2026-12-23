# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`scoring` OF RidgeCV AND RidgeClassifierCV (lane w708a; scikit-learn 1.9.1 _ridge.py `_RidgeGCV._score` with cv=None,
GridSearchCV over Ridge / RidgeClassifier with a cv).

The name is resolved once, at admission: core/schema/xlinear.json maps it to the search scorers' code
(core/msel_scorer_words.mojo, an append-only table), a FIT option word; 0 is scoring=None, which never reaches this file.
A score is one call of the metrics' own body (core/seam_scorer.mojo `seam_msel_scorer_value`, what a GridSearchCV fold
runs) on this column's metric program (the route's `third`) or, for r2 / MSE / MAE / RMSE of one output unweighted, the
public metric's kernel (`fifth`): the same number metrics.* answers.

THE LEAVE-ONE-OUT PREDICTIONS (cv=None): the fit keeps n x T x A of them (x_linear/ridge.mojo `ridge_predict_cell`, one
launch an alpha on a GPU column); per alpha its column is laid out for the metric here, and the first best score wins.
A classifier's prediction is the class of the largest of its T coded predictions, or with two classes (one coded
target) the sign's: scikit-learn 1.9.1 takes argmax over that single column there, which names one class for every
row and scores a constant (every alpha 1.0 under 'accuracy'), so the first alpha would always win.

COST: per alpha one layout pass over n x T words (split over the workers) and one metric run; nothing on the default
path. Serial by nature: one metric runs at a time on the estimator's one device."""
from core.arena_prog_run import MetricRoute
from core.device_route import DeviceRoute, DEVICE_GPU
from core.entry_table import entry_ref_unresolved
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.member_abi import MEMBER_OP_DECISION
from core.msel_scorer_words import MselScorer, msel_scorer_positive_kind, msel_scorer_row, msel_scorer_weighted
from core.msel_scorer_words import SCORER_POSITIVE_ABSENT, SCORER_POSITIVE_LABEL_ONE, msel_scorer_regression
from core.seam_scorer import seam_msel_scorer_value
from x_linear.ridge import BIG_ERR

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]


struct XlRidgeScorer(Copyable, Movable):
    """A `scoring` resolved for one fit: the table row, this column's metric program, the class count (0: a regressor)
    and the code of the label 1 for the scorers of a positive class."""
    var row: MselScorer
    var program: MetricRoute
    var classes: Int
    var positive: Int

    def __init__(out self, code: Int, route: DeviceRoute, classes: Int, label_one: Int, estimator: String) raises:
        """`label_one`: 1 + the class code of the label 1, 0 when the fit does not know its labels (class codes given
        by a meta-estimator), below 0 when 1 is no label."""
        if not route.has_third:
            raise Error("ImportError: mojolearn " + estimator + ": scoring needs the metrics program, which this route "
                        + "does not carry")
        self.row = msel_scorer_row(code)
        self.program = MetricRoute(route.third.call, route.device == DEVICE_GPU, True)
        self.classes = classes
        self.positive = -1
        if route.has_fifth:
            self.row.kernel = route.fifth
            self.row.kernel_ok = True
        if msel_scorer_regression(self.row) != (classes == 0):
            raise Error("ValueError: mojolearn " + estimator + ": scoring='" + String(self.row.name)
                        + "' does not score this estimator")
        if classes == 0 or msel_scorer_positive_kind(self.row) != SCORER_POSITIVE_LABEL_ONE:
            if self.row.op == MEMBER_OP_DECISION and classes > 2:
                raise Error("ValueError: multi_class must be in ('ovo', 'ovr')")
            return
        if classes > 2:
            raise Error("ValueError: Target is multiclass but average='binary'. Please choose another average setting, "
                        + "one of ['micro', 'macro', 'weighted'].")
        if label_one == 0:
            raise Error("ValueError: mojolearn " + estimator + ": scoring='" + String(self.row.name) + "' scores the "
                        + "label 1, and this fit was given class codes without their labels; use an averaged scorer "
                        + "such as 'f1_macro'")
        if label_one < 0:
            raise Error("ValueError: pos_label=1 is not a valid label")
        self.positive = label_one - 1

    def decision(self) -> Bool:
        """The scorer reads the decision values, not the predicted classes."""
        return self.row.op == MEMBER_OP_DECISION

    def score(self, truth: Int, response: Int, count: Int, cols: Int, weights: Int,
              mut notices: List[Float64]) raises -> Float64:
        """scorer(y_true, y_pred) over `count` rows: float32 count x `cols` targets and predictions of a regressor;
        int32 class codes and predicted codes, or a float32 decision column, of a classifier. `weights`: count float32
        sample weights (0: none), read by the metrics that take them, as GridSearchCV passes them."""
        var row = self.row
        if weights != 0 and msel_scorer_weighted(row):
            row.w_at = weights
            row.w_n = count
        return seam_msel_scorer_value(self.program, entry_ref_unresolved(), List[String](), row, truth, response, count,
                                      self.classes, cols, self.positive, notices)


def ridge_alpha_scored(mean_error: Float32) -> Bool:
    """Whether an alpha of a leave-one-out fit has predictions: its float32 factor was trusted."""
    return mean_error < BIG_ERR


def ridge_loo_column(predictions: Int, n: Int, t_n: Int, a_n: Int, a: Int, by_target: Bool, dst: Int):
    """Alpha `a`'s n x T predictions out of the fit's (sample, target, alpha) words, row-major, or with `by_target` one
    target after another."""
    var src = _F32P(unsafe_from_address=predictions)
    var out_p = _F32P(unsafe_from_address=dst)
    var tasks = host_predict_task_count_work(n, n * t_n)
    var chunk = host_predict_chunk(n, tasks)

    def rows(task: Int) {imm src, imm out_p, imm n, imm t_n, imm a_n, imm a, imm by_target, imm chunk}:
        for i in range(task * chunk, min(task * chunk + chunk, n)):
            for t in range(t_n):
                out_p[t * n + i if by_target else i * t_n + t] = src[(i * t_n + t) * a_n + a]

    host_parallelize(rows, tasks)


def ridge_response_codes(response: Int, n: Int, t_n: Int, dst: Int):
    """The class codes of n x T float32 coded predictions or decision values: the first largest of a row, or with one
    column 1 where it is above 0 (RidgeClassifier.predict's rule)."""
    var src = _F32P(unsafe_from_address=response)
    var out_p = _I32P(unsafe_from_address=dst)
    var tasks = host_predict_task_count_work(n, n * t_n)
    var chunk = host_predict_chunk(n, tasks)

    def rows(task: Int) {imm src, imm out_p, imm n, imm t_n, imm chunk}:
        for i in range(task * chunk, min(task * chunk + chunk, n)):
            if t_n == 1:
                out_p[i] = Int32(1 if src[i] > Float32(0) else 0)
                continue
            var best = 0
            for t in range(1, t_n):
                if src[i * t_n + t] > src[i * t_n + best]:
                    best = t
            out_p[i] = Int32(best)

    host_parallelize(rows, tasks)

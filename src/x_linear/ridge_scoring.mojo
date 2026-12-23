# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`scoring` OF RidgeCV AND RidgeClassifierCV (lane w708a; scikit-learn 1.9.1 _ridge.py `_RidgeGCV._score` with cv=None,
GridSearchCV over Ridge / RidgeClassifier with a cv).

The name is resolved once, at admission: core/schema/xlinear.json maps it to the search scorers' code
(core/msel_scorer_words.mojo, an append-only table), a FIT option word; 0 is scoring=None, which never reaches this file.
A score is one call of the metrics' own body (core/seam_scorer.mojo `seam_msel_scorer_value`, what a GridSearchCV fold
runs) on this column's metric program (the route's `third`; the clustering scorers' entry its `second`) or, for r2 / MSE
/ MAE / RMSE of one output unweighted, the public metric's kernel (`fifth`): the same number metrics.* answers.

THE LEAVE-ONE-OUT PREDICTIONS (cv=None): the fit keeps n x T x A of them (x_linear/ridge.mojo `ridge_predict_cell`, one
launch an alpha on a GPU column); per alpha its column is laid out for the metric here, and the first best score wins.
A classifier's prediction is the class of the largest of its T coded predictions.

TWO CLASSES WITH cv=None (lane w708b), scikit-learn 1.9.1's exact behaviour. RidgeClassifierCV.fit hands _RidgeGCV the
binarized Y, ONE column of -1 / 1. `_score` then takes the true classes as argmax(Y, axis=1), 0 for every row; the
estimator it scores, _IdentityClassifier(classes=arange(1)), knows the one class 0 and answers argmax over the one
column, 0 for every row. So every alpha has the same score, whatever the predictions, and the first alpha is chosen:
  * accuracy, balanced_accuracy, the _macro / _micro / _weighted averages and the clustering scores: the metric of two
    constant vectors (1.0 for accuracy);
  * f1, precision, recall, jaccard, average_precision: refused by utils/_response.py `_get_response_values`, whose
    pos_label 1 is not among the classes [0];
  * roc_auc: one class present, NaN with a warning; top_k_accuracy: refused by the metric.
`one_class_score` is that one score; no leave-one-out prediction is read for it. With a cv the scorers read the labels
as they are, and a two-class fit is scored as GridSearchCV scores it.

COST: per alpha one layout pass over n x T words (split over the workers) and one metric run (with two classes one
metric run in all); nothing on the default path. Serial by nature: one metric runs at a time on the estimator's one
device."""
from core.arena_prog_run import MetricRoute
from core.device_route import DeviceRoute, DEVICE_GPU
from core.entry_table import EntryRef
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.member_abi import MEMBER_OP_DECISION
from core.msel_scorer_words import MselScorer, msel_scorer_positive_kind, msel_scorer_row, msel_scorer_weighted
from core.member_notice_code_cv_score import MEMBER_NOTICE_CV_SCORE_FAILED
from core.member_notices import member_notice_add
from core.msel_scorer_words import SCORER_POSITIVE_ABSENT, SCORER_POSITIVE_LABEL_ONE, msel_scorer_regression
from core.nan_canon import nan_f64
from core.seam_scorer import seam_msel_scorer_value
from x_linear.ridge import BIG_ERR

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]


struct XlRidgeScorer(Copyable, Movable):
    """A `scoring` resolved for one fit: the table row, this column's metric program, the class count (0: a regressor)
    and the code of the label 1 for the scorers of a positive class."""
    var row: MselScorer
    var program: MetricRoute
    var cluster: EntryRef
    var classes: Int
    var positive: Int
    var refusal: String

    def __init__(out self, code: Int, route: DeviceRoute, classes: Int, label_one: Int, estimator: String) raises:
        """`label_one`: 1 + the class code of the label 1 (a fit on bare class codes: the codes are its labels), below
        0 when 1 is no label, 0 when the fit does not know its labels (the codes a meta-estimator hands it).
        `refusal`: scikit-learn's refusal of every score of this fit, raised by `score`, so that a cv's splits score
        NaN with a notice, as GridSearchCV's; empty for none."""
        if not route.has_third or not route.has_second:
            raise Error("ImportError: mojolearn " + estimator + ": scoring needs the metrics programs, which this "
                        + "route does not carry")
        var gpu = route.device == DEVICE_GPU
        self.row = msel_scorer_row(code)
        self.program = MetricRoute(route.third.call, gpu, True, gpu)
        self.cluster = route.second
        self.classes = classes
        self.positive = -1
        self.refusal = String("")
        if route.has_fifth:
            self.row.kernel = route.fifth
            self.row.kernel_ok = True
        if msel_scorer_regression(self.row) != (classes == 0):
            raise Error("ValueError: mojolearn " + estimator + ": scoring='" + String(self.row.name)
                        + "' does not score this estimator")
        if classes == 0 or msel_scorer_positive_kind(self.row) != SCORER_POSITIVE_LABEL_ONE:
            return
        if self.row.op == MEMBER_OP_DECISION and classes > 2:
            return  # average_precision: one curve a class, which reads no label 1
        if label_one == 0:
            raise Error("ValueError: mojolearn " + estimator + ": scoring='" + String(self.row.name) + "' scores the "
                        + "label 1, and inside a meta-estimator this fit is given class codes, not the labels; use an "
                        + "averaged scorer such as 'f1_macro' there")
        # more than two classes: the metric refuses a side that holds more than two labels ("Target is multiclass but
        # average='binary'") and scores one that holds two, as scikit-learn's
        self.positive = label_one - 1 if label_one > 0 else SCORER_POSITIVE_ABSENT
        if classes == 2 and label_one < 0:
            # utils/_response.py `_get_response_values`, before the metric runs
            self.refusal = "ValueError: pos_label=1 is not a valid label: It should be one of the fit's two classes"

    def decision(self) -> Bool:
        """The scorer reads the decision values, not the predicted classes."""
        return self.row.op == MEMBER_OP_DECISION

    def score(self, truth: Int, response: Int, count: Int, cols: Int, weights: Int,
              mut notices: List[Float64]) raises -> Float64:
        """scorer(y_true, y_pred) over `count` rows: float32 count x `cols` targets and predictions of a regressor;
        int32 class codes and predicted codes, or a float32 decision column, of a classifier. `weights`: count float32
        sample weights (0: none), read by the metrics that take them, as GridSearchCV passes them."""
        if self.refusal.byte_length() > 0:
            raise Error(self.refusal)
        var row = self.row
        if weights != 0 and msel_scorer_weighted(row):
            row.w_at = weights
            row.w_n = count
        var no_words = List[String]()
        return seam_msel_scorer_value(self.program, self.cluster, no_words, row, truth, response, count, self.classes,
                                      cols, self.positive, notices)

    def one_class_score(self, count: Int, weights: Int, mut notices: List[Float64]) raises -> Float64:
        """The one score of every alpha of a two-class fit with cv=None (the module's TWO CLASSES note): the metric of
        `count` rows all of class 0, all predicted class 0. One metric run a fit."""
        if msel_scorer_positive_kind(self.row) == SCORER_POSITIVE_LABEL_ONE:
            raise Error("ValueError: pos_label=1 is not a valid label: It should be one of [0]. With cv=None, "
                        + "scikit-learn's leave-one-out scores a two-class fit as the one class 0, which scoring='"
                        + String(self.row.name) + "' cannot score; pass a cv")
        # (zero words: the class codes 0, or for a scorer of decision values the values 0.0, which it does not read:
        # one class present is NaN or a refusal before any value)
        var truth = List[Int32](length=max(count, 1), fill=Int32(0))
        var response = List[Int32](length=max(count, 1), fill=Int32(0))
        var value = self.score(Int(truth.unsafe_ptr()), Int(response.unsafe_ptr()), count, 1, weights, notices)
        _ = len(truth)  # read through their addresses above
        _ = len(response)
        return value

    def split_score(self, truth: Int, response: Int, count: Int, cols: Int, weights: Int, split: Int, alpha: Int,
                    mut notices: List[Float64]) raises -> Float64:
        """`score` of one cv split and alpha: where the metric refuses its input (a negative prediction under
        'neg_mean_poisson_deviance'), NaN and a notice, as GridSearchCV's error_score=nan and its warning. A failure of
        the run itself (a RuntimeError or ImportError, a device's) is raised."""
        try:
            return self.score(truth, response, count, cols, weights, notices)
        except problem:
            var words = String(problem)
            if words.startswith("RuntimeError") or words.startswith("ImportError"):
                raise Error(words)
            member_notice_add(notices, MEMBER_NOTICE_CV_SCORE_FAILED, Float64(split), Float64(alpha))
            return nan_f64()

    def check_weighted(self, estimator: String) raises:
        """cv=None with sample weights: scikit-learn hands them to the scorer, and one whose metric takes none refuses
        them. (With a cv they are not handed to it.)"""
        if not msel_scorer_weighted(self.row):
            raise Error("TypeError: mojolearn " + estimator + ": scoring='" + String(self.row.name) + "' takes no "
                        + "sample_weight, which cv=None scores with; pass a cv, or fit without sample weights")


def ridge_best_mean(means: List[Float64]) -> Int:
    """GridSearchCV's choice: the first largest mean score, a NaN mean ranked last (every mean NaN: the first)."""
    var best = 0
    for a in range(1, len(means)):  # small-loop(the alpha grid)
        if means[a] > means[best] or (means[best] != means[best] and means[a] == means[a]):
            best = a
    return best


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
    """The class codes of n x T float32 coded predictions (T >= 3 classes): the first largest of a row."""
    var src = _F32P(unsafe_from_address=response)
    var out_p = _I32P(unsafe_from_address=dst)
    var tasks = host_predict_task_count_work(n, n * t_n)
    var chunk = host_predict_chunk(n, tasks)

    def rows(task: Int) {imm src, imm out_p, imm n, imm t_n, imm chunk}:
        for i in range(task * chunk, min(task * chunk + chunk, n)):
            var best = 0
            for t in range(1, t_n):
                if src[i * t_n + t] > src[i * t_n + best]:
                    best = t
            out_p[i] = Int32(best)

    host_parallelize(rows, tasks)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LABEL -1 BELOW ANOTHER META-ESTIMATOR: a SelfTrainingClassifier, a LabelPropagation and a LabelSpreading read the
number -1 in y as "no label" and know the other classes only (scikit-learn 1.9.1 semi_supervised/_self_training.py
`has_label = y != -1`, _label_propagation.py `classes[classes != -1]`). A meta-estimator that hands them y as given (a
Pipeline, a search, a MultiOutputClassifier, a ClassifierChain, a CalibratedClassifierCV) must hand them the mark, not a
class that sorts where -1 does.

What each hands down here is class codes, so the mark has one form everywhere: THE CODE -1, the other classes numbered
0 .. without it, as such an estimator's own fit is given it (core/member_labels.mojo `member_labels_encode_unlabeled`).
`meta_semi_admit` makes a fit's codes so, once, and the classes of the fit become the ones that estimator answers (a
Pipeline's `classes_` is its last step's, a search's its best estimator's, a MultiOutputClassifier's its estimators').
The meta-estimators that hand codes of their own (a Voting, a Stacking, a Bagging, a OneVsRest) hand none: scikit-learn's
label encoder makes -1 a class there.

Where the meta-estimator reads -1 as a class beside that: a search's folds and scores (msel_search_run.mojo
`MselSearchPlan.semi`), a Pipeline's other steps that read y (ensemble_member.mojo `_fit_pipe`), a calibration's classes
(`_fit_cal`): those keep y's own classes and take the mark back from its place among them.

SECOND BINARY: no state. Cost: for a fit whose estimator is no such one, the compares of `meta_plan_semi`; for the others
one pass over the rows' codes, over the host's cores, beside the encode that made them.
"""
from std.memory import bitcast
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.member_abi import MemberPlan, MEMBER_I64
from core.member_labels_types import MemberLabels
from core.meta_words import MetaAdmitFit
from ensemble.ensemble_member import (
    meta_plan_semi, meta_plan_search_kept, SEMI_NONE, SEMI_ENDS, SEMI_BINARY, SEMI_CALIBRATED,
)


def meta_unlabelled_class(labels: MemberLabels) -> Int:
    """The class code of the number -1 among a fit's labels, else -1 (a text never is it). Once per fit."""
    if labels.is_text():
        return -1
    for c in range(labels.count()):  # small-loop(the fit's classes, once per fit)
        if labels.dtype == MEMBER_I64:
            if bitcast[DType.int64](labels.words[c]) == Int64(-1):
                return c
        elif bitcast[DType.float64](labels.words[c]) == -1.0:
            return c
    return -1


def meta_labels_without(labels: MemberLabels, u: Int) -> MemberLabels:
    """These numeric classes without class `u`."""
    var words = List[UInt64](capacity=labels.count())
    for c in range(labels.count()):  # small-loop(the classes)
        if c != u:
            words.append(labels.words[c])
    return MemberLabels(labels.dtype, words^)


def meta_unlabelled_kept(labels: MemberLabels) -> List[Int]:
    """[how many classes y holds, the place among them of each one but -1]: what the RUN of a search and a calibration read
    beside codes that leave -1 out. Empty when y holds no -1."""
    var kept = List[Int]()
    var u = meta_unlabelled_class(labels)
    if u < 0:
        return kept^
    kept.append(labels.count())
    for c in range(labels.count()):  # small-loop(the classes)
        if c != u:
            kept.append(c)
    return kept^


def meta_output_codes(mut fit: MetaAdmitFit, j: Int, var place: List[Int32]):
    """Output `j`'s codes of `fit` (0 .. as many as `place` has words) replaced by `place`'s: one pass over the rows, over
    the host's cores. The one body of every admission that writes a fit's codes over other classes."""
    var n = fit.rows
    var outputs = fit.outputs
    var codes = List[Int32]()
    swap(codes, fit.codes)  # (moved out for the tasks and back after them: no copy)
    var tasks = max(host_predict_task_count_work(n, 3 * n), 1)
    var chunk = host_predict_chunk(n, tasks)

    def _part(t: Int) {mut codes, imm place, imm n, imm outputs, imm j, imm chunk}:
        for i in range(t * chunk, min((t + 1) * chunk, n)):
            var at = i * outputs + j
            codes[at] = place[Int(codes[at])]

    host_parallelize(_part, tasks)
    swap(codes, fit.codes)


def meta_unlabel(mut fit: MetaAdmitFit, j: Int) -> Bool:
    """Output `j` of `fit` without the class -1: its rows get the code -1, the other classes are numbered without it, its
    count follows. False, nothing changed, when y holds none. Once per such output per fit."""
    var u = meta_unlabelled_class(fit.labels[j])
    if u < 0:
        return False
    var place = List[Int32](capacity=fit.labels[j].count())
    for c in range(fit.labels[j].count()):  # small-loop(the classes)
        place.append(Int32(-1) if c == u else Int32(c if c < u else c - 1))
    meta_output_codes(fit, j, place^)
    fit.labels[j] = meta_labels_without(fit.labels[j], u)
    if j < len(fit.counts):
        fit.counts[j] = fit.labels[j].count()
    return True


def meta_semi_binary_refusal(count: Int) -> String:
    """A threshold classifier over an estimator that knows one class fewer than y's `count`, -1 among them: scikit-learn
    refuses more than two at the fit (`type_of_target`) and an estimator of one at every predict
    (`_get_response_values_binary`): both at the fit here."""
    if count > 2:
        return String("ValueError: Only binary classification is supported. Unknown label type: multiclass")
    return "ValueError: Expected 'estimator' to be a binary classifier. Got " + String(count - 1) + " classes instead."


def meta_semi_admit(plan: MemberPlan, mut fit: MetaAdmitFit, owner: String) raises -> Int:
    """THE ONE ADMISSION of the module note, for a meta-estimator whose nested estimator (`plan`, as this fit reads it) is
    handed y as given: `fit`'s labels, encoded with -1 among them, are written without it when that estimator reads -1 as
    no label. A calibration in between answers all of y's classes and hands the mark on itself, so its entry is told where
    it is and `fit` stays. Answers what `plan` ends in (SEMI_*). Once per fit: a compare for a leaf, a locked read a
    meta-estimator below."""
    var holder = 0
    var semi = meta_plan_semi(plan, holder)
    if semi == SEMI_NONE or len(fit.labels) == 0:
        return semi
    if semi == SEMI_CALIBRATED:
        var kept = meta_unlabelled_kept(fit.labels[0])
        for j in range(1, len(fit.labels)):  # small-loop(the outputs: one calibration is copied for each)
            if (meta_unlabelled_class(fit.labels[j]) != meta_unlabelled_class(fit.labels[0])
                    or (len(kept) > 0 and fit.labels[j].count() != fit.labels[0].count())):
                raise Error("ValueError: mojolearn: " + owner + ": a CalibratedClassifierCV over an estimator that reads -1 "
                            + "as no label is copied for every output, so -1 must stand at one place in each output's "
                            + "sorted classes, or in none")
        meta_plan_search_kept(holder, kept)
        return semi
    for j in range(len(fit.labels)):  # small-loop(the outputs of y)
        if semi == SEMI_ENDS:
            _ = meta_unlabel(fit, j)
        elif meta_unlabelled_class(fit.labels[j]) >= 0:
            raise Error(meta_semi_binary_refusal(fit.labels[j].count()))
    return semi

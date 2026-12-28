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
`MselSearchPlan.semi`), a Pipeline's other steps that read y (ensemble_member.mojo `_pipe_step_codes`), a calibration's
classes (`_cal_semi_codes`), a chain's columns (`_chain_semi`): those keep y's own classes and take the mark back from its
place among them. The words of the labels alone are core/meta_words.mojo's, which the member reads too.

SECOND BINARY: no state. Cost: for a fit whose estimator is no such one, the compares of `meta_plan_semi`; for the others
one pass over the rows' codes, over the host's cores, beside the encode that made them.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.member_abi import MemberPlan
from core.member_labels_types import MemberLabels
from core.meta_words import (
    MetaAdmitFit, meta_unlabelled_class, meta_labels_without, meta_unlabelled_kept, meta_unlabelled_places,
    meta_semi_binary_refusal, meta_semi_calibrated_refusal,
)
from ensemble.ensemble_member import (
    meta_plan_semi, meta_plan_search_kept, SEMI_NONE, SEMI_ENDS, SEMI_CALIBRATED,
)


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
    meta_output_codes(fit, j, meta_unlabelled_places(fit.labels[j].count(), u))
    fit.labels[j] = meta_labels_without(fit.labels[j], u)
    if j < len(fit.counts):
        fit.counts[j] = fit.labels[j].count()
    return True


def meta_semi_apart(labels: List[MemberLabels]) -> Bool:
    """Whether one calibration cannot be told where the label -1 stands for every output of `labels`: it stands at another
    place among one's classes, or among another number of them. A few compares an output, once per fit."""
    for j in range(1, len(labels)):  # small-loop(the outputs)
        var u = meta_unlabelled_class(labels[j])
        if u != meta_unlabelled_class(labels[0]) or (u >= 0 and labels[j].count() != labels[0].count()):
            return True
    return False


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
        if meta_semi_apart(fit.labels):
            raise Error(meta_semi_calibrated_refusal(owner))
        meta_plan_search_kept(holder, meta_unlabelled_kept(fit.labels[0]))
        return semi
    for j in range(len(fit.labels)):  # small-loop(the outputs of y)
        if semi == SEMI_ENDS:
            _ = meta_unlabel(fit, j)
        elif meta_unlabelled_class(fit.labels[j]) >= 0:
            raise Error(meta_semi_binary_refusal(fit.labels[j].count()))
    return semi

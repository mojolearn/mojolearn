# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LABEL 1 OF A FIT WHOSE SCORER READS A POSITIVE CLASS (RidgeClassifierCV's `scoring='f1'`, 'precision', 'recall',
'jaccard' and 'average_precision': scikit-learn's pos_label 1), as one word: 1 + its class code, below 0 when 1 is no
label of the fit. The member is handed class codes, so whoever knows the labels says the word:

  a fit through the C door     `call.value`, from the fit's labels (`member_labels_one`; class codes are their own
                               labels: the code 1)
  a fit a meta-estimator makes  (lane w708c) the nested plan's second fit option word (MEMBER_LABEL_ONE_WORD), resolved
                               as scikit-learn hands that estimator its y:
      * Voting, Stacking, Bagging, one-vs-rest, one-vs-one and output-code classifiers fit it on codes, which are then
        its labels: the code 1, set at the construction (`member_label_one_carry`)
      * every other classifier meta-estimator hands its own y down: the word of ITS labels, which the C door puts in the
        meta-estimator's `call.value` and its FIT writes on the plans below it (ensemble/ensemble_member.mojo
        `_label_one_down`, MultiOutputClassifier's per output: ensemble/meta_admit_vote.mojo)
      * a fold or unit that lacks a class and is re-coded: the word over the classes it holds
        (`member_plan_label_one_narrow`)

Metadata only: a few words per fit, nothing per row. No Python, no state."""
from std.memory import bitcast
from core.member_abi import MemberPlan, MEMBER_I64
from core.member_families import MEMBER_FAMILY_XLINEAR
from core.member_labels_types import MemberLabels
# the fit option word of a nested RidgeClassifierCV that holds the label 1's word (a leaf its member reads)
from core.member_label_one_slot import MEMBER_LABEL_ONE_WORD, MEMBER_LABEL_ONE_WORD_LCV
from core.nan_canon import nan_f64

#: RidgeClassifierCV's kind word (x_linear/xlinear_member.mojo XL_MEMBER_RIDGE_CLASSIFIER_CV; core imports no family)
comptime MEMBER_XL_RIDGE_CLASSIFIER_CV = 18
#: LogisticRegressionCV's (XL_MEMBER_LOGISTIC_CV): its `scoring` reads the label 1 too (lane w999)
comptime MEMBER_XL_LOGISTIC_CV = 13
#: the word of a fit on class codes: the code 1
comptime _CODE_ONE = 2.0


@always_inline
def member_label_one_at(family: Int, kind: Int) -> Int:
    """The fit option word of an estimator that holds the label 1's word, the one after its `scoring`; -1 for an
    estimator with no such word."""
    if family != MEMBER_FAMILY_XLINEAR:
        return -1
    if kind == MEMBER_XL_RIDGE_CLASSIFIER_CV:
        return MEMBER_LABEL_ONE_WORD
    return MEMBER_LABEL_ONE_WORD_LCV if kind == MEMBER_XL_LOGISTIC_CV else -1


def member_label_one_word(labels: MemberLabels) -> Float64:
    """1 + the class code of the label 1 among one output's `labels`, -1 when 1 is none of them."""
    if labels.is_text():
        return -1.0
    for c in range(labels.count()):  # small-loop(the classes, once per such fit)
        var value = (Float64(bitcast[DType.int64](labels.words[c])) if labels.dtype == MEMBER_I64
                     else bitcast[DType.float64](labels.words[c]))
        if value == 1.0:
            return Float64(c + 1)
    return -1.0


def member_labels_one(labels: List[MemberLabels], classes: Int) -> Float64:
    """The word of a fit over `labels` (one item an output; empty: a fit on class codes, `classes` of them). NaN when
    several outputs disagree: no one word serves them."""
    if len(labels) == 0:
        return _CODE_ONE if classes >= 2 else -1.0
    var word = member_label_one_word(labels[0])
    for j in range(1, len(labels)):  # small-loop(the outputs, once per such fit)
        if member_label_one_word(labels[j]) != word:
            return nan_f64()
    return word


def member_label_one_carry(family: Int, kind: Int, mut words: List[Float64]):
    """A nested RidgeClassifierCV or LogisticRegressionCV with a `scoring`: its fit option words gain the label 1's,
    first that of codes. A compare for every other nested estimator, once per construction."""
    var at = member_label_one_at(family, kind)
    if at > 0 and len(words) == at and words[at - 1] != 0.0:
        words.append(_CODE_ONE)


def member_plan_label_one(plan: MemberPlan) -> Bool:
    """`plan` is a nested estimator that carries the word."""
    var at = member_label_one_at(plan.family, plan.kind)
    return at > 0 and len(plan.fit_options) > at


def member_plan_label_one_set(mut plan: MemberPlan, word: Float64) raises:
    """Write the word of the labels this fit hands `plan` (`member_plan_label_one` answered True)."""
    if word != word:
        raise Error("ValueError: a RidgeClassifierCV or LogisticRegressionCV with a scoring reads the label 1, whose "
                    + "class code differs between this fit's outputs; give every output the same labels")
    plan.fit_options[member_label_one_at(plan.family, plan.kind)] = word


def member_plan_label_one_narrow(mut plan: MemberPlan, held: List[Int32]):
    """The word of a fit re-coded onto the classes its rows hold: class c of the fit is `held[c]`. Nothing for a plan
    without the word."""
    if not member_plan_label_one(plan):
        return
    var at = member_label_one_at(plan.family, plan.kind)
    if plan.fit_options[at] < 0.0:
        return
    var code = Int(plan.fit_options[at]) - 1
    plan.fit_options[at] = -1.0
    for c in range(len(held)):  # small-loop(the classes the fit holds, once per lacking fold)
        if Int(held[c]) == code:
            plan.fit_options[at] = Float64(c + 1)

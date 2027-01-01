# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LABELS OF A FIT WHOSE SCORER READS THEM (RidgeClassifierCV's and LogisticRegressionCV's `scoring`). The member is
handed class codes, so whoever knows the labels says THE LABEL WORDS, float64:

  [0]                 the label 1, which the scorers of a positive class read ('f1', 'precision', 'recall', 'jaccard' and
                      'average_precision': scikit-learn's pos_label 1): 1 + its class code, below 0 when 1 is no label
  [1 + 2c], [2 + 2c]  class c's label as a number and its kind (core/msel_scorer_words.mojo SCORER_LABEL_*: a number, a
                      text that spells one, another text), which a regression scorer reads ('r2', ..)

The first alone: a fit on class codes, whose labels are the codes. The first and a NaN: several outputs whose labels
differ, so no one table serves them. The member finds them in its FIT option words, after its `scoring`
(`member_label_one_at`):

  a fit through the C door     written there from the fit's labels (`member_label_words`)
  a fit a meta-estimator makes  (lane w708c) the nested plan's own option words, resolved as scikit-learn hands that
                               estimator its y:
      * Voting, Stacking, Bagging, one-vs-rest, one-vs-one and output-code classifiers fit it on codes, which are then
        its labels: the code 1, set at the construction (`member_label_one_carry`)
      * every other classifier meta-estimator hands its own y down: the words of ITS labels, which the C door lends the
        meta-estimator's FIT (`MemberCall.labels_told`) and that FIT writes on the plans below it
        (ensemble/ensemble_member.mojo `_label_one_down`, MultiOutputClassifier's per output: ensemble/meta_admit_vote.mojo)
      * a fold or unit that lacks a class and is re-coded: the words over the classes it holds
        (`member_plan_label_one_narrow`)

Metadata only: a few words per fit, nothing per row. No Python, no state."""
from std.memory import bitcast
from core.abi.abi_core import MemberMatrix, MemberPlan
from core.member_dtypes import MEMBER_F64, MEMBER_I64
from core.member_convert import member_convert
from core.member_families import MEMBER_FAMILY_XLINEAR
from core.member_labels_types import MemberLabels
# the fit option words of a nested classifier that hold the label words (a leaf its member reads)
from core.member_label_one_slot import MEMBER_LABEL_ONE_WORD, MEMBER_LABEL_ONE_WORD_LCV, MEMBER_SCORING_WORD_LCV
from core.member_schema_text import schema_param_index, schema_parse_float
from core.member_schema_types import SchemaEstimator, SchemaValue, SCHEMA_VALUE_TEXT
from core.msel_scorer_words import SCORER_LABEL_NUMBER, SCORER_LABEL_TEXT, SCORER_LABEL_UNREAD
from core.nan_canon import nan_f64

#: RidgeClassifierCV's kind word (x_linear/xlinear_member.mojo XL_MEMBER_RIDGE_CLASSIFIER_CV; core imports no family)
comptime MEMBER_XL_RIDGE_CLASSIFIER_CV = 18
#: LogisticRegressionCV's (XL_MEMBER_LOGISTIC_CV): its `scoring` reads the label words too (lane w999)
comptime MEMBER_XL_LOGISTIC_CV = 13
#: the label 1's word of a fit on class codes: the code 1
comptime _CODE_ONE = 2.0


def member_scorer_given(e: SchemaEstimator, finals: List[SchemaValue]) -> Bool:
    """(lane w1068) Whether estimator `e` has a `scoring` and it is not the text 'loss' (HistGradientBoosting's, whose
    early stopping then reads a scorer of the fit's labels): its fit is lent the label words (`MemberCall.labels_told`).
    One parameter lookup per labelled fit of the family that asks (core/member_host_door.mojo)."""
    var j = schema_param_index(e, "scoring")
    return j >= 0 and j < len(finals) and not (finals[j].kind == SCHEMA_VALUE_TEXT and finals[j].text == "loss")


@always_inline
def member_label_one_at(family: Int, kind: Int) -> Int:
    """The first of an estimator's fit option words that hold the label words, the one after its own; -1 for an estimator
    with none."""
    if family != MEMBER_FAMILY_XLINEAR:
        return -1
    if kind == MEMBER_XL_RIDGE_CLASSIFIER_CV:
        return MEMBER_LABEL_ONE_WORD
    return MEMBER_LABEL_ONE_WORD_LCV if kind == MEMBER_XL_LOGISTIC_CV else -1


@always_inline
def member_label_class_number(labels: MemberLabels, c: Int) -> Float64:
    """Class `c`'s label of labels that are numbers: its word is an int64's or a float64's."""
    if labels.dtype == MEMBER_I64:
        return Float64(bitcast[DType.int64](labels.words[c]))
    return bitcast[DType.float64](labels.words[c])


def member_label_number(labels: MemberLabels, c: Int, mut kind: Int) raises -> Float64:
    """Class `c`'s label as a number, and its `kind` (SCORER_LABEL_*; 0.0 for a text that spells none)."""
    kind = SCORER_LABEL_NUMBER
    if not labels.is_text():
        return member_label_class_number(labels, c)
    var bytes = labels.text_item(c)  # the label's bytes and its NUL
    _ = bytes.pop()
    var parsed = schema_parse_float(String(from_utf8=Span(bytes)))
    kind = SCORER_LABEL_TEXT if parsed.ok else SCORER_LABEL_UNREAD
    return parsed.number if parsed.ok else 0.0


def member_label_one_word(labels: MemberLabels) -> Float64:
    """1 + the class code of the label 1 among one output's `labels`, -1 when 1 is none of them."""
    if labels.is_text():
        return -1.0
    for c in range(labels.count()):  # small-loop(the classes, once per such fit)
        if member_label_class_number(labels, c) == 1.0:
            return Float64(c + 1)
    return -1.0


def member_label_words_of(labels: MemberLabels) raises -> List[Float64]:
    """The label words of one output's `labels`."""
    var count = labels.count()
    var words = List[Float64](capacity=1 + 2 * count)
    words.append(member_label_one_word(labels))
    for c in range(count):  # small-loop(the classes, once per such fit)
        var kind = SCORER_LABEL_NUMBER
        words.append(member_label_number(labels, c, kind))
        words.append(Float64(kind))
    return words^


def member_label_words(labels: List[MemberLabels], classes: Int) raises -> List[Float64]:
    """The label words of a fit over `labels` (one item an output; empty: a fit on class codes, `classes` of them). Of
    several outputs with the same labels theirs; else the label 1's word where all agree on it (NaN where they do not)
    and a NaN."""
    if len(labels) == 0:
        var codes: List[Float64] = [_CODE_ONE if classes >= 2 else -1.0]
        return codes^
    var words = member_label_words_of(labels[0])
    for j in range(1, len(labels)):  # small-loop(the outputs, once per such fit)
        var other = member_label_words_of(labels[j])
        if not member_label_words_same(words, other):
            words = [words[0] if other[0] == words[0] else nan_f64(), nan_f64()]
    return words^


def member_label_words_same(a: List[Float64], b: List[Float64]) -> Bool:
    """The same label words (words that hold a NaN are the same as none)."""
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(the classes, once per such fit)
        if a[i] != b[i]:
            return False
    return True


def member_label_words_read(told: MemberMatrix) raises -> List[Float64]:
    """The label words the C door lends a meta-estimator's FIT (`MemberCall.labels_told`), as a list; or the option words
    of a Pipeline's fit lent by address (core/member_host_door.mojo). Once per fit."""
    var words = List[Float64](length=told.rows, fill=0.0)
    member_convert(told.data, MEMBER_F64, 1, Int(words.unsafe_ptr()), MEMBER_F64, told.rows, 1, False)
    _ = len(words)  # written through its address above
    return words^


def member_label_one_carry(family: Int, kind: Int, mut words: List[Float64]):
    """A nested RidgeClassifierCV or LogisticRegressionCV with a `scoring`: its fit option words gain the label words,
    first those of codes. A compare for every other nested estimator, once per construction."""
    var at = member_label_one_at(family, kind)
    if at > 0 and len(words) == at and words[MEMBER_SCORING_WORD_LCV if at == MEMBER_LABEL_ONE_WORD_LCV else 0] != 0.0:
        words.append(_CODE_ONE)


def member_plan_label_one(plan: MemberPlan) -> Bool:
    """`plan` is a nested estimator that carries the label words."""
    var at = member_label_one_at(plan.family, plan.kind)
    return at > 0 and len(plan.fit_options) > at


def member_plan_label_one_set(mut plan: MemberPlan, words: List[Float64]) raises:
    """Write the words of the labels this fit hands `plan` (`member_plan_label_one` answered True)."""
    if words[0] != words[0]:
        raise Error("ValueError: a RidgeClassifierCV or LogisticRegressionCV with a scoring reads the label 1, whose "
                    + "class code differs between this fit's outputs; give every output the same labels")
    var at = member_label_one_at(plan.family, plan.kind)
    while len(plan.fit_options) > at:  # small-loop(the words of an earlier fit)
        _ = plan.fit_options.pop()
    plan.fit_options.extend(words.copy())


def member_plan_label_one_narrow(mut plan: MemberPlan, held: List[Int32]):
    """The words of a fit re-coded onto the classes its rows hold: class c of the fit is `held[c]`, whose label it keeps
    (of a fit on codes, that code). Nothing for a plan without the words."""
    if not member_plan_label_one(plan):
        return
    var at = member_label_one_at(plan.family, plan.kind)
    var given = len(plan.fit_options) - at  # (2: the outputs' labels differ, no table)
    var one = plan.fit_options[at]
    var words = List[Float64](capacity=1 + 2 * len(held))
    words.append(-1.0)
    for c in range(len(held)):  # small-loop(the classes the fit holds, once per lacking fold)
        var code = Int(held[c])
        if one > 0.0 and Float64(code + 1) == one:
            words[0] = Float64(c + 1)
        if given != 2:
            words.append(plan.fit_options[at + 1 + 2 * code] if given > 1 else Float64(code))
            words.append(plan.fit_options[at + 2 + 2 * code] if given > 1 else Float64(SCORER_LABEL_NUMBER))
    if given == 2:
        words.append(plan.fit_options[at + 1])
    while len(plan.fit_options) > at:  # small-loop(the words over every class)
        _ = plan.fit_options.pop()
    plan.fit_options.extend(words^)

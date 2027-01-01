# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SCORER'S `score` OF LABELS THE FIT DID NOT SEE (lane w999; LogisticRegressionCV, a search and an RFECV with a `scoring`). scikit-learn hands
its metric y as it is and the predicted labels: a label of y that the fit did not see is one more class of the metric's.
The member is handed class codes, among which such a label has none, so here the rows' labels and the fit's classes are
said as numbers (`MemberCall.labels_told`):

  for a metric of classes    numbers in the labels' order, all a metric of classes reads of them but the labels -1, 0 and 1
                             (its positive label), which keep their value: the labels above 1 are 2, 3, .., those below
                             -1 are -2, -3, .., each a whole number float32 holds; texts are 2, 3, .. in their order
  for a regression metric    the labels' values, a text as the number it spells (NumPy's refusal of one that spells none)

COST: one pass over the codes of such a score; the encoding only where a label is unseen. No Python, no state."""
from std.memory import bitcast
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.abi.abi_core import (
    MemberMatrix, MemberPlan, MemberCall, member_call, member_block_view, MEMBER_BLOCK_SCALARS, MEMBER_OP_EXPORT,
)
from core.member_dtypes import MEMBER_F64, MEMBER_I64
from core.member_convert import member_convert
from core.member_families import MEMBER_FAMILY_ENSEMBLE, MEMBER_FAMILY_XLINEAR
from core.member_label_one import member_label_class_number, member_label_number, MEMBER_XL_LOGISTIC_CV
from core.member_label_one_slot import MEMBER_LCV_SCORING_SCALAR
from core.meta_words import META_BLOCK_FINAL_SCORER, META_BLOCK_SCORES_ALONE, META_ITERIMP
from core.member_labels import MemberLabels, MEMBER_LABELS_ANY_FINITE, MEMBER_LABELS_CLASSES, member_labels_encode
from core.member_schema_text import schema_repr_text
from core.msel_scorer_words import SCORER_LABEL_NUMBER, SCORER_LABEL_UNREAD


def member_score_numbers(labels: MemberLabels, y: MemberMatrix, codes: List[Int32], regression: Bool,
                         est: String) raises -> List[Float64]:
    """The number of each row's label, then of each of the fit's classes `labels`; empty where the fit saw every label
    (`codes`: y's among them, -1 for an unseen one). `regression`: the labels' values."""
    var rows = len(codes)
    if not _any_unseen(codes):
        return List[Float64]()
    var own_codes = List[Int32]()
    var own = member_labels_encode(y, est, own_codes, MEMBER_LABELS_ANY_FINITE if regression else MEMBER_LABELS_CLASSES)
    var fitted = List[Float64]()
    var given = List[Float64]()
    _numbered(labels, own, regression, fitted, given)
    var numbers = List[Float64](length=rows, fill=0.0)
    var tasks = host_predict_task_count_work(rows, rows)
    var chunk = host_predict_chunk(rows, tasks)

    def _rows(task: Int) {mut numbers, imm given, imm own_codes, imm rows, imm chunk}:
        for i in range(task * chunk, min((task + 1) * chunk, rows)):  # native input marshaling: this task's labels
            numbers[i] = given[Int(own_codes[i])]

    if tasks <= 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)
    numbers.extend(fitted^)
    return numbers^


def _numbered(labels: MemberLabels, own: MemberLabels, regression: Bool, mut fitted: List[Float64],
              mut given: List[Float64]) raises:
    """The number of each of the fit's classes `labels`, and of each class `own` of the y it scores."""
    if regression:
        fitted = _values(labels)
        given = _values(own)
    else:
        _ordered(labels, own, fitted, given)


def member_score_class_numbers(labels: MemberLabels, own: MemberLabels, regression: Bool) raises -> List[Float64]:
    """`member_score_numbers` of a y whose codes among its OWN classes `own` lie in a device slot (lane w1177): the number of
    each of those classes, then of each of the fit's `labels`. The rows' numbers are read through the codes where they lie
    (`MemberCall.labels_told` beside a y that is a slot's word)."""
    var fitted = List[Float64]()
    var numbers = List[Float64]()
    _numbered(labels, own, regression, fitted, numbers)
    numbers.extend(fitted^)
    return numbers^


def _any_unseen(codes: List[Int32]) -> Bool:
    """Whether a code is below 0, the rows split over the host's cores."""
    var rows = len(codes)
    var tasks = host_predict_task_count_work(rows, rows)
    var chunk = host_predict_chunk(rows, tasks)
    var found = List[Int](length=max(tasks, 1), fill=0)

    def _scan(task: Int) {mut found, imm codes, imm rows, imm chunk}:
        for i in range(task * chunk, min((task + 1) * chunk, rows)):  # native input marshaling: this task's codes
            if codes[i] < 0:
                found[task] = 1
                return

    if tasks <= 1:
        _scan(0)
    else:
        host_parallelize(_scan, tasks)
    for t in range(len(found)):  # driver-loop: over the host tasks' answers
        if found[t] != 0:
            return True
    return False


def _values(labels: MemberLabels) raises -> List[Float64]:
    """Each class's label as float() reads it."""
    var values = List[Float64](capacity=labels.count())
    for c in range(labels.count()):  # small-loop(the classes)
        var kind = SCORER_LABEL_NUMBER
        values.append(member_label_number(labels, c, kind))
        if kind == SCORER_LABEL_UNREAD:
            var bytes = labels.text_item(c)  # the label's bytes and its NUL
            _ = bytes.pop()
            raise Error("ValueError: could not convert string to float: " + schema_repr_text(String(from_utf8=Span(bytes))))
    return values^


def _order(a: MemberLabels, i: Int, b: MemberLabels, j: Int) -> Int:
    """Class i of `a` against class j of `b` in the encoder's order: -1 before it, 0 the same label, 1 after it."""
    if a.is_text():
        var s = a.text_item(i)
        var t = b.text_item(j)
        for q in range(min(len(s), len(t))):  # small-loop(one label's bytes, ended by the NUL)
            if s[q] != t[q]:
                return -1 if s[q] < t[q] else 1
        return 0
    if a.dtype == MEMBER_I64 and b.dtype == MEMBER_I64:
        var s = bitcast[DType.int64](a.words[i])
        var t = bitcast[DType.int64](b.words[j])
        return 0 if s == t else (-1 if s < t else 1)
    var s = member_label_class_number(a, i)
    var t = member_label_class_number(b, j)
    return 0 if s == t else (-1 if s < t else 1)


def _ordered(a: MemberLabels, b: MemberLabels, mut of_a: List[Float64], mut of_b: List[Float64]):
    """The two sorted class lists merged, each distinct label given its number (the module's first form)."""
    var text = a.is_text()
    of_a = List[Float64](length=a.count(), fill=0.0)
    of_b = List[Float64](length=b.count(), fill=0.0)
    # the labels below -1 count up to -2: how many there are, by a first merge
    var below = 0
    for turn in range(2):  # small-loop(the count, then the numbers)
        var i = 0
        var j = 0
        var under = 0
        var over = 0
        while i < a.count() or j < b.count():  # small-loop(the classes of both lists)
            var side = _order(a, i, b, j) if i < a.count() and j < b.count() else (-1 if i < a.count() else 1)
            var value = 2.0
            if not text:
                value = member_label_class_number(a, i) if side <= 0 else member_label_class_number(b, j)
            var number = value
            if value > 1.0:
                number = Float64(2 + over)
                over += 1
            elif value < -1.0:
                number = Float64(under - below - 1)
                under += 1
            if side <= 0:
                of_a[i] = number
                i += 1
            if side >= 0:
                of_b[j] = number
                j += 1
        below = under


#: x_linear/xlinear_member.mojo's kinds below this one (its Huber) are the generalized linear models, whose score is a D^2
#: (core imports no family)
comptime _XL_AFTER_GLM = 3


#: `member_scores_by`'s answers: no `score` of a kind below; the accuracy or the R^2 of the state's own predictions; the
#: member's own SCORE, which reads y and the weights in slots (a `scoring`'s metric program, a D^2: lane w1177)
comptime SCORES_ELSEWHERE = 0
comptime SCORES_ALONE = 1
comptime SCORES_ITSELF = 2


def member_scores_by(plan: MemberPlan, state: Int) raises -> Int:
    """How the `score` of the fitted classifier or regressor `state` reads a y in a slot (SCORES_*; lanes w1143, w1177;
    core/member_score_there.mojo). One compare for a leaf; one member call a level for a meta-estimator
    (core/meta_words.mojo META_BLOCK_SCORES_ALONE)."""
    if plan.family == MEMBER_FAMILY_XLINEAR:
        return SCORES_ALONE if plan.kind >= _XL_AFTER_GLM and member_final_scorer(plan, state) == 0 else SCORES_ITSELF
    if plan.family != MEMBER_FAMILY_ENSEMBLE:
        return SCORES_ALONE
    if len(plan.params) == 0 or Int(plan.params[0]) == META_ITERIMP:
        return SCORES_ELSEWHERE
    var call = MemberCall(plan.route, state)
    call.block = META_BLOCK_SCORES_ALONE
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    return Int(call.value)


def member_final_scorer(plan: MemberPlan, state: Int) raises -> Int:
    """The scorer (core/msel_scorer_words.mojo) that the `score` of the fitted `state` runs on the y it is handed, where a
    LogisticRegressionCV, a search or an RFECV with a `scoring` answers it, itself or as the estimator a meta-estimator's
    `score` is (core/meta_words.mojo META_BLOCK_FINAL_SCORER); 0 for every other state. Read from the fitted estimator, so
    a search whose best has another `scoring` than the estimator it was given runs that one. One compare for a leaf; one member call a
    level for a meta-estimator's score."""
    if plan.family == MEMBER_FAMILY_XLINEAR and plan.kind == MEMBER_XL_LOGISTIC_CV:
        var words = member_block_view(plan, state, MEMBER_BLOCK_SCALARS)
        if words.rows * words.cols <= MEMBER_LCV_SCORING_SCALAR:
            return 0
        var word = List[Float64](length=1, fill=0.0)
        member_convert(words.data + 8 * MEMBER_LCV_SCORING_SCALAR, MEMBER_F64, 1, Int(word.unsafe_ptr()), MEMBER_F64, 1, 1,
                       False)
        return Int(word[0])
    if plan.family != MEMBER_FAMILY_ENSEMBLE or len(plan.params) == 0 or Int(plan.params[0]) == META_ITERIMP:
        return 0
    var call = MemberCall(plan.route, state)
    call.block = META_BLOCK_FINAL_SCORER
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    return Int(call.value)

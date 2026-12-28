# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""TEXT LABELS OF A SCORER CALLED ON A FITTED ESTIMATOR (scorer_call and permutation_importance; model_selection/
msel_scorer_call.mojo, inspection_run.mojo): the labels are coded once, where the call begins, and every metric runs on the
codes, as a search's scorers do (model_selection/msel_search_run.mojo `_scorer_side`).

THE CLASSES are the labels of the fit and those of y together, in code-point order, as numpy.unique and scikit-learn's
unique_labels order them: one encode of both (core/member_labels.mojo). A class code stands in its label's order, so a
metric over the codes is the metric over the labels; a pos_label is one of the classes by its text.

CARE: one encode a call, and one coding of each answer of the estimator. No state."""
from std.builtin.sort import sort
from std.memory import bitcast
from core.entry_table import EntryRef
from core.member_abi import MEMBER_I32, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA, MemberMatrix
from core.member_labels import MEMBER_LABELS_TEXT, member_labels_codes, member_labels_encode_text
from core.member_labels_types import MemberLabels
from core.member_schema_text import schema_float_repr, schema_parse_float, schema_repr_text
from core.member_schema_types import (
    SCHEMA_VALUE_BOOL, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_INT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT, SchemaValue,
)
from core.metric_route import MetricRoute
from core.msel_scorer_words import (
    MselScorer, MselScorerOptions, SCORER_LABEL_TEXT, SCORER_LABEL_UNREAD, SCORER_POSITIVE_ABSENT, SCORER_POSITIVE_KIND,
    _F_ROC, _F_TOP_K, msel_scorer_ap, msel_scorer_brier, msel_scorer_float_proba, msel_scorer_pos_words, msel_scorer_positive,
)
from core.seam_scorer import seam_msel_scorer_value
from model_selection.msel_scorer_other import _codes_of, msel_other_response

#: scikit-learn's refusal of y_true and y_pred of two kinds (utils/multiclass.py `unique_labels`).
comptime MSEL_MIX_WORDS = "ValueError: Mix of label input types (string and number)"


struct MselTextLabels(Copyable, Movable):
    """y's texts coded (module note): `codes` a row, among `words` (each class as Python prints it); `fitted` the class of
    each of the fit's labels (empty: the estimator was fitted on no texts); `values` two words a class, the float32 its
    text spells and its kind (core/msel_scorer_words.mojo SCORER_LABEL_*). No class: y holds numbers."""
    var codes: List[Int32]
    var words: List[String]
    var fitted: List[Int32]
    var values: List[Int32]

    def __init__(out self):
        self.codes = List[Int32]()
        self.words = List[String]()
        self.fitted = List[Int32]()
        self.values = List[Int32]()

    def given(self) -> Bool:
        return len(self.words) > 0


def msel_text_labels(fit: List[MemberLabels], y: Int, n: Int) raises -> MselTextLabels:
    """The `n` texts of y (each value and its NUL, one after the other at `y`), coded among the labels of the fit (`fit`: the
    estimator's, one set an output) and their own. Once per call."""
    var texts = MselTextLabels()
    var own = member_labels_encode_text(MemberMatrix(y, n, 1, MEMBER_LABELS_TEXT), "y", texts.codes)
    # the two sets of classes, one after the other, coded together
    var fitted = 0
    var packed = List[UInt8]()
    if len(fit) == 1 and fit[0].is_text():
        fitted = fit[0].count()
        for c in range(fitted):  # small-loop(the classes of the fit)
            packed.extend(fit[0].text_item(c))
    for c in range(own.count()):  # small-loop(the classes of y)
        packed.extend(own.text_item(c))
    var codes = List[Int32]()
    var classes = member_labels_encode_text(
        MemberMatrix(Int(packed.unsafe_ptr()), fitted + own.count(), 1, MEMBER_LABELS_TEXT), "y", codes)
    _ = len(packed)  # read through its address above
    for c in range(fitted):  # small-loop(the classes of the fit)
        texts.fitted.append(codes[c])
    for i in range(n):  # driver-loop: over the rows of y (its own code to the class's)
        texts.codes[i] = codes[fitted + Int(texts.codes[i])]
    for c in range(classes.count()):  # small-loop(the classes)
        var item = classes.text_item(c)
        _ = item.pop()  # its NUL
        var text = String(from_utf8=Span(item))
        var parsed = schema_parse_float(text)
        # (a label that spells no number names its own word: metrics/msel_scorer_run.mojo `_multi_floats`)
        texts.values.append(bitcast[DType.int32](Float32(parsed.number)) if parsed.ok else Int32(c))
        texts.values.append(Int32(SCORER_LABEL_TEXT if parsed.ok else SCORER_LABEL_UNREAD))
        texts.words.append(schema_repr_text(text))
    return texts^


def msel_text_answer(texts: MselTextLabels, fit: List[MemberLabels], answer: Int, dtype: Int, rows: Int) raises -> List[Int32]:
    """The estimator's predicted labels as codes among `texts`' classes: `rows` words at `answer`, the fit's class numbers
    (what a fit on texts answers in the core: core/member_labels_types.mojo `output_dtype`) or the texts themselves. Once
    per answer."""
    if len(texts.fitted) == 0 or (dtype != MEMBER_LABELS_TEXT and dtype != MEMBER_I32):
        raise Error(MSEL_MIX_WORDS)
    var codes = List[Int32]()
    if dtype == MEMBER_I32:
        codes = _codes_of(answer, rows)
    else:
        member_labels_codes(fit[0], MemberMatrix(answer, rows, 1, MEMBER_LABELS_TEXT), "y", codes)
    for i in range(rows):  # driver-loop: over the answer's rows (the fit's code to the class's)
        if codes[i] < 0:
            raise Error("RuntimeError: mojolearn core: the estimator answered a label its fit did not see")
        codes[i] = texts.fitted[Int(codes[i])]
    return codes^


def _pos_shown(pos: SchemaValue) -> String:
    """str(pos_label)."""
    if pos.kind == SCHEMA_VALUE_NONE:
        return String("None")
    if pos.kind == SCHEMA_VALUE_TEXT:
        return schema_repr_text(pos.text)  # (`msel_scorer_pos_words` takes the quotes off)
    if pos.kind == SCHEMA_VALUE_FLOAT:
        return schema_float_repr(pos.number)
    if pos.kind == SCHEMA_VALUE_BOOL:
        return String("True") if pos.integer != 0 else String("False")
    return String(pos.integer)


def msel_text_positive(texts: MselTextLabels, probe: MselScorer, given: Bool, pos: SchemaValue, mut opts: MselScorerOptions,
                       mut label_words: List[String]) raises -> Int:
    """The positive word of the metric's row `probe` over text labels, and its words in `opts` (what a search's admission
    reads: model_selection/meta_admit_search.mojo `_scorers`): the class code of `pos` when the make_scorer gave a
    pos_label, SCORER_POSITIVE_ABSENT for a text that is no label, _KIND for a value that is no text; the default pos_label
    1 is no text either. `label_words`: the classes' words, then those of the refusals."""
    var ap = msel_scorer_ap(probe)
    var marks = msel_scorer_brier(probe)  # (the Brier score and both D^2 scores: without a pos_label the metric refuses, but for D^2 of the log loss)
    if not given:
        return 0 if marks else (SCORER_POSITIVE_KIND if ap or msel_scorer_positive(probe) else -1)
    var code = -1
    var own = pos.kind == SCHEMA_VALUE_TEXT
    if own:
        var shown = schema_repr_text(pos.text)
        for c in range(len(texts.words)):  # small-loop(the classes)
            if texts.words[c] == shown:
                code = c
    if marks and code < 0 and len(texts.words) > 2:
        return 0  # (more than two classes read no pos_label)
    opts.pos_given = True
    if ap and len(texts.words) > 2:
        opts.wmode = 1  # more than two classes take the pos_label 1 alone
    if code >= 0:
        return code
    opts.pos_float = not own and not ap and pos.kind != SCHEMA_VALUE_INT and pos.kind != SCHEMA_VALUE_BOOL
    opts.pos_word = len(label_words)
    label_words.append(_pos_shown(pos))
    return SCORER_POSITIVE_ABSENT if own or ap or marks else SCORER_POSITIVE_KIND


def msel_text_selected(texts: MselTextLabels, labels: SchemaValue, probe: MselScorer) raises -> List[Int32]:
    """A make_scorer's `labels` given as texts, as the class codes the row `probe` selects: in their order for the rows that
    answer or check it (the averaged label rows, cohen_kappa_score, roc_auc and top_k), else sorted, as the probability
    metrics read them. A text that is no label is one more code, which no row holds."""
    if labels.kind != SCHEMA_VALUE_TEXT:
        raise Error("TypeError: labels must use the same type as the targets")
    var items = labels.texts.copy()
    if len(items) == 0:
        items.append(labels.text.copy())
    var classes = len(texts.words)
    var absent = List[String]()
    var codes = List[Int32](capacity=len(items))
    for i in range(len(items)):  # small-loop(the caller's labels)
        var shown = schema_repr_text(items[i])
        var code = -1
        for c in range(classes):  # small-loop(the classes)
            if texts.words[c] == shown:
                code = c
        for j in range(len(absent)):  # small-loop(the texts that are no label)
            if absent[j] == shown:
                code = classes + j
        if code < 0:
            code = classes + len(absent)
            absent.append(shown^)
        codes.append(Int32(code))
    var scores = msel_scorer_float_proba(probe)
    if scores and len(absent) > 0:
        raise Error("ValueError: The number of classes in labels is different from that in y_prob. Classes found in labels: "
                    + String(len(items)))
    if scores and probe.family != _F_ROC and probe.family != _F_TOP_K:
        sort(codes)
    return codes^


def _two_words(words: List[String]) -> String:
    return "[" + words[0] + " " + words[1] + "]"


def msel_text_value(route: MetricRoute, cluster: EntryRef, texts: MselTextLabels, label_words: List[String], given: MselScorer,
                    truth: Int, response: Int, count: Int, cols: Int, positive: Int,
                    mut notices: List[Float64]) raises -> Float64:
    """The metric's row `given` on one side of a classifier fitted on texts: `truth` count int32 class codes, `response` a
    predict's codes or the float32 words of `cols` columns, a probability or a decision value a label of the fit."""
    var row = given
    var classes = len(texts.words)
    row.lv_at = Int(texts.values.unsafe_ptr())
    row.lv_n = classes
    if row.op == MEMBER_OP_PREDICT:
        if row.wrong:
            return msel_other_response(route, cluster, label_words, row, truth, response, count, classes, 1, positive, 0, 0,
                                       notices)
        return seam_msel_scorer_value(route, cluster, label_words, row, truth, response, count, classes, 1, positive, notices)
    # a column a label of the fit: y holds those labels alone
    var fitted = len(texts.fitted)
    if fitted != classes:
        raise Error("ValueError: y_true and y_prob contain different number of classes: " + String(classes) + " vs "
                    + String(fitted) + ". Please provide the true labels explicitly through the labels argument.")
    if row.wrong or not msel_scorer_float_proba(row) or classes != 2:
        if row.wrong:
            return msel_other_response(route, cluster, label_words, row, truth, response, count, classes, cols, positive, 0, 0,
                                       notices)
        return seam_msel_scorer_value(route, cluster, label_words, row, truth, response, count, classes, cols, positive,
                                      notices)
    # two classes: the positive one's column, or its decision values (utils/_response.py), the larger label's by default
    var place = 1
    if msel_scorer_ap(row) or (msel_scorer_brier(row) and row.pos_given):
        if positive < 0:
            raise Error("ValueError: pos_label=" + msel_scorer_pos_words(row, label_words, positive)
                        + " is not a valid label: It should be one of " + _two_words(texts.words))
        place = positive
    var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=response)
    var column = List[Float32](length=max(count, 1), fill=0.0)
    for i in range(count):  # driver-loop: over the side's rows (one column of the answer)
        if row.op == MEMBER_OP_PREDICT_PROBA and cols == 2:
            column[i] = src[unsafe_offset=2 * i + place]
        else:
            column[i] = -src[unsafe_offset=i] if place == 0 else src[unsafe_offset=i]
    var value = seam_msel_scorer_value(route, cluster, label_words, row, truth, Int(column.unsafe_ptr()), count, 2, 1,
                                       positive, notices)
    _ = len(column)  # read by the program above
    return value

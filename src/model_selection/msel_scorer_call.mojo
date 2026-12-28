# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SCORER CALLED ON A FITTED ESTIMATOR (lane verify-in-core U3, 2026-12-08): `scorer(estimator, X, y,
sample_weight=None)` as the old package's `_Scorer.__call__` answered it (git 838ad63a2e,
bindings/msel_scorer_native_door.mojo `msel_scorer_call` / `msel_scorer_object` / `_scorer_metric`), in the core,
Python-free. The C library reaches it as the model-selection function `model_selection.scorer_call`
(core/schema/functions/model_selection.json; core/msel_fn_entry.mojo operation MSEL_FN_SCORER_CALL).

THE ORDER (the old door's):
  1. the scorer: a make_scorer specification handle (core/msel_scorer_spec.mojo `msel_scorer_spec_of_handle`, its
     refusal of a state that is no scorer) or a scorer name (`msel_named_scorer`, get_scorer's table and words),
     resolved to its row and options ONCE (`msel_scorer_spec_resolve`: the ONE resolution the search's admission
     reads; a keyword the core does not read is refused there in words naming the owed work, never different);
  2. the response: the row's response method (predict, predict_proba or decision_function; a DUAL row the first of
     ('decision_function', 'predict_proba') the estimator's class has, as `_scorer_response` read the plan's methods),
     the class without it refused in scikit-learn's AttributeError words; then THE ESTIMATOR'S OWN PUBLIC CALL of that
     method on X (core/member_host_door.mojo `member_host_call_result`: the call the C library's
     mojolearn_member_call_named makes, its outputs sized and kept by the core), its first output the response;
  3. the metric: core/msel_scorer_run.mojo `msel_scorer_value`, THE BODY every search scores with, over y (float32
     words, as a search's target words) and the response as the estimator answered it, read the way the search reads a
     non-classifier's side (classes 0: the labels coded by their sorted union per call, `_float_label_value`; a
     probability or decision row over the estimator's own columns, `_float_proba_value`, which hands a binary side's
     positive column), its sign applied by the row (`sign * score_func(y, response, **kwargs)`), the public metric's
     float32 regression kernel on the default call (`MselScorer.kernel`, the image a search's candidate on this
     column uses).

TEXT LABELS (model_selection/msel_scorer_text.mojo): y's texts are coded once among the labels of the fit and their own,
the estimator's predicted labels among the same, and the metric runs on the codes as a search's does; pos_label and
labels= are the codes of their texts. Texts beside numbers are refused in scikit-learn's words.

NOT SERVED (refused in words, never different): average=None of more than one label (a per-label array is no scorer value
of the search's form).
THE METRIC'S WARNINGS (the notices a search raises at PACK) are handed to the caller (`mut notices`), who puts them on
its RESULT (`msel_scorer_notices`).

CARE: once per call: one resolution (a table of 55 rows), the estimator's one call (its own kernels), the float32
words of y, the weights and the response written across the host's workers, the metric's program. No state. A search
pays nothing new: this file is called by the scorer function only. Bits: the metric is the search's body, so the
same scorer on the same response answers the same bits as a search's side."""
from core.member_abi import (
    MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA, MEMBER_OP_DECISION,
    MEMBER_FAMILY_QUERY, MemberCall, MemberMatrix,
)
from core.member_state_entry import member_state_find, MemberStatePtr
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_run import schema_method_find
from core.member_schema_types import SchemaValue
from core.member_host_door import member_host_call_result, member_host_mask
from core.device_lent import lent_home  # lane w911: an X lent on the device
from core.member_abi import MEMBER_DEVICE_X_QUERY
from core.member_device_io import MemberLent, member_device_x, member_handoff_route
from core.result_store import ResultArray
from core.result_array import result_notices_append
from core.member_notice_text import member_notice_texts
from model_selection.msel_route_entries import meta_route_entries  # lane untangle2-meta: not the Ensemble rows
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.device_route import DEVICE_CPU
from core.entry_table import EntryRef
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
# audit layer-ens (2026-12-10): the two R^2 entries through the prep seam, as model_selection/meta_admit_search.mojo
# names them (the single library: the same entries, inlined; a split build: the prep unit's, asked once and kept), not
# metrics/ (layering rule b; the meta unit no longer compiles the R^2 bodies)
from x_prep.seam_prep import seam_metrics_r2_host, seam_metrics_r2_device
from model_selection.msel_scorer_spec import (
    MselScorerSpec, msel_scorer_spec_of_handle, msel_named_scorer, msel_scorer_spec_resolve,
    MSEL_SCORER_PARAM_UNSHOWN,
)
# lane seams (2026-12-10): the scorers' table from core (moved there unchanged) and the value through its seam
# (core/seam_scorer.mojo: the direct call in the single library), not the metric runs (rule b)
from core.msel_scorer_words import (
    MselScorer, msel_scorer_code, msel_scorer_row, msel_scorer_weighted, msel_scorer_cluster,
    msel_scorer_positive, msel_scorer_ap, msel_scorer_float_proba, SCORER_POSITIVE_ABSENT,
)
from core.seam_scorer import seam_msel_scorer_value
from model_selection.msel_scorer_other import msel_cluster_numbers_value, msel_other_response  # a metric over other answers
from core.member_schema_types import SCHEMA_ESTIMATOR_CLASSIFIER
from std.memory import bitcast
# lane doors-meta P2: a make_scorer's pos_label / response / average=None in a direct scorer call
from core.msel_scorer_words import msel_scorer_label_ranks, msel_scorer_regression
from core.msel_scorer_words import (  # lane w1033: text labels and labels=
    SCORER_POSITIVE_KIND, _F_KAPPA, msel_scorer_label_row, msel_scorer_takes_labels,
)
from model_selection.msel_scorer_spec import msel_scorer_unserved
from model_selection.msel_scorer_text import (
    MSEL_MIX_WORDS, MselTextLabels, msel_text_answer, msel_text_labels, msel_text_positive, msel_text_selected, msel_text_value,
)
from core.member_schema_types import SCHEMA_VALUE_TEXT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_NONE
from core.member_schema_text import schema_float_repr
from core.member_abi import MEMBER_OP_TRANSFORM
from core.member_abi import MEMBER_F16, member_keeps_label_dtype  # a predict in the fit's label dtype
from core.member_convert import member_convert  # (a leaf: member_abi and the host pool only)

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]

#: The scorer function's words for a scoring it does not take (None: sklearn's scorer is an object; check_scoring's
#: None, the estimator's own score, is the estimator's `score` method, not a scorer call).
comptime _NO_SCORER = ("TypeError: scorer_call(): scoring is a scorer name (one of get_scorer_names()) or a make_scorer "
    + "specification (a state handle of this library), got None")


@always_inline
def _word(src: Int, dtype: Int, i: Int) -> Float64:
    """Element i of a vector of MEMBER dtype `dtype` as a float64 (exact for float32, int32, |int64| <= 2**53)."""
    if dtype == MEMBER_F64:
        return _F64P(unsafe_from_address=src)[unsafe_offset=i]
    if dtype == MEMBER_I32:
        return Float64(_I32P(unsafe_from_address=src)[unsafe_offset=i])
    if dtype == MEMBER_I64:
        return Float64(_I64P(unsafe_from_address=src)[unsafe_offset=i])
    return Float64(_F32P(unsafe_from_address=src)[unsafe_offset=i])


def _f32_words(src: Int, dtype: Int, count: Int) -> List[Float32]:
    """`count` words of MEMBER dtype `dtype` at `src` as float32 (a float64 rounded as the metric doors' admission
    rounds it), written across the host's workers (independent words)."""
    var dst = List[Float32](length=max(count, 1), fill=Float32(0.0))
    if count <= 0:
        return dst^
    var dst_at = Int(dst.unsafe_ptr())
    var tasks = host_predict_task_count_work(count, count)
    var chunk = host_predict_chunk(count, max(tasks, 1))

    def put(t: Int) {imm src, imm dtype, imm count, imm chunk, imm dst_at}:
        var lo = t * chunk
        var hi = min(lo + chunk, count)
        var d = _F32P(unsafe_from_address=dst_at)
        for i in range(lo, hi):
            d[unsafe_offset=i] = Float32(_word(src, dtype, i))

    host_parallelize(put, max(tasks, 1))
    return dst^


def _i32_words(src: Int, dtype: Int, count: Int) -> List[Int32]:
    """`count` integer words (int32 or int64 ids) at `src` as int32, across the host's workers (as the search's
    `_respond` narrows an int64 predict)."""
    var dst = List[Int32](length=max(count, 1), fill=Int32(0))
    if count <= 0:
        return dst^
    var dst_at = Int(dst.unsafe_ptr())
    var tasks = host_predict_task_count_work(count, count)
    var chunk = host_predict_chunk(count, max(tasks, 1))

    def put(t: Int) {imm src, imm dtype, imm count, imm chunk, imm dst_at}:
        var lo = t * chunk
        var hi = min(lo + chunk, count)
        var d = _I32P(unsafe_from_address=dst_at)
        if dtype == MEMBER_I64:
            var s64 = _I64P(unsafe_from_address=src)
            for i in range(lo, hi):
                d[unsafe_offset=i] = Int32(s64[unsafe_offset=i])
        else:
            var s32 = _I32P(unsafe_from_address=src)
            for i in range(lo, hi):
                d[unsafe_offset=i] = s32[unsafe_offset=i]

    host_parallelize(put, max(tasks, 1))
    return dst^


def _scorer_spec(scorer: Int, name: String) raises -> MselScorerSpec:
    """The scorer given: a make_scorer specification handle, else a scorer name (get_scorer's table); None refused."""
    if scorer != 0:
        return msel_scorer_spec_of_handle(scorer)
    if name.byte_length() > 0:
        return msel_named_scorer(name)
    raise Error(String(_NO_SCORER))


def _method_name(op: Int) -> String:
    """The public method of a scorer row's response."""
    if op == MEMBER_OP_PREDICT_PROBA:
        return String("predict_proba")
    if op == MEMBER_OP_DECISION:
        return String("decision_function")
    return String("predict")


struct MselScorerPrepared(Movable):
    """A scorer resolved against a fitted estimator once (lane w550-a7: the three steps of `msel_scorer_call_run`
    apart, so permutation_importance scores many blocks of one estimator call): the metric's row (its weights for `n`
    rows), the label words its refusals print, the positive word, and the estimator's method (its op, its family query
    or -1, its class and method names for the words) and the estimator's state entry, found once (audit w550-a7a: the
    answer step reads it here, so the split adds no second table lookup to `msel_scorer_call_run`)."""
    var row: MselScorer
    var label_words: List[String]
    var positive: Int
    var op: Int
    var query: Int
    var estimator_name: String
    var method_name: String
    var entry: MemberStatePtr
    # lane w1033: y's text labels (none: y holds numbers) and the make_scorer's `labels` as class codes or columns
    var texts: MselTextLabels
    var selected: List[Int32]

    def __init__(out self, var row: MselScorer, var label_words: List[String], positive: Int, op: Int, query: Int,
                 var estimator_name: String, var method_name: String, entry: MemberStatePtr, var texts: MselTextLabels,
                 var selected: List[Int32]):
        self.texts = texts^
        self.selected = selected^
        self.entry = entry
        self.row = row^
        self.label_words = label_words^
        self.positive = positive
        self.op = op
        self.query = query
        self.estimator_name = estimator_name^
        self.method_name = method_name^


def msel_scorer_answer_lent(prepared: MselScorerPrepared, x: Int, n: Int, d: Int, mut kept: List[ResultArray]) raises:
    """`msel_scorer_answer` of an X lent on the device (lane w911: `x` a device address). An estimator whose method reads
    the hand-off store reads the rows there, copied device to device into a slot (core/member_device_io.mojo MemberLent);
    a method that takes host words, or an estimator on the CPU, gets them brought home once."""
    var route = prepared.entry[].plan.route
    if member_handoff_route(route):
        var mask = member_host_mask(prepared.entry[].plan, prepared.entry[].state)
        if member_device_x(mask, prepared.op) and (prepared.query < 0 or (mask & MEMBER_DEVICE_X_QUERY) != 0):
            var rows = MemberLent(route, x, n, d)
            msel_scorer_answer(prepared, rows.slot.view(), kept)
            _ = rows^  # (the slot, read by the call above)
            return
    var home = lent_home(x, n * d)
    msel_scorer_answer(prepared, Int(home.unsafe_ptr()), n, d, kept)
    _ = len(home)


def msel_scorer_notices(mut fields: List[ResultArray], words: List[Float64]) raises:
    """The metric's warnings on a RESULT, each different one once (a warning said of every block of a table is one
    warning, as Python's default filter shows it). Nothing for no words. Once per call."""
    if len(words) == 0:
        return
    var once = List[Float64]()
    for i in range(0, len(words), 3):  # small-loop(the notices: their code and two values)
        var seen = False
        for j in range(0, len(once), 3):  # small-loop(the different notices)
            seen = seen or (once[j] == words[i] and once[j + 1] == words[i + 1] and once[j + 2] == words[i + 2])
        if not seen:
            for k in range(3):  # small-loop(one notice's words)
                once.append(words[i + k])
    var found = member_notice_texts(once)
    result_notices_append(fields, found.texts, found.categories)


def msel_scorer_call_run(scorer: Int, name: String, estimator: Int, x: Int, n: Int, d: Int, y: Int, y_cols: Int,
                         weights: Int, x_there: Bool = False) raises -> Float64:
    """`msel_scorer_call_run` for an entry whose answer is a number alone: the metric's warnings end here."""
    var notices = List[Float64]()
    return msel_scorer_call_run(scorer, name, estimator, x, n, d, y, y_cols, weights, x_there, False, notices)


def msel_scorer_call_run(scorer: Int, name: String, estimator: Int, x: Int, n: Int, d: Int, y: Int, y_cols: Int,
                         weights: Int, x_there: Bool, y_text: Bool, mut notices: List[Float64]) raises -> Float64:
    """`scorer(estimator, X, y, sample_weight)` (module note): the signed score. `scorer` a make_scorer handle (0: the
    scorer `name`), `estimator` a fitted estimator's handle, X `n` x `d` float32 words at `x`, y `n` x `y_cols`
    float32 words at `y` (y_cols 1: a 1-D y), `weights` n float32 sample weights (0: none). Every address is the
    caller's, borrowed until return; `x_there`: X lies in device memory (`msel_scorer_answer_lent`); `y_text`: y is `n`
    texts, each and its NUL, one after the other; the metric's warnings are appended to `notices`. Once per
    call: the scorer resolved (`msel_scorer_prepare`), the estimator's one call (`msel_scorer_answer`), the metric (`msel_scorer_value_of`)."""
    var texts = MselTextLabels()
    if y_text:
        texts = msel_scorer_texts(estimator, y, n)
    var prepared = msel_scorer_prepare(scorer, name, estimator, n, 1 if y_text else y_cols, weights, texts^)
    var kept = List[ResultArray]()
    if x_there:
        msel_scorer_answer_lent(prepared, x, n, d, kept)
    else:
        msel_scorer_answer(prepared, x, n, d, kept)
    ref answer = kept[0]
    if answer.rows != n:
        raise Error("ValueError: Found input variables with inconsistent numbers of samples: [" + String(n) + ", "
            + String(answer.rows) + "]")
    var codes = msel_scorer_predicted(prepared, answer)
    var coded = len(codes) > 0
    var value = msel_scorer_value_of(prepared, Int(codes.unsafe_ptr()) if coded else Int(answer.data.unsafe_ptr()),
                                     MEMBER_I32 if coded else answer.dtype, n, 1 if coded else max(answer.cols, 1),
                                     Int(prepared.texts.codes.unsafe_ptr()) if y_text else y, notices)
    _ = len(codes)  # read through their addresses above
    _ = len(prepared.texts.codes)
    _ = len(kept)  # the response's bytes were read through their address
    return value


def msel_scorer_texts(estimator: Int, y: Int, n: Int) raises -> MselTextLabels:
    """The `n` texts of y at `y` coded among the labels of the fitted `estimator` and their own
    (model_selection/msel_scorer_text.mojo). Once per call."""
    return msel_text_labels(member_state_find(estimator)[].record.labels, y, n)


def _selected(metric: String, labels: SchemaValue, probe: MselScorer, texts: MselTextLabels,
              y_cols: Int) raises -> List[Int32]:
    """A make_scorer's `labels` (lane w1033): among text labels their class codes; of multilabel targets the column numbers
    an averaged label row scores. Every other metric and target refuses the keyword as a search does."""
    var label_row = msel_scorer_label_row(probe) == 2
    if texts.given():
        if label_row or probe.family == _F_KAPPA or msel_scorer_takes_labels(probe):
            return msel_text_selected(texts, labels, probe)
    elif y_cols > 1 and label_row and labels.kind != SCHEMA_VALUE_TEXT:
        var columns = List[Int32]()
        for i in range(len(labels.exact)):  # small-loop(the caller's labels)
            columns.append(Int32(labels.exact[i]))
        for i in range(len(labels.numbers) if len(columns) == 0 else 0):  # small-loop(the caller's labels)
            columns.append(Int32(Int(labels.numbers[i])))
        if len(columns) > 0:
            return columns^
    raise msel_scorer_unserved(metric, "labels")


def msel_scorer_prepare(scorer: Int, name: String, estimator: Int, n: Int, y_cols: Int,
                        weights: Int) raises -> MselScorerPrepared:
    """`msel_scorer_prepare` for a y of numbers."""
    return msel_scorer_prepare(scorer, name, estimator, n, y_cols, weights, MselTextLabels())


def msel_scorer_prepare(scorer: Int, name: String, estimator: Int, n: Int, y_cols: Int, weights: Int,
                        var texts: MselTextLabels) raises -> MselScorerPrepared:
    """THE SCORER RESOLVED against the fitted estimator `estimator` for sides of `n` rows (`msel_scorer_call_run`'s
    first step): the row (a DUAL row's response by the class's methods), its pos_label words,
    the response method refused in scikit-learn's words when the class has none, the weights (n float32 words at
    `weights`, 0: none) and a 2-D y's outputs, the public float32 kernel of the default regression call. `texts`: y's text
    labels (`msel_scorer_texts`; none for a y of numbers), which must be labels of the fit's kind. Once per scorer call."""
    var spec = _scorer_spec(scorer, name)
    var resolved = msel_scorer_spec_resolve(spec, True)
    if resolved.refusal.byte_length() > 0:
        # lane doors-meta D9: a keyword the door refused per score: this call is the score (scikit-learn's scorer
        # raises it from its call)
        raise Error(resolved.refusal)
    var entry = member_state_find(estimator)
    if entry[].record.index < 0:
        raise Error("TypeError: scorer_call(): estimator is a Mojolearn estimator made by name (a state handle of this "
            + "library)")
    ref e = schema_estimator_ref(entry[].record.index)[]
    # the row: a DUAL row's response the first of ('decision_function', 'predict_proba') the class has, unless the
    # make_scorer named one (`MselScorerResolved.decision`), as the search's admission picks it
    var has_decision = schema_method_find(e, String("decision_function")) >= 0
    var wants = has_decision if resolved.decision < 0 else resolved.decision == 1
    var code = msel_scorer_code(resolved.name, wants)
    if code < 0:
        code = msel_scorer_code(resolved.name, not wants)
    if code < 0:
        raise Error("NotImplementedError: mojolearn: make_scorer(" + spec.metric + ") has no native scorer row")
    var probe = msel_scorer_row(code)
    # the words a refusal prints: the classes' of a text y (first: a class's is found by its code), a given alpha / power
    # (`param_text`), pos_label 1 of a label row read over numbers
    var label_words = texts.words.copy()
    var opts = resolved.opts
    if opts.param_word == MSEL_SCORER_PARAM_UNSHOWN:
        opts.param_word = len(label_words)
        label_words.append(resolved.param_text.copy())
    var positive = -1
    var float_proba = msel_scorer_float_proba(probe)
    if texts.given():
        positive = msel_text_positive(texts, probe, resolved.pos_given, resolved.pos, opts, label_words)
    elif (float_proba and msel_scorer_ap(probe)) or (not float_proba and msel_scorer_positive(probe)) or (
            resolved.pos_given):
        # the search's `_float_positive` (core/meta_admit_search.mojo): pos_label 1 (lane doors-meta P2: or the
        # make_scorer's number) as `param`, its str() one more word, the side finding its code among the labels
        # (SCORER_POSITIVE_ABSENT); a str pos_label names no number of this call's float y
        opts.param_word = len(label_words)
        positive = SCORER_POSITIVE_ABSENT
        if not resolved.pos_given:
            opts.param = 1.0
            label_words.append(String("1"))
        elif resolved.pos.kind == SCHEMA_VALUE_TEXT:
            # (lane w1033: a text among numbers equals none of them, as the search's admission marks it)
            positive = SCORER_POSITIVE_KIND
            opts.pos_given = True
            opts.param = bitcast[DType.float64](UInt64(0x7FF8000000000000))
            label_words.append(resolved.pos.text.copy())
        else:
            opts.pos_given = True
            opts.param = resolved.pos.number if resolved.pos.kind == SCHEMA_VALUE_FLOAT else Float64(
                resolved.pos.integer)
            opts.pos_float = resolved.pos.kind == SCHEMA_VALUE_NONE
            label_words.append(String("None") if resolved.pos.kind == SCHEMA_VALUE_NONE else (
                String(resolved.pos.integer) if resolved.pos.kind != SCHEMA_VALUE_FLOAT
                else schema_float_repr(resolved.pos.number)))
    if resolved.avg_none or opts.mo == 1:
        opts.none_word = len(label_words)  # lane doors-meta P2: str(scorer) names a per-label answer's refusal
        label_words.append(resolved.shown.copy())
    var selected = List[Int32]()
    if resolved.labels.kind != SCHEMA_VALUE_NONE and msel_scorer_label_row(probe) != 1:  # (average='binary' reads none)
        selected = _selected(spec.metric, resolved.labels, probe, texts, y_cols)
        opts.sel_n = len(selected)  # (their place is written where the metric runs: `msel_scorer_value_of`)
    var row = msel_scorer_row(code, opts, 0)
    # the response method, refused in scikit-learn's words when the class has none
    var method_name = _method_name(row.op)
    if resolved.resp_mode != 0:
        # lane doors-meta P2: the make_scorer's own response (the first of its names the class has, scikit-learn's
        # `_check_response_method`); a regression row reads it (`opts.resp`), any other row is the search's to serve
        var found = String("")
        for i in range(len(resolved.responses)):  # small-loop(the scorer's response names)
            if found.byte_length() == 0 and schema_method_find(e, resolved.responses[i]) >= 0:
                found = resolved.responses[i].copy()
        if found.byte_length() == 0:
            var names = String("")
            for i in range(len(resolved.responses)):  # small-loop(the scorer's response names)
                names += ("" if i == 0 else ", ") + resolved.responses[i]
            raise Error("AttributeError: " + e.name + " has none of the following attributes: " + names + ".")
        if found != method_name:
            var resp_op = MEMBER_OP_PREDICT_PROBA if (found == "predict_proba" or found == "predict_log_proba") else (
                MEMBER_OP_DECISION if found == "decision_function" else (
                    MEMBER_OP_PREDICT if found == "predict" else MEMBER_OP_TRANSFORM))
            if row.op == MEMBER_OP_PREDICT and msel_scorer_regression(row):
                opts.resp = resp_op
                opts.log = found == "predict_log_proba"
                row = msel_scorer_row(code, opts, 0)
            elif not msel_scorer_label_ranks(row):  # (a label-ranking metric reads any answer as its own)
                row.wrong = True  # the metric over that answer (`_other_value`)
            row.op = resp_op
            method_name = found.copy()
    var m = schema_method_find(e, method_name)
    if m < 0:
        raise Error("AttributeError: " + e.name + " has none of the following attributes: " + method_name + ".")
    if weights != 0:
        if not msel_scorer_weighted(row):
            raise Error("TypeError: " + spec.metric + "() got an unexpected keyword argument 'sample_weight'")
        row.w_n = n
        row.w_at = weights
    if y_cols > 1:
        row.outs = y_cols  # a 2-D y: a regression row's outputs, a label row's multilabel targets (`_multi_output_value`)
    # the public float32 kernel of the default regression call: the image a search's candidate of this estimator's
    # route reads (core/meta_admit_search.mojo `_renew_with`: the CPU image for a host route, else the column's device)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        row.kernel = EntryRef(seam_metrics_r2_host(), 0)
    else:
        if entry[].plan.route.device == DEVICE_CPU:
            row.kernel = EntryRef(seam_metrics_r2_host(), 0)
        else:
            row.kernel = EntryRef(seam_metrics_r2_device(), 0)
    row.kernel_ok = True
    # labels of two kinds, texts and numbers (lane w1033): only a clustering metric reads y's partition alone
    ref fit = entry[].record.labels
    var fit_text = len(fit) > 0 and fit[0].is_text()
    if (texts.given() and len(texts.fitted) == 0) or (not texts.given() and fit_text and row.op == MEMBER_OP_PREDICT):
        if not msel_scorer_cluster(row):
            raise Error(MSEL_MIX_WORDS)
    return MselScorerPrepared(row^, label_words^, positive, e.methods[m].op, e.methods[m].query, e.name.copy(),
                              method_name^, entry, texts^, selected^)


def msel_scorer_predicted(prepared: MselScorerPrepared, answer: ResultArray) raises -> List[Int32]:
    """The labels an estimator fitted on texts predicted, as the class codes of y's (`msel_scorer_value_of` takes them for
    the answer: one int32 word a row); empty for every other answer. Once per answer."""
    if prepared.op != MEMBER_OP_PREDICT or len(prepared.texts.fitted) == 0:
        return List[Int32]()
    return msel_text_answer(prepared.texts, prepared.entry[].record.labels, Int(answer.data.unsafe_ptr()), answer.dtype,
                            answer.rows)


def msel_scorer_answer(prepared: MselScorerPrepared, x: Int, n: Int, d: Int, mut kept: List[ResultArray]) raises:
    """THE ESTIMATOR'S OWN CALL (`msel_scorer_call_run`'s second step; member_host_call_result: the C library's named
    call, outputs kept by the core) of the prepared method over the n x d float32 rows at `x`: its outputs in `kept`
    (the first is the response). The estimator is the one `msel_scorer_prepare` found (its entry, read once). Once per
    call."""
    msel_scorer_answer(prepared, MemberMatrix(x, n, d, MEMBER_F32), kept)


def msel_scorer_answer(prepared: MselScorerPrepared, x: MemberMatrix, mut kept: List[ResultArray]) raises:
    """`msel_scorer_answer` of X as a view: host rows, or (lane w830) a slot of the hand-off store, which the estimator
    reads on its device (permutation_importance: once per batch of blocks)."""
    var entry = prepared.entry
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.x = x
    call.flags = 0
    if prepared.query >= 0:
        call.flags = MEMBER_FAMILY_QUERY
        call.block = prepared.query
    var no_keys = List[String]()
    var no_values = List[SchemaValue]()
    # (`list_cut` False: the probabilities of several outputs come side by side in the first field, `_positive_columns`)
    member_host_call_result(entry[].plan, entry[].record, prepared.op, call, no_keys, no_values, kept, False)
    if len(kept) == 0:
        raise Error("RuntimeError: mojolearn core: " + prepared.estimator_name + "." + prepared.method_name
            + " answered no output to score")


def _positive_columns(prepared: MselScorerPrepared, response: Int, n: Int, cols: Int) raises -> List[Float32]:
    """The probabilities of a classifier of several outputs as scikit-learn's scorer hands them to a metric
    (utils/_response.py `_process_predict_proba`): each output's probability of its larger label, n x outputs, when every
    output has the same two whole-number labels; else the metric is handed the outputs' list, which it refuses. The float32
    words at `response`: the outputs' class columns side by side, `cols` in all."""
    ref labels = prepared.entry[].record.labels
    var outs = len(labels)
    var equal = True  # every output has as many classes
    var pairs = labels[0].count() == 2 and not labels[0].is_text()
    for j in range(outs):  # small-loop(the outputs)
        equal = equal and labels[j].count() == labels[0].count()
        pairs = pairs and labels[j].count() == 2 and not labels[j].is_text() and labels[j].dtype == labels[0].dtype and (
            labels[j].words[0] == labels[0].words[0] and labels[j].words[1] == labels[0].words[1])
    if not pairs or cols != 2 * outs:
        if equal:
            raise Error("ValueError: Found array with dim 3, while dim <= 2 is required.")
        raise Error("ValueError: setting an array element with a sequence. The requested array has an inhomogeneous shape "
                    + "after 2 dimensions. The detected shape was (" + String(outs) + ", " + String(n)
                    + ") + inhomogeneous part.")
    var picked = List[Float32](length=max(n * outs, 1), fill=0.0)
    var src = _F32P(unsafe_from_address=response)
    for i in range(n * outs):  # driver-loop: over the rows x outputs (one column of each pair)
        picked[i] = src[unsafe_offset=2 * i + 1]
    return picked^


def _other_value(prepared: MselScorerPrepared, row: MselScorer, y: Int, response: Int, n: Int, cols: Int,
                 mut notices: List[Float64]) raises -> Float64:
    """The metric over a response other than its own (model_selection/msel_scorer_other.mojo), its float32 or int32 words
    at `response`. A classifier of two classes answers its positive class's column or decision values, as scikit-learn's
    scorer reads them (utils/_response.py): the class pos_label names, the larger one by default."""
    var entries = meta_route_entries()
    var entry = prepared.entry
    var scores = row.op == MEMBER_OP_PREDICT_PROBA or row.op == MEMBER_OP_DECISION
    if scores and entry[].record.role == SCHEMA_ESTIMATOR_CLASSIFIER and len(entry[].record.labels) == 1 and (
            entry[].record.labels[0].count() == 2):
        ref labels = entry[].record.labels[0]
        var place = 1
        if not labels.is_text() and (msel_scorer_ap(row) or msel_scorer_positive(row) or row.pos_given):
            place = -1
            for c in range(2):  # small-loop(the two classes)
                var number = Float64(Int(bitcast[DType.int64](labels.words[c]))) if labels.dtype == MEMBER_I64 else (
                    bitcast[DType.float64](labels.words[c]))
                if number == row.param:
                    place = c
            if place < 0:
                raise Error("ValueError: pos_label=" + (prepared.label_words[row.param_word]
                            if row.param_word >= 0 and row.param_word < len(prepared.label_words) else String("1"))
                            + " is not a valid label: It should be one of the classifier's two classes")
        var given = _f32_words(response, MEMBER_F32, n * cols)
        var column = List[Float32](length=max(n, 1), fill=0.0)
        for i in range(n):  # driver-loop: over the rows (one column of the answer)
            column[i] = given[i * cols + place] if cols == 2 else (-given[i] if place == 0 else given[i])
        var plain = row
        plain.op = MEMBER_OP_DECISION
        var value = msel_other_response(entries.metric, entries.cluster, prepared.label_words, plain, y,
                                        Int(column.unsafe_ptr()), n, 0, 1, prepared.positive, 0, 0, notices)
        _ = len(column)  # read by the program above
        return value
    return msel_other_response(entries.metric, entries.cluster, prepared.label_words, row, y, response, n, 0, cols,
                               prepared.positive, 0, 0, notices)


def msel_scorer_value_of(prepared: MselScorerPrepared, answer_at: Int, answer_dtype_in: Int, n: Int, cols: Int,
                         y: Int, mut notices: List[Float64]) raises -> Float64:
    """THE METRIC (`msel_scorer_call_run`'s third step) over one side: the response's `n` x
    `cols` words at `answer_at` (of `answer_dtype_in`, as the estimator answered them) against y (n float32 words at
    `y`), signed by the row. Text labels: `y` holds the n int32 class codes of `prepared.texts`, a predict's answer those of
    `msel_scorer_predicted`. The metric's warnings are appended to `notices`. Once per side (permutation_importance: once per block)."""
    var row = prepared.row
    if row.sel_n > 0:
        row.sel_at = Int(prepared.selected.unsafe_ptr())
    if len(prepared.texts.fitted) > 0:
        return _text_side(prepared, row, answer_at, answer_dtype_in, n, cols, y, notices)
    if prepared.texts.given():
        # (a clustering metric over an estimator that knows no text: the classes' numbers are y's partition)
        var partition = List[Float32](length=max(n, 1), fill=0.0)
        member_convert(y, MEMBER_I32, 1, Int(partition.unsafe_ptr()), MEMBER_F32, n, 1, False)
        var scored = _number_side(prepared, row, answer_at, answer_dtype_in, n, cols, Int(partition.unsafe_ptr()),
                                   notices)
        _ = len(partition)  # read by the metric's program through its address
        return scored
    return _number_side(prepared, row, answer_at, answer_dtype_in, n, cols, y, notices)


def _text_side(prepared: MselScorerPrepared, row: MselScorer, answer_at: Int, answer_dtype: Int, n: Int, cols: Int,
               y: Int, mut notices: List[Float64]) raises -> Float64:
    """`msel_scorer_value_of` of text labels (model_selection/msel_scorer_text.mojo `msel_text_value`)."""
    var entries = meta_route_entries()
    var floats = List[Float32]()
    var response = answer_at
    if answer_dtype == MEMBER_F64:
        floats = _f32_words(answer_at, answer_dtype, n * cols)
        response = Int(floats.unsafe_ptr())
    var value = msel_text_value(entries.metric, entries.cluster, prepared.texts, prepared.label_words, row, y, response, n,
                                cols, prepared.positive, notices)
    _ = len(floats)  # read by the metric's program through its address
    return value


def _number_side(prepared: MselScorerPrepared, given: MselScorer, answer_at: Int, answer_dtype_in: Int, n: Int, cols: Int,
                 y: Int, mut notices: List[Float64]) raises -> Float64:
    """`msel_scorer_value_of` of a y of numbers."""
    var row = given
    var count = n * cols
    var src = answer_at
    var floats = List[Float32]()
    var ids = List[Int32]()
    var response = 0
    var answer_dtype = answer_dtype_in
    var widened = List[UInt64]()
    if member_keeps_label_dtype(answer_dtype):
        # a classifier fitted on labels of bool, int8 / int16, uint8 .. uint64 or float16 predicts in that dtype
        # (core/member_host_door.mojo `member_host_call_result`: the fit's y dtype, as the dst form answers); read
        # as the int64 / float64 words the labels were encoded from (core/member_labels.mojo `_widen_labels`), the
        # words this call scored before predict answered in the fit's dtype. One conversion pass, only for such
        # labels; the four core reals pay one compare chain
        answer_dtype = MEMBER_F64 if answer_dtype == MEMBER_F16 else MEMBER_I64
        widened = List[UInt64](unsafe_uninit_length=max(count, 1))  # every word written by the convert
        member_convert(src, answer_dtype_in, cols, Int(widened.unsafe_ptr()), answer_dtype, n, cols, False)
        src = Int(widened.unsafe_ptr())
    # audit2-trees: an answer already in the metric's dtype (int32 ids, float32 words) is read in place through
    # `kept`'s own bytes (owned here, alive to the end); only an int64 / float64 answer is narrowed into a copy
    if answer_dtype == MEMBER_I32 or answer_dtype == MEMBER_I64:
        # integer labels or cluster ids: read as numbers by every row (`MselScorer.ids`), as a search reads them
        row.ids = True
        if answer_dtype == MEMBER_I32:
            response = src
        else:
            ids = _i32_words(src, answer_dtype, count)
            response = Int(ids.unsafe_ptr())
    elif answer_dtype == MEMBER_F32 or answer_dtype == MEMBER_F64:
        if msel_scorer_cluster(row):
            row.fpred = 1 if answer_dtype == MEMBER_F32 else 2  # real numbers: `msel_cluster_numbers_value`
        if answer_dtype == MEMBER_F32:
            response = src
        else:
            floats = _f32_words(src, answer_dtype, count)
            response = Int(floats.unsafe_ptr())
    else:
        raise Error(MSEL_MIX_WORDS)
    var width = cols
    var picked = List[Float32]()
    if row.outs > 1 and row.op == MEMBER_OP_PREDICT_PROBA and len(prepared.entry[].record.labels) > 1:
        picked = _positive_columns(prepared, response, n, cols)
        response = Int(picked.unsafe_ptr())
        width = len(prepared.entry[].record.labels)
        if msel_scorer_regression(row):
            row.op = MEMBER_OP_TRANSFORM  # (n x outputs numbers against n x outputs targets, as that row reads a block)
    var entries = meta_route_entries()
    var value: Float64
    if row.wrong:
        value = _other_value(prepared, row, y, response, n, width, notices)
    else:
        var numbers = False
        value = 0.0
        if msel_scorer_cluster(row):  # (a regressor's answers, or true numbers that are not whole)
            value = msel_cluster_numbers_value(entries.metric, entries.cluster, prepared.label_words, row, y, response,
                                               MEMBER_I32 if row.ids else MEMBER_F32, n, width, numbers, notices)
        if not numbers:
            value = seam_msel_scorer_value(entries.metric, entries.cluster, prepared.label_words, row, y, response, n, 0,
                                           width, prepared.positive, notices)  # lane seams: once per side
    _ = len(picked)  # read by the metric's program through its address
    _ = len(floats)  # read by the metric's program through its address
    _ = len(ids)
    _ = len(widened)  # read through `src` (a label dtype beyond the core reals, widened above)
    return value

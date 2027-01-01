# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RadiusNeighborsClassifier's GIVEN outlier_label THAT IS NOT ONE OF THE FIT'S CLASSES, decoded (lane doors-meta D4,
2026-12-09; deleted-doors-audit-RESULT.md D4). A LEAF of the core.

scikit-learn accepts an outlier_label that is no class of y: an outlier row predicts that label itself and its
probabilities are all zero (sklearn/neighbors/_classification.py RadiusNeighborsClassifier.fit / predict); the deleted
door did the same (e8b04101e1^ bindings/radius_estimators_door.mojo:157 `_outlier_tables`: the column -1 and the label's
value). The C path predicts CLASS INDICES which the core decodes through the fit's classes, so such a label was refused
(cluster/member_outlier_label.mojo). Now the fit hands the member the column -1 and the code `count` (one past the
output's classes: neighbors/radius_vote.mojo writes it for an outlier row, and leaves its probability row zero), and
the core decodes a predict of this estimator through the classes WITH the label appended at index `count`
(`outlier_decode_labels`), so `classes_` stays the fit's classes and the predict shows the label.

  outlier_label_given(record)        the record holds a GIVEN label (not None, not 'most_frequent'); one key scan
  outlier_decode_labels(record)      the fit's label tables, each with its output's outlier label appended (a copy:
                                     once per predict of such a state; numbers in the classes' dtype, as scikit-learn
                                     writes the label into a y_pred of the classes' dtype; TEXT as one more value)
  outlier_score_codes(record, y, ..) a composed accuracy's y codes, the label itself a hit where predict answers it
  outlier_label_reprs(record, n)     Python's repr of each output's label, for the warning of
                                     MEMBER_NOTICE_RADIUS_OUTLIER (core/member_notice_text.mojo)

Cost: the host door asks `outlier_label_given` only for a NEIGHBORS-family PREDICT of a RadiusNeighborsClassifier
(two compares for every other call); the copy is made only for such a state given a label.
"""
from std.memory import bitcast
from core.member_labels import MemberLabels, MEMBER_LABELS_TEXT
from core.member_dtypes import MEMBER_F64
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY,
    SCHEMA_VALUE_BOOL,
)
from core.member_schema_text import schema_float_repr
from core.py_str_repr import py_str_repr
from core.abi.abi_core import MemberMatrix
from core.member_labels import member_labels_codes, member_labels_codes_columns
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk


def _at(record: MemberSchemaRecord) -> Int:
    for k in range(len(record.keys)):  # small-loop(the state's named values)
        if record.keys[k] == "outlier_label":
            return k
    return -1


def outlier_label_given(record: MemberSchemaRecord) -> Bool:
    """The state was made with a GIVEN outlier_label (a label or one per output; not None, not 'most_frequent')."""
    var at = _at(record)
    if at < 0:
        return False
    ref v = record.values[at]
    if v.kind == SCHEMA_VALUE_TEXT:
        return len(v.texts) > 0 or v.text != "most_frequent"
    return (v.kind == SCHEMA_VALUE_INT or v.kind == SCHEMA_VALUE_FLOAT or v.kind == SCHEMA_VALUE_BOOL
            or v.kind == SCHEMA_VALUE_NUMBERS or v.kind == SCHEMA_VALUE_ARRAY)


def _label_number_repr(kind: Int, v: Float64) -> String:
    """Python's repr of a numeric label as given: an int's digits, a float's repr (an integral value in a list of
    numbers shows as an int: the list's element kinds are not kept)."""
    if kind == SCHEMA_VALUE_FLOAT:
        return schema_float_repr(v)
    if v == v and v == Float64(Int(v)):
        return String(Int(v))
    return schema_float_repr(v)


def outlier_label_reprs(record: MemberSchemaRecord, outputs: Int) -> List[String]:
    """Python's repr of each output's given outlier_label (`outlier_label_[j]`), for the warning of
    MEMBER_NOTICE_RADIUS_OUTLIER (core/member_notice_text.mojo `member_notices_render_named`, the deleted door's
    `family_repr(fields["outlier_label_"][j])`). Once per notices read that holds such a notice."""
    var out = List[String](capacity=max(outputs, 1))
    var at = _at(record)
    for j in range(outputs):  # small-loop(the outputs: a few)
        if at < 0:
            out.append(String("None"))
            continue
        ref v = record.values[at]
        if v.kind == SCHEMA_VALUE_TEXT:
            var label = v.texts[j].copy() if j < len(v.texts) else v.text.copy()
            out.append(py_str_repr(label))
        elif v.kind == SCHEMA_VALUE_BOOL:
            out.append(String("True") if v.integer != 0 else String("False"))
        elif v.kind == SCHEMA_VALUE_INT:
            out.append(String(v.integer))
        elif (v.kind == SCHEMA_VALUE_NUMBERS or v.kind == SCHEMA_VALUE_ARRAY) and j < len(v.numbers):
            out.append(_label_number_repr(v.kind, v.numbers[j]))
        else:
            out.append(_label_number_repr(v.kind, v.number))
    return out^


def outlier_score_codes(record: MemberSchemaRecord, y: MemberMatrix, est: String, mut codes: List[Int32]) raises:
    """A composed accuracy's y codes (`codes`, rows x outputs row-major, a label the fit did not see -1) given the
    outlier code where y holds the output's given outlier label that is no class: scikit-learn scores y_true ==
    predict(X), and predict answers that label itself for an outlier row, so such a row is a hit there (the vote
    writes code `count`, the decode above). The label's codes come from the same parallel coder over a one-label
    table (`member_labels_codes` / `_columns`), then one parallel pass sets the code. Once per score of such a state
    (core/member_host_door.mojo `_score_composed`); nothing for any other state."""
    var outputs = len(record.labels)
    if outputs == 0:
        return
    var decoded = outlier_decode_labels(record)
    var ones = List[MemberLabels](capacity=outputs)
    var outside = List[Int32](length=outputs, fill=Int32(-1))
    for j in range(outputs):  # small-loop(the outputs: a few)
        var count = record.labels[j].count()
        ref d = decoded[j]
        if d.count() <= count:
            # this output's label is one of the classes (or none was appended): a table no y value matches
            if d.is_text():
                ones.append(MemberLabels(List[UInt64](), List[UInt8]()))
            else:
                ones.append(MemberLabels(d.dtype, List[UInt64]()))
            continue
        outside[j] = Int32(count)
        if d.is_text():
            var offsets: List[UInt64] = [UInt64(0)]
            ones.append(MemberLabels(offsets^, d.text_item(count)))  # its bytes and its NUL
        else:
            var words: List[UInt64] = [d.words[count]]
            ones.append(MemberLabels(d.dtype, words^))
    var hits = List[Int32]()
    if outputs > 1:
        member_labels_codes_columns(ones, y, est, hits)
    else:
        member_labels_codes(ones[0], y, est, hits)
    var n = min(len(hits), len(codes))
    var codes_at = Int(codes.unsafe_ptr())
    var hits_at = Int(hits.unsafe_ptr())
    var outside_at = Int(outside.unsafe_ptr())
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)

    def _rows(t: Int) {imm codes_at, imm hits_at, imm outside_at, imm outputs, imm n, imm chunk}:
        var c = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=codes_at)
        var h = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=hits_at)
        var o = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=outside_at)
        var lo = t * chunk
        var hi = min(lo + chunk, n)
        for i in range(lo, hi):  # this task's y cells
            if c[unsafe_offset=i] < 0 and h[unsafe_offset=i] == 0 and o[unsafe_offset=i % outputs] >= 0:
                c[unsafe_offset=i] = o[unsafe_offset=i % outputs]

    if n > 0:
        if tasks <= 1:
            _rows(0)
        else:
            host_parallelize(_rows, tasks)
    _ = len(codes)
    _ = len(hits)
    _ = len(outside)
    _ = len(ones)


def outlier_decode_labels(record: MemberSchemaRecord) raises -> List[MemberLabels]:
    """The fit's label tables (`record.labels`, one per output), each with output j's given outlier label appended at
    index count (module note). A copy, once per predict of a state with a given label."""
    var at = _at(record)
    var out = List[MemberLabels](capacity=len(record.labels))
    for j in range(len(record.labels)):  # driver-loop: over the outputs (a few)
        var labels = record.labels[j].copy()
        if at >= 0:
            ref v = record.values[at]
            if labels.dtype == MEMBER_LABELS_TEXT and v.kind == SCHEMA_VALUE_TEXT:
                var label = v.texts[j].copy() if j < len(v.texts) else v.text.copy()
                labels.words.append(UInt64(len(labels.text)))
                var bytes = label.as_bytes()
                for b in range(len(bytes)):  # small-loop(the label's bytes, once per predict)
                    labels.text.append(bytes[b])
                labels.text.append(UInt8(0))
            elif labels.dtype != MEMBER_LABELS_TEXT and v.kind != SCHEMA_VALUE_TEXT:
                var number = v.numbers[j] if (v.kind == SCHEMA_VALUE_NUMBERS or v.kind == SCHEMA_VALUE_ARRAY) and (
                    j < len(v.numbers)) else (Float64(v.integer) if (v.kind == SCHEMA_VALUE_INT
                                                                    or v.kind == SCHEMA_VALUE_BOOL) else v.number)
                if labels.dtype == MEMBER_F64:
                    labels.words.append(bitcast[DType.uint64](number))
                else:
                    labels.words.append(bitcast[DType.uint64](Int64(number)))
        out.append(labels^)
    return out^

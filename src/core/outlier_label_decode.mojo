# SPDX-License-Identifier: Apache-2.0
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

Cost: the host door asks `outlier_label_given` only for a NEIGHBORS-family PREDICT of a RadiusNeighborsClassifier
(two compares for every other call); the copy is made only for such a state given a label.
"""
from std.memory import bitcast
from core.member_labels import MemberLabels, MEMBER_LABELS_TEXT
from core.member_abi import MEMBER_F64
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY,
    SCHEMA_VALUE_BOOL,
)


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

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A `score` WHOSE y LIES IN A DEVICE SLOT (lane w1143): what core/member_host_door.mojo `_score_there` asks and makes beside
the predict. A session lends an estimator node's score its y and its weights as it lends a fit its own (capi
`_member_reads_inside`); the member's predictions are left in a slot, and the metric reads the vectors there
(core/seam_metrics.mojo, whose words name slots). One float64 word comes home.

WHICH SCORES. scikit-learn's `ClassifierMixin.score` and `RegressorMixin.score`: the accuracy or the R^2 of the estimator's
own predictions (`score_kind_there`). A state that scores by something else, a `scoring` (LogisticRegressionCV, a search, an
RFECV) or the generalized linear models' D^2, itself or as the estimator that a Pipeline, a search, an RFE or a
FrozenEstimator hands its score to, runs its member's own SCORE, which reads the same slots (`score_member_there`, lane w1177;
core/member_score_labels.mojo `member_scores_by`).

A RECURRENT NETWORK of output='sequence' answers a row a step: its labels are read as one column, and the steps' weights are
made where the weights lie (core/member_sequence_steps.mojo `handed_score_steps`, `handed_score_weights`).

COST: once a score given a y in a slot; nothing for any other call. No state."""
from core.device_route import DeviceRoute
from core.member_abi import (
    MemberCall, MemberMatrix, MemberPlan, MEMBER_CAN_CLASSIFIER, MEMBER_F64, MEMBER_HOME_HANDOFF, MEMBER_I32, MEMBER_I64,
)
from core.member_device_io import (
    MemberHandoff, member_handoff_label_codes, member_handoff_recoded, member_handoff_weight_marks, HANDED_W_NEGATIVE,
    HANDED_W_NONFINITE, HANDED_W_POSITIVE,
)
from core.member_labels import member_labels_codes
from core.member_labels_types import MemberLabels
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SCHEMA_ESTIMATOR_REGRESSOR, SCHEMA_SCORE_MEMBER
from core.member_score_labels import SCORES_ALONE, SCORES_ITSELF, member_scores_by
# lane w1177: `score_member_there`
from core.member_score_labels import member_final_scorer, member_score_class_numbers
from core.member_abi import (
    MEMBER_DEVICE_X_PREDICT, MEMBER_F32, MEMBER_FIT_OPTIONS, MEMBER_OP_CAPABILITIES, MEMBER_OP_SCORE, MEMBER_X_NONFINITE,
    member_call,
)
from core.member_device_io import member_handoff_finite, member_y_floats
from core.member_families import MEMBER_FAMILY_ENSEMBLE
from core.member_host_surface import member_host_admit_shape, member_host_entry_refuse, member_host_handed_flags
from core.member_predict_dst import MemberLeft
from core.member_schema_text import schema_class_named
from core.msel_scorer_words import msel_scorer_regression, msel_scorer_row


def score_kind_there(plan: MemberPlan, record: MemberSchemaRecord, state: Int, mut classifier: Bool) raises -> Bool:
    """Whether the state's score reads a y in a slot as far as its record says: a classifier fitted on one column of labels
    that are numbers, or a regressor. The caller asks the state how it leaves its predictions."""
    classifier = (record.mask & MEMBER_CAN_CLASSIFIER) != 0
    # (audit w1152a: a recurrent network's too, a row a step where it answers one: `_score_there` reads its steps)
    if (len(record.pending_ops) > 0 or record.call_refusal.byte_length() > 0
            or len(record.call_scoped_texts) > 0):  # (a refusal that names its method names score)
        return False
    if classifier:
        if len(record.labels) != 1 or record.labels[0].is_text():
            return False
    elif record.role != SCHEMA_ESTIMATOR_REGRESSOR:
        return False
    return record.score != SCHEMA_SCORE_MEMBER or member_scores_by(plan, state) == SCORES_ALONE


def score_member_reads(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> Bool:
    """Whether the state's `score` is its member's own SCORE and reads y, and the weights, in slots (lane w1177): the D^2 of a
    generalized linear model, the `scoring` of a LogisticRegressionCV, a search or an RFECV, whatever the scorer, themselves or
    as the estimator that a Pipeline, a search, an RFE or a FrozenEstimator hands its score to. A classifier fitted on one
    column of labels that are numbers, or a regressor, on a device whose rows it reads there."""
    if (record.score != SCHEMA_SCORE_MEMBER or len(record.pending_ops) > 0 or record.call_refusal.byte_length() > 0
            or len(record.call_scoped_texts) > 0):
        return False
    if (record.mask & MEMBER_CAN_CLASSIFIER) != 0:
        if len(record.labels) != 1 or record.labels[0].is_text():
            return False
    elif record.role != SCHEMA_ESTIMATOR_REGRESSOR:
        return False
    if member_scores_by(plan, state) != SCORES_ITSELF:
        return False
    var probe = MemberCall(plan.route, state)
    return (member_call(plan.member, MEMBER_OP_CAPABILITIES, probe) & MEMBER_DEVICE_X_PREDICT) != 0


def score_member_there(plan: MemberPlan, record: MemberSchemaRecord, mut call: MemberCall, options: List[Float64]) raises -> Bool:
    """The member's own SCORE on X, y and weights where they lie (lane w1177; `score_member_reads`). True: `call.value` is the
    score. False: nothing was made of the call, and the host's body answers or refuses. A classifier's labels are coded there
    among the fit's; where y holds one the fit did not see, the member is handed the codes among y's own classes and each
    class's number (core/member_score_labels.mojo). Once per such score: one coding or one finite test, one SCORE."""
    if not score_member_reads(plan, record, call.state) or not score_vectors_there(call):
        return False
    var y = call.y
    y.dtype = y.dtype & 255
    if y.dtype != MEMBER_F32 and y.dtype != MEMBER_I32:
        return False
    if y.cols > 1 and plan.family != MEMBER_FAMILY_ENSEMBLE:
        return False  # (a D^2 is of one target: the host refuses others in its words)
    ref est = record.name
    member_host_admit_shape(plan.family, record.kind, MEMBER_OP_SCORE, call.x, est)
    var inner = MemberCall(plan.route, call.state)
    var made = MemberLeft(MemberHandoff())  # the codes, or a regressor's int32 targets as float32
    var numbers = List[Float64]()
    if (record.mask & MEMBER_CAN_CLASSIFIER) != 0:
        if max(y.cols, 1) != 1:
            return False
        var words = List[UInt64]()
        made.slot = member_handoff_label_codes(plan.route, y, words)
        if not made.slot.given():
            return False  # (a label that is no class: the host's words)
        var own = MemberLabels(MEMBER_I64 if y.dtype == MEMBER_I32 else MEMBER_F64, words^)
        var place = List[Int32]()
        member_labels_codes(record.labels[0], MemberMatrix(own.address(), own.count(), 1, own.dtype), est, place)
        var unseen = False
        var moved = False
        for c in range(own.count()):  # small-loop(y's own classes)
            unseen = unseen or place[c] < 0
            moved = moved or place[c] != Int32(c)
        # (0: an RFECV without a `scoring`, or a search over a frozen classifier: such a label is the code -1, as the host's is)
        var scorer = member_final_scorer(plan, call.state) if unseen else 0
        if scorer != 0:
            numbers = member_score_class_numbers(record.labels[0], own, msel_scorer_regression(msel_scorer_row(scorer)))
            inner.labels_told = MemberMatrix(Int(numbers.unsafe_ptr()), len(numbers), 1, MEMBER_F64)
        elif moved:
            member_handoff_recoded(made.slot, place)
        inner.y = made.slot.view()
        inner.y.dtype = MEMBER_I32
    elif y.dtype == MEMBER_I32:
        made.slot = member_y_floats(plan.route, y)
        inner.y = made.slot.view()
    elif not member_handoff_finite(plan.route, y):
        return False
    else:
        inner.y = y
    inner.x = call.x
    inner.weights = call.weights
    inner.flags = member_host_handed_flags(plan.family, record.kind)
    if plan.family == MEMBER_FAMILY_ENSEMBLE:
        inner.flags |= MEMBER_X_NONFINITE  # (nobody read this X, as core/member_host_door.mojo `_applied` says it)
    if len(options) > 0:
        inner.flags |= MEMBER_FIT_OPTIONS
        inner.params = Int(options.unsafe_ptr())
        inner.param_count = len(options)
    try:
        _ = member_call(plan.member, MEMBER_OP_SCORE, inner)
    except error:
        member_host_entry_refuse(error, est, plan.family)
        raise Error(schema_class_named(String(error), est))
    call.value = inner.value
    call.crossed += inner.crossed
    _ = len(numbers)  # read through the call's view
    _ = made.slot.given()
    return True


def score_vectors_there(call: MemberCall) raises -> Bool:
    """Whether X, y and the weights, where given, lie in slots of the call's rows, two at least, and the weights are ones the
    host's admission takes (finite, none below zero, one above): one pass over them on the device. False: y and the weights
    come home and the host's bodies answer, or refuse in their words."""
    var rows = call.x.rows
    if (call.x.home != MEMBER_HOME_HANDOFF or call.y.home != MEMBER_HOME_HANDOFF or call.y.rows != rows or rows < 2
            or call.row_index.rows > 0):
        return False
    if not call.weights.given():
        return True
    if call.weights.home != MEMBER_HOME_HANDOFF or call.weights.rows != rows or max(call.weights.cols, 1) != 1:
        return False
    var marks = member_handoff_weight_marks(call.route, call.weights)
    return (marks & (HANDED_W_NONFINITE | HANDED_W_NEGATIVE)) == 0 and (marks & HANDED_W_POSITIVE) != 0


def score_codes_there(route: DeviceRoute, y: MemberMatrix, known: MemberLabels, est: String) raises -> MemberHandoff:
    """The labels of the hand-off view `y` (float32 or int32, one column) as int32 codes among the fit's classes `known`, in a
    slot the caller frees; a label the fit did not see is the code past them, which no prediction is. No slot for labels
    that are no classes (a NaN, a fraction), which the host refuses. One coding launch, and one map where the codes are
    not y's own already."""
    var words = List[UInt64]()
    var codes = member_handoff_label_codes(route, y, words)
    if not codes.given():
        return codes^
    var own = MemberLabels(MEMBER_I64 if y.dtype == MEMBER_I32 else MEMBER_F64, words^)
    var place = List[Int32]()
    member_labels_codes(known, MemberMatrix(own.address(), own.count(), 1, own.dtype), est, place)
    var moved = False
    for c in range(own.count()):  # small-loop(y's own classes)
        if place[c] < 0:
            place[c] = Int32(known.count())
        moved = moved or place[c] != Int32(c)
    if moved:
        member_handoff_recoded(codes, place)
    return codes^

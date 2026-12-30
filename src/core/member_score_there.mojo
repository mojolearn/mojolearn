# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A `score` WHOSE y LIES IN A DEVICE SLOT (lane w1143): what core/member_host_door.mojo `_score_there` asks and makes beside
the predict. A session lends an estimator node's score its y and its weights as it lends a fit its own (capi
`_member_reads_inside`); the member's predictions are left in a slot, and the metric reads the vectors there
(core/seam_metrics.mojo, whose words name slots). One float64 word comes home.

WHICH SCORES. scikit-learn's `ClassifierMixin.score` and `RegressorMixin.score`: the accuracy or the R^2 of the estimator's
own predictions. A state that scores by something else reads y on the host: a `scoring` (LogisticRegressionCV, a search, an
RFECV), the generalized linear models' D^2, itself or as the estimator that a Pipeline, a search, an RFE or a FrozenEstimator
hands its score to (`member_scores_alone`).

COST: once a score given a y in a slot; nothing for any other call. No state."""
from core.device_route import DeviceRoute
from core.member_abi import (
    MemberCall, MemberMatrix, MemberPlan, MEMBER_CAN_CLASSIFIER, MEMBER_F32, MEMBER_F64, MEMBER_HOME_HANDOFF, MEMBER_I32,
    MEMBER_I64, MEMBER_OP_EXPORT, member_call,
)
from core.member_device_io import (
    MemberHandoff, member_handoff_label_codes, member_handoff_recoded, member_handoff_weight_marks, HANDED_W_NEGATIVE,
    HANDED_W_NONFINITE, HANDED_W_POSITIVE,
)
from core.member_families import MEMBER_FAMILY_ENSEMBLE, MEMBER_FAMILY_SEQUENCE, MEMBER_FAMILY_XLINEAR
from core.member_labels import member_labels_codes
from core.member_labels_types import MemberLabels
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SCHEMA_ESTIMATOR_REGRESSOR, SCHEMA_SCORE_MEMBER
from core.member_score_labels import member_final_scorer
from core.meta_words import META_BLOCK_SCORES_ALONE, META_ITERIMP

#: x_linear/xlinear_member.mojo's kinds below this one (its Huber) are the generalized linear models, whose score is a D^2
#: (core imports no family)
comptime _XL_AFTER_GLM = 3


def member_scores_alone(plan: MemberPlan, state: Int) raises -> Bool:
    """Whether the `score` of the fitted classifier or regressor `state` is the accuracy or the R^2 of its own predictions
    (module note). One compare for a leaf; one member call a level for a meta-estimator (core/meta_words.mojo
    META_BLOCK_SCORES_ALONE)."""
    if plan.family == MEMBER_FAMILY_XLINEAR:
        return plan.kind >= _XL_AFTER_GLM and member_final_scorer(plan, state) == 0
    if plan.family != MEMBER_FAMILY_ENSEMBLE:
        return True
    if len(plan.params) == 0 or Int(plan.params[0]) == META_ITERIMP:
        return False
    var call = MemberCall(plan.route, state)
    call.block = META_BLOCK_SCORES_ALONE
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    return call.value != 0.0


def score_kind_there(plan: MemberPlan, record: MemberSchemaRecord, state: Int, mut classifier: Bool) raises -> Bool:
    """Whether the state's score reads a y in a slot as far as its record says: a classifier fitted on one column of labels
    that are numbers, or a regressor. The caller asks the state how it leaves its predictions."""
    classifier = (record.mask & MEMBER_CAN_CLASSIFIER) != 0
    if (plan.family == MEMBER_FAMILY_SEQUENCE or len(record.pending_ops) > 0 or record.call_refusal.byte_length() > 0
            or len(record.call_scoped_texts) > 0):  # (rows of steps; a refusal that names its method names score)
        return False
    if classifier:
        if len(record.labels) != 1 or record.labels[0].is_text():
            return False
    elif record.role != SCHEMA_ESTIMATOR_REGRESSOR:
        return False
    return record.score != SCHEMA_SCORE_MEMBER or member_scores_alone(plan, state)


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

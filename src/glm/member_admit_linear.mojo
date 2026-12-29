# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LINEAR UNIT'S HOST ADMISSION (lane split-seams-b, 2026-12-08): the branches of core/member_host_surface.mojo's
admission for the linear unit's families (StandardScaler / MinMaxScaler's X; LogisticRegression, the XLinear, SGD,
coordinate-descent and LinearSVM families' y and weights), moved here unchanged. Reached through core/seam_admit.mojo:
the direct calls in the single library, the linear unit's entry in a split build (`member_admit_linear_answer`, called
by the unit root's `_seam`). Family code (the linear unit's). Once per public call, never per row."""
from core.member_abi import MemberMatrix, MEMBER_OP_FIT, MEMBER_F32
from core.host_finite_scan import host_all_finite_f32
from core.member_admit_words import member_value_error_finite

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
#: glm/linear_svm_member.mojo LINEAR_SVM_MEMBER_SVR (restated: this module does not import the member)
comptime _LINEAR_SVR = 1
from core.member_families import (
    MEMBER_FAMILY_SCALER, MEMBER_FAMILY_LOGISTIC, MEMBER_FAMILY_XLINEAR, MEMBER_FAMILY_SGD, MEMBER_FAMILY_CD,
    MEMBER_FAMILY_LINEAR_SVM,
)
from glm.linear_models_admit import linear_models_host_admit, linear_models_host_admit_weights
from x_prep.prep_admit import prep_host_admit_x
from core.seam_admit_answers import seam_admit_shape_with, seam_admit_value_with, seam_admit_weights_with
from core.seam_ids_b import SEAM_ADMIT_SHAPE, SEAM_ADMIT_VALUE, SEAM_ADMIT_WEIGHTS


def linear_admit_shape(family: Int, kind: Int, operation: Int, x: MemberMatrix, est: String) raises -> Bool:
    """`member_host_admit_shape`: the scalers' shape part of prep_host_admit_x (its y and finite parts are the value
    part's call of the same body). True: the family's rule ran (the caller makes no generic test)."""
    if family == MEMBER_FAMILY_SCALER:
        prep_host_admit_x(family, kind, -1, x, MemberMatrix(), est)
        return True
    return False


def linear_admit_value(family: Int, kind: Int, kind_mask: Int, operation: Int, x: MemberMatrix, y: MemberMatrix,
                       weights: MemberMatrix, classes: Int, est: String, x_deferred: Bool) raises:
    """`member_host_admit`: the linear-model families' y, the scalers' y and finite parts."""
    if (family == MEMBER_FAMILY_LOGISTIC or family == MEMBER_FAMILY_XLINEAR or family == MEMBER_FAMILY_SGD
            or family == MEMBER_FAMILY_CD or family == MEMBER_FAMILY_LINEAR_SVM):
        linear_models_host_admit(family, kind, operation == MEMBER_OP_FIT, y)
        if (family == MEMBER_FAMILY_LINEAR_SVM and kind == _LINEAR_SVR and operation == MEMBER_OP_FIT
                and y.dense_host(MEMBER_F32)
                and not host_all_finite_f32(_F32P(unsafe_from_address=y.data), y.rows * y.cols)):
            # LinearSVR's targets (lane w1090c): its QN entry tests X's words and never y's (glm/linear_models_admit.mojo
            # module note), so a NaN target was fitted on a host y while a y lent in a device slot was refused at the
            # door (core/member_handed_y.mojo `handed_targets`). One rule now, scikit-learn's: refused in its words, X
            # first when it is not finite either. One parallel pass over y a LinearSVR fit; nothing for another kind
            if x.dense_host(MEMBER_F32) and not host_all_finite_f32(_F32P(unsafe_from_address=x.data), x.rows * x.cols):
                raise Error(member_value_error_finite(est, "X"))
            raise Error(member_value_error_finite(est, "y"))
        return
    if family == MEMBER_FAMILY_SCALER:
        # the y and finite parts of the X admission (its shape part ran in member_host_admit_shape, the same body)
        prep_host_admit_x(family, kind, operation, x, y, est)


def linear_admit_weights(family: Int, kind: Int, weights: MemberMatrix, rows: Int) raises:
    """`member_host_admit_weights`: the linear-model families' weights."""
    if (family == MEMBER_FAMILY_LOGISTIC or family == MEMBER_FAMILY_XLINEAR or family == MEMBER_FAMILY_SGD
            or family == MEMBER_FAMILY_CD or family == MEMBER_FAMILY_LINEAR_SVM):
        linear_models_host_admit_weights(family, kind, weights, rows)


def member_admit_linear_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """The linear unit's answer to the front's admission seams (core/seam_ids_b.mojo's layouts): True when `seam`
    is one of them."""
    if seam == SEAM_ADMIT_SHAPE:
        seam_admit_shape_with(linear_admit_shape, aa, na, pp, np)
        return True
    if seam == SEAM_ADMIT_VALUE:
        seam_admit_value_with(linear_admit_value, aa, na, pp, np)
        return True
    if seam == SEAM_ADMIT_WEIGHTS:
        seam_admit_weights_with(linear_admit_weights, aa, na, pp, np)
        return True
    return False

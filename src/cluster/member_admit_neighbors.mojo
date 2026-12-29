# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NEIGHBORS UNIT'S HOST ADMISSION (split unchanged out of cluster/member_admit_cluster.mojo by lane w1083,
2026-12-28: core/member_admit_linear.mojo's note): the k-NN estimators (y's rows and finite y), PolynomialCountSketch
(finite X), OneClassSVM's finite X, precomputed kernel and weights. Family code (the neighbors unit's; Graph's X-shape rule
is cluster/member_admit_stats.mojo). Once per public call."""
from core.member_abi import (
    MemberMatrix, MEMBER_F32, MEMBER_OP_FIT, MEMBER_OP_TRANSFORM, MEMBER_CAN_CLASSIFIER, MEMBER_IGNORES_Y,
)
from core.member_families import MEMBER_FAMILY_NEIGHBORS, MEMBER_FAMILY_XNEIGHBORS
from core.host_finite_scan import host_all_finite_f32
from core.member_admit_words import member_value_error_finite, XNEIGHBORS_HOST_KIND_OCSVM, XNEIGHBORS_HOST_KIND_PCS
from cluster.xneighbors_admit import ocsvm_check_precomputed, ocsvm_check_weights
from neighbors.neighbors_knn_run import knn_check_y_rows, knn_labels_finite
from core.seam_words import seam_word
from core.seam_ids_b import SEAM_ADMIT_VALUE, SEAM_ADMIT_SETTINGS, SEAM_ADMIT_WEIGHTS

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _MMP = MutPointer[MemberMatrix, MutUntrackedOrigin]
comptime _SP = MutPointer[String, MutUntrackedOrigin]
comptime _WP = MutPointer[List[Float64], MutUntrackedOrigin]


def neighbors_admit_value(family: Int, kind: Int, kind_mask: Int, operation: Int, x: MemberMatrix, y: MemberMatrix,
                          weights: MemberMatrix, classes: Int, est: String, x_deferred: Bool) raises:
    """`member_host_admit` for Neighbors, PolynomialCountSketch and OneClassSVM."""
    if family == MEMBER_FAMILY_NEIGHBORS:
        if operation == MEMBER_OP_FIT and y.given():
            knn_check_y_rows(y.rows, x.rows)
            # a regressor's y, finite (old bindings/radius_public_lifecycle_pyapi_door.mojo:101 / :270,
            # RadiusNeighborsRegressor; KNeighborsRegressor shares the branch): one parallel host scan per fit. A
            # classifier's labels are refused by core/member_labels.mojo; a kind that ignores y is not tested
            if ((kind_mask & (MEMBER_CAN_CLASSIFIER | MEMBER_IGNORES_Y)) == 0 and y.dense_host(MEMBER_F32)
                    and not knn_labels_finite(y.data, y.rows * y.cols, False)):
                raise Error(member_value_error_finite(est, "y"))
        return
    if family == MEMBER_FAMILY_XNEIGHBORS and kind == XNEIGHBORS_HOST_KIND_PCS:
        # PolynomialCountSketch's X, finite at fit, fit_transform and transform (old
        # bindings/pcs_public_lifecycle_pyapi_unpack.mojo:94-126, every dtype: NaN / inf survive the adapter's float32
        # cast): one parallel host scan per call
        if ((operation == MEMBER_OP_FIT or operation == MEMBER_OP_TRANSFORM) and x.dense_host(MEMBER_F32)
                and not host_all_finite_f32(_F32P(unsafe_from_address=x.data), x.rows * x.cols)):
            raise Error(member_value_error_finite(est, "X"))
        return
    if family == MEMBER_FAMILY_XNEIGHBORS and kind == XNEIGHBORS_HOST_KIND_OCSVM:
        # OneClassSVM's X (a precomputed kernel too), finite at every operation that reads X (old
        # bindings/svc_native_pack.mojo:52-60 `scan=True`: "ValueError: Input X contains NaN or infinity (OneClassSVM).")
        if x.dense_host(MEMBER_F32) and not host_all_finite_f32(_F32P(unsafe_from_address=x.data), x.rows * x.cols):
            raise Error(member_value_error_finite(est, "X"))
        return


def neighbors_admit_settings(family: Int, kind: Int, operation: Int, x: MemberMatrix, est: String,
                             settings: List[Float64], precomputed: Bool, mode: Int, fitted_n: Int) raises:
    """`member_host_admit_settings`: OneClassSVM's precomputed kernel."""
    if family == MEMBER_FAMILY_XNEIGHBORS and kind == XNEIGHBORS_HOST_KIND_OCSVM:
        ocsvm_check_precomputed(precomputed, x.rows, x.cols)


def neighbors_admit_weights(family: Int, kind: Int, weights: MemberMatrix, rows: Int) raises:
    """`member_host_admit_weights`: OneClassSVM."""
    if family == MEMBER_FAMILY_XNEIGHBORS and kind == XNEIGHBORS_HOST_KIND_OCSVM:
        ocsvm_check_weights(weights.data, weights.rows, rows)


def member_admit_neighbors_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """The neighbors unit's answer to the front's admission seams (core/seam_ids_b.mojo's layouts)."""
    if seam == SEAM_ADMIT_VALUE:
        neighbors_admit_value(seam_word(pp, np, 1), seam_word(pp, np, 2), seam_word(pp, np, 3), seam_word(pp, np, 4),
            _MMP(unsafe_from_address=seam_word(aa, na, 0))[], _MMP(unsafe_from_address=seam_word(aa, na, 1))[],
            _MMP(unsafe_from_address=seam_word(aa, na, 2))[], seam_word(pp, np, 5),
            _SP(unsafe_from_address=seam_word(aa, na, 3))[], seam_word(pp, np, 6) != 0)
        return True
    if seam == SEAM_ADMIT_SETTINGS:
        neighbors_admit_settings(seam_word(pp, np, 1), seam_word(pp, np, 2), seam_word(pp, np, 3),
            _MMP(unsafe_from_address=seam_word(aa, na, 0))[], _SP(unsafe_from_address=seam_word(aa, na, 1))[],
            _WP(unsafe_from_address=seam_word(aa, na, 2))[], seam_word(pp, np, 4) != 0, seam_word(pp, np, 5),
            seam_word(pp, np, 6))
        return True
    if seam == SEAM_ADMIT_WEIGHTS:
        neighbors_admit_weights(seam_word(pp, np, 1), seam_word(pp, np, 2),
            _MMP(unsafe_from_address=seam_word(aa, na, 0))[], seam_word(pp, np, 3))
        return True
    return False

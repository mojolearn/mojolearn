# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LINEAR UNIT'S ANSWER TO THE FRONT'S SCHEMA-FINISH SEAMS (lane untangle-front, 2026-12-09; asked by
capi/split/unit_linear.mojo `_answer`): the split form of core/seam_schema_finish.mojo sends LinearSVC / LinearSVR,
LogisticRegression, the SGD and the XLINEAR estimators' finishes here (core/seam_ids_front.mojo layouts: addresses
[words], ints [seam, kind]); each is answered with the direct call the single form makes. Once per construction /
set_params of such an estimator."""
from core.split_unit import split_int
from core.seam_ids_front import SEAM_FINISH_LINEAR_SVM, SEAM_FINISH_LOGISTIC, SEAM_FINISH_SGD, SEAM_FINISH_XLINEAR
from glm.linear_svm_schema import linear_svm_schema_finish
from glm.logistic_schema import logistic_schema_finish
from x_linear.sgd_schema import sgd_schema_finish
from x_linear.xlinear_schema import xlinear_schema_finish

comptime _WordsAt = MutPointer[List[Float64], MutUntrackedOrigin]


def front_seam_linear_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """True when `seam` is one of this unit's schema finishes (answered); False otherwise."""
    if seam == SEAM_FINISH_LINEAR_SVM:
        linear_svm_schema_finish(split_int(pp, np, 1), _WordsAt(unsafe_from_address=split_int(aa, na, 0))[])
        return True
    if seam == SEAM_FINISH_LOGISTIC:
        logistic_schema_finish(split_int(pp, np, 1), _WordsAt(unsafe_from_address=split_int(aa, na, 0))[])
        return True
    if seam == SEAM_FINISH_SGD:
        sgd_schema_finish(split_int(pp, np, 1), _WordsAt(unsafe_from_address=split_int(aa, na, 0))[])
        return True
    if seam == SEAM_FINISH_XLINEAR:
        xlinear_schema_finish(split_int(pp, np, 1), _WordsAt(unsafe_from_address=split_int(aa, na, 0))[])
        return True
    return False

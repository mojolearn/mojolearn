# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TREES UNIT'S HOST ADMISSION (lane split-seams-b, 2026-12-08): the branches of core/member_host_surface.mojo's
admission for the forests, trees, ExtraTrees, Dart and IsolationForest (the GPU column's deferred X test read from the
entry's capability word, Dart / IsolationForest's admission, the forests' deviance targets after FIT_XY, Tree /
ExtraTrees' weights), moved here unchanged (core/member_admit_linear.mojo's note). Family code (the trees unit's).
Once per public call."""
from core.member_abi import (
    MemberMatrix, MemberPlan, MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA, MEMBER_OP_SCORE,
)
from core.member_families import (
    MEMBER_FAMILY_FOREST, MEMBER_FAMILY_TREE, MEMBER_FAMILY_EXTRA_TREES, MEMBER_FAMILY_DART,
    MEMBER_FAMILY_ISOLATION_FOREST,
)
from xtrees.trees_member_admit import trees_member_admit, trees_member_admit_targets, trees_member_admit_weights
from ensemble.forest_calls import xf_caps
from ensemble.forest_fit_request import XF_CAP_DEVICE_SCAN
from ensemble.forest_predict_run import forest_route, FOREST_ROUTE_RESIDENT
from isolation_forest.iforest_entry import if_entry_caps, IF_CAP_DEVICE_SCAN
from core.seam_words import seam_word
from core.seam_ids_b import SEAM_ADMIT_VALUE, SEAM_ADMIT_AFTER_XY, SEAM_ADMIT_WEIGHTS, SEAM_X_DEFERRED

comptime _MMP = MutPointer[MemberMatrix, MutUntrackedOrigin]
comptime _SP = MutPointer[String, MutUntrackedOrigin]
comptime _WP = MutPointer[List[Float64], MutUntrackedOrigin]


def trees_x_deferred(plan: MemberPlan, operation: Int) raises -> Bool:
    """`member_host_x_deferred` on a GPU column (the caller answers False on the CPU column at compile time):
    IsolationForest when its entry scans X on the device; the forests, Tree and ExtraTrees by the door's rule (the
    fit's device scan; a predict on the resident route)."""
    if plan.family == MEMBER_FAMILY_ISOLATION_FOREST:
        return (if_entry_caps(plan.route.entry) & IF_CAP_DEVICE_SCAN) != 0
    if (plan.family == MEMBER_FAMILY_FOREST or plan.family == MEMBER_FAMILY_TREE
            or plan.family == MEMBER_FAMILY_EXTRA_TREES):
        var caps = xf_caps(plan.route.entry)
        if operation == MEMBER_OP_FIT:
            return (caps & XF_CAP_DEVICE_SCAN) != 0
        if operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_PREDICT_PROBA or operation == MEMBER_OP_SCORE:
            # resident whichever engine the state holds (the sequential engine is resident only on an image
            # with the ordered snapshot; parallel groves always)
            return forest_route(False, caps) == FOREST_ROUTE_RESIDENT
    return False


def trees_admit_value(family: Int, kind: Int, kind_mask: Int, operation: Int, x: MemberMatrix, y: MemberMatrix,
                      weights: MemberMatrix, classes: Int, est: String, x_deferred: Bool) raises:
    """`member_host_admit`: Dart / IsolationForest (the caller skips an IsolationForest whose X is deferred)."""
    if family == MEMBER_FAMILY_DART or family == MEMBER_FAMILY_ISOLATION_FOREST:
        trees_member_admit(family, kind_mask, operation, x, y, classes, est)


def trees_admit_after_xy(family: Int, kind: Int, kind_mask: Int, operation: Int, x: MemberMatrix, y: MemberMatrix,
                         est: String, settings: List[Float64]) raises:
    """`member_host_admit_after_xy`: the forest families' deviance targets (the caller asks at a fit with words)."""
    if family == MEMBER_FAMILY_FOREST or family == MEMBER_FAMILY_TREE or family == MEMBER_FAMILY_EXTRA_TREES:
        trees_member_admit_targets(family, kind_mask, y, settings)


def trees_admit_weights(family: Int, kind: Int, weights: MemberMatrix, rows: Int) raises:
    """`member_host_admit_weights`: Tree / ExtraTrees."""
    if family == MEMBER_FAMILY_TREE or family == MEMBER_FAMILY_EXTRA_TREES:
        trees_member_admit_weights(family, weights)


def member_admit_trees_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """The trees unit's answer to the front's admission seams (core/seam_ids_b.mojo's layouts)."""
    if seam == SEAM_X_DEFERRED:
        var plan = MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 0))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 1))[] = (
            1 if trees_x_deferred(plan[], seam_word(pp, np, 1)) else 0)
        return True
    if seam == SEAM_ADMIT_VALUE:
        trees_admit_value(seam_word(pp, np, 1), seam_word(pp, np, 2), seam_word(pp, np, 3), seam_word(pp, np, 4),
            _MMP(unsafe_from_address=seam_word(aa, na, 0))[], _MMP(unsafe_from_address=seam_word(aa, na, 1))[],
            _MMP(unsafe_from_address=seam_word(aa, na, 2))[], seam_word(pp, np, 5),
            _SP(unsafe_from_address=seam_word(aa, na, 3))[], seam_word(pp, np, 6) != 0)
        return True
    if seam == SEAM_ADMIT_AFTER_XY:
        trees_admit_after_xy(seam_word(pp, np, 1), seam_word(pp, np, 2), seam_word(pp, np, 3), seam_word(pp, np, 4),
            _MMP(unsafe_from_address=seam_word(aa, na, 0))[], _MMP(unsafe_from_address=seam_word(aa, na, 1))[],
            _SP(unsafe_from_address=seam_word(aa, na, 2))[], _WP(unsafe_from_address=seam_word(aa, na, 3))[])
        return True
    if seam == SEAM_ADMIT_WEIGHTS:
        trees_admit_weights(seam_word(pp, np, 1), seam_word(pp, np, 2),
            _MMP(unsafe_from_address=seam_word(aa, na, 0))[], seam_word(pp, np, 3))
        return True
    return False

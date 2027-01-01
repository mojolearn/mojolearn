# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PREPSEL UNIT'S HOST ADMISSION (lane split-seams-b, 2026-12-08): the branches of core/member_host_surface.mojo's
admission for Prep and Select (their X shape, y and finite parts, and the data checks after FIT_XY), moved here
unchanged (core/member_admit_linear.mojo's note). Family code (the prepsel unit's). Once per public call."""
from core.abi.abi_core import MemberMatrix
from core.member_families import MEMBER_FAMILY_PREP, MEMBER_FAMILY_SELECT
from x_prep.prep_admit import prep_host_admit_x, prep_host_admit_data
from core.seam_admit_answers import seam_admit_shape_with, seam_admit_value_with, seam_admit_after_xy_with
from core.seam_ids_b import SEAM_ADMIT_SHAPE, SEAM_ADMIT_VALUE, SEAM_ADMIT_AFTER_XY


def prepsel_admit_shape(family: Int, kind: Int, operation: Int, x: MemberMatrix, est: String) raises -> Bool:
    """`member_host_admit_shape`: the shape part of prep_host_admit_x. True: the family's rule ran."""
    if family == MEMBER_FAMILY_PREP or family == MEMBER_FAMILY_SELECT:
        prep_host_admit_x(family, kind, -1, x, MemberMatrix(), est)
        return True
    return False


def prepsel_admit_value(family: Int, kind: Int, kind_mask: Int, operation: Int, x: MemberMatrix, y: MemberMatrix,
                        weights: MemberMatrix, classes: Int, est: String, x_deferred: Bool) raises:
    """`member_host_admit`: the y and finite parts of the X admission."""
    if family == MEMBER_FAMILY_PREP or family == MEMBER_FAMILY_SELECT:
        prep_host_admit_x(family, kind, operation, x, y, est)


def prepsel_admit_after_xy(family: Int, kind: Int, kind_mask: Int, operation: Int, x: MemberMatrix, y: MemberMatrix,
                           est: String, settings: List[Float64]) raises:
    """`member_host_admit_after_xy`: Prep / Select's data checks."""
    if family == MEMBER_FAMILY_PREP or family == MEMBER_FAMILY_SELECT:
        prep_host_admit_data(family, kind, operation, x, y, est)


def member_admit_prepsel_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """The prepsel unit's answer to the front's admission seams (core/seam_ids_b.mojo's layouts)."""
    if seam == SEAM_ADMIT_SHAPE:
        seam_admit_shape_with(prepsel_admit_shape, aa, na, pp, np)
        return True
    if seam == SEAM_ADMIT_VALUE:
        seam_admit_value_with(prepsel_admit_value, aa, na, pp, np)
        return True
    if seam == SEAM_ADMIT_AFTER_XY:
        seam_admit_after_xy_with(prepsel_admit_after_xy, aa, na, pp, np)
        return True
    return False

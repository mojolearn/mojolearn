# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PREPSEL UNIT'S HOST ADMISSION (lane split-seams-b, 2026-12-08): the branches of core/member_host_surface.mojo's
admission for Prep and Select (their X shape, y and finite parts, and the data checks after FIT_XY), moved here
unchanged (core/member_admit_linear.mojo's note). Family code (the prepsel unit's). Once per public call."""
from core.member_abi import MemberMatrix
from core.member_families import MEMBER_FAMILY_PREP, MEMBER_FAMILY_SELECT
from x_prep.prep_admit import prep_host_admit_x, prep_host_admit_data
from core.seam_words import seam_word
from core.seam_ids_b import SEAM_ADMIT_SHAPE, SEAM_ADMIT_VALUE, SEAM_ADMIT_AFTER_XY

comptime _MMP = MutPointer[MemberMatrix, MutUntrackedOrigin]
comptime _SP = MutPointer[String, MutUntrackedOrigin]
comptime _WP = MutPointer[List[Float64], MutUntrackedOrigin]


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
        var ran = prepsel_admit_shape(seam_word(pp, np, 1), seam_word(pp, np, 2), seam_word(pp, np, 3),
            _MMP(unsafe_from_address=seam_word(aa, na, 0))[], _SP(unsafe_from_address=seam_word(aa, na, 1))[])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 2))[] = 1 if ran else 0
        return True
    if seam == SEAM_ADMIT_VALUE:
        prepsel_admit_value(seam_word(pp, np, 1), seam_word(pp, np, 2), seam_word(pp, np, 3), seam_word(pp, np, 4),
            _MMP(unsafe_from_address=seam_word(aa, na, 0))[], _MMP(unsafe_from_address=seam_word(aa, na, 1))[],
            _MMP(unsafe_from_address=seam_word(aa, na, 2))[], seam_word(pp, np, 5),
            _SP(unsafe_from_address=seam_word(aa, na, 3))[], seam_word(pp, np, 6) != 0)
        return True
    if seam == SEAM_ADMIT_AFTER_XY:
        prepsel_admit_after_xy(seam_word(pp, np, 1), seam_word(pp, np, 2), seam_word(pp, np, 3), seam_word(pp, np, 4),
            _MMP(unsafe_from_address=seam_word(aa, na, 0))[], _MMP(unsafe_from_address=seam_word(aa, na, 1))[],
            _SP(unsafe_from_address=seam_word(aa, na, 2))[], _WP(unsafe_from_address=seam_word(aa, na, 3))[])
        return True
    return False

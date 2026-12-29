# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DENSITY UNIT'S HOST ADMISSION (split unchanged out of cluster/member_admit_cluster.mojo by lane w1083,
2026-12-28: core/member_admit_linear.mojo's note): HDBSCAN's finite X and y at fit and its row floor after FIT_XY. Family
code (the density unit's). Once per public call."""
from core.member_abi import MemberMatrix, MEMBER_F32, MEMBER_OP_FIT
from core.member_families import MEMBER_FAMILY_HDBSCAN
from hdbscan.hdbscan_admit import hdbscan_fit_rows, hdbscan_fit_finite, hdbscan_fit_y
from core.seam_words import seam_word
from core.seam_ids_b import SEAM_ADMIT_VALUE, SEAM_ADMIT_AFTER_XY

comptime _MMP = MutPointer[MemberMatrix, MutUntrackedOrigin]
comptime _SP = MutPointer[String, MutUntrackedOrigin]
comptime _WP = MutPointer[List[Float64], MutUntrackedOrigin]


def density_admit_value(family: Int, kind: Int, kind_mask: Int, operation: Int, x: MemberMatrix, y: MemberMatrix,
                        weights: MemberMatrix, classes: Int, est: String, x_deferred: Bool) raises:
    """`member_host_admit` for HDBSCAN."""
    if family == MEMBER_FAMILY_HDBSCAN:
        # the fit's non-finite X refusal where the Python door makes it: first, before the FIT_XY / FIT_DATA stages
        # and the row floor, and its y's (audit-p3-m-hdb SHARED NEED A: the lane's body, hdbscan/hdbscan_admit.mojo, in
        # place of the inline copy W1C-CORE held until it merged: one body, the door's `classical_check_x` words)
        if operation == MEMBER_OP_FIT:
            if x.dense_host(MEMBER_F32) and not x_deferred:
                hdbscan_fit_finite(x.data, x.rows, x.cols, est)
            if y.given():
                hdbscan_fit_y(x.rows, y.rows, y.cols, y.data if y.dense_host(MEMBER_F32) else 0)


def density_admit_after_xy(family: Int, kind: Int, kind_mask: Int, operation: Int, x: MemberMatrix, y: MemberMatrix,
                           est: String, settings: List[Float64]) raises:
    """`member_host_admit_after_xy`: HDBSCAN's row floor."""
    if family == MEMBER_FAMILY_HDBSCAN:
        if operation == MEMBER_OP_FIT:
            hdbscan_fit_rows(x.rows, x.cols)


def member_admit_density_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """The density unit's answer to the front's admission seams (core/seam_ids_b.mojo's layouts)."""
    if seam == SEAM_ADMIT_VALUE:
        density_admit_value(seam_word(pp, np, 1), seam_word(pp, np, 2), seam_word(pp, np, 3), seam_word(pp, np, 4),
            _MMP(unsafe_from_address=seam_word(aa, na, 0))[], _MMP(unsafe_from_address=seam_word(aa, na, 1))[],
            _MMP(unsafe_from_address=seam_word(aa, na, 2))[], seam_word(pp, np, 5),
            _SP(unsafe_from_address=seam_word(aa, na, 3))[], seam_word(pp, np, 6) != 0)
        return True
    if seam == SEAM_ADMIT_AFTER_XY:
        density_admit_after_xy(seam_word(pp, np, 1), seam_word(pp, np, 2), seam_word(pp, np, 3), seam_word(pp, np, 4),
            _MMP(unsafe_from_address=seam_word(aa, na, 0))[], _MMP(unsafe_from_address=seam_word(aa, na, 1))[],
            _SP(unsafe_from_address=seam_word(aa, na, 2))[], _WP(unsafe_from_address=seam_word(aa, na, 3))[])
        return True
    return False

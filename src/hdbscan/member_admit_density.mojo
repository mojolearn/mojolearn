# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DENSITY UNIT'S HOST ADMISSION (split unchanged out of cluster/member_admit_cluster.mojo by lane w1083,
2026-12-28: core/member_admit_linear.mojo's note): HDBSCAN's finite X and y at fit and its row floor after FIT_XY. Family
code (the density unit's). Once per public call."""
from core.abi.abi_core import MemberMatrix, MEMBER_OP_FIT
from core.member_dtypes import MEMBER_F32
from core.member_families import MEMBER_FAMILY_HDBSCAN
from hdbscan.hdbscan_admit import hdbscan_fit_rows, hdbscan_fit_finite, hdbscan_fit_y
from core.seam_admit_answers import seam_admit_value_with, seam_admit_after_xy_with
from core.seam_ids_b import SEAM_ADMIT_VALUE, SEAM_ADMIT_AFTER_XY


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
        seam_admit_value_with(density_admit_value, aa, na, pp, np)
        return True
    if seam == SEAM_ADMIT_AFTER_XY:
        seam_admit_after_xy_with(density_admit_after_xy, aa, na, pp, np)
        return True
    return False

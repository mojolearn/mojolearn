# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DK_HAS_* WORD OF THIS COLUMN'S x_decomp TABLE (lane w738, 2026-12-23: moved unchanged out of
decomposition/member_route_rows_fam2e.mojo `_xdecomp_present`, which imports it back; the bicluster route
(cluster/member_route_rows_clext.mojo) hands the same kit to its member). A leaf of the linalg stack: compile-time words,
no state, no call; read once per route."""
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from x_decomp.decomp_kit_run import (
    DK_HAS_DEV_SVD, DK_HAS_DEV_LU, DK_HAS_DEV_CODE_ROWS, DK_HAS_DEV_EIGH_TO, DK_HAS_S_FLAGS, DK_HAS_QFIX_FLAGS,
    DK_HAS_IDN_FLAGS,
)
from x_decomp.resident_flags import IDN_SVD_RESIDENT, IDN_LU_RESIDENT, IDN_CODE_RESIDENT, IDN_EIGH_RESIDENT


@always_inline
def xdecomp_present() -> Int:
    """The DK_HAS_* word of this column's x_decomp image: the host image has `x_decomp_idn_flags` only; the GPU image
    `x_decomp_idn_flags`, `_qfix_flags` and `_s_flags` always and the four resident entries under the same comptime
    switches that compile them. Compile-time."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return DK_HAS_IDN_FLAGS
    else:
        var present = DK_HAS_S_FLAGS | DK_HAS_QFIX_FLAGS | DK_HAS_IDN_FLAGS
        comptime if IDN_SVD_RESIDENT:
            present |= DK_HAS_DEV_SVD
        comptime if IDN_LU_RESIDENT:
            present |= DK_HAS_DEV_LU
        comptime if IDN_CODE_RESIDENT:
            present |= DK_HAS_DEV_CODE_ROWS
        comptime if IDN_EIGH_RESIDENT:
            present |= DK_HAS_DEV_EIGH_TO
        return present

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROUTE OF RIDGE'S NAMED SOLVERS (glm/ridge_named_run.mojo) for an estimator whose own route has another entry in
those slots (RidgeClassifier, x_linear/xlinear_member.mojo): this library's linear fit entry and its decomposition table,
the two Ridge's own route carries (glm/member_route_rows_own.mojo). Compile-time names: a handful of word writes, once per
fit that names one of the three solvers. A GPU column's name is compiled only in a GPU build."""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rows import member_route_row_device
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from glm.host.linear_fit_native import linear_fit_host_v1
from glm.linear_fit_device import linear_fit_device_v1
from glm.linear_fit_types import LINEAR_FIT_OPERATION_COUNT
from glm.linear_route import linear_route_tsqr_slot
from x_decomp.seam_linalg import seam_linear_tsqr


def ridge_named_route() raises -> DeviceRoute:
    """`entry` the linear fit entry, `fourth` the decomposition table, under the library's mode and vendor."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var route = DeviceRoute(member_route_row_device(v))
    route.mode = m
    route.vendor = v
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        route.entry = EntryRef(linear_fit_host_v1, entry_ref_word(m, v, LINEAR_FIT_OPERATION_COUNT))
    else:
        route.entry = EntryRef(linear_fit_device_v1, entry_ref_word(m, v, LINEAR_FIT_OPERATION_COUNT))
    linear_route_tsqr_slot(route, seam_linear_tsqr(), m, v)
    return route^

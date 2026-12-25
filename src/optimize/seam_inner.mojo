# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT scipy.optimize's OLDER NAMES AND GLOBAL SEARCHES ASK OF THE OPTIMIZE TABLE (lane w860, 2026-12-25): the run of one of its
functions (optimize/inner_run.mojo) and the column's own operation table, which that run calls. In the single library the
functions here are those two, inlined.

SPLIT BUILD: tools/ops/capi_units.json stages capi/split/front/optimize/seam_inner.mojo over this file: the same names, asked of
the optimize unit (capi/split/unit_optimize.mojo), so the optsearch unit compiles none of minimize's methods, the least-squares
solvers, the differential equations or the linear programs.

COST (Care): the run once per public call that makes an InnerCall (it is one whole minimization); the table once per function
plan."""
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorCall
from optimize.host.native import optimize_native_v1 as optimize_table_host_v1
from optimize.inner_run import optimize_inner_run
from optimize.native import optimize_native_v1 as optimize_table_device_v1


@always_inline
def seam_optimize_inner(operation: Int, aa: Int, pp: Int, ff: Int, result: Int) raises:
    """`optimize_inner_run` over the caller's request words; the RESULT handle into the caller's word."""
    optimize_inner_run(operation, aa, pp, ff, result)


@always_inline
def seam_optimize_table() raises -> NativeDescriptorCall:
    """This column's optimize operation table: optimize/host/native.mojo's on the CPU column, optimize/native.mojo's on a GPU
    column (each referenced only on its column)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return optimize_table_host_v1
    else:
        return optimize_table_device_v1

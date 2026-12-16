# SPDX-License-Identifier: Apache-2.0
"""The function route rows of lane P3-F3a FN-LINALG (2026-12-06; core/function_route.mojo THE ROUTE ROWS): the two
typed function tables of `mojolearn.linalg`, `mojolearn.matmul`, `mojolearn.linalg_fast` and `mojolearn.lowbit`.

  mojolearn.linalg.functions.v1       gemm/linalg_fn_entry.mojo `linalg_fn_entry_v1`: ONE entry for every column. It
                                      sequences the column's own kernel tables, which this row names by address:
                                      address 0 the linalg operations table, 1 the x_decomp kit, 2 the pkpd table
                                      (the host images' entries on the CPU column, the device images' on a GPU
                                      column: the same tables the Python doors call on that column, so the same
                                      kernels and bits), and ORs the column's capability bits into int 14
                                      (gemm/afn_apple_fast.mojo AFN_GEMM_BF16_MMA, AFN_GEMM_EPILOGUE: `has_bf16`,
                                      `has_fused`, the matmul_fused arm; 0 on the CPU column, which has neither)
  mojolearn.linalg_fast.functions.v1  gemm/linalg_fast_fn_entry.mojo `linalg_fast_fn_entry_v1`: a GPU column's only
                                      (the Apple fast BF16 RUN holds a device context); the CPU column refuses it in
                                      words (its schema rows say devices ["gpu"], so the column rule refuses first)

The wiring lane adds the two dispatch lines to core/function_route.mojo `_rows_route` (p3-f3a-RESULT.md WIRING
LINES). No state: a plan holds the row it returns (once per function per process). The device-work lock is the
generic call's (`FunctionPlan.work`, from this row's vendor word); the companion device entries that take it again
take it as a nested level (core/device_work_lock.mojo: re-entrant)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from gemm.linalg_fn_entry import (
    linalg_fn_entry_v1, LINALG_FN_ABI, LINALG_FN_OPERATION_COUNT, LINALG_FN_LIN, LINALG_FN_XD, LINALG_FN_PKPD,
    LINALG_FN_CAPS, LINALG_FN_CAP_BF16, LINALG_FN_CAP_FUSED,
)
from gemm.linalg_fast_fn_entry import linalg_fast_fn_entry_v1, LINALG_FAST_FN_ABI, LINALG_FAST_FN_OPERATION_COUNT
from gemm.afn_apple_gate import AFN_GEMM_BF16_MMA, AFN_GEMM_EPILOGUE
# the column's linalg table and x_decomp table: the linalg stack's coarse entries (x_decomp/seam_linalg.mojo, sub-lane
# split-stack-linalg: once per function plan; a split build asks the linalg unit)
from x_decomp.seam_linalg import seam_linalg_native, seam_xd_table
# the column's pkpd table: the stats unit's (pkpd/seam_pkpd.mojo, lane untangle2-map: once per function plan; inlined in
# the single library, a split build asks the stats unit)
from pkpd.seam_pkpd import seam_pkpd_entry

#: the tables this file routes, for the refusal's words (one line)
comptime FN_F3A_ROUTE_TABLES = "mojolearn.linalg.functions.v1, mojolearn.linalg_fast.functions.v1"

#: A GPU column's capability bits (the same constants the device linalg binding answers `fast_bf16_available` and
#: carries `gemm_fused` by; bindings/apple_fast_bf16_public_door.mojo:62, bindings/_mojolearn_linalg.mojo).
comptime _GPU_CAPS = (LINALG_FN_CAP_BF16 if AFN_GEMM_BF16_MMA else 0) | (LINALG_FN_CAP_FUSED if AFN_GEMM_EPILOGUE else 0)


def fn_f3a_route_serves(table: String) -> Bool:
    """Two compares per table; no state."""
    return table == LINALG_FN_ABI or table == LINALG_FAST_FN_ABI


def fn_f3a_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == LINALG_FN_ABI:
        var route = FunctionRoute(EntryRef(linalg_fn_entry_v1, entry_ref_word(m, v, LINALG_FN_OPERATION_COUNT)))
        route.companion(LINALG_FN_LIN, seam_linalg_native())
        route.companion(LINALG_FN_XD, seam_xd_table())
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(LINALG_FN_PKPD, seam_pkpd_entry())
        else:
            route.companion(LINALG_FN_PKPD, seam_pkpd_entry())
            route.or_word(LINALG_FN_CAPS, _GPU_CAPS)
        return route^
    if table == LINALG_FAST_FN_ABI:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute.refused("NotImplementedError: mojolearn core: mojolearn.linalg_fast.functions.v1 "
                + "(the Apple fast BF16 functions) has no kernel on the CPU column; it runs on a GPU column: load "
                + "libmojolearn_core_<target>_fast beside this library")
        else:
            return FunctionRoute(EntryRef(linalg_fast_fn_entry_v1,
                                          entry_ref_word(m, v, LINALG_FAST_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no linalg function row for table '" + table + "'")

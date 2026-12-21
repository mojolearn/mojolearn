# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of lane w550-a3 (2026-12-20; core/function_route.mojo THE ROUTE ROWS): the linear-model
functions' typed entry.

  mojolearn.linear_model.functions.v1  x_linear/linear_fn_entry.mojo `linear_model_fn_entry_v1` (ridge_regression,
                                       lars_path, lars_path_gram, lasso_path, enet_path, isotonic_regression,
                                       check_increasing, l1_min_c: 8 ops). ONE companion at address LMF_XL: the x_linear
                                       operations entry of this column (x_linear_ops_host_v1 on the CPU column,
                                       x_linear_ops_device_v1 on a GPU column: the entries the XLinear member's route
                                       row names, glm/member_route_rows_fam2a.mojo), so the paths and the Spearman sign
                                       run on the column the function runs on, the same kernels the classes run

Unit `linear` of tools/ops/capi_units.json holds this file (the x_linear family's unit), so the entry, the x_linear
entries and the estimator form's C calls are compiled into the unit that already holds them.
No state (a plan holds the row it returns). Once per function per process (at its plan)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from x_linear.linear_fn_entry import linear_model_fn_entry_v1, LMF_ABI, LMF_OPERATION_COUNT, LMF_XL
from x_linear.ops_entry_host import x_linear_ops_host_v1
from x_linear.ops_entry_device import x_linear_ops_device_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_LINEAR_MODEL_ROUTE_TABLES = "mojolearn.linear_model.functions.v1"


def fn_linear_model_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == LMF_ABI


def fn_linear_model_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == LMF_ABI:
        var route = FunctionRoute(EntryRef(linear_model_fn_entry_v1, entry_ref_word(m, v, LMF_OPERATION_COUNT)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(LMF_XL, x_linear_ops_host_v1)
        else:
            route.companion(LMF_XL, x_linear_ops_device_v1)
        return route^
    raise Error("RuntimeError: mojolearn core: no linear-model function row for table '" + table + "'")

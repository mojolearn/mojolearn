# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of lane misc-a (2026-12-07; core/function_route.mojo THE ROUTE ROWS): the host model
functions' entry `mojolearn.host.functions.v1` (core/host_fn_entry.mojo: host_model, host_predict,
host_predict_proba) and the cross-validation tools' entry `mojolearn.msel.cv.v1` (core/msel_cv_entry.mojo:
cross_val_score, cross_validate, cross_val_predict, validation_curve, learning_curve, permutation_test_score). ONE core
entry each for both columns: the host entry loads on the CPU (the host model's own device), the cv entry runs the
search kind on the estimator's own route, so neither row names a companion or an OR word. The wiring lane adds the
import and the two dispatch lines to core/function_route.mojo `_rows_route` (misc-a-RESULT.md WIRING). No state."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from core.host_fn_entry import host_fn_entry_v1, HOST_FN_ABI, HOST_FN_OPERATION_COUNT
from model_selection.msel_cv_entry import msel_cv_entry_v1, MSEL_CV_ABI, MSEL_CV_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_MISCA_ROUTE_TABLES = "mojolearn.host.functions.v1, mojolearn.msel.cv.v1"


def fn_misca_route_serves(table: String) -> Bool:
    """Two compares per table; no state."""
    return table == HOST_FN_ABI or table == MSEL_CV_ABI


def fn_misca_route(table: String) raises -> FunctionRoute:
    """The row of one of this file's tables on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == HOST_FN_ABI:
        return FunctionRoute(EntryRef(host_fn_entry_v1, entry_ref_word(m, v, HOST_FN_OPERATION_COUNT)))
    if table == MSEL_CV_ABI:
        return FunctionRoute(EntryRef(msel_cv_entry_v1, entry_ref_word(m, v, MSEL_CV_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no lane misc-a function row for table '" + table + "'")

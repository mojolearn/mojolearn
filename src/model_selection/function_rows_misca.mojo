# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of lane misc-a (2026-12-07; core/function_route.mojo THE ROUTE ROWS): the cross-validation
tools' entry `mojolearn.msel.cv.v1` (core/msel_cv_entry.mojo: cross_val_score, cross_validate, cross_val_predict,
validation_curve, learning_curve, permutation_test_score). ONE core entry for both columns: it runs the search kind on
the estimator's own route, so the row names no companion or OR word. (The host model functions' entry
`mojolearn.host.functions.v1`, core/host_fn_entry.mojo: host_model, host_predict, host_predict_proba, was deleted
2026-12-17 with those names: load_model(path, device=...) and the loaded model's predict / predict_proba are the one
name, on the CPU and on a GPU.) No state."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from model_selection.msel_cv_entry import msel_cv_entry_v1, MSEL_CV_ABI, MSEL_CV_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_MISCA_ROUTE_TABLES = "mojolearn.msel.cv.v1"


def fn_misca_route_serves(table: String) -> Bool:
    """One compare per table; no state."""
    return table == MSEL_CV_ABI


def fn_misca_route(table: String) raises -> FunctionRoute:
    """The row of this file's table on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == MSEL_CV_ABI:
        return FunctionRoute(EntryRef(msel_cv_entry_v1, entry_ref_word(m, v, MSEL_CV_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no function row for table '" + table + "'")

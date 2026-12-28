# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of lane P3-F7 (2026-12-06; core/function_route.mojo THE ROUTE ROWS): the typed function
entries of the manifold functions and of scikit-learn's function forms of the classes. (The graph functions' row,
this file's first until lane w981, 2026-12-28, is decomposition/function_rows_graph.mojo: the same statements in a
rows file, and a library unit, of its own.)

  mojolearn.manifold.functions.v1  spectral/fn_entry.mojo `manifold_fn_entry_v1` (spectral_embedding,
                                   diffusion_pseudotime). No companion: spectral_embedding makes its member on the column
                                   itself (core/member_route_resolve.mojo `member_route`), diffusion_pseudotime runs the
                                   fitted map's own query on the map's route (audit-p3-f7)
  mojolearn.estimator_forms.v1     decomposition/forms_entry.mojo `estimator_forms_entry_v1` (k_means, dbscan, ...,
                                   smacof: each its class made by name and fitted once). No companion

No state (a plan holds the row it returns). Once per function per process (at its plan)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from spectral.fn_entry import manifold_fn_entry_v1, MANIFOLD_FN_ABI, MANIFOLD_FN_OPERATION_COUNT
# lane w520-s3a (2026-12-20): scikit-learn's function forms of the cluster, decomposition and manifold classes
# (k_means, dbscan, ..., smacof), each its class made by name and fitted once (core/estimator_form.mojo). No companion:
# the class's own route is resolved at its construction by name, as the C library's mojolearn_estimator_new does
from decomposition.forms_entry import estimator_forms_entry_v1, FORMS_ABI, FORMS_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_F7_ROUTE_TABLES = "mojolearn.manifold.functions.v1, mojolearn.estimator_forms.v1"


def fn_f7_route_serves(table: String) -> Bool:
    """Two compares per table; no state."""
    return table == MANIFOLD_FN_ABI or table == FORMS_ABI


def fn_f7_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == MANIFOLD_FN_ABI:
        # no companion (audit-p3-f7): spectral_embedding makes its member on this column and diffusion_pseudotime runs
        # the map's own query on the map's route, so the spectral entry the lane lent at address 2 is read by nobody
        return FunctionRoute(EntryRef(manifold_fn_entry_v1, entry_ref_word(m, v, MANIFOLD_FN_OPERATION_COUNT)))
    if table == FORMS_ABI:
        return FunctionRoute(EntryRef(estimator_forms_entry_v1, entry_ref_word(m, v, FORMS_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no manifold function row for table '" + table + "'")

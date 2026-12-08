# SPDX-License-Identifier: Apache-2.0
"""THE FUNCTION ROUTE ROWS' DISPATCH (moved out of core/function_route.mojo unchanged, statement for statement, by lane
split-build, 2026-12-08): `function_rows_route(table)`, the route of one entry table on this library's column (the
metrics tables' own rows, then every core/function_rows_<lane>.mojo), asked ONCE PER FUNCTION PER PROCESS by
core/function_route.mojo `_plan_build`. core/function_route.mojo's module note describes the rows' form.

WHY ITS OWN FILE. This module is the one place the function route imports the rows files (and through them every
function family's entries and kernels). The split C library (core/split_unit.mojo, `tools/ops/capi_build.sh --split`)
stages capi/split/front/core/function_route_rows.mojo over this file, so the front library's function route asks the
family unit that holds the rows instead of compiling them in; the plan table, the call and the sizing in
core/function_route.mojo are the same file in both builds. The single-unit build compiles exactly what it compiled
before the move. A wiring lane adds its import and its two dispatch lines HERE.
"""
from core.entry_table import EntryRef, entry_ref_word
from core.native_descriptor_abi import NativeDescriptorCall
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE, member_route_column_name,
)
from core.function_call import FunctionRoute
# the metrics tables (this file's rows) and the x_metrics program entry of each column
from core.metrics_reg_entry import (
    metrics_reg_entry_v1, METRICS_REG_ABI, METRICS_REG_OPERATION_COUNT, METRICS_REG_FLAG_RANGES,
    METRICS_REG_FLAG_OUTPUT_RANGES, METRICS_REG_FLAG_STORE,
)
from core.metrics_cls_entry import metrics_cls_entry_v1, METRICS_CLS_ABI, METRICS_CLS_OPERATION_COUNT
from core.metrics_cluster_entry import metrics_cluster_entry_v1, METRICS_CLUSTER_ABI, METRICS_CLUSTER_OPERATION_COUNT
from core.metrics_curve_entry import metrics_curve_entry_v1, METRICS_CURVE_ABI, METRICS_CURVE_OPERATION_COUNT
from core.metrics_rank_entry import metrics_rank_entry_v1, METRICS_RANK_ABI, METRICS_RANK_OPERATION_COUNT
from x_metrics.descriptor_host import metrics_program_host_v1
from x_metrics.descriptor_device import metrics_program_device_v1
# ---- the rows files' imports (W1 / W2 add one line per core/function_rows_<lane>.mojo)
# lane FORMATS (wired by P3-W1-AUDIT, p3-formats-RESULT.md SHARED NEED 3): `supported_formats`' table
from core.function_rows_formats import fn_formats_route_serves, fn_formats_route, FN_FORMATS_ROUTE_TABLES
# lane F9 (wired by W1C-CAPI, p3-f9-RESULT.md WIRING LINES): the runtime and tsa stationarity tables
from core.function_rows_f9 import fn_f9_route_serves, fn_f9_route, FN_F9_ROUTE_TABLES
# lane M-GBDT (wired by W1C-CAPI, audit-p3-m-gbdt-RESULT.md WIRING LINES): catboost_auto_learning_rate's table
from core.function_rows_p3gbdt import fn_p3gbdt_route_serves, fn_p3gbdt_route, FN_P3GBDT_ROUTE_TABLES
# ---- the second batch (wired by W2-CAPI, 2026-12-06: each lane's audited WIRING LINES; every rows file keeps its device
#      tables behind `comptime if MEMBER_ROUTE_COLUMN_HOST`, so a CPU library elaborates none of them)
# lane F1 / F1b: the metrics function table (46 ops; its own cluster / R2 companions)
from core.function_rows_f1 import fn_f1_route_serves, fn_f1_route, FN_F1_ROUTE_TABLES
# lane F2a: stats, preprocessing functions
from core.function_rows_f2a import fn_f2a_route_serves, fn_f2a_route, FN_F2A_ROUTE_TABLES
# lane F2b: survival functions, scorecard
from core.function_rows_f2b import fn_f2b_route_serves, fn_f2b_route, FN_F2B_ROUTE_TABLES
# lane F3a: linalg, linalg_fast
from core.function_rows_f3a import fn_f3a_route_serves, fn_f3a_route, FN_F3A_ROUTE_TABLES
# lane F3b: fft, decomposition functions
from core.function_rows_f3b import fn_f3b_route_serves, fn_f3b_route, FN_F3B_ROUTE_TABLES
# lane F4: image, medimg, signal, neuralops
from core.function_rows_f4 import fn_f4_route_serves, fn_f4_route, FN_F4_ROUTE_TABLES
# lane F5: astro, pde, portfolio, pharmadev, mcrisk, optimize, pharmacometrics
from core.function_rows_f5 import fn_f5_route_serves, fn_f5_route, FN_F5_ROUTE_TABLES
# lane F6a: conformal, causal, resample
from core.function_rows_f6a import fn_f6a_route_serves, fn_f6a_route, FN_F6A_ROUTE_TABLES
# lane F6b: bayes, chem, geostat functions
from core.function_rows_f6b import fn_f6b_route_serves, fn_f6b_route, FN_F6B_ROUTE_TABLES
# lane F7: graph, manifold functions
from core.function_rows_f7 import fn_f7_route_serves, fn_f7_route, FN_F7_ROUTE_TABLES
# lane F8: model_selection functions
from core.function_rows_f8 import fn_f8_route_serves, fn_f8_route, FN_F8_ROUTE_TABLES
# lane N-NLME: pharmacometrics.read_nmtran / write
from core.function_rows_p3nlme import fn_p3nlme_route_serves, fn_p3nlme_route, FN_P3NLME_ROUTE_TABLES
# lane NEW-SIGNAL: the spectral table
from core.function_rows_new_signal import fn_new_signal_route_serves, fn_new_signal_route, FN_NEW_SIGNAL_ROUTE_TABLES
# lane NEW-CSP: the cross-spectral table
from core.function_rows_new_csp import fn_new_csp_route_serves, fn_new_csp_route, FN_NEW_CSP_ROUTE_TABLES
# lane NEW-FINANCE: covariance, portfolio CVaR
from core.function_rows_new_finance import fn_new_finance_route_serves, fn_new_finance_route, FN_NEW_FINANCE_ROUTE_TABLES
# lane NEW-BIOMED: time-varying Cox, the Cox path, ECG
from core.function_rows_biomed import fn_biomed_route_serves, fn_biomed_route, FN_BIOMED_ROUTE_TABLES
# wave 1 of everything behind the C interface (lane wire-core, 2026-12-07; each lane's RESULT "WIRING"):
# lane NN1 (ops.gradcheck, BatchSource.seal), NN2b (the training functions), LM1 (lm_corpus), LM3 (the HF models'
# functions), misc-b (check, recipe, runtime), misc-a (model selection CV tools, host models), P1a (parallel classical),
# P1b (parallel ensemble / forecasting / GP / graph / preprocessing / model selection), P1c (cross_vendor)
from core.function_rows_nn1 import fn_nn1_route_serves, fn_nn1_route, FN_NN1_ROUTE_TABLES
from core.function_rows_nn2b import fn_nn2b_route_serves, fn_nn2b_route, FN_NN2B_ROUTE_TABLES
from core.function_rows_lm1 import fn_lm1_route_serves, fn_lm1_route, FN_LM1_ROUTE_TABLES
from core.function_rows_lm3 import fn_lm3_route_serves, fn_lm3_route, FN_LM3_ROUTE_TABLES
# the second wave (lane integ2): lm2b's SmallByteLanguageModelTrainer.parameter_registry function table
from core.function_rows_lm2b import fn_lm2b_route_serves, fn_lm2b_route, FN_LM2B_ROUTE_TABLES
from core.function_rows_custom_evidence import (
    fn_custom_evidence_route_serves, fn_custom_evidence_route, FN_CUSTOM_EVIDENCE_ROUTE_TABLES,
)
from core.function_rows_misc_b import fn_misc_b_route_serves, fn_misc_b_route, FN_MISC_B_ROUTE_TABLES
from core.function_rows_misca import fn_misca_route_serves, fn_misca_route, FN_MISCA_ROUTE_TABLES
from core.function_rows_p1a import fn_p1a_route_serves, fn_p1a_route, FN_P1A_ROUTE_TABLES
from core.function_rows_p1b import fn_p1b_route_serves, fn_p1b_route, FN_P1B_ROUTE_TABLES
from core.function_rows_p1c import fn_p1c_route_serves, fn_p1c_route, FN_P1C_ROUTE_TABLES
# the move lanes (lane wire5-core): lane recipe-core's verify_recipe (`verify --recipe` in core)
from core.function_rows_recipe import fn_recipe_route_serves, fn_recipe_route, FN_RECIPE_ROUTE_TABLES
# lane core-formats (W1): the medical-image formats table (core/function_rows_medimage.mojo, on lane/core-formats: this
# line compiles once that lane is merged into the same integration branch)
from core.function_rows_medimage import fn_medimage_route_serves, fn_medimage_route, FN_MEDIMAGE_ROUTE_TABLES
# lane hdf5 (W1, wired by genfix4): the .h5ad reader (core/function_rows_h5ad.mojo)
from core.function_rows_h5ad import fn_h5ad_route_serves, fn_h5ad_route, FN_H5AD_ROUTE_TABLES
# lane wire6 (core-verify-commands W-VC1): the verify subcommands' table, its entry LATE-BOUND (the row imports no entry:
# core/function_rows_verify_commands.mojo module note)
from core.function_rows_verify_commands import (
    fn_verify_commands_route_serves, fn_verify_commands_route, FN_VERIFY_COMMANDS_ROUTE_TABLES,
)

#: The tables this file routes itself (the refusal's words name them with every rows file's).
comptime FUNCTION_ROUTE_OWN_TABLES = "mojolearn.metrics.regression.v1, mojolearn.metrics.classification.v1, mojolearn.metrics.clustering.v1, mojolearn.metrics.curves.v1, mojolearn.metrics.ranking.v1"

# ---- the metrics rows (the template of a route row)
#
# Every metrics entry is ONE core entry for both columns (core/metrics_*_entry.mojo: Python-free, it builds and
# runs its program on the x_metrics PROGRAM ENTRY the request names by address) and takes the column's range
# switches in its flags word, as the Python door packs them (bindings/metrics_reg_door.mojo:297-303 from
# bindings/arena_prog_native_door.mojo:695-709 `metric_route_of`): the host image has `x_metrics_run_out` only
# (OUTPUT_RANGES), a GPU image `x_metrics_run_ranges` and `x_metrics_run_out` and the resident store
# (MP_HAS_STORE: RANGES | OUTPUT_RANGES | STORE). The same words, so the same program runs as under the Python door
# on the same column (bits: unchanged). The C path never sets an entry's ADMITTED bit: each entry runs the
# refusals of an outside caller itself, in the door's words.

#: The flags word of every metrics table on this column (the five tables share the bit values 4, 8, 16).
comptime _METRICS_COLUMN_FLAGS = (
    METRICS_REG_FLAG_OUTPUT_RANGES if MEMBER_ROUTE_COLUMN_HOST
    else METRICS_REG_FLAG_RANGES | METRICS_REG_FLAG_OUTPUT_RANGES | METRICS_REG_FLAG_STORE)


def function_rows_own_serves(table: String) -> Bool:
    """The metrics tables (this file's rows)."""
    return (table == METRICS_REG_ABI or table == METRICS_CLS_ABI or table == METRICS_CLUSTER_ABI
            or table == METRICS_CURVE_ABI or table == METRICS_RANK_ABI)


def _metrics_row(entry: NativeDescriptorCall, operations: Int, program_slot: Int, flags_slot: Int) -> FunctionRoute:
    """One metrics table's row: its entry, the column's program entry at address `program_slot`, the column's
    range flags OR-ed into int `flags_slot`."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var route = FunctionRoute(EntryRef(entry, entry_ref_word(m, v, operations)))
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        route.companion(program_slot, metrics_program_host_v1)
    else:
        route.companion(program_slot, metrics_program_device_v1)
    route.or_word(flags_slot, _METRICS_COLUMN_FLAGS)
    return route^


def function_rows_own_route(table: String) raises -> FunctionRoute:
    """The row of a metrics table (request layouts: core/metrics_reg_entry.mojo:24-37 program address 5, flags
    int 3; core/metrics_cls_entry.mojo:51-66 address 4, int 7; core/metrics_cluster_entry.mojo:18-30 address 3,
    int 5; core/metrics_curve_entry.mojo:27-49 address 5, int 5; core/metrics_rank_entry.mojo:20-34 address 4,
    int 5)."""
    if table == METRICS_REG_ABI:
        return _metrics_row(metrics_reg_entry_v1, METRICS_REG_OPERATION_COUNT, 5, 3)
    if table == METRICS_CLS_ABI:
        return _metrics_row(metrics_cls_entry_v1, METRICS_CLS_OPERATION_COUNT, 4, 7)
    if table == METRICS_CLUSTER_ABI:
        return _metrics_row(metrics_cluster_entry_v1, METRICS_CLUSTER_OPERATION_COUNT, 3, 5)
    if table == METRICS_CURVE_ABI:
        return _metrics_row(metrics_curve_entry_v1, METRICS_CURVE_OPERATION_COUNT, 5, 5)
    if table == METRICS_RANK_ABI:
        return _metrics_row(metrics_rank_entry_v1, METRICS_RANK_OPERATION_COUNT, 4, 5)
    raise Error("RuntimeError: mojolearn core: no metrics row for table '" + table + "'")


def function_rows_route(table: String) raises -> FunctionRoute:
    """The route of `table` on this library's column: this file's rows, then every rows file's, else a refusal naming
    the routed tables. Once per function per process (at its plan: core/function_route.mojo `_plan_build`)."""
    if function_rows_own_serves(table):
        return function_rows_own_route(table)
    # ---- the rows files' dispatch (W1 wires wave 1's, W2 wave 2's: two lines per core/function_rows_<lane>.mojo)
    #     if fn_<lane>_route_serves(table):
    #         return fn_<lane>_route(table)
    if fn_formats_route_serves(table):
        return fn_formats_route(table)
    if fn_f9_route_serves(table):
        return fn_f9_route(table)
    if fn_p3gbdt_route_serves(table):
        return fn_p3gbdt_route(table)
    # the second batch (W2-CAPI): one compare chain per table, once per function per process (at its plan)
    if fn_f1_route_serves(table):
        return fn_f1_route(table)
    if fn_f2a_route_serves(table):
        return fn_f2a_route(table)
    if fn_f2b_route_serves(table):
        return fn_f2b_route(table)
    if fn_f3a_route_serves(table):
        return fn_f3a_route(table)
    if fn_f3b_route_serves(table):
        return fn_f3b_route(table)
    if fn_f4_route_serves(table):
        return fn_f4_route(table)
    if fn_f5_route_serves(table):
        return fn_f5_route(table)
    if fn_f6a_route_serves(table):
        return fn_f6a_route(table)
    if fn_f6b_route_serves(table):
        return fn_f6b_route(table)
    if fn_f7_route_serves(table):
        return fn_f7_route(table)
    if fn_f8_route_serves(table):
        return fn_f8_route(table)
    if fn_p3nlme_route_serves(table):
        return fn_p3nlme_route(table)
    if fn_new_signal_route_serves(table):
        return fn_new_signal_route(table)
    if fn_new_csp_route_serves(table):
        return fn_new_csp_route(table)
    if fn_new_finance_route_serves(table):
        return fn_new_finance_route(table)
    if fn_biomed_route_serves(table):
        return fn_biomed_route(table)
    # wave 1 of everything behind the C interface (lane wire-core, each lane's WIRING lines)
    if fn_nn1_route_serves(table):
        return fn_nn1_route(table)
    if fn_nn2b_route_serves(table):
        return fn_nn2b_route(table)
    if fn_lm1_route_serves(table):
        return fn_lm1_route(table)
    if fn_lm3_route_serves(table):
        return fn_lm3_route(table)
    if fn_lm2b_route_serves(table):
        return fn_lm2b_route(table)
    if fn_custom_evidence_route_serves(table):
        return fn_custom_evidence_route(table)
    if fn_verify_commands_route_serves(table):
        return fn_verify_commands_route(table)  # lane wire6 (W-VC1), after custom_evidence
    if fn_misc_b_route_serves(table):
        return fn_misc_b_route(table)
    if fn_misca_route_serves(table):
        return fn_misca_route(table)
    if fn_p1a_route_serves(table):
        return fn_p1a_route(table)
    if fn_p1b_route_serves(table):
        return fn_p1b_route(table)
    if fn_p1c_route_serves(table):
        return fn_p1c_route(table)
    # the move lanes (lane wire5-core, 2026-12-07): lane recipe-core's verify_recipe
    if fn_recipe_route_serves(table):
        return fn_recipe_route(table)
    if fn_medimage_route_serves(table):
        return fn_medimage_route(table)
    if fn_h5ad_route_serves(table):
        return fn_h5ad_route(table)
    return FunctionRoute.refused("NotImplementedError: mojolearn core: the function entry table '" + table
        + "' has no route in this library (" + member_route_column_name() + "); routed: " + FUNCTION_ROUTE_OWN_TABLES
        + ", " + FN_FORMATS_ROUTE_TABLES + ", " + FN_F9_ROUTE_TABLES + ", " + FN_P3GBDT_ROUTE_TABLES + ", "
        + FN_F1_ROUTE_TABLES + ", " + FN_F2A_ROUTE_TABLES + ", " + FN_F2B_ROUTE_TABLES + ", " + FN_F3A_ROUTE_TABLES
        + ", " + FN_F3B_ROUTE_TABLES + ", " + FN_F4_ROUTE_TABLES + ", " + FN_F5_ROUTE_TABLES + ", "
        + FN_F6A_ROUTE_TABLES + ", " + FN_F6B_ROUTE_TABLES + ", " + FN_F7_ROUTE_TABLES + ", " + FN_F8_ROUTE_TABLES
        + ", " + FN_P3NLME_ROUTE_TABLES + ", " + FN_NEW_SIGNAL_ROUTE_TABLES + ", " + FN_NEW_CSP_ROUTE_TABLES + ", "
        + FN_NEW_FINANCE_ROUTE_TABLES + ", " + FN_BIOMED_ROUTE_TABLES + ", " + FN_NN1_ROUTE_TABLES + ", "
        + FN_NN2B_ROUTE_TABLES + ", " + FN_LM1_ROUTE_TABLES + ", " + FN_LM3_ROUTE_TABLES + ", " + FN_LM2B_ROUTE_TABLES + ", " + FN_CUSTOM_EVIDENCE_ROUTE_TABLES
        + ", " + FN_MISC_B_ROUTE_TABLES
        + ", " + FN_MISCA_ROUTE_TABLES + ", " + FN_P1A_ROUTE_TABLES + ", " + FN_P1B_ROUTE_TABLES + ", "
        + FN_P1C_ROUTE_TABLES + ", " + FN_RECIPE_ROUTE_TABLES + ", " + FN_MEDIMAGE_ROUTE_TABLES + ", "
        + FN_H5AD_ROUTE_TABLES + ", " + FN_VERIFY_COMMANDS_ROUTE_TABLES)

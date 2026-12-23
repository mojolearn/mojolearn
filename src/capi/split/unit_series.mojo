# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SERIES / SIGNAL FAMILY UNIT of the split C library (lane split-build, 2026-12-08; core/split_unit.mojo; the form
of capi/split/unit_neural.mojo): ForecastX (its row depends on the kind and sets plan.kind), SeqMC, StateSpace
(p3seqss), Signal, Fft (sigspec), SignalSpatial (new_csp), ImageFeatures (patches), and the runtime / stationarity, spectral, cross-spectral and
image / medimg / signal / neuralops, special.lse and plain-array cumulative (lane w530-t20) function tables. core/member_route_resolve.mojo's and core/function_route_rows.mojo's
statements for them. Exports `mjunit_series_v1` only."""
from core.native_descriptor_abi import NativeDescriptorError
from core.member_abi import MemberPlan
from core.member_families import member_family_name
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS, SPLIT_OP_FN_ROUTE,
    split_int, split_unit_hello, split_put_text, split_put_plan, split_put_result,
    split_unit_fail, split_with_kind, split_table_at, split_not_here,
)
from core.split_unit_names import SPLIT_UNIT_SERIES
# wave 55 (lane w55-schema-tables' seam, wired by lane w55-layers): this unit's estimators' packed schema rows
# (core/member_schema_rows_series.mojo, generated), answered to SEAM_SCHEMA_ROWS once per estimator per asking binary
from core.member_schema_seam import SEAM_SCHEMA_ROWS, schema_rows_put
from core.member_schema_rows_series import schema_rows_series
# wave 55 (lane w55-fn-verify-tables' seam, wired by lane w55-layers): this unit's functions' packed layout and params
# rows (core/function_schema_rows_series.mojo, generated), answered twice per function per process (its plan's build)
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.function_schema_rows_series import function_schema_rows_series
from core.split_unit_fn import split_put_function_route
from core.split_unit import SPLIT_OP_SEAM, SEAM_SCHEMA_HOOK
from core.split_hooks_series import split_hooks_answer  # generated into the split stage by tools/ops/capi_split.py
from tsa.forecast_x_rows import forecast_x_route_serves, forecast_x_route
from seqmc.member_route_rows_p3seqss import p3seqss_route_serves, p3seqss_route
from signal.member_route_rows_sigspec import sigspec_route_serves, sigspec_route, sigspec_route_refusal
from signal.member_route_rows_new_csp import signal_spatial_route_serves, signal_spatial_route
from image.member_route_rows_patches import patches_route_serves, patches_route  # lane w742: ImageFeatures (82)
from tsa.function_rows_f9 import fn_f9_route_serves, fn_f9_route
from signal.function_rows_new_signal import fn_new_signal_route_serves, fn_new_signal_route
from signal.function_rows_new_csp import fn_new_csp_route_serves, fn_new_csp_route
from signal.function_rows_f4 import fn_f4_route_serves, fn_f4_route
from x_fft.function_rows_fft import fn_fft_route_serves, fn_fft_route  # lane untangle2-map: the FFT table, from f3b
from signal.function_rows_special import fn_special_route_serves, fn_special_route  # lane w530-t1: mojolearn.special
from signal.function_rows_special_lse import fn_special_lse_route_serves, fn_special_lse_route  # lane w530-t5
from signal.function_rows_special_elem import fn_special_elem_route_serves, fn_special_elem_route  # lane w744
from autograd.function_rows_array_cum import fn_array_cum_route_serves, fn_array_cum_route  # lane w530-t20
# the front's calls into this unit (lane split-seams-b: core/seam_ids_b.mojo), answered with the direct calls the
# single library's seam modules make
from tsa.archive_unit_series import archive_unit_series_answer


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    """One front call (core/split_unit.mojo SPLIT_OP_SEAM): the seam id, then its words and addresses; each family
    module answers its own seams (`*_answer`: True when the seam is its)."""
    var seam = split_int(pp, np, 0)
    if seam == SEAM_SCHEMA_HOOK:
        split_hooks_answer(aa, na, pp, np)  # this unit's param hooks (generated: core/split_hooks_series.mojo)
        return
    if archive_unit_series_answer(seam, aa, na, pp, np):
        return
    if seam == SEAM_SCHEMA_ROWS:  # last: once per estimator per binary, after every per-call seam
        schema_rows_put(schema_rows_series(split_int(pp, np, 1)), aa, na)
        return
    if seam == SEAM_FUNCTION_SCHEMA_ROWS:  # twice per function per process (its plan's build)
        schema_rows_put(function_schema_rows_series(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
        return
    raise split_not_here("series", "seam " + String(seam))


def _route(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    if p3seqss_route_serves(family):
        return split_with_kind(p3seqss_route(family, device, mode, vendor), kind)
    if forecast_x_route_serves(family):
        return forecast_x_route(family, kind, device, mode, vendor)  # the row depends on the kind; sets plan.kind
    if sigspec_route_serves(family):
        return split_with_kind(sigspec_route(family, device, mode, vendor), kind)
    if signal_spatial_route_serves(family):
        return split_with_kind(signal_spatial_route(family, device, mode, vendor), kind)
    if patches_route_serves(family):
        return split_with_kind(patches_route(family, device, mode, vendor), kind)
    raise split_not_here("series", "the " + member_family_name(family) + " member family")


def _function_route(table_at: Int, route_at: Int) raises:
    var table = split_table_at(table_at)
    if fn_f9_route_serves(table[]):
        split_put_function_route(route_at, fn_f9_route(table[]))
    elif fn_f4_route_serves(table[]):
        split_put_function_route(route_at, fn_f4_route(table[]))
    elif fn_new_signal_route_serves(table[]):
        split_put_function_route(route_at, fn_new_signal_route(table[]))
    elif fn_new_csp_route_serves(table[]):
        split_put_function_route(route_at, fn_new_csp_route(table[]))
    elif fn_special_lse_route_serves(table[]):
        split_put_function_route(route_at, fn_special_lse_route(table[]))
    elif fn_special_elem_route_serves(table[]):
        split_put_function_route(route_at, fn_special_elem_route(table[]))
    elif fn_array_cum_route_serves(table[]):
        split_put_function_route(route_at, fn_array_cum_route(table[]))
    elif fn_fft_route_serves(table[]):
        split_put_function_route(route_at, fn_fft_route(table[]))
    elif fn_special_route_serves(table[]):
        split_put_function_route(route_at, fn_special_route(table[]))
    else:
        raise split_not_here("series", "the function entry table '" + table[] + "'")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # audit2-seams (2026-12-09): first of the operations (was last of eight)
        _seam(aa, na, pp, np)
        return
    if operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_SERIES, aa, na)
    elif operation == SPLIT_OP_REFUSAL:
        var family = split_int(pp, np, 0)
        var text = String("")
        if sigspec_route_serves(family):
            text = sigspec_route_refusal(family, split_int(pp, np, 2), split_int(pp, np, 3), split_int(pp, np, 4))
        split_put_text(split_int(aa, na, 0), text^)
    elif operation == SPLIT_OP_ROUTE:
        split_put_plan(split_int(aa, na, 0), _route(split_int(pp, np, 0), split_int(pp, np, 1),
            split_int(pp, np, 2), split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_NEW_KIND:
        split_put_result(result, -1)
    elif operation == SPLIT_OP_WORDS:
        pass
    elif operation == SPLIT_OP_FN_ROUTE:
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
    else:
        raise split_not_here("series", "operation " + String(operation))


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_series import SERIES_GUARDS_OK
from core.experiment_guards_base import BASE_GUARDS_OK  # signal, fft, image, neuralops tables


@export
def mjunit_series_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                     context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert SERIES_GUARDS_OK, "invalid integrated experiment configuration (series guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)

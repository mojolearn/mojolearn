# SPDX-License-Identifier: Apache-2.0
"""THE SERIES / SIGNAL FAMILY UNIT of the split C library (lane split-build, 2026-12-08; core/split_unit.mojo; the form
of capi/split/unit_neural.mojo): ForecastX (its row depends on the kind and sets plan.kind), SeqMC, StateSpace
(p3seqss), Signal, Fft (sigspec), SignalSpatial (new_csp), and the runtime / stationarity, spectral, cross-spectral and
image / medimg / signal / neuralops function tables. core/member_route_resolve.mojo's and core/function_route_rows.mojo's
statements for them. Exports `mjunit_series_v1` only."""
from core.native_descriptor_abi import NativeDescriptorError
from core.member_abi import MemberPlan
from core.member_families import member_family_name
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS, SPLIT_OP_FN_ROUTE,
    split_int, split_unit_hello, split_put_text, split_put_plan, split_put_function_route, split_put_result,
    split_unit_fail, split_with_kind, split_table_at, split_not_here,
)
from core.split_unit_map import SPLIT_UNIT_SERIES
from core.split_unit import SPLIT_OP_SEAM, SEAM_SCHEMA_HOOK
from core.split_hooks_series import split_hooks_answer  # generated into the split stage by tools/ops/capi_split.py
from tsa.forecast_x_rows import forecast_x_route_serves, forecast_x_route
from core.member_route_rows_p3seqss import p3seqss_route_serves, p3seqss_route
from core.member_route_rows_sigspec import sigspec_route_serves, sigspec_route, sigspec_route_refusal
from core.member_route_rows_new_csp import signal_spatial_route_serves, signal_spatial_route
from core.function_rows_f9 import fn_f9_route_serves, fn_f9_route
from core.function_rows_new_signal import fn_new_signal_route_serves, fn_new_signal_route
from core.function_rows_new_csp import fn_new_csp_route_serves, fn_new_csp_route
from core.function_rows_f4 import fn_f4_route_serves, fn_f4_route
# the front's calls into this unit (lane split-seams-b: core/seam_ids_b.mojo), answered with the direct calls the
# single library's seam modules make
from core.seam_ids_b import SEAM_ARCHIVE_SAVE, SEAM_ARCHIVE_LOAD
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_write import NativeArchiveMember
from core.member_schema_state import MemberSchemaRecord
from core.archive_member_common import ArchiveLoad
from core.archive_unit_series import archive_save_unit_series, archive_load_unit_series


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    """One front call (core/split_unit.mojo SPLIT_OP_SEAM): the seam id, then its words and addresses."""
    var seam = split_int(pp, np, 0)
    if seam == SEAM_SCHEMA_HOOK:
        split_hooks_answer(aa, na, pp, np)  # this unit's param hooks (generated: core/split_hooks_series.mojo)
    elif seam == SEAM_ARCHIVE_SAVE:
        var plan = MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        var record = MutPointer[MemberSchemaRecord, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
        MutPointer[List[NativeArchiveMember], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 2))[] = (
            archive_save_unit_series(plan[], record[], split_int(pp, np, 1)))
    elif seam == SEAM_ARCHIVE_LOAD:
        var members = MutPointer[List[NativeArchiveDecoded], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        var tag = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
        var saved = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 2))
        MutPointer[ArchiveLoad, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 3))[] = (
            archive_load_unit_series(members[], tag[], saved[], split_int(pp, np, 1)))
    else:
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
    else:
        raise split_not_here("series", "the function entry table '" + table[] + "'")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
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
    elif operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np)
    else:
        raise split_not_here("series", "operation " + String(operation))


@export
def mjunit_series_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                     context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)

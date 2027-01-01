# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROUTE OF AUTOARIMA (FORECAST_X kind 7; lane P3-N-AUTOARIMA, 2026-12-06) on this library's column and mode, for
the C library and the Mojo API. tsa/forecast_x_rows.mojo `forecast_x_route` (lane P3-N-FCST's file) calls
`autoarima_plan` for kind 7 after its request rule (device, vendor, mode refusals in core/member_route_rule.mojo's
words): RESULT "WIRING LINES" gives the two lines. The plan's member is tsa/autoarima_member.mojo `autoarima_member_v2`
and its route carries the two operations entries the body calls (tsa/auto_arima_search.mojo), named DIRECTLY,
compiled into the library (the same functions the Python images publish for the same estimator):

                 CPU column (-D MOJOLEARN_COLUMN_CPU)            GPU column (one vendor, one mode)
  entry          arima_ops_host_v1 (arima/arima_ops_host.mojo)   arima_ops_device_v1 (arima/arima_ops_device.mojo)
  flags          the entry's own ARIMA_OP_FLAGS answer (one metadata call, as core/member_route_rows_fam2g.mojo's ARIMA
                 row: host ARIMA_HAS_FIT; device FIT | RESIDENT | SEARCH | IC)
  second         tsa_hw_ops_host_v1 (tsa/tsa_ops_host.mojo)      tsa_hw_ops_device_v1 (tsa/tsa_ops_device.mojo)
                 (TSA_OP_SELECT_D: the KPSS choice of d, the stationarity entry the Python door's
                 `tsa_function_route` resolves for the AutoARIMA's column)

The ARIMA models the body makes run on this same route (the ARIMA member reads `entry` and `flags`), as the Python
door's per-group models carry their AutoARIMA's route. A GPU column's names are compiled only in a GPU build.

Cost: resolution is a metadata operation ONCE PER STATE at its construction (one ARIMA_OP_FLAGS call). No state of
its own. Serial by nature.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef, entry_ref_word, entry_ref_call
from core.abi.abi_core import MemberPlan, MemberRef
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE
from core.member_route_rows import member_route_row_device
from arima.arima_entry_table import ARIMA_OP_FLAGS, ARIMA_OPERATION_COUNT
from tsa.tsa_entry_table import TSA_OPERATION_COUNT
from arima.arima_ops_host import arima_ops_host_v1
from arima.arima_ops_device import arima_ops_device_v1
from tsa.tsa_ops_host import tsa_hw_ops_host_v1
from tsa.tsa_ops_device import tsa_hw_ops_device_v1
from tsa.autoarima_member import autoarima_member_v2, AUTOARIMA_KIND
from autograd.seam_nnrt_entries import nnrt_entry_xseq_glue
from core.xseq_entry_table import XS_OP_COUNT


def _arima_flags(entry: EntryRef) raises -> Int:
    """The ARIMA_HAS_* bits the operations entry answers (one call with empty spans: no allocation)."""
    return entry_ref_call(entry, ARIMA_OP_FLAGS, List[Int](), List[Int](), List[Float64]())


def autoarima_plan(family: Int) raises -> MemberPlan:
    """The plan of an AutoARIMA member (FORECAST_X kind 7) on this library's column (module note): `plan.family`,
    `plan.kind`, `plan.member` (capabilities 0) and `plan.route`; the caller (`forecast_x_route`) has applied the
    request rule. params, devices, scope and pins are the caller's."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var plan = MemberPlan()
    plan.family = family
    plan.kind = AUTOARIMA_KIND
    var route = DeviceRoute(member_route_row_device(v))
    route.mode = m
    route.vendor = v
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var ops = EntryRef(arima_ops_host_v1, entry_ref_word(m, v, ARIMA_OPERATION_COUNT))
        route.entry = ops
        route.flags = _arima_flags(ops)
        route.second = EntryRef(tsa_hw_ops_host_v1, entry_ref_word(m, v, TSA_OPERATION_COUNT))
    else:
        var ops = EntryRef(arima_ops_device_v1, entry_ref_word(m, v, ARIMA_OPERATION_COUNT))
        route.entry = ops
        route.flags = _arima_flags(ops)
        route.second = EntryRef(tsa_hw_ops_device_v1, entry_ref_word(m, v, TSA_OPERATION_COUNT))
    route.has_second = True
    # the x_sequence glue entry of the column: the prediction intervals (XS_ARIMA_INTERVAL)
    route.third = EntryRef(nnrt_entry_xseq_glue(), entry_ref_word(m, v, XS_OP_COUNT))
    route.has_third = True
    plan.member = MemberRef(EntryRef(autoarima_member_v2, 0), 0)
    plan.route = route
    return plan^

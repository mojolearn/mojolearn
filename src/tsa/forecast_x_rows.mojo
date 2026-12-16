# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROUTE OF THE FORECAST_X FAMILY (58; lane P3-N-FCST, C_LIBRARY_PASS3_SPEC.md 5.1 and row N-FCST of 7.1) on this
library's column (host or one GPU vendor) and mode, for the C library and the Mojo API. The wiring lane adds, in
core/member_route_resolve.mojo (its import and `_member_route_rows` / `member_route_serves`):

    from tsa.forecast_x_rows import forecast_x_route_serves, forecast_x_route
    ...
    if forecast_x_route_serves(family):
        return forecast_x_route(family, kind, device, mode, vendor)

`forecast_x_route` has `member_route`'s meaning with the KIND (the route depends on it, as the Density / XCluster
rows of core/member_route_rows_fam2d.mojo): the request rule of core/member_route_rule.mojo (device, vendor, mode
refusals in its words), then the filled `MemberPlan` (sequence/forecast_x_member.mojo's entry, capabilities 0, its
`DeviceRoute`, the kind). The entries are named DIRECTLY, compiled into the library (never through a table a Python
image publishes); they are the functions the Python images publish for the same estimators:

  kind                          CPU column (-D MOJOLEARN_COLUMN_CPU)        GPU column (one vendor, one mode)
  0-2 Croston, 3 GARCH,         entry: x_sequence_glue_host_v1              entry: x_sequence_glue_device_v1
  4 VAR, 5 STL                  (sequence/xseq_glue_host.mojo)              (sequence/xseq_glue_device.mojo)
                                word entry_ref_word(mode, vendor, XS_OP_COUNT), as core/member_route_rows_fam2g.mojo's
                                theta / ETS row
  6 ExponentialSmoothing        entry: tsa_hw_ops_host_v1                   entry: tsa_hw_ops_device_v1
                                (tsa/tsa_ops_host.mojo)                     (tsa/tsa_ops_device.mojo)
                                flags: the entry's own TSA_OP_FLAGS answer (TSA_HAS_FIT, TSA_HAS_RESIDENT: one
                                metadata call, as core/tsa_hw_run.mojo `tsa_hw_route_resolve` reads them)

A question that names no kind (MEMBER_ROUTE_KIND_ANY -2 / _NONE -1: the route check, the family's union
capabilities, a state from raw NEW words) gets the glue row: every kind answers the same capability word
(sequence/forecast_x_member.mojo `_capabilities`; kind 8 ProphetForecaster has its own member, which also answers MEMBER_X_AS_GIVEN; kind 7 AutoARIMA its own plan, tsa/autoarima_rows.mojo); a raw state of kind 6 made with no kind is refused by its FIT
("the forecast binding has no holtwinters_fit", the glue entry answers no TSA flags: route.flags 0).

FAST: one library per mode; the fast library compiles the same entries in fast mode (bindings/merged_groups.json
"fast": _mojolearn_x_sequence, _mojolearn_tsa); an identical library answers `fast` with its identical kernels
(core/member_route_rule.mojo). Nothing is refused per mode. A GPU column's names are compiled only in a GPU build
(`comptime if not MEMBER_ROUTE_COLUMN_HOST`), as the other rows files. The device entries upload the caller's host
buffers themselves, once per call, on their process-lifetime contexts: no host step inside a GPU fit or predict.

Cost: resolution is a metadata operation ONCE PER STATE at its construction (compile-time names, a few word writes;
kind 6 one indirect metadata call). No state of its own. Serial by nature.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef, entry_ref_word, entry_ref_call
from core.member_abi import MemberPlan, MemberRef
from core.member_families import MEMBER_FAMILY_FORECAST_X, member_family_name
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE,
    member_route_device_refusal, member_route_mode_refusal, member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
# lane seams (2026-12-10): the ForecastX members are the series family's (moved from sequence/; rule b)
from tsa.forecast_x_member import forecast_x_member_v2, FX_KIND_HW
# AutoARIMA (kind 7): its own member entry and route (lane P3-N-AUTOARIMA)
from tsa.autoarima_rows import autoarima_plan
from tsa.autoarima_member import AUTOARIMA_KIND
from tsa.prophet_member_form import prophet_member_v2, FX_KIND_PROPHET
# the x_sequence glue entries (Croston, GARCH, VAR, STL): the neural stack's table of the column, through its seam
# (sub-lane split-stack-nn: autograd/seam_nnrt_entries.mojo; once per route, the same pointer in the single library)
from autograd.seam_nnrt_entries import nnrt_entry_xseq_glue
from core.xseq_entry_table import XS_OP_COUNT
# the Holt-Winters operations entries (ExponentialSmoothing)
from tsa.tsa_ops_host import tsa_hw_ops_host_v1
from tsa.tsa_ops_device import tsa_hw_ops_device_v1
from tsa.tsa_entry_table import TSA_OP_FLAGS, TSA_OPERATION_COUNT

#: The family this file routes (on either column), for the refusal's words.
comptime FORECAST_X_ROUTE_FAMILIES = "ForecastX (58)"


@always_inline
def forecast_x_route_row(mode: Int, vendor: Int, entry: EntryRef, flags: Int) -> DeviceRoute:
    """The FORECAST_X member route (sequence/forecast_x_member.mojo reads `entry` and, for kind 6, the TSA_HAS_* bits
    in `flags`)."""
    var route = DeviceRoute(member_route_row_device(vendor))
    route.mode = mode
    route.vendor = vendor
    route.entry = entry
    route.flags = flags
    return route^


def forecast_x_route_serves(family: Int) -> Bool:
    """Whether this file routes `family` (FORECAST_X, on either column)."""
    return family == MEMBER_FAMILY_FORECAST_X


def _tsa_flags(entry: EntryRef) raises -> Int:
    """The TSA_HAS_* bits the Holt-Winters operations entry answers (one call with empty spans: no allocation)."""
    return entry_ref_call(entry, TSA_OP_FLAGS, List[Int](), List[Int](), List[Float64]())


def forecast_x_route(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a FORECAST_X member of `kind` on this library's column (module note): `plan.family`, `plan.kind`
    (when named), `plan.member` (capabilities 0) and `plan.route`; params, devices, scope and pins are the caller's.
    A request this library cannot serve raises core/member_route_rule.mojo's words (device, then vendor, then mode,
    as `member_route_refusal`)."""
    if not forecast_x_route_serves(family):
        raise Error("NotImplementedError: mojolearn core: the " + member_family_name(family) + " member family ("
            + String(family) + ") is not " + FORECAST_X_ROUTE_FAMILIES)
    var refusal = member_route_device_refusal(device)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    refusal = member_route_vendor_refusal(vendor)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    refusal = member_route_mode_refusal(mode)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    if kind == AUTOARIMA_KIND:
        return autoarima_plan(family)  # the ARIMA + stationarity entries, tsa/autoarima_member.mojo (lane P3-N-AUTOARIMA)
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var plan = MemberPlan()
    plan.family = family
    if kind >= 0:
        plan.kind = kind
    var route = DeviceRoute(member_route_row_device(v))
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if kind == FX_KIND_HW:
            var ops = EntryRef(tsa_hw_ops_host_v1, entry_ref_word(m, v, TSA_OPERATION_COUNT))
            route = forecast_x_route_row(m, v, ops, _tsa_flags(ops))
        else:
            route = forecast_x_route_row(m, v, EntryRef(nnrt_entry_xseq_glue(), entry_ref_word(m, v, XS_OP_COUNT)), 0)
    else:
        if kind == FX_KIND_HW:
            var ops = EntryRef(tsa_hw_ops_device_v1, entry_ref_word(m, v, TSA_OPERATION_COUNT))
            route = forecast_x_route_row(m, v, ops, _tsa_flags(ops))
        else:
            route = forecast_x_route_row(m, v,
                EntryRef(nnrt_entry_xseq_glue(), entry_ref_word(m, v, XS_OP_COUNT)), 0)
    if kind == FX_KIND_PROPHET:
        # ProphetForecaster's own member (lane P3-N-PROPHET), over the glue entry its Python door names
        plan.member = MemberRef(EntryRef(prophet_member_v2, 0), 0)
    else:
        plan.member = MemberRef(EntryRef(forecast_x_member_v2, 0), 0)
    plan.route = route
    return plan^

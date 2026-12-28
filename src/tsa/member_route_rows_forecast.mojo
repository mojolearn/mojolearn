# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROUTE OF THE FORECAST FAMILY (37, ARIMA) on this library's column (host or one GPU vendor) and mode, for the C
library and the Mojo API (lane layer-seq, 2026-12-10: moved here unchanged from sequence/member_route_rows_fam2g.mojo,
lane fam2-g 2026-12-06, so the route row sits with the series code it names: the ARIMA operations entries and the
Forecast member; the nnmodels unit still holds the family, tools/ops/capi_units.json, and its root imports this file
as its own rows file). Wired into core/member_route_resolve.mojo `member_route`:

    if forecast_route_serves(family):
        return forecast_route(family, device, mode, vendor)

`forecast_route` has exactly `member_route`'s signature and meaning: the request rule of core/member_route_rule.mojo
(device, vendor, mode refusals in its words), then the filled `MemberPlan` (the member entry, capabilities 0, and its
`DeviceRoute`). The entries are named DIRECTLY, compiled into the library:

  family        CPU column (-D MOJOLEARN_COLUMN_CPU)          GPU column (one vendor, one mode)
  FORECAST      entry: arima_ops_host_v1                      entry: arima_ops_device_v1
                (arima/arima_ops_host.mojo)                   (arima/arima_ops_device.mojo)
                flags: the entry's own ARIMA_OP_FLAGS answer (one metadata call, as core/arima_run.mojo
                `arima_route_resolve`: host ARIMA_HAS_FIT; device FIT | RESIDENT | SEARCH | IC)
                third: the column's x_sequence glue entry (autograd/seam_nnrt_entries.mojo)

The entry carries `entry_ref_word(mode, vendor, count)`, the word the published tables give. FAST: one library per
mode; ARIMA's fast relaxations are compile-time inside its kernels; nothing is refused per mode. A GPU column's names
are compiled only in a GPU build (`comptime if not MEMBER_ROUTE_COLUMN_HOST`).

Cost: resolution is a metadata operation per public C call (compile-time names, a few word writes, one indirect
metadata call for the flags, as KMeans' capability word). No state of its own. Serial by nature.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef, entry_ref_word, entry_ref_call
from core.member_abi import MemberPlan, MemberRef
from core.member_families import MEMBER_FAMILY_FORECAST, member_family_name
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE,
    member_route_device_refusal, member_route_mode_refusal, member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
# the member
from tsa.forecast_member import forecast_member_v2
# ARIMA's operations entries
from arima.arima_ops_host import arima_ops_host_v1
from arima.arima_ops_device import arima_ops_device_v1
from arima.arima_entry_table import ARIMA_OP_FLAGS, ARIMA_OPERATION_COUNT
# the x_sequence glue entry of the column: the prediction intervals (XS_ARIMA_INTERVAL)
from autograd.seam_nnrt_entries import nnrt_entry_xseq_glue
from core.xseq_entry_table import XS_OP_COUNT


#: The family this file routes (on either column), for the refusal's words.
comptime FORECAST_ROUTE_FAMILIES = "Forecast (37)"


@always_inline
def forecast_route_row(mode: Int, vendor: Int, entry: EntryRef, flags: Int, glue: EntryRef) -> DeviceRoute:
    """The ARIMA member route (tsa/forecast_member.mojo reads `entry` and its ARIMA_HAS_* bits in `flags`, which the
    caller read once from the entry: core/arima_run.mojo `arima_route_resolve`'s words; `third`, the x_sequence glue
    entry, for its prediction intervals, as AutoARIMA's route: tsa/autoarima_rows.mojo)."""
    var route = DeviceRoute(member_route_row_device(vendor))
    route.mode = mode
    route.vendor = vendor
    route.entry = entry
    route.flags = flags
    route.third = glue
    route.has_third = True
    return route^


def forecast_route_serves(family: Int) -> Bool:
    """Whether this file routes `family` (Forecast, on either column)."""
    return family == MEMBER_FAMILY_FORECAST


def _arima_flags(entry: EntryRef) raises -> Int:
    """The ARIMA_HAS_* bits the operations entry answers (one call with empty spans: no allocation)."""
    return entry_ref_call(entry, ARIMA_OP_FLAGS, List[Int](), List[Int](), List[Float64]())


def forecast_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a Forecast member on this library's column (`member_route`'s meaning): `plan.family`,
    `plan.member` (capabilities 0) and `plan.route`; params, devices, scope and pins are the caller's. A request
    this library cannot serve raises core/member_route_rule.mojo's words (device, then vendor, then mode, as
    `member_route_refusal`)."""
    if not forecast_route_serves(family):
        raise Error("NotImplementedError: mojolearn core: the " + member_family_name(family) + " member family ("
            + String(family) + ") is not one of " + FORECAST_ROUTE_FAMILIES)
    var refusal = member_route_device_refusal(device)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    refusal = member_route_vendor_refusal(vendor)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    refusal = member_route_mode_refusal(mode)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var plan = MemberPlan()
    plan.family = family
    var route = DeviceRoute(member_route_row_device(v))
    var glue = EntryRef(nnrt_entry_xseq_glue(), entry_ref_word(m, v, XS_OP_COUNT))
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var entry = EntryRef(arima_ops_host_v1, entry_ref_word(m, v, ARIMA_OPERATION_COUNT))
        route = forecast_route_row(m, v, entry, _arima_flags(entry), glue)
    else:
        var entry = EntryRef(arima_ops_device_v1, entry_ref_word(m, v, ARIMA_OPERATION_COUNT))
        route = forecast_route_row(m, v, entry, _arima_flags(entry), glue)
    plan.member = MemberRef(EntryRef(forecast_member_v2, 0), 0)
    plan.route = route
    return plan^

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROUTE OF THE GEOSTAT FAMILY IN CORE (lane N-GEO, pass 3 wave 1, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md
5.1, 7.1 row N-GEO; family 51 GEOSTAT): for (family, device, numeric mode, vendor), the filled `MemberPlan` a GEOSTAT
member call needs, with NO Python and NO image loaded by Python, on this library's column, or a refusal in words.

The resolver core/member_route_resolve.mojo `member_route` calls `p3geo_route` for the family `p3geo_route_serves`
answers (the wiring lane's dispatch lines: ~/mojolearn-evidence/briefs-20261206/p3-n-geo-RESULT.md "WIRING LINES");
the request rule (device, vendor, mode) is core/member_route_rule.mojo's, the three refusals in
`member_route_refusal`'s order.

  family                CPU column                                     GPU column (one vendor, one mode)
  GEOSTAT 51            no entry: the member runs each request on      entry geostat_native_v1 (geostat/native_entry.mojo,
                        the host cores with geostat/run.mojo           the GPU image's typed table `x_geostat_native_api_v1`
                        `run_host`, the function the Python door's     the Python door connects: bindings/geostat_door.mojo
                        host column calls (bindings/geostat_door.mojo  :112-115), operation GEOSTAT_OP_DEVICE_RUN, the
                        :102-111); `route.device` DEVICE_CPU tells     words geostat/device.mojo `run_device` reads
                        the member (geostat/geostat_member.mojo `_run`)

THE GPU PATH: the device entry uploads the request's host buffers itself and runs every step of a fit, an
evaluation or an execute on the device (geostat/run.mojo module note: "Nothing runs on the host between device
steps"), as under the Python door; the member adds no host step and is never routed to the CPU entry on a GPU column.
Every GPU column has the kernels (bindings/_mojolearn_geostat.mojo is a GPU binding of every vendor, groups
`_mojolearn_native_geostat` in both sets of bindings/merged_groups.json and the darwin_metal1 list for the Apple
GPU), so no column refuses the family.

`fast`: the fast library compiles the same entry in fast mode (geostat/native_entry.mojo names the
`MojolearnGeostatDeviceNativeAPIFastV1` slot under GLOBAL_NUMERIC_MODE 0; the host column's `run_host` reads the
same numerics module); an identical library answers `fast` with its identical kernels (core/member_route_rule.mojo).
Whether the family's fast kernels relax anything of their own was not established by reading (C_LIBRARY_PASS3_SPEC.md
5.1: "the rule for the answer is capi/mojolearn_core.h:75-79").

Cost: resolution is a metadata operation (a few word writes), serial by nature, once per state at its construction;
nothing here runs per call, per fit or per row.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_abi import MemberPlan, MemberRef
from core.member_families import MEMBER_FAMILY_GEOSTAT, member_family_name
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE,
    member_route_device_refusal, member_route_mode_refusal, member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
from geostat.geostat_member import geostat_member_v2
from geostat.native_abi import GEOSTAT_NATIVE_COUNT
from geostat.native_entry import geostat_native_v1

#: The family this file routes, for the resolver's refusal words (core/member_route_resolve.mojo
#: MEMBER_ROUTE_FAMILIES: the wiring lane appends this text there).
comptime P3GEO_ROUTE_FAMILIES = "Geostat (51)"


def p3geo_route_serves(family: Int) -> Bool:
    """Whether this file routes `family` (GEOSTAT)."""
    return family == MEMBER_FAMILY_GEOSTAT


def p3geo_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a GEOSTAT member on this library's column (`member_route`'s meaning): `plan.family`,
    `plan.member` (capabilities 0) and `plan.route` (the device entry on a GPU column, none on the CPU column, the
    library's mode and vendor words); params, devices, scope and pins are the caller's. A request this library cannot
    serve raises core/member_route_rule.mojo's words (device, then vendor, then mode). Once per state."""
    if not p3geo_route_serves(family):
        raise Error("NotImplementedError: mojolearn core: the " + member_family_name(family) + " member family ("
            + String(family) + ") is not one of " + P3GEO_ROUTE_FAMILIES)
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
    route.mode = m
    route.vendor = v
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        # the GPU image's typed table entry (geostat/native_entry.mojo); named only in a GPU build, as the resolver
        # guards its own device entries (a host build would elaborate the device kernels)
        route.entry = EntryRef(geostat_native_v1, entry_ref_word(m, v, GEOSTAT_NATIVE_COUNT))
    plan.member = MemberRef(EntryRef(geostat_member_v2, 0), 0)
    plan.route = route
    return plan^

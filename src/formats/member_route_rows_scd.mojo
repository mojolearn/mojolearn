# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SINGLE_CELL_DATA ROUTE ROW (lane w630, task L7, 2026-12-23): the member family SINGLE_CELL_DATA (80: the native
AnnData-compatible container, formats/single_cell_data.mojo) on this library's column and numeric mode, the form of
tokenizer/member_route_rows_textfeat.mojo (core/member_route_resolve.mojo `member_route`'s signature and meaning):

  scd_route_serves(family) -> Bool                       SINGLE_CELL_DATA (80)
  scd_route_refusal(family, device, mode, vendor)        the request rule's refusal in words, or ""
  scd_route(family, device, mode, vendor) -> MemberPlan  `plan.member` formats/single_cell_data.mojo `scd_member_v1`,
                                                         `plan.route` the library's mode and vendor

The member reads no slot of the route: a container holds host buffers and does no arithmetic, so every column and
both modes answer with the one entry (the one mode rule of core/member_route_rule.mojo). Held by the formats unit of
the split library (tools/ops/capi_units.json), beside the .h5ad reader whose answer it is.

Cost: a metadata operation, no call, no lookup, no allocation but the plan's own; once per state's construction.
Serial by nature."""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef
from core.abi.abi_core import MemberPlan, MemberRef
from core.member_route_rule import (
    MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE, member_route_device_refusal, member_route_mode_refusal,
    member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
from formats.single_cell_data import scd_member_v1, SCD_FAMILY

#: The families these rows route, for the resolver's MEMBER_ROUTE_FAMILIES words.
#: (a literal: the tools read each rows file's *_ROUTE_FAMILIES words as one line; the name is the leaf's
#: MEMBER_FAMILY_SINGLE_CELL_DATA_NAME)
comptime SCD_ROUTE_FAMILIES = "SingleCellData (80)"


def scd_route_serves(family: Int) -> Bool:
    """Whether `scd_route` routes `family` (on either column): SINGLE_CELL_DATA."""
    return family == SCD_FAMILY


def scd_route_refusal(family: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The refusal text of a request this row cannot route, or "" when it can, in the resolver's order (family, device,
    vendor, mode) and words."""
    # (audit lane w630a: no bound of the family record here, MEMBER_FAMILY_COUNT before lane w622 and
    # MEMBER_FAMILIES_LIMIT after it: the resolver and the formats unit ask `scd_route_serves` first, so a family this
    # row is asked about is 80 or refused below; the file imports no word of the record and merges with w622 unchanged)
    if family < 0:
        return "ValueError: mojolearn core: unknown member family " + String(family)
    if not scd_route_serves(family):
        return ("NotImplementedError: mojolearn core: member family " + String(family)
            + " is not one of the families these rows route (" + SCD_ROUTE_FAMILIES + ")")
    var refusal = member_route_device_refusal(device)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_vendor_refusal(vendor)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_mode_refusal(mode)
    if refusal.byte_length() > 0:
        return refusal^
    return String("")


def scd_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a SINGLE_CELL_DATA member on this library's column; raises `scd_route_refusal`'s words otherwise."""
    var refusal = scd_route_refusal(family, device, mode, vendor)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var plan = MemberPlan()
    plan.family = family
    var route = DeviceRoute(member_route_row_device(v))
    route.mode = m
    route.vendor = v
    plan.route = route
    plan.member = MemberRef(EntryRef(scd_member_v1, 0), 0)
    return plan^

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROUTE ROW OF LANE nn-scvi (2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 8 row 69): the member family NN_SCVI
(69: SCVI) on this library's column and mode, with NO Python and no table a Python image publishes. The signature and
meaning of core/member_route_resolve.mojo `member_route` (as core/member_route_rows_nn2a.mojo; the wiring lane adds the
dispatch lines, RESULT "WIRING"):

  nnscvi_route_serves(family) -> Bool                       NN_SCVI (69)
  nnscvi_route_refusal(family, device, mode, vendor)        the request rule's refusal in words, or ""
  nnscvi_route(family, device, mode, vendor) -> MemberPlan  `plan.member` autograd/scvi_member.mojo `scvi_member_v2`

The member reads no entry of the route: it runs autograd/scvi_model.mojo on this column's executor itself, chosen at
compile time (HostExec on the CPU library, DeviceExec on a GPU library; autograd/scvi_member.mojo THE COLUMN), as the
Python images' `scvi_call` entries do (bindings/_mojolearn_x_sequence{,_host}.mojo). Both modes: an identical library
answers `fast` with its identical kernels (core/member_route_rule.mojo).

Cost: a metadata operation, once per state's construction. Serial by nature.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef
from core.abi.abi_core import MemberPlan, MemberRef
from core.member_families import MEMBER_FAMILIES_LIMIT, MEMBER_FAMILY_NN_SCVI
from core.member_route_rule import (
    MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE, member_route_device_refusal, member_route_mode_refusal,
    member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
# lane wire-core2: no import of autograd/scvi_member.mojo (it reaches the host door through autograd/scvi_archive.mojo
# -> core/archive_member_common.mojo: a module cycle through the resolver); its entry is read from the late-bound leaf
from core.member_late_entry import member_late_entry

#: NN_SCVI (docs/plans/WIRE_WAVE1_CONTRACT.md A1: 69), core/member_families.mojo's constant (WIRING 1, lane wire-core2)
comptime NNSCVI_FAMILY = MEMBER_FAMILY_NN_SCVI
comptime NNSCVI_ROUTE_FAMILIES = "NnScvi (69)"


def nnscvi_route_serves(family: Int) -> Bool:
    """Whether this file routes `family`."""
    return family == NNSCVI_FAMILY


def nnscvi_route_refusal(family: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The refusal text of a request this row cannot route, or "" when it can, in the resolver's order (family,
    device, vendor, mode) and words."""
    if family < 0 or family >= MEMBER_FAMILIES_LIMIT:
        return "ValueError: mojolearn core: unknown member family " + String(family)
    if not nnscvi_route_serves(family):
        return ("NotImplementedError: mojolearn core: member family " + String(family)
            + " is not one of the families these rows route (" + NNSCVI_ROUTE_FAMILIES + ")")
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


def nnscvi_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of an SCVI member on this library's column (`member_route`'s meaning)."""
    var refusal = nnscvi_route_refusal(family, device, mode, vendor)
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
    # late-bound (core/member_late_entry.mojo; published by core/member_state_ops.mojo and core/archive_member_entry.mojo)
    plan.member = MemberRef(EntryRef(member_late_entry(NNSCVI_FAMILY, String("NnScvi")), 0), 0)
    return plan^

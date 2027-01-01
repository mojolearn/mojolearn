# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROUTE OF THE NN_BLOCK FAMILY (65; lane NN3, pass 3 wave 2, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 8, 14
row NN3): Mamba1Block, Mamba2Block, Mamba3Block, TransformerBlock, their decode sessions and state records on this
library's column (host or one GPU vendor) and mode, for the C library and the Mojo API. The wiring lane adds the
entry points to core/member_route_resolve.mojo `member_route` (and `member_route_serves`, MEMBER_ROUTE_FAMILIES):

    if nn3_route_serves(family):
        return _with_kind(nn3_route(family, device, mode, vendor), kind)

`nn3_route` has exactly `member_route`'s signature and meaning: the request rule of core/member_route_rule.mojo
(device, vendor, mode refusals in its words), then the filled `MemberPlan` (the family's member entry
`nn_block_member_v2`, capabilities 0, and its `DeviceRoute`). The member names the entries it calls itself, for this
library's column, at compile time (mamba/nn_block_member.mojo module note: a block call reaches two or three images'
entries, more than one `route.entry` word holds); `route.entry` carries the column's Mamba state entry, the one a
block's carried-state call reaches first, so a reader of the plan sees which image serves the family:

  CPU column (-D MOJOLEARN_COLUMN_CPU)                       GPU column (one vendor, one mode)
  mamba/host/native_block_dispatch.mojo mamba_host_state_v1  mamba/native_state_dispatch.mojo mamba_state_v1

FAST: one library per mode; a fast library compiles the same member over the fast images' entries (their SharedSlot
names carry the mode); an identical library answers `fast` with its identical kernels (core/member_route_rule.mojo).
Nothing is refused per mode. A GPU column's names are compiled only in a GPU build (`comptime if not
MEMBER_ROUTE_COLUMN_HOST`), as core/member_route_resolve.mojo does. No host step inside a GPU call: the device entries
upload the request's host buffers themselves, once per call.

Cost: resolution is a metadata operation per construction (compile-time names, a few word writes). No state of its
own. Serial by nature.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef
from core.abi.abi_core import MemberPlan, MemberRef
from core.member_families import MEMBER_FAMILY_NN_BLOCK, member_family_name
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE,
    member_route_device_refusal, member_route_mode_refusal, member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
from mamba.nn_block_member import nn_block_member_v2
# the column's Mamba state table through the nn stack's seam (sub-lane split-stack-nn: once per route; the same pointer
# in the single library)
from autograd.seam_nnrt_entries import nnrt_entry_mamba_state

#: The family this file routes (on either column), for the refusal's words.
comptime NN3_ROUTE_FAMILIES = "NN_BLOCK (65)"


def nn3_route_serves(family: Int) -> Bool:
    """Whether this file routes `family` (on either column)."""
    return family == MEMBER_FAMILY_NN_BLOCK


def nn3_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of an NN_BLOCK member on this library's column (`member_route`'s meaning): `plan.family`,
    `plan.member` (capabilities 0) and `plan.route`; params, devices, scope and pins are the caller's. A request this
    library cannot serve raises core/member_route_rule.mojo's words (device, then vendor, then mode, as
    `member_route_refusal`)."""
    if not nn3_route_serves(family):
        raise Error("NotImplementedError: mojolearn core: the " + member_family_name(family) + " member family ("
            + String(family) + ") is not one of " + NN3_ROUTE_FAMILIES)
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
    route.entry = EntryRef(nnrt_entry_mamba_state(), 0)  # the column's table (chosen inside the getter)
    plan.member = MemberRef(EntryRef(nn_block_member_v2, 0), 0)
    plan.route = route
    return plan^

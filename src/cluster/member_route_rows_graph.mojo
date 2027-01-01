# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRAPH ROUTE ROW (lane N-GRAPH, pass 3, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 5.1, 7.0): the member family
GRAPH (59: PageRank, Louvain, Leiden, PAGA, PhenoGraph) on this library's column (host or one GPU vendor) and numeric
mode, with NO Python and NO table a Python image publishes. The signature and meaning of core/member_route_resolve.mojo
`member_route` (as core/member_route_rows_split.mojo; the wiring lane adds the dispatch lines, RESULT "WIRING LINES"):

  graph_route_serves(family) -> Bool                       GRAPH (59)
  graph_route_refusal(family, device, mode, vendor)        the request rule's refusal in words, or ""
  graph_route(family, device, mode, vendor) -> MemberPlan  the plan: `plan.member` the GRAPH member entry
                                                           (cluster/graph_member.mojo `graph_member_v2`),
                                                           `plan.route.entry` the x_neighbors native operations entry

THE ENTRY is the XNEIGHBORS row's own (core/member_route_rows_fam2d.mojo `_host_slots` / `_device_slots`): on the CPU
column `xn_native_v1` of x_neighbors/native_descriptor_host.mojo, on a GPU column the device file's `xn_native_v1`, under
the word entry_ref_word(mode, vendor, XN_OPERATION_COUNT): the entry the Python doors of these five estimators fit on
(bindings/xneighbors_public_door.mojo `_xn_public_plan`, whose plan's `route.entry` the member reads), so the same
graph operations run on the same image. The one other slot is `second`, the neighbours provider of the same column (as
LocalOutlierFactor's, cluster/member_route_rows_fam2d.mojo): PhenoGraph's search under a primary_metric that is not the
euclidean distance (cluster/xneighbors_member.mojo THE METRIC'S SEARCH); no other kind reads it. Every GPU column's image carries the entry
(core/member_route_rows_fam2d.mojo THE COLUMNS: _mojolearn_x_neighbors compiles for every vendor, Metal included), so
no column refuses the family; nothing substitutes a CPU route on a GPU column. `fast`: a fast library compiles the same
entry in fast mode; an identical library answers `fast` with its identical entry (core/member_route_rule.mojo).

The device-kernel names are compiled only in a GPU build (`comptime if not MEMBER_ROUTE_COLUMN_HOST`), as the
resolver guards its own (a host build would elaborate the device kernels).

Cost: a metadata operation, no call, no lookup, no allocation but the plan's own; once per state's construction.
Serial by nature.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef, entry_ref_word
from core.abi.abi_core import MemberPlan, MemberRef
from core.member_families import MEMBER_FAMILY_GRAPH, MEMBER_FAMILIES_LIMIT
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE, member_route_device_refusal,
    member_route_mode_refusal, member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
from cluster.graph_member import graph_member_v2
# the x_neighbors entries, handed out by the nbr stack (inlined in the single library; the nbr unit's in a split build)
from neighbors.seam_entries import (
    nbr_xn_host_entry, nbr_xn_device_entry, nbr_neighbors_host_entry, nbr_neighbors_device_entry,
)
from neighbors.neighbors_entry_table import NB_OPERATION_COUNT
from x_neighbors.descriptor_schema import XN_OPERATION_COUNT

#: The families these rows route, for the resolver's MEMBER_ROUTE_FAMILIES words.
comptime GRAPH_ROUTE_FAMILIES = "Graph (59)"


def graph_route_serves(family: Int) -> Bool:
    """Whether `graph_route` routes `family` (on either column): GRAPH only."""
    return family == MEMBER_FAMILY_GRAPH


def graph_route_refusal(family: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The refusal text of a request these rows cannot route, or "" when they can, in the resolver's order
    (core/member_route_resolve.mojo `member_route_refusal`: family, device, vendor, mode) and words."""
    if family < 0 or family >= MEMBER_FAMILIES_LIMIT:
        return "ValueError: mojolearn core: unknown member family " + String(family)
    if not graph_route_serves(family):
        return ("NotImplementedError: mojolearn core: member family " + String(family)
            + " is not one of the families these rows route (" + GRAPH_ROUTE_FAMILIES + ")")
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


def graph_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a GRAPH member on this library's column: `plan.family`, `plan.member` (graph_member_v2,
    capabilities 0: the caller asks), `plan.route` (the library's mode and vendor, the x_neighbors entry, the neighbours
    provider). Raises
    `graph_route_refusal`'s words otherwise. Once per state, at its construction."""
    var refusal = graph_route_refusal(family, device, mode, vendor)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var plan = MemberPlan()
    plan.family = family
    var route = DeviceRoute(member_route_row_device(v))
    route.mode = m
    route.vendor = v
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        route.entry = EntryRef(nbr_xn_host_entry(), entry_ref_word(m, v, XN_OPERATION_COUNT))
        route.second = EntryRef(nbr_neighbors_host_entry(), entry_ref_word(m, v, NB_OPERATION_COUNT))
    else:
        route.entry = EntryRef(nbr_xn_device_entry(), entry_ref_word(m, v, XN_OPERATION_COUNT))
        route.second = EntryRef(nbr_neighbors_device_entry(), entry_ref_word(m, v, NB_OPERATION_COUNT))
    route.has_second = True
    plan.route = route
    plan.member = MemberRef(EntryRef(graph_member_v2, 0), 0)
    return plan^

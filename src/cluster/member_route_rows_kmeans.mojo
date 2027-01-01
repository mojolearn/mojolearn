# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE KMEANS ROUTE ROW (lane untangle2-map, 2026-12-09; untangle-classical-AUDIT F, O4): KMeans (24) on this library's
column, its statements moved unchanged out of glm/member_route_rows_own.mojo `own_route_row` (the KMeans branch of each
column and its member), so the unit that holds the k-means code (unit cluster, tools/ops/capi_units.json) answers the
family: which unit answers it is decided once per route by the split map, and the resolver
(core/member_route_resolve.mojo `_own_route`) asks this row exactly where it asked the own rows before (KMeans keeps
the own rows' rule: the library's rules, then the row; no rule, kind or words of its own).

A GPU column's names are compiled only in a GPU build (`comptime if not MEMBER_ROUTE_COLUMN_HOST`), as before. Like
every rows file this module never imports the resolver. Once per state, at its construction."""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef, entry_ref_word
from core.abi.abi_core import MemberPlan, MemberRef
from core.member_families import MEMBER_FAMILY_KMEANS
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE
from core.member_route_rows import kmeans_route_row, member_route_row_device
from cluster.kmeans_member import kmeans_member_v2
from cluster.kmeans_native_api import KMeansNativeDriver, KMEANS_CAPABILITIES, KMEANS_NATIVE_COUNT
from cluster.kmeans_native_host import kmeans_host_native_v1
from cluster.kmeans_native_device import kmeans_device_native_v1


def kmeans_rows_serves(family: Int) -> Bool:
    """KMeans (24), the one family of this rows file."""
    return family == MEMBER_FAMILY_KMEANS


def kmeans_rows_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of KMeans (the request already admitted by the resolver's refusal rule:
    core/member_route_resolve.mojo `_own_route`). Once per state, at its construction."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var plan = MemberPlan()
    plan.family = family
    var route = DeviceRoute(member_route_row_device(v))
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var entry = EntryRef(kmeans_host_native_v1, entry_ref_word(m, v, KMEANS_NATIVE_COUNT))
        route = kmeans_route_row(m, v, entry, KMeansNativeDriver(entry.call).metadata(KMEANS_CAPABILITIES))
    else:
        var entry = EntryRef(kmeans_device_native_v1, entry_ref_word(m, v, KMEANS_NATIVE_COUNT))
        route = kmeans_route_row(m, v, entry, KMeansNativeDriver(entry.call).metadata(KMEANS_CAPABILITIES))
    plan.member = MemberRef(EntryRef(kmeans_member_v2, 0), 0)
    plan.route = route
    return plan^

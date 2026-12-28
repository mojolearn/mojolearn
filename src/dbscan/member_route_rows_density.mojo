# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROUTES OF THE DENSITY, HDBSCAN AND HIERARCHY FAMILIES IN CORE (lane w981, 2026-12-28: moved out of
cluster/member_route_rows_fam2d.mojo, the same statements, so that these families are a library unit of their own,
capi/split/unit_density.mojo; lane fam2-d, 2026-12-06, wrote them): for (family, kind, device, numeric mode, vendor),
the filled `MemberPlan` a member call needs on this library's column, or a refusal in words; and, once per
construction, the NEW word the Hierarchy member reads from the IMAGE.

The resolver core/member_route_resolve.mojo `member_route` calls `dens_route` for a family `dens_route_serves`
answers; the request rule (device, mode, vendor) is core/member_route_rule.mojo's, the same three refusals in the same
order as `member_route_refusal`. The entries are named at compile time (the host files' on the CPU column, the device
files' on a GPU column):

  family (kind)        CPU column                                   GPU column (one vendor, one mode)
  DENSITY 27           KernelDensity (0): entry kde_native_v1[KDEHostKernels], flags KDE_CAPABILITIES, third the
                       neighbours provider of the nbr stack (neighbors/seam_entries.mojo);
                       DBSCAN (1): entry dbscan_native_v1[DBSCANHostKernels], flags DBSCAN_CAPABILITIES:
                       THE KIND DECIDES THE ENTRY
  HDBSCAN 28           entry hdbscan_fit_host_v1, flags HDB_ROUTE_HOST from HDBSCAN_FIT_HOST   hdbscan_fit_device_v1;
                       second = the query provider (hdbscan_query_host_v1 / hdbscan_query_device_v1), read by the
                       member's C form (lane M-HDB)
  HIERARCHY 29         entry dbscan_native_v1[DBSCANHostKernels] + DBSCAN_CAPABILITIES (the labeled reference);
                       second hierarchy_solver_host_v1; third hierarchy_cluster_host_v1; fourth xn_native_v1 of the
                       nbr stack. The member picks its path from its own words (hierarchy/hierarchy_member.mojo) and
                       reads only that path's slots, so all are filled.

WHY THE THREE TOGETHER: Hierarchy's labeled reference is DBSCAN's entry, and HDBSCAN runs the hierarchy's linkage
bodies, so one unit holds all three and none is compiled twice.

THE KIND: Density needs the estimator's kind (`dens_route_needs_kind`); a state made from raw NEW words names it in
NEW word 0 (`dens_new_kind`); kind -1 (none named) is refused for it in words. The other two route every kind with one
row. The route is resolved ONCE per state, at its construction, and kept with the state; nothing here runs per call,
per fit or per row.

THE GPU PATH: the device entries upload the caller's host buffers themselves, once per call, on their process-lifetime
contexts; no host step is added; a family is never routed to a CPU entry on a GPU column. The model-selection store a
GPU column's Density row puts in `route.second` serves a fold scope only (lane w76-route-sweep, 2026-12-14;
`_device_slots`).

Cost: resolution is a metadata operation (a few word writes and one capability call of a compiled entry), serial by
nature, never per row; once per state. `dens_route_words` runs once per construction.
"""
from core.device_route import DeviceRoute, VENDOR_METAL
from core.entry_table import EntryRef, entry_ref_word
from core.member_abi import MemberPlan, MemberRef
from core.member_families import (
    MEMBER_FAMILY_DENSITY, MEMBER_FAMILY_HDBSCAN, MEMBER_FAMILY_HIERARCHY, member_family_name,
)
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE,
    member_route_device_refusal, member_route_mode_refusal, member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
# the neighbors and x_neighbors entries, handed out by the nbr stack (inlined in the single library; the nbr unit's in a
# split build)
from neighbors.neighbors_entry_table import NB_OPERATION_COUNT
from neighbors.seam_entries import (
    nbr_neighbors_host_entry, nbr_neighbors_device_entry, nbr_xn_host_entry, nbr_xn_device_entry,
)
from x_neighbors.descriptor_schema import XN_OPERATION_COUNT
# THE RESIDENT STORE of a GPU column's Density row (`route.second`; lane w76-route-sweep): named only in the GPU branch
# (`_device_slots`)
from glm.estimators_store import estimators_store_v1
from core.transport_abi import XP_OP_COUNT
# Density (27) and the Hierarchy's labeled reference
from dbscan.density_member import density_member_v2
from dbscan.dbscan_native_api import DBSCANNativeDriver, dbscan_native_v1, DBSCAN_CAPABILITIES, DBSCAN_NATIVE_COUNT
from dbscan.dbscan_native_api import DBSCAN_CAP_DEV_STORE
from dbscan.dbscan_native_host import DBSCANHostKernels
from dbscan.dbscan_native_device import DBSCANDeviceKernels
from kde.kde_native_api import KDENativeDriver, kde_native_v1, KDE_CAPABILITIES, KDE_NATIVE_COUNT
from kde.kde_native_api import KDE_CAP_DEV_STORE
from kde.kde_native_host import KDEHostKernels
from kde.kde_native_device import KDEDeviceKernels
# Hdbscan (28)
from hdbscan.hdbscan_member import hdbscan_member_v2, HDB_ROUTE_HOST
from hdbscan.hdbscan_fit_api import HdbscanFitDriver, HDBSCAN_FIT_COUNT, HDBSCAN_FIT_HOST
from hdbscan.native_fit_host import hdbscan_fit_host_v1
from hdbscan.native_fit_device import hdbscan_fit_device_v1
from hdbscan.hdbscan_query_api import HDBSCAN_QUERY_COUNT
from hdbscan.native_query_host import hdbscan_query_host_v1
from hdbscan.native_query_device import hdbscan_query_device_v1
# Hierarchy (29)
from hierarchy.hierarchy_member import hierarchy_member_v2
from hierarchy.solver_descriptor_schema import HIERARCHY_SOLVER_OPERATIONS
from hierarchy.solver_descriptor_host import hierarchy_solver_host_v1
from hierarchy.solver_descriptor_device import hierarchy_solver_device_v1
from hierarchy.cluster_descriptor_schema import HIERARCHY_CLUSTER_OPERATIONS
from hierarchy.cluster_descriptor_host import hierarchy_cluster_host_v1
from hierarchy.cluster_descriptor_device import hierarchy_cluster_device_v1
from hierarchy.agglo_native_state import AggloOptions

#: The families this file routes, for the refusal's words.
comptime DENS_ROUTE_FAMILIES = "Density (27), Hdbscan (28), Hierarchy (29)"

#: A route asked with no kind (refused for a kind-dependent family) and a refusal CHECK that names no estimator (the
#: kind rule skipped): core/member_route_resolve.mojo MEMBER_ROUTE_KIND_NONE / _ANY.
comptime DENS_KIND_NONE = -1
comptime DENS_KIND_ANY = -2

# The Density kinds (dbscan/density_member.mojo: 0 KernelDensity, 1 DBSCAN).
comptime _DENSITY_KIND_KDE = 0
comptime _DENSITY_KIND_DBSCAN = 1


def dens_route_serves(family: Int) -> Bool:
    """Whether this file routes `family` on this library's column (the three families of the module note)."""
    return (family == MEMBER_FAMILY_DENSITY or family == MEMBER_FAMILY_HDBSCAN
            or family == MEMBER_FAMILY_HIERARCHY)


def dens_route_needs_kind(family: Int) -> Bool:
    """Whether the family's route depends on the estimator's kind (module note: Density's entry)."""
    return family == MEMBER_FAMILY_DENSITY


def dens_new_kind(family: Int, params: Int, count: Int) -> Int:
    """The kind a state made from raw NEW words names: NEW word 0 of a kind-dependent family
    (dbscan/density_member.mojo); -1 for any other family or no words (`dens_route` then refuses Density in words).
    `params` is the address of `count` float64 words. Once per construction."""
    if not dens_route_needs_kind(family) or params == 0 or count < 1:
        return DENS_KIND_NONE
    return Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=params)[])


def dens_route_refusal(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The refusal text of a request this file cannot route, or "" when it can: the device, vendor and mode rule of
    core/member_route_rule.mojo in `member_route_refusal`'s order, then a kind-dependent family asked without its
    kind (DENS_KIND_NONE; DENS_KIND_ANY skips that rule). No state, no call; the success path builds nothing."""
    if not dens_route_serves(family):
        return ("NotImplementedError: mojolearn core: the " + member_family_name(family) + " member family ("
            + String(family) + ") is not one of the routes of dbscan/member_route_rows_density.mojo: "
            + DENS_ROUTE_FAMILIES)
    var refusal = member_route_device_refusal(device)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_vendor_refusal(vendor)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_mode_refusal(mode)
    if refusal.byte_length() > 0:
        return refusal^
    if kind == DENS_KIND_NONE and dens_route_needs_kind(family):
        return ("ValueError: mojolearn core: the " + member_family_name(family) + " member family's route depends "
            + "on the estimator's kind (NEW word 0), and none was given")
    return String("")


def _member_of(family: Int) -> MemberRef:
    """The family's member entry, capabilities 0."""
    if family == MEMBER_FAMILY_DENSITY:
        return MemberRef(EntryRef(density_member_v2, 0), 0)
    if family == MEMBER_FAMILY_HDBSCAN:
        return MemberRef(EntryRef(hdbscan_member_v2, 0), 0)
    return MemberRef(EntryRef(hierarchy_member_v2, 0), 0)


@always_inline
def _host_slots(mut route: DeviceRoute, family: Int, kind: Int) raises:
    """The CPU column's slots (module note). Called only under `comptime if MEMBER_ROUTE_COLUMN_HOST` in
    `dens_route`."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if family == MEMBER_FAMILY_DENSITY:
        if kind == _DENSITY_KIND_KDE:
            route.entry = EntryRef(kde_native_v1[KDEHostKernels], entry_ref_word(m, v, KDE_NATIVE_COUNT))
            route.flags = KDENativeDriver(route.entry.call).metadata(KDE_CAPABILITIES)
            # lane w849: the neighbours provider moves the rows of metric_params' weights
            route.third = EntryRef(nbr_neighbors_host_entry(), entry_ref_word(m, v, NB_OPERATION_COUNT))
            route.has_third = True
        else:
            route.entry = EntryRef(dbscan_native_v1[DBSCANHostKernels], entry_ref_word(m, v, DBSCAN_NATIVE_COUNT))
            route.flags = DBSCANNativeDriver(route.entry.call).metadata(DBSCAN_CAPABILITIES)
    elif family == MEMBER_FAMILY_HDBSCAN:
        route.entry = EntryRef(hdbscan_fit_host_v1, entry_ref_word(m, v, HDBSCAN_FIT_COUNT))
        route.flags = HDB_ROUTE_HOST if HdbscanFitDriver(route.entry.call).metadata(HDBSCAN_FIT_HOST) != 0 else 0
        route.second = EntryRef(hdbscan_query_host_v1, entry_ref_word(m, v, HDBSCAN_QUERY_COUNT))
        route.has_second = True
    else:
        route.entry = EntryRef(dbscan_native_v1[DBSCANHostKernels], entry_ref_word(m, v, DBSCAN_NATIVE_COUNT))
        route.flags = DBSCANNativeDriver(route.entry.call).metadata(DBSCAN_CAPABILITIES)
        route.second = EntryRef(hierarchy_solver_host_v1, entry_ref_word(m, v, HIERARCHY_SOLVER_OPERATIONS))
        route.has_second = True
        route.third = EntryRef(hierarchy_cluster_host_v1, entry_ref_word(m, v, HIERARCHY_CLUSTER_OPERATIONS))
        route.has_third = True
        route.fourth = EntryRef(nbr_xn_host_entry(), entry_ref_word(m, v, XN_OPERATION_COUNT))
        route.has_fourth = True


@always_inline
def _device_slots(mut route: DeviceRoute, family: Int, kind: Int) raises:
    """The GPU column's slots (module note). Called only under the `else` of `comptime if MEMBER_ROUTE_COLUMN_HOST` in
    `dens_route`, in a GPU build: a host build would elaborate the device kernels."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if family == MEMBER_FAMILY_DENSITY:
        if kind == _DENSITY_KIND_KDE:
            route.entry = EntryRef(kde_native_v1[KDEDeviceKernels], entry_ref_word(m, v, KDE_NATIVE_COUNT))
            route.flags = KDENativeDriver(route.entry.call).metadata(KDE_CAPABILITIES)
            route.third = EntryRef(nbr_neighbors_device_entry(), entry_ref_word(m, v, NB_OPERATION_COUNT))
            route.has_third = True
        else:
            route.entry = EntryRef(dbscan_native_v1[DBSCANDeviceKernels], entry_ref_word(m, v, DBSCAN_NATIVE_COUNT))
            route.flags = DBSCANNativeDriver(route.entry.call).metadata(DBSCAN_CAPABILITIES)
        # THE RESIDENT STORE (lane w76-route-sweep, 2026-12-14): the estimators image's store as a scope transport in
        # `second` when the kind's entry answers its DEV_STORE bit. Read only under a scope
        # (dbscan/density_member.mojo `_dbscan_store_ok`, the KDE store test: MEMBER_CAN_SCOPE and the device take of
        # a fold); without it a search's folds were gathered on the host cores inside the GPU fit.
        var dev_store = KDE_CAP_DEV_STORE if kind == _DENSITY_KIND_KDE else DBSCAN_CAP_DEV_STORE
        if (route.flags & dev_store) != 0:
            route.second = EntryRef(estimators_store_v1, entry_ref_word(m, v, XP_OP_COUNT))
            route.has_second = True
    elif family == MEMBER_FAMILY_HDBSCAN:
        route.entry = EntryRef(hdbscan_fit_device_v1, entry_ref_word(m, v, HDBSCAN_FIT_COUNT))
        route.flags = HDB_ROUTE_HOST if HdbscanFitDriver(route.entry.call).metadata(HDBSCAN_FIT_HOST) != 0 else 0
        route.second = EntryRef(hdbscan_query_device_v1, entry_ref_word(m, v, HDBSCAN_QUERY_COUNT))
        route.has_second = True
    else:
        route.entry = EntryRef(dbscan_native_v1[DBSCANDeviceKernels], entry_ref_word(m, v, DBSCAN_NATIVE_COUNT))
        route.flags = DBSCANNativeDriver(route.entry.call).metadata(DBSCAN_CAPABILITIES)
        route.second = EntryRef(hierarchy_solver_device_v1, entry_ref_word(m, v, HIERARCHY_SOLVER_OPERATIONS))
        route.has_second = True
        route.third = EntryRef(hierarchy_cluster_device_v1, entry_ref_word(m, v, HIERARCHY_CLUSTER_OPERATIONS))
        route.has_third = True
        route.fourth = EntryRef(nbr_xn_device_entry(), entry_ref_word(m, v, XN_OPERATION_COUNT))
        route.has_fourth = True


def dens_route(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a `family` member of `kind` on this library's column: `plan.family`, `plan.kind`, `plan.member`
    (the family's member entry, capabilities 0) and `plan.route` (its kernel entries, the library's mode and vendor
    words, the family's slots and capability flags); params, devices, scope and pins are the caller's. `kind` -1: none
    named (refused for Density). Raises `dens_route_refusal`'s words otherwise. Once per state, at its construction."""
    var refusal = dens_route_refusal(family, kind, device, mode, vendor)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var plan = MemberPlan()
    plan.family = family
    if kind >= 0:
        plan.kind = kind
    var route = DeviceRoute(member_route_row_device(v))
    route.mode = m
    route.vendor = v
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _host_slots(route, family, kind)
    else:
        _device_slots(route, family, kind)
    plan.member = _member_of(family)
    plan.route = route
    return plan^


@always_inline
def _grow(mut words: List[Float64], count: Int):
    """`words` at least `count` long (the member's NEW layout ends in words the schema does not pack: reserved and
    image words, 0 unless written below)."""
    while len(words) < count:  # small-loop(at most a handful of trailing NEW words, once per construction)
        words.append(0.0)


def dens_route_words(family: Int, kind: Int, mut words: List[Float64]) raises:
    """The NEW word a Hierarchy member reads from its IMAGE, written into the schema's packed `words` once per
    construction (spec C20, route words). Density and Hdbscan read no image word."""
    if family == MEMBER_FAMILY_HIERARCHY:
        # [2] `_fast_mst(0)` on the solver route: requested fast on macOS: a fast library on the Metal column (the CPU
        # column never runs fast: core/device_route.mojo `device_route_plan`)
        _grow(words, 10)
        var fast = False
        comptime if MEMBER_ROUTE_MODE == 0 and MEMBER_ROUTE_VENDOR == VENDOR_METAL:
            var options = AggloOptions(Int(words[3]), Int(words[4]), words[5] != 0.0, words[6] != 0.0,
                words[7] != 0.0, words[8] != 0.0, Int(words[9]))
            fast = options.solver_route()
        words[2] = 1.0 if fast else 0.0

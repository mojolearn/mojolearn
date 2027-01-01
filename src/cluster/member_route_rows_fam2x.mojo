# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROUTES OF THE XCLUSTER AND MIXTURE FAMILIES IN CORE (lane w981, 2026-12-28: moved out of
cluster/member_route_rows_fam2d.mojo, the same statements, so that the unit which holds the k-means, x_cluster and
mixture kernels answers their routes: capi/split/unit_cluster.mojo; lane fam2-d, 2026-12-06, wrote them): for (family,
kind, device, numeric mode, vendor), the filled `MemberPlan` a member call needs on this library's column, or a
refusal in words.

The resolver core/member_route_resolve.mojo `member_route` calls `fam2x_route` for a family `fam2x_route_serves`
answers; the request rule (device, mode, vendor) is core/member_route_rule.mojo's, the same three refusals in the same
order as `member_route_refusal`. The entries are named at compile time (the host files' on the CPU column, the device
files' on a GPU column):

  family (kind)        CPU column                                   GPU column (one vendor, one mode)
  XCLUSTER 25          entry kmeans_variants_host_v1, flags VARIANTS_CAPABILITIES;   kmeans_variants_device_v1 ...
                       second cluster_centroid_fit_host_v1 (MeanShift, AffinityPropagation);
                       third optics_fit_host_v1 (OPTICS, kind 3, with fourth the neighbours provider of the nbr stack,
                       neighbors/seam_entries.mojo) or bgmm_native_host_v1 (BayesianGaussianMixture, kind 5, with
                       fourth gmm_native_host_v1 / gmm_native_device_v1 for its sample), harmony_host_v1 (Harmony,
                       kind 6), flowsom_host_v1 (SelfOrganizingMap 7, FlowSOM 8): THE KIND DECIDES THE THIRD SLOT
  MIXTURE 26           entry gmm_native_host_v1, flags MIXTURE_NATIVE_CAPABILITIES   gmm_native_device_v1; third
                       bgmm_native_host_v1 / bgmm_native_device_v1 and fourth the x_cluster member entry
                       xcluster_member_v2: GaussianMixture's option route (lane P3-M-MIX, mixture/mixture_member.mojo)

WHY THE TWO TOGETHER: each names the other's entry (BayesianGaussianMixture's sample is the mixture entry;
GaussianMixture's option route is the x_cluster member on the BGMM entry), so one unit holds both and neither is
compiled twice.

THE KIND: XCluster needs the estimator's kind (`fam2x_route_needs_kind`); a state made from raw NEW words names it in
NEW word 0 (`fam2x_new_kind`); kind -1 (none named) is refused for it in words. Mixture routes every kind with one row.
Neither family reads a route word. The route is resolved ONCE per state, at its construction, and kept with the
state; nothing here runs per call, per fit or per row.

THE GPU PATH: the device entries upload the caller's host buffers themselves, once per call, on their process-lifetime
contexts; no host step is added; a family is never routed to a CPU entry on a GPU column. The model-selection store a
GPU column's Mixture row puts in `route.second` serves a fold scope only (lane w76-route-sweep, 2026-12-14;
`_device_slots`).

Cost: resolution is a metadata operation (a few word writes and one capability call of a compiled entry), serial by
nature, never per row; once per state.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef, entry_ref_word
from core.abi.abi_core import MemberPlan, MemberRef
from core.member_families import MEMBER_FAMILY_XCLUSTER, MEMBER_FAMILY_MIXTURE, member_family_name
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE,
    member_route_device_refusal, member_route_mode_refusal, member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
# OPTICS' fourth slot: the neighbours provider, handed out by the nbr stack (inlined in the single library; the nbr
# unit's in a split build)
from neighbors.neighbors_entry_table import NB_OPERATION_COUNT
from neighbors.seam_entries import nbr_neighbors_host_entry, nbr_neighbors_device_entry
# XCluster (25)
from x_cluster.xcluster_member import xcluster_member_v2
from cluster.kmeans_variants_api import KMeansVariantsDriver, VARIANTS_CAPABILITIES, KMEANS_VARIANTS_COUNT
from x_cluster.variants_host import kmeans_variants_host_v1
from x_cluster.variants_device import kmeans_variants_device_v1
from x_cluster.cluster_centroid_fit_api import CENTROID_FIT_COUNT
from x_cluster.centroid_fit_host import cluster_centroid_fit_host_v1
from x_cluster.centroid_fit_device import cluster_centroid_fit_device_v1
from x_cluster.optics_fit_api import OPTICS_FIT_COUNT
from x_cluster.optics_fit_host import optics_fit_host_v1
from x_cluster.optics_fit_device import optics_fit_device_v1
from x_cluster.bgmm_native_api import BGMM_NATIVE_COUNT
from x_cluster.bgmm_native_host import bgmm_native_host_v1
from x_cluster.bgmm_native_device import bgmm_native_device_v1
# lane M-XCL (pass 3): Harmony (kind 6), SelfOrganizingMap (7) and FlowSOM (8): their typed entries in the third slot
from x_cluster.harmony_api import HARMONY_COUNT
from x_cluster.harmony_host import harmony_host_v1
from x_cluster.harmony_device import harmony_device_v1
from x_cluster.flowsom_api import FLOWSOM_COUNT
from x_cluster.flowsom_host import flowsom_host_v1
from x_cluster.flowsom_device import flowsom_device_v1
# Mixture (26)
from mixture.mixture_member import mixture_member_v2
from mixture.mixture_native_api import GmmDriver, MIXTURE_NATIVE_CAPABILITIES, MIXTURE_NATIVE_COUNT
from mixture.host.gmm_native_host import gmm_native_host_v1
from mixture.gmm_native_device import gmm_native_device_v1
# THE RESIDENT STORE of a GPU column's Mixture row (`route.second`; lane w76-route-sweep): named only in the GPU
# branch (`_device_slots`)
from mixture.mixture_native_api import MIXTURE_CAP_DEV_STORE
from mixture.mixture_store import mixture_store_v1
from core.transport_abi import XP_OP_COUNT

#: The families this file routes, for the refusal's words.
comptime FAM2X_ROUTE_FAMILIES = "XCluster (25), Mixture (26)"

#: A route asked with no kind (refused for a kind-dependent family) and a refusal CHECK that names no estimator (the
#: kind rule skipped): core/member_route_resolve.mojo MEMBER_ROUTE_KIND_NONE / _ANY.
comptime FAM2X_KIND_NONE = -1
comptime FAM2X_KIND_ANY = -2

# The XCluster kinds whose third slot differs (x_cluster/xcluster_member.mojo:241, :243 `_KIND_OPTICS`, `_KIND_BGMM`).
comptime _XCLUSTER_KIND_OPTICS = 3
comptime _XCLUSTER_KIND_BGMM = 5
comptime _XCLUSTER_KIND_HARMONY = 6
comptime _XCLUSTER_KIND_SOM = 7
comptime _XCLUSTER_KIND_FLOWSOM = 8


def fam2x_route_serves(family: Int) -> Bool:
    """Whether this file routes `family` on this library's column (the two families of the module note)."""
    return family == MEMBER_FAMILY_XCLUSTER or family == MEMBER_FAMILY_MIXTURE


def fam2x_route_needs_kind(family: Int) -> Bool:
    """Whether the family's route depends on the estimator's kind (module note: XCluster's third slot)."""
    return family == MEMBER_FAMILY_XCLUSTER


def fam2x_new_kind(family: Int, params: Int, count: Int) -> Int:
    """The kind a state made from raw NEW words names: NEW word 0 of a kind-dependent family
    (x_cluster/xcluster_member.mojo "[0] kind"); -1 for Mixture or no words (`fam2x_route` then refuses XCluster in
    words). `params` is the address of `count` float64 words. Once per construction."""
    if not fam2x_route_needs_kind(family) or params == 0 or count < 1:
        return FAM2X_KIND_NONE
    return Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=params)[])


def fam2x_route_refusal(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The refusal text of a request this file cannot route, or "" when it can: the device, vendor and mode rule of
    core/member_route_rule.mojo in `member_route_refusal`'s order, then a kind-dependent family asked without its
    kind (FAM2X_KIND_NONE; FAM2X_KIND_ANY skips that rule). No state, no call; the success path builds nothing."""
    if not fam2x_route_serves(family):
        return ("NotImplementedError: mojolearn core: the " + member_family_name(family) + " member family ("
            + String(family) + ") is not one of the routes of cluster/member_route_rows_fam2x.mojo: "
            + FAM2X_ROUTE_FAMILIES)
    var refusal = member_route_device_refusal(device)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_vendor_refusal(vendor)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_mode_refusal(mode)
    if refusal.byte_length() > 0:
        return refusal^
    if kind == FAM2X_KIND_NONE and fam2x_route_needs_kind(family):
        return ("ValueError: mojolearn core: the " + member_family_name(family) + " member family's route depends "
            + "on the estimator's kind (NEW word 0), and none was given")
    return String("")


def _member_of(family: Int) -> MemberRef:
    """The family's member entry, capabilities 0."""
    if family == MEMBER_FAMILY_XCLUSTER:
        return MemberRef(EntryRef(xcluster_member_v2, 0), 0)
    return MemberRef(EntryRef(mixture_member_v2, 0), 0)


@always_inline
def _host_slots(mut route: DeviceRoute, family: Int, kind: Int) raises:
    """The CPU column's slots (module note). Called only under `comptime if MEMBER_ROUTE_COLUMN_HOST` in
    `fam2x_route`."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if family == MEMBER_FAMILY_XCLUSTER:
        route.entry = EntryRef(kmeans_variants_host_v1, entry_ref_word(m, v, KMEANS_VARIANTS_COUNT))
        route.flags = KMeansVariantsDriver(route.entry.call).metadata(VARIANTS_CAPABILITIES)
        route.second = EntryRef(cluster_centroid_fit_host_v1, entry_ref_word(m, v, CENTROID_FIT_COUNT))
        route.has_second = True
        if kind == _XCLUSTER_KIND_OPTICS:
            route.third = EntryRef(optics_fit_host_v1, entry_ref_word(m, v, OPTICS_FIT_COUNT))
            route.has_third = True
            # lane w849: the neighbours provider moves the rows of metric_params' weights
            route.fourth = EntryRef(nbr_neighbors_host_entry(), entry_ref_word(m, v, NB_OPERATION_COUNT))
            route.has_fourth = True
        elif kind == _XCLUSTER_KIND_BGMM:
            route.third = EntryRef(bgmm_native_host_v1, entry_ref_word(m, v, BGMM_NATIVE_COUNT))
            route.has_third = True
            # sample(n_samples): GaussianMixture.sample's entry of this column (x_cluster/xcluster_member.mojo
            # `_bgmm_sample`, one body with GaussianMixture's)
            route.fourth = EntryRef(gmm_native_host_v1, entry_ref_word(m, v, MIXTURE_NATIVE_COUNT))
            route.has_fourth = True
        elif kind == _XCLUSTER_KIND_HARMONY:
            route.third = EntryRef(harmony_host_v1, entry_ref_word(m, v, HARMONY_COUNT))
            route.has_third = True
        elif kind == _XCLUSTER_KIND_SOM or kind == _XCLUSTER_KIND_FLOWSOM:
            route.third = EntryRef(flowsom_host_v1, entry_ref_word(m, v, FLOWSOM_COUNT))
            route.has_third = True
    else:
        route.entry = EntryRef(gmm_native_host_v1, entry_ref_word(m, v, MIXTURE_NATIVE_COUNT))
        route.flags = GmmDriver(route.entry.call).metadata(MIXTURE_NATIVE_CAPABILITIES)
        # GaussianMixture's OPTION ROUTE (lane P3-M-MIX; mixture/mixture_member.mojo module docstring): the x_cluster
        # member's kind 5 in plain mode, run by the mixture member through the x_cluster member entry (fourth) on the
        # BGMM entry (third)
        route.third = EntryRef(bgmm_native_host_v1, entry_ref_word(m, v, BGMM_NATIVE_COUNT))
        route.has_third = True
        route.fourth = EntryRef(xcluster_member_v2, 0)
        route.has_fourth = True


@always_inline
def _device_slots(mut route: DeviceRoute, family: Int, kind: Int) raises:
    """The GPU column's slots (module note). Called only under the `else` of `comptime if MEMBER_ROUTE_COLUMN_HOST` in
    `fam2x_route`, in a GPU build: a host build would elaborate the device kernels."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if family == MEMBER_FAMILY_XCLUSTER:
        route.entry = EntryRef(kmeans_variants_device_v1, entry_ref_word(m, v, KMEANS_VARIANTS_COUNT))
        route.flags = KMeansVariantsDriver(route.entry.call).metadata(VARIANTS_CAPABILITIES)
        route.second = EntryRef(cluster_centroid_fit_device_v1, entry_ref_word(m, v, CENTROID_FIT_COUNT))
        route.has_second = True
        if kind == _XCLUSTER_KIND_OPTICS:
            route.third = EntryRef(optics_fit_device_v1, entry_ref_word(m, v, OPTICS_FIT_COUNT))
            route.has_third = True
            route.fourth = EntryRef(nbr_neighbors_device_entry(), entry_ref_word(m, v, NB_OPERATION_COUNT))
            route.has_fourth = True
        elif kind == _XCLUSTER_KIND_BGMM:
            route.third = EntryRef(bgmm_native_device_v1, entry_ref_word(m, v, BGMM_NATIVE_COUNT))
            route.has_third = True
            # sample(n_samples): GaussianMixture.sample's device entry (as the host slots)
            route.fourth = EntryRef(gmm_native_device_v1, entry_ref_word(m, v, MIXTURE_NATIVE_COUNT))
            route.has_fourth = True
        elif kind == _XCLUSTER_KIND_HARMONY:
            route.third = EntryRef(harmony_device_v1, entry_ref_word(m, v, HARMONY_COUNT))
            route.has_third = True
        elif kind == _XCLUSTER_KIND_SOM or kind == _XCLUSTER_KIND_FLOWSOM:
            route.third = EntryRef(flowsom_device_v1, entry_ref_word(m, v, FLOWSOM_COUNT))
            route.has_third = True
    else:
        route.entry = EntryRef(gmm_native_device_v1, entry_ref_word(m, v, MIXTURE_NATIVE_COUNT))
        route.flags = GmmDriver(route.entry.call).metadata(MIXTURE_NATIVE_CAPABILITIES)
        # GaussianMixture's OPTION ROUTE (lane P3-M-MIX): as the host slots, the device BGMM entry
        route.third = EntryRef(bgmm_native_device_v1, entry_ref_word(m, v, BGMM_NATIVE_COUNT))
        route.has_third = True
        route.fourth = EntryRef(xcluster_member_v2, 0)
        route.has_fourth = True
        # THE RESIDENT STORE (lane w76-route-sweep, 2026-12-14): the GMM image's store as a scope transport in
        # `second` when the entry answers MIXTURE_CAP_DEV_STORE. Read only under a scope (mixture/mixture_member.mojo
        # `_has_store`: MEMBER_CAN_SCOPE and the device take of a fold), which the C library's searches carry; without
        # it a search's folds were gathered on the host cores inside the GPU fit.
        if (route.flags & MIXTURE_CAP_DEV_STORE) != 0:
            route.second = EntryRef(mixture_store_v1, entry_ref_word(m, v, XP_OP_COUNT))
            route.has_second = True


def fam2x_route(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a `family` member of `kind` on this library's column: `plan.family`, `plan.kind`, `plan.member`
    (the family's member entry, capabilities 0) and `plan.route` (its kernel entries, the library's mode and vendor
    words, the family's slots and capability flags); params, devices, scope and pins are the caller's. `kind` -1: none
    named (refused for XCluster). Raises `fam2x_route_refusal`'s words otherwise. Once per state, at its construction."""
    var refusal = fam2x_route_refusal(family, kind, device, mode, vendor)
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

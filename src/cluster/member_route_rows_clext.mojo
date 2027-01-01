# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROUTE OF THE CLUSTER_EXT FAMILY (lane w738, 2026-12-23): NeighborhoodComponentsAnalysis, KDTree, BallTree,
SpectralCoclustering and SpectralBiclustering (cluster/clext_member.mojo) on the library's own column, with NO Python.
Its dispatch lines are in core/member_route_resolve.mojo and capi/split/unit_cluster.mojo (the unit
tools/ops/capi_units.json gives this file).

THE ROW, one for every kind (so a state made from raw words needs no kind rule): the member entry's instance of the
column, `clext_member_v1[False]` on the CPU column and `[True]` on a GPU column (a host build never elaborates the
device instance: `comptime if MEMBER_ROUTE_COLUMN_HOST`), and five slots, each kind reading its own:

  entry   the x_prep program runner (NCA's 'lda' start is LinearDiscriminantAnalysis' fit program)
  second  PCA's owned-fit entry (NCA's 'pca' start)
  third   the x_decomp operations table (the biclusterings' matrix steps)
  fourth  KMeans' entry, fifth MiniBatchKMeans' (the variants entry): the biclusterings' k-means, the entries the
          KMeans and XCluster rows hand out
  flags   the x_prep image's NB_ROUTE_* bits; from bit CX_ROUTE_KIT_SHIFT the biclusterings' kit words
          (cluster/clext_words.mojo)

The trees read none: their build and queries are the entry's own column instance (cluster/clext_trees.mojo `[DEVICE]`;
lane w748), on the family's process context.

COST (AGENTS.md "Care"): resolution is a few word writes, once per member construction; serial by nature."""
from cluster.clext_member import clext_member_v1
from cluster.clext_words import CX_ROUTE_KIT_SHIFT, CX_ROUTE_PRESENT_SHIFT, CX_ROUTE_RESIDENT
from cluster.kmeans_native_api import KMEANS_NATIVE_COUNT
from cluster.kmeans_native_device import kmeans_device_native_v1
from cluster.kmeans_native_host import kmeans_host_native_v1
from cluster.kmeans_variants_api import KMEANS_VARIANTS_COUNT
from core.device_route import DeviceRoute
from core.entry_table import EntryRef, entry_ref_word
from core.abi.abi_core import MemberPlan, MemberRef
from core.member_family_cluster_ext import MEMBER_FAMILY_CLUSTER_EXT
from core.member_route_rows import member_route_row_device
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE,
    member_route_device_refusal, member_route_mode_refusal, member_route_vendor_refusal,
)
from core.transport_abi import XP_OP_COUNT
from decomposition.seam_pca_ops import decomp_pca_ops_host_entry, decomp_pca_ops_device_entry
from naive_bayes.nb_route_rows import naive_bayes_route_image_flags
from x_cluster.variants_device import kmeans_variants_device_v1
from x_cluster.variants_host import kmeans_variants_host_v1
from x_decomp.decomp_entry_table_pca import PCA_OPERATION_COUNT
from x_decomp.descriptor_schema import XD_OPERATION_COUNT
from x_decomp.kit_present import xdecomp_present
from x_decomp.seam_linalg import seam_xd_table
from x_prep.seam_prep import seam_xp_transport_host, seam_xp_transport_device

#: The families this file routes, for the resolver's refusal words.
comptime CLEXT_ROUTE_FAMILIES = "ClusterExt (NeighborhoodComponentsAnalysis, KDTree, BallTree, SpectralCoclustering, SpectralBiclustering)"


def clext_route_serves(family: Int) -> Bool:
    """Whether `clext_route` routes `family` (on either column)."""
    return family == MEMBER_FAMILY_CLUSTER_EXT


def _refusal(family: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The request rule (core/member_route_rule.mojo), in `member_route_refusal`'s order: device, vendor, mode; then
    a family this file does not route. "" when routed."""
    var refusal = member_route_device_refusal(device)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_vendor_refusal(vendor)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_mode_refusal(mode)
    if refusal.byte_length() > 0:
        return refusal^
    if not clext_route_serves(family):
        return ("NotImplementedError: mojolearn core: member family " + String(family)
            + " is not one of " + CLEXT_ROUTE_FAMILIES)
    return String("")


def clext_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a ClusterExt member on this library's column: `plan.family`, `plan.member` (the entry's column
    instance) and `plan.route` (the library's device, mode and vendor words and the slots). Raises the request rule's
    words otherwise. Once per state, at its construction."""
    var refusal = _refusal(family, device, mode, vendor)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var plan = MemberPlan()
    plan.family = family
    var route = DeviceRoute(member_route_row_device(v))
    route.mode = m
    route.vendor = v
    route.third = EntryRef(seam_xd_table(), entry_ref_word(m, v, XD_OPERATION_COUNT))
    var kit = xdecomp_present() << CX_ROUTE_PRESENT_SHIFT
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        route.entry = EntryRef(seam_xp_transport_host(), entry_ref_word(m, v, XP_OP_COUNT))
        route.second = EntryRef(decomp_pca_ops_host_entry(), entry_ref_word(m, v, PCA_OPERATION_COUNT))
        route.fourth = EntryRef(kmeans_host_native_v1, entry_ref_word(m, v, KMEANS_NATIVE_COUNT))
        route.fifth = EntryRef(kmeans_variants_host_v1, entry_ref_word(m, v, KMEANS_VARIANTS_COUNT))
        route.flags = naive_bayes_route_image_flags[False]() | (kit << CX_ROUTE_KIT_SHIFT)
        plan.member = MemberRef(EntryRef(clext_member_v1[False], 0), 0)
    else:
        kit |= CX_ROUTE_RESIDENT
        route.entry = EntryRef(seam_xp_transport_device(), entry_ref_word(m, v, XP_OP_COUNT))
        route.second = EntryRef(decomp_pca_ops_device_entry(), entry_ref_word(m, v, PCA_OPERATION_COUNT))
        route.fourth = EntryRef(kmeans_device_native_v1, entry_ref_word(m, v, KMEANS_NATIVE_COUNT))
        route.fifth = EntryRef(kmeans_variants_device_v1, entry_ref_word(m, v, KMEANS_VARIANTS_COUNT))
        route.flags = naive_bayes_route_image_flags[True]() | (kit << CX_ROUTE_KIT_SHIFT)
        plan.member = MemberRef(EntryRef(clext_member_v1[True], 0), 0)
    route.has_second = True
    route.has_third = True
    route.has_fourth = True
    route.has_fifth = True
    plan.route = route
    return plan^

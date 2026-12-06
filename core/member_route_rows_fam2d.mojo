# SPDX-License-Identifier: Apache-2.0
"""THE ROUTES OF THE NEIGHBORS AND CLUSTERING FAMILIES IN CORE (lane fam2-d, 2026-12-06; family wave pass 2): for
(family, kind, device, numeric mode, vendor), the filled `MemberPlan` a member call needs, with NO Python and NO image
loaded by Python, on this library's column, or a refusal in words; and, once per construction, the NEW words the
member reads from the IMAGE (its compile-time probes), which a Python door reads from the loaded binding.

The resolver core/member_route_resolve.mojo `member_route` calls `fam2d_route` for a family `fam2d_route_serves`
answers (the orchestrator's two wiring lines); the request rule (device, mode, vendor) is core/member_route_rule.mojo's,
the same three refusals in the same order as `member_route_refusal`. The entries are named at compile time, exactly
the functions the Python images publish (the host images on the CPU column, the GPU images on a GPU column), and the
slots are the ones each family's Python door fills (cited per family below):

  family (kind)        CPU column                                   GPU column (one vendor, one mode)
  NEIGHBORS 11         entry neighbors_ops_host_v1                  neighbors_ops_device_v1
                       (word NB_OPERATION_COUNT: bindings/member_neighbors_boundary_door.mojo:116)
  XNEIGHBORS 12        entry xn_native_v1 (x_neighbors/native_descriptor_host.mojo)   the device file's xn_native_v1
                       (word XN_OPERATION_COUNT: bindings/member_xneighbors_boundary_door.mojo:205)
  XCLUSTER 25          entry kmeans_variants_host_v1, flags VARIANTS_CAPABILITIES;   kmeans_variants_device_v1 ...
                       second cluster_centroid_fit_host_v1 (MeanShift, AffinityPropagation);
                       third optics_fit_host_v1 (OPTICS, kind 3) or bgmm_native_host_v1 (BayesianGaussianMixture,
                       kind 5): THE KIND DECIDES THE THIRD SLOT (bindings/member_xcluster_boundary_door.mojo:107-139,
                       :369-373, :469-475)
  MIXTURE 26           entry gmm_native_host_v1, flags MIXTURE_NATIVE_CAPABILITIES   gmm_native_device_v1
                       (bindings/member_mixture_boundary_door.mojo:94-98)
  DENSITY 27           KernelDensity (0): entry kde_native_v1[KDEHostKernels], flags KDE_CAPABILITIES;
                       DBSCAN (1): entry dbscan_native_v1[DBSCANHostKernels], flags DBSCAN_CAPABILITIES:
                       THE KIND DECIDES THE ENTRY (bindings/member_density_boundary_door.mojo:176-196, :234-260)
  HDBSCAN 28           entry hdbscan_fit_host_v1, flags HDB_ROUTE_HOST from HDBSCAN_FIT_HOST   hdbscan_fit_device_v1
                       (bindings/hdbscan_fit_boundary_unpack.mojo:199-245; the estimator is c_pending: section of
                       core/schema/hdbscan.json)
  HIERARCHY 29         entry dbscan_native_v1[DBSCANHostKernels] + DBSCAN_CAPABILITIES (the labeled reference);
                       second hierarchy_solver_host_v1; third hierarchy_cluster_host_v1; fourth xn_native_v1
                       (bindings/member_hierarchy_boundary_door.mojo:201-240, :278-282). The door fills either the
                       solver slot or the tree slots by the settings; the member picks its path from its own words
                       (hierarchy/hierarchy_member.mojo:481-484) and reads only that path's slots, so all are filled.
  SPECTRAL 30          entry = second spectral_native_v1[SpectralHostKernels], flags SPECTRAL_CAPABILITIES; third
                       spectral_assign_native_v1[SpectralAssignmentHost]; fourth
                       spectral_preparation_native_v1[SpectralPreparationHost]; fifth x_decomp_host_v1
                       (bindings/member_spectral_boundary_door.mojo:185-257, :302-349; the member reads third /
                       fourth / fifth only for the affinity that needs them: spectral/spectral_member.mojo:514, :543,
                       :776)

KMeans (24) keeps its row in core/member_route_rows.mojo; its additions (explicit centres) are NEW words of the
schema, no route change. THE KIND: Density and XCluster need the estimator's kind (a state's kind is the schema
estimator's, `e.kind`); `fam2d_route` (no kind) refuses them in words naming `fam2d_route_kind`. Every other family
here routes every kind with one row.

THE GPU PATH: the device entries upload the caller's host buffers themselves, once per call, on their process-lifetime
contexts, as under the Python doors; no host step is added; a family is never routed to a CPU entry on a GPU column.
The model-selection stores a GPU door puts in `route.second` (Mixture, Density: `family_store_route`) serve a fold
scope only, which the C API has no form for: not filled (as core/member_route_resolve.mojo's doubt D2 for the scaler).

`fast`: a fast library compiles these same entries in fast mode (the fast tier is compile-time relaxations inside
the same kernels: docs/plans/FAST_PASS_CLASSICAL_2026-12-02.tsv rows kmeans, dbscan, spectral, optics, bgmm, lof,
svgp, hdbscan / linkage); an identical library answers `fast` with its identical kernels (core/member_route_rule.mojo).

Cost: resolution is a metadata operation (a few word writes and at most one capability call of a compiled entry, as
the KMeans row makes), serial by nature, never per row. `fam2d_route_words` runs once per construction.
"""
from core.device_route import DeviceRoute, VENDOR_METAL
from core.entry_table import EntryRef, entry_ref_word
from core.member_abi import MemberPlan, MemberRef
from core.member_families import (
    MEMBER_FAMILY_NEIGHBORS, MEMBER_FAMILY_XNEIGHBORS, MEMBER_FAMILY_XCLUSTER, MEMBER_FAMILY_MIXTURE,
    MEMBER_FAMILY_DENSITY, MEMBER_FAMILY_HDBSCAN, MEMBER_FAMILY_HIERARCHY, MEMBER_FAMILY_SPECTRAL, member_family_name,
)
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE,
    member_route_device_refusal, member_route_mode_refusal, member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
# Neighbors (11)
from core.neighbors_member import neighbors_member_v2
from core.neighbors_entry_table import NB_OPERATION_COUNT
from neighbors.ops_entry_host import neighbors_ops_host_v1
from neighbors.ops_entry_device import neighbors_ops_device_v1
# XNeighbors (12): the host and the device files each define `xn_native_v1`
from core.xneighbors_member import (
    xneighbors_member_v2, XNEIGHBORS_KIND_NEAREST_CENTROID, XNEIGHBORS_KIND_OCSVM, XNEIGHBORS_KIND_PCS,
    XNEIGHBORS_KIND_ACHI2, XNEIGHBORS_KIND_SCHI2, XNEIGHBORS_KIND_IMPUTER, XNEIGHBORS_KIND_SVGP,
)
from x_neighbors.native_descriptor_host import xn_native_v1 as xn_native_host_v1
from x_neighbors.native_descriptor_device import xn_native_v1 as xn_native_device_v1
from x_neighbors.descriptor_schema import XN_OPERATION_COUNT
from x_neighbors.kfeat_dev import kfeat_flags, XN_KFEAT_ANY
from x_neighbors.nan_cells_device import nc_fit_lean
from core.neighbors_native_driver import XnDriver
from svm.svc_ocsvm_native_run import OC_SOLVE_GRAM, OC_SOLVE_RESIDENT, OC_SOLVE_DESCRIPTOR
from core.ocsvm_resident_api import OcResidentAPI, OCSVM_RESIDENT_COUNT
from x_neighbors.ocsvm_resident_native_device import OcDeviceResident
from x_neighbors.ocsvm_dev import OCSVM_CLS2_RES
# XCluster (25)
from x_cluster.xcluster_member import xcluster_member_v2
from core.kmeans_variants_api import KMeansVariantsDriver, VARIANTS_CAPABILITIES, KMEANS_VARIANTS_COUNT
from x_cluster.variants_host import kmeans_variants_host_v1
from x_cluster.variants_device import kmeans_variants_device_v1
from core.cluster_centroid_fit_api import CENTROID_FIT_COUNT
from x_cluster.centroid_fit_host import cluster_centroid_fit_host_v1
from x_cluster.centroid_fit_device import cluster_centroid_fit_device_v1
from core.optics_fit_api import OPTICS_FIT_COUNT
from x_cluster.optics_fit_host import optics_fit_host_v1
from x_cluster.optics_fit_device import optics_fit_device_v1
from core.bgmm_native_api import BGMM_NATIVE_COUNT
from x_cluster.bgmm_native_host import bgmm_native_host_v1
from x_cluster.bgmm_native_device import bgmm_native_device_v1
# Mixture (26)
from mixture.mixture_member import mixture_member_v2
from core.mixture_native_api import GmmDriver, MIXTURE_NATIVE_CAPABILITIES, MIXTURE_NATIVE_COUNT
from mixture.host.gmm_native_host import gmm_native_host_v1
from mixture.gmm_native_device import gmm_native_device_v1
# Density (27) and the Hierarchy's labeled reference
from dbscan.density_member import density_member_v2
from core.dbscan_native_api import DBSCANNativeDriver, dbscan_native_v1, DBSCAN_CAPABILITIES, DBSCAN_NATIVE_COUNT
from dbscan.dbscan_native_host import DBSCANHostKernels
from dbscan.dbscan_native_device import DBSCANDeviceKernels
from core.kde_native_api import KDENativeDriver, kde_native_v1, KDE_CAPABILITIES, KDE_NATIVE_COUNT
from kde.kde_native_host import KDEHostKernels
from kde.kde_native_device import KDEDeviceKernels
# Hdbscan (28)
from hdbscan.hdbscan_member import hdbscan_member_v2, HDB_ROUTE_HOST
from core.hdbscan_fit_api import HdbscanFitDriver, HDBSCAN_FIT_COUNT, HDBSCAN_FIT_HOST
from hdbscan.native_fit_host import hdbscan_fit_host_v1
from hdbscan.native_fit_device import hdbscan_fit_device_v1
# Hierarchy (29)
from hierarchy.hierarchy_member import hierarchy_member_v2
from hierarchy.solver_descriptor_schema import HIERARCHY_SOLVER_OPERATIONS
from hierarchy.solver_descriptor_host import hierarchy_solver_host_v1
from hierarchy.solver_descriptor_device import hierarchy_solver_device_v1
from hierarchy.cluster_descriptor_schema import HIERARCHY_CLUSTER_OPERATIONS
from hierarchy.cluster_descriptor_host import hierarchy_cluster_host_v1
from hierarchy.cluster_descriptor_device import hierarchy_cluster_device_v1
from core.agglo_native_state import AggloOptions
# Spectral (30)
from spectral.spectral_member import spectral_member_v2
from core.spectral_native_api import SpectralDriver, SPECTRAL_CAPABILITIES, SPECTRAL_NATIVE_COUNT, SPECTRAL_CAP_DENSE
from spectral.spectral_native_provider import spectral_native_v1
from spectral.spectral_native_host import SpectralHostKernels
from spectral.spectral_native_device import SpectralDeviceKernels
from core.spectral_assignment_api import spectral_assign_native_v1, SPECTRAL_ASSIGN_COUNT
from x_cluster.spectral_assignment_host import SpectralAssignmentHost
from x_cluster.spectral_assignment_device import SpectralAssignmentDevice
from core.spectral_preparation_api import spectral_preparation_native_v1, SPECTRAL_PREPARATION_COUNT
from core.spectral_preparation_host import SpectralPreparationHost
from core.spectral_preparation_device import SpectralPreparationDevice
from x_decomp.descriptor_schema import XD_OPERATION_COUNT
from x_decomp.descriptor_host import x_decomp_host_v1
from x_decomp.descriptor_device import x_decomp_device_v1

#: The families this file routes, for the resolver's refusal words (core/member_route_resolve.mojo
#: MEMBER_ROUTE_FAMILIES: the orchestrator appends this text there so tools/ops/gen_member_schema.py reads them routed).
comptime FAM2D_ROUTE_FAMILIES = "Neighbors (11), XNeighbors (12), XCluster (25), Mixture (26), Density (27), Hdbscan (28), Hierarchy (29), Spectral (30)"

# The XCluster kinds whose third slot differs (x_cluster/xcluster_member.mojo:241, :243 `_KIND_OPTICS`, `_KIND_BGMM`).
comptime _XCLUSTER_KIND_OPTICS = 3
comptime _XCLUSTER_KIND_BGMM = 5
# The Density kinds (dbscan/density_member.mojo: 0 KernelDensity, 1 DBSCAN).
comptime _DENSITY_KIND_KDE = 0
comptime _DENSITY_KIND_DBSCAN = 1


def fam2d_route_serves(family: Int) -> Bool:
    """Whether this file routes `family` on this library's column (the eight families of the module note)."""
    return (family == MEMBER_FAMILY_NEIGHBORS or family == MEMBER_FAMILY_XNEIGHBORS
            or family == MEMBER_FAMILY_XCLUSTER or family == MEMBER_FAMILY_MIXTURE
            or family == MEMBER_FAMILY_DENSITY or family == MEMBER_FAMILY_HDBSCAN
            or family == MEMBER_FAMILY_HIERARCHY or family == MEMBER_FAMILY_SPECTRAL)


def fam2d_route_needs_kind(family: Int) -> Bool:
    """Whether the family's route depends on the estimator's kind (module note: Density's entry, XCluster's third)."""
    return family == MEMBER_FAMILY_DENSITY or family == MEMBER_FAMILY_XCLUSTER


def fam2d_route_refusal(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The refusal text of a request this file cannot route, or "" when it can: the device, vendor and mode rule of
    core/member_route_rule.mojo in `member_route_refusal`'s order, then a kind-dependent family asked without its
    kind. No state, no call; the success path builds nothing."""
    if not fam2d_route_serves(family):
        return ("NotImplementedError: mojolearn core: the " + member_family_name(family) + " member family ("
            + String(family) + ") is not one of the routes of core/member_route_rows_fam2d.mojo: "
            + FAM2D_ROUTE_FAMILIES)
    var refusal = member_route_device_refusal(device)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_vendor_refusal(vendor)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_mode_refusal(mode)
    if refusal.byte_length() > 0:
        return refusal^
    if kind < 0 and fam2d_route_needs_kind(family):
        return ("ValueError: mojolearn core: the " + member_family_name(family) + " member family's route depends "
            + "on the estimator's kind (core/member_route_rows_fam2d.mojo `fam2d_route_kind`), and none was given")
    return String("")


def _member_of(family: Int) -> MemberRef:
    """The family's member entry (the member file each family's images publish), capabilities 0."""
    if family == MEMBER_FAMILY_NEIGHBORS:
        return MemberRef(EntryRef(neighbors_member_v2, 0), 0)
    if family == MEMBER_FAMILY_XNEIGHBORS:
        return MemberRef(EntryRef(xneighbors_member_v2, 0), 0)
    if family == MEMBER_FAMILY_XCLUSTER:
        return MemberRef(EntryRef(xcluster_member_v2, 0), 0)
    if family == MEMBER_FAMILY_MIXTURE:
        return MemberRef(EntryRef(mixture_member_v2, 0), 0)
    if family == MEMBER_FAMILY_DENSITY:
        return MemberRef(EntryRef(density_member_v2, 0), 0)
    if family == MEMBER_FAMILY_HDBSCAN:
        return MemberRef(EntryRef(hdbscan_member_v2, 0), 0)
    if family == MEMBER_FAMILY_HIERARCHY:
        return MemberRef(EntryRef(hierarchy_member_v2, 0), 0)
    return MemberRef(EntryRef(spectral_member_v2, 0), 0)


def _slots[host: Bool](mut route: DeviceRoute, family: Int, kind: Int) raises:
    """The column's slots: `host` the CPU column (the host images' entries), else the GPU column (the GPU images'
    entries); module note. Instantiated once, with MEMBER_ROUTE_COLUMN_HOST: the other column's names are discarded at
    compile time (a host build would elaborate the device kernels: "target 'unknown' is not supported by this
    build"; checks/native_tests/spectral_member_scope.mojo guards them the same way)."""
    comptime if host:
        _host_slots(route, family, kind)
    else:
        _device_slots(route, family, kind)


@always_inline
def _host_slots(mut route: DeviceRoute, family: Int, kind: Int) raises:
    """The CPU column's slots (the host images' entries; module note). Reached only from `_slots[True]`."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if family == MEMBER_FAMILY_NEIGHBORS:
        route.entry = EntryRef(neighbors_ops_host_v1, entry_ref_word(m, v, NB_OPERATION_COUNT))
    elif family == MEMBER_FAMILY_XNEIGHBORS:
        route.entry = EntryRef(xn_native_host_v1, entry_ref_word(m, v, XN_OPERATION_COUNT))
    elif family == MEMBER_FAMILY_XCLUSTER:
        route.entry = EntryRef(kmeans_variants_host_v1, entry_ref_word(m, v, KMEANS_VARIANTS_COUNT))
        route.flags = KMeansVariantsDriver(route.entry.call).metadata(VARIANTS_CAPABILITIES)
        route.second = EntryRef(cluster_centroid_fit_host_v1, entry_ref_word(m, v, CENTROID_FIT_COUNT))
        route.has_second = True
        if kind == _XCLUSTER_KIND_OPTICS:
            route.third = EntryRef(optics_fit_host_v1, entry_ref_word(m, v, OPTICS_FIT_COUNT))
            route.has_third = True
        elif kind == _XCLUSTER_KIND_BGMM:
            route.third = EntryRef(bgmm_native_host_v1, entry_ref_word(m, v, BGMM_NATIVE_COUNT))
            route.has_third = True
    elif family == MEMBER_FAMILY_MIXTURE:
        route.entry = EntryRef(gmm_native_host_v1, entry_ref_word(m, v, MIXTURE_NATIVE_COUNT))
        route.flags = GmmDriver(route.entry.call).metadata(MIXTURE_NATIVE_CAPABILITIES)
    elif family == MEMBER_FAMILY_DENSITY:
        if kind == _DENSITY_KIND_KDE:
            route.entry = EntryRef(kde_native_v1[KDEHostKernels], entry_ref_word(m, v, KDE_NATIVE_COUNT))
            route.flags = KDENativeDriver(route.entry.call).metadata(KDE_CAPABILITIES)
        else:
            route.entry = EntryRef(dbscan_native_v1[DBSCANHostKernels], entry_ref_word(m, v, DBSCAN_NATIVE_COUNT))
            route.flags = DBSCANNativeDriver(route.entry.call).metadata(DBSCAN_CAPABILITIES)
    elif family == MEMBER_FAMILY_HDBSCAN:
        route.entry = EntryRef(hdbscan_fit_host_v1, entry_ref_word(m, v, HDBSCAN_FIT_COUNT))
        route.flags = HDB_ROUTE_HOST if HdbscanFitDriver(route.entry.call).metadata(HDBSCAN_FIT_HOST) != 0 else 0
    elif family == MEMBER_FAMILY_HIERARCHY:
        route.entry = EntryRef(dbscan_native_v1[DBSCANHostKernels], entry_ref_word(m, v, DBSCAN_NATIVE_COUNT))
        route.flags = DBSCANNativeDriver(route.entry.call).metadata(DBSCAN_CAPABILITIES)
        route.second = EntryRef(hierarchy_solver_host_v1, entry_ref_word(m, v, HIERARCHY_SOLVER_OPERATIONS))
        route.has_second = True
        route.third = EntryRef(hierarchy_cluster_host_v1, entry_ref_word(m, v, HIERARCHY_CLUSTER_OPERATIONS))
        route.has_third = True
        route.fourth = EntryRef(xn_native_host_v1, entry_ref_word(m, v, XN_OPERATION_COUNT))
        route.has_fourth = True
    else:
        route.entry = EntryRef(spectral_native_v1[SpectralHostKernels], entry_ref_word(m, v, SPECTRAL_NATIVE_COUNT))
        route.second = route.entry
        route.has_second = True
        route.flags = SpectralDriver(route.entry.call).metadata(SPECTRAL_CAPABILITIES)
        route.third = EntryRef(spectral_assign_native_v1[SpectralAssignmentHost],
            entry_ref_word(m, v, SPECTRAL_ASSIGN_COUNT))
        route.has_third = True
        route.fourth = EntryRef(spectral_preparation_native_v1[SpectralPreparationHost],
            entry_ref_word(m, v, SPECTRAL_PREPARATION_COUNT))
        route.has_fourth = True
        route.fifth = EntryRef(x_decomp_host_v1, entry_ref_word(m, v, XD_OPERATION_COUNT))
        route.has_fifth = True


@always_inline
def _device_slots(mut route: DeviceRoute, family: Int, kind: Int) raises:
    """The GPU column's slots (the GPU images' entries; module note). Reached only from `_slots[False]`, in a GPU
    build: a host build would elaborate the device kernels ("target 'unknown' is not supported by this build")."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if family == MEMBER_FAMILY_NEIGHBORS:
        route.entry = EntryRef(neighbors_ops_device_v1, entry_ref_word(m, v, NB_OPERATION_COUNT))
    elif family == MEMBER_FAMILY_XNEIGHBORS:
        route.entry = EntryRef(xn_native_device_v1, entry_ref_word(m, v, XN_OPERATION_COUNT))
        comptime if m == 0 and OCSVM_CLS2_RES:
            # OneClassSVM's resident solve on a FAST device image (the module's `ocsvm_resident_native_api_v1`,
            # bindings/_mojolearn_x_neighbors.mojo:1043-1050, exported as `x_neighbors_ocsvm_resident` under
            # OCSVM_CLS2_RES: bindings/member_xneighbors_boundary_door.mojo:305-318); no other kind reads `second`
            # but KernelPCA, which is c_pending (core/xneighbors_member.mojo:1892, :2100)
            route.second = EntryRef(OcResidentAPI[OcDeviceResident].entry, entry_ref_word(m, v, OCSVM_RESIDENT_COUNT))
            route.has_second = True
    elif family == MEMBER_FAMILY_XCLUSTER:
        route.entry = EntryRef(kmeans_variants_device_v1, entry_ref_word(m, v, KMEANS_VARIANTS_COUNT))
        route.flags = KMeansVariantsDriver(route.entry.call).metadata(VARIANTS_CAPABILITIES)
        route.second = EntryRef(cluster_centroid_fit_device_v1, entry_ref_word(m, v, CENTROID_FIT_COUNT))
        route.has_second = True
        if kind == _XCLUSTER_KIND_OPTICS:
            route.third = EntryRef(optics_fit_device_v1, entry_ref_word(m, v, OPTICS_FIT_COUNT))
            route.has_third = True
        elif kind == _XCLUSTER_KIND_BGMM:
            route.third = EntryRef(bgmm_native_device_v1, entry_ref_word(m, v, BGMM_NATIVE_COUNT))
            route.has_third = True
    elif family == MEMBER_FAMILY_MIXTURE:
        route.entry = EntryRef(gmm_native_device_v1, entry_ref_word(m, v, MIXTURE_NATIVE_COUNT))
        route.flags = GmmDriver(route.entry.call).metadata(MIXTURE_NATIVE_CAPABILITIES)
    elif family == MEMBER_FAMILY_DENSITY:
        if kind == _DENSITY_KIND_KDE:
            route.entry = EntryRef(kde_native_v1[KDEDeviceKernels], entry_ref_word(m, v, KDE_NATIVE_COUNT))
            route.flags = KDENativeDriver(route.entry.call).metadata(KDE_CAPABILITIES)
        else:
            route.entry = EntryRef(dbscan_native_v1[DBSCANDeviceKernels], entry_ref_word(m, v, DBSCAN_NATIVE_COUNT))
            route.flags = DBSCANNativeDriver(route.entry.call).metadata(DBSCAN_CAPABILITIES)
    elif family == MEMBER_FAMILY_HDBSCAN:
        route.entry = EntryRef(hdbscan_fit_device_v1, entry_ref_word(m, v, HDBSCAN_FIT_COUNT))
        route.flags = HDB_ROUTE_HOST if HdbscanFitDriver(route.entry.call).metadata(HDBSCAN_FIT_HOST) != 0 else 0
    elif family == MEMBER_FAMILY_HIERARCHY:
        route.entry = EntryRef(dbscan_native_v1[DBSCANDeviceKernels], entry_ref_word(m, v, DBSCAN_NATIVE_COUNT))
        route.flags = DBSCANNativeDriver(route.entry.call).metadata(DBSCAN_CAPABILITIES)
        route.second = EntryRef(hierarchy_solver_device_v1, entry_ref_word(m, v, HIERARCHY_SOLVER_OPERATIONS))
        route.has_second = True
        route.third = EntryRef(hierarchy_cluster_device_v1, entry_ref_word(m, v, HIERARCHY_CLUSTER_OPERATIONS))
        route.has_third = True
        route.fourth = EntryRef(xn_native_device_v1, entry_ref_word(m, v, XN_OPERATION_COUNT))
        route.has_fourth = True
    else:
        route.entry = EntryRef(spectral_native_v1[SpectralDeviceKernels], entry_ref_word(m, v, SPECTRAL_NATIVE_COUNT))
        route.second = route.entry
        route.has_second = True
        route.flags = SpectralDriver(route.entry.call).metadata(SPECTRAL_CAPABILITIES)
        route.third = EntryRef(spectral_assign_native_v1[SpectralAssignmentDevice],
            entry_ref_word(m, v, SPECTRAL_ASSIGN_COUNT))
        route.has_third = True
        route.fourth = EntryRef(spectral_preparation_native_v1[SpectralPreparationDevice],
            entry_ref_word(m, v, SPECTRAL_PREPARATION_COUNT))
        route.has_fourth = True
        route.fifth = EntryRef(x_decomp_device_v1, entry_ref_word(m, v, XD_OPERATION_COUNT))
        route.has_fifth = True


def fam2d_route_kind(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a `family` member of `kind` on this library's column: `plan.family`, `plan.kind`, `plan.member`
    (the family's member entry, capabilities 0) and `plan.route` (its kernel entries, the library's mode and vendor
    words, the family's slots and capability flags); params, devices, scope and pins are the caller's. `kind` -1:
    none named (refused for a kind-dependent family). Raises `fam2d_route_refusal`'s words otherwise."""
    var refusal = fam2d_route_refusal(family, kind, device, mode, vendor)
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
    _slots[MEMBER_ROUTE_COLUMN_HOST](route, family, kind)
    plan.member = _member_of(family)
    plan.route = route
    return plan^


def fam2d_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """`member_route`'s signature and meaning for this file's families (no kind: refused for Density and XCluster,
    whose route needs it; `fam2d_route_kind`)."""
    return fam2d_route_kind(family, -1, device, mode, vendor)


@always_inline
def _grow(mut words: List[Float64], count: Int):
    """`words` at least `count` long (the member's NEW layout ends in words the schema does not pack: reserved and
    image words, 0 unless written below)."""
    while len(words) < count:  # small-loop(at most a handful of trailing NEW words, once per construction)
        words.append(0.0)


def _xn_capabilities(plan: MemberPlan) raises -> Int:
    """The x_neighbors entry's capability word (the "capabilities" operation the Python doors read once per image:
    bindings/x_neighbors_admission_pyapi_door.mojo:58, bindings/nearest_centroid_provider_unpack.mojo:27-37)."""
    var a: Array[Int, 0] = []
    var p: Array[Int, 0] = []
    var f: Array[Float64, 0] = []
    return XnDriver(plan.route.entry.call).run("capabilities", a, p, f)


def fam2d_route_words(family: Int, kind: Int, plan: MemberPlan, mut words: List[Float64]) raises:
    """The NEW words a member of (`family`, `kind`) reads from its IMAGE, written into the schema's packed `words`
    once per construction (spec C20, route words): what the Python door reads from the loaded binding, here from the
    library's own compile-time probes and entries (`plan` is `fam2d_route_kind`'s). Words the door takes from a
    Python A/B table (LocalOutlierFactor / KNNImputer / LabelPropagation `unfused_knn`, `uncompact_impute`: env
    switches, off by default, bindings/mojolearn/_neighbors_common.py:65-67) stay 0, their default. Every other
    family of this file reads no image word."""
    if family == MEMBER_FAMILY_XNEIGHBORS:
        if kind == XNEIGHBORS_KIND_NEAREST_CENTROID:
            # [4] fused, [5] wide: the entry's capability bits 32 / 128 (bindings/nearest_centroid_provider_unpack.mojo:59-60,
            # bindings/member_xneighbors_boundary_door.mojo:209, :653-654)
            _grow(words, 6)
            var caps = _xn_capabilities(plan)
            words[4] = 1.0 if (caps & 32) != 0 else 0.0
            words[5] = 1.0 if (caps & 128) != 0 else 0.0
        elif kind == XNEIGHBORS_KIND_OCSVM:
            # [9] solve, [10] fast tier, [11] fused labels (bindings/member_xneighbors_boundary_door.mojo:300-324); a
            # precomputed kernel ([13] 1) keeps the Gram solve its schema form packs (:275-284).
            _grow(words, 14)
            if words[13] == 0.0:
                comptime if MEMBER_ROUTE_MODE == 1:
                    # IDENTICAL: the door's admitted snapshot (no module: `_fast_tier_native` False; the descriptor's
                    # resident solve when capability bit 1; fused labels bit 16: bindings/svc_ocsvm_boundary_unpack.mojo:
                    # 82-84, :227-230, bindings/x_neighbors_descriptor_pyapi_door.mojo:20-21)
                    var caps = _xn_capabilities(plan)
                    words[9] = Float64(OC_SOLVE_DESCRIPTOR) if (caps & 1) != 0 else Float64(OC_SOLVE_GRAM)
                    words[10] = 0.0
                    words[11] = 1.0 if (caps & 16) != 0 else 0.0
                else:
                    # FAST (a device image: the CPU column has no fast library): the module's own path, the fast tier,
                    # its resident solve where OCSVM_CLS2_RES exports it (the route's `second`, `_device_slots`), the
                    # `x_neighbors_ocsvm_labels` export every image carries (bindings/_mojolearn_x_neighbors.mojo:1174)
                    words[9] = Float64(OC_SOLVE_RESIDENT) if plan.route.has_second else Float64(OC_SOLVE_GRAM)
                    words[10] = 1.0
                    words[11] = 1.0
        elif kind == XNEIGHBORS_KIND_PCS:
            _grow(words, 7)  # [6] reserved (core/xneighbors_member.mojo:3824)
        elif kind == XNEIGHBORS_KIND_ACHI2 or kind == XNEIGHBORS_KIND_SCHI2:
            # [4] AdditiveChi2Sampler's device scan (kfeat bit 1) / SkewedChi2Sampler's one-call transform (kfeat bit
            # 4): read on the FAST tier of a device image exporting `x_neighbors_kfeat_flags` (XN_KFEAT_ANY), else 0
            # (bindings/neighbors_semi_native_door.mojo:159-166, bindings/_mojolearn_x_neighbors.mojo:1182-1183)
            _grow(words, 5)
            var flags = 0
            comptime if not MEMBER_ROUTE_COLUMN_HOST and MEMBER_ROUTE_MODE == 0 and XN_KFEAT_ANY:
                flags = kfeat_flags()
            var bit = 1 if kind == XNEIGHBORS_KIND_ACHI2 else 4
            words[4] = 1.0 if (flags & bit) != 0 else 0.0
        elif kind == XNEIGHBORS_KIND_IMPUTER:
            # [9] lean: the device image's `x_neighbors_nc_fit_lean` export (the host image has none: 0)
            # (bindings/member_xneighbors_boundary_door.mojo:461-467, bindings/_mojolearn_x_neighbors.mojo:1156)
            _grow(words, 10)
            var lean = 0
            comptime if not MEMBER_ROUTE_COLUMN_HOST:
                lean = nc_fit_lean()
            words[9] = 1.0 if lean != 0 else 0.0
        elif kind == XNEIGHBORS_KIND_SVGP:
            _grow(words, 10)  # [6] reserved, [7..9] the inducing points (0: picked from X) (core/xneighbors_member.mojo:3841)
    elif family == MEMBER_FAMILY_SPECTRAL:
        # [11] the fit entry serves a dense affinity (SPECTRAL_CAP_DENSE of the fit entry's capability word, which is
        # the route's: one entry here) (bindings/member_spectral_boundary_door.mojo:231, :297; spectral/spectral_member.mojo:394)
        _grow(words, 12)
        words[11] = 1.0 if (plan.route.flags & SPECTRAL_CAP_DENSE) != 0 else 0.0
    elif family == MEMBER_FAMILY_HIERARCHY:
        # [2] `_fast_mst(0)` on the solver route: requested fast on macOS (bindings/cfb_agglo_validate_unpack.mojo:86-94,
        # bindings/member_hierarchy_boundary_door.mojo:269): a fast library on the Metal column (the CPU column never
        # runs fast: core/device_route.mojo `device_route_plan`)
        _grow(words, 10)
        var fast = False
        comptime if MEMBER_ROUTE_MODE == 0 and MEMBER_ROUTE_VENDOR == VENDOR_METAL:
            var options = AggloOptions(Int(words[3]), Int(words[4]), words[5] != 0.0, words[6] != 0.0,
                words[7] != 0.0, words[8] != 0.0, Int(words[9]))
            fast = options.solver_route()
        words[2] = 1.0 if fast else 0.0

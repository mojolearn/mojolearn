# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
                       (word XN_OPERATION_COUNT: bindings/member_xneighbors_boundary_door.mojo:205); THE KIND DECIDES
                       the other slots: KernelPCA (3) second kpca_native_v1[KPCAEigenKernels[<the x_decomp image's
                       column kernels>]] (KPCA_NATIVE_COUNT), third x_decomp_host_v1 / x_decomp_device_v1, the
                       eigensolver and reduction entries of the x_decomp image (bindings/kpca_native_door.mojo:227-252
                       `kpca_member_route`; the image's tables: bindings/_mojolearn_x_decomp_host.mojo:54, :77-81,
                       bindings/_mojolearn_x_decomp.mojo:98, :129-134), fourth the kernel methods provider of the
                       column (km_host_v1 / km_native_v1: fit_inverse_transform's pre-image map, lane w7-core);
                       OneClassSVM (2) on a FAST device library
                       second the module's resident solve (below); every other kind entry only
  XCLUSTER 25          entry kmeans_variants_host_v1, flags VARIANTS_CAPABILITIES;   kmeans_variants_device_v1 ...
                       second cluster_centroid_fit_host_v1 (MeanShift, AffinityPropagation);
                       third optics_fit_host_v1 (OPTICS, kind 3) or bgmm_native_host_v1 (BayesianGaussianMixture,
                       kind 5, with fourth gmm_native_host_v1 / gmm_native_device_v1 for its sample), harmony_host_v1 (Harmony, kind 6), flowsom_host_v1 (SelfOrganizingMap 7, FlowSOM 8;
                       lane M-XCL, pass 3: the entries bindings/harmony_native_door.mojo / flowsom_native_door.mojo
                       connect): THE KIND DECIDES THE THIRD SLOT (bindings/member_xcluster_boundary_door.mojo:107-139,
                       :369-373, :469-475)
  MIXTURE 26           entry gmm_native_host_v1, flags MIXTURE_NATIVE_CAPABILITIES   gmm_native_device_v1
                       (bindings/member_mixture_boundary_door.mojo:94-98); third bgmm_native_host_v1 /
                       bgmm_native_device_v1 and fourth the x_cluster member entry xcluster_member_v2: GaussianMixture's
                       option route (lane P3-M-MIX, mixture/mixture_member.mojo; the Python door's `gmm_ext_public_fit`)
  DENSITY 27           KernelDensity (0): entry kde_native_v1[KDEHostKernels], flags KDE_CAPABILITIES;
                       DBSCAN (1): entry dbscan_native_v1[DBSCANHostKernels], flags DBSCAN_CAPABILITIES:
                       THE KIND DECIDES THE ENTRY (bindings/member_density_boundary_door.mojo:176-196, :234-260)
  HDBSCAN 28           entry hdbscan_fit_host_v1, flags HDB_ROUTE_HOST from HDBSCAN_FIT_HOST   hdbscan_fit_device_v1
                       (bindings/hdbscan_fit_boundary_unpack.mojo:199-245); second = the query provider
                       (hdbscan_query_host_v1 / hdbscan_query_device_v1), read by the member's C form (lane M-HDB)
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
schema, no route change. THE KIND (lane afam2-d): Density, XCluster and XNeighbors need the estimator's kind, so
`fam2d_route` takes it: the signature `member_route` takes once the wiring lane gives it the kind
(member_route(family, kind, device, mode, vendor); ~/mojolearn-evidence/briefs-20261205/afam2-d-RESULT.md "THE KIND
GAP: the design"). A named state's kind is its schema estimator's (`e.kind`); a state made from raw NEW words names
it in NEW word 0 (`fam2d_new_kind`). kind -1 (none named) is refused for those three families in words. Every
other family here routes every kind with one row. The route is resolved ONCE per state, at its construction, and
kept with the state (the design above); nothing here runs per call, per fit or per row.

THE GPU PATH: the device entries upload the caller's host buffers themselves, once per call, on their process-lifetime
contexts, as under the Python doors; no host step is added; a family is never routed to a CPU entry on a GPU column.
The model-selection stores a GPU door puts in `route.second` (Mixture, Density: `family_store_route`) serve a fold
scope only; the C library's searches open one (ensemble/ensemble_member.mojo `_fit_search`, core/resident_scope.mojo),
so a GPU column's Mixture and Density rows carry them (lane w76-route-sweep, 2026-12-14; `_device_slots`).

`fast`: a fast library compiles these same entries in fast mode (the fast tier is compile-time relaxations inside
the same kernels: docs/plans/FAST_PASS_CLASSICAL_2026-12-02.tsv rows kmeans, dbscan, spectral, optics, bgmm, lof,
svgp, hdbscan / linkage); an identical library answers `fast` with its identical kernels (core/member_route_rule.mojo).

THE COLUMNS: every family here has its device entries in every GPU column's image, Metal included: the device
groups of bindings/merged_groups.json (fast :169-178, identical :326-335) hold _mojolearn_mixture, _mojolearn_hdbscan,
_mojolearn_linkage, _mojolearn_density, _mojolearn_x_cluster, _mojolearn_x_neighbors and _mojolearn_spectral; on macOS
those groups compile for the Apple GPU (bindings/merged_build.sh:24-41: the DEFAULT-class files take
MOJOLEARN_APPLE_ACCELERATOR, metal:1 in the release, tools/bincache.py MACOS_RELEASE_COMPILE_ENV; `darwin_metal1`
only moves a member into the <stem>_m1 file with its own --target-accelerator metal:1), and each image publishes its
entries under the compiled vendor (e.g. bindings/_mojolearn_mixture.mojo:92 `device_vendor_code(COMPILED_VENDOR)`).
So no column refuses a family here.

Cost: resolution is a metadata operation (a few word writes and at most two capability calls of a compiled entry, as
the KMeans row makes), serial by nature, never per row; once per state (THE KIND above). `fam2d_route_words` runs
once per construction.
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
# the metrics store table of the SpectralClustering member's resident scope (lane w74-tables)
from metrics.metrics_store_ref import metrics_store_find
from core.seam_metrics_store import seam_metrics_store_publish
# Neighbors (11)
from cluster.neighbors_member import neighbors_member_v2
from neighbors.neighbors_entry_table import NB_OPERATION_COUNT
# the neighbors and x_neighbors entries, handed out by the nbr stack (inlined in the single library; the nbr unit's in a
# split build)
from neighbors.seam_entries import (
    nbr_neighbors_host_entry, nbr_neighbors_device_entry, nbr_xn_host_entry, nbr_xn_device_entry,
    nbr_oc_resident_device_entry,
)
from cluster.member_route_rows_p3nbr import p3nbr_host_slots, p3nbr_device_slots
# XNeighbors (12): the host and the device files each define `xn_native_v1`
from cluster.xneighbors_member import (
    xneighbors_member_v2, XNEIGHBORS_KIND_NEAREST_CENTROID, XNEIGHBORS_KIND_OCSVM, XNEIGHBORS_KIND_PCS,
    XNEIGHBORS_KIND_ACHI2, XNEIGHBORS_KIND_SCHI2, XNEIGHBORS_KIND_IMPUTER, XNEIGHBORS_KIND_SVGP,
    XNEIGHBORS_KIND_KERNEL_PCA, XNEIGHBORS_KIND_LABEL_PROPAGATION, XNEIGHBORS_KIND_LABEL_SPREADING,
    XNEIGHBORS_KIND_LOF,
)
# KernelPCA's eigensolver and reduction entries (the forms checks/native_tests/kpca_native.mojo:39-50, :298, :311
# compiles on both columns): the linalg stack's coarse entries (x_decomp/seam_linalg.mojo, sub-lane split-stack-linalg:
# once per route; a split build asks the linalg unit), as is the x_decomp table below
from x_decomp.kpca_native_api import KPCA_NATIVE_COUNT
from x_decomp.seam_linalg import seam_kpca_eigen, seam_xd_table
from x_neighbors.kapprox_dev import XN_KPCA_RESIDENT
# KernelPCA's fourth slot (lane w7-core): the kernel methods provider of this column, whose KernelRidge fit and predict
# are the pre-image map of fit_inverse_transform=True (kernel_methods/seam_km.mojo; once per route)
from kernel_methods.seam_km import seam_km_table
from kernel_methods.descriptor_schema import KERNEL_METHOD_OPERATIONS
from x_neighbors.descriptor_schema import XN_OPERATION_COUNT
from x_neighbors.kfeat_words import kfeat_flags, XN_KFEAT_ANY
from x_neighbors.nan_cells_words import nc_fit_lean
from neighbors.neighbors_native_driver import XnDriver
from svm.svc_ocsvm_native_run import OC_SOLVE_GRAM, OC_SOLVE_RESIDENT, OC_SOLVE_DESCRIPTOR
from svm.ocsvm_resident_api import OCSVM_RESIDENT_COUNT
# OneClassSVM's resident solve: its entry handed out by the nbr stack (neighbors/seam_entries.mojo, once per route), its
# switch word from the leaf x_neighbors/ocsvm_words.mojo (lane untangle2-map)
from x_neighbors.ocsvm_words import OCSVM_CLS2_RES
# OneClassSVM's weighted support map (`route.third`, lane w81-logistic-fold): the GPU labels image's gather, named only in
# the GPU branch (`_device_slots`)
from core.labels_native_device import labels_device_native_v2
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
# (the x_cluster images' `harmony_native_api_v1` / `flowsom_native_api_v1` tables' one entry each)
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
# THE RESIDENT STORES of a GPU column's Mixture and Density rows (`route.second`; lane w76-route-sweep): named only in
# the GPU branch (`_device_slots`)
from mixture.mixture_native_api import MIXTURE_CAP_DEV_STORE
from mixture.mixture_store import mixture_store_v1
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
# Spectral (30)
from spectral.spectral_member import spectral_member_v2
from spectral.spectral_native_api import SpectralDriver, SPECTRAL_CAPABILITIES, SPECTRAL_NATIVE_COUNT, SPECTRAL_CAP_DENSE
from spectral.spectral_native_provider import spectral_native_v1
from spectral.spectral_native_host import SpectralHostKernels
from spectral.spectral_native_device import SpectralDeviceKernels
from x_cluster.spectral_assignment_api import spectral_assign_native_v1, SPECTRAL_ASSIGN_COUNT
from x_cluster.spectral_assignment_host import SpectralAssignmentHost
from x_cluster.spectral_assignment_device import SpectralAssignmentDevice
from spectral.spectral_preparation_api import spectral_preparation_native_v1, SPECTRAL_PREPARATION_COUNT
from spectral.spectral_preparation_host import SpectralPreparationHost
from spectral.spectral_preparation_device import SpectralPreparationDevice
from x_decomp.descriptor_schema import XD_OPERATION_COUNT

#: The families this file routes, for the resolver's refusal words (core/member_route_resolve.mojo
#: MEMBER_ROUTE_FAMILIES: the orchestrator appends this text there so tools/ops/gen_member_schema.py reads them routed).
comptime FAM2D_ROUTE_FAMILIES = "Neighbors (11), XNeighbors (12), XCluster (25), Mixture (26), Density (27), Hdbscan (28), Hierarchy (29), Spectral (30)"

#: A route asked with no kind (refused for a kind-dependent family) and a refusal CHECK that names no estimator (the
#: kind rule skipped: C `mojolearn_member_route_check`, which asks only whether the family routes on this column).
#: The wiring design gives core/member_route_resolve.mojo the same two words (MEMBER_ROUTE_KIND_NONE / _ANY).
comptime FAM2D_KIND_NONE = -1
comptime FAM2D_KIND_ANY = -2

# The XCluster kinds whose third slot differs (x_cluster/xcluster_member.mojo:241, :243 `_KIND_OPTICS`, `_KIND_BGMM`).
comptime _XCLUSTER_KIND_OPTICS = 3
comptime _XCLUSTER_KIND_BGMM = 5
comptime _XCLUSTER_KIND_HARMONY = 6
comptime _XCLUSTER_KIND_SOM = 7
comptime _XCLUSTER_KIND_FLOWSOM = 8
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
    """Whether the family's route depends on the estimator's kind (module note: Density's entry, XCluster's third,
    XNeighbors' second and third)."""
    return family == MEMBER_FAMILY_DENSITY or family == MEMBER_FAMILY_XCLUSTER or family == MEMBER_FAMILY_XNEIGHBORS


def fam2d_new_kind(family: Int, params: Int, count: Int) -> Int:
    """The kind a state made from raw NEW words names (C `mojolearn_member_new`, the Mojo API's `Member(family,
    params)`): NEW word 0 of a kind-dependent family (dbscan/density_member.mojo:909-911, x_cluster/xcluster_member.mojo
    "[0] kind", core/xneighbors_member.mojo "[0] kind"); -1 for any other family or no words (`fam2d_route` then
    refuses a kind-dependent family in words). `params` is the address of `count` float64 words. Once per
    construction."""
    if not fam2d_route_needs_kind(family) or params == 0 or count < 1:
        return FAM2D_KIND_NONE
    return Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=params)[])


def fam2d_route_refusal(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The refusal text of a request this file cannot route, or "" when it can: the device, vendor and mode rule of
    core/member_route_rule.mojo in `member_route_refusal`'s order, then a kind-dependent family asked without its
    kind (FAM2D_KIND_NONE; FAM2D_KIND_ANY skips that rule). No state, no call; the success path builds nothing."""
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
    if kind == FAM2D_KIND_NONE and fam2d_route_needs_kind(family):
        return ("ValueError: mojolearn core: the " + member_family_name(family) + " member family's route depends "
            + "on the estimator's kind (NEW word 0), and none was given")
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


@always_inline
def _host_slots(mut route: DeviceRoute, family: Int, kind: Int) raises:
    """The CPU column's slots (the host images' entries; module note). Called only under `comptime if
    MEMBER_ROUTE_COLUMN_HOST` in `fam2d_route`, the resolver's own form (core/member_route_resolve.mojo:135)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if family == MEMBER_FAMILY_NEIGHBORS:
        route.entry = EntryRef(nbr_neighbors_host_entry(), entry_ref_word(m, v, NB_OPERATION_COUNT))
        p3nbr_host_slots(route, kind)  # lane M-NBR: the radius sort and the ANN kinds' slots
    elif family == MEMBER_FAMILY_XNEIGHBORS:
        route.entry = EntryRef(nbr_xn_host_entry(), entry_ref_word(m, v, XN_OPERATION_COUNT))
        if kind == XNEIGHBORS_KIND_LOF:
            # lane w849: the neighbours provider of its search under another metric (cluster/xneighbors_member.mojo THE
            # METRIC'S SEARCH)
            route.second = EntryRef(nbr_neighbors_host_entry(), entry_ref_word(m, v, NB_OPERATION_COUNT))
            route.has_second = True
        elif kind == XNEIGHBORS_KIND_KERNEL_PCA:
            # the host x_decomp image's eigensolver and reduction (bindings/_mojolearn_x_decomp_host.mojo:54, :77-81):
            # the linalg stack's entries of this column (once per route)
            route.second = EntryRef(seam_kpca_eigen(), entry_ref_word(m, v, KPCA_NATIVE_COUNT))
            route.has_second = True
            route.third = EntryRef(seam_xd_table(), entry_ref_word(m, v, XD_OPERATION_COUNT))
            route.has_third = True
            route.fourth = EntryRef(seam_km_table(), entry_ref_word(m, v, KERNEL_METHOD_OPERATIONS))
            route.has_fourth = True
    elif family == MEMBER_FAMILY_XCLUSTER:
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
    elif family == MEMBER_FAMILY_MIXTURE:
        route.entry = EntryRef(gmm_native_host_v1, entry_ref_word(m, v, MIXTURE_NATIVE_COUNT))
        route.flags = GmmDriver(route.entry.call).metadata(MIXTURE_NATIVE_CAPABILITIES)
        # GaussianMixture's OPTION ROUTE (lane P3-M-MIX; mixture/mixture_member.mojo module docstring): the x_cluster
        # member's kind 5 in plain mode, run by the mixture member through the x_cluster member entry (fourth) on the
        # BGMM entry (third), the Python door's `gmm_ext_public_fit` slots (XCluster's third, above)
        route.third = EntryRef(bgmm_native_host_v1, entry_ref_word(m, v, BGMM_NATIVE_COUNT))
        route.has_third = True
        route.fourth = EntryRef(xcluster_member_v2, 0)
        route.has_fourth = True
    elif family == MEMBER_FAMILY_DENSITY:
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
    elif family == MEMBER_FAMILY_HIERARCHY:
        route.entry = EntryRef(dbscan_native_v1[DBSCANHostKernels], entry_ref_word(m, v, DBSCAN_NATIVE_COUNT))
        route.flags = DBSCANNativeDriver(route.entry.call).metadata(DBSCAN_CAPABILITIES)
        route.second = EntryRef(hierarchy_solver_host_v1, entry_ref_word(m, v, HIERARCHY_SOLVER_OPERATIONS))
        route.has_second = True
        route.third = EntryRef(hierarchy_cluster_host_v1, entry_ref_word(m, v, HIERARCHY_CLUSTER_OPERATIONS))
        route.has_third = True
        route.fourth = EntryRef(nbr_xn_host_entry(), entry_ref_word(m, v, XN_OPERATION_COUNT))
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
        route.fifth = EntryRef(seam_xd_table(), entry_ref_word(m, v, XD_OPERATION_COUNT))  # the linalg stack's
        route.has_fifth = True


@always_inline
def _device_slots(mut route: DeviceRoute, family: Int, kind: Int) raises:
    """The GPU column's slots (the GPU images' entries; module note). Called only under the `else` of `comptime if
    MEMBER_ROUTE_COLUMN_HOST` in `fam2d_route`, in a GPU build: a host build would elaborate the device kernels
    ("target 'unknown' is not supported by this build"), as the resolver guards its own (core/member_route_resolve.mojo:152)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if family == MEMBER_FAMILY_NEIGHBORS:
        route.entry = EntryRef(nbr_neighbors_device_entry(), entry_ref_word(m, v, NB_OPERATION_COUNT))
        p3nbr_device_slots(route, kind)  # lane M-NBR
    elif family == MEMBER_FAMILY_XNEIGHBORS:
        route.entry = EntryRef(nbr_xn_device_entry(), entry_ref_word(m, v, XN_OPERATION_COUNT))
        if kind == XNEIGHBORS_KIND_LOF:
            route.second = EntryRef(nbr_neighbors_device_entry(), entry_ref_word(m, v, NB_OPERATION_COUNT))
            route.has_second = True
        elif kind == XNEIGHBORS_KIND_KERNEL_PCA:
            # the device x_decomp image's eigensolver and reduction (bindings/_mojolearn_x_decomp.mojo:98, :129-134):
            # the linalg stack's entries of this column (once per route)
            route.second = EntryRef(seam_kpca_eigen(), entry_ref_word(m, v, KPCA_NATIVE_COUNT))
            route.has_second = True
            route.third = EntryRef(seam_xd_table(), entry_ref_word(m, v, XD_OPERATION_COUNT))
            route.has_third = True
            route.fourth = EntryRef(seam_km_table(), entry_ref_word(m, v, KERNEL_METHOD_OPERATIONS))
            route.has_fourth = True
        elif kind == XNEIGHBORS_KIND_OCSVM:
            comptime if m == 0 and OCSVM_CLS2_RES:
                # OneClassSVM's resident solve on a FAST device image (the module's `ocsvm_resident_native_api_v1`,
                # bindings/_mojolearn_x_neighbors.mojo:1043-1050, exported as `x_neighbors_ocsvm_resident` under
                # OCSVM_CLS2_RES: bindings/member_xneighbors_boundary_door.mojo:305-318)
                route.second = EntryRef(nbr_oc_resident_device_entry(),
                    entry_ref_word(m, v, OCSVM_RESIDENT_COUNT))
                route.has_second = True
            # THE WEIGHTED SUPPORT MAP (lane w81-logistic-fold, 2026-12-14): a weighted fit whose solve dropped rows
            # maps its support prefix through the kept rows by the labels gather on `third`
            # (cluster/xneighbors_member.mojo `_oc_fit`, LabelsNativeDriver(route.third).gather), else on the host
            # kernels. The Python public door put the GPU estimator's labels image there for a weighted fit
            # (bindings/xneighbors_public_door.mojo:1097-1103 at e8b04101e1^, `_labels_pin(labels_scope(...))`); no
            # C-library row did, so every weighted OneClassSVM fit on a GPU column ran that gather on the host cores.
            # The same int32 gather of the same words (bits unchanged); an unweighted fit never reads it. Once per route.
            route.third = EntryRef(labels_device_native_v2, 0)
            route.has_third = True
    elif family == MEMBER_FAMILY_XCLUSTER:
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
    elif family == MEMBER_FAMILY_MIXTURE:
        route.entry = EntryRef(gmm_native_device_v1, entry_ref_word(m, v, MIXTURE_NATIVE_COUNT))
        route.flags = GmmDriver(route.entry.call).metadata(MIXTURE_NATIVE_CAPABILITIES)
        # GaussianMixture's OPTION ROUTE (lane P3-M-MIX): as the host slots, the device BGMM entry
        route.third = EntryRef(bgmm_native_device_v1, entry_ref_word(m, v, BGMM_NATIVE_COUNT))
        route.has_third = True
        route.fourth = EntryRef(xcluster_member_v2, 0)
        route.has_fourth = True
        # THE RESIDENT STORE (lane w76-route-sweep, 2026-12-14): the GMM image's store as a scope transport in
        # `second` when the entry answers MIXTURE_CAP_DEV_STORE, what the Python door's `family_store_route` put there
        # (bindings/member_mixture_boundary_door.mojo:102-103 at e8b04101e1^). Read only under a scope
        # (mixture/mixture_member.mojo `_has_store`: MEMBER_CAN_SCOPE and the device take of a fold), which the C
        # library's searches carry; without it a search's folds were gathered on the host cores inside the GPU fit.
        if (route.flags & MIXTURE_CAP_DEV_STORE) != 0:
            route.second = EntryRef(mixture_store_v1, entry_ref_word(m, v, XP_OP_COUNT))
            route.has_second = True
    elif family == MEMBER_FAMILY_DENSITY:
        if kind == _DENSITY_KIND_KDE:
            route.entry = EntryRef(kde_native_v1[KDEDeviceKernels], entry_ref_word(m, v, KDE_NATIVE_COUNT))
            route.flags = KDENativeDriver(route.entry.call).metadata(KDE_CAPABILITIES)
            route.third = EntryRef(nbr_neighbors_device_entry(), entry_ref_word(m, v, NB_OPERATION_COUNT))
            route.has_third = True
        else:
            route.entry = EntryRef(dbscan_native_v1[DBSCANDeviceKernels], entry_ref_word(m, v, DBSCAN_NATIVE_COUNT))
            route.flags = DBSCANNativeDriver(route.entry.call).metadata(DBSCAN_CAPABILITIES)
        # THE RESIDENT STORE (lane w76-route-sweep, 2026-12-14): the estimators image's store as a scope transport in
        # `second` when the kind's entry answers its DEV_STORE bit, what the Python door's `family_store_route` put
        # there (bindings/member_density_boundary_door.mojo:194-195 KDE, :255-256 DBSCAN, at e8b04101e1^). Read only
        # under a scope (dbscan/density_member.mojo `_dbscan_store_ok`, the KDE store test: MEMBER_CAN_SCOPE and the
        # device take of a fold); without it a search's folds were gathered on the host cores inside the GPU fit.
        var dev_store = KDE_CAP_DEV_STORE if kind == _DENSITY_KIND_KDE else DBSCAN_CAP_DEV_STORE
        if (route.flags & dev_store) != 0:
            route.second = EntryRef(estimators_store_v1, entry_ref_word(m, v, XP_OP_COUNT))
            route.has_second = True
    elif family == MEMBER_FAMILY_HDBSCAN:
        route.entry = EntryRef(hdbscan_fit_device_v1, entry_ref_word(m, v, HDBSCAN_FIT_COUNT))
        route.flags = HDB_ROUTE_HOST if HdbscanFitDriver(route.entry.call).metadata(HDBSCAN_FIT_HOST) != 0 else 0
        route.second = EntryRef(hdbscan_query_device_v1, entry_ref_word(m, v, HDBSCAN_QUERY_COUNT))
        route.has_second = True
    elif family == MEMBER_FAMILY_HIERARCHY:
        route.entry = EntryRef(dbscan_native_v1[DBSCANDeviceKernels], entry_ref_word(m, v, DBSCAN_NATIVE_COUNT))
        route.flags = DBSCANNativeDriver(route.entry.call).metadata(DBSCAN_CAPABILITIES)
        route.second = EntryRef(hierarchy_solver_device_v1, entry_ref_word(m, v, HIERARCHY_SOLVER_OPERATIONS))
        route.has_second = True
        route.third = EntryRef(hierarchy_cluster_device_v1, entry_ref_word(m, v, HIERARCHY_CLUSTER_OPERATIONS))
        route.has_third = True
        route.fourth = EntryRef(nbr_xn_device_entry(), entry_ref_word(m, v, XN_OPERATION_COUNT))
        route.has_fourth = True
    else:
        # the metrics store table the member resolves its resident store from (metrics/metrics_store_ref.mojo
        # `metrics_store_find`, by these route words), published before any member of this route asks: no image
        # publishes it in the C library (core/seam_metrics_store.mojo; lane w74-tables). One table read after the first.
        if not metrics_store_find(m, v):
            seam_metrics_store_publish()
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
        route.fifth = EntryRef(seam_xd_table(), entry_ref_word(m, v, XD_OPERATION_COUNT))  # the linalg stack's
        route.has_fifth = True


def fam2d_route(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a `family` member of `kind` on this library's column, with the signature `member_route` takes in
    the wiring design (module note, THE KIND): `plan.family`, `plan.kind`, `plan.member` (the family's member entry,
    capabilities 0) and `plan.route` (its kernel entries, the library's mode and vendor words, the family's slots and
    capability flags); params, devices, scope and pins are the caller's. `kind` -1: none named (refused for a
    kind-dependent family). Raises `fam2d_route_refusal`'s words otherwise. Once per state, at its construction."""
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
    library's own compile-time probes and entries (`plan` is `fam2d_route`'s for the same family and kind). Called
    by core/member_host_door.mojo `member_host_new_named` after the schema packed `words` and before NEW (the wiring
    design). Every value below equals the Python door's for the same column and mode (the door's file:line beside
    each; the proof per word: afam2-d-RESULT.md "IMAGE WORDS"). Words the door takes from a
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
        # PolynomialCountSketch reads no image word: its NEW words are the schema's six (cluster/xneighbors_member.mojo
        # `_new`, count 6; audit fix-classical: the reserved seventh word grown here made every construction by name
        # fail the member's count once the member took the schema's layout)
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
        elif kind == XNEIGHBORS_KIND_LABEL_PROPAGATION or kind == XNEIGHBORS_KIND_LABEL_SPREADING:
            # [12] the image's dense-proba operation for the 'rbf' kernel (word [1] 0): the entry's capability bit 64
            # (x_neighbors/native_descriptor_aux_host.mojo / _device.mojo XN_AUX_LP_DENSE; the door's
            # `lp_dense_available`, bindings/neighbors_lp_query_unpack.mojo:51, read once per fit by
            # bindings/xneighbors_public_door.mojo `_lp_public_fit`), 0 for 'knn' as the door packs it. [5] the
            # raw-graph switch: the image's `x_neighbors_classical_graph_normalization` returns 0 on both columns
            # (bindings/_mojolearn_x_neighbors.mojo `classical_graph_normalization_binding`): 0. [10] the unfused-kNN
            # arm: an env switch off by default (above): 0. Lane M-XNB.
            _grow(words, 14)
            if words[1] == 0.0:
                words[12] = 1.0 if (_xn_capabilities(plan) & 64) != 0 else 0.0
        elif kind == XNEIGHBORS_KIND_KERNEL_PCA:
            # [4] the image's resident route: the x_neighbors image's KernelPCA neighbor info capability
            # KPCA_CAP_RESIDENT (bindings/member_xneighbors_boundary_door.mojo:376 `kpca_resident(near)`,
            # the deleted x_decomp/kpca_descriptor_boundary_run.mojo:117, at 7389456f98^; the info is KPCANeighborInfo[DEVICE, RESIDENT],
            # core/kpca_native_info.mojo:19-20, RESIDENT False on the host image, XN_KPCA_RESIDENT on the device image:
            # bindings/_mojolearn_x_neighbors_host.mojo:20, bindings/_mojolearn_x_neighbors.mojo:22)
            _grow(words, 12)  # the schema's twelve (lane w7-core: [10] fit_inverse_transform, [11] alpha)
            var resident = False
            comptime if not MEMBER_ROUTE_COLUMN_HOST:
                resident = XN_KPCA_RESIDENT
            words[4] = 1.0 if resident else 0.0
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

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROUTE ROWS OF THE DECOMPOSITION AND MANIFOLD FAMILIES (lane fam2-e, family wave pass 2, 2026-12-06): Pls 22,
Decomposition 31, XDecomp 32, Manifold 33, Cholesky 38, Tsne 42, on the C library's column (the CPU column or one GPU
vendor, `identical` or `fast`), with NO Python and NO image a Python adapter loads: every entry below is named
directly, as core/member_route_resolve.mojo names the forest's (`rf_host_forest_entry_native`). The entry points:

  fam2e_route_serves(family)                       True for the six families above
  fam2e_route_needs_kind(family)                   True for Pls, Decomposition and XDecomp (their route is per kind)
  fam2e_route_kind(family, kind, device, mode, vendor)
                                                   the MemberPlan of a `kind` member on this library's column, or a
                                                   refusal: the route its Python door hands that kind
  fam2e_route(family, device, mode, vendor)        `member_route`'s signature: fam2e_route_kind with no kind (refused
                                                   for those three in words naming fam2e_route_kind)

and `fam2e_route_words(family, kind, words)`, the NEW words the route fills (core/schema/*.json "route_words", spec C20),
called once per construction by name after the schema packed the words.

  family          CPU column (-D MOJOLEARN_COLUMN_CPU)                GPU column (one vendor, one mode)
  PLS 22          x_decomp_host_v1                                    x_decomp_device_v1 + x_decomp_store_v1 (fifth)
                  flags: keyed | resident << 1 | DK_HAS_* << 2        (bindings/member_pls_boundary_door.mojo `_pls_route`)
  DECOMP 31       PCA pca_host_native_v1 (+ PCAHostKernels caps)      pca_device_native_v1 (+ PCADeviceKernels caps)
                  TSVD tsvd_host_native_v1, second                    tsvd_device_native_v1, second
                    tsvd_decomp_native_v1[HostExec, NoRDev, False]      tsvd_decomp_native_v1[DevExec, DevRDev, True]
                                                                      both: fourth the kind's fold entry, fifth
                                                                      msel_fold_store_v1 (+ FOLD), third x_decomp_store_v1
                                                                      (+ XD_STORE) (lane w76-route-sweep)
  XDECOMP 32      IPCA ipca_native_v1[host], second as TSVD's;        IPCA ipca_native_v1[device] (+ RESIDENT), second;
                  NMF nmf_native_v1[host];
                  every other kind x_decomp_host_v1 (kit kinds:       NMF nmf_native_v1[device]; every other kind
                  DK_HAS_* << 8)                                      x_decomp_device_v1 + POOL (kit kinds: + KIT_RESIDENT,
                                                                      DK_HAS_* << 8) + x_decomp_store_v1 (fifth,
                                                                      SEQ_ROUTE_STORE; lane w76-route-sweep; IPCA and
                                                                      NMF too, lane w76a-route-sweep)
  MANIFOLD 33     umap_ops_host_v1; second / third x_decomp_host_v1   umap_ops_device_v1; x_decomp_device_v1
  CHOLESKY 38     no slot: NEW word [2] the linalg record             gp_native_v1[GPDeviceKernels] (its GP table)
                  (`cholesky_linalg_record`, over linalg_native_v1)
  TSNE 42         ann_ops_host_v1; second pca_ops_host_v1             ann_ops_device_v1; second pca_ops_device_v1

Every GPU entry above already lives in a core directory (decomposition/, x_decomp/, umap/, x_ann/, gaussian_process/):
nothing moved out of bindings/. Each is the function the family's Python image publishes for the same column and mode
(the host images on the CPU column: _mojolearn_x_decomp_host, _mojolearn_decomp_host, _mojolearn_metrics_host /
_mojolearn_umap_host, _mojolearn_x_ann_host, _mojolearn_linalg_host; the GPU images on a GPU column: _mojolearn_x_decomp,
_mojolearn_decomp, _mojolearn_umap, _mojolearn_x_ann, _mojolearn_gp), and every flag word is the one the Python door
builds from that image (the comptime switches the image's own exports are built from), so a Python fit and a C fit on
the same column run the same kernels on the same words: the same bits.

`fast`: every family here has a fast tier (docs/plans/FAST_PASS_CLASSICAL_2026-12-02.tsv: compile-time relaxations
inside the same kernels), so a fast library routes to the same names compiled in fast mode; an identical library
answers `fast` with its identical kernels (core/member_route_rule.mojo, the one rule). The one place a fast library
does not run Python's images: UMAP's 'random' / 'pca' start, which Python runs on the IDENTICAL x_decomp image
(core/manifold_member.mojo `_start`); a fast library holds only its fast image, so the start runs there
(`manifold_route_row`). ORCHESTRATOR DECISION (2026-12-06, afam2-e): kept, because `fast` needs no identical
anything (AGENTS.md "Identity and bits"); on an identical library both images are its identical one, as Python's.

No vendor lacks a kernel: every family's GPU binding is built for Metal, CUDA and HIP (bindings/merged_groups.json
"fast" / "identical" dirs and darwin_metal1; _mojolearn_gp in bindings/macos/build_release_wheel.sh).

COST (AGENTS.md Care): the C library resolves a route once per public call with compile-time names (capi `_plan`):
each row here is a handful of word writes, no lookup, no allocation, no call (the capability words are compile-time
statics). The linalg stack's tables and words come from x_decomp/seam_linalg.mojo (sub-lane split-stack-linalg,
2026-12-08): inlined direct references in the single library; in a split build the linalg unit's answer, once per
route, and every member call afterwards is the same one indirect call through the EntryRef. `fam2e_route_words` runs once per construction by name and makes at most one metadata call (the x_decomp
image's capability word for the manifold kinds and UMAP's start; Cholesky's profile ridge for jitter=None, and the
linalg record's creation, once per process). Serial by nature: a metadata operation with no independent work.
"""
from core.device_route import DeviceRoute, VENDOR_METAL
from core.entry_table import EntryRef, entry_ref_word
from core.member_abi import MemberPlan, MemberRef
from core.member_families import (
    MEMBER_FAMILY_PLS, MEMBER_FAMILY_DECOMPOSITION, MEMBER_FAMILY_XDECOMP, MEMBER_FAMILY_MANIFOLD,
    MEMBER_FAMILY_CHOLESKY, MEMBER_FAMILY_TSNE, member_family_name,
)
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE,
    member_route_device_refusal, member_route_mode_refusal, member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
# the metrics store table of the UMAP member's resident scope (lane w74-tables)
from metrics.metrics_store_ref import metrics_store_find
from core.seam_metrics_store import seam_metrics_store_publish
from core.native_descriptor_call import native_descriptor_call
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from core.seq_member_rows import SEQ_ROUTE_STORE
from x_decomp.decomp_kit_run import (
    DK_HAS_DEV_SVD, DK_HAS_DEV_LU, DK_HAS_DEV_CODE_ROWS, DK_HAS_DEV_EIGH_TO, DK_HAS_S_FLAGS, DK_HAS_QFIX_FLAGS,
    DK_HAS_IDN_FLAGS,
)
from x_decomp.mani_kit_run import MImage
# the x_decomp images (PLS, XDecomp, the manifold kinds' and UMAP's start images): the linalg stack's coarse entries
# (x_decomp/seam_linalg.mojo, sub-lane split-stack-linalg: once per route; a split build asks the linalg unit), their
# words from the stack's leaves
from x_decomp.descriptor_schema import XD_OPERATION_COUNT, XD_CAPABILITIES
from x_decomp.resident_flags import IDN_SVD_RESIDENT, IDN_LU_RESIDENT, IDN_CODE_RESIDENT, IDN_EIGH_RESIDENT
from core.transport_abi import XP_OP_COUNT
# lane w520-s3a: MinCovDet / EllipticEnvelope's error_norm runs the covariance members' x_prep program (one body,
# covariance/words.mojo `cov_error_norm_run`) on the x_prep transport of this column (inlined in the single library,
# the prep unit's in a split build)
from x_prep.seam_prep import seam_xp_transport_host, seam_xp_transport_device
from x_decomp.seam_linalg import (
    seam_xd_table, seam_xd_store, seam_tsvd_decomp, seam_tsvd_decomp_caps, seam_tsvd_decomp_qfix, seam_ipca, seam_nmf,
    seam_linalg_native,
)
# PLS
from decomposition.pls_member import pls_member_v2, PLS_KIND_SVD, PLS_ROUTE_SVD
# Decomposition: PCA, TruncatedSVD
from decomposition.decomposition_member import (
    decomposition_member_v2, DECOMP_ROUTE_FUSED, DECOMP_ROUTE_TSQR, DECOMP_ROUTE_TSQR_MISSING, DECOMP_ROUTE_RANDOMIZED,
    DECOMP_ROUTE_RESIDENT, DECOMP_KIND_PCA, DECOMP_ROUTE_FOLD, DECOMP_ROUTE_XD_STORE,
)
# THE RESIDENT ROUTE of a GPU column's PCA / TruncatedSVD row (lane w76-route-sweep): the kind's resident-fold entry
# (`fourth`) and the model-selection fold store's transport (`fifth`); named only in the GPU branch
from decomposition.pca_native_fold import pca_fold_native_v1
from decomposition.tsvd_native_fold import tsvd_fold_native_v1
from model_selection.msel_fold_transport import msel_fold_store_v1
from x_decomp.pca_native_api import PCA_NATIVE_COUNT
from x_decomp.tsvd_native_api import TSVD_NATIVE_COUNT, TSVD_CAP_FUSED, TSVD_CAP_RESIDENT, TSVD_CAP_TSQR, TSVD_CAP_RANDOMIZED
from x_decomp.tsvd_run import TSVD_QFIX_BIT
from decomposition.pca_native_host import PCAHostKernels, pca_host_native_v1
from decomposition.pca_native_device import PCADeviceKernels, pca_device_native_v1
from decomposition.tsvd_native_host import TSVDHostKernels, tsvd_host_native_v1
from decomposition.tsvd_native_device import TSVDDeviceKernels, tsvd_device_native_v1
# XDecomp
from decomposition.xdecomp_member import (
    xdecomp_member_v2, XDECOMP_ROUTE_RESIDENT, XDECOMP_ROUTE_NMF_INVERSE, XDECOMP_ROUTE_POOL,
    XDECOMP_ROUTE_KIT_RESIDENT, XDECOMP_ROUTE_KIT_SHIFT,
    XDECOMP_KIND_ISOMAP, XDECOMP_KIND_LLE, XDECOMP_KIND_MDS, XDECOMP_KIND_CMDS, XDECOMP_LLE_HELPER_WORD,
    XDECOMP_KIND_IPCA, XDECOMP_KIND_NMF, XDECOMP_KIND_DL, XDECOMP_KIND_MBSPCA, XDECOMP_KIND_ENVELOPE,
    XDECOMP_KIND_ALS, XDECOMP_KIND_MBNMF, XDECOMP_KIND_RBM,
)
from x_decomp.ipca_native_api import IPCA_NATIVE_COUNT
from x_decomp.nmf_native_words import NMF_NATIVE_COUNT
# Manifold: UMAP
from umap.manifold_member import manifold_member_v2, MF_INIT_WORD, MANIFOLD_INIT_RANDOM, MANIFOLD_INIT_PCA
from umap.neighbors_entry_table_umap import UMAP_OPERATION_COUNT
from umap.ops_entry_host import umap_ops_host_v1
from umap.ops_entry_device import umap_ops_device_v1
# Cholesky
from cholesky.cholesky_member import (
    cholesky_member_v2, CHOLESKY_IMAGE_WORD, CHOLESKY_RECORD_WORD, CHOLESKY_JITTER_WORD,
)
from gaussian_process.gp_native_api import GPDriver, GP_NATIVE_COUNT
# the GP device table: the prob unit's coarse entry (gaussian_process/seam_prob.mojo, lane untangle-classical: once per
# Cholesky route or route-word fill; a split build asks the prob unit)
from gaussian_process.seam_prob import prob_gp_device_table
from core.neural_descriptor_run import NeuralDescriptorRecord, neural_descriptor_record_call
from x_decomp.linalg_ops_lowbit_run import LIN_OPERATION_COUNT, LIN_OP_CHOL_JITTER
from gemm.linalg_native_abi import LINALG_NATIVE_ABI_NAME  # the table itself: seam_linalg_native()
# TSNE
from umap.tsne_member import tsne_member_v2
from x_ann.neighbors_entry_table_ann import ANN_OPERATION_COUNT
from x_decomp.decomp_entry_table_pca import PCA_OPERATION_COUNT
# the ANN entries, handed out by the nbr stack (inlined in the single library; the nbr unit's in a split build)
from neighbors.seam_entries import nbr_ann_host_entry, nbr_ann_device_entry
from decomposition.pca_ops_entry_host import pca_ops_host_v1
from decomposition.pca_ops_entry_device import pca_ops_device_v1

#: The families these rows route, for a refusal's words.
comptime FAM2E_ROUTE_FAMILIES = "Pls (22), Decomposition (31), XDecomp (32), Manifold (33), Cholesky (38), Tsne (42)"

#: The image key of this library's x_decomp table in the manifold kit (core/mani_kit_run.mojo `MImage.key`: the pool
#: ids a run keeps are tagged with it; the Python door uses the binding module's address,
#: bindings/mani_kit_door.mojo `mk_image`). One table per library, so one constant per column; never 0.
comptime FAM2E_XDECOMP_IMAGE_KEY = 0x4D4C4344 + MEMBER_ROUTE_VENDOR


@always_inline
def _xdecomp_present() -> Int:
    """The DK_HAS_* word of this column's x_decomp image: what bindings/decomp_kit_native_door.mojo
    `decomp_kit_unpack` reads from the entries the image exports. The host image exports `x_decomp_idn_flags` only
    (bindings/_mojolearn_x_decomp_host.mojo:149); the GPU image `x_decomp_idn_flags`, `_qfix_flags`, `_s_flags`
    always and the four resident entries under the same comptime switches (bindings/_mojolearn_x_decomp.mojo:210-276).
    Compile-time."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return DK_HAS_IDN_FLAGS
    else:
        var present = DK_HAS_S_FLAGS | DK_HAS_QFIX_FLAGS | DK_HAS_IDN_FLAGS
        comptime if IDN_SVD_RESIDENT:
            present |= DK_HAS_DEV_SVD
        comptime if IDN_LU_RESIDENT:
            present |= DK_HAS_DEV_LU
        comptime if IDN_CODE_RESIDENT:
            present |= DK_HAS_DEV_CODE_ROWS
        comptime if IDN_EIGH_RESIDENT:
            present |= DK_HAS_DEV_EIGH_TO
        return present


@always_inline
def _xdecomp_table(mode: Int, vendor: Int) raises -> EntryRef:
    """This column's x_decomp operations table (the entry `decomp_ref` / `kit_entry_ref` resolves on the image):
    x_decomp_host_v1 / x_decomp_device_v1, from the linalg stack's entry (`seam_xd_table`, once per route)."""
    return EntryRef(seam_xd_table(), entry_ref_word(mode, vendor, XD_OPERATION_COUNT))


def pls_route_row(mode: Int, vendor: Int, kind: Int) raises -> DeviceRoute:
    """PLSRegression / PLSCanonical / CCA / PLSSVD (decomposition/pls_member.mojo: `entry`, `flags`, `fifth`): the
    x_decomp table, flags = 1 (keyed) | 2 (resident: a GPU image) | DK_HAS_* << 2, and PLS_ROUTE_SVD for PLSSVD (all
    its kind changes); on a GPU column the image's device pool as the
    scope transport in `fifth` with SEQ_ROUTE_STORE, as `_pls_route` adds it (read only under a scope, which no C
    call carries: the plain X path is the same)."""
    var route = DeviceRoute(member_route_row_device(vendor))
    route.mode = mode
    route.vendor = vendor
    route.entry = _xdecomp_table(mode, vendor)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        route.flags = 1 | (_xdecomp_present() << 2)
    else:
        route.flags = 1 | 2 | (_xdecomp_present() << 2)
        route.fifth = EntryRef(seam_xd_store(), entry_ref_word(mode, vendor, XP_OP_COUNT))
        route.has_fifth = True
        route.flags |= SEQ_ROUTE_STORE
    if kind == PLS_KIND_SVD:
        route.flags |= PLS_ROUTE_SVD
    return route^


@always_inline
def decomp_fold_row(mut route: DeviceRoute, fold: EntryRef, fold_store: EntryRef, xd_store: EntryRef):
    """THE RESIDENT ROUTE of a GPU column's PCA / TruncatedSVD row (`decomposition_route_row`'s note): the kind's
    resident-fold entry in `fourth` and the fold store's transport in `fifth` with DECOMP_ROUTE_FOLD (the pair
    decomposition/decomposition_member.mojo `_rows_open` and its capability answer read), the x_decomp pool's scope
    transport in `third` with DECOMP_ROUTE_XD_STORE (`_rows_open_xd`). The caller names the entries in its GPU
    branch only. Once per route."""
    route.fourth = fold
    route.has_fourth = True
    route.fifth = fold_store
    route.has_fifth = True
    route.flags |= DECOMP_ROUTE_FOLD
    route.third = xd_store
    route.has_third = True
    route.flags |= DECOMP_ROUTE_XD_STORE


def decomposition_route_row(mode: Int, vendor: Int, kind: Int) raises -> DeviceRoute:
    """The route of ONE Decomposition kind, exactly the one its Python door builds (afam2-e: the route takes the
    estimator's kind; the union route and its DECOMP_ROUTE_BY_KIND bit of fam2-e are gone).
    PCA (DECOMP_KIND_PCA; bindings/member_decomposition_boundary_door.mojo:222 `_pca_member_route`): `entry` the PCA
    native entry, `flags` its PCA_CAP_* word (the connection record's copy of the entry's PCA_CAPABILITIES metadata,
    the deleted x_decomp/pca_descriptor_boundary_run.mojo:40-44 at 7389456f98^, which answers K.capabilities(): core/pca_native_api.mojo:136-143).
    TruncatedSVD (DECOMP_KIND_TSVD; `_tsvd_member_route`, :298): `entry` the TSVD native entry, `second` the x_decomp
    image's TSVD provider (bindings/tsvd_route_unpack.mojo:192-197 connects it whenever the image exports it; the
    image's provider is TSVDDecompAPI[HostExec, NoRDev, False] / [DevExec, DevRDev, True],
    bindings/_mojolearn_x_decomp_host.mojo:42, bindings/_mojolearn_x_decomp.mojo:86), `flags` its DECOMP_ROUTE_* word:
    FUSED and RESIDENT from the entry's capabilities, TSQR / TSQR_MISSING from the provider's qfix word and
    TSVD_CAP_TSQR, RANDOMIZED from its TSVD_CAP_RANDOMIZED (the record's copies, the deleted
    x_decomp/tsvd_descriptor_boundary_run.mojo:40-46 at 7389456f98^, of the metadata that answers K.capabilities() / K.qfix(): core/tsvd_native_api.mojo:114-124).
    THE RESIDENT ROUTE (lane w76-route-sweep, 2026-12-14; `decomp_fold_row`): on a GPU column both kinds also carry
    the kind's resident-fold entry in `fourth` (decomposition/pca_native_fold.mojo `pca_fold_native_v1` /
    tsvd_native_fold.mojo `tsvd_fold_native_v1`), the model-selection fold store's transport in `fifth`
    (model_selection/msel_fold_transport.mojo `msel_fold_store_v1`) with DECOMP_ROUTE_FOLD, and the x_decomp pool's
    scope transport in `third` (`seam_xd_store`) with DECOMP_ROUTE_XD_STORE: what the Python door's `_fold_route`
    and `_xd_store_route` put there (bindings/member_decomposition_boundary_door.mojo:169-194, :133-156 at
    e8b04101e1^). They are read only under a row index or a scope (decomposition/decomposition_member.mojo
    `_rows_open`, `_rows_open_xd`, `_rows_device`), which the C library's searches DO carry (ensemble/ensemble_member
    .mojo `_fit_search`: its own resident scope and pin; core/resident_scope.mojo `resident_offer`): without them the
    members answered no row index on a GPU column and every search fold of PCA / TruncatedSVD was gathered ON THE
    HOST by the caller. `third` is read only by a randomized fit (`_rows_open_xd`), so every other fit is unchanged.
    The CPU column names none of it (its image has no fold entry or store) and answers no row index, as before."""
    var route = DeviceRoute(member_route_row_device(vendor))
    route.mode = mode
    route.vendor = vendor
    if kind == DECOMP_KIND_PCA:
        # `second` (lane sparse, C_LIBRARY_SPARSE_INPUT.md 6 SP-DECOMP): the TSVD decomp provider the TruncatedSVD row
        # takes below, which carries the CSR routes (TSVD_CSR_COV / _FIT / _PROJECT) the PCA door's sparse fit and
        # transform connect (bindings/pca_csr_fit_door.mojo `pca_csr_connection`); read only by a CSR call
        # (core/decomposition_member.mojo `_csr_route`), so a dense PCA call is unchanged
        # `second`: the linalg stack's TSVD decomp provider of this column (`seam_tsvd_decomp`, once per route)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.entry = EntryRef(pca_host_native_v1, entry_ref_word(mode, vendor, PCA_NATIVE_COUNT))
            route.flags = PCAHostKernels.capabilities()
        else:
            route.entry = EntryRef(pca_device_native_v1, entry_ref_word(mode, vendor, PCA_NATIVE_COUNT))
            route.flags = PCADeviceKernels.capabilities()
            decomp_fold_row(route, EntryRef(pca_fold_native_v1, entry_ref_word(mode, vendor, PCA_NATIVE_COUNT)),
                EntryRef(msel_fold_store_v1, entry_ref_word(mode, vendor, XP_OP_COUNT)),
                EntryRef(seam_xd_store(), entry_ref_word(mode, vendor, XP_OP_COUNT)))
        route.second = EntryRef(seam_tsvd_decomp(), entry_ref_word(mode, vendor, TSVD_NATIVE_COUNT))
        route.has_second = True
        return route^
    var tsvd_caps = 0
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        route.entry = EntryRef(tsvd_host_native_v1, entry_ref_word(mode, vendor, TSVD_NATIVE_COUNT))
        tsvd_caps = TSVDHostKernels.capabilities()
    else:
        route.entry = EntryRef(tsvd_device_native_v1, entry_ref_word(mode, vendor, TSVD_NATIVE_COUNT))
        tsvd_caps = TSVDDeviceKernels.capabilities()
    # the linalg stack's TSVD decomp provider of this column and its two compile-time words (once per route)
    route.second = EntryRef(seam_tsvd_decomp(), entry_ref_word(mode, vendor, TSVD_NATIVE_COUNT))
    var second_caps = seam_tsvd_decomp_caps()
    var qfix = seam_tsvd_decomp_qfix()
    route.has_second = True
    var flags = DECOMP_ROUTE_FUSED if (tsvd_caps & TSVD_CAP_FUSED) != 0 else 0
    if (tsvd_caps & TSVD_CAP_RESIDENT) != 0:
        flags |= DECOMP_ROUTE_RESIDENT
    if (qfix & TSVD_QFIX_BIT) != 0:
        flags |= DECOMP_ROUTE_TSQR if (second_caps & TSVD_CAP_TSQR) != 0 else DECOMP_ROUTE_TSQR_MISSING
    if (second_caps & TSVD_CAP_RANDOMIZED) != 0:
        flags |= DECOMP_ROUTE_RANDOMIZED
    route.flags = flags
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        decomp_fold_row(route, EntryRef(tsvd_fold_native_v1, entry_ref_word(mode, vendor, TSVD_NATIVE_COUNT)),
            EntryRef(msel_fold_store_v1, entry_ref_word(mode, vendor, XP_OP_COUNT)),
            EntryRef(seam_xd_store(), entry_ref_word(mode, vendor, XP_OP_COUNT)))
    return route^


@always_inline
def _xdecomp_kit_kind(kind: Int) -> Bool:
    """The XDecomp kinds whose Python door builds the kit route (bindings/member_xdecomp_boundary_door.mojo:4429
    `_kit_public_plan`): the dictionary learners and sparse PCAs (`_dl_public_plan`, kinds DL .. MBSPCA, the member's
    `_is_kit` range), MinCovDet / EllipticEnvelope (:3580, :3656) and AlternatingLeastSquares (:5902, :6020); and
    BernoulliRBM, whose run is the kit's (lane w743)."""
    return ((kind >= XDECOMP_KIND_DL and kind <= XDECOMP_KIND_MBSPCA) or kind == XDECOMP_KIND_ENVELOPE
            or kind == XDECOMP_KIND_ALS or kind == XDECOMP_KIND_RBM)


def xdecomp_route_row(mode: Int, vendor: Int, kind: Int) raises -> DeviceRoute:
    """The route of ONE XDecomp kind, exactly the one its Python public door builds (afam2-e: the route takes the
    estimator's kind; the union route and its XDECOMP_ROUTE_BY_KIND bit of fam2-e are gone). The table kinds of a GPU
    column carry the member store (`fifth`, SEQ_ROUTE_STORE) of the Python MEMBER door (`_table_route_of(...,
    store=True)`, :343-362; lane w76-route-sweep), which the public door left out only because it passed no scope
    (:346, :5047-5048). IncrementalPCA and NMF on a GPU column carry the same store (lane w76a-route-sweep,
    2026-12-14): no door gave them one, but their member reads X through `_rows` and their providers take a pool id
    (lane vdf-scope-neural4), so without it a search's folds were gathered on the host; IncrementalPCA.partial_fit
    reads host rows (decomposition/xdecomp_member.mojo `_partial_rows`: its provider refuses a pool id).
    IncrementalPCA (`_ipca_route_of`, :4050): `entry` the image's IPCA provider (IPCAProviderAPI[HostExec, NoRDev,
    False, NoIpcaDev] / [DevExec, DevRDev, True, DevIpcaDev], bindings/_mojolearn_x_decomp_host.mojo:50,
    bindings/_mojolearn_x_decomp.mojo:94), `flags` XDECOMP_ROUTE_RESIDENT when the provider answers IPCA_CAP_RESIDENT
    (x_decomp/ipca_native_provider.mojo:79: RES, the GPU image).
    NMF (`_nmf_member_route`, :280): `entry` the image's NMF provider (:46 / :90), `flags` XDECOMP_ROUTE_NMF_INVERSE
    (x_decomp/nmf_native_provider.mojo:59: both providers answer NMF_CAP_INVERSE).
    Every other kind: `entry` the image's x_decomp table (`decomp_entries_ref`: core/decomp_entry_table.mojo:36, the
    table and word `_xdecomp_table` names), `flags` XDECOMP_ROUTE_POOL on a GPU column (`decomp_resident_binding`,
    bindings/decomp_kit_native_door.mojo:373: the GPU image exports the four pool entries, the host image none); the
    kit kinds (`_xdecomp_kit_kind`) add DK_HAS_* << XDECOMP_ROUTE_KIT_SHIFT (`_xdecomp_present`) and, on a GPU column,
    XDECOMP_ROUTE_KIT_RESIDENT (`decomp_kit_unpack`'s `resident`: the image exports x_decomp_dev_ew). The
    LocallyLinearEmbedding helper image is this library's own (`fam2e_route_words` word 12 = -1), so no `second`."""
    var route = DeviceRoute(member_route_row_device(vendor))
    route.mode = mode
    route.vendor = vendor
    if kind == XDECOMP_KIND_IPCA:
        # the linalg stack's IPCA provider of this column (`seam_ipca`, once per route)
        route.entry = EntryRef(seam_ipca(), entry_ref_word(mode, vendor, IPCA_NATIVE_COUNT))
        # lane w530-t16: `second` the linalg stack's TSVD decomp provider of this column (`seam_tsvd_decomp`, as the PCA
        # row above), read only by get_covariance / get_precision (decomposition/xdecomp_member.mojo `_derived_ipca`:
        # PCA's factor-model query, one body); every other IncrementalPCA call reads `entry` as before
        route.second = EntryRef(seam_tsvd_decomp(), entry_ref_word(mode, vendor, TSVD_NATIVE_COUNT))
        route.has_second = True
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.flags = 0
        else:
            route.flags = XDECOMP_ROUTE_RESIDENT
            # THE RESIDENT ROUTE (lane w76a-route-sweep, 2026-12-14; `xdecomp_store_row`): the member's IPCA fit and
            # queries read a fold taken on the device out of the pool (x_decomp/ipca_native_provider.mojo
            # `_ipca_source_pool`); no door ever wired it, so a search's folds were gathered on the host
            xdecomp_store_row(route, mode, vendor)
        return route^
    if kind == XDECOMP_KIND_NMF or kind == XDECOMP_KIND_MBNMF:
        # the linalg stack's NMF provider of this column (`seam_nmf`, once per route); MiniBatchNMF's too (lane w736)
        route.entry = EntryRef(seam_nmf(), entry_ref_word(mode, vendor, NMF_NATIVE_COUNT))
        route.flags = XDECOMP_ROUTE_NMF_INVERSE
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            # THE RESIDENT ROUTE (lane w76a-route-sweep, as IncrementalPCA): NMF_FIT / NMF_INVERSE read the pool id
            # in place (x_decomp/nmf_native_provider.mojo `_nmf_source_pool`)
            xdecomp_store_row(route, mode, vendor)
        return route^
    route.entry = _xdecomp_table(mode, vendor)
    var flags = 0
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        flags = XDECOMP_ROUTE_POOL
    if _xdecomp_kit_kind(kind):
        flags |= _xdecomp_present() << XDECOMP_ROUTE_KIT_SHIFT
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            flags |= XDECOMP_ROUTE_KIT_RESIDENT
    route.flags = flags
    if kind == XDECOMP_KIND_ENVELOPE:
        # lane w520-s3a: `second` the x_prep transport of this column, read only by error_norm
        # (decomposition/xdecomp_member.mojo `_error_norm_mcd`: the covariance members' program, one body); every
        # other call of the kind reads `entry` as before
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.second = EntryRef(seam_xp_transport_host(), entry_ref_word(mode, vendor, XP_OP_COUNT))
        else:
            route.second = EntryRef(seam_xp_transport_device(), entry_ref_word(mode, vendor, XP_OP_COUNT))
        route.has_second = True
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        # THE RESIDENT ROUTE (lane w76-route-sweep, 2026-12-14): the x_decomp pool's scope transport in `fifth` with
        # SEQ_ROUTE_STORE on every table kind of a GPU column (XDECOMP_ROUTE_POOL), what the Python member door's
        # `_store_route` put there (bindings/member_xdecomp_boundary_door.mojo:360-384 at e8b04101e1^). The kinds that
        # read X through `_rows` (decomposition/xdecomp_member.mojo `_rows_kind`) then answer MEMBER_CAN_ROW_INDEX |
        # MEMBER_CAN_SCOPE, and a C search's fold inside its resident scope is taken ON THE DEVICE out of the pool
        # (core/seq_member_rows.mojo `member_rows_open`, prefix "x_decomp"); without it every fold was gathered on the
        # host by the caller. A call without a row index or scope reads X as before (the public door's plan carried
        # no store only because it never passed a scope).
        xdecomp_store_row(route, mode, vendor)
    return route^


def xdecomp_store_row(mut route: DeviceRoute, mode: Int, vendor: Int) raises:
    """THE RESIDENT ROUTE of a GPU column's XDecomp row (`xdecomp_route_row`): the x_decomp pool's scope transport
    (`seam_xd_store`) in `fifth` with SEQ_ROUTE_STORE, the pair core/seq_member_rows.mojo `seq_rows_route` reads.
    The caller names it in its GPU branch only. Once per route."""
    route.fifth = EntryRef(seam_xd_store(), entry_ref_word(mode, vendor, XP_OP_COUNT))
    route.has_fifth = True
    route.flags |= SEQ_ROUTE_STORE


def manifold_route_row(mode: Int, vendor: Int) raises -> DeviceRoute:
    """UMAP (core/manifold_member.mojo: `entry`, `second`, `third`): the UMAP operations entry; `second` / `third` the
    two x_decomp images the 'random' / 'pca' start runs on (`_umap_init_images`: the 'identical' image and the
    default mode's), both this library's own x_decomp table (an identical library holds the identical image; a fast
    library holds only its fast one, which then runs the start: module note). Read only by those two starts, which
    find their image words in NEW words 24 .. 29 (`fam2e_route_words`). flags 0 (MEMBER_CAN_NOTICES is a Python
    'multi_component' plan's capability mark; the C path reads no notices; MANIFOLD_FIT_IVF is the schema's fit
    flag, spec C19)."""
    var route = DeviceRoute(member_route_row_device(vendor))
    route.mode = mode
    route.vendor = vendor
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        route.entry = EntryRef(umap_ops_host_v1, entry_ref_word(mode, vendor, UMAP_OPERATION_COUNT))
    else:
        # the metrics store table the member resolves its resident store from (metrics/metrics_store_ref.mojo
        # `metrics_store_find`, by `entry`'s words), published before any member of this route asks: no image
        # publishes it in the C library (core/seam_metrics_store.mojo; lane w74-tables). One table read after the first.
        if not metrics_store_find(mode, vendor):
            seam_metrics_store_publish()
        route.entry = EntryRef(umap_ops_device_v1, entry_ref_word(mode, vendor, UMAP_OPERATION_COUNT))
    route.second = _xdecomp_table(mode, vendor)
    route.third = _xdecomp_table(mode, vendor)
    route.has_second = True
    route.has_third = True
    return route^


def cholesky_route_row(mode: Int, vendor: Int) raises -> DeviceRoute:
    """Cholesky (cholesky/cholesky_member.mojo; bindings/linalg_native_door.mojo `_chol_member_plan`): on a GPU column
    `entry` the GP image's table (`gp_table_resolve` of the image's key: `gp_native_v1[GPDeviceKernels]`, the entry
    _mojolearn_gp publishes); on the CPU column no slot (the linalg table runs through its record, NEW word [2])."""
    var route = DeviceRoute(member_route_row_device(vendor))
    route.mode = mode
    route.vendor = vendor
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        route.entry = EntryRef(prob_gp_device_table(), entry_ref_word(mode, vendor, GP_NATIVE_COUNT))
    return route^


def tsne_route_row(mode: Int, vendor: Int) raises -> DeviceRoute:
    """TSNE (umap/tsne_member.mojo; bindings/mani_tsne_native_unpack.mojo `_tsne_public_plan`): `entry` the ANN
    operations entry, `second` the decomposition image's PCA owned-fit entry. The Python plan fills `second` for
    init='pca' only; the member reads it for init='pca' only (umap/tsne_member.mojo:200), so a route of every init
    is the same answer."""
    var route = DeviceRoute(member_route_row_device(vendor))
    route.mode = mode
    route.vendor = vendor
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        route.entry = EntryRef(nbr_ann_host_entry(), entry_ref_word(mode, vendor, ANN_OPERATION_COUNT))
        route.second = EntryRef(pca_ops_host_v1, entry_ref_word(mode, vendor, PCA_OPERATION_COUNT))
    else:
        route.entry = EntryRef(nbr_ann_device_entry(), entry_ref_word(mode, vendor, ANN_OPERATION_COUNT))
        route.second = EntryRef(pca_ops_device_v1, entry_ref_word(mode, vendor, PCA_OPERATION_COUNT))
    route.has_second = True
    return route^


def fam2e_route_serves(family: Int) -> Bool:
    """Whether these rows route `family` on this library's column (each of the six has a row on both columns)."""
    return (family == MEMBER_FAMILY_PLS or family == MEMBER_FAMILY_DECOMPOSITION or family == MEMBER_FAMILY_XDECOMP
            or family == MEMBER_FAMILY_MANIFOLD or family == MEMBER_FAMILY_CHOLESKY or family == MEMBER_FAMILY_TSNE)


def fam2e_route_needs_kind(family: Int) -> Bool:
    """Whether the family's route depends on the estimator's kind: Decomposition (PCA and TruncatedSVD read
    different entries and flag words), XDecomp (IncrementalPCA and NMF have their own provider entries; the kit
    kinds their own flag bits) and PLS (PLSSVD's flag bit, PLS_ROUTE_SVD). The other three families have one route for
    every kind. tools/ops/capi_units.json "kind_families" is the split library's copy of this list."""
    return family == MEMBER_FAMILY_DECOMPOSITION or family == MEMBER_FAMILY_XDECOMP or family == MEMBER_FAMILY_PLS


def fam2e_route_refusal(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The refusal text of a request these rows cannot route, or "" when they can: a family they do not route, then
    the device, vendor and mode rule of core/member_route_rule.mojo in `member_route_refusal`'s order, then a
    kind-dependent family asked without its kind (`kind` -1). No state, no call; the success path builds nothing. A
    kind the family does not have is the member's to refuse at NEW, in its own words (no refusal is invented here)."""
    if not fam2e_route_serves(family):
        return ("NotImplementedError: mojolearn core: the " + member_family_name(family) + " member family ("
            + String(family) + ") has no route in these rows; they route " + FAM2E_ROUTE_FAMILIES)
    var refusal = member_route_device_refusal(device)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_vendor_refusal(vendor)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_mode_refusal(mode)
    if refusal.byte_length() > 0:
        return refusal^
    if kind < 0 and fam2e_route_needs_kind(family):
        return ("ValueError: mojolearn core: the " + member_family_name(family) + " member family's route depends "
            + "on the estimator's kind, and none was given; pass the kind")
    return String("")


def fam2e_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """`member_route`'s signature and meaning for the families whose route needs no kind (Manifold, Cholesky,
    Tsne); Pls, Decomposition and XDecomp are refused in words naming `fam2e_route_kind`, which their callers use."""
    return fam2e_route_kind(family, -1, device, mode, vendor)


def fam2e_route_kind(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a `family` member of `kind` on this library's column, as core/member_route_resolve.mojo
    `member_route`: `plan.family`, `plan.kind` (when given), `plan.member` (the family's member entry, capabilities 0)
    and `plan.route` (its entries, the library's mode and vendor words, the kind's row: exactly the route the
    family's Python door hands that kind). `kind` -1: none named (refused for a kind-dependent family). Raises
    `fam2e_route_refusal`'s words otherwise. Once per construction (the wiring lane keeps the plan with the state);
    word writes only, no lookup, no allocation, no call."""
    var refusal = fam2e_route_refusal(family, kind, device, mode, vendor)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var plan = MemberPlan()
    plan.family = family
    if kind >= 0:
        plan.kind = kind
    if family == MEMBER_FAMILY_PLS:
        plan.route = pls_route_row(m, v, kind)
        plan.member = MemberRef(EntryRef(pls_member_v2, 0), 0)
    elif family == MEMBER_FAMILY_DECOMPOSITION:
        plan.route = decomposition_route_row(m, v, kind)
        plan.member = MemberRef(EntryRef(decomposition_member_v2, 0), 0)
    elif family == MEMBER_FAMILY_XDECOMP:
        plan.route = xdecomp_route_row(m, v, kind)
        plan.member = MemberRef(EntryRef(xdecomp_member_v2, 0), 0)
    elif family == MEMBER_FAMILY_MANIFOLD:
        plan.route = manifold_route_row(m, v)
        plan.member = MemberRef(EntryRef(manifold_member_v2, 0), 0)
    elif family == MEMBER_FAMILY_CHOLESKY:
        plan.route = cholesky_route_row(m, v)
        plan.member = MemberRef(EntryRef(cholesky_member_v2, 0), 0)
    else:
        plan.route = tsne_route_row(m, v)
        plan.member = MemberRef(EntryRef(tsne_member_v2, 0), 0)
    return plan^


# ---- THE ROUTE WORDS (spec C20): NEW words the route fills, once per construction by name


def _xdecomp_image_words(mut words: List[Float64], at: Int, fast_label: Bool) raises:
    """Words [at, at + 3) of an x_decomp image as bindings/mani_kit_door.mojo `mk_image` admits it and
    bindings/member_xdecomp_boundary_door.mojo `_mani_route` writes it: the image's capability word as the kit reads
    it back (`MImage.capabilities`: XD_CAPABILITIES' resident / device-op / ordered-LLE bits), its ordered-LLE word
    (`fast_label`: the image was admitted under the mode name 'fast', whose cells are ordered on Metal only) and
    its key. One metadata call of this column's table."""
    var entry = _xdecomp_table(MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR)
    var caps = native_descriptor_call(entry.call, XD_CAPABILITIES, List[Int](), List[Int](), List[Float64]())
    var ordered = fast_label and MEMBER_ROUTE_VENDOR == VENDOR_METAL
    var image = MImage(entry, FAM2E_XDECOMP_IMAGE_KEY, caps, ordered, -1)
    words[at] = Float64(image.capabilities())
    words[at + 1] = 1.0 if image.lle_ordered else 0.0
    words[at + 2] = Float64(image.key)


#: The CPU column's linalg table record (core/neural_descriptor_run.mojo), made once per process: what the Python
#: door's `_chol_lin` connection holds for `_mojolearn_linalg_host` (`neural_descriptor_connect_once`: the table's
#: entry, its ABI name, one call count per operation and the call workspace). Its address is the record id the
#: Cholesky member's CPU route reads in NEW word [2]; a one-element heap list, so the address never moves.
struct Fam2eCholeskyRecord(Defaultable, Movable):
    var synchronization: List[Int64]
    var records: List[NeuralDescriptorRecord]

    def __init__(out self):
        # side-effect free (core/shared_slot.mojo FIRST CREATION): the record is made at the first use, locked
        self.synchronization = List[Int64](length=1, fill=0)
        self.records = List[NeuralDescriptorRecord]()


# V2 (lane device-lock): NeuralDescriptorRecord gained `work` (the element layout of `records`; core/shared_slot.mojo
# THE RULE: the name and the version move together)
comptime _CHOLESKY_RECORD = SharedSlot[Fam2eCholeskyRecord, "MojolearnCapiCholeskyLinalgRecordV2", 2]


def cholesky_linalg_record() raises -> Int:
    """The id of the CPU column's linalg table record (created at the first call, kept for the process; the lock
    covers only that test and the creation). The Python door admits each operation on the record first (a call
    count, and a refusal of an operation outside the table); the member's three operations are fixed table words
    (LIN_OP_CHOL_FACTOR / _SOLVE / _JITTER), so this path counts nothing."""
    var slot = _CHOLESKY_RECORD.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        if len(slot[].records) == 0:
            # the CPU column's linalg table (the linalg stack's entry, `seam_linalg_native`: once per process)
            slot[].records.append(NeuralDescriptorRecord(String(LINALG_NATIVE_ABI_NAME), seam_linalg_native(),
                                                         LIN_OPERATION_COUNT))
        return Int(slot[].records.unsafe_ptr())
    finally:
        shared_slot_unlock(lock)


def _cholesky_profile_jitter(record: Int) raises -> Float64:
    """The profile's pinned ridge read from this column's table, as the Python door's `_chol_jitter`: the GP table's
    GP_CHOL_JITTER on a GPU column, the linalg table's LIN_OP_CHOL_JITTER (one float64 word) on the CPU column."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var word = List[Float64](length=1, fill=0.0)
        _ = neural_descriptor_record_call(record, LIN_OP_CHOL_JITTER, [Int(word.unsafe_ptr())], List[Int](),
                                          List[Float64]())
        var value = word[0]
        return value
    else:
        return GPDriver(prob_gp_device_table()).chol_jitter()


def fam2e_route_words(family: Int, kind: Int, mut words: List[Float64]) raises:
    """The NEW words the route fills (core/schema/*.json "route_words", spec C20), into the words the schema packed
    for a construction by name of `family` / `kind`, before MEMBER_OP_NEW. Once per construction.

      XDecomp Isomap 16, LocallyLinearEmbedding 17, MDS 18, ClassicalMDS 19: [1 .. 3] this library's x_decomp image
        (`_mani_route`); LLE [12] -1 (the helper image is the route's own: one library, one mode), [13], [14] 0
      Manifold UMAP, init 'random' / 'pca' (word 20): [24 .. 26] the 'identical' image, [27 .. 29] the default mode's
        (`_umap_init_images`), both this library's x_decomp image; any other init: nothing (the plan sends zeros)
      Cholesky: [1] on entry jitter's none flag (core/schema/cholesky.json `"none_flag_word": 1`: 1 a jitter was
        given, 0 jitter=None), read first; then [1] the image (1 the GP table on a GPU column, 0 the linalg CPU
        table), [2] the linalg record id (CPU column; 0 on a GPU column), and for jitter=None [3] the profile's ridge
        from the same table (bindings/linalg_native_door.mojo:323 `_chol_jitter`). A given jitter is kept whatever its
        value (0.0 adds none; NaN is factored with, as the Python door does).
    Every other family / kind: nothing."""
    if family == MEMBER_FAMILY_XDECOMP:
        if kind == XDECOMP_KIND_ISOMAP or kind == XDECOMP_KIND_LLE or kind == XDECOMP_KIND_MDS or kind == XDECOMP_KIND_CMDS:
            if len(words) < 4:
                raise Error("RuntimeError: mojolearn core: the " + member_family_name(family) + " route words need "
                    + "four NEW words, got " + String(len(words)))
            _xdecomp_image_words(words, 1, MEMBER_ROUTE_MODE == 0)
            if kind == XDECOMP_KIND_LLE:
                if len(words) < XDECOMP_LLE_HELPER_WORD + 3:
                    raise Error("RuntimeError: mojolearn core: the LocallyLinearEmbedding route words need "
                        + String(XDECOMP_LLE_HELPER_WORD + 3) + " NEW words, got " + String(len(words)))
                words[XDECOMP_LLE_HELPER_WORD] = -1.0
                words[XDECOMP_LLE_HELPER_WORD + 1] = 0.0
                words[XDECOMP_LLE_HELPER_WORD + 2] = 0.0
    elif family == MEMBER_FAMILY_MANIFOLD:
        if len(words) < MF_INIT_WORD + 10:
            raise Error("RuntimeError: mojolearn core: the UMAP route words need " + String(MF_INIT_WORD + 10)
                + " NEW words, got " + String(len(words)))
        var code = Int(words[MF_INIT_WORD])
        if code == MANIFOLD_INIT_RANDOM or code == MANIFOLD_INIT_PCA:
            # the 'identical' image (admitted under the name 'identical': never ordered), then the default mode's
            _xdecomp_image_words(words, MF_INIT_WORD + 4, False)
            _xdecomp_image_words(words, MF_INIT_WORD + 7, MEMBER_ROUTE_MODE == 0)
    elif family == MEMBER_FAMILY_CHOLESKY:
        if len(words) <= CHOLESKY_JITTER_WORD:
            raise Error("RuntimeError: mojolearn core: the Cholesky route words need four NEW words, got "
                + String(len(words)))
        # jitter's none flag (the schema's none_flag_word, packed into the route word the row overwrites next)
        var given = words[CHOLESKY_IMAGE_WORD] != 0.0
        var record = 0
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            record = cholesky_linalg_record()
            words[CHOLESKY_IMAGE_WORD] = 0.0
            words[CHOLESKY_RECORD_WORD] = Float64(record)
        else:
            words[CHOLESKY_IMAGE_WORD] = 1.0
            words[CHOLESKY_RECORD_WORD] = 0.0
        if not given:
            words[CHOLESKY_JITTER_WORD] = _cholesky_profile_jitter(record)

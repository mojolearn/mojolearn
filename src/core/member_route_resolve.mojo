# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MEMBER ROUTE IN CORE (lane CAPI, 2026-12-05; GPU column and both numeric modes: lane CAPI-DEVICES,
2026-12-06): for (family, device, numeric mode, vendor), the filled `MemberPlan` (the family's member entry and its
`DeviceRoute`) a member call needs, with NO Python and NO image loaded by Python, or a refusal in words.

ONE LIBRARY PER COLUMN AND MODE (core/member_route_rule.mojo, the GPU wheels' mechanism): the kernel tables of the
library's own column are compiled into it and named here at compile time; the request rule (device, mode, vendor)
is core/member_route_rule.mojo's. The route's WORDS (which slots, their layout words, the family flags) are the
family's ONE route row, shared with the Python adapter's member doors (core/member_route_rows.mojo;
glm/linear_route.mojo `linear_route_slots` / `_weighted_slot` / `_tsqr_slot`): the doors fill the same rows from
the entries the loaded images published, this resolver from the tables compiled in. The entries named here are
exactly the ones those images publish (the host images on the CPU column, the GPU images on a GPU column):

  family   CPU column (-D MOJOLEARN_COLUMN_CPU)              GPU column (one vendor, one mode)
  SCALER   scaler_native_v1[ScalerHostKernels]               scaler_native_v1[ScalerDeviceKernels]
           + x_prep_transport_host_v1                        + x_prep_transport_device_v1
                                                             + prep_member_store_v1 (fifth; SCALER_ROUTE_STORE)
           flags: the kernels' own direct answer (host 0, device SCALER_ROUTE_DIRECT)
  KMEANS   kmeans_host_native_v1                             kmeans_device_native_v1
           flags: the entry's KMEANS_CAPABILITIES word (one metadata call)
  LINEAR   linear_fit_host_v1, linear_predict_host_v1,       linear_fit_device_v1, linear_predict_device_v1,
           ridge_fit_host_v1, x_linear_tsqr_host_v1          ridge_fit_device_v1, x_linear_tsqr_device_v1
           (both kinds get both solver slots; each kind reads only its own); fifth: the x_metrics R^2 program
           (score; metrics_program_host_v1 / metrics_program_device_v1, lane M-NB)
  FOREST   rf_host_forest_entry_native                       rf_gpu_forest_entry_native
           (ensemble/mojolearn_rf_host_run.mojo)             (ensemble/mojolearn_rf_gpu_run.mojo)
           under the word entry_ref_word(mode, vendor, XF_OP_COUNT)

The device kernels upload the caller's host buffers themselves, once per call, on their process-lifetime context
(`process_ctx[...]`: created at the first GPU member, kept for the process, never per call), exactly as they do under
the Python door: the library owns the device context through those named slots. A family with no row on this
column is refused in words naming the routed ones; nothing substitutes a CPU route for a missing GPU kernel.

A GPU column's names are compiled only in a GPU build (`comptime if not MEMBER_ROUTE_COLUMN_HOST`): a host build
would elaborate the device kernels ("target 'unknown' is not supported"), as checks/native_tests/kmeans_member_scope.mojo
guards them.

THE OTHER FAMILIES (family wave pass 2, wired by lane PASS2-WIRE, 2026-12-06): each pass 2 lane's rows file names its
families' entries the same way and answers with the same `MemberPlan`; `member_route` dispatches to it first:

  core/member_route_rows_fam2a.mojo   Logistic, XLinear, Sgd, Cd, LinearSvm
  core/member_route_rows_fam2b.mojo   KernelSvm, KernelRidge, KernelApprox, NaiveBayes, Discriminant, Gp
  core/member_route_rows_fam2c.mojo   Tree, ExtraTrees, Dart, IsolationForest
  core/member_route_rows_p3gbdt.mojo  Gbdt (pass 3, lane M-GBDT: both columns, every kind)
  core/member_route_rows_split.mojo   Split (pass 3, lane N-SPLIT)
  core/member_route_rows_fam2d.mojo   Neighbors, XNeighbors, XCluster, Mixture, Density, Hdbscan, Hierarchy, Spectral
  core/member_route_rows_fam2e.mojo   Pls, Decomposition, XDecomp, Manifold, Cholesky, Tsne
  core/member_route_rows_fam2f.mojo   Prep, Select
  core/member_route_rows_fam2g.mojo   Mlp, Sequence, Cnn, ForecastSeq
  tsa/member_route_rows_forecast.mojo Forecast (ARIMA; moved out of fam2g unchanged, lane layer-seq)

THE KIND (~/mojolearn-evidence/briefs-20261205/afam2-d-RESULT.md section 2): the route of Density (its entry),
XCluster (its third slot), XNeighbors (KernelPCA's eigensolver, OneClassSVM's resident solve), Decomposition and
XDecomp (each kind's provider and flags) depends on the estimator's kind, so `member_route` takes it: a state made by
name passes its schema estimator's kind, a state made from raw NEW words the kind its NEW word 0 names
(`member_route_new_kind`). MEMBER_ROUTE_KIND_NONE: none named (refused for a kind-dependent family);
MEMBER_ROUTE_KIND_ANY: a question that names no estimator (the route check, the family's union capabilities). THE
ROUTE IS RESOLVED ONCE, at the state's construction, and kept with the state (capi: core/member_state_table.mojo; the
Mojo API: `Member.plan`); no later call resolves it again.

THE ROUTE WORDS (spec C20): `member_route_words` writes the NEW words a member reads from its IMAGE (the Python doors
read them from the loaded binding) into a construction by name's packed words, once, before NEW.

Callers: the C library root (capi/mojolearn_core_capi.mojo) and the Mojo API (mojo_api/member.mojo, through
core/member_host_door.mojo). An image that does not import this file compiles none of the tables it names.

`MemberPlan.member.capabilities` is left 0 (no probe): a caller that wants the mask asks MEMBER_OP_CAPABILITIES
itself. Resolution is a metadata operation with no independent numerical work to split: a handful of word writes
and, for KMeans and a few pass 2 families, one metadata call of a compiled entry; once per state.
"""
from core.column_metal_rule import column_metal_device_refusal  # a Metal library on a Mac that cannot run it
from core.device_route import DeviceRoute
from core.entry_table import EntryRef, entry_ref_word
from core.abi.abi_core import MemberPlan, MemberRef
from core.member_work_address import member_work_address  # lane fix-locks: the work address (was device_work_at here)
from core.member_families import (
    MEMBER_FAMILY_SCALER, MEMBER_FAMILY_KMEANS, MEMBER_FAMILY_LINEAR, MEMBER_FAMILY_FOREST, MEMBER_FAMILIES_LIMIT,
    MEMBER_FAMILY_NN_LAYER, member_family_name,
)
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_DEVICE, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE,
    member_route_device_refusal, member_route_mode_refusal, member_route_vendor_refusal, member_route_column_name,
)
# Scaler / KMeans / Linear and Forest: their rows (and the entries above them) moved unchanged to
# core/member_route_rows_own.mojo and core/member_route_rows_forest.mojo by lane split-build, 2026-12-08, so the units
# of the split C library can hold them (classical and trees)
from glm.member_route_rows_own import own_route_serves, own_route_row
from ensemble.member_route_rows_forest import forest_route_serves, forest_route_row
# KMeans' row (moved unchanged out of the own rows by lane untangle2-map, O4: unit cluster holds it)
from cluster.member_route_rows_kmeans import kmeans_rows_serves, kmeans_rows_route
# The pass 2 families (module note)
from glm.member_route_rows_fam2a import fam2a_route_serves, fam2a_route
from kernel_methods.member_route_rows_fam2b import fam2b_route_serves, fam2b_route
# NaiveBayes, Discriminant, Gp: fam2b's rows moved unchanged (lane split-build round 3)
from gaussian_process.member_route_rows_fam2bp import fam2bp_route_serves, fam2bp_route
from xtrees.member_route_rows_fam2c import fam2c_route_serves, fam2c_route
from cluster.member_route_rows_fam2d import (
    fam2d_route_serves, fam2d_route_refusal, fam2d_route, fam2d_new_kind, fam2d_route_words,
)
# lane w981 (2026-12-28): the fam2d rows by unit of the split library: Neighbors and XNeighbors stay in the file above;
# XCluster and Mixture, then Density, Hdbscan and Hierarchy, then Spectral, each in a rows file of its own (the same
# statements), asked in the families' old order
from cluster.member_route_rows_fam2x import fam2x_route_serves, fam2x_route_refusal, fam2x_route, fam2x_new_kind
from dbscan.member_route_rows_density import (
    dens_route_serves, dens_route_refusal, dens_route, dens_new_kind, dens_route_words,
)
from spectral.member_route_rows_spectral import (
    spectral_rows_serves, spectral_rows_refusal, spectral_rows_route, spectral_rows_words,
)
from decomposition.member_route_rows_fam2e import (
    fam2e_route_serves, fam2e_route_refusal, fam2e_route_kind, fam2e_route_needs_kind, fam2e_route_words,
)
from metricsfn.member_route_rows_fam2f import fam2f_route_serves, fam2f_route, fam2f_route_words
from sequence.member_route_rows_fam2g import fam2g_route_serves, fam2g_route
from tsa.member_route_rows_forecast import forecast_route_serves, forecast_route
# The META family ENSEMBLE (lane E0's route row, wired by lane P3-W1: E0 W-1): its plan's six NEW words come only from
# a kind's admission (core/meta_admit.mojo `meta_admit_plan`), so a construction from raw words names no plan store
# entry and is refused by the member in its words
from ensemble.member_route_rows_meta import meta_route_serves, meta_route, meta_route_refusal
# ---- the wave-1 member lanes' rows files (W1 / W2 add one import and their dispatch lines per
#      core/member_route_rows_<lane>.mojo; wired by W1C-CAPI, 2026-12-06)
# lane M-GBDT: Gbdt (16) on both columns (moved out of fam2c with the GBDT GPU guard)
from gbdt.member_route_rows_p3gbdt import p3gbdt_route_serves, p3gbdt_route, p3gbdt_route_refusal
# lane N-SPLIT: the splitters (57)
from model_selection.member_route_rows_split import split_route_serves, split_route, split_route_refusal
# lane M-TREES: the Forest row's x_trees glue (`third`: apply, staged_predict, predict_with_leaves) is in
# core/member_route_rows_own.mojo with the Forest row
# ---- the second batch's rows files (wired by W2-CAPI, 2026-12-06: each lane's audited WIRING LINES)
# lane N-SURV: Survival (44), Survx (45)
from survival.member_route_rows_surv import surv_route_serves, surv_route, surv_route_refusal
# lane N-SEQSS: SeqMC (46), StateSpace (47)
from seqmc.member_route_rows_p3seqss import p3seqss_route_serves, p3seqss_route
# lane N-MIXBAYES: MixedModels (48), Bayes (49)
from mixedmodels.member_route_rows_p3mixbayes import p3mixbayes_route_serves, p3mixbayes_route
# lane N-NLME: Nlme (50)
from nlme.member_route_rows_p3nlme import p3nlme_route_serves, p3nlme_route
# lane N-GEO: Geostat (51)
from geostat.member_route_rows_p3geo import p3geo_route_serves, p3geo_route
# lane N-RAND: Copula (52), RandStream (53)
from randstreams.member_route_rows_p3rand import p3rand_route_serves, p3rand_route, p3rand_route_refusal
# lane N-FCST: ForecastX (58) (its row depends on the kind; AutoARIMA's and ProphetForecaster's members by kind)
from tsa.forecast_x_rows import forecast_x_route_serves, forecast_x_route
# lane N-GRAPH: Graph (59)
from cluster.member_route_rows_graph import graph_route_serves, graph_route_refusal, graph_route
# lane N-SIGSPEC: Signal (60), Fft (61)
from signal.member_route_rows_sigspec import sigspec_route_serves, sigspec_route, sigspec_route_refusal
# lane NEW-BIOMED: Biomed (73)
from biomed.member_route_rows_biomed import biomed_route_serves, biomed_route, biomed_route_refusal
# lane NEW-CSP: SignalSpatial (74)
from signal.member_route_rows_new_csp import signal_spatial_route_serves, signal_spatial_route
# lane NEW-FINANCE: Covariance (75)
from covariance.member_route_rows_new_finance import finance_route_serves, finance_route
# lane w550-a4: LinearExt (79)
from x_linear.member_route_rows_linext import linext_route_serves, linext_route
# lane w738: ClusterExt (81)
from cluster.member_route_rows_clext import clext_route_serves, clext_route
# lane w742: ImageFeatures (82)
from image.member_route_rows_patches import patches_route_serves, patches_route
# lane w743: Dummy (83)
from x_prep.member_route_rows_dummy import dummy_route_serves, dummy_route
# lane w1393: TimeSeries (84)
from tsml.member_route_rows_tsml import tsml_route_serves, tsml_route
# ---- wave 1 of "everything behind the C interface" (lane wire-core, 2026-12-07; docs/plans/WIRE_WAVE1_CONTRACT.md A1):
# each lane's rows file, one import and its dispatch lines (the lanes' RESULT "WIRING")
# lane NN1: NnSession (62)
from autograd.member_route_rows_nn1 import nn1_route_serves, nn1_route
# lane NN3: NnBlock (65)
from mamba.member_route_rows_nn3 import nn3_route_serves, nn3_route
# lane NN2b: NnSchedule (67), NnGenerator (68)
from training.member_route_rows_nn2b import nn2b_route_serves, nn2b_route, nn2b_route_refusal
# lane LM1: LmTokenizer (70)
from tokenizer.member_route_rows_lm1 import lm1_route_serves, lm1_route, lm1_route_refusal
# lane w550-a17: TextFeatures (78)
from tokenizer.member_route_rows_textfeat import textfeat_route_serves, textfeat_route, textfeat_route_refusal
# lane w630 (task L7): SingleCellData (80), the native AnnData-compatible container
from formats.member_route_rows_scd import scd_route_serves, scd_route, scd_route_refusal
# lane LM2: LmByte (71)
from training.member_route_rows_lm2 import lm2_route_serves, lm2_route, lm2_route_refusal
# lane LM3: LmCausal (72)
from transformer.member_route_rows_lm3 import lm3_route_serves, lm3_route, lm3_route_refusal
# lane causal: Causal (54)
from causal.member_route_rows_causal import causal_route_serves, causal_route, causal_route_refusal
# lane misc-a: Explain (56; ImportedTreeModel)
from xtrees.member_route_rows_explain import explain_route_serves, explain_route_kind
# the second wave (lane integ2; misc-a2 W-ROUTE-2): Conformal (55)
from conformal.member_route_rows_conformal import conformal_route_serves, conformal_route, conformal_route_refusal
# (lane P1b's Parallel family, 76, is gone with its four holder classes: lane w540-p4, NO_DUPLICATES P4)
# lane P1c: CrossVendor (77)
from training.member_route_rows_p1c import p1c_route_serves, p1c_route, p1c_route_refusal
# wave 2 (lane wire-core2): NnSequential (63) and NnLayer (64) by kind (nn-cnn 0-11, nn-graph 12, 13, 15, 16, nn2a
# 14 and 17-21), NnScvi (69)
from sequence.member_route_rows_nn2a import nn2a_route_serves, nn2a_route, nn2a_route_refusal, nn2a_layer_kind_served
from x_cnn.member_route_rows_nncnn import nncnn_route, nncnn_route_refusal, nncnn_kind_served
from x_cnn.member_route_rows_nngraph import nngraph_route_serves, nngraph_route, nngraph_route_refusal
from scvi.member_route_rows_nnscvi import nnscvi_route_serves, nnscvi_route, nnscvi_route_refusal

#: The families this resolver routes (on either column), for the refusal's words. tools/ops/gen_member_schema.py
#: reads this ONE literal (its regex: one line, "Name (n), ...") to mark every schema family routed (spec C31).
#: Gbdt (16) is routed on both columns (core/member_route_rows_p3gbdt.mojo, lane M-GBDT), every kind.
#: The literal spells P3GBDT_ROUTE_FAMILIES ("Gbdt (16)") and SPLIT_ROUTE_FAMILIES ("Split (57)") out, as the
#: generator reads this one line; so the second batch's (W2-CAPI: each rows file's *_ROUTE_FAMILIES, numbered).
comptime MEMBER_ROUTE_FAMILIES = "Scaler (34), KMeans (24), Linear (0), Forest (14), Logistic (1), XLinear (2), Sgd (3), Cd (4), LinearSvm (5), KernelSvm (6), KernelRidge (7), KernelApprox (8), NaiveBayes (9), Discriminant (10), Gp (23), Tree (13), ExtraTrees (15), Gbdt (16), Dart (17), IsolationForest (18), Neighbors (11), XNeighbors (12), XCluster (25), Mixture (26), Density (27), Hdbscan (28), Hierarchy (29), Spectral (30), Pls (22), Decomposition (31), XDecomp (32), Manifold (33), Cholesky (38), Tsne (42), Prep (35), Select (36), Mlp (19), Sequence (20), Cnn (21), Forecast (37), ForecastSeq (43), Ensemble (39), Split (57), Survival (44), Survx (45), SeqMC (46), StateSpace (47), MixedModels (48), Bayes (49), Nlme (50), Geostat (51), Copula (52), RandStream (53), ForecastX (58), Graph (59), Signal (60), Fft (61), Biomed (73), SignalSpatial (74), Covariance (75), Causal (54), Explain (56), NnSession (62), NnBlock (65), NnSchedule (67), NnGenerator (68), LmTokenizer (70), LmByte (71), LmCausal (72), CrossVendor (77), NnSequential (63), NnLayer (64), NnScvi (69), NnOptim (66), Conformal (55), TextFeatures (78), LinearExt (79), SingleCellData (80), ClusterExt (81), ImageFeatures (82), Dummy (83), TimeSeries (84)"

#: `member_route`'s kind when none is named (refused for a kind-dependent family) and when the question names no
#: estimator (the route check, the family's union capabilities: the kind rule is skipped). The words of
#: core/member_route_rows_fam2d.mojo FAM2D_KIND_NONE / FAM2D_KIND_ANY.
comptime MEMBER_ROUTE_KIND_NONE = -1
comptime MEMBER_ROUTE_KIND_ANY = -2


def _own_serves(family: Int) -> Bool:
    """The four families whose rows this resolver held (core/member_route_rows_own.mojo and
    core/member_route_rows_forest.mojo since lane split-build; KMeans' cluster/member_route_rows_kmeans.mojo since lane
    untangle2-map: the same four families, one more compare)."""
    return own_route_serves(family) or forest_route_serves(family) or kmeans_rows_serves(family)


@always_inline
def _fam2e_kind(kind: Int) -> Int:
    """The kind core/member_route_rows_fam2e.mojo is asked with: MEMBER_ROUTE_KIND_ANY is any kind's route (the
    family's union capabilities read no kind slot: core/decomposition_member.mojo CAPABILITIES reads only
    route.has_fourth, core/xdecomp_member.mojo `_capabilities` with state 0 answers the union), so kind 0's."""
    return 0 if kind == MEMBER_ROUTE_KIND_ANY else kind


def member_route_refusal(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The refusal text of a request this library cannot route, or "" when it can (core/member_route_rule.mojo:
    device -1 / DEVICE_INSTALL, mode -1 and vendor -1 are the library's own; `kind` the estimator's,
    MEMBER_ROUTE_KIND_NONE or MEMBER_ROUTE_KIND_ANY). No state, no call; the success path builds nothing."""
    if family < 0 or family >= MEMBER_FAMILIES_LIMIT:
        return "ValueError: mojolearn core: unknown member family " + String(family)
    var refusal = column_metal_device_refusal(device, mode)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_device_refusal(device)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_vendor_refusal(vendor)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_mode_refusal(mode)
    if refusal.byte_length() > 0:
        return refusal^
    if p3gbdt_route_serves(family):
        return p3gbdt_route_refusal(family, kind, device, mode, vendor)  # (the HostGBDT kind rule went with HostGBDT, 2026-12-17)
    if not member_route_serves(family):
        return ("NotImplementedError: mojolearn core: the " + member_family_name(family) + " member family ("
            + String(family) + ") has no route in this library (" + member_route_column_name() + "); routed: "
            + MEMBER_ROUTE_FAMILIES)
    if fam2d_route_serves(family):
        return fam2d_route_refusal(family, kind, device, mode, vendor)  # the kind rule
    if fam2x_route_serves(family):
        return fam2x_route_refusal(family, kind, device, mode, vendor)  # the kind rule
    if dens_route_serves(family):
        return dens_route_refusal(family, kind, device, mode, vendor)  # the kind rule
    if spectral_rows_serves(family):
        return spectral_rows_refusal(family, device, mode, vendor)
    if fam2e_route_serves(family):
        return fam2e_route_refusal(family, _fam2e_kind(kind), device, mode, vendor)  # the kind rule
    if meta_route_serves(family):
        return meta_route_refusal(family, device, mode, vendor)
    if split_route_serves(family):
        return split_route_refusal(family, device, mode, vendor)
    # the second batch's family rules (W2-CAPI; the lanes whose WIRING LINES name a refusal: graph, rand, surv,
    # sigspec, biomed; the others' refusal is the generic rule's above)
    if surv_route_serves(family):
        return surv_route_refusal(family, device, mode, vendor)
    if p3rand_route_serves(family):
        return p3rand_route_refusal(family, device, mode, vendor)
    if graph_route_serves(family):
        return graph_route_refusal(family, device, mode, vendor)
    if sigspec_route_serves(family):
        return sigspec_route_refusal(family, device, mode, vendor)
    if biomed_route_serves(family):
        return biomed_route_refusal(family, device, mode, vendor)
    if _own_serves(family):
        # lane audit-wire: this file's four families have no rule of their own; they answered "" here before the
        # waves' rows were added below, and still do without walking them
        return String("")
    # wave 1 (lane wire-core): the rows files that state their own request rule
    if nn2b_route_serves(family):
        return nn2b_route_refusal(family, device, mode, vendor)
    if lm1_route_serves(family):
        return lm1_route_refusal(family, device, mode, vendor)
    if textfeat_route_serves(family):
        return textfeat_route_refusal(family, device, mode, vendor)
    if scd_route_serves(family):
        return scd_route_refusal(family, device, mode, vendor)
    if lm2_route_serves(family):
        return lm2_route_refusal(family, device, mode, vendor)
    if lm3_route_serves(family):
        return lm3_route_refusal(family, device, mode, vendor)
    if causal_route_serves(family):
        return causal_route_refusal(family, device, mode, vendor)
    if p1c_route_serves(family):
        return p1c_route_refusal(family, device, mode, vendor)
    if conformal_route_serves(family):
        return conformal_route_refusal(family, device, mode, vendor)
    # wave 2 (lane wire-core2)
    if family == MEMBER_FAMILY_NN_LAYER:
        return _nn_layer_refusal(kind, device, mode, vendor)  # the kind rule: three rows files by kind
    if nn2a_route_serves(family):
        return nn2a_route_refusal(family, device, mode, vendor)
    if nnscvi_route_serves(family):
        return nnscvi_route_refusal(family, device, mode, vendor)
    return String("")


def _nn_layer_rows(kind: Int) -> Int:
    """THE NN_LAYER KIND SPLIT (lane wire-core2; family 64 is asked BY KIND, one place): 0 lane nn-cnn's rows (kinds
    0-11), 1 lane nn-graph's (12, 13, 15, 16), 2 lane nn2a's (14, 17-21 and MEMBER_ROUTE_KIND_ANY), -1 none (an unknown
    kind or MEMBER_ROUTE_KIND_NONE). A few compares, once per construction or route question."""
    if nncnn_kind_served(kind):
        return 0
    if nngraph_route_serves(MEMBER_FAMILY_NN_LAYER, kind):
        return 1
    if nn2a_layer_kind_served(kind):
        return 2
    return -1


def _nn_layer_refusal(kind: Int, device: Int, mode: Int, vendor: Int) -> String:
    """`member_route_refusal` of family NN_LAYER: the refusal of the kind's rows file, a missing kind in the words of
    the other kind-dependent families (core/member_route_rows_fam2d.mojo), an unknown kind named."""
    var rows = _nn_layer_rows(kind)
    if rows == 0:
        return nncnn_route_refusal(MEMBER_FAMILY_NN_LAYER, device, mode, vendor)
    if rows == 1:
        return nngraph_route_refusal(MEMBER_FAMILY_NN_LAYER, kind, device, mode, vendor)
    if rows == 2:
        return nn2a_route_refusal(MEMBER_FAMILY_NN_LAYER, device, mode, vendor)
    if kind == MEMBER_ROUTE_KIND_NONE:
        return ("ValueError: mojolearn core: the " + member_family_name(MEMBER_FAMILY_NN_LAYER) + " member family's "
            + "route depends on the estimator's kind (NEW word 0), and none was given")
    return ("ValueError: mojolearn core: the " + member_family_name(MEMBER_FAMILY_NN_LAYER) + " member family has no "
        + "kind " + String(kind))


def member_route_unit(family: Int) -> Int:
    """The library unit that holds `family`'s row: -1 here, the single library, whose rows are compiled in (lane w1110e; the
    split form answers the unit, capi/split/front/core/member_route_resolve.mojo, so that a session asks the unit that holds
    a class for the derivative rules of its methods: capi/mojolearn_core_capi.mojo `_function_reads_inside`,
    core/rule_route.mojo RULE_UNIT_OF). Once per estimator node per session; no state."""
    return -1


def member_route_serves(family: Int) -> Bool:
    """Whether this library routes `family` on its column (the four families of this file, every pass 2 lane's, the
    META family's and the pass 3 lanes')."""
    return (_own_serves(family) or fam2a_route_serves(family) or fam2b_route_serves(family)
            or fam2bp_route_serves(family) or fam2c_route_serves(family) or fam2d_route_serves(family)
            or fam2x_route_serves(family) or dens_route_serves(family) or spectral_rows_serves(family)
            or fam2e_route_serves(family)
            or fam2f_route_serves(family) or fam2g_route_serves(family) or forecast_route_serves(family)
            or meta_route_serves(family)
            or p3gbdt_route_serves(family) or split_route_serves(family) or _second_batch_serves(family)
            or _wave1_serves(family) or nn2a_route_serves(family) or nnscvi_route_serves(family))


def _wave1_serves(family: Int) -> Bool:
    """Wave 1 of everything behind the C interface (lane wire-core): one compare each, once per state or question."""
    return (nn1_route_serves(family) or nn3_route_serves(family) or nn2b_route_serves(family)
            or lm1_route_serves(family) or lm2_route_serves(family) or lm3_route_serves(family)
            or textfeat_route_serves(family) or scd_route_serves(family)
            or causal_route_serves(family) or explain_route_serves(family)
            or p1c_route_serves(family) or conformal_route_serves(family))


def _second_batch_serves(family: Int) -> Bool:
    """The second batch's families (W2-CAPI): one compare each, once per state (construction) or route question."""
    return (surv_route_serves(family) or p3seqss_route_serves(family) or p3mixbayes_route_serves(family)
            or p3nlme_route_serves(family) or p3geo_route_serves(family) or p3rand_route_serves(family)
            or forecast_x_route_serves(family) or graph_route_serves(family) or sigspec_route_serves(family)
            or biomed_route_serves(family) or signal_spatial_route_serves(family) or finance_route_serves(family)
            or linext_route_serves(family) or clext_route_serves(family) or patches_route_serves(family)
            or dummy_route_serves(family) or tsml_route_serves(family))


def member_route_new_kind(family: Int, params: Int, count: Int) -> Int:
    """The kind a state made from raw NEW words names (C `mojolearn_member_new`, the Mojo API's `Member(family,
    params)`): NEW word 0 of a kind-dependent family (`params` the address of `count` float64 words; Density,
    XCluster, XNeighbors: core/member_route_rows_fam2d.mojo `fam2d_new_kind`; Decomposition "[0] kind",
    core/decomposition_member.mojo; XDecomp "[0] kind", core/xdecomp_member.mojo), else MEMBER_ROUTE_KIND_NONE.
    One load, once per construction."""
    if fam2d_route_serves(family):
        return fam2d_new_kind(family, params, count)
    if fam2x_route_serves(family):
        return fam2x_new_kind(family, params, count)
    if dens_route_serves(family):
        return dens_new_kind(family, params, count)
    if spectral_rows_serves(family):
        return MEMBER_ROUTE_KIND_NONE  # no kind-dependent route (what the fam2d rows answered for it)
    if (fam2e_route_needs_kind(family) or family == MEMBER_FAMILY_NN_LAYER) and params != 0 and count >= 1:
        # NN_LAYER (lane nn-graph W2, applied by lane wire-core2): NEW word 0 is the layer kind, which picks its rows
        return Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=params)[])
    return MEMBER_ROUTE_KIND_NONE


def member_route_words(family: Int, kind: Int, plan: MemberPlan, mut words: List[Float64]) raises:
    """THE ROUTE WORDS (spec C20): the NEW words a member of (`family`, `kind`) reads from its IMAGE, written into a
    construction by name's packed `words` once, before NEW (`plan` is `member_route`'s for the same family and
    kind). The words may grow (a member's trailing image words): the caller takes `words`' address after this.
    Families with no route word: nothing."""
    if fam2d_route_serves(family):
        fam2d_route_words(family, kind, plan, words)
    elif dens_route_serves(family):
        dens_route_words(family, kind, words)
    elif spectral_rows_serves(family):
        spectral_rows_words(family, plan, words)
    elif fam2e_route_serves(family):
        fam2e_route_words(family, kind, words)
    elif fam2f_route_serves(family):
        fam2f_route_words(family, kind, words)


@always_inline
def _with_kind(var plan: MemberPlan, kind: Int) -> MemberPlan:
    if kind >= 0:
        plan.kind = kind
    return plan^


def member_route(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a `family` member of `kind` on this library's column: `plan.family`, `plan.kind` (when named),
    `plan.member` (the family's member entry, capabilities 0) and `plan.route` (its kernel entries, the library's mode
    and vendor words, the family's row, the kind's slots); params, devices, scope and pins are the caller's. Raises
    `member_route_refusal`'s words otherwise. The route's mode is the library's (a `fast` an identical library
    answers runs the identical kernels). ONCE PER STATE, at its construction (module note).

    THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): a GPU route's member ref gets the
    device-work table's address here, once per state, so every `member_call` of the state (fit, predict, export,
    free, a META's nested members) holds the device's lock with no lookup; a CPU route gets 0 (nothing taken), except a
    family whose CPU-column code uses a shared CPU context (lane fix-locks). This path runs no Python, so no GIL can be
    changed by a holder."""
    # (audit w704a) a Metal library that cannot run on this Mac (core/column_forward.mojo `column_metal_device_refusal`);
    # an empty text at compile time in every other library
    var metal = column_metal_device_refusal(device, mode)
    if metal.byte_length() > 0:
        raise Error(metal^)
    var plan = _member_route_rows(family, kind, device, mode, vendor)
    # lane fix-locks (2026-12-10): the address is core/member_work_address.mojo's one body (the split front's resolver
    # runs the same): ROOT-0 for a family on device 0's context (lane final-core, lock-fix2 2(b)), 0 for a Coordinator
    # (lane P1c: its run waits on the network; its device work takes the lock itself), and on the CPU column the table
    # for a family that runs device sources on a shared CPU context (it took nothing there: unguarded across threads)
    plan.member.work = member_work_address(family, plan.route.vendor)
    return plan^


def _member_route_rows(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """`member_route` before the device-work address: the family's route row."""
    if p3gbdt_route_serves(family):
        return p3gbdt_route(family, kind, device, mode, vendor)  # sets plan.kind itself
    if fam2a_route_serves(family):
        return _with_kind(fam2a_route(family, device, mode, vendor), kind)
    if fam2b_route_serves(family):
        return _with_kind(fam2b_route(family, device, mode, vendor), kind)
    if fam2bp_route_serves(family):
        return _with_kind(fam2bp_route(family, device, mode, vendor), kind)
    if fam2c_route_serves(family):
        return _with_kind(fam2c_route(family, device, mode, vendor), kind)
    if fam2d_route_serves(family):
        return fam2d_route(family, kind, device, mode, vendor)
    if fam2x_route_serves(family):
        return fam2x_route(family, kind, device, mode, vendor)
    if dens_route_serves(family):
        return dens_route(family, kind, device, mode, vendor)
    if spectral_rows_serves(family):
        return spectral_rows_route(family, kind, device, mode, vendor)
    if fam2e_route_serves(family):
        return fam2e_route_kind(family, _fam2e_kind(kind), device, mode, vendor)
    if fam2f_route_serves(family):
        return _with_kind(fam2f_route(family, device, mode, vendor), kind)
    if fam2g_route_serves(family):
        return _with_kind(fam2g_route(family, device, mode, vendor), kind)
    if forecast_route_serves(family):
        return _with_kind(forecast_route(family, device, mode, vendor), kind)
    if meta_route_serves(family):
        return _with_kind(meta_route(family, device, mode, vendor), kind)
    if split_route_serves(family):
        return _with_kind(split_route(family, device, mode, vendor), kind)
    # the second batch (W2-CAPI, each lane's WIRING LINES)
    if surv_route_serves(family):
        return _with_kind(surv_route(family, device, mode, vendor), kind)
    if p3seqss_route_serves(family):
        return _with_kind(p3seqss_route(family, device, mode, vendor), kind)
    if p3mixbayes_route_serves(family):
        return _with_kind(p3mixbayes_route(family, device, mode, vendor), kind)
    if p3nlme_route_serves(family):
        return _with_kind(p3nlme_route(family, device, mode, vendor), kind)
    if p3geo_route_serves(family):
        return _with_kind(p3geo_route(family, device, mode, vendor), kind)
    if p3rand_route_serves(family):
        return _with_kind(p3rand_route(family, device, mode, vendor), kind)
    if forecast_x_route_serves(family):
        return forecast_x_route(family, kind, device, mode, vendor)  # the row depends on the kind; sets plan.kind
    if graph_route_serves(family):
        return _with_kind(graph_route(family, device, mode, vendor), kind)
    if sigspec_route_serves(family):
        return _with_kind(sigspec_route(family, device, mode, vendor), kind)
    if biomed_route_serves(family):
        return _with_kind(biomed_route(family, device, mode, vendor), kind)
    if signal_spatial_route_serves(family):
        return _with_kind(signal_spatial_route(family, device, mode, vendor), kind)
    if finance_route_serves(family):
        return _with_kind(finance_route(family, device, mode, vendor), kind)
    if linext_route_serves(family):
        return _with_kind(linext_route(family, device, mode, vendor), kind)
    if clext_route_serves(family):
        return _with_kind(clext_route(family, device, mode, vendor), kind)
    if patches_route_serves(family):
        return _with_kind(patches_route(family, device, mode, vendor), kind)
    if dummy_route_serves(family):
        return _with_kind(dummy_route(family, device, mode, vendor), kind)
    if tsml_route_serves(family):
        return _with_kind(tsml_route(family, device, mode, vendor), kind)
    if _own_serves(family):
        # lane audit-wire: Scaler / KMeans / Linear / Forest took this row after the pass3-b2 rows; the waves' rows
        # below are not walked for them (four compares instead of sixteen calls per construction)
        return _with_kind(_own_route(family, device, mode, vendor), kind)
    # wave 1 (lane wire-core; each lane's WIRING lines)
    if nn1_route_serves(family):
        return _with_kind(nn1_route(family, device, mode, vendor), kind)
    if nn3_route_serves(family):
        return _with_kind(nn3_route(family, device, mode, vendor), kind)
    if nn2b_route_serves(family):
        return _with_kind(nn2b_route(family, device, mode, vendor), kind)
    if lm1_route_serves(family):
        return _with_kind(lm1_route(family, device, mode, vendor), kind)
    if textfeat_route_serves(family):
        return _with_kind(textfeat_route(family, device, mode, vendor), kind)
    if scd_route_serves(family):
        return _with_kind(scd_route(family, device, mode, vendor), kind)
    if lm2_route_serves(family):
        return _with_kind(lm2_route(family, device, mode, vendor), kind)
    if lm3_route_serves(family):
        return _with_kind(lm3_route(family, device, mode, vendor), kind)
    if causal_route_serves(family):
        return _with_kind(causal_route(family, device, mode, vendor), kind)
    if explain_route_serves(family):
        # misc-a2 W-ROUTE-3: the explainers' rows by kind (ImportedTreeModel and the three explainers)
        return _with_kind(explain_route_kind(family, kind, device, mode, vendor), kind)
    if conformal_route_serves(family):
        return _with_kind(conformal_route(family, device, mode, vendor), kind)
    if p1c_route_serves(family):
        return _with_kind(p1c_route(family, device, mode, vendor), kind)
    # wave 2 (lane wire-core2): NN_LAYER by kind (`_nn_layer_rows`), then NN_SEQUENTIAL, NN_SCVI
    if family == MEMBER_FAMILY_NN_LAYER:
        var rows = _nn_layer_rows(kind)
        if rows == 0:
            return _with_kind(nncnn_route(family, device, mode, vendor), kind)
        if rows == 1:
            return nngraph_route(family, kind, device, mode, vendor)  # sets plan.kind itself
        if rows == 2:
            return _with_kind(nn2a_route(family, device, mode, vendor), kind)
        raise Error(_nn_layer_refusal(kind, device, mode, vendor))
    if nn2a_route_serves(family):
        return _with_kind(nn2a_route(family, device, mode, vendor), kind)
    if nnscvi_route_serves(family):
        return _with_kind(nnscvi_route(family, device, mode, vendor), kind)
    return _with_kind(_own_route(family, device, mode, vendor), kind)


def _own_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of one of this file's four families (Scaler, KMeans, Linear, Forest; module note), or the
    resolver's refusal of any other family."""
    var refusal = member_route_refusal(family, MEMBER_ROUTE_KIND_ANY, device, mode, vendor)
    if refusal.byte_length() == 0 and not _own_serves(family):
        refusal = ("NotImplementedError: mojolearn core: the " + member_family_name(family) + " member family ("
            + String(family) + ") has no route in this library (" + member_route_column_name() + "); routed: "
            + MEMBER_ROUTE_FAMILIES)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    # the rows' statements, unchanged (core/member_route_rows_own.mojo and core/member_route_rows_forest.mojo since
    # lane split-build, 2026-12-08)
    if forest_route_serves(family):
        return forest_route_row(family, device, mode, vendor)
    if kmeans_rows_serves(family):
        return kmeans_rows_route(family, device, mode, vendor)
    return own_route_row(family, device, mode, vendor)

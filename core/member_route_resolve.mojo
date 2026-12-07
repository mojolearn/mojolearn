# SPDX-License-Identifier: Apache-2.0
"""THE MEMBER ROUTE IN CORE (lane CAPI, 2026-12-05; GPU column and both numeric modes: lane CAPI-DEVICES,
2026-12-06): for (family, device, numeric mode, vendor), the filled `MemberPlan` (the family's member entry and its
`DeviceRoute`) a member call needs, with NO Python and NO image loaded by Python, or a refusal in words.

ONE LIBRARY PER COLUMN AND MODE (core/member_route_rule.mojo, the GPU wheels' mechanism): the kernel tables of the
library's own column are compiled into it and named here at compile time; the request rule (device, mode, vendor)
is core/member_route_rule.mojo's. The route's WORDS (which slots, their layout words, the family flags) are the
family's ONE route row, shared with the Python adapter's member doors (core/member_route_rows.mojo;
core/linear_route.mojo `linear_route_slots` / `_weighted_slot` / `_tsqr_slot`): the doors fill the same rows from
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
           under the word entry_ref_word(mode, vendor, XF_OP_COUNT) that core/forest_calls.mojo `xf_ref` builds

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
  core/member_route_rows_p3gbdt.mojo  Gbdt (pass 3, lane M-GBDT: both columns; HostGBDT kind on the CPU column only)
  core/member_route_rows_split.mojo   Split (pass 3, lane N-SPLIT)
  core/member_route_rows_fam2d.mojo   Neighbors, XNeighbors, XCluster, Mixture, Density, Hdbscan, Hierarchy, Spectral
  core/member_route_rows_fam2e.mojo   Pls, Decomposition, XDecomp, Manifold, Cholesky, Tsne
  core/member_route_rows_fam2f.mojo   Prep, Select
  core/member_route_rows_fam2g.mojo   Mlp, Sequence, Cnn, Forecast, ForecastSeq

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
from core.device_route import DeviceRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_abi import MemberPlan, MemberRef
from core.device_work_lock import device_work_at
from core.member_families import (
    MEMBER_FAMILY_SCALER, MEMBER_FAMILY_KMEANS, MEMBER_FAMILY_LINEAR, MEMBER_FAMILY_FOREST, MEMBER_FAMILY_COUNT,
    MEMBER_FAMILY_CROSS_VENDOR, MEMBER_FAMILY_NN_LAYER, member_family_name,
)
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_DEVICE, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE,
    member_route_device_refusal, member_route_mode_refusal, member_route_vendor_refusal, member_route_column_name,
)
from core.member_route_rows import scaler_route_row, kmeans_route_row, member_route_row_device
from core.linear_route import linear_route_slots, linear_route_weighted_slot, linear_route_tsqr_slot
# StandardScaler / MinMaxScaler
from core.scaler_member import scaler_member_v2
from core.scaler_native_api import scaler_native_v1, SCALER_OP_COUNT
from preprocessing.scaler_native_host import ScalerHostKernels
from preprocessing.scaler_native_device import ScalerDeviceKernels
from preprocessing.prep_member_store import prep_member_store_v1
from x_prep.transport_host import x_prep_transport_host_v1
from x_prep.transport_device import x_prep_transport_device_v1
from x_prep.transport_abi import XP_OP_COUNT
# KMeans
from core.kmeans_member import kmeans_member_v2
from core.kmeans_native_api import KMeansNativeDriver, KMEANS_CAPABILITIES, KMEANS_NATIVE_COUNT
from core.kmeans_native_host import kmeans_host_native_v1
from core.kmeans_native_device import kmeans_device_native_v1
# LinearRegression / Ridge
from glm.linear_member import linear_member_v2
from glm.host.linear_fit_native import linear_fit_host_v1
from glm.host.linear_predict_native import linear_predict_host_v1
from glm.linear_fit_device import linear_fit_device_v1
from glm.linear_predict_device import linear_predict_device_v1
from x_linear.ridge_descriptor_host import ridge_fit_host_v1
from x_linear.ridge_descriptor_device import ridge_fit_device_v1
from x_linear.tsqr_descriptor_host import x_linear_tsqr_host_v1
from x_linear.tsqr_descriptor_device import x_linear_tsqr_device_v1
# RandomForest
from ensemble.forest_member import forest_member_v2
from ensemble.mojolearn_rf_host_run import rf_host_forest_entry_native
from ensemble.mojolearn_rf_gpu_run import rf_gpu_forest_entry_native
from core.forest_fit_request import XF_OP_COUNT
# LinearRegression / Ridge score (fifth: the x_metrics R^2 program, lane M-NB SHARED NEED 2)
from x_metrics.descriptor_schema import MP_OPERATION_COUNT
from x_metrics.descriptor_host import metrics_program_host_v1
from x_metrics.descriptor_device import metrics_program_device_v1
# The pass 2 families (module note)
from core.member_route_rows_fam2a import fam2a_route_serves, fam2a_route
from core.member_route_rows_fam2b import fam2b_route_serves, fam2b_route
from core.member_route_rows_fam2c import fam2c_route_serves, fam2c_route
from core.member_route_rows_fam2d import (
    fam2d_route_serves, fam2d_route_refusal, fam2d_route, fam2d_new_kind, fam2d_route_words,
)
from core.member_route_rows_fam2e import (
    fam2e_route_serves, fam2e_route_refusal, fam2e_route_kind, fam2e_route_needs_kind, fam2e_route_words,
)
from core.member_route_rows_fam2f import fam2f_route_serves, fam2f_route, fam2f_route_words
from core.member_route_rows_fam2g import fam2g_route_serves, fam2g_route
# The META family ENSEMBLE (lane E0's route row, wired by lane P3-W1: E0 W-1): its plan's six NEW words come only from
# a kind's admission (core/meta_admit.mojo `meta_admit_plan`), so a construction from raw words names no plan store
# entry and is refused by the member in its words
from core.member_route_rows_meta import meta_route_serves, meta_route, meta_route_refusal
# ---- the wave-1 member lanes' rows files (W1 / W2 add one import and their dispatch lines per
#      core/member_route_rows_<lane>.mojo; wired by W1C-CAPI, 2026-12-06)
# lane M-GBDT: Gbdt (16) on both columns (moved out of fam2c with the GBDT GPU guard)
from core.member_route_rows_p3gbdt import p3gbdt_route_serves, p3gbdt_route, p3gbdt_route_refusal
# lane N-SPLIT: the splitters (57)
from core.member_route_rows_split import split_route_serves, split_route, split_route_refusal
# lane M-TREES: the Forest row's x_trees glue (`third`: apply, staged_predict, predict_with_leaves)
from core.member_route_rows_fam2c import forest_auxiliary_route
from xtrees.glue_runs import x_trees_glue_v1
from xtrees.glue_abi import XT_OP_COUNT
# ---- the second batch's rows files (wired by W2-CAPI, 2026-12-06: each lane's audited WIRING LINES)
# lane N-SURV: Survival (44), Survx (45)
from core.member_route_rows_surv import surv_route_serves, surv_route, surv_route_refusal
# lane N-SEQSS: SeqMC (46), StateSpace (47)
from core.member_route_rows_p3seqss import p3seqss_route_serves, p3seqss_route
# lane N-MIXBAYES: MixedModels (48), Bayes (49)
from core.member_route_rows_p3mixbayes import p3mixbayes_route_serves, p3mixbayes_route
# lane N-NLME: Nlme (50)
from core.member_route_rows_p3nlme import p3nlme_route_serves, p3nlme_route
# lane N-GEO: Geostat (51)
from core.member_route_rows_p3geo import p3geo_route_serves, p3geo_route
# lane N-RAND: Copula (52), RandStream (53)
from core.member_route_rows_p3rand import p3rand_route_serves, p3rand_route, p3rand_route_refusal
# lane N-FCST: ForecastX (58) (its row depends on the kind; AutoARIMA's and ProphetForecaster's members by kind)
from tsa.forecast_x_rows import forecast_x_route_serves, forecast_x_route
# lane N-GRAPH: Graph (59)
from core.member_route_rows_graph import graph_route_serves, graph_route_refusal, graph_route
# lane N-SIGSPEC: Signal (60), Fft (61)
from core.member_route_rows_sigspec import sigspec_route_serves, sigspec_route, sigspec_route_refusal
# lane NEW-BIOMED: Biomed (73)
from core.member_route_rows_biomed import biomed_route_serves, biomed_route, biomed_route_refusal
# lane NEW-CSP: SignalSpatial (74)
from core.member_route_rows_new_csp import signal_spatial_route_serves, signal_spatial_route
# lane NEW-FINANCE: Covariance (75)
from core.member_route_rows_new_finance import finance_route_serves, finance_route
# ---- wave 1 of "everything behind the C interface" (lane wire-core, 2026-12-07; docs/plans/WIRE_WAVE1_CONTRACT.md A1):
# each lane's rows file, one import and its dispatch lines (the lanes' RESULT "WIRING")
# lane NN1: NnSession (62)
from core.member_route_rows_nn1 import nn1_route_serves, nn1_route
# lane NN3: NnBlock (65)
from core.member_route_rows_nn3 import nn3_route_serves, nn3_route
# lane NN2b: NnSchedule (67), NnGenerator (68)
from core.member_route_rows_nn2b import nn2b_route_serves, nn2b_route, nn2b_route_refusal
# lane LM1: LmTokenizer (70)
from core.member_route_rows_lm1 import lm1_route_serves, lm1_route, lm1_route_refusal
# lane LM2: LmByte (71)
from core.member_route_rows_lm2 import lm2_route_serves, lm2_route, lm2_route_refusal
# lane LM3: LmCausal (72)
from core.member_route_rows_lm3 import lm3_route_serves, lm3_route, lm3_route_refusal
# lane causal: Causal (54)
from core.member_route_rows_causal import causal_route_serves, causal_route, causal_route_refusal
# lane misc-a: Explain (56; ImportedTreeModel)
from core.member_route_rows_explain import explain_route_serves, explain_route_kind
# the second wave (lane integ2; misc-a2 W-ROUTE-2): Conformal (55)
from core.member_route_rows_conformal import conformal_route_serves, conformal_route, conformal_route_refusal
# lane P1b: Parallel (76)
from core.member_route_rows_parallel import parallel_route_serves, parallel_route, parallel_route_refusal
# lane P1c: CrossVendor (77)
from core.member_route_rows_p1c import p1c_route_serves, p1c_route, p1c_route_refusal
# wave 2 (lane wire-core2): NnSequential (63) and NnLayer (64) by kind (nn-cnn 0-11, nn-graph 12, 13, 15, 16, nn2a
# 14 and 17-21), NnScvi (69)
from core.member_route_rows_nn2a import nn2a_route_serves, nn2a_route, nn2a_route_refusal, nn2a_layer_kind_served
from core.member_route_rows_nncnn import nncnn_route, nncnn_route_refusal, nncnn_kind_served
from core.member_route_rows_nngraph import nngraph_route_serves, nngraph_route, nngraph_route_refusal
from core.member_route_rows_nnscvi import nnscvi_route_serves, nnscvi_route, nnscvi_route_refusal

#: The families this resolver routes (on either column), for the refusal's words. tools/ops/gen_member_schema.py
#: reads this ONE literal (its regex: one line, "Name (n), ...") to mark every schema family routed (spec C31).
#: Gbdt (16) is routed on both columns (core/member_route_rows_p3gbdt.mojo, lane M-GBDT; HostGBDT on the CPU only).
#: The literal spells P3GBDT_ROUTE_FAMILIES ("Gbdt (16)") and SPLIT_ROUTE_FAMILIES ("Split (57)") out, as the
#: generator reads this one line; so the second batch's (W2-CAPI: each rows file's *_ROUTE_FAMILIES, numbered).
comptime MEMBER_ROUTE_FAMILIES = "Scaler (34), KMeans (24), Linear (0), Forest (14), Logistic (1), XLinear (2), Sgd (3), Cd (4), LinearSvm (5), KernelSvm (6), KernelRidge (7), KernelApprox (8), NaiveBayes (9), Discriminant (10), Gp (23), Tree (13), ExtraTrees (15), Gbdt (16), Dart (17), IsolationForest (18), Neighbors (11), XNeighbors (12), XCluster (25), Mixture (26), Density (27), Hdbscan (28), Hierarchy (29), Spectral (30), Pls (22), Decomposition (31), XDecomp (32), Manifold (33), Cholesky (38), Tsne (42), Prep (35), Select (36), Mlp (19), Sequence (20), Cnn (21), Forecast (37), ForecastSeq (43), Ensemble (39), Split (57), Survival (44), Survx (45), SeqMC (46), StateSpace (47), MixedModels (48), Bayes (49), Nlme (50), Geostat (51), Copula (52), RandStream (53), ForecastX (58), Graph (59), Signal (60), Fft (61), Biomed (73), SignalSpatial (74), Covariance (75), Causal (54), Explain (56), NnSession (62), NnBlock (65), NnSchedule (67), NnGenerator (68), LmTokenizer (70), LmByte (71), LmCausal (72), Parallel (76), CrossVendor (77), NnSequential (63), NnLayer (64), NnScvi (69), NnOptim (66), Conformal (55)"

#: `member_route`'s kind when none is named (refused for a kind-dependent family) and when the question names no
#: estimator (the route check, the family's union capabilities: the kind rule is skipped). The words of
#: core/member_route_rows_fam2d.mojo FAM2D_KIND_NONE / FAM2D_KIND_ANY.
comptime MEMBER_ROUTE_KIND_NONE = -1
comptime MEMBER_ROUTE_KIND_ANY = -2


def _own_serves(family: Int) -> Bool:
    """The four families with their row in this file."""
    return (family == MEMBER_FAMILY_SCALER or family == MEMBER_FAMILY_KMEANS or family == MEMBER_FAMILY_LINEAR
            or family == MEMBER_FAMILY_FOREST)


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
    if family < 0 or family >= MEMBER_FAMILY_COUNT:
        return "ValueError: mojolearn core: unknown member family " + String(family)
    var refusal = member_route_device_refusal(device)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_vendor_refusal(vendor)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_mode_refusal(mode)
    if refusal.byte_length() > 0:
        return refusal^
    if p3gbdt_route_serves(family):
        return p3gbdt_route_refusal(family, kind, device, mode, vendor)  # the kind rule (HostGBDT on a GPU column)
    if not member_route_serves(family):
        return ("NotImplementedError: mojolearn core: the " + member_family_name(family) + " member family ("
            + String(family) + ") has no route in this library (" + member_route_column_name() + "); routed: "
            + MEMBER_ROUTE_FAMILIES)
    if fam2d_route_serves(family):
        return fam2d_route_refusal(family, kind, device, mode, vendor)  # the kind rule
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
    if lm2_route_serves(family):
        return lm2_route_refusal(family, device, mode, vendor)
    if lm3_route_serves(family):
        return lm3_route_refusal(family, device, mode, vendor)
    if causal_route_serves(family):
        return causal_route_refusal(family, device, mode, vendor)
    if parallel_route_serves(family):
        return parallel_route_refusal(family, device, mode, vendor)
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


def member_route_serves(family: Int) -> Bool:
    """Whether this library routes `family` on its column (the four families of this file, every pass 2 lane's, the
    META family's and the pass 3 lanes')."""
    return (_own_serves(family) or fam2a_route_serves(family) or fam2b_route_serves(family)
            or fam2c_route_serves(family) or fam2d_route_serves(family) or fam2e_route_serves(family)
            or fam2f_route_serves(family) or fam2g_route_serves(family) or meta_route_serves(family)
            or p3gbdt_route_serves(family) or split_route_serves(family) or _second_batch_serves(family)
            or _wave1_serves(family) or nn2a_route_serves(family) or nnscvi_route_serves(family))


def _wave1_serves(family: Int) -> Bool:
    """Wave 1 of everything behind the C interface (lane wire-core): one compare each, once per state or question."""
    return (nn1_route_serves(family) or nn3_route_serves(family) or nn2b_route_serves(family)
            or lm1_route_serves(family) or lm2_route_serves(family) or lm3_route_serves(family)
            or causal_route_serves(family) or explain_route_serves(family) or parallel_route_serves(family)
            or p1c_route_serves(family) or conformal_route_serves(family))


def _second_batch_serves(family: Int) -> Bool:
    """The second batch's families (W2-CAPI): one compare each, once per state (construction) or route question."""
    return (surv_route_serves(family) or p3seqss_route_serves(family) or p3mixbayes_route_serves(family)
            or p3nlme_route_serves(family) or p3geo_route_serves(family) or p3rand_route_serves(family)
            or forecast_x_route_serves(family) or graph_route_serves(family) or sigspec_route_serves(family)
            or biomed_route_serves(family) or signal_spatial_route_serves(family) or finance_route_serves(family))


def member_route_new_kind(family: Int, params: Int, count: Int) -> Int:
    """The kind a state made from raw NEW words names (C `mojolearn_member_new`, the Mojo API's `Member(family,
    params)`): NEW word 0 of a kind-dependent family (`params` the address of `count` float64 words; Density,
    XCluster, XNeighbors: core/member_route_rows_fam2d.mojo `fam2d_new_kind`; Decomposition "[0] kind",
    core/decomposition_member.mojo; XDecomp "[0] kind", core/xdecomp_member.mojo), else MEMBER_ROUTE_KIND_NONE.
    One load, once per construction."""
    if fam2d_route_serves(family):
        return fam2d_new_kind(family, params, count)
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
    free, a META's nested members) holds the device's lock with no lookup; a CPU route gets 0 (nothing taken). This
    path runs no Python, so no GIL can be changed by a holder."""
    var plan = _member_route_rows(family, kind, device, mode, vendor)
    plan.member.work = device_work_at(plan.route.vendor)
    if family == MEMBER_FAMILY_CROSS_VENDOR:
        # lane P1c (W-2): a Coordinator's run waits on the network for its whole length; holding the device-work lock
        # for it would stop every other GPU call of the process (and deadlock a worker of the same process). Its device
        # work takes the lock itself (core/parallel_base_entry_device.mojo `parallel_base_device_v1`). One compare,
        # once per state
        plan.member.work = 0
    return plan^


def _member_route_rows(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """`member_route` before the device-work address: the family's route row."""
    if p3gbdt_route_serves(family):
        return p3gbdt_route(family, kind, device, mode, vendor)  # sets plan.kind itself
    if fam2a_route_serves(family):
        return _with_kind(fam2a_route(family, device, mode, vendor), kind)
    if fam2b_route_serves(family):
        return _with_kind(fam2b_route(family, device, mode, vendor), kind)
    if fam2c_route_serves(family):
        return _with_kind(fam2c_route(family, device, mode, vendor), kind)
    if fam2d_route_serves(family):
        return fam2d_route(family, kind, device, mode, vendor)
    if fam2e_route_serves(family):
        return fam2e_route_kind(family, _fam2e_kind(kind), device, mode, vendor)
    if fam2f_route_serves(family):
        return _with_kind(fam2f_route(family, device, mode, vendor), kind)
    if fam2g_route_serves(family):
        return _with_kind(fam2g_route(family, device, mode, vendor), kind)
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
    if parallel_route_serves(family):
        return _with_kind(parallel_route(family, device, mode, vendor), kind)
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
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var plan = MemberPlan()
    plan.family = family
    var route = DeviceRoute(member_route_row_device(v))
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if family == MEMBER_FAMILY_SCALER:
            route = scaler_route_row(m, v,
                EntryRef(scaler_native_v1[ScalerHostKernels], entry_ref_word(m, v, SCALER_OP_COUNT)),
                EntryRef(x_prep_transport_host_v1, entry_ref_word(m, v, XP_OP_COUNT)),
                ScalerHostKernels.direct() == 1,
                EntryRef(x_prep_transport_host_v1, entry_ref_word(m, v, XP_OP_COUNT)), False)
        elif family == MEMBER_FAMILY_KMEANS:
            var entry = EntryRef(kmeans_host_native_v1, entry_ref_word(m, v, KMEANS_NATIVE_COUNT))
            route = kmeans_route_row(m, v, entry, KMeansNativeDriver(entry.call).metadata(KMEANS_CAPABILITIES))
        elif family == MEMBER_FAMILY_LINEAR:
            route.device = MEMBER_ROUTE_DEVICE
            linear_route_slots(route, m, v, linear_fit_host_v1, linear_predict_host_v1, m, v)
            linear_route_weighted_slot(route, ridge_fit_host_v1, m, v)
            linear_route_tsqr_slot(route, x_linear_tsqr_host_v1, m, v)
            # LinearRegression / Ridge score: the x_metrics R^2 program (lane M-NB SHARED NEED 2; the Python door's
            # bindings/member_linear_boundary_door.mojo:83 `linear_member_metrics`)
            route.fifth = EntryRef(metrics_program_host_v1, entry_ref_word(m, v, MP_OPERATION_COUNT))
            route.has_fifth = True
        else:
            # `third` the x_trees glue: RandomForest's apply / staged_predict / predict_with_leaves (lane M-TREES)
            route = forest_auxiliary_route(m, v,
                EntryRef(rf_host_forest_entry_native, entry_ref_word(m, v, XF_OP_COUNT)),
                EntryRef(x_trees_glue_v1, entry_ref_word(m, v, XT_OP_COUNT)))
    else:
        if family == MEMBER_FAMILY_SCALER:
            route = scaler_route_row(m, v,
                EntryRef(scaler_native_v1[ScalerDeviceKernels], entry_ref_word(m, v, SCALER_OP_COUNT)),
                EntryRef(x_prep_transport_device_v1, entry_ref_word(m, v, XP_OP_COUNT)),
                ScalerDeviceKernels.direct() == 1,
                EntryRef(prep_member_store_v1, entry_ref_word(m, v, XP_OP_COUNT)), True)
        elif family == MEMBER_FAMILY_KMEANS:
            var entry = EntryRef(kmeans_device_native_v1, entry_ref_word(m, v, KMEANS_NATIVE_COUNT))
            route = kmeans_route_row(m, v, entry, KMeansNativeDriver(entry.call).metadata(KMEANS_CAPABILITIES))
        elif family == MEMBER_FAMILY_LINEAR:
            route.device = MEMBER_ROUTE_DEVICE
            linear_route_slots(route, m, v, linear_fit_device_v1, linear_predict_device_v1, m, v)
            linear_route_weighted_slot(route, ridge_fit_device_v1, m, v)
            linear_route_tsqr_slot(route, x_linear_tsqr_device_v1, m, v)
            # score: the x_metrics R^2 program of this column (lane M-NB SHARED NEED 2)
            route.fifth = EntryRef(metrics_program_device_v1, entry_ref_word(m, v, MP_OPERATION_COUNT))
            route.has_fifth = True
        else:
            route = forest_auxiliary_route(m, v,
                EntryRef(rf_gpu_forest_entry_native, entry_ref_word(m, v, XF_OP_COUNT)),
                EntryRef(x_trees_glue_v1, entry_ref_word(m, v, XT_OP_COUNT)))
    if family == MEMBER_FAMILY_SCALER:
        plan.member = MemberRef(EntryRef(scaler_member_v2, 0), 0)
    elif family == MEMBER_FAMILY_KMEANS:
        plan.member = MemberRef(EntryRef(kmeans_member_v2, 0), 0)
    elif family == MEMBER_FAMILY_LINEAR:
        plan.member = MemberRef(EntryRef(linear_member_v2, 0), 0)
    else:
        plan.member = MemberRef(EntryRef(forest_member_v2, 0), 0)
    plan.route = route
    return plan^

# SPDX-License-Identifier: Apache-2.0
"""THE LANGUAGE-NEUTRAL HOST SURFACE OF THE FIRST-SLICE MEMBERS (lane CAPI, 2026-12-05): what a caller with no
Python needs beside the member route (core/member_route_resolve.mojo) so that it gets the same refusals, the
same defaults and the same fitted shape as the Python surface, for StandardScaler / MinMaxScaler, KMeans,
LinearRegression / Ridge and RandomForestClassifier / Regressor. Python-free; imported by the C library root
(capi/mojolearn_core_capi.mojo) only. The Python adapter keeps its own admission (bindings/) unchanged: moving
its doors onto these functions is a later, separate change (CAPI-RESULT.md).

  member_host_estimator(family, kind_mask)   the public class name of the state's kind (the refusal texts)
  member_host_admit(...)                      THE INPUT ADMISSION the Python doors make before a member call
                                              and the members do not repeat (they document the data as "the
                                              caller's admission"), with the doors' words:
      X empty            core/admitted_rows_plan.mojo `admitted_rows_shape` (every first-slice family)
      X non-finite       `admitted_finite_wording(est, "X")` (core/admitted_refusals.mojo): LINEAR and FOREST
                         (the doors scan X; the members scan only under MEMBER_X_UNTESTED / not at all). On a
                         GPU column the scan is made where the Python GPU door makes it (`member_host_x_deferred`:
                         the member or its device entry tests X, the refusal mapped to the same words; Tree,
                         ExtraTrees and IsolationForest too, lane afam2-c).
                         KMEANS: its kernel tests X itself (MEMBER_CAN_TEST_ROWS): nothing here. SCALER: NaN is
                         data (the estimators allow it): nothing here.
      y non-finite       `admitted_finite_wording(est, "y")`: LINEAR fit, FOREST regressor fit
      y codes            FOREST classifier fit: every code in 0 .. classes-1 (`admitted_codes_in_range`); the
                         Python door encodes the labels itself, so this refusal exists on the C path only
      weights            LINEAR / FOREST fit: finite ("Input sample_weight contains NaN or infinity."); FOREST
                         also non-negative ("Negative values in data passed to `sample_weight`"): the words of
                         bindings/admitted_family_door.mojo FAMILY_NONFINITE_WEIGHTS / FAMILY_NEGATIVE_WEIGHTS
  member_host_defaults(family, kind)          the NEW words of the Python constructors' defaults
  member_host_shape(...)                      features, outputs and classes of a fitted state, from its blocks

Cost: each scan is one pass split over the host's cores (core/host_finite_scan.mojo, core/admitted_ids.mojo,
core/family_cast_impl.mojo), once per public call, where the Python door makes the same pass. Nothing here
runs inside a member's loop.
"""
from std.memory import bitcast
from core.admitted_refusals import admitted_finite_wording
from core.admitted_rows_plan import admitted_rows_shape
from core.admitted_ids import admitted_codes_in_range
from core.host_finite_scan import host_all_finite_f32
from core.family_cast_impl import family_min_f32
from core.member_abi import (
    MemberCall, MemberPlan, MemberMatrix, member_call,
    MEMBER_OP_FIT, MEMBER_OP_EXPORT, MEMBER_F32, MEMBER_I32,
    MEMBER_CAN_CLASSIFIER, MEMBER_CAN_MULTI_OUTPUT, MEMBER_CAN_SAMPLE_WEIGHT,
    MEMBER_BLOCK_COEF, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY,
    MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA, MEMBER_OP_SCORE, MEMBER_X_UNTESTED, MEMBER_OP_TRANSFORM,
)
from core.member_families import (
    MEMBER_FAMILY_SCALER, MEMBER_FAMILY_KMEANS, MEMBER_FAMILY_LINEAR, MEMBER_FAMILY_FOREST, member_family_name,
    MEMBER_FAMILY_LOGISTIC, MEMBER_FAMILY_XLINEAR, MEMBER_FAMILY_SGD, MEMBER_FAMILY_CD, MEMBER_FAMILY_LINEAR_SVM,
    MEMBER_FAMILY_KERNEL_SVM, MEMBER_FAMILY_KERNEL_RIDGE, MEMBER_FAMILY_NAIVE_BAYES, MEMBER_FAMILY_DISCRIMINANT,
    MEMBER_FAMILY_NEIGHBORS, MEMBER_FAMILY_XNEIGHBORS, MEMBER_FAMILY_TREE, MEMBER_FAMILY_EXTRA_TREES,
    MEMBER_FAMILY_DART, MEMBER_FAMILY_ISOLATION_FOREST, MEMBER_FAMILY_MLP, MEMBER_FAMILY_SEQUENCE, MEMBER_FAMILY_CNN,
    MEMBER_FAMILY_PLS, MEMBER_FAMILY_XCLUSTER, MEMBER_FAMILY_HDBSCAN, MEMBER_FAMILY_SPECTRAL,
    MEMBER_FAMILY_DENSITY, MEMBER_FAMILY_HIERARCHY,
    MEMBER_FAMILY_DECOMPOSITION, MEMBER_FAMILY_XDECOMP, MEMBER_FAMILY_MANIFOLD, MEMBER_FAMILY_PREP,
    MEMBER_FAMILY_SELECT, MEMBER_FAMILY_FORECAST, MEMBER_FAMILY_CHOLESKY, MEMBER_FAMILY_TSNE,
    MEMBER_FAMILY_FORECAST_SEQ, MEMBER_FAMILY_SPLIT, MEMBER_FAMILY_COPULA, MEMBER_FAMILY_GRAPH, MEMBER_FAMILY_ENSEMBLE,
)
from core.admitted_f32_plan import admitted_empty_refuse
from x_neighbors.graph_member import graph_member_admit_shape
# THE ADMISSION BY FAMILY AND KIND (lane SCHEMA-READER, docs/plans/SCHEMA_READER_SPEC.md C30): each family's own
# admission functions, written by its lane (fam1-*) and called here in the order the spec's dispatch table gives.
from core.linear_models_admit import linear_models_host_admit, linear_models_host_admit_weights
from core.kernel_family_admit import kernel_family_host_admit, kernel_family_host_admit_x, kernel_family_admit_weights
from core.classify_xprep_admit import xprep_classify_admit_x, xprep_classify_host_admit, naive_bayes_admit_weights
from core.trees_member_admit import trees_member_admit, trees_member_admit_targets, trees_member_admit_weights
from core.decomp_families_host_admit import (
    pls_host_admit, decomposition_host_admit, xdecomp_host_admit, tsne_host_after_fit_xy, cholesky_host_admit,
    manifold_ignored_y,
    decomp_families_host_shape, XDECOMP_HOST_KIND_DL, XDECOMP_HOST_KIND_ENVELOPE, XDECOMP_HOST_KIND_ALS,
)
from core.prep_admit import prep_host_admit_x, prep_host_admit_data
from x_cluster.xcluster_admit import xcluster_check_finite
from core.kmeans_variants_api import VARIANTS_CAP_DEVSCAN
from core.member_host_shape_fam2g import fam2g_host_shape_serves, fam2g_host_shape
from hdbscan.hdbscan_admit import hdbscan_fit_rows, hdbscan_fit_finite, hdbscan_fit_y
from spectral.spectral_admit import spectral_check_matrix_square
from x_neighbors.xneighbors_admit import ocsvm_check_precomputed, ocsvm_check_weights
from neighbors.neighbors_knn_run import knn_check_y_rows, knn_labels_finite
from core.member_abi import MEMBER_IGNORES_Y
from sequence.xseq_steps import xseq_run_as_f32_check  # lane split-build round 2: moved there unchanged (model-free)

#: core/schema/xneighbors.json OneClassSVM's kind (the precomputed kernel and the weights rows of spec C30)
comptime XNEIGHBORS_HOST_KIND_OCSVM = 2
comptime XNEIGHBORS_HOST_KIND_PCS = 4  # PolynomialCountSketch (core/schema/xneighbors.json kind 4)
from core.forest_member_run import FM_HEAD
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_COLUMN_HOST
from core.admitted_refusals import admitted_entry_nonfinite
from core.forest_calls import xf_caps
from ensemble.forest_fit_request import XF_CAP_DEVICE_SCAN
from ensemble.forest_predict_run import forest_route, FOREST_ROUTE_RESIDENT
from core.iforest_entry import if_entry_caps, IF_CAP_DEVICE_SCAN
from core.trees_member_admit import TREES_IFOREST_NONFINITE
from core.device_plan import device_plan_current, device_plan_size

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]

#: RandomForest's RF parameter slots (bindings/trees_public_forest_door.mojo `_rf_config`, without
#: min_weight_fraction_leaf, which is appended only when it is not 0).
comptime MEMBER_HOST_FOREST_SLOTS = 16
#: `max_depth=None` (bindings/trees_public_forest_door.mojo `_INT32_MAX`).
comptime MEMBER_HOST_DEPTH_UNLIMITED = 2147483647


@always_inline
def _value_error_finite(est: String, name: String) -> String:
    """scikit-learn's non-finite refusal WITH its Python exception class (decision (n), audit-a3-cpp SN1: "ValueError:
    Input X contains NaN or infinity (<est>)."): the C path's words. The shared text (core/admitted_refusals.mojo
    `admitted_finite_wording`) stays as the Python doors compare it; their boundary adds the class. Refusal path only."""
    return "ValueError: " + admitted_finite_wording(est, name)


def member_host_estimator(family: Int, kind_mask: Int) -> String:
    """The public class name of a state's kind, from its kind-exact capability mask (MEMBER_OP_CAPABILITIES
    with the state): Ridge is the linear kind with MEMBER_CAN_MULTI_OUTPUT (glm/linear_member.mojo), the forest
    classifier the kind with MEMBER_CAN_CLASSIFIER, StandardScaler the scaler kind with sample weights
    (core/scaler_member.mojo: MinMaxScaler takes none)."""
    if family == MEMBER_FAMILY_LINEAR:
        return String("Ridge") if (kind_mask & MEMBER_CAN_MULTI_OUTPUT) != 0 else String("LinearRegression")
    if family == MEMBER_FAMILY_FOREST:
        return String("RandomForestClassifier") if (kind_mask & MEMBER_CAN_CLASSIFIER) != 0 else String("RandomForestRegressor")
    if family == MEMBER_FAMILY_SCALER:
        return String("StandardScaler") if (kind_mask & MEMBER_CAN_SAMPLE_WEIGHT) != 0 else String("MinMaxScaler")
    if family == MEMBER_FAMILY_KMEANS:
        return String("KMeans")
    return member_family_name(family)


def member_host_x_deferred(plan: MemberPlan, operation: Int) raises -> Bool:
    """THE GPU PATH RULE FOR X's FINITE TEST (lane AUDIT-CAPIDEV, 2026-12-06): True when this library's column is a
    GPU and the Python GPU door of `plan`'s family does NOT scan X on the host for `operation`, because the member or
    its device entry tests the words where they land. Then `member_host_admit` skips its host scan, the caller
    defers the test to the member (`member_host_x_flags`) and maps an entry's refusal to the door's words
    (`member_host_entry_refuse`). Always False on the CPU column (compile time): a CPU caller's scan is unchanged.
      LINEAR FIT / PREDICT: the door defers X's test to the member (MEMBER_X_UNTESTED; bindings/
        member_linear_boundary_door.mojo): the one-entry centered TSQR fit and the predict entry test the words they
        upload, every other fit route scans once on the host inside the member (glm/linear_member.mojo, the door's
        rule). SCORE keeps the host scan (the door's score admits X).
      FOREST FIT: the door scans on the host only where the image has no device scan (XF_CAP_DEVICE_SCAN; bindings/
        member_tree_boundary_door.mojo); the member runs the device scan where the image has it.
      FOREST PREDICT / PREDICT_PROBA / SCORE: the resident route tests the words it uploads on the device; the door
        scans on the host only before the sequential and strict routes (`forest_route`). Every GPU forest image
        reports the ordered resident snapshot, so every engine predicts on the resident route there.
      TREE, EXTRA_TREES (lane afam2-c): the forest rule above, word for word: their Python door is the forest's
        (bindings/member_tree_boundary_door.mojo: the fit's host scan only without XF_CAP_DEVICE_SCAN, :455-457; the
        predict's deferred scan only off the resident route, :700-712), over the entry of their own route (the
        RandomForest image's for Tree, the ExtraTrees image's for ExtraTrees: the caps the door reads).
      ISOLATION_FOREST (lane afam2-c): every operation that reads X (fit, score_samples, decision_function, predict)
        when the iforest entry has IF_CAP_DEVICE_SCAN: the Python GPU door then makes no host pass (bindings/
        iforest_public_lifecycle_pack.mojo:141 defers the public admission's scan, bindings/
        member_isolation_forest_boundary_door.mojo:480-486 skips the fit's), the image tests the rows it uploads.
    Cost: a compile-time False on the CPU column; on a GPU column one capability word of the family's entry (the
    door's same read) per public call, in place of an O(rows x cols) host pass."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return False
    if plan.family == MEMBER_FAMILY_LINEAR:
        return operation == MEMBER_OP_FIT or operation == MEMBER_OP_PREDICT
    if plan.family == MEMBER_FAMILY_ISOLATION_FOREST:
        return (if_entry_caps(plan.route.entry) & IF_CAP_DEVICE_SCAN) != 0
    if plan.family == MEMBER_FAMILY_XCLUSTER:
        # lane PASS2-WIRE (brief step 6): MiniBatchKMeans' fit (kind 0) on an image whose variants entry scans X on the
        # device (VARIANTS_CAP_DEVSCAN in the route's flags, the entry's capability word): the Python door then
        # admits X with no host test (bindings/member_xcluster_public_door.mojo:625-628) and the member hands the
        # device scan to the fit request (x_cluster/xcluster_member.mojo:672). The plan's kind is the state's
        # (resolved once at its construction). Every other kind's fit keeps the door's host scan.
        return (operation == MEMBER_OP_FIT and plan.kind == 0
                and (plan.route.flags & VARIANTS_CAP_DEVSCAN) != 0)
    if (plan.family == MEMBER_FAMILY_FOREST or plan.family == MEMBER_FAMILY_TREE
            or plan.family == MEMBER_FAMILY_EXTRA_TREES):
        var caps = xf_caps(plan.route.entry)
        if operation == MEMBER_OP_FIT:
            return (caps & XF_CAP_DEVICE_SCAN) != 0
        if operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_PREDICT_PROBA or operation == MEMBER_OP_SCORE:
            # resident whichever engine the state holds (the sequential engine is resident only on an image
            # with the ordered snapshot; parallel groves always)
            return forest_route(False, caps) == FOREST_ROUTE_RESIDENT
    return False


def member_host_x_deferred_kernel_svm(plan: MemberPlan, operation: Int, precomputed: Bool) -> Bool:
    """THE GPU PATH RULE FOR X's FINITE TEST of a KernelSvm QUERY (lane PASS2-WIRE, brief step 6; the rule of
    `member_host_x_deferred`): on a GPU column a fitted SVC / SVR query (predict, predict_proba, decision_function, the
    composed score's predict) runs every machine on the resident device entry, which tests the X words it uploads and
    the member refuses them in the door's words ("Input X contains NaN or infinity (SVC)."; svm/kernel_svm_member.mojo
    `_svc_query` / `_svr_query`: `plan.resident = route.has_second and pairs > 0`); the Python GPU door then makes no
    host pass (bindings/kernel_svm_member_public_door.mojo:1019-1020 `svm_device_ok`). A precomputed kernel reads the
    cross-kernel's columns on the host and keeps the host scan, as the door does. The fit keeps the host scan (the door
    scans the fit X on the routes whose entry returns no status word; `kernel_family_host_admit`). `precomputed`: the
    state's kernel is 'precomputed' (a state not made by name passes True: its kernel is not known here, so its scan is
    kept). Always False on the CPU column (compile time)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return False
    if plan.family != MEMBER_FAMILY_KERNEL_SVM or operation == MEMBER_OP_FIT or precomputed:
        return False
    return plan.route.has_second


def member_host_x_flags(family: Int, deferred: Bool) -> Int:
    """The call flags that hand X's finite test to the member (`member_host_x_deferred`): MEMBER_X_UNTESTED for the
    linear member, which runs the door's rule under it; nothing for the forest, whose fit and resident walk test X
    themselves.
    The stored-rows clusterers (Density: DBSCAN and KernelDensity; Hierarchy; Spectral) take MEMBER_X_UNTESTED on
    every C call, deferred or not: their old public doors made the finite test after the state, width and row
    refusals (origin/main bindings/cluster_native_door.mojo `_reference_queries`, dbscan_door_run.mojo `dbscan_check_x`
    at fit, the KDE pack's query scan), so the member makes it there, in those words (core/reference_query_admit.mojo;
    lane old-python-core r2 F11). An internal caller that admitted X sends no flag and pays nothing."""
    if deferred and family == MEMBER_FAMILY_LINEAR:
        return MEMBER_X_UNTESTED
    if family == MEMBER_FAMILY_DENSITY or family == MEMBER_FAMILY_HIERARCHY or family == MEMBER_FAMILY_SPECTRAL:
        return MEMBER_X_UNTESTED
    return 0


def member_host_entry_refuse(error: Error, est: String, family: Int) raises:
    """A deferred finite test's refusal in the door's words (failure path only): an entry's or the member's own
    "X contains NaN or infinity" (or y's) becomes `admitted_finite_wording`, exactly as the Python door maps it
    (bindings/admitted_input_run.mojo `admitted_finite_entry_refuse`). IsolationForest (lane afam2-c): the image's
    device scan ("Input X contains NaN at flat index ...; Isolation Forest does not accept non-finite values")
    becomes TREES_IFOREST_NONFINITE, the mapping of its Python fit door (bindings/
    member_isolation_forest_boundary_door.mojo:596-600) and the C host column's word for the same X on every call
    (core/trees_member_admit.mojo). Returns for any other error: the caller re-raises it."""
    var text = String(error)
    if family == MEMBER_FAMILY_ISOLATION_FOREST:
        if "Input X contains" in text or "does not accept non-finite" in text:
            raise Error(String(TREES_IFOREST_NONFINITE))
        return
    if family == MEMBER_FAMILY_KERNEL_SVM:
        # lane PASS2-WIRE: the member's query refusal ("ValueError: Input X contains NaN or infinity (SVC).") in the
        # words the host column's scan and the Python GPU door give (`admitted_finite_refuse`)
        if "Input X contains NaN or infinity" in text:
            raise Error(_value_error_finite(est, "X"))
        return
    if family == MEMBER_FAMILY_XCLUSTER:
        return  # MiniBatchKMeans' device scan: the member's own words, as the Python door passes them
    if admitted_entry_nonfinite(text, "X"):
        raise Error(_value_error_finite(est, "X"))
    if admitted_entry_nonfinite(text, "y"):
        raise Error(_value_error_finite(est, "y"))


def member_host_iforest_one_device() raises:
    """THE C LIMITATION OF IsolationForest's DEVICE PLAN (lane afam2-c, 2026-12-06), at a fit on a GPU column: the
    Python GPU door reads `device_plan_current("MOJOLEARN_IFOREST_DEVICE_COUNT")` and fits over every device it names
    (bindings/member_isolation_forest_boundary_door.mojo:303-310, `plan.devices` -> `call.devices`); the C library
    hands the member no device list (`member_route` leaves `plan.devices` empty: the route's one device). A caller
    asks for more devices by setting MOJOLEARN_IFOREST_DEVICE_COUNT in the process environment (core/device_plan.mojo
    `device_plan_setting`); that request is refused here in words rather than run silently on one device. The CPU
    column reads no plan (the host image read none): compile-time nothing there. Cost: once per C fit on a GPU column,
    the environment read once per process (`_env_once`) and a list of the plan's ranks."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return
    # lane P1b (W5; applied by lane wire-core): a plan BOUND on this thread is the C function's own
    # (parallel_ensemble.fit_isolation_forest binds its devices with device_plan_enter and hands the member the same
    # list in `call.devices`), so the fit runs over it; only the environment's request without a bound plan stays
    # refused. One plan-size read per C fit on a GPU column (the bound-plan test this function made anyway)
    if device_plan_size() > 0:
        return
    var plan = device_plan_current("MOJOLEARN_IFOREST_DEVICE_COUNT")
    if plan.count > 1:
        raise Error("NotImplementedError: mojolearn core C API: IsolationForest fits on one device through the C "
            + "library; MOJOLEARN_IFOREST_DEVICE_COUNT=" + plan.setting + " asks for " + String(plan.count)
            + " (the multi-device plan of the Python GPU door is not served through C yet)")


def _forest_body(family: Int) -> Bool:
    """The families whose admission is the Linear / Forest body (spec C30: Tree 13 and ExtraTrees 15 run the
    Forest body; their own copy in core/trees_member_admit.mojo is deleted)."""
    return (family == MEMBER_FAMILY_LINEAR or family == MEMBER_FAMILY_FOREST or family == MEMBER_FAMILY_TREE
            or family == MEMBER_FAMILY_EXTRA_TREES)


#: The families with a shape rule of their own in `member_host_admit_shape` (bit `family`, every one below 64): one
#: bit test answers every other family's call (lane W2-CORE: was a compare chain per call).
comptime _SHAPE_OWN = (
    (1 << MEMBER_FAMILY_NAIVE_BAYES) | (1 << MEMBER_FAMILY_DISCRIMINANT) | (1 << MEMBER_FAMILY_MLP)
    | (1 << MEMBER_FAMILY_SEQUENCE) | (1 << MEMBER_FAMILY_CNN) | (1 << MEMBER_FAMILY_HDBSCAN)
    | (1 << MEMBER_FAMILY_XDECOMP) | (1 << MEMBER_FAMILY_SCALER) | (1 << MEMBER_FAMILY_PREP)
    | (1 << MEMBER_FAMILY_SELECT) | (1 << MEMBER_FAMILY_FORECAST) | (1 << MEMBER_FAMILY_ENSEMBLE)
    | (1 << MEMBER_FAMILY_FORECAST_SEQ) | (1 << MEMBER_FAMILY_COPULA) | (1 << MEMBER_FAMILY_SPLIT)
    | (1 << MEMBER_FAMILY_GRAPH)
)


def member_host_admit_shape(family: Int, kind: Int, operation: Int, x: MemberMatrix, est: String) raises:
    """THE X-SHAPE PART of the admission (spec C30), before the FIT_X stage: the family's own empty-X words where
    its door has them (NaiveBayes / Discriminant `xprep_classify_admit_x`, the XDecomp kit kinds, Scaler / Prep /
    Select `prep_host_admit_x`'s shape, the neural families' `xseq_run_as_f32_check`), no X check for a forecaster
    (its fit has no X), else the generic empty-X refusal (core/admitted_rows_plan.mojo `admitted_rows_shape`).
    `kind` -1: a state not made by name (its family's generic words). ONE bit test per public call for every family
    with no shape rule of its own (lane W2-CORE: `_SHAPE_OWN`, the families below, read as one word); the second-batch
    rules: a copula refuses an empty u in its door's words (lane N-RAND R1-1), a graph its own (audit-p3-n-graph 2),
    HDBSCAN's points after its fitted checks (audit-p3-m-hdb B), RFE the door's admit_x words (audit-p3-e1d 2). An X-less
    FIT (the schema's fit with no X input: forecasters, state space, mixed models, MCMC, kriging, random streams) and a
    kind that reads X AS GIVEN (MEMBER_X_AS_GIVEN: survival, Pelt, ProphetForecaster, the splitters) skip this whole
    part: the host door decides it (core/member_host_door.mojo `_admits_x`), so no family list grows here."""
    if family < 0 or family >= 64 or ((_SHAPE_OWN >> family) & 1) == 0:
        if x.rows <= 0 or x.cols <= 0:
            admitted_rows_shape(x.rows if x.rows > 0 else 0, x.cols if x.cols > 0 else 0, est)
        return
    if (family == MEMBER_FAMILY_FORECAST or family == MEMBER_FAMILY_FORECAST_SEQ or family == MEMBER_FAMILY_SPLIT
            or family == MEMBER_FAMILY_COPULA):
        # a splitter reads X's row count only (lane N-SPLIT R1-1); a copula refuses an empty u / data in the door's words
        # (lane N-RAND R1-1, mcrisk/copula_admit.mojo); a forecaster's fit has no X
        return
    if family == MEMBER_FAMILY_GRAPH and kind >= 0:
        # x_neighbors/graph_member.mojo: the door's graph admission (empty X in admit_family's words, square), before
        # FIT_X (audit-p3-n-graph SHARED NEED 2)
        graph_member_admit_shape(kind, x)
        return
    if family == MEMBER_FAMILY_HDBSCAN and operation != MEMBER_OP_FIT:
        return  # the member refuses empty points after its fitted checks, in the door's words (audit-p3-m-hdb B)
    if family == MEMBER_FAMILY_ENSEMBLE and kind == 14 and (x.rows <= 0 or x.cols <= 0):
        # RFE (both kinds; core/schema/ensemble_select.json): the door's admit_x shape check (core/admitted_f32_plan.mojo
        # :66-68), before cls_x2d's own words (audit-p3-e1d SHARED NEED 2, the empty words as the audit corrected them)
        var r = x.rows if x.rows > 0 else 0
        var c = x.cols if x.cols > 0 else 0
        admitted_empty_refuse("X", "(" + String(r) + ", " + String(c) + ")", r != 0)
    if family == MEMBER_FAMILY_NAIVE_BAYES or family == MEMBER_FAMILY_DISCRIMINANT:
        xprep_classify_admit_x(x)
        return
    if family == MEMBER_FAMILY_XDECOMP and _xdecomp_kit(kind):
        xdecomp_host_admit(kind, operation, x, est)
        return
    if family == MEMBER_FAMILY_SCALER or family == MEMBER_FAMILY_PREP or family == MEMBER_FAMILY_SELECT:
        # the shape part of prep_host_admit_x (its y and finite parts are the value part's call of the same body)
        prep_host_admit_x(family, kind, -1, x, MemberMatrix(), est)
        return
    if family == MEMBER_FAMILY_MLP or family == MEMBER_FAMILY_SEQUENCE or family == MEMBER_FAMILY_CNN:
        var shape: List[Int] = [x.rows if x.rows > 0 else 0, x.cols if x.cols > 0 else 0]
        if x.steps > 0 and x.cols > 0 and x.cols % x.steps == 0:
            # a rank-3 X (ABI 8's step count, lane PASS2-WIRE): the door's (n, T, F) shape in its words
            shape = [x.rows if x.rows > 0 else 0, x.steps, x.cols // x.steps]
        xseq_run_as_f32_check(shape, 0, "X")
        return
    if x.rows <= 0 or x.cols <= 0:
        admitted_rows_shape(x.rows if x.rows > 0 else 0, x.cols if x.cols > 0 else 0, est)


def _xdecomp_kit(kind: Int) -> Bool:
    """The XDecomp kinds whose door admits X through the typed kit (its own empty words: kinds 9-14 and 20)."""
    return (kind >= XDECOMP_HOST_KIND_DL and kind <= XDECOMP_HOST_KIND_ENVELOPE) or kind == XDECOMP_HOST_KIND_ALS


def member_host_admit(family: Int, kind: Int, kind_mask: Int, operation: Int, x: MemberMatrix, y: MemberMatrix,
                      weights: MemberMatrix, classes: Int, est: String, x_deferred: Bool) raises:
    """Refuse, in the Python doors' words, what those doors refuse before the member call (module note): the
    VALUE part of the admission, after `member_host_admit_shape` and the FIT_X stage, dispatched by family and kind
    (docs/plans/SCHEMA_READER_SPEC.md C30, the table "THE DISPATCH"; each family's order is its function's
    docstring). `x`, `y`, `weights` are the call's host views (rows 0: not given); `operation` the member operation
    (FIT reads y and the weights). A view of a dtype the member does not take is left to the member's own
    refusal. `x_deferred` (`member_host_x_deferred`): X's finite test is the member's or its device entry's on this
    GPU column, so the host does not scan X here (only on a non-finite y's refusal path, where scikit-learn refuses
    X first, as the Python door does). `kind`: the schema estimator's kind (-1: a state not made by name).
    Families that read a setting of the state (PCA's whiten and solver, a precomputed affinity, Cholesky's fitted n)
    take it through `member_host_admit_settings`."""
    if _forest_body(family):
        # RandomTreesEmbedding: X tested at fit only, y ignored (Python admits its transform / apply X with
        # finite=False, bindings/trees_public_boost_common_door.mojo:78; audit-p3-m-trees SN1)
        var embedding = family == MEMBER_FAMILY_EXTRA_TREES and kind == 4
        if embedding and operation != MEMBER_OP_FIT:
            return
        if not x_deferred and x.dense_host(MEMBER_F32) and not host_all_finite_f32(
                _F32P(unsafe_from_address=x.data), x.rows * x.cols):
            raise Error(_value_error_finite(est, "X"))
        if operation != MEMBER_OP_FIT:
            return
        if embedding:
            return
        var classifier = family != MEMBER_FAMILY_LINEAR and (kind_mask & MEMBER_CAN_CLASSIFIER) != 0
        if classifier:
            if y.dense_host(MEMBER_I32) and classes > 0 and not admitted_codes_in_range(y.data, y.rows * y.cols, 0,
                                                                                        classes):
                raise Error("ValueError: y holds a class code outside 0 .. " + String(classes - 1)
                    + " (the C API takes the labels encoded as codes; " + est + ")")
        elif y.dense_host(MEMBER_F32) and not host_all_finite_f32(_F32P(unsafe_from_address=y.data), y.rows * y.cols):
            # scikit-learn refuses a non-finite X before a non-finite y: X's scan was deferred, so on this refusal
            # path only it is scanned first (bindings/member_linear_boundary_door.mojo, the same rule)
            if x_deferred and x.dense_host(MEMBER_F32) and not host_all_finite_f32(
                    _F32P(unsafe_from_address=x.data), x.rows * x.cols):
                raise Error(_value_error_finite(est, "X"))
            raise Error(_value_error_finite(est, "y"))
        if weights.given():
            member_host_admit_weights(family, kind, weights, x.rows)
        return
    if (family == MEMBER_FAMILY_LOGISTIC or family == MEMBER_FAMILY_XLINEAR or family == MEMBER_FAMILY_SGD
            or family == MEMBER_FAMILY_CD or family == MEMBER_FAMILY_LINEAR_SVM):
        linear_models_host_admit(family, kind, operation == MEMBER_OP_FIT, y)
        return
    if family == MEMBER_FAMILY_KERNEL_SVM or family == MEMBER_FAMILY_KERNEL_RIDGE:
        # a KernelSvm query with X deferred (`member_host_x_deferred_kernel_svm`: the GPU entry tests X) has nothing
        # else here: its value part is X's host scan
        if not (family == MEMBER_FAMILY_KERNEL_SVM and operation != MEMBER_OP_FIT and x_deferred):
            # `x_deferred` passed on: a fingerprint fit (audit-p3-m-svm SN2') skips X's float32 scan; a KernelSvm FIT is
            # never deferred otherwise (`member_host_x_deferred` answers False for it)
            kernel_family_host_admit_x(family, kind, operation, x, y, classes, est, x_deferred)
        return
    if family == MEMBER_FAMILY_NAIVE_BAYES or family == MEMBER_FAMILY_DISCRIMINANT:
        xprep_classify_host_admit(family, kind, operation, x, y, classes, est)
        return
    if family == MEMBER_FAMILY_DART or family == MEMBER_FAMILY_ISOLATION_FOREST:
        # IsolationForest with X deferred (`member_host_x_deferred`: a GPU image's device scan) has nothing else
        # here: trees_member_admit's IsolationForest part is X's host scan (lane afam2-c)
        if not (family == MEMBER_FAMILY_ISOLATION_FOREST and x_deferred):
            trees_member_admit(family, kind_mask, operation, x, y, classes, est)
        if family == MEMBER_FAMILY_ISOLATION_FOREST and operation == MEMBER_OP_FIT:
            member_host_iforest_one_device()
        return
    if family == MEMBER_FAMILY_PLS:
        pls_host_admit(operation, x, y, est)
        return
    if family == MEMBER_FAMILY_XDECOMP:
        if not _xdecomp_kit(kind):
            xdecomp_host_admit(kind, operation, x, est)
        # Isomap / LLE / MDS / ClassicalMDS: the ignored y's checks right after X (old-python-core r2 F14)
        manifold_ignored_y(kind, family, operation, x.rows, y, est)
        return
    # Tsne (42): the ignored y's checks right after X (old-python-core r2 F14, the old pack's order); its sample floor
    # is made after the FIT_XY stage (`member_host_admit_after_xy`, afam1-e2 A12)
    if family == MEMBER_FAMILY_TSNE:
        manifold_ignored_y(kind, family, operation, x.rows, y, est)
        return
    if family == MEMBER_FAMILY_HDBSCAN:
        # the fit's non-finite X refusal where the Python door makes it: first, before the FIT_XY / FIT_DATA stages
        # and the row floor, and its y's (audit-p3-m-hdb SHARED NEED A: the lane's body, hdbscan/hdbscan_admit.mojo, in
        # place of the inline copy W1C-CORE held until it merged: one body, the door's `classical_check_x` words)
        if operation == MEMBER_OP_FIT:
            if x.dense_host(MEMBER_F32) and not x_deferred:
                hdbscan_fit_finite(x.data, x.rows, x.cols, est)
            if y.given():
                hdbscan_fit_y(x.rows, y.rows, y.cols, y.data if y.dense_host(MEMBER_F32) else 0)
        return
    if family == MEMBER_FAMILY_ENSEMBLE and kind == 14:
        # RFE (audit-p3-e1d SHARED NEED 2, the lane's finite part): the door's `cls_x2d` -> admit_x finite words
        # (core/admitted_input.mojo:322), with Python's exception class (decision (n)); IterativeImputer takes NaN
        if x.dense_host(MEMBER_F32) and not host_all_finite_f32(_F32P(unsafe_from_address=x.data), x.rows * x.cols):
            raise Error("ValueError: Input X contains NaN or infinity")
        return
    if family == MEMBER_FAMILY_XCLUSTER:
        if x.dense_host(MEMBER_F32):
            # `x_deferred`: MiniBatchKMeans' device scan (`member_host_x_deferred`), the door's `tested`
            xcluster_check_finite("X", x.data, x.rows * x.cols, x_deferred)
        return
    if family == MEMBER_FAMILY_SCALER or family == MEMBER_FAMILY_PREP or family == MEMBER_FAMILY_SELECT:
        # the y and finite parts of the X admission (its shape part ran in member_host_admit_shape, the same body)
        prep_host_admit_x(family, kind, operation, x, y, est)
        return
    if family == MEMBER_FAMILY_NEIGHBORS:
        if operation == MEMBER_OP_FIT and y.given():
            knn_check_y_rows(y.rows, x.rows)
            # a regressor's y, finite (old bindings/radius_public_lifecycle_pyapi_door.mojo:101 / :270,
            # RadiusNeighborsRegressor; KNeighborsRegressor shares the branch): one parallel host scan per fit. A
            # classifier's labels are refused by core/member_labels.mojo; a kind that ignores y is not tested
            if ((kind_mask & (MEMBER_CAN_CLASSIFIER | MEMBER_IGNORES_Y)) == 0 and y.dense_host(MEMBER_F32)
                    and not knn_labels_finite(y.data, y.rows * y.cols, False)):
                raise Error(_value_error_finite(est, "y"))
        return
    if family == MEMBER_FAMILY_XNEIGHBORS and kind == XNEIGHBORS_HOST_KIND_PCS:
        # PolynomialCountSketch's X, finite at fit, fit_transform and transform (old
        # bindings/pcs_public_lifecycle_pyapi_unpack.mojo:94-126, every dtype: NaN / inf survive the adapter's float32
        # cast): one parallel host scan per call; every other XNEIGHBORS kind pays one compare
        if ((operation == MEMBER_OP_FIT or operation == MEMBER_OP_TRANSFORM) and x.dense_host(MEMBER_F32)
                and not host_all_finite_f32(_F32P(unsafe_from_address=x.data), x.rows * x.cols)):
            raise Error(_value_error_finite(est, "X"))
        return


def member_host_admit_settings(family: Int, kind: Int, operation: Int, x: MemberMatrix, est: String,
                               settings: List[Float64], precomputed: Bool, mode: Int, fitted_n: Int) raises:
    """The admission rows that read a SETTING of the state (spec C30): Decomposition's PCA whiten (NEW word 5) and
    solver (word 4) with the route's mode; Spectral's precomputed affinity (a square matrix) and OneClassSVM's
    precomputed kernel (XNeighbors kind 2); Cholesky's solve against the fitted n. `settings`: the NEW words the
    construction packed (empty: not made by name, the rows that need them are skipped); `precomputed`: the
    estimator's affinity / metric / kernel is 'precomputed'; `fitted_n` Cholesky's SCALARS[0] (-1 at a fit). After
    `member_host_admit`, once per public call."""
    if family == MEMBER_FAMILY_DECOMPOSITION:
        var whiten = len(settings) > 5 and settings[5] != 0.0
        var solver = Int(settings[4]) if len(settings) > 4 else 0
        decomposition_host_admit(kind, operation, x, whiten, solver, mode, est)
        return
    if family == MEMBER_FAMILY_SPECTRAL:
        if precomputed and (operation == MEMBER_OP_FIT or operation == MEMBER_OP_TRANSFORM):
            spectral_check_matrix_square(x.rows, x.cols)
        return
    if family == MEMBER_FAMILY_XNEIGHBORS:
        if kind == XNEIGHBORS_HOST_KIND_OCSVM:
            ocsvm_check_precomputed(precomputed, x.rows, x.cols)
        return
    if family == MEMBER_FAMILY_CHOLESKY:
        cholesky_host_admit(operation, x, fitted_n)
        return


def member_host_admit_after_xy(family: Int, kind: Int, kind_mask: Int, operation: Int, x: MemberMatrix,
                               y: MemberMatrix, est: String, settings: List[Float64]) raises:
    """The admission rows a door makes AFTER its fit_xy parameter reads (spec C30 "after FIT_XY"): the forest
    families' deviance targets (`trees_member_admit_targets`, reading the criterion from the NEW words), HDBSCAN's
    row floor, Prep / Select's data checks (`prep_host_admit_data`; also before a TRANSFORM, from
    `member_host_apply`)."""
    if family == MEMBER_FAMILY_FOREST or family == MEMBER_FAMILY_TREE or family == MEMBER_FAMILY_EXTRA_TREES:
        if operation == MEMBER_OP_FIT and len(settings) > 0:
            trees_member_admit_targets(family, kind_mask, y, settings)
        return
    if family == MEMBER_FAMILY_HDBSCAN:
        if operation == MEMBER_OP_FIT:
            hdbscan_fit_rows(x.rows, x.cols)
        return
    if family == MEMBER_FAMILY_TSNE:
        # afam1-e2 A12: Python admits X, resolves the route (numeric_mode: the FIT_XY stage), THEN refuses fewer than
        # 2 samples (bindings/mani_tsne_native_unpack.mojo :122, :135), before the fit_data parameters. The function
        # is lane afam1-e2's (core/decomp_families_host_admit.mojo, commit 5dd9c553ff, replacing `tsne_host_admit`):
        # the merge of origin/lane/afam1-e2 brings it.
        if operation == MEMBER_OP_FIT:
            tsne_host_after_fit_xy(x)
        return
    if family == MEMBER_FAMILY_PREP or family == MEMBER_FAMILY_SELECT:
        prep_host_admit_data(family, kind, operation, x, y, est)
        return


def member_host_admit_weights(family: Int, kind: Int, weights: MemberMatrix, rows: Int) raises:
    """The sample weights' part of the admission (a fit admits them after X and y, as the doors do; the staged fit,
    core/member_host_door.mojo `member_host_fit` of a state made by name, runs the FIT_XY stage in between), dispatched by family
    (spec C30 "weights"): Linear / Forest their finite and (Forest) sign words; Tree / ExtraTrees
    `trees_member_admit_weights`; the linear-model families `linear_models_host_admit_weights`; KernelSvm /
    KernelRidge `kernel_family_admit_weights`; NaiveBayes `naive_bayes_admit_weights`; OneClassSVM
    `ocsvm_check_weights`. `rows`: X's rows. Not given (rows 0): nothing."""
    if not weights.given():
        return
    if family == MEMBER_FAMILY_LINEAR or family == MEMBER_FAMILY_FOREST:
        if weights.dense_host(MEMBER_F32):
            var words = _F32P(unsafe_from_address=weights.data)
            if not host_all_finite_f32(words, weights.rows):
                raise Error("ValueError: Input sample_weight contains NaN or infinity.")  # decision (n)
            if family == MEMBER_FAMILY_FOREST and family_min_f32(words, weights.rows) < 0:
                raise Error("ValueError: Negative values in data passed to `sample_weight`")  # decision (n)
        return
    if family == MEMBER_FAMILY_TREE or family == MEMBER_FAMILY_EXTRA_TREES:
        trees_member_admit_weights(family, weights)
        return
    if (family == MEMBER_FAMILY_LOGISTIC or family == MEMBER_FAMILY_XLINEAR or family == MEMBER_FAMILY_SGD
            or family == MEMBER_FAMILY_CD or family == MEMBER_FAMILY_LINEAR_SVM):
        linear_models_host_admit_weights(family, kind, weights, rows)
        return
    if family == MEMBER_FAMILY_KERNEL_SVM or family == MEMBER_FAMILY_KERNEL_RIDGE:
        kernel_family_admit_weights(weights)
        return
    if family == MEMBER_FAMILY_NAIVE_BAYES:
        naive_bayes_admit_weights(weights, rows)
        return
    if family == MEMBER_FAMILY_XNEIGHBORS and kind == XNEIGHBORS_HOST_KIND_OCSVM:
        ocsvm_check_weights(weights.data, weights.rows, rows)
        return


def _slot(mut words: List[Float64], value: Int):
    """One RF parameter slot read as an int (`gbdt_fit_param_py`): its int bits, its float, no flag."""
    words.append(bitcast[DType.float64](Int64(value)))
    words.append(Float64(value))
    words.append(0.0)


def _slot_float(mut words: List[Float64], value: Float64):
    """One RF parameter slot given as a float: the int reading Python's int() gives, the float, no flag."""
    words.append(bitcast[DType.float64](Int64(Int(value))))
    words.append(value)
    words.append(0.0)


def member_host_defaults(family: Int, kind: Int) raises -> List[Float64]:
    """The MEMBER_OP_NEW words of the Python class's constructor defaults (bindings/mojolearn/*.py and the
    doors that turn them into words). `kind` is the family's kind word: SCALER 0 StandardScaler / 1
    MinMaxScaler; KMEANS 0; LINEAR 0 LinearRegression / 1 Ridge; FOREST 0 classifier / 1 regressor. The data
    slots of the forest (rows, cols, classes, feature fraction) are written by its fit: 0 here.
    `random_state=None` of the forests is seed 0 (`_rf_base`); KMeans' default is 0 (it takes no None)."""
    var words = List[Float64]()
    # the run's numeric mode is the library's (lane CAPI-DEVICES, ABI 7; core/member_route_rule.mojo): the scalers'
    # word 5 (1 identical, 0 fast), the forests' fit tier word 8 and inference_engine='auto' word 9 (parallel_groves
    # in fast), as core/schema/*.json "mode_word" / "fast_spellings" give them to the named path
    comptime fast = MEMBER_ROUTE_MODE == 0
    if family == MEMBER_FAMILY_SCALER and (kind == 0 or kind == 1):
        if kind == 0:
            words = [0.0, 1.0, 1.0, 0.0, 0.0, 1.0]   # with_mean, with_std; identical mode
        else:
            words = [1.0, 0.0, 0.0, 0.0, 1.0, 1.0]   # clip False, feature_range (0, 1); identical mode
        comptime if fast:
            words[5] = 0.0
        return words^
    if family == MEMBER_FAMILY_KMEANS and kind == 0:
        # n_clusters 8, k-means++, n_init 1, max_iter 300, tol 1e-4, random_state 0, euclidean, oversampling 2.0
        words = [8.0, 0.0, 1.0, 300.0, 1e-4, bitcast[DType.float64](Int64(0)), 0.0, 2.0]
        return words^
    if family == MEMBER_FAMILY_LINEAR and (kind == 0 or kind == 1):
        if kind == 0:
            words = [0.0, 1.0, 0.0]                  # LinearRegression(fit_intercept=True)
        else:
            words = [1.0, 1.0, 1.0]                  # Ridge(alpha=1.0, fit_intercept=True)
        return words^
    if family == MEMBER_FAMILY_FOREST and (kind == 0 or kind == 1):
        var classifier = kind == 0
        words = List[Float64](capacity=FM_HEAD + 3 * MEMBER_HOST_FOREST_SLOTS)
        words.append(Float64(kind))
        words.append(0.0)                                     # the RF layout
        words.append(0.0 if classifier else 2.0)              # criterion: gini / squared_error
        words.append(1.0 if classifier else 4.0)              # max_features: 'sqrt' / 1.0 (a fraction)
        words.append(0.0)                                     # its count
        words.append(1.0)                                     # its fraction
        words.append(0.0)                                     # not a DecisionTreeRegressor image bin count
        words.append(0.0)                                     # ET max_samples fraction (unused by RF)
        words.append(1.0 if fast else 0.0)                    # the library's tier (0 identical, 1 fast)
        words.append(1.0 if fast else 0.0)                    # inference_engine 'auto': sequential; fast: groves
        words.append(0.0)                                     # no importance fit
        words.append(0.0)                                     # oob_score False
        words.append(Float64(MEMBER_HOST_FOREST_SLOTS))
        _slot(words, 0)                                       # rows (the fit's)
        _slot(words, 0)                                       # cols (the fit's)
        _slot(words, 0)                                       # classes (the fit's)
        _slot(words, 100)                                     # n_estimators
        _slot(words, MEMBER_HOST_DEPTH_UNLIMITED)             # max_depth None
        _slot(words, -1)                                      # max_leaves
        _slot(words, 0)                                       # feature fraction (the fit's)
        _slot(words, 128)                                     # n_bins
        _slot(words, 1)                                       # min_samples_leaf
        _slot(words, 2)                                       # min_samples_split
        _slot_float(words, 0.0)                               # min_impurity_decrease
        _slot(words, 1)                                       # bootstrap True
        _slot_float(words, 1.0)                               # max_samples None: 1.0
        _slot(words, 0)                                       # random_state None: 0
        _slot(words, 4)                                       # n_streams
        _slot(words, 4096)                                    # max_batch_size
        return words^
    raise Error("NotImplementedError: mojolearn core: no default words for kind " + String(kind) + " of the "
        + member_family_name(family) + " member family")


def _export_view(plan: MemberPlan, state: Int, block: Int) raises -> MemberMatrix:
    var call = MemberCall(plan.route, state)
    call.block = block
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    return call.dst


def member_host_shape(plan: MemberPlan, state: Int, kind_mask: Int, kept: List[Int]) raises -> List[Int]:
    """`member_host_shape` with the kind the state's plan was resolved with (`plan.kind`: the schema estimator's kind
    for a state made by name, NEW word 0 for a raw state of a kind-dependent family; lane AUDIT-WIRE: the -1 this
    passed before read a PCA state's scalars in TruncatedSVD's layout through C's mojolearn_member_shape, now that
    the route keeps the kind). One field read, once per shape read."""
    return member_host_shape(plan, state, kind_mask, plan.kind, kept)


def member_host_shape(plan: MemberPlan, state: Int, kind_mask: Int, kind: Int, kept: List[Int]) raises -> List[Int]:
    """[features, outputs, classes, rows] of a FITTED state (an unfitted one is refused by its export, in the
    member's words): read from the blocks the family documents (one or two exports, no copy):
    SCALER SCALARS[0] features, outputs = features; KMEANS the centers (n_clusters x features), outputs 1;
    LINEAR the COEF block (targets x features); FOREST SCALARS [features, trees, nodes, outputs, classes];
    PLS, Decomposition, XDecomp, Manifold, Cholesky, Tsne core/decomp_families_host_admit.mojo
    `decomp_families_host_shape` (`kind`: the schema kind, which lays their scalars out); Prep / Select
    SCALARS[0] features, outputs = features (spec C30, lane fam1-f). `rows` (entry 3, the fit's sample count,
    n_samples_fit_: spec C26) is -1 for a family whose state does not say it (its attribute is c_pending). `kept`:
    the state's record's `fitted_shape` (core/member_schema_state.mojo; lane CAPI-STATE: read in the owner's record,
    was a locked scan of a process-wide store), the shape of a family with no reading of its own."""
    var shape = List[Int](length=4, fill=0)
    shape[3] = -1
    var family = plan.family
    if (family == MEMBER_FAMILY_PLS or family == MEMBER_FAMILY_DECOMPOSITION or family == MEMBER_FAMILY_XDECOMP
            or family == MEMBER_FAMILY_MANIFOLD or family == MEMBER_FAMILY_CHOLESKY or family == MEMBER_FAMILY_TSNE):
        var three = decomp_families_host_shape(plan, state, kind)
        for k in range(len(three)):  # small-loop(the three fitted-shape entries)
            if k < 3:
                shape[k] = three[k]
        return shape^
    if family == MEMBER_FAMILY_PREP or family == MEMBER_FAMILY_SELECT:
        var p = _export_view(plan, state, MEMBER_BLOCK_SCALARS)
        shape[0] = Int(_F64P(unsafe_from_address=p.data)[0])
        shape[1] = shape[0]
        return shape^
    if fam2g_host_shape_serves(family):
        # Mlp, Sequence, Cnn, Forecast, ForecastSeq (lane fam2-g's reading, wired by lane PASS2-WIRE)
        return fam2g_host_shape(plan, state)
    if member_host_shape_from_fit(family):
        # lane PASS2-WIRE: a family whose member has no shape reading here: the shape its last fit saw, kept by the
        # door for a state made by name (core/member_host_door.mojo `_fit_steps`); an imported or raw state has
        # none and is refused below (kept only after a fit that succeeded, forgotten at an import).
        if len(kept) == 3:
            shape[0] = kept[0]
            shape[1] = kept[1]
            shape[2] = kept[2]
            return shape^
    if family == MEMBER_FAMILY_SCALER:
        var s = _export_view(plan, state, MEMBER_BLOCK_SCALARS)
        shape[0] = Int(_F64P(unsafe_from_address=s.data)[0])
        shape[1] = shape[0]
    elif family == MEMBER_FAMILY_KMEANS:
        var c = _export_view(plan, state, MEMBER_BLOCK_FAMILY)
        shape[0] = c.cols
        shape[1] = 1
    elif family == MEMBER_FAMILY_LINEAR:
        var c = _export_view(plan, state, MEMBER_BLOCK_COEF)
        shape[0] = c.cols
        shape[1] = c.rows
    elif family == MEMBER_FAMILY_FOREST:
        var s = _export_view(plan, state, MEMBER_BLOCK_SCALARS)
        var words = _F64P(unsafe_from_address=s.data)
        shape[0] = Int(words[0])
        shape[1] = Int(words[3])
        shape[2] = Int(words[4]) if (kind_mask & MEMBER_CAN_CLASSIFIER) != 0 else 0
    else:
        raise Error("NotImplementedError: mojolearn core: no fitted-shape reading for the "
            + member_family_name(family) + " member family (a state made by name answers the shape of its last fit; "
            + "this state has none: not made by name, not fitted, or imported)")
    return shape^


def member_host_shape_from_fit(family: Int) -> Bool:
    """The families whose fitted shape is the one their last fit saw, kept by the door (lane PASS2-WIRE): every
    routed family without a reading of its own in `member_host_shape` (Scaler, KMeans, Linear, Forest, Prep, Select,
    the decomposition families and lane fam2-g's five read their members' blocks). One compare chain, once per fit
    and per shape read."""
    if (family == MEMBER_FAMILY_SCALER or family == MEMBER_FAMILY_KMEANS or family == MEMBER_FAMILY_LINEAR
            or family == MEMBER_FAMILY_FOREST or family == MEMBER_FAMILY_PREP or family == MEMBER_FAMILY_SELECT
            or family == MEMBER_FAMILY_PLS or family == MEMBER_FAMILY_DECOMPOSITION
            or family == MEMBER_FAMILY_XDECOMP or family == MEMBER_FAMILY_MANIFOLD
            or family == MEMBER_FAMILY_CHOLESKY or family == MEMBER_FAMILY_TSNE):
        return False
    return not fam2g_host_shape_serves(family)

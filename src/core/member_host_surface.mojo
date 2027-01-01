# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
from core.host_finite_scan import host_any_inf_f32  # lane w1101: a tree family's X with a NaN and no infinity
from core.family_cast_impl import family_min_f32
from core.abi.abi_core import (
    MemberPlan, MemberMatrix, member_block_view, MEMBER_OP_FIT, MEMBER_CAN_CLASSIFIER, MEMBER_CAN_NOTICES,
    MEMBER_CAN_SAMPLE_WEIGHT, MEMBER_BLOCK_COEF, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_OP_PREDICT,
    MEMBER_OP_PREDICT_PROBA, MEMBER_OP_SCORE, MEMBER_X_UNTESTED, MEMBER_OP_TRANSFORM,
)
from core.member_dtypes import MEMBER_F32, MEMBER_I32
from core.member_families import (
    MEMBER_FAMILY_SCALER, MEMBER_FAMILY_KMEANS, MEMBER_FAMILY_LINEAR, MEMBER_FAMILY_FOREST, member_family_name,
    MEMBER_FAMILY_LOGISTIC, MEMBER_FAMILY_XLINEAR, MEMBER_FAMILY_SGD, MEMBER_FAMILY_CD, MEMBER_FAMILY_LINEAR_SVM,
    MEMBER_FAMILY_KERNEL_SVM, MEMBER_FAMILY_KERNEL_RIDGE, MEMBER_FAMILY_NAIVE_BAYES, MEMBER_FAMILY_DISCRIMINANT,
    MEMBER_FAMILY_KERNEL_APPROX, MEMBER_FAMILY_NEIGHBORS, MEMBER_FAMILY_XNEIGHBORS, MEMBER_FAMILY_TREE, MEMBER_FAMILY_EXTRA_TREES,
    MEMBER_FAMILY_DART, MEMBER_FAMILY_ISOLATION_FOREST, MEMBER_FAMILY_MLP, MEMBER_FAMILY_SEQUENCE, MEMBER_FAMILY_CNN,
    MEMBER_FAMILY_PLS, MEMBER_FAMILY_XCLUSTER, MEMBER_FAMILY_HDBSCAN, MEMBER_FAMILY_SPECTRAL,
    MEMBER_FAMILY_DENSITY, MEMBER_FAMILY_HIERARCHY,
    MEMBER_FAMILY_DECOMPOSITION, MEMBER_FAMILY_XDECOMP, MEMBER_FAMILY_MANIFOLD, MEMBER_FAMILY_PREP,
    MEMBER_FAMILY_SELECT, MEMBER_FAMILY_FORECAST, MEMBER_FAMILY_CHOLESKY, MEMBER_FAMILY_TSNE,
    MEMBER_FAMILY_FORECAST_SEQ, MEMBER_FAMILY_SPLIT, MEMBER_FAMILY_COPULA, MEMBER_FAMILY_GRAPH, MEMBER_FAMILY_ENSEMBLE,
)
from core.member_families import MEMBER_FAMILY_CAUSAL  # lane fix-convc: a causal fit's X not given
from core.admitted_f32_plan import admitted_empty_refuse
# THE ADMISSION BY FAMILY AND KIND (lane SCHEMA-READER, docs/plans/SCHEMA_READER_SPEC.md C30): each family's own
# admission functions, written by its lane (fam1-*) and called here in the order the spec's dispatch table gives.
# Lane split-seams-b (2026-12-08): THE SHARED SURFACE IMPORTS NO FAMILY CODE. Each family's branch that called its
# family's functions moved unchanged into core/member_admit_<unit>.mojo and is asked through core/seam_admit.mojo
# (inlined direct calls in the single library; the family's unit in a split build), only for the families whose old
# branch called family code: the same compare here decides, once per public call. The family words this surface
# reads (kind numbers, a capability bit, a refusal text, a layout size) are core/member_admit_words.mojo's.
from core.seam_admit import (
    seam_admit_shape, seam_admit_value, seam_admit_settings, seam_admit_after_xy, seam_admit_weights,
    seam_x_deferred, seam_host_shape,
)
from core.member_admit_words import (
    TREES_IFOREST_NONFINITE, VARIANTS_CAP_DEVSCAN, FM_HEAD, XNEIGHBORS_HOST_KIND_OCSVM, XNEIGHBORS_HOST_KIND_PCS,
    member_value_error_finite, fam2g_host_shape_serves,
    XNEIGHBORS_HOST_KIND_NEAREST_CENTROID, XNEIGHBORS_HOST_KIND_LABEL_PROPAGATION, XNEIGHBORS_HOST_KIND_LABEL_SPREADING,
    XNEIGHBORS_HOST_NC_CENTROIDS, XNEIGHBORS_HOST_LP_DISTRIBUTIONS, XNEIGHBORS_HOST_LP_SCALARS,
)
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_COLUMN_HOST
from core.admitted_refusals import admitted_entry_nonfinite, admitted_finite_wording
from core.io.io_core import member_handoff_finite  # lane w1132: `member_host_handed_refuse`
from core.prep_kinds import PREP_KIND_KBINS, PREP_KIND_NORMALIZER
from core.device_plan import device_plan_current, device_plan_size

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]

#: RandomForest's RF parameter slots (bindings/trees_public_forest_door.mojo `_rf_config`, without
#: min_weight_fraction_leaf, which is appended only when it is not 0).
comptime MEMBER_HOST_FOREST_SLOTS = 16
#: `max_depth=None` (bindings/trees_public_forest_door.mojo `_INT32_MAX`).
comptime MEMBER_HOST_DEPTH_UNLIMITED = 2147483647


def member_host_estimator(family: Int, kind_mask: Int) -> String:
    """The public class name of a state's kind, from its kind-exact capability mask (MEMBER_OP_CAPABILITIES
    with the state): Ridge is the linear kind with MEMBER_CAN_NOTICES (glm/linear_member.mojo), the forest
    classifier the kind with MEMBER_CAN_CLASSIFIER, StandardScaler the scaler kind with sample weights
    (preprocessing/scaler_member.mojo: MinMaxScaler takes none)."""
    if family == MEMBER_FAMILY_LINEAR:
        return String("Ridge") if (kind_mask & MEMBER_CAN_NOTICES) != 0 else String("LinearRegression")
    if family == MEMBER_FAMILY_FOREST:
        return String("RandomForestClassifier") if (kind_mask & MEMBER_CAN_CLASSIFIER) != 0 else String("RandomForestRegressor")
    if family == MEMBER_FAMILY_SCALER:
        return String("StandardScaler") if (kind_mask & MEMBER_CAN_SAMPLE_WEIGHT) != 0 else String("MinMaxScaler")
    if family == MEMBER_FAMILY_KMEANS:
        return String("KMeans")
    return member_family_name(family)


@always_inline
def member_host_tree_family(family: Int) -> Bool:
    """The trees and forests whose member makes X's finite test itself, because a NaN is a missing value to it
    (`member_host_x_deferred`, MISSING VALUES). Three compares."""
    return family == MEMBER_FAMILY_FOREST or family == MEMBER_FAMILY_TREE or family == MEMBER_FAMILY_EXTRA_TREES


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
    door's same read) per public call, in place of an O(rows x cols) host pass.
    MISSING VALUES (lane w1101): FOREST, TREE and EXTRA_TREES are deferred on EVERY column for fit, predict,
    predict_proba and score: a tree fit takes a NaN in X as a missing value and a tree prediction sends one by the
    model's missing sides, so "is X finite" is no longer the whole question and the member asks it where it can act
    on the answer. A fit and a prediction are told with MEMBER_X_UNTESTED (`member_host_x_flags`). The
    member makes the ONE scan this admission made (ensemble/forest_member_run.mojo `_fit_x_test`, `_x_missing`: on the
    host where the admission scanned, nowhere where its image or its resident route tests the words it uploads),
    refuses an infinity in the public words and a NaN for the kinds that take none. No pass is repeated."""
    if member_host_tree_family(plan.family):
        return (operation == MEMBER_OP_FIT or operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_PREDICT_PROBA
                or operation == MEMBER_OP_SCORE)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return False
    if plan.family == MEMBER_FAMILY_LINEAR:
        return operation == MEMBER_OP_FIT or operation == MEMBER_OP_PREDICT
    if plan.family == MEMBER_FAMILY_ISOLATION_FOREST:
        # the iforest entry's IF_CAP_DEVICE_SCAN (core/member_admit_trees.mojo `trees_x_deferred`, the trees unit's)
        return seam_x_deferred(plan, operation)
    if plan.family == MEMBER_FAMILY_XCLUSTER:
        # lane PASS2-WIRE (brief step 6): MiniBatchKMeans' fit (kind 0) on an image whose variants entry scans X on the
        # device (VARIANTS_CAP_DEVSCAN in the route's flags, the entry's capability word): the Python door then
        # admits X with no host test (bindings/member_xcluster_public_door.mojo:625-628) and the member hands the
        # device scan to the fit request (x_cluster/xcluster_member.mojo:672). The plan's kind is the state's
        # (resolved once at its construction). Every other kind's fit keeps the door's host scan.
        return (operation == MEMBER_OP_FIT and plan.kind == 0
                and (plan.route.flags & VARIANTS_CAP_DEVSCAN) != 0)
    # (lane w1101) the forest families: answered above for every column (the member reads its own entry's caps and
    # route where the admission read them through `seam_x_deferred`: one read a call, as before)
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
    lane old-python-core r2 F11). An internal caller that admitted X sends no flag and pays nothing.
    The forests, Tree and ExtraTrees (lane w1101, `member_host_x_deferred`'s MISSING VALUES): MEMBER_X_UNTESTED under
    every deferral, so the member makes the admission's one scan itself and reads a NaN as a missing value."""
    if deferred and (family == MEMBER_FAMILY_LINEAR or member_host_tree_family(family)):
        return MEMBER_X_UNTESTED
    if family == MEMBER_FAMILY_DENSITY or family == MEMBER_FAMILY_HIERARCHY or family == MEMBER_FAMILY_SPECTRAL:
        return MEMBER_X_UNTESTED
    return 0


def member_host_handed_flags(family: Int, kind: Int) -> Int:
    """`member_host_x_flags` for an X that is a hand-off slot (lane w830): MEMBER_X_UNTESTED for the families whose
    host admission tests X (`member_host_admit`), so the member tests the slot on the device (core/member_device_io.mojo
    `member_handoff_enter`); nothing for the families whose entries test the words they receive (the forests, the
    kernel SVMs, the Gaussian processes, NearestCentroid and the label propagations), that take missing values (the
    boosted trees), that read no X (the dummies), that test the slot in their own words (KaplanMeierFitter, the mixed
    models) or whose host column makes no test of a prediction's X either (the meta-estimators, the mixtures, the
    multi-task, greedy and robust linear models, the causal learners). Of the x_neighbors kinds the host admission tests
    PolynomialCountSketch's X and OneClassSVM's (`member_host_admit`), so those kinds' slots are tested too (lanes w1042,
    w1132: a session's OneClassSVM was handed a slot at a query and no test of it was made)."""
    if family == MEMBER_FAMILY_XNEIGHBORS:
        return MEMBER_X_UNTESTED if kind == XNEIGHBORS_HOST_KIND_PCS or kind == XNEIGHBORS_HOST_KIND_OCSVM else 0
    if (family == MEMBER_FAMILY_LINEAR or family == MEMBER_FAMILY_LOGISTIC or family == MEMBER_FAMILY_XLINEAR
            or family == MEMBER_FAMILY_SGD or family == MEMBER_FAMILY_CD or family == MEMBER_FAMILY_LINEAR_SVM
            or family == MEMBER_FAMILY_XCLUSTER or family == MEMBER_FAMILY_KERNEL_RIDGE
            or family == MEMBER_FAMILY_NAIVE_BAYES or family == MEMBER_FAMILY_DISCRIMINANT
            or family == MEMBER_FAMILY_NEIGHBORS or family == MEMBER_FAMILY_MLP or family == MEMBER_FAMILY_CNN
            or family == MEMBER_FAMILY_PLS or family == MEMBER_FAMILY_XDECOMP or family == MEMBER_FAMILY_DENSITY
            or family == MEMBER_FAMILY_HIERARCHY or family == MEMBER_FAMILY_SPECTRAL
            or family == MEMBER_FAMILY_SEQUENCE):  # (audit w1108a: a recurrent network's sequences)
        return MEMBER_X_UNTESTED
    return 0


def member_host_handed_refuse(plan: MemberPlan, kind: Int, operation: Int, x: MemberMatrix, est: String) raises:
    """THE HOST ADMISSION'S FINITE TEST OF A SLOT, for the two preparation classes whose own programs make none (Normalizer,
    KBinsDiscretizer: x_prep/prep_admit.mojo `prep_host_admit_x`, `prep_host_admit_data`, which scan host rows alone): one
    reduction on the device, one word home, the same words of refusal (lane w1132). Asked for an X in a slot only; two
    compares for every other class."""
    if plan.family != MEMBER_FAMILY_PREP or (kind != PREP_KIND_NORMALIZER and kind != PREP_KIND_KBINS):
        return
    if (operation == MEMBER_OP_FIT or operation == MEMBER_OP_TRANSFORM) and not member_handoff_finite(plan.route, x):
        raise Error(admitted_finite_wording(est, "X"))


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
        # (lane w1101b) the image's words for the one thing it still refuses, an infinity, name the query too
        # ("Input X_query contains infinity ...; Isolation Forest does not accept an infinity"): matched by their tail
        if "Input X contains" in text or "Isolation Forest does not accept" in text:
            raise Error(String(TREES_IFOREST_NONFINITE))
        return
    if family == MEMBER_FAMILY_KERNEL_SVM:
        # lane PASS2-WIRE: the member's query refusal ("ValueError: Input X contains NaN or infinity (SVC).") in the
        # words the host column's scan and the Python GPU door give (`admitted_finite_refuse`)
        if "Input X contains NaN or infinity" in text:
            raise Error(member_value_error_finite(est, "X"))
        return
    if family == MEMBER_FAMILY_XCLUSTER:
        return  # MiniBatchKMeans' device scan: the member's own words, as the Python door passes them
    if admitted_entry_nonfinite(text, "X"):
        raise Error(member_value_error_finite(est, "X"))
    if admitted_entry_nonfinite(text, "y"):
        raise Error(member_value_error_finite(est, "y"))


def member_host_iforest_devices() raises -> List[Int]:
    """IsolationForest's DEVICE PLAN of a C fit (lane doors-device, D9; was `member_host_iforest_one_device`, lane
    afam2-c, which refused it): the Python GPU door read `device_plan_current("MOJOLEARN_IFOREST_DEVICE_COUNT")` and
    fit over every device it named (bindings/member_isolation_forest_boundary_door.mojo:303-310, `plan.devices` ->
    `call.devices`). This answers the same ids (rank order) when the process asks for more than one device and no
    plan is bound on the thread, for the fit door to hand the member in `call.devices` (core/member_host_door.mojo
    `_fit_steps`); the member keeps them for every run of the state and its image shards the whole trees over them
    (isolation_forest/multi_gpu.mojo `fit_dispatch`, the route parallel_ensemble.fit_isolation_forest takes). Empty:
    one device (no request, a request of one, or a plan BOUND by a cooperative caller, which hands its own list:
    parallel/parallel_fn_entry.mojo `_coop_fit`). The CPU column reads no plan: compile-time empty there. Cost: once
    per IsolationForest fit on a GPU column, the environment read once per process (`_env_once`) and the plan's ids."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return List[Int]()
    if device_plan_size() > 0:
        return List[Int]()
    var plan = device_plan_current("MOJOLEARN_IFOREST_DEVICE_COUNT")
    if plan.count <= 1:
        return List[Int]()
    return plan.devices.copy()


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
            if family == MEMBER_FAMILY_CAUSAL and not x.supplied():
                # lane fix-convc: a causal learner's X NOT GIVEN (Python's X=None) is its member's to refuse in the old
                # door's words ("TLearner: X is required", causal/causal_member.mojo; IPWEstimator takes none when p
                # is given), never the empty-array words of a given X (archived test_parity_causal.py
                # test_learner_refusals_after_fit). Refusal path only: one compare inside the empty-X branch
                return
            admitted_rows_shape(x.rows if x.rows > 0 else 0, x.cols if x.cols > 0 else 0, est)
        return
    if (family == MEMBER_FAMILY_FORECAST or family == MEMBER_FAMILY_FORECAST_SEQ or family == MEMBER_FAMILY_SPLIT
            or family == MEMBER_FAMILY_COPULA):
        # a splitter reads X's row count only (lane N-SPLIT R1-1); a copula refuses an empty u / data in the door's words
        # (lane N-RAND R1-1, mcrisk/copula_admit.mojo); a forecaster's fit has no X
        return
    if family == MEMBER_FAMILY_HDBSCAN and operation != MEMBER_OP_FIT:
        return  # the member refuses empty points after its fitted checks, in the door's words (audit-p3-m-hdb B)
    if family == MEMBER_FAMILY_ENSEMBLE and kind == 14 and (x.rows <= 0 or x.cols <= 0):
        # RFE (both kinds; core/schema/ensemble_select.json): the door's admit_x shape check (core/admitted_f32_plan.mojo
        # :66-68), before cls_x2d's own words (audit-p3-e1d SHARED NEED 2, the empty words as the audit corrected them)
        var r = x.rows if x.rows > 0 else 0
        var c = x.cols if x.cols > 0 else 0
        admitted_empty_refuse("X", "(" + String(r) + ", " + String(c) + ")", r != 0)
    # the families' own rules (lane split-seams-b: moved unchanged to core/member_admit_<unit>.mojo, asked through
    # core/seam_admit.mojo): a Graph made by name (stats: cluster/graph_member.mojo, the door's graph admission
    # before FIT_X, audit-p3-n-graph SHARED NEED 2); NaiveBayes / Discriminant `xprep_classify_admit_x` (kernel); the
    # XDecomp kit kinds (decomposition; another XDecomp kind answers False: the generic test below); the scalers
    # (linear), Prep / Select (prepsel) the shape part of prep_host_admit_x; Mlp / Sequence / Cnn
    # `xseq_run_as_f32_check` (nnmodels)
    if ((family == MEMBER_FAMILY_GRAPH and kind >= 0) or family == MEMBER_FAMILY_NAIVE_BAYES
            or family == MEMBER_FAMILY_DISCRIMINANT or family == MEMBER_FAMILY_XDECOMP
            or family == MEMBER_FAMILY_SCALER or family == MEMBER_FAMILY_PREP or family == MEMBER_FAMILY_SELECT
            or family == MEMBER_FAMILY_MLP or family == MEMBER_FAMILY_SEQUENCE or family == MEMBER_FAMILY_CNN):
        if seam_admit_shape(family, kind, operation, x, est):
            return
    if x.rows <= 0 or x.cols <= 0:
        admitted_rows_shape(x.rows if x.rows > 0 else 0, x.cols if x.cols > 0 else 0, est)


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
        # (lane w1101) MISSING VALUES: the tree families take a NaN in X (a fit as a missing value where its kind does,
        # a prediction by the model's missing sides) and no infinity; LINEAR takes neither ((lane w1101b) the embedding
        # takes a NaN as its forest's layout does). The scan is
        # the one this branch made; the second test runs for an X that is not finite alone. (A caller that deferred X
        # to the member, `member_host_x_deferred`, makes no scan here: every fit, predict and score through the door.)
        var takes_nan = family != MEMBER_FAMILY_LINEAR
        if not x_deferred and x.dense_host(MEMBER_F32) and not host_all_finite_f32(
                _F32P(unsafe_from_address=x.data), x.rows * x.cols):
            if not takes_nan or host_any_inf_f32(_F32P(unsafe_from_address=x.data), x.rows * x.cols):
                raise Error(member_value_error_finite(est, "X"))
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
                # (lane w1101) a tree family's X with a NaN and no infinity is not refused before y: it is taken
                if not takes_nan or host_any_inf_f32(_F32P(unsafe_from_address=x.data), x.rows * x.cols):
                    raise Error(member_value_error_finite(est, "X"))
            raise Error(member_value_error_finite(est, "y"))
        if weights.given():
            member_host_admit_weights(family, kind, weights, x.rows)
        return
    # lane split-seams-b: every branch below that called family code moved unchanged into
    # core/member_admit_<unit>.mojo (asked through core/seam_admit.mojo); the tests that decided whether the old branch
    # did anything stay here, so a call the old code answered with nothing still makes no seam call
    if (family == MEMBER_FAMILY_LOGISTIC or family == MEMBER_FAMILY_XLINEAR or family == MEMBER_FAMILY_SGD
            or family == MEMBER_FAMILY_CD or family == MEMBER_FAMILY_LINEAR_SVM):
        seam_admit_value(family, kind, kind_mask, operation, x, y, weights, classes, est, x_deferred)  # linear
        return
    if family == MEMBER_FAMILY_KERNEL_SVM or family == MEMBER_FAMILY_KERNEL_RIDGE:
        # a KernelSvm query with X deferred (`member_host_x_deferred_kernel_svm`: the GPU entry tests X) has nothing
        # else here: its value part is X's host scan
        if not (family == MEMBER_FAMILY_KERNEL_SVM and operation != MEMBER_OP_FIT and x_deferred):
            seam_admit_value(family, kind, kind_mask, operation, x, y, weights, classes, est, x_deferred)  # kernel
        return
    if family == MEMBER_FAMILY_NAIVE_BAYES or family == MEMBER_FAMILY_DISCRIMINANT:
        seam_admit_value(family, kind, kind_mask, operation, x, y, weights, classes, est, x_deferred)  # kernel
        return
    if family == MEMBER_FAMILY_KERNEL_APPROX:
        # Nystroem / RBFSampler's ignored y at a fit given y (kernel unit, kernel_methods/member_admit_kernel.mojo; lane
        # w16-rest: the family map named the unit since lane w6-core but this chain never asked it, so a y of 2 rows
        # for 6 was admitted, parity_b_neighbors). A call without y pays these compares only
        if operation == MEMBER_OP_FIT and y.supplied():
            seam_admit_value(family, kind, kind_mask, operation, x, y, weights, classes, est, x_deferred)  # kernel
        return
    if family == MEMBER_FAMILY_DART or family == MEMBER_FAMILY_ISOLATION_FOREST:
        # IsolationForest with X deferred (`member_host_x_deferred`: a GPU image's device scan) has nothing else
        # here: trees_member_admit's IsolationForest part is X's host scan (lane afam2-c)
        if not (family == MEMBER_FAMILY_ISOLATION_FOREST and x_deferred):
            seam_admit_value(family, kind, kind_mask, operation, x, y, weights, classes, est, x_deferred)  # trees
        # lane doors-device (D9): the multi-device plan is served (core/member_host_door.mojo `_fit_steps` hands the
        # member `member_host_iforest_devices`); nothing is refused here any more
        return
    if family == MEMBER_FAMILY_PLS or family == MEMBER_FAMILY_XDECOMP or family == MEMBER_FAMILY_TSNE:
        # PLS; XDecomp (its non-kit kinds' X, then the ignored y's checks); Tsne's ignored y (decomposition)
        seam_admit_value(family, kind, kind_mask, operation, x, y, weights, classes, est, x_deferred)
        return
    if family == MEMBER_FAMILY_HDBSCAN:
        # the fit's finite X and its y, where the Python door makes them (cluster); nothing at another operation
        if operation == MEMBER_OP_FIT:
            seam_admit_value(family, kind, kind_mask, operation, x, y, weights, classes, est, x_deferred)
        return
    # (a selector over an estimator, RFE among them, tests X itself, by what its estimator takes: ensemble/ensemble_member.mojo
    # `_prove_nested_finite` at a fit, `_rfe_x_finite` at the caller's other calls)
    if family == MEMBER_FAMILY_XCLUSTER:
        if x.dense_host(MEMBER_F32):
            seam_admit_value(family, kind, kind_mask, operation, x, y, weights, classes, est, x_deferred)  # cluster
        return
    if family == MEMBER_FAMILY_SCALER or family == MEMBER_FAMILY_PREP or family == MEMBER_FAMILY_SELECT:
        # the y and finite parts of the X admission (its shape part ran in member_host_admit_shape, the same body):
        # the scalers (linear), Prep / Select (prepsel)
        seam_admit_value(family, kind, kind_mask, operation, x, y, weights, classes, est, x_deferred)
        return
    if family == MEMBER_FAMILY_NEIGHBORS:
        # y's rows and a regressor's finite y at a fit with y (cluster)
        if operation == MEMBER_OP_FIT and y.given():
            seam_admit_value(family, kind, kind_mask, operation, x, y, weights, classes, est, x_deferred)
        return
    if family == MEMBER_FAMILY_XNEIGHBORS and kind == XNEIGHBORS_HOST_KIND_PCS:
        # PolynomialCountSketch's X, finite at fit, fit_transform and transform (cluster); every other XNEIGHBORS kind
        # pays one compare
        if operation == MEMBER_OP_FIT or operation == MEMBER_OP_TRANSFORM:
            seam_admit_value(family, kind, kind_mask, operation, x, y, weights, classes, est, x_deferred)
        return
    if family == MEMBER_FAMILY_XNEIGHBORS and kind == XNEIGHBORS_HOST_KIND_OCSVM:
        # OneClassSVM's X, finite at fit, fit_predict and every query (lane deleted-doors-audit: the old door's
        # lifecycle scan, bindings/svc_native_pack.mojo:52-60 `scan=True` read by family_public_lifecycle_pyapi_door
        # .mojo:138 admit_x(finite=spec.scan); no successor scanned it): one parallel host scan per public call
        seam_admit_value(family, kind, kind_mask, operation, x, y, weights, classes, est, x_deferred)  # cluster
        return


def member_host_admit_settings(family: Int, kind: Int, operation: Int, x: MemberMatrix, est: String,
                               settings: List[Float64], precomputed: Bool, mode: Int, fitted_n: Int) raises:
    """The admission rows that read a SETTING of the state (spec C30): Decomposition's PCA whiten (NEW word 5) and
    solver (word 4) with the route's mode; Spectral's precomputed affinity (a square matrix) and OneClassSVM's
    precomputed kernel (XNeighbors kind 2); Cholesky's solve against the fitted n. `settings`: the NEW words the
    construction packed (empty: not made by name, the rows that need them are skipped); `precomputed`: the
    estimator's affinity / metric / kernel is 'precomputed'; `fitted_n` Cholesky's SCALARS[0] (-1 at a fit). After
    `member_host_admit`, once per public call."""
    # lane split-seams-b: the rows moved unchanged to core/member_admit_{decomposition,cluster}.mojo (core/seam_admit.mojo);
    # the tests that decided whether a row ran stay here
    if family == MEMBER_FAMILY_DECOMPOSITION or family == MEMBER_FAMILY_CHOLESKY:
        seam_admit_settings(family, kind, operation, x, est, settings, precomputed, mode, fitted_n)  # decomposition
        return
    if family == MEMBER_FAMILY_SPECTRAL:
        if precomputed and (operation == MEMBER_OP_FIT or operation == MEMBER_OP_TRANSFORM):
            seam_admit_settings(family, kind, operation, x, est, settings, precomputed, mode, fitted_n)  # cluster
        return
    if family == MEMBER_FAMILY_XNEIGHBORS:
        if kind == XNEIGHBORS_HOST_KIND_OCSVM:
            seam_admit_settings(family, kind, operation, x, est, settings, precomputed, mode, fitted_n)  # cluster
        return


def member_host_admit_after_xy(family: Int, kind: Int, kind_mask: Int, operation: Int, x: MemberMatrix,
                               y: MemberMatrix, est: String, settings: List[Float64]) raises:
    """The admission rows a door makes AFTER its fit_xy parameter reads (spec C30 "after FIT_XY"): the forest
    families' deviance targets (`trees_member_admit_targets`, reading the criterion from the NEW words), HDBSCAN's
    row floor, Prep / Select's data checks (`prep_host_admit_data`; also before a TRANSFORM, from
    `member_host_apply`)."""
    # lane split-seams-b: the rows moved unchanged to core/member_admit_<unit>.mojo (core/seam_admit.mojo); the tests
    # that decided whether a row ran stay here
    if family == MEMBER_FAMILY_FOREST or family == MEMBER_FAMILY_TREE or family == MEMBER_FAMILY_EXTRA_TREES:
        if operation == MEMBER_OP_FIT and len(settings) > 0:
            seam_admit_after_xy(family, kind, kind_mask, operation, x, y, est, settings)  # trees: deviance targets
        return
    if family == MEMBER_FAMILY_HDBSCAN or family == MEMBER_FAMILY_TSNE:
        # HDBSCAN's row floor (cluster); Tsne's sample floor after FIT_XY (decomposition, afam1-e2 A12)
        if operation == MEMBER_OP_FIT:
            seam_admit_after_xy(family, kind, kind_mask, operation, x, y, est, settings)
        return
    if family == MEMBER_FAMILY_PREP or family == MEMBER_FAMILY_SELECT:
        seam_admit_after_xy(family, kind, kind_mask, operation, x, y, est, settings)  # prepsel: the data checks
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
    # lane split-seams-b: the families' rows moved unchanged to core/member_admit_<unit>.mojo (core/seam_admit.mojo):
    # Tree / ExtraTrees (trees), the linear-model families (linear), KernelSvm / KernelRidge and NaiveBayes (kernel),
    # OneClassSVM (cluster)
    if (family == MEMBER_FAMILY_TREE or family == MEMBER_FAMILY_EXTRA_TREES
            or family == MEMBER_FAMILY_LOGISTIC or family == MEMBER_FAMILY_XLINEAR or family == MEMBER_FAMILY_SGD
            or family == MEMBER_FAMILY_CD or family == MEMBER_FAMILY_LINEAR_SVM
            or family == MEMBER_FAMILY_KERNEL_SVM or family == MEMBER_FAMILY_KERNEL_RIDGE
            or family == MEMBER_FAMILY_NAIVE_BAYES
            or (family == MEMBER_FAMILY_XNEIGHBORS and kind == XNEIGHBORS_HOST_KIND_OCSVM)):
        seam_admit_weights(family, kind, weights, rows)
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
        # `decomp_families_host_shape` (the decomposition unit's: core/seam_admit.mojo, lane split-seams-b)
        var three = seam_host_shape(plan, state, kind)
        for k in range(len(three)):  # small-loop(the three fitted-shape entries)
            if k < 3:
                shape[k] = three[k]
        return shape^
    if family == MEMBER_FAMILY_PREP or family == MEMBER_FAMILY_SELECT:
        var p = member_block_view(plan, state, MEMBER_BLOCK_SCALARS)
        shape[0] = Int(_F64P(unsafe_from_address=p.data)[unsafe_offset=0])
        shape[1] = shape[0]
        return shape^
    if fam2g_host_shape_serves(family):
        # Mlp, Sequence, Cnn, Forecast, ForecastSeq (lane fam2-g's reading, wired by lane PASS2-WIRE; the nnmodels
        # unit's: core/seam_admit.mojo, lane split-seams-b)
        return seam_host_shape(plan, state, kind)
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
        var s = member_block_view(plan, state, MEMBER_BLOCK_SCALARS)
        shape[0] = Int(_F64P(unsafe_from_address=s.data)[unsafe_offset=0])
        shape[1] = shape[0]
    elif family == MEMBER_FAMILY_KMEANS:
        var c = member_block_view(plan, state, MEMBER_BLOCK_FAMILY)
        shape[0] = c.cols
        shape[1] = 1
    elif family == MEMBER_FAMILY_LINEAR:
        var c = member_block_view(plan, state, MEMBER_BLOCK_COEF)
        shape[0] = c.cols
        shape[1] = c.rows
    elif family == MEMBER_FAMILY_LOGISTIC:
        # audit fix-trees-meta I (smoke 193a89cbe1 identity.public-scorer-factories.accuracy_count: "no fitted-shape
        # reading for the Logistic member family"): a META's own nested LogisticRegression (made from its plan, no
        # record) answers from its SCALARS [n_iter, objective, retcode, features, classes] (glm/logistic_member.mojo)
        var s = member_block_view(plan, state, MEMBER_BLOCK_SCALARS)
        var words = _F64P(unsafe_from_address=s.data)
        shape[0] = Int(words[unsafe_offset=3])
        shape[1] = 1
        shape[2] = Int(words[unsafe_offset=4]) if (kind_mask & MEMBER_CAN_CLASSIFIER) != 0 else 0
    elif family == MEMBER_FAMILY_FOREST or family == MEMBER_FAMILY_TREE or family == MEMBER_FAMILY_EXTRA_TREES:
        # (audit fix-trees-meta I, smoke 193a89cbe1 identity.trees-oob-cv-link.bagging_oob: "no fitted-shape reading for
        # the Tree member family") the three tree families share one member body and its SCALARS layout
        # (ensemble/forest_member_run.mojo `fm_member`): a META's nested tree, made from its plan, answers from them
        var s = member_block_view(plan, state, MEMBER_BLOCK_SCALARS)
        var words = _F64P(unsafe_from_address=s.data)
        shape[0] = Int(words[unsafe_offset=0])
        shape[1] = Int(words[unsafe_offset=3])
        shape[2] = Int(words[unsafe_offset=4]) if (kind_mask & MEMBER_CAN_CLASSIFIER) != 0 else 0
    elif family == MEMBER_FAMILY_XLINEAR:
        # lane fix-verify (round 1: identity.nested-meta.voting-ridge- / multioutput- / rfe-class-weight-dict refused
        # "no fitted-shape reading for the XLinear member family"): a META's own nested RidgeClassifier /
        # LogisticRegressionCV / XLinear regressor (made from its plan, no record) answers from its COEF block, T x
        # features (x_linear/xlinear_member.mojo: a classifier's T is 1 for two classes, else the class count; a
        # regressor's T its targets), as the Logistic and tree families above answer from theirs. One export view
        var c = member_block_view(plan, state, MEMBER_BLOCK_COEF)
        shape[0] = c.cols
        if (kind_mask & MEMBER_CAN_CLASSIFIER) != 0:
            shape[1] = 1
            shape[2] = 2 if c.rows <= 1 else c.rows
        else:
            shape[1] = c.rows
    elif family == MEMBER_FAMILY_XNEIGHBORS and (kind == XNEIGHBORS_HOST_KIND_LABEL_PROPAGATION
                                                 or kind == XNEIGHBORS_HOST_KIND_LABEL_SPREADING):
        # w49-native (job 0104 parity_a members row 13: "no fitted-shape reading for the XNeighbors member family"):
        # an IterativeImputer's own nested LabelPropagation / LabelSpreading step (made from its plan, no record, so no
        # kept shape) answers classes_ from its blocks, as the Logistic, tree and XLinear families above: the label
        # distributions (rows x classes) and SCALARS [n_iter, features]. Two export views, no copy
        var dist = member_block_view(plan, state, MEMBER_BLOCK_FAMILY + XNEIGHBORS_HOST_LP_DISTRIBUTIONS)
        var s = member_block_view(plan, state, MEMBER_BLOCK_FAMILY + XNEIGHBORS_HOST_LP_SCALARS)
        shape[0] = Int(_F64P(unsafe_from_address=s.data)[unsafe_offset=1])
        shape[1] = 1
        shape[2] = dist.cols
        shape[3] = dist.rows
    elif family == MEMBER_FAMILY_XNEIGHBORS and kind == XNEIGHBORS_HOST_KIND_NEAREST_CENTROID:
        # w49-native: a nested NearestCentroid the same way, from its centroids (classes x features). One export view
        var c = member_block_view(plan, state, MEMBER_BLOCK_FAMILY + XNEIGHBORS_HOST_NC_CENTROIDS)
        shape[0] = c.cols
        shape[1] = 1
        shape[2] = c.rows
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

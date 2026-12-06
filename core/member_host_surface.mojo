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
                         the member or its device entry tests X, the refusal mapped to the same words).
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
    MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA, MEMBER_OP_SCORE, MEMBER_X_UNTESTED,
)
from core.member_families import (
    MEMBER_FAMILY_SCALER, MEMBER_FAMILY_KMEANS, MEMBER_FAMILY_LINEAR, MEMBER_FAMILY_FOREST, member_family_name,
)
from core.forest_member_run import FM_HEAD
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_COLUMN_HOST
from core.admitted_refusals import admitted_entry_nonfinite
from core.forest_calls import xf_caps
from core.forest_fit_request import XF_CAP_DEVICE_SCAN
from core.forest_predict_run import forest_route, FOREST_ROUTE_RESIDENT

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]

#: RandomForest's RF parameter slots (bindings/trees_public_forest_door.mojo `_rf_config`, without
#: min_weight_fraction_leaf, which is appended only when it is not 0).
comptime MEMBER_HOST_FOREST_SLOTS = 16
#: `max_depth=None` (bindings/trees_public_forest_door.mojo `_INT32_MAX`).
comptime MEMBER_HOST_DEPTH_UNLIMITED = 2147483647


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
    Cost: a compile-time False on the CPU column; on a GPU column one capability word of the forest entry (the
    door's same read) per public call, in place of an O(rows x cols) host pass."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return False
    if plan.family == MEMBER_FAMILY_LINEAR:
        return operation == MEMBER_OP_FIT or operation == MEMBER_OP_PREDICT
    if plan.family == MEMBER_FAMILY_FOREST:
        var caps = xf_caps(plan.route.entry)
        if operation == MEMBER_OP_FIT:
            return (caps & XF_CAP_DEVICE_SCAN) != 0
        if operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_PREDICT_PROBA or operation == MEMBER_OP_SCORE:
            # resident whichever engine the state holds (the sequential engine is resident only on an image
            # with the ordered snapshot; parallel groves always)
            return forest_route(False, caps) == FOREST_ROUTE_RESIDENT
    return False


def member_host_x_flags(family: Int, deferred: Bool) -> Int:
    """The call flags that hand X's finite test to the member (`member_host_x_deferred`): MEMBER_X_UNTESTED for the
    linear member, which runs the door's rule under it; nothing for the forest, whose fit and resident walk test X
    themselves."""
    if deferred and family == MEMBER_FAMILY_LINEAR:
        return MEMBER_X_UNTESTED
    return 0


def member_host_entry_refuse(error: Error, est: String) raises:
    """A deferred finite test's refusal in the door's words (failure path only): an entry's or the member's own
    "X contains NaN or infinity" (or y's) becomes `admitted_finite_wording`, exactly as the Python door maps it
    (bindings/admitted_input_run.mojo `admitted_finite_entry_refuse`). Returns for any other error: the caller
    re-raises it."""
    var text = String(error)
    if admitted_entry_nonfinite(text, "X"):
        raise Error(admitted_finite_wording(est, "X"))
    if admitted_entry_nonfinite(text, "y"):
        raise Error(admitted_finite_wording(est, "y"))


def member_host_admit(family: Int, kind_mask: Int, operation: Int, x: MemberMatrix, y: MemberMatrix,
                      weights: MemberMatrix, classes: Int, est: String, x_deferred: Bool) raises:
    """Refuse, in the Python doors' words, what those doors refuse before the member call (module note).
    `x`, `y`, `weights` are the call's host views (rows 0: not given); `operation` the member operation
    (FIT reads y and the weights). A view of a dtype the member does not take is left to the member's own
    refusal. `x_deferred` (`member_host_x_deferred`): X's finite test is the member's or its device entry's on this
    GPU column, so the host does not scan X here (only on a non-finite y's refusal path, where scikit-learn refuses
    X first, as the Python door does)."""
    if x.rows <= 0 or x.cols <= 0:
        admitted_rows_shape(x.rows if x.rows > 0 else 0, x.cols if x.cols > 0 else 0, est)
    if family != MEMBER_FAMILY_LINEAR and family != MEMBER_FAMILY_FOREST:
        return
    if not x_deferred and x.dense_host(MEMBER_F32) and not host_all_finite_f32(
            _F32P(unsafe_from_address=x.data), x.rows * x.cols):
        raise Error(admitted_finite_wording(est, "X"))
    if operation != MEMBER_OP_FIT:
        return
    var classifier = family == MEMBER_FAMILY_FOREST and (kind_mask & MEMBER_CAN_CLASSIFIER) != 0
    if classifier:
        if y.dense_host(MEMBER_I32) and classes > 0 and not admitted_codes_in_range(y.data, y.rows * y.cols, 0, classes):
            raise Error("ValueError: y holds a class code outside 0 .. " + String(classes - 1)
                + " (the C API takes the labels encoded as codes; " + est + ")")
    elif y.dense_host(MEMBER_F32) and not host_all_finite_f32(_F32P(unsafe_from_address=y.data), y.rows * y.cols):
        # scikit-learn refuses a non-finite X before a non-finite y: X's scan was deferred, so on this refusal path
        # only it is scanned first (bindings/member_linear_boundary_door.mojo, the same rule)
        if x_deferred and x.dense_host(MEMBER_F32) and not host_all_finite_f32(
                _F32P(unsafe_from_address=x.data), x.rows * x.cols):
            raise Error(admitted_finite_wording(est, "X"))
        raise Error(admitted_finite_wording(est, "y"))
    member_host_admit_weights(family, weights)


def member_host_admit_weights(family: Int, weights: MemberMatrix) raises:
    """The sample weights' part of `member_host_admit` (a fit admits them after X and y, as the doors do; the
    staged fit, core/member_host_door.mojo `member_host_fit_named`, runs a parameter stage in between)."""
    if family != MEMBER_FAMILY_LINEAR and family != MEMBER_FAMILY_FOREST:
        return
    if weights.dense_host(MEMBER_F32):
        var words = _F32P(unsafe_from_address=weights.data)
        if not host_all_finite_f32(words, weights.rows):
            raise Error("Input sample_weight contains NaN or infinity.")
        if family == MEMBER_FAMILY_FOREST and family_min_f32(words, weights.rows) < 0:
            raise Error("Negative values in data passed to `sample_weight`")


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


def member_host_shape(plan: MemberPlan, state: Int, kind_mask: Int) raises -> List[Int]:
    """[features, outputs, classes] of a FITTED state (an unfitted one is refused by its export, in the
    member's words): read from the blocks the family documents (one or two exports, no copy):
    SCALER SCALARS[0] features, outputs = features; KMEANS the centers (n_clusters x features), outputs 1;
    LINEAR the COEF block (targets x features); FOREST SCALARS [features, trees, nodes, outputs, classes]."""
    var shape = List[Int](length=3, fill=0)
    var family = plan.family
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
            + member_family_name(family) + " member family")
    return shape^

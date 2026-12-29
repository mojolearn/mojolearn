# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE RANDOMFOREST GPU IMAGE'S FOREST ENTRY, PYTHON-FREE (lane CAPI-DEVICES, 2026-12-06): `RfGpuForest` (the
ForestImage of core/forest_entry.mojo) and the native bodies it dispatches to, moved here VERBATIM from the binding
(bindings/_mojolearn_rf.mojo at 5b39f1db54) so that the C library's GPU column (core/member_route_resolve.mojo, built
by tools/ops/capi_build.sh with no bindings/ and no Python) runs the SAME forest entry as the Python GPU image.

ONE BODY, TWO ENTRIES (the host image's pattern, ensemble/mojolearn_rf_host_run.mojo `rf_host_forest_entry_native`):
  * `rf_gpu_forest_entry_native` (here): the dispatch, bare, for a caller holding no GIL and no Python (the C
    library, a Mojo check);
  * `rf_gpu_forest_entry_v1` (bindings/_mojolearn_rf.mojo, published by the image): the same dispatch, with the GIL
    released around every operation whose body released it before (ensemble/forest_entry.mojo
    `forest_gpu_entry_releases`: the fits, the DART member fit, the rows fit, the data sessions; never a predict: the door decides its GIL).
The only change to the moved bodies: `_rf_classifier_fit`, `_rf_regressor_fit` and `_rf_regressor_fit_dart` no
longer release the GIL around their forest build when `params.gil_free` is False (a Python-free module cannot); the
binding's entry and its Python wrappers release around the whole call instead. Kernels, fold orders, the forest
build and every word are unchanged: no bit moves.

SERIAL BY NATURE at this level: one forest operation per call; the forest build and the predict are parallel inside
(ensemble/randomforest.mojo, the device kernels).
"""
from core.hostptr import list_f32
from ensemble.ada_rounds import AdaState
from xtrees.dart_device import DART_SESSIONS
from ensemble.nan_refusal import RF_NONFINITE_REFUSAL
from ensemble.device_finite import FOREST_DEVICE_FINITE
from ensemble.forest_inference_run import (
    forest_prepare_gpu_native, forest_predict_resident_into_gpu_native,
    forest_predict_resident_labels_gpu_native, forest_gpu_resident_caps,
    forest_resident_rows_native,
)
from ensemble.forest_fit_request import (
    ForestFitArgs,
    fit_loop_put,
    XF_CAP_DEVICE_SCAN,
    XF_CAP_DART,
    XF_CAP_SESSION,
    XF_CAP_ADA,
    XF_CAP_DEV_ROWS,
)
from ensemble.forest_store_transport import forest_store_words, forest_store_admit
from ensemble.mojolearn_rf_run import RF_STORE, rf_store_ctx
from core.transport_abi import XP_DEV_PUT, XP_DEV_FREE, XP_DEV_TAKE_ROWS, XP_DEV_LIVE
from ensemble.forest_entry import ForestImage, forest_entry_dispatch
# (lane w1048) criterion='absolute_error': a regressor fit asking it is the absolute-error grower's (`RfGpuForest.fit`)
from ensemble.forest_absolute_export import forest_absolute_asked
from ensemble.forest_absolute_rf_device import forest_absolute_rf_device
from core.native_descriptor_call import native_descriptor_report
from core.native_descriptor_abi import NativeDescriptorError
from ensemble.forest_inference_model import (
    resident_release,
    resident_stage_input,
    resident_unstage_input,
)
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST
from ensemble.instruments import StageTimes
from ensemble.randomforest import RandomForestMetaData, ForestPrep
from ensemble.mojolearn_rf_multi_run import rf_multi_classifier_fit_forest, rf_multi_regressor_fit_forest
from ensemble.mojolearn_rf_run import (
    DT,
    CLT,
    RLT,
    N_RF_FIT_PARAMS,
    _f32_ptr,
    _i32_ptr,
    _cls_criteria,
    _reg_criteria,
    _check_criterion,
    _rf_params_len_ok,
    _rf_min_weight_fraction,
    _rf_fold_min_weight_count,
    _rf_params_from,
    RFExportTrees,
    RF_EXPORTS,
    _retain_rf_handle,
    _rf_export_into_native,
    RfDataSession,
    rf_session_keep,
    rf_session_lease,
    rf_session_set_ada,
    rf_session_rows,
    _session_shape_check,
    _rf_session_restore_prep,
    _u64_ptr,
    _f64_ptr,
    _ada_state_of,
    _rf_predict_native,
    _rf_weighted_session_fit,
    _rf_ada_classifier_round,
    _rf_classifier_fit_forest,
    _rf_regressor_fit_forest,
    _rf_keep_forest,
    _rf_dart_member_forest,
    _rf_session_rows_forest,
    _rf_data_session_stage,
    _rf_ada_open_stage,
    _rf_ada_regressor_round,
    _rf_data_session_close,
)


def _rf_classifier_fit[ROWMAJOR: Bool = False, ROWS: Bool = False](params: ForestFitArgs) raises -> Int:
    """Fit the cuML-implementation RandomForest classifier. `x` is COLUMN-major
    float32 (n_rows * n_cols, the layout `fit_forest`'s default expects);
    `y` is int32 class CODES in [0, n_classes). See `N_RF_FIT_PARAMS`.
    `criterion` is GINI (0) or ENTROPY (1); anything else is refused by
    name (DEVIATION 407). Returns the export handle (lane calltable-forest:
    every fit is kept in RF_EXPORTS; the diagnostic lists are read from the
    kept fit, `_rf_handle_py`). Runs bare: a caller holding the GIL releases
    it around this call (module note)."""
    var bt = StageTimes()
    var t_bind = bt.start()
    var forest: RandomForestMetaData[DT, CLT]
    # THE OUTPUTS WORD (lane trees-multioutput, XF_W_OUTPUTS): read ONCE per fit; a multi-output classifier fit
    # (2 or more label outputs) builds over the multi-output objective (ensemble/mojolearn_rf_multi_run.mojo). A
    # single-output fit pays this one compare and runs the body it ran before.
    if params.outputs > 1:
        comptime if ROWS:
            raise Error("rf_classifier_fit: a multi-output fit takes its rows from the host")
        else:
            forest = rf_multi_classifier_fit_forest[ROWMAJOR](params, bt)
    else:
        forest = _rf_classifier_fit_forest[ROWMAJOR, ROWS](params, bt)
    # The fit loop words the door asked for (XF_W_LOOP; lane alm-forest):
    # `fit_forest_prepared`'s tree loop, read once after the fit.
    fit_loop_put(params.loop, forest.fit_loop)
    return _rf_keep_forest(forest, bt, t_bind)


def _rf_fit_native[CLASSIFIER: Bool, ROWMAJOR: Bool](args: ForestFitArgs) raises -> Int:
    """One fit (the forest entry's XF_FIT): the export handle."""
    comptime if CLASSIFIER:
        return _rf_classifier_fit[ROWMAJOR](args)
    else:
        return _rf_regressor_fit[ROWMAJOR](args)


def _rf_session_open_native(x_address: Int, n_rows: Int, n_cols: Int, row_major: Bool,
                            share_tables: Bool) raises -> Int:
    """XF_SESSION_OPEN: stage X on the device for the member fits of one
    ensemble. `x` is float32, ROW-major when `row_major` and COLUMN-major
    otherwise, borrowed through this call only. Returns the session handle."""
    if n_rows <= 0 or n_cols <= 0:
        raise Error("rf_data_session_open: invalid shape")
    comptime if GLOBAL_NUMERIC_MODE == 1:
        if share_tables:
            raise Error(
                "rf_data_session_open: shared quantile tables are a FAST"
                " option; an IDENTICAL member draws its own sample"
            )
    var xp = _f32_ptr(x_address)
    var made = List[RfDataSession]()
    # THE GIL (lane mf-ada2): every data session operation runs with no GIL
    # (`rf_gpu_forest_entry_v1` releases around a door's call; a typed RUN
    # holds none) and the registry has its own lock (ensemble/mojolearn_rf_run.mojo).
    var bad = _rf_data_session_stage(xp, n_rows, n_cols, row_major, share_tables, made)
    if bad:
        raise Error("rf_data_session_open: " + RF_NONFINITE_REFUSAL)
    return rf_session_keep(made.pop())


def _rf_regressor_fit_dart(params: ForestFitArgs) raises -> Int:
    """cpu4-forest: a DART round's member fit for class `cls` on the DART
    session's device buffers (`x_trees_dart_open`'s X and the `target`
    plane `x_trees_dart_step` wrote), on the DART context, so the K
    n-sized targets never cross to the host. `rows_addr` (int32,
    `params[0]` bag rows, repeats allowed) and `cols_addr` (int32,
    `params[1]` sampled columns) are 0 when the round has none; X is laid
    out column-major at them and the target gathered at the rows on the
    device (`ensemble/dart_member.mojo`). Same params, checks and export
    descriptor as `rf_regressor_fit_session_rows_export`. Runs bare (module
    note)."""
    if not _rf_params_len_ok(params):
        raise Error(
            "rf_regressor_fit_dart: params must hold "
            + String(N_RF_FIT_PARAMS)
            + " values, got "
            + String(len(params))
        )
    if params.i(2) != 0:
        raise Error("rf_regressor_fit_dart: n_classes (slot 2) must be 0")
    var n_rows = params.i(0)
    var n_cols = params.i(1)
    var crit = params.criterion
    _check_criterion("rf_regressor_fit_dart", crit, _reg_criteria())
    var rf_params = _rf_params_from(params, crit)
    _rf_fold_min_weight_count(rf_params, _rf_min_weight_fraction(params), n_rows)
    var hid = params.session
    var c = params.cls
    var rows_a = params.x
    var cols_a = params.y
    # The session is held for this member fit by its own reference (the
    # registry's lock word covers the lookup only; lane fx-gil).
    var dsess = DART_SESSIONS.lease(hid)
    var n = dsess[].n
    var d = dsess[].d
    var k = dsess[].k
    if c < 0 or c >= k:
        raise Error("rf_regressor_fit_dart: class out of range")
    if n_rows <= 0 or n_cols <= 0:
        raise Error("rf_regressor_fit_dart: invalid shape")
    if (rows_a == 0 and n_rows != n) or (cols_a == 0 and n_cols != d):
        raise Error(
            "rf_regressor_fit_dart: params name a shape the DART session"
            " does not hold"
        )
    if cols_a != 0 and n_cols > d:
        raise Error("rf_regressor_fit_dart: more columns than X holds")

    # Hazard B: the DART session registry is a process-global List that
    # another thread may append to (reallocating it) or pop from while this
    # member fit runs. Take the session's buffer HANDLES (reference counted;
    # the device memory is shared) and never index the registry during the fit.
    var dart_x = dsess[].x.copy()
    var dart_target = dsess[].target.copy()
    var forest = _rf_dart_member_forest(
        dart_x, dart_target, rows_a, cols_a, n_rows, n_cols, n, d, c, rf_params,
    )
    var export_trees = forest.trees^
    forest.trees = RFExportTrees()
    return _retain_rf_handle(export_trees^, forest.notices)


def _rf_fit_session_rows_native(params: ForestFitArgs) raises -> Int:
    """XF_FIT_SESSION, regressor: `rf_regressor_fit_export` on the rows
    `params.x` (int32 row ids of the session's X, `params[0]` of them,
    repeats allowed) with `params.y` their labels in that order: the member
    fit of a resampling ensemble (AdaBoost.R2). The rows are gathered ON THE
    DEVICE from the staged X into a fresh column-major matrix, the bytes a
    host gather of the same rows stages, and the fit is `fit_forest` on it
    with its own quantile table. Returns the export handle."""
    if not _rf_params_len_ok(params):
        raise Error(
            "rf_regressor_fit_session_rows: params must hold "
            + String(N_RF_FIT_PARAMS)
            + " values, got "
            + String(len(params))
        )
    if params.i(2) != 0:
        raise Error("rf_regressor_fit_session_rows: n_classes (slot 2) must be 0")
    var n_rows = params.i(0)
    var n_cols = params.i(1)
    if n_rows <= 0:
        raise Error("rf_regressor_fit_session_rows: no rows")
    var rp = _i32_ptr(params.x)
    var yp = _f32_ptr(params.y)
    var crit = params.criterion
    _check_criterion("rf_regressor_fit_session_rows", crit, _reg_criteria())
    var rf_params = _rf_params_from(params, crit)
    _rf_fold_min_weight_count(rf_params, _rf_min_weight_fraction(params), n_rows)
    # Hazard B: the session's X handle is taken under the registry's lock
    # (`rf_session_lease`); the registry is not indexed during the fit.
    var lease = rf_session_lease(params.session, False)
    var src_rows = lease.n_rows
    if lease.n_cols != n_cols:
        raise Error("rf_regressor_fit_session_rows: the session holds another column count")
    var forest = _rf_session_rows_forest(
        lease.dx, rp, yp, n_rows, n_cols, src_rows, rf_params,
    )
    _ = lease^  # the fit above read the session's X through its handle
    var export_trees = forest.trees^
    forest.trees = RFExportTrees()
    return _retain_rf_handle(export_trees^, forest.notices)


def _rf_fit_weighted_session_native(params: ForestFitArgs) raises -> Int:
    """XF_FIT_SESSION, classifier: the weighted classifier fit on a data
    session's X (its COLUMN-major stage): same params and weight checks as
    the weighted XF_FIT. Returns the export handle."""
    if not _rf_params_len_ok(params):
        raise Error(
            "rf_classifier_fit_weighted_session: params must hold "
            + String(N_RF_FIT_PARAMS)
            + " values (17 with min_weight_fraction_leaf, 18 with max_leaf_nodes), got "
            + String(len(params))
        )
    var n_rows = params.i(0)
    var n_cols = params.i(1)
    var n_classes = params.i(2)
    if n_classes < 2:
        raise Error("rf_classifier_fit_weighted_session: n_classes must be >= 2")
    var yp = _i32_ptr(params.y)
    var crit = params.criterion
    _check_criterion("rf_classifier_fit_weighted_session", crit, _cls_criteria())
    var rf_params = _rf_params_from(params, crit)
    var mw_frac = _rf_min_weight_fraction(params)
    var weights_address = params.weights
    if weights_address == 0:
        raise Error("weighted RF requires a nonzero Float32 weight pointer")

    # cpu3-bindings: one memcpy; the refusals, all-ones test and total run
    # on the device after the upload (`core/weight_scan_device`).
    var weights = list_f32(_f32_ptr(weights_address), n_rows)
    var weight_total = Float64(0)

    var session_id = params.session
    # Hazard B: the session's X handle, scalars and prepared tables are taken
    # under the registry's lock (`rf_session_lease`); the registry is not
    # indexed during the fit (another thread may open or close a session
    # meanwhile). The swapped-out prep goes back on the error path too.
    var lease = rf_session_lease(session_id, True)
    var prep = List[ForestPrep]()
    swap(prep, lease.prep)
    try:
        _session_shape_check(
            "rf_classifier_fit_weighted_session", lease.n_rows, lease.n_cols, n_rows, n_cols,
        )
    except error:
        _rf_session_restore_prep(session_id, prep)
        raise error^
    var forest: RandomForestMetaData[DT, CLT]
    try:
        forest = _rf_weighted_session_fit(
            lease.dx, yp, weights^, n_rows, n_cols, n_classes, rf_params^,
            mw_frac, prep, lease.share_tables, lease.host_x, weight_total,
        )
    except error:
        _rf_session_restore_prep(session_id, prep)
        raise error^
    _rf_session_restore_prep(session_id, prep)
    _ = lease^  # the fit above read the session's X through its handle
    var export_trees = forest.trees^
    forest.trees = RFExportTrees()
    return _retain_rf_handle(export_trees^, forest.notices)


# ------------------------------------------------------------ AdaBoost --
# Lane n5-prophet-adaboost-loops (2026-11-09; plan
# plan EXECUTOR_CONSOLIDATION_AND_CLEANUP (git history) section 4, row "AdaBoost").
# The ensemble's boosting state stays on the device for the whole fit
# (ensemble/ada_rounds.mojo): one call per round fits the member on the
# session's X from the resident weights, predicts the training X on the
# device and runs the SAMME / R2 step there.


def _rf_ada_open_native(session_id: Int, wa: Int, ya: Int, ca: Int, n: Int, k: Int) raises:
    """XF_ADA_OPEN: keep an AdaBoost fit's state on a data session's device:
    `w` (float64, the normalized starting weights), `y` (int32 class codes
    when k >= 2; float32 targets when k = 0), `cw` (float32 class_weight row
    weights, or 0 for none). n must be the session's row count. Every array
    is borrowed through this call only. Replaces an earlier state of the
    session."""
    if k == 1 or k < 0:
        raise Error("rf_ada_open: k must be 0 (regressor) or >= 2")
    var wp = _u64_ptr(wa)
    if ya == 0:
        raise Error("rf_ada_open: null label buffer address")
    if ca != 0 and k == 0:
        raise Error("rf_ada_open: class weights belong to a classifier")
    if rf_session_rows(session_id) != n or n <= 0:
        raise Error("rf_ada_open: n must be the session's row count")
    var made = List[AdaState]()
    _rf_ada_open_stage(wp, ya, ca, n, k, made)
    # under the registry's lock; a session closed meanwhile refuses
    rf_session_set_ada(session_id, n, made)


def _rf_ada_classifier_round_native(params: ForestFitArgs) raises -> Int:
    """XF_FIT_ADA_ROUND, classifier: one AdaBoostClassifier (SAMME) round on
    a data session holding the fit's state (XF_ADA_OPEN): the member's
    weights from the resident boosting weights, the weighted member fit on
    the session's X (same params and checks as the weighted session fit),
    its predictions of the training X and the SAMME step, all on the device.
    `params.rate` is the learning rate, `params.last` the last round;
    `params.stats` (float64, 4) gets [status, alpha, error, total]. The
    weights are rescaled by the total in place when the round moved them and
    the total is positive (the next round's start). Returns the member's
    export handle."""
    if not _rf_params_len_ok(params):
        raise Error(
            "rf_classifier_fit_ada_round: params must hold "
            + String(N_RF_FIT_PARAMS)
            + " values, got "
            + String(len(params))
        )
    var n_rows = params.i(0)
    var n_cols = params.i(1)
    var n_classes = params.i(2)
    if n_classes < 2:
        raise Error("rf_classifier_fit_ada_round: n_classes must be >= 2")
    var crit = params.criterion
    _check_criterion("rf_classifier_fit_ada_round", crit, _cls_criteria())
    var rf_params = _rf_params_from(params, crit)
    var mw_frac = _rf_min_weight_fraction(params)
    var lr = params.rate
    var last = params.last != 0
    var stats = _f64_ptr(params.stats)
    var session_id = params.session
    # Hazard B: the session's X handle, scalars and prepared tables taken
    # under the registry's lock; the prep goes back on every path.
    var lease = rf_session_lease(session_id, True)
    var prep = List[ForestPrep]()
    swap(prep, lease.prep)
    var state: AdaState
    try:
        _session_shape_check(
            "rf_classifier_fit_ada_round", lease.n_rows, lease.n_cols, n_rows, n_cols,
        )
        state = _ada_state_of(session_id, True, "rf_classifier_fit_ada_round")
        if state.k != n_classes:
            raise Error("rf_classifier_fit_ada_round: n_classes differs from the session's AdaBoost state")
    except error:
        _rf_session_restore_prep(session_id, prep)
        raise error^
    var forest: RandomForestMetaData[DT, CLT]
    try:
        forest = _rf_ada_classifier_round(
            lease.dx, state, n_rows, n_cols, n_classes, rf_params^, mw_frac,
            prep, lease.share_tables, lease.host_x, lr, last, stats,
        )
    except error:
        _rf_session_restore_prep(session_id, prep)
        raise error^
    _rf_session_restore_prep(session_id, prep)
    _ = lease^  # the round above read the session's X through its handle
    var export_trees = forest.trees^
    forest.trees = RFExportTrees()
    return _retain_rf_handle(export_trees^, forest.notices)


def _rf_ada_regressor_round_native(params: ForestFitArgs) raises -> Int:
    """XF_FIT_ADA_ROUND, regressor: one AdaBoostRegressor (AdaBoost.R2) round
    on a data session holding the fit's state (XF_ADA_OPEN, k = 0): n rows
    drawn with probability w / sum(w) on the device (`x_trees_weighted_sample`'s
    cdf and draws, stream = the round), the session's X and the targets
    gathered at them, the squared-error member fit (as the session rows
    fit: same params and checks), its predictions of the training X and the
    R2 step, all on the device. `params.round_seed`, `params.round`,
    `params.loss`, `params.rate` and `params.last` are the round's words;
    `params.stats` (float64, 4) gets [status, alpha, error, total]; the
    weights are rescaled by the total in place when the round moved them and
    the total is positive. Returns the member's export handle."""
    if not _rf_params_len_ok(params):
        raise Error(
            "rf_regressor_fit_ada_round: params must hold "
            + String(N_RF_FIT_PARAMS)
            + " values, got "
            + String(len(params))
        )
    if params.i(2) != 0:
        raise Error("rf_regressor_fit_ada_round: n_classes (slot 2) must be 0")
    var n_rows = params.i(0)
    var n_cols = params.i(1)
    var crit = params.criterion
    _check_criterion("rf_regressor_fit_ada_round", crit, _reg_criteria())
    var rf_params = _rf_params_from(params, crit)
    _rf_fold_min_weight_count(rf_params, _rf_min_weight_fraction(params), n_rows)
    var seed = params.round_seed
    var round = params.round
    var loss = params.loss
    var lr = params.rate
    var last = params.last != 0
    var stats = _f64_ptr(params.stats)
    var session_id = params.session
    var lease = rf_session_lease(session_id, False)
    _session_shape_check(
        "rf_regressor_fit_ada_round", lease.n_rows, lease.n_cols, n_rows, n_cols,
    )
    var state = _ada_state_of(session_id, False, "rf_regressor_fit_ada_round")
    var forest = _rf_ada_regressor_round(
        lease.dx, state, n_rows, n_cols, rf_params, seed, round, loss, lr, last, stats,
    )
    _ = lease^  # the round above read the session's X through its handle
    var export_trees = forest.trees^
    forest.trees = RFExportTrees()
    return _retain_rf_handle(export_trees^, forest.notices)


def _rf_regressor_fit[ROWMAJOR: Bool = False, ROWS: Bool = False](params: ForestFitArgs) raises -> Int:
    """Fit the cuML-implementation RandomForest regressor. Same contract; slot 2
    MUST be 0 and `y` is float32. `criterion` is MSE (2), POISSON (4),
    GAMMA (5) or INVERSE_GAUSSIAN (6); anything else is refused by name
    (DEVIATION 407). The log criteria are DEVIATION 406's: they RUN in
    both numeric modes, comparable to cuML in neither. Returns the export
    handle (as the classifier). Runs bare (module note)."""
    var bt = StageTimes()
    var t_bind = bt.start()
    # THE OUTPUTS WORD (lane trees-multi2, XF_W_OUTPUTS): read ONCE per fit; a regressor fit of 2 or more target
    # columns builds over the multi-output regression objective (ensemble/mojolearn_rf_multi_run.mojo; its label word
    # is the row's original index, int32). A single-output fit pays this one compare and runs the body it ran before.
    if params.outputs > 1:
        comptime if ROWS:
            raise Error("rf_regressor_fit: a multi-output fit takes its rows from the host")
        else:
            var multi = rf_multi_regressor_fit_forest[ROWMAJOR](params, bt)
            fit_loop_put(params.loop, multi.fit_loop)
            return _rf_keep_forest(multi, bt, t_bind)
    var forest = _rf_regressor_fit_forest[ROWMAJOR, ROWS](params, bt)
    # The fit loop words the door asked for (XF_W_LOOP; lane alm-forest):
    # `fit_forest_prepared`'s tree loop, read once after the fit.
    fit_loop_put(params.loop, forest.fit_loop)
    return _rf_keep_forest(forest, bt, t_bind)


#: QUALITY FIX (lane apple-fast-q-reg, 2026-10-04), FAST on every vendor. (Moved with the image from
#: bindings/_mojolearn_rf.mojo, lane CAPI-DEVICES; the record below is unchanged.)
# TOMBSTONE: MOJOLEARN_DT_BINS_QOLD (old path; the 256-bin FAST default is the recorded winner) deleted 2026-11-15 by lane/expdel2-01-base; code recoverable at b81caf7773.
# Restore: git apply experiments/removed/MOJOLEARN_DT_BINS_QOLD.patch
#: Audit (M3 0.8.34, taxi):
#: decision-tree-reg r2 0.8626 vs scikit-learn 0.8915, bagging-reg 0.9188 vs
#: 0.9388, voting-reg 0.9192 vs 0.9246, stacking-reg 0.9197 vs 0.9325 (all
#: four fit DecisionTreeRegressor members; IDENTICAL has the same numbers, so
#: it is the parameter, not a FAST shortcut). scikit-learn splits on exact
#: thresholds; ours on n_bins quantile bins, 128 by default, which caps a
#: deep tree's resolution on taxi's continuous columns. 256 is the largest
#: count the binned (uint8) path takes, so the kernels stay the same.
#: OUTCOME (M3 afc_ab_def, full board size, 1 run per arm, 2026-10-04, tag
#: rab5-dtbins, taxi): decision-tree-reg r2 0.8626 -> 0.8792 at 52.79 -> 53.38
#: ms (+1.1%); bagging-reg r2 0.9170 -> 0.9233 at 202.06 -> 187.32 ms (-7.3%);
#: voting/stacking/adaboost-reg errored in both arms (not measured). KEEP.
comptime RF_DT_DEFAULT_BINS = (
    256 if GLOBAL_NUMERIC_MODE == NUMERIC_FAST else 128
)


struct RfGpuForest(ForestImage):
    """This image's forest entry operations (core/forest_entry.mojo; lane
    calltable-forest): the bodies the Python entries unpack into."""

    @staticmethod
    def caps() -> Int:
        var caps = forest_gpu_resident_caps() | XF_CAP_DART | XF_CAP_SESSION | XF_CAP_ADA | XF_CAP_DEV_ROWS
        comptime if FOREST_DEVICE_FINITE:
            caps |= XF_CAP_DEVICE_SCAN
        return caps

    @staticmethod
    def dt_default_bins() -> Int:
        return RF_DT_DEFAULT_BINS

    @staticmethod
    def fit(classifier: Bool, row_major: Bool, args: ForestFitArgs) raises -> Int:
        if classifier:
            if row_major:
                return _rf_fit_native[True, True](args)
            return _rf_fit_native[True, False](args)
        # (lane w1048) criterion='absolute_error' (ensemble/forest_absolute_rf_device.mojo): one compare a regressor
        # fit; its handle is the absolute-error registry's, which the entry's dispatch exports
        if forest_absolute_asked(args):
            return forest_absolute_rf_device(args, row_major)
        if row_major:
            return _rf_fit_native[False, True](args)
        return _rf_fit_native[False, False](args)

    @staticmethod
    def fit_dart(args: ForestFitArgs) raises -> Int:
        return _rf_regressor_fit_dart(args)

    @staticmethod
    def export_sizes(handle: Int, out_addr: Int) raises:
        RF_EXPORTS.get_or_create_ptr()[].sizes_into(handle, out_addr)

    @staticmethod
    def export_into(handle: Int, dst: List[Int], trees: Int, nodes: Int, outputs: Int) raises:
        _rf_export_into_native(handle, dst, trees, nodes, outputs)

    @staticmethod
    def export_release(handle: Int) raises:
        RF_EXPORTS.get_or_create_ptr()[].release(handle)

    @staticmethod
    def predict(model: List[Int], x: Int, out_addr: Int, rows: Int, cols: Int, trees: Int, outputs: Int,
                regression: Bool, free: Bool) raises -> Int:
        return _rf_predict_native(model, x, out_addr, rows, cols, trees, outputs, regression)

    @staticmethod
    def resident_prepare(model: List[Int], features: Int, trees: Int, outputs: Int, ordered: Int) raises -> Int:
        return forest_prepare_gpu_native[True](model, features, trees, outputs, ordered)

    @staticmethod
    def resident_predict(handle: Int, x: Int, out_addr: Int, rows: Int, cols: Int, outputs: Int) raises -> Int:
        return forest_predict_resident_into_gpu_native[True, True](handle, x, out_addr, rows, cols, outputs)

    @staticmethod
    def resident_labels(handle: Int, x: Int, out_addr: Int, rows: Int, cols: Int, outputs: Int,
                        groups: Int) raises -> Int:
        # `groups` (lane trees-multi2): a multi-output classifier's per-output codes, the argmax on the device
        return forest_predict_resident_labels_gpu_native[True](handle, x, out_addr, rows, cols, outputs, groups)

    @staticmethod
    def resident_release(handle: Int) raises:
        resident_release[True](handle)

    @staticmethod
    def strict_prepare(model: List[Int], features: Int, trees: Int, outputs: Int) raises -> Int:
        raise Error("RuntimeError: rebuild the forest host binding")

    @staticmethod
    def strict_predict(handle: Int, x: Int, out_addr: Int, rows: Int, cols: Int, outputs: Int,
                       free: Bool) raises -> Int:
        raise Error("RuntimeError: rebuild the forest host binding")

    @staticmethod
    def strict_release(handle: Int) raises:
        raise Error("RuntimeError: rebuild the forest host binding")

    @staticmethod
    def session_open(x: Int, rows: Int, cols: Int, row_major: Bool, share_tables: Bool) raises -> Int:
        return _rf_session_open_native(x, rows, cols, row_major, share_tables)

    @staticmethod
    def session_close(handle: Int) raises:
        _rf_data_session_close(handle)

    @staticmethod
    def fit_session(classifier: Bool, args: ForestFitArgs) raises -> Int:
        if classifier:
            return _rf_fit_weighted_session_native(args)
        return _rf_fit_session_rows_native(args)

    @staticmethod
    def ada_open(handle: Int, w: Int, y: Int, cw: Int, n: Int, k: Int) raises:
        _rf_ada_open_native(handle, w, y, cw, n, k)

    @staticmethod
    def fit_ada_round(classifier: Bool, args: ForestFitArgs) raises -> Int:
        if classifier:
            return _rf_ada_classifier_round_native(args)
        return _rf_ada_regressor_round_native(args)

    @staticmethod
    def stage_input(x: Int, rows: Int, cols: Int) raises -> Int:
        """XF_STAGE_INPUT (lane mf-meta3c): the body of the Python entry
        `forest_stage_input_gpu` (bindings/forest_inference_binding_door.mojo)."""
        var xp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=x)
        return 1 if resident_stage_input[True](xp.unsafe_origin_cast[MutAnyOrigin](), rows * cols) else 0

    @staticmethod
    def unstage_input() raises:
        resident_unstage_input[True]()

    @staticmethod
    def fit_rows(classifier: Bool, args: ForestFitArgs) raises -> Int:
        # XF_FIT_ROWS (lane vdf-scope-trees): the plain fit bodies with the
        # rows taken out of the store on the device (`rf_store_rows_x`).
        if classifier:
            return _rf_classifier_fit[False, True](args)
        if forest_absolute_asked(args):  # as in `fit` above, on the same store's rows (lane w1089c)
            return forest_absolute_rf_device[True](args, True)
        return _rf_regressor_fit[False, True](args)

    @staticmethod
    def resident_rows(mode: Int, handle: Int, store_id: Int, idx: Int, out_addr: Int, rows: Int,
                      cols: Int, outputs: Int, groups: Int) raises -> Int:
        # XF_RESIDENT_ROWS (lane vdf-scope-trees2a): the rows of the store
        # taken on the device and read there by the snapshot (one context).
        var store = RF_STORE.get_or_create_ptr()
        return forest_resident_rows_native[True](store[], rf_store_ctx(), mode, handle, store_id, idx,
                                                 out_addr, rows, cols, outputs, groups)


def _rf_store_op(op: Int, a: List[Int], p: List[Int]) raises -> Int:
    var store = RF_STORE.get_or_create_ptr()
    if op == XP_DEV_PUT:
        return store[].put(rf_store_ctx(), a[0], p[0])
    if op == XP_DEV_FREE:
        store[].free(rf_store_ctx(), p[0])
        return 0
    if op == XP_DEV_TAKE_ROWS:
        return store[].take_rows(rf_store_ctx(), p[0], p[1], a[0], p[2])
    return store[].live_count()


from core.device_work_lock import DeviceWorkHold, device_work_entry


def rf_gpu_store_transport_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): held around the body, for every adapter
    (the forest entry below holds it in its dispatch, ensemble/forest_entry.mojo)."""
    var hold = DeviceWorkHold(device_work_entry())
    var status = _rf_gpu_store_transport_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _rf_gpu_store_transport_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """This image's STORE TRANSPORT entry (core/forest_store_transport.mojo;
    lane vdf-scope-trees): put / free / take rows / live of its device store
    (core/mojolearn_rf_run.mojo `RF_STORE`, on the fits' context), the
    x_prep transport numbering. No CPython: callers hold no GIL or release
    it themselves; the store has its own lock word."""
    try:
        forest_store_admit(operation, na, np, nf, result)
        var value = _rf_store_op(operation, forest_store_words(aa, na), forest_store_words(pp, np))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = value
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def rf_gpu_forest_entry_native(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The image's forest entry for a caller that holds no GIL and no Python (the C library's GPU column,
    core/member_route_resolve.mojo; a Mojo check). The binding publishes `rf_gpu_forest_entry_v1`, which releases
    the GIL around the same dispatch for a door (module note)."""
    return forest_entry_dispatch[RfGpuForest](operation, aa, na, pp, np, ff, nf, result, context, sink)

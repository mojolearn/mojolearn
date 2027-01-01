# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE MULTI-OUTPUT CLASSIFIER FIT OF THE RANDOMFOREST GPU IMAGE (lane trees-multioutput, 2026-12-09): an XF_FIT whose
XF_W_OUTPUTS word is 2 or more (ensemble/forest_fit_request.mojo). `_rf_classifier_fit` (ensemble/
mojolearn_rf_gpu_run.mojo) reads that word ONCE per fit and calls `rf_multi_classifier_fit_forest` instead of the
single-output body; a single-output fit runs exactly the code it ran before.

The fit, all on the device: X uploaded and checked as the single-output fit does it (`upload_forest_x`, the device
finite scan); y arrives as the core's per-output int32 codes, rows x n_outputs row-major, uploaded once and kept on
the device for the whole fit (the objective reads them by row: `fit_forest(label_codes=...)`); the builder's one label
word a row is the row's original index, written on the device (`rf_multi_row_ids_kernel`; audit trees-multioutput:
no packed joint code, so no limit that grows with the outputs); the row weights uploaded, scanned, and the zero-weight
rows dropped on the device exactly as the single-output weighted fit does; then `fit_forest` over the multi-output
objective (ensemble/decisiontree/batched_levelalgo/multi_output_objective.mojo) with `n_outputs * stride` class
planes and the stride in the scales. No host step inside the fit and no host loop over rows or outputs.

Refused here in words (the member refuses them first, so these guard the image's own ABI): the device rows fit
(XF_FIT_ROWS: the member gathers a multi-output fold on the host), a stride below 2.

Lane trees-multi2 (2026-12-09): the out-of-bag outputs are served (ensemble/oob_device.mojo `rf_oob_multi_epilogue`:
the classifier's subset accuracy and its oob_decision_function_ in scikit-learn's (n, max_classes, n_outputs) order,
the member refusing a multiclass-multioutput y in scikit-learn's words first; the regressor's uniform-average R^2), and
the multi-output REGRESSOR fits here too (`rf_multi_regressor_fit_forest`, the multi-output regression objective).

SERIAL BY NATURE at this level: one fit per call; the build is parallel inside (ensemble/randomforest.mojo).
"""
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.math import ceildiv
from std.memory import unsafe_memcpy
from core.fold_x_device import fold_x_fill, fold_x_fill_i32
from core.neural_context import process_ctx
from ensemble.forest_inference_model import RF_CTX_SLOT
from ensemble.device_layout import device_has_nan_f32, upload_forest_x
from ensemble.device_finite import FOREST_DEVICE_FINITE
from ensemble.device_missing import ForestMissingScan, forest_refuse_infinity  # lane w1101: a NaN from an infinity
from ensemble.launch_clock import log_launch_ctx
from xtrees.common.weight_scan_device import device_scan_weights
from checks.fixed_point import choose_scale
from ensemble.forest_fit_request import ForestFitArgs, xf_importance_put
from ensemble.instruments import StageTimes
from ensemble.decisiontree.batched_levelalgo.bins import (
    ClassificationBin, WeightedClassificationBin, RegressionBin, WeightedRegressionBin,
)
from ensemble.decisiontree.batched_levelalgo.multi_output_objective import (
    MultiOutputClassificationObjective,
    MultiOutputRegressionObjective,
    multi_output_scales,
    multi_output_reg_scales,
)
from ensemble.forest_multi_output import MULTI_OUTPUT_PLANES_MAX
from ensemble.randomforest import RandomForestMetaData, fit_forest, n_sampled_rows_for
from ensemble.mojolearn_rf_run import (
    DT,
    CLT,
    N_RF_FIT_PARAMS,
    _f32_ptr,
    _i32_ptr,
    _cls_criteria,
    _reg_criteria,
    _check_criterion,
    _rf_params_len_ok,
    _rf_min_weight_fraction,
    _rf_fold_min_weight_count,
    _rf_min_weight_leaf,
    _rf_drop_zero_weight_rows,
    _rf_weights_into,
    _rf_params_from,
    rf_device_label_scale,
    rf_tree_rows,
)

comptime MultiClsObj = MultiOutputClassificationObjective[DT, CLT, ClassificationBin]
comptime WeightedMultiClsObj = MultiOutputClassificationObjective[DT, CLT, WeightedClassificationBin]
# lane trees-multi2: the multi-output regressor's objectives; their label word is the row's original index (CLT)
comptime MultiRegObj = MultiOutputRegressionObjective[DT, CLT, RegressionBin]
comptime WeightedMultiRegObj = MultiOutputRegressionObjective[DT, CLT, WeightedRegressionBin]

comptime _PACK_TPB = 256


def rf_multi_row_ids_kernel(
    ids: MutPointer[Int32, MutAnyOrigin],
    n_rows: Int32,
):
    """One thread a row: the builder's label word of row i is i, the index the objective reads the row's
    per-output codes at (multi_output_objective.mojo, THE LABEL STREAM)."""
    var i = Int(global_idx.x)
    if i < Int(n_rows):
        ids[unsafe_offset=i] = Int32(i)


def _multi_oob_out(forest: RandomForestMetaData[DT, CLT], oob_addr: Int, score_addr: Int, classifier: Bool) raises:
    """The out-of-bag outputs a multi-output fit was asked for (lane trees-multi2): the averaged predictions (the
    classifier's in scikit-learn's oob_decision_function_ order rows x classes x outputs, the regressor's rows x
    outputs) and the score word, one bulk copy each into the caller's buffers, as the single-output fits write them
    (ensemble/mojolearn_rf_run.mojo). Nothing when no OOB was asked."""
    if oob_addr == 0:
        return
    if score_addr == 0 or not forest.has_oob:
        raise Error("RF OOB export requires output and score buffers")
    var oob_out = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=oob_addr)
    if classifier:
        unsafe_memcpy(dest=oob_out, src=forest.oob_decision_function_.unsafe_ptr(),
                      count=len(forest.oob_decision_function_))
    else:
        unsafe_memcpy(dest=oob_out, src=forest.oob_prediction_.unsafe_ptr(), count=len(forest.oob_prediction_))
    MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=score_addr)[unsafe_offset=0] = forest.oob_score_


def rf_multi_classifier_fit_forest[ROWMAJOR: Bool = False](
    params: ForestFitArgs, mut bt: StageTimes
) raises -> RandomForestMetaData[DT, CLT]:
    """The multi-output classifier's forest (module docstring). `params` as the single-output classifier's, with
    `params.outputs` >= 2 and params[2] the stride (the largest class count over the outputs)."""
    var n_outputs = params.outputs
    var weights_addr = params.weights
    var oob_addr = params.oob
    if (oob_addr == 0) != (params.score == 0):
        raise Error("RF OOB output and score must be requested together")
    if not _rf_params_len_ok(params):
        raise Error(
            "rf_classifier_fit: params must hold " + String(N_RF_FIT_PARAMS)
            + " values (17 with min_weight_fraction_leaf, 18 with max_leaf_nodes), got " + String(len(params))
        )
    var n_rows = params.i(0)
    var n_cols = params.i(1)
    var stride = params.i(2)
    if stride < 2:
        raise Error("rf_classifier_fit: a multi-output fit's class stride must be >= 2")
    if n_outputs * stride > MULTI_OUTPUT_PLANES_MAX:
        raise Error("rf_classifier_fit: the multi-output fit exceeds the leaf planes")
    var crit = params.criterion
    _check_criterion("rf_classifier_fit", crit, _cls_criteria())
    var rf_params = _rf_params_from(params, crit)
    var mw_frac = _rf_min_weight_fraction(params)
    var xp = _f32_ptr(params.x)
    _ = _i32_ptr(params.y)  # (refuses a null address)
    var weighted = weights_addr != 0
    var use_w = weighted
    var weight_total = Float64(0)
    var t_s = bt.start()
    var ctx = process_ctx[RF_CTX_SLOT]()
    bt.stop_host("bind_ctx_create", t_s)
    t_s = bt.start()
    # X: the single-output fit's upload and checks (no host pass over X).
    var dx = upload_forest_x(ctx, xp, n_rows, n_cols, ROWMAJOR)
    # (lane w1101) MISSING VALUES as in the single-output fit: `missing` from the scan the fit makes, an infinity refused
    var missing = False
    comptime if not FOREST_DEVICE_FINITE:
        missing = device_has_nan_f32(ctx, dx, n_rows * n_cols)
        if missing:
            forest_refuse_infinity(ctx, dx, n_rows * n_cols)
    var host_x = 0 if ROWMAJOR else Int(xp)
    # y: the rows x n_outputs codes, uploaded once and kept for the whole fit (the objective reads them by the row's
    # original index); the builder's label word a row is that index, written on the device (one thread a row). (Lane
    # w1090i: or copied from the hand-off slot a negative address names.)
    var dcodes = ctx.enqueue_create_buffer[CLT](n_rows * n_outputs)
    fold_x_fill_i32(ctx, dcodes, params.y, n_rows * n_outputs)
    var dy = ctx.enqueue_create_buffer[CLT](n_rows)
    log_launch_ctx(ctx, "rf_multi_row_ids")
    ctx.enqueue_function[rf_multi_row_ids_kernel](
        dy.unsafe_ptr(),
        Int32(n_rows),
        grid_dim=ceildiv(n_rows, _PACK_TPB),
        block_dim=_PACK_TPB,
    )
    var codes_addr = Int(dcodes.unsafe_ptr())
    var dsw = ctx.enqueue_create_buffer[DT](max(1, n_rows if weighted else 0))
    comptime if FOREST_DEVICE_FINITE:
        var fscan = ForestMissingScan(ctx)
        fscan.enqueue(ctx, dx, n_rows * n_cols)
        ctx.synchronize()
        fscan.refuse_infinity()
        missing = fscan.any_nan()
    else:
        ctx.synchronize()
    bt.stop_host("bind_h2d", t_s)
    var n_fit = n_rows
    if weighted:
        _rf_weights_into(ctx, dsw, weights_addr, 0, n_rows)
        var wscan = device_scan_weights(ctx, dsw, n_rows)
        if wscan.bad:
            raise Error("class weights must be finite and nonnegative")
        if wscan.total <= 0:
            raise Error("class weights must have positive total")
        if not rf_params.bootstrap and not wscan.all_unit:
            n_fit = _rf_drop_zero_weight_rows[CLT](ctx, dx, dy, dsw, n_rows, n_cols)
            if n_fit < n_rows:
                host_x = 0
                wscan = device_scan_weights(ctx, dsw, n_fit)
                if missing:
                    # (lane w1101) the rows the fit sees decide which builder grows it, as on the host column
                    missing = device_has_nan_f32(ctx, dx, n_fit * n_cols)
        weight_total = wscan.total
        if wscan.all_unit:
            use_w = False
    var forest: RandomForestMetaData[DT, CLT]
    var planes = n_outputs * stride
    # class_weight='balanced_subsample' weighs each tree's own draws, as the single-output fit's: the weighted objective
    # with a bootstrap, a tree's total weight its number of draws (ensemble/tree_class_weight.mojo SEVERAL OUTPUTS)
    var tree_balanced = params.tree_balanced and rf_params.bootstrap
    if tree_balanced or (use_w and not rf_params.bootstrap):
        var weighed_rows = n_fit
        if tree_balanced:
            weighed_rows = n_sampled_rows_for(True, rf_params.max_samples, n_fit)
            weight_total = Float64(weighed_rows)
        var scale = choose_scale(weight_total, weighed_rows)
        if scale < Float64(1.1754943508222875e-38) or scale > Float64(3.4028234663852886e38):
            raise Error("class weights exceed Float32 fixed-point scale range")
        forest = fit_forest[WeightedMultiClsObj, MISSING_SERVED=True](
            ctx, dx, dy, dsw, n_fit, n_cols, planes, rf_params,
            multi_output_scales(stride, Float32(scale)), weights_on_device=use_w, host_x_addr=host_x,
            tree_start=params.tree_start, oob_score=oob_addr != 0, feature_importances=params.importance != 0,
            tree_importances=params.tree_importance,
            min_weight_leaf=_rf_min_weight_leaf(mw_frac, weight_total),
            notices_to_stderr=False, label_codes=codes_addr, missing=missing, tree_balanced=tree_balanced,
        )
    else:
        _rf_fold_min_weight_count(rf_params, mw_frac, n_fit)
        forest = fit_forest[MultiClsObj, MISSING_SERVED=True](
            ctx, dx, dy, dsw, n_fit, n_cols, planes, rf_params,
            multi_output_scales(stride, Float32(1.0)), weights_on_device=use_w, host_x_addr=host_x,
            tree_start=params.tree_start, oob_score=oob_addr != 0, feature_importances=params.importance != 0,
            tree_importances=params.tree_importance,
            notices_to_stderr=False, label_codes=codes_addr, missing=missing,
        )
    t_s = bt.start()
    ctx.synchronize()
    _ = dx^
    _ = dy^
    _ = dsw^
    # the builders' objectives (and the OOB epilogue) read the codes through `codes_addr` until the synchronize
    # above: named here so the buffer outlives every queued launch (AGENTS.md part 6)
    _ = dcodes^
    bt.stop_host("bind_release_buffers", t_s)
    # THE CONTEXT DIES LAST (ensemble/mojolearn_rf_run.mojo DEVIATION 1946).
    _ = ctx^
    # (lane w1101) a fit whose X held a NaN forms no out-of-bag words: the forest member's pass after the fit does
    _multi_oob_out(forest, 0 if missing else oob_addr, params.score, True)
    if params.importance != 0:
        xf_importance_put(params, n_cols, forest.feature_importances_, forest.tree_importances_)
    return forest^


# ------------------------------------------------------------------------------------------------------------------
# THE MULTI-OUTPUT REGRESSOR (lane trees-multi2, 2026-12-09; audit trees-multioutput D)
# ------------------------------------------------------------------------------------------------------------------


def rf_multi_reg_columns_kernel(
    src: MutPointer[Float32, MutAnyOrigin],
    dst: MutPointer[Float32, MutAnyOrigin],
    n_rows: Int32,
    n_outputs: Int32,
):
    """One thread an element: the targets rows x n_outputs (row-major, `src`) into n_outputs columns of n_rows
    (`dst`), so each output's magnitude is one contiguous blocked sum (core/abs_sum_blocked.mojo)."""
    var i = Int(global_idx.x)
    var n = Int(n_rows) * Int(n_outputs)
    if i < n:
        var r = i // Int(n_outputs)
        var o = i - r * Int(n_outputs)
        dst[unsafe_offset=o * Int(n_rows) + r] = src[unsafe_offset=i]


def rf_multi_regressor_fit_forest[ROWMAJOR: Bool = False](
    params: ForestFitArgs, mut bt: StageTimes
) raises -> RandomForestMetaData[DT, CLT]:
    """The multi-output regressor's forest (lane trees-multi2): `params` as the single-output regressor's (slot 2 is
    0), `params.outputs` >= 2 and `params.y` the float32 targets rows x outputs (row-major, the core's layout). All on
    the device: X uploaded and scanned as the single-output fit does; the targets uploaded once into the objective's
    [scales | targets] buffer (ensemble/decisiontree/batched_levelalgo/multi_output_objective.mojo
    `MultiOutputRegressionObjective`), each output's magnitude the blocked device sum of its column (a column-major
    copy made on the device, dropped after the sums: one word read back per output), its scale written beside the
    targets; the builder's label word a row the row's original index (`rf_multi_row_ids_kernel`); the weights scanned
    and the zero-weight rows dropped on the device as the single-output weighted regressor does; then `fit_forest`
    over the multi-output regression objective with `n_outputs` planes. No host step inside the fit, no host loop over
    rows or outputs (the one loop over outputs reads a word per output: `# driver-loop: over outputs`)."""
    var n_outputs = params.outputs
    var weights_addr = params.weights
    var weight_max = params.weight_max
    if not _rf_params_len_ok(params):
        raise Error(
            "rf_regressor_fit: params must hold " + String(N_RF_FIT_PARAMS)
            + " values (17 with min_weight_fraction_leaf, 18 with max_leaf_nodes), got " + String(len(params))
        )
    if params.i(2) != 0:
        raise Error("rf_regressor_fit: n_classes (slot 2) must be 0")
    if (params.oob == 0) != (params.score == 0):
        raise Error("RF OOB output and score must be requested together")
    if n_outputs > MULTI_OUTPUT_PLANES_MAX:
        raise Error("rf_regressor_fit: the multi-output fit exceeds the leaf planes")
    var n_rows = params.i(0)
    var n_cols = params.i(1)
    var crit = params.criterion
    _check_criterion("rf_regressor_fit", crit, _reg_criteria())
    var rf_params = _rf_params_from(params, crit)
    if params.rows.given():  # (lane w1397) the trees' own rows
        params.rows.refuse(True, rf_params.bootstrap, params.oob != 0)
    var mw_frac = _rf_min_weight_fraction(params)
    var xp = _f32_ptr(params.x)
    _ = _f32_ptr(params.y)  # (refuses a null address)
    var weighted = weights_addr != 0
    var use_w = weighted
    var weight_total = Float64(0)
    var t_s = bt.start()
    var ctx = process_ctx[RF_CTX_SLOT]()
    bt.stop_host("bind_ctx_create", t_s)
    t_s = bt.start()
    var dx = upload_forest_x(ctx, xp, n_rows, n_cols, ROWMAJOR)
    var missing = False  # (lane w1101) as in the classifier
    comptime if not FOREST_DEVICE_FINITE:
        missing = device_has_nan_f32(ctx, dx, n_rows * n_cols)
        if missing:
            forest_refuse_infinity(ctx, dx, n_rows * n_cols)
    var host_x = 0 if ROWMAJOR else Int(xp)
    # [n_outputs scales | targets row-major]: the targets uploaded once behind the scales' words (lane w1090d: or copied
    # there from the hand-off slot a negative address names)
    var dmo = ctx.enqueue_create_buffer[DT](n_outputs + n_rows * n_outputs)
    fold_x_fill(ctx, dmo.create_sub_buffer[DT](n_outputs, n_rows * n_outputs), params.y, n_rows * n_outputs)
    var dy = ctx.enqueue_create_buffer[CLT](n_rows)
    log_launch_ctx(ctx, "rf_multi_row_ids")
    ctx.enqueue_function[rf_multi_row_ids_kernel](
        dy.unsafe_ptr(), Int32(n_rows), grid_dim=ceildiv(n_rows, _PACK_TPB), block_dim=_PACK_TPB,
    )
    # the targets as columns (a column-major copy, dropped once each output's label scale is chosen below)
    var dcols = ctx.enqueue_create_buffer[DT](n_rows * n_outputs)
    var targets_view = dmo.create_sub_buffer[DT](n_outputs, n_rows * n_outputs)
    log_launch_ctx(ctx, "rf_multi_reg_columns")
    ctx.enqueue_function[rf_multi_reg_columns_kernel](
        targets_view.unsafe_ptr(), dcols.unsafe_ptr(), Int32(n_rows), Int32(n_outputs),
        grid_dim=ceildiv(n_rows * n_outputs, _PACK_TPB), block_dim=_PACK_TPB,
    )
    var dsw = ctx.enqueue_create_buffer[DT](max(1, n_rows if weighted else 0))
    comptime if FOREST_DEVICE_FINITE:
        var fscan = ForestMissingScan(ctx)
        fscan.enqueue(ctx, dx, n_rows * n_cols)
        ctx.synchronize()
        fscan.refuse_infinity()
        missing = fscan.any_nan()
    else:
        ctx.synchronize()
    bt.stop_host("bind_h2d", t_s)
    var n_fit = n_rows
    if weighted:
        _rf_weights_into(ctx, dsw, weights_addr, 0, n_rows)
        # a bootstrap draws by weight: the label scales read the largest weight (ensemble/label_scale.mojo)
        # (lane w1107) and so does a fit whose weights came in a hand-off slot: its caller read none of them
        var wscan = device_scan_weights(ctx, dsw, n_rows, want_largest=rf_params.bootstrap or weights_addr < 0)
        if wscan.bad:
            raise Error("sample weights must be finite and nonnegative")
        if wscan.total <= 0:
            raise Error("sample weights must have positive total")
        if weights_addr < 0:
            weight_max = wscan.largest
        # (lane w1397) not where each tree names its own rows: their numbers are those of the whole X
        if not rf_params.bootstrap and not wscan.all_unit and not params.rows.given():
            n_fit = _rf_drop_zero_weight_rows[CLT](ctx, dx, dy, dsw, n_rows, n_cols)
            if n_fit < n_rows:
                host_x = 0
                wscan = device_scan_weights(ctx, dsw, n_fit)
                if missing:
                    # (lane w1101) the rows the fit sees decide which builder grows it, as on the host column
                    missing = device_has_nan_f32(ctx, dx, n_fit * n_cols)
        weight_total = wscan.total
        if rf_params.bootstrap:
            weight_max = wscan.largest
        if wscan.all_unit:
            use_w = False
    var weighted_obj = use_w and not rf_params.bootstrap
    # each output's fixed-point label scale: the single-output regressor's rule over its column of the `n_rows`
    # original rows (after the weights are read: a bootstrap that draws rows by weight bounds the drawn total by them;
    # such a fit drops no row, so `dsw` is aligned with the columns)
    var how = rf_tree_rows(rf_params, n_rows, use_w, weight_total, weight_max)
    var label_scales = List[Float32](capacity=n_outputs)
    for o in range(n_outputs):  # driver-loop: over outputs (one blocked device sum each, in one drain)
        var column = dcols.create_sub_buffer[DT](o * n_rows, n_rows)
        label_scales.append(Float32(rf_device_label_scale(ctx, column, dsw, n_rows, how)))
    _ = dcols^  # the sums above are synchronous
    _ = targets_view^
    ctx.enqueue_copy(dst_buf=dmo.create_sub_buffer[DT](0, n_outputs), src_ptr=label_scales.unsafe_ptr())
    ctx.synchronize()
    var codes_addr = Int(dmo.unsafe_ptr())
    var forest: RandomForestMetaData[DT, CLT]
    if weighted_obj:
        var wscale = choose_scale(weight_total, n_fit)
        if wscale < Float64(1.1754943508222875e-38) or wscale > Float64(3.4028234663852886e38):
            raise Error("sample weights exceed Float32 fixed-point scale range")
        forest = fit_forest[WeightedMultiRegObj, MISSING_SERVED=True, GIVEN_SERVED=True](
            ctx, dx, dy, dsw, n_fit, n_cols, n_outputs, rf_params,
            multi_output_reg_scales(Float32(wscale)), weights_on_device=use_w, host_x_addr=host_x,
            tree_start=params.tree_start, oob_score=params.oob != 0, feature_importances=params.importance != 0,
            tree_importances=params.tree_importance,
            min_weight_leaf=_rf_min_weight_leaf(mw_frac, weight_total),
            notices_to_stderr=False, label_codes=codes_addr, missing=missing,
            given_rows=params.rows.at, given_each=params.rows.each, given_stride=params.rows.stride,
        )
    else:
        _rf_fold_min_weight_count(rf_params, mw_frac, n_fit)
        forest = fit_forest[MultiRegObj, MISSING_SERVED=True, GIVEN_SERVED=True](
            ctx, dx, dy, dsw, n_fit, n_cols, n_outputs, rf_params,
            multi_output_reg_scales(Float32(1.0)), weights_on_device=use_w, host_x_addr=host_x,
            tree_start=params.tree_start, oob_score=params.oob != 0, feature_importances=params.importance != 0,
            tree_importances=params.tree_importance,
            notices_to_stderr=False, label_codes=codes_addr, missing=missing,
            given_rows=params.rows.at, given_each=params.rows.each, given_stride=params.rows.stride,
        )
    t_s = bt.start()
    ctx.synchronize()
    _ = dx^
    _ = dy^
    _ = dsw^
    for i in range(len(forest.trees)):  # driver-loop: over the fitted trees
        # (lane w702) the scales each target's leaf moments are in, for the export (tree_.impurity); also this list's
        # last read, past its copy into `dmo` above (synchronized)
        forest.trees[i].target_scales = label_scales.copy()
    # the builders' objectives (and the OOB epilogue) read the targets through `codes_addr` until the synchronize above
    _ = dmo^
    bt.stop_host("bind_release_buffers", t_s)
    _ = ctx^
    _multi_oob_out(forest, 0 if missing else params.oob, params.score, False)  # (lane w1101) as in the classifier
    if params.importance != 0:
        xf_importance_put(params, n_cols, forest.feature_importances_, forest.tree_importances_)
    return forest^

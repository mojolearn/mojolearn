# SPDX-License-Identifier: Apache-2.0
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

Refused here in words (the member refuses them first, so these guard the image's own ABI): the out-of-bag outputs
(scikit-learn's multi-output `oob_decision_function_` is (n, max_classes, n_outputs); not served), the device rows
fit (XF_FIT_ROWS: the member gathers a multi-output fold on the host), a stride below 2.

SERIAL BY NATURE at this level: one fit per call; the build is parallel inside (ensemble/randomforest.mojo).
"""
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.math import ceildiv
from std.memory import unsafe_memcpy
from core.neural_context import process_ctx
from ensemble.forest_inference_model import RF_CTX_SLOT
from ensemble.device_layout import device_has_nan_f32, upload_forest_x
from ensemble.device_finite import FOREST_DEVICE_FINITE, ForestFiniteScan
from ensemble.nan_refusal import RF_NAN_REFUSAL
from ensemble.launch_clock import log_launch_ctx
from xtrees.common.weight_scan_device import device_scan_weights
from checks.fixed_point import choose_scale
from ensemble.forest_fit_request import ForestFitArgs
from ensemble.instruments import StageTimes
from ensemble.decisiontree.batched_levelalgo.bins import ClassificationBin, WeightedClassificationBin
from ensemble.decisiontree.batched_levelalgo.multi_output_objective import (
    MultiOutputClassificationObjective,
    multi_output_scales,
)
from ensemble.forest_multi_output import MULTI_OUTPUT_PLANES_MAX
from ensemble.randomforest import RandomForestMetaData, fit_forest
from ensemble.mojolearn_rf_run import (
    DT,
    CLT,
    N_RF_FIT_PARAMS,
    _f32_ptr,
    _i32_ptr,
    _cls_criteria,
    _check_criterion,
    _rf_params_len_ok,
    _rf_min_weight_fraction,
    _rf_fold_min_weight_count,
    _rf_min_weight_leaf,
    _rf_drop_zero_weight_rows,
    _rf_weights_into,
    _rf_params_from,
)

comptime MultiClsObj = MultiOutputClassificationObjective[DT, CLT, ClassificationBin]
comptime WeightedMultiClsObj = MultiOutputClassificationObjective[DT, CLT, WeightedClassificationBin]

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


def rf_multi_classifier_fit_forest[ROWMAJOR: Bool = False](
    params: ForestFitArgs, mut bt: StageTimes
) raises -> RandomForestMetaData[DT, CLT]:
    """The multi-output classifier's forest (module docstring). `params` as the single-output classifier's, with
    `params.outputs` >= 2 and params[2] the stride (the largest class count over the outputs)."""
    var n_outputs = params.outputs
    var weights_addr = params.weights
    if params.oob != 0 or params.score != 0:
        raise Error("NotImplementedError: mojolearn: the out-of-bag outputs of a multi-output forest classifier "
                    + "are not served; fit with oob_score=False")
    if params.y < 0:
        raise Error("rf_classifier_fit: a multi-output fit takes its labels from the host")
    if not _rf_params_len_ok(params):
        raise Error(
            "rf_classifier_fit: params must hold " + String(N_RF_FIT_PARAMS)
            + " values (17 with min_weight_fraction_leaf), got " + String(len(params))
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
    var yp = _i32_ptr(params.y)
    var weighted = weights_addr != 0
    var use_w = weighted
    var weight_total = Float64(0)
    var t_s = bt.start()
    var ctx = process_ctx[RF_CTX_SLOT]()
    bt.stop_host("bind_ctx_create", t_s)
    t_s = bt.start()
    # X: the single-output fit's upload and checks (no host pass over X).
    var dx = upload_forest_x(ctx, xp, n_rows, n_cols, ROWMAJOR)
    comptime if not FOREST_DEVICE_FINITE:
        if device_has_nan_f32(ctx, dx, n_rows * n_cols):
            raise Error("rf_classifier_fit: " + RF_NAN_REFUSAL)
    var host_x = 0 if ROWMAJOR else Int(xp)
    # y: the rows x n_outputs codes, uploaded once and kept for the whole fit (the objective reads them by the row's
    # original index); the builder's label word a row is that index, written on the device (one thread a row).
    var dcodes = ctx.enqueue_create_buffer[CLT](n_rows * n_outputs)
    ctx.enqueue_copy(dst_buf=dcodes, src_ptr=yp)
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
        var fscan = ForestFiniteScan(ctx)
        fscan.enqueue(ctx, dx, n_rows * n_cols)
        ctx.synchronize()
        fscan.refuse_if_bad("rf_classifier_fit: ")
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
        weight_total = wscan.total
        if wscan.all_unit:
            use_w = False
    var forest: RandomForestMetaData[DT, CLT]
    var planes = n_outputs * stride
    if use_w and not rf_params.bootstrap:
        var scale = choose_scale(weight_total, n_fit)
        if scale < Float64(1.1754943508222875e-38) or scale > Float64(3.4028234663852886e38):
            raise Error("class weights exceed Float32 fixed-point scale range")
        forest = fit_forest[WeightedMultiClsObj](
            ctx, dx, dy, dsw, n_fit, n_cols, planes, rf_params,
            multi_output_scales(stride, Float32(scale)), weights_on_device=use_w, host_x_addr=host_x,
            tree_start=params.tree_start, oob_score=False, feature_importances=params.importance != 0,
            min_weight_leaf=_rf_min_weight_leaf(mw_frac, weight_total),
            notices_to_stderr=False, label_codes=codes_addr,
        )
    else:
        _rf_fold_min_weight_count(rf_params, mw_frac, n_fit)
        forest = fit_forest[MultiClsObj](
            ctx, dx, dy, dsw, n_fit, n_cols, planes, rf_params,
            multi_output_scales(stride, Float32(1.0)), weights_on_device=use_w, host_x_addr=host_x,
            tree_start=params.tree_start, oob_score=False, feature_importances=params.importance != 0,
            notices_to_stderr=False, label_codes=codes_addr,
        )
    t_s = bt.start()
    ctx.synchronize()
    _ = dx^
    _ = dy^
    _ = dsw^
    # the builders' objectives read the codes through `codes_addr` until the synchronize above: named here so the
    # buffer outlives every queued launch (AGENTS.md part 6)
    _ = dcodes^
    bt.stop_host("bind_release_buffers", t_s)
    # THE CONTEXT DIES LAST (ensemble/mojolearn_rf_run.mojo DEVIATION 1946).
    _ = ctx^
    if params.importance != 0:
        if len(forest.feature_importances_) != n_cols:
            raise Error("RF feature importance output does not match feature count")
        unsafe_memcpy(dest=_f32_ptr(params.importance), src=forest.feature_importances_.unsafe_ptr(), count=n_cols)
    return forest^

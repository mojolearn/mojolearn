# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""criterion='absolute_error' ON THE EXTRA-TREES LAYOUT, A GPU: ExtraTreesRegressor, ExtraTreeRegressor and the
random-splitter DecisionTreeRegressor. The GPU image's regressor fit (extratrees/mojolearn_et_gpu_run.mojo
`EtGpuForest.fit`) hands such a request here; every other criterion's fit is untouched. The host column's twin, with
the splitter's rule in words, is extratrees/absolute_error_host.mojo.

GPU only: X, y and the weights go up once; each tree's rows are drawn on the device by the layout's own launch (the
Philox draw the other criteria's bootstrap makes: `core/philox.mojo` `launch_uniform_int` under the tree's row seed) or
are every row (one sequence launch a fit); the search and the growth are the absolute-error grower's
(ensemble/forest_absolute_device.mojo). Nothing here takes a pointer: no unsafe memory operation."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.fit_loop_clock import fit_loop_start, fit_loop_stop
from core.fold_x_device import fold_x_fill
from core.hostptr import f32_ptr
from core.neural_context import process_ctx
from core.philox import launch_uniform_int
from ensemble.device_layout import device_has_nan_f32, forest_x_from_device_rows, upload_forest_x
from ensemble.forest_absolute_device import AbsDeviceFit, abs_device_flush, abs_device_sequence
from ensemble.forest_absolute_export import forest_absolute_keep
from ensemble.forest_absolute_rf_host import forest_absolute_constraints
from ensemble.forest_fit_request import ForestFitArgs, fit_loop_put
from ensemble.forest_inference_model import ET_CTX_SLOT
from ensemble.device_missing import forest_refuse_infinity
from extratrees.absolute_error_host import et_absolute_meta, et_absolute_missing, et_absolute_params
from extratrees.checks.pcg_rng import row_sample_seed
from extratrees.mojolearn_trees_run import ET_STORE, et_store_take


def _store_rows_x(ctx: DeviceContext, args: ForestFitArgs, n_rows: Int,
                  n_cols: Int) raises -> DeviceBuffer[DType.float32]:
    """XF_FIT_ROWS's X (lane w1089c): the rows `args.x` names of the image's store slot `args.session`, taken on the
    device, as the column-major plane a row-major upload of those rows makes. The taken slot is freed before return."""
    var store = ET_STORE.get_or_create_ptr()
    var taken = et_store_take(ctx, args.session, args.x, n_rows, n_cols)
    var dx: DeviceBuffer[DType.float32]
    try:
        var raw = store[]._held(taken, n_rows * n_cols)
        dx = forest_x_from_device_rows(ctx, raw, n_rows, n_cols)
        _ = raw^  # the transpose above read it (synchronous)
    except problem:
        store[].free(ctx, taken)
        raise problem^
    store[].free(ctx, taken)
    return dx^


def et_absolute_device[ROWS: Bool = False](args: ForestFitArgs, row_major: Bool) raises -> Int:
    """One absolute-error fit of the ExtraTrees layout on the device; its export handle
    (ensemble/forest_absolute_export.mojo). ROWS: X is rows of the image's device store (`_store_rows_x`)."""
    var params = et_absolute_params(args)
    var meta = et_absolute_meta(params)
    var n_rows = params.n_rows
    var n_cols = params.n_cols
    var n_out = params.n_out
    var trees = params.trees
    var tree_start = params.tree_start
    var sampled = params.sampled
    var seed = params.seed
    var weighted = params.weighted
    var bootstrap = args.i(11) != 0
    comptime if ROWS:
        # a fit on rows of the image's device store: the row ids are host words, and so are y and the weights here
        if args.x <= 0 or args.y <= 0 or args.weights < 0:
            raise Error("et_regressor_fit: criterion='absolute_error' on rows of the device store reads y and the "
                + "weights from the host")
    else:
        # (lane w1090d; y by audit w1090da) X, y and the weights may be hand-off slots' words (`upload_forest_x`,
        # `fold_x_fill`): the nodes' medians come home in their detail words, so no target is read on the host
        if args.x == 0 or (args.x < 0 and not row_major) or args.y == 0:
            raise Error("NotImplementedError: et_regressor_fit: criterion='absolute_error' reads X by rows from a "
                + "device slot, or from the host")
    var ctx = process_ctx[ET_CTX_SLOT]()
    var dx: DeviceBuffer[DType.float32]
    comptime if ROWS:
        dx = _store_rows_x(ctx, args, n_rows, n_cols)
    else:
        dx = upload_forest_x(ctx, f32_ptr(args.x), n_rows, n_cols, row_major)
    if device_has_nan_f32(ctx, dx, n_rows * n_cols):
        # (lane w1101c) a NaN is a missing value; an infinity beside it is refused
        forest_refuse_infinity(ctx, dx, n_rows * n_cols)
        et_absolute_missing(params)
    abs_device_flush(ctx, dx, n_rows * n_cols)
    var dy = ctx.enqueue_create_buffer[DType.float32](n_rows * n_out)
    fold_x_fill(ctx, dy, args.y, n_rows * n_out)
    var dw = ctx.enqueue_create_buffer[DType.float32](n_rows if weighted else 1)
    if weighted:
        fold_x_fill(ctx, dw, args.weights, n_rows)
    var rows = ctx.enqueue_create_buffer[DType.int32](max(sampled, 1))
    if not bootstrap:
        abs_device_sequence(ctx, rows, sampled)
    ctx.synchronize()
    var no_codes = ctx.enqueue_create_buffer[DType.int32](1)
    var no_bins = ctx.enqueue_create_buffer[DType.int32](1)
    var fit = AbsDeviceFit(ctx, params^, dy^, dw, no_codes^, dx^, no_bins^, List[Float32](), 1,
                           forest_absolute_constraints(args, n_cols, n_out))
    var loop_start = fit_loop_start()
    var done = 0
    while done < trees:  # driver-loop: over the groups of trees
        var group = min(fit.group_trees(), trees - done)
        fit.begin_group(ctx, done, group)
        for t in range(group):  # driver-loop: over the group's trees (a draw launch and a copy launch each)
            if bootstrap:
                launch_uniform_int(ctx, rows, sampled, Int32(0), Int32(n_rows),
                                   UInt64(Int(row_sample_seed(seed, Int32(tree_start + done + t)))))
            fit.take_rows(ctx, t, rows)
        fit.grow_group(ctx)
        done += group
    ctx.synchronize()
    fit_loop_put(args.loop, fit_loop_stop(loop_start, trees))
    var forest = fit.finish()
    forest.meta = meta^
    _ = fit^
    _ = rows^
    _ = dw^
    return forest_absolute_keep(forest^, args, n_cols)
